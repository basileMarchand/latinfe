"""Reusable prescribed-displacement history driver."""
from dataclasses import asdict, dataclass
from time import perf_counter
import re
import numpy as np
from latinfe.fem import Factor, Model, Work
from latinfe.solvers.latin import Latin
from latinfe.solvers.newton_extended import ExtendedModel
from latinfe.solvers.newton import OptimizedModel

@dataclass(frozen=True)
class SolverOptions:
    elastic_skip: bool = True
    max_sweeps: int = 800
    relaxation: float = .6
    anderson_depth: int = 5
    anderson_growth: float = 1.15
    reject_merit_growth: bool = True

def solve_modal(mesh, material, observations, path, steps_per_cycle, method, tol, *,
                options=SolverOptions(), observer=None):
    """Solve zero-force, prescribed-displacement histories in multiple load modes.

    The mesh provides load_modes (modes × dofs); path is steps × modes.
    Internal state is committed only after an accepted increment/window.
    Geometry, material policy and output definitions are injected by callers.
    """
    law=material.law
    npc=steps_per_cycle
    skip, maxit = options.elastic_skip, options.max_sweeps
    if path.ndim != 2 or path.shape[1] != len(mesh.load_modes) or not len(path) or npc < 1:
        raise ValueError('Expected a non-empty history with one column per load mode')
    if not np.isfinite(path).all() or method not in ('reference','newton') and not re.fullmatch(r'w[1-9][0-9]*',method):
        raise ValueError('Invalid load history or solver')
    if method=='reference':
        model=OptimizedModel(mesh,law,mode='reuse')
    elif method=='newton':
        model=ExtendedModel(mesh,law,cross=True,material=material.newton_mode)
    else:
        model=Model(mesh,law)
    mx=sl=None
    t=perf_counter();w=Work()
    windows=[]
    result = observations.allocate(mesh, path, model.ng)
    z=law.initial(model.ng)
    h=mesh.load_modes
    n=len(path)
    try:
        if method.startswith('w'):
            mx=material.make_mixed()
            sl=Latin(model,mx,options.relaxation,options.anderson_depth,
                     options.anderson_growth,reject_merit_growth=options.reject_merit_growth)
            width=int(method[1:])
            if width<1:raise ValueError(method)
        K=model.stiffness(model.Cp)
        with Factor(K[mesh.free][:,mesh.free]) as fac:
            w.factors_elastic=1
            ub=h.copy()
            ub[:,mesh.free]=fac.batch(np.ascontiguousarray(-(K@ub.T)[mesh.free])).T
            w.elastic_rhs+=len(h)
            sb=np.stack([model.strain(u)@law.C.T for u in ub])
            phi_tol=material.elastic_yield_tol
            i=0
            while i<n:
                u0=np.zeros(mesh.ndof)
                if np.any(material.inelastic_strain(z)):
                    rhs=model.force(material.inelastic_strain(z)@law.C.T)
                    u0[mesh.free]=fac.solve(rhs[mesh.free]);w.elastic_rhs+=1
                s0=(model.strain(u0)-material.inelastic_strain(z))@law.C.T
                def predictor(j):
                    if len(h)==2:
                        return s0+path[j,0]*sb[0]+path[j,1]*sb[1]
                    return s0+np.tensordot(path[j],sb,axes=1)
                e=min(n,(i//npc+1)*npc)
                j=i
                # Check every actual load pair in the discrete path. Endpoints
                # of a curved load path are not an elastic certificate.
                if skip:
                    while j<e:
                        sj=predictor(j)
                        w.phi_evals+=1
                        if not np.all(np.asarray(law.phi(sj,z))<=phi_tol):break
                        j+=1
                if j>i:
                    S=np.stack([predictor(k) for k in range(i,j)])
                    Z=np.broadcast_to(z,(j-i,*z.shape))
                    k=0;eq=gap=0.; elastic=True
                    w.elastic_groups+=1; w.elastic_steps+=j-i
                elif sl is not None:
                    j=min(e,i+width)
                    if observer is not None:
                        sl.observer=lambda row:observer(dict(first=i+1,last=j,**row))
                    try:
                        S,Z,k,eq,gap,_=sl.iterate(path[i:j],z,u0+path[i:j]@ub,
                                                  np.stack([predictor(a) for a in range(i,j)]),tol,maxit)
                    except RuntimeError as err:
                        raise RuntimeError(f'{method}, steps {i+1}:{j}: {err}') from err
                    elastic=False;w.plastic_steps+=j-i
                else:
                    j=i+1
                    try:
                        _,s,zn,res,_=model.nonlinear(path[i,0],z,u0+path[i]@ub,w,tol)
                    except RuntimeError as err:
                        raise RuntimeError(f'{method}, step {i+1}, path={path[i]}: {err}') from err
                    S=s[None];Z=zn[None];k=0
                    eq=res/max(1.,np.linalg.norm(model.force(s)[mesh.fixed]))
                    gap=0.;elastic=False;w.plastic_steps+=1
                windows.append(dict(first=i+1,last=j,sweeps=k,rhs=k*(j-i),eq=eq,gap=gap,elastic=elastic))
                observations.record(result, i, S, Z, z, elastic, model, path)
                z=Z[-1].copy();i=j
    finally:
        if sl is not None:sl.close()
        if isinstance(model,OptimizedModel):model.close()
    stats=asdict(w)|dict(seconds=perf_counter()-t,sweeps=sum(x['sweeps'] for x in windows),
        latin_rhs=sum(x['rhs'] for x in windows),factors_latin=int(sl is not None),
        latin_setup_rhs=len(h)*int(sl is not None),rejections=sl.aa_rejects if sl else 0)
    if isinstance(model,OptimizedModel):stats.update(model.snapshot())
    if mx is not None:stats.update(material.statistics(mx))
    stats.update(observations.summary(result))
    return *observations.finish(result),windows,stats
