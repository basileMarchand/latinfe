from dataclasses import asdict
from time import perf_counter
import numpy as np
from latinfe.mandel import I,VOL,DEV
from latinfe.materials.perzyna import Perzyna, Parameters, MixedPerzyna
from latinfe.fem import Factor,Work
from latinfe.solvers.latin import Latin

def solve(model,a,steps_per_cycle,*,method,window=8,ltol=2e-7,ntol=2e-9,mixed=None,trace=False,
          anderson_depth=5,anderson_growth=1.15,maxit=500):
    """Fixed time grid and exact elastic skips; maintain state across cycles."""
    if method not in ('newton-full','newton-fixed','latin') or steps_per_cycle<1 or window<1:
        raise ValueError('Invalid solver or window length')
    if not isinstance(anderson_depth,int) or anderson_depth<0 or maxit<1 or not np.isfinite(anderson_growth) or anderson_growth<=0.:
        raise ValueError('Invalid Anderson controls or iteration cap')
    a=np.asarray(a,float);m=model.m;law=model.law;n=len(a)
    if a.ndim!=1 or not n or n%steps_per_cycle or not np.isfinite(a).all():
        raise ValueError('Invalid complete cycle history')
    clock=perf_counter();w=Work()
    z=law.initial(model.ng)
    fields=np.empty((n,model.ng,3)); hist=np.empty((n,6))
    # Fields: p, q_Mises, mean pressure. History: displacement, reaction,
    # peak p, Gauss-weighted mean p, BE dissipation per step, absolute dt.
    windows=[];traces=[];solver=None;sweeps=0;rhs=0
    if method=='latin':
        mx=MixedPerzyna(law) if mixed is None else mixed
        mx.local_seconds=0.;mx.local_submissions=0
        solver=Latin(model,mx,.60,anderson_depth,anderson_growth)
    try:
        K=model.stiffness(model.Cp)
        with Factor(K[m.free][:,m.free]) as factor:
            w.factors_elastic=1
            uu=m.unit.copy()
            uu[m.free]=factor.solve(-(K@uu)[m.free]);w.elastic_rhs+=1
            ds=model.strain(uu)@law.C.T
            s0=u0=None
            memo={}
            def refresh():
                nonlocal u0,s0
                u0=np.zeros(m.ndof)
                if z[:,6].max()>0.:
                    f=model.force(z[:,:6] @ law.C.T)
                    u0[m.free]=factor.solve(f[m.free]);w.elastic_rhs+=1
                s0=(model.strain(u0)-z[:,:6])@law.C.T
                memo.clear()
            def phi(x):
                x=float(x)
                if x not in memo:
                    memo[x]=float(np.max(np.asarray(law.phi(s0+x*ds,z))))
                    w.phi_evals+=1
                return memo[x]
            def safe(i,k):return max(phi(a[i:k].min()),phi(a[i:k].max()))<=0.
            def output(i,k,s,zs):
                p=zs[:,:,6]
                eq=np.sqrt(1.5)*np.linalg.norm(s @ DEV,axis=2)
                dp=np.diff(np.r_[z[None,:,6],p],axis=0)
                fields[i:k,:,0]=p
                fields[i:k,:,1]=eq
                fields[i:k,:,2]=s@I/3
                hist[i:k,0]=a[i:k]
                hist[i:k,1]=[model.force(si)[m.right_x].sum() for si in s]
                hist[i:k,2]=p.max(axis=1)
                hist[i:k,3]=p@m.wg/m.wg.sum()
                hist[i:k,4]=((eq-law.p.H*p)*dp)@m.wg/1000.
                hist[i:k,5]=law.p.dt
            refresh()
            i=0
            while i<n:
                edge=(i//steps_per_cycle+1)*steps_per_cycle
                if phi(a[i])<=0.:
                    lo,hi=i+1,edge
                    if safe(i,edge):lo=edge
                    else:
                        while hi-lo>1:
                            k=(lo+hi)//2
                            if safe(i,k):lo=k
                            else:hi=k
                    zs=np.broadcast_to(z,(lo-i,*z.shape))
                    output(i,lo,s0[None]+a[i:lo,None,None]*ds[None],zs)
                    w.elastic_steps+=lo-i;w.elastic_groups+=1
                    windows.append((i,lo,0,0.,0.));i=lo
                    continue
                if solver is not None:
                    end=min(edge,i+window)
                    q=a[i:end]
                    def rec(k,eq,gap):
                        if trace:traces.append((i+1,end,k,eq,gap))
                    try:
                        s,zh,k,eq,gap,_=solver.iterate(q,z,u0+q[:,None]*uu,s0+q[:,None,None]*ds,ltol,maxit,rec)
                    except RuntimeError as err:
                        raise RuntimeError(f'Cycle {i//steps_per_cycle+1}, fenêtre {i+1}:{end}: {err}') from err
                    output(i,end,s,zh)
                    z=zh[-1]
                    w.plastic_steps+=end-i;sweeps+=k;rhs+=(end-i)*k
                    windows.append((i,end,k,eq,gap));i=end
                else:
                    kwargs=dict(elastic_factor=factor) if method=='newton-fixed' else {}
                    _,s,zz,r,_=model.nonlinear(a[i],z,u0+a[i]*uu,w,ntol,**kwargs)
                    output(i,i+1,s[None],zz[None]);z=zz;w.plastic_steps+=1
                    windows.append((i,i+1,0,r,0.));i+=1
                refresh()
    finally:
        if solver is not None:solver.close()
    return hist,fields,windows,asdict(w)|dict(latin_factors=int(solver is not None),latin_sweeps=sweeps,latin_rhs=rhs,
        anderson_attempts=solver.aa_attempts if solver is not None else 0,
        anderson_rejects=solver.aa_rejects if solver is not None else 0,
        local_seconds=mx.local_seconds if solver is not None else 0.,
        local_submissions=mx.local_submissions if solver is not None else w.constitutive_batches*model.ng,
        seconds=perf_counter()-clock),traces
