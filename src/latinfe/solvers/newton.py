"""Full Newton with persistent symbolic LU, and separate safeguarded lagging."""
from dataclasses import dataclass,asdict
from time import perf_counter
import numpy as np
from petsc4py import PETSc as P
from latinfe.fem import Factor,Model

class PersistentTangent(Factor):
    """Fixed structural graph, freshly refactored numerically on every refresh."""
    def __init__(self,a):
        if not P.Sys.hasExternalPackage('mumps') or np.dtype(P.ScalarType)!=np.dtype('float64'):
            raise RuntimeError('Real double PETSc with MUMPS required')
        a=a.tocsr(copy=True);a.sum_duplicates();a.sort_indices()
        self.ia=a.indptr.astype(P.IntType)
        self.ja=a.indices.astype(P.IntType)
        # Keep explicitly stored zeros: the full FE adjacency is the graph,
        # not the subset of nonzero values in an elastic tangent.
        self.m=P.Mat().createAIJ(size=a.shape,csr=(self.ia,self.ja,a.data),comm=P.COMM_SELF)
        self.k=P.KSP().create(P.COMM_SELF)
        try:
            self.m.setOption(P.Mat.Option.NEW_NONZERO_LOCATION_ERR,True)
            self.k.setOperators(self.m);self.k.setType('preonly')
            pc=self.k.getPC();pc.setType('lu');pc.setFactorSolverType('mumps')
            self.k.setErrorIfNotConverged(True)
            self.k.setUp()
        except BaseException:
            self.close()
            raise

    def refresh(self,a):
        a=a.tocsr(copy=False);a.sum_duplicates();a.sort_indices()
        if (a.shape!=self.m.getSize() or not np.array_equal(a.indptr,self.ia)
                or not np.array_equal(a.indices,self.ja)):
            raise ValueError('Tangent graph changed during fixed-graph Newton')
        self.m.setValuesCSR(self.ia,self.ja,a.data,addv=P.InsertMode.INSERT_VALUES)
        self.m.assemble()
        self.k.setUp()

@dataclass
class Telemetry:
    tangent_builds:int=0
    tangent_setup_s:float=0.
    lagged_corrections:int=0
    lagged_retries:int=0

class OptimizedModel(Model):
    def __init__(self,m,law,*,mode='reuse',ratio=.45,max_lag=4):
        super().__init__(m,law)
        if mode not in ('reuse','lagged') or not (0<ratio<1) or max_lag<1:
            raise ValueError('Invalid Newton strategy')
        self.mode,self.ratio,self.max_lag=mode,ratio,max_lag
        self.tangent_factor=None
        self.telemetry=Telemetry()

    def close(self):
        if self.tangent_factor is not None:
            self.tangent_factor.close()
            self.tangent_factor=None

    def snapshot(self):return asdict(self.telemetry)

    def fresh(self,ct,work):
        m=self.m
        Ct=self.T.T@ct@self.T if self.ncomp!=6 else ct
        k=self.stiffness(Ct)
        a=k[m.free][:,m.free]
        t=perf_counter()
        if self.tangent_factor is None:self.tangent_factor=PersistentTangent(a)
        else:self.tangent_factor.refresh(a)
        self.telemetry.tangent_setup_s+=perf_counter()-t
        self.telemetry.tangent_builds+=1;work.factors_tangent+=1

    def line(self,u,du,old,res,work):
        m=self.m
        for j in range(16):
            beta=.5**j
            un=u+beta*du
            candidate=self.update(un,old,work)
            fn=self.force(candidate[0])
            rn=np.linalg.norm(fn[m.free])
            if np.isfinite(rn) and rn<=(1-1e-4*beta)*res:
                return un,candidate,rn,j
        return None

    def direction(self,f):
        m=self.m
        du=np.zeros(m.ndof)
        du[m.free]=self.tangent_factor.solve(-f[m.free])
        return du

    def nonlinear(self,a,old,u0,work,rtol=2e-9,elastic_factor=None):
        if elastic_factor is not None:
            return super().nonlinear(a,old,u0,work,rtol,elastic_factor)
        m=self.m; u=u0.copy()
        carry=None
        want_fresh=True
        since=0
        for it in range(60):
            exact=self.mode=='reuse'
            if exact or carry is None:
                s,z,local,ct=self.update(u,old,work,need_tangent=exact)
            else:
                s,z,local,ct=carry
            f=self.force(s)
            if not np.isfinite(f).all() or (ct is not None and not np.isfinite(ct).all()):
                raise RuntimeError(f'Newton material update failed at a={a:.6g}, local residual={local:.2e}')
            res=float(np.linalg.norm(f[m.free]))
            if res<=rtol*max(1.,np.linalg.norm(f[m.fixed])):
                return u,s,z,res,local
            fresh=exact or want_fresh
            if fresh:
                if ct is None:
                    _,_,_,ct=self.update(u,old,work,need_tangent=True)
                    if not np.isfinite(ct).all():raise RuntimeError('GTN/Perzyna tangent not finite')
                self.fresh(ct,work);since=0
            cand=self.line(u,self.direction(f),old,res,work)
            if cand is None and not fresh:
                # Restore ordinary full Newton at this same iterate and old state.
                self.telemetry.lagged_retries+=1
                _,_,_,ct=self.update(u,old,work,need_tangent=True)
                if not np.isfinite(ct).all():raise RuntimeError('Fresh fallback tangent not finite')
                self.fresh(ct,work);since=0;fresh=True
                cand=self.line(u,self.direction(f),old,res,work)
            if cand is None:
                raise RuntimeError(f'Newton line search stalled at a={a:.7g}, residual={res:.3e}')
            u,carry,rn,j=cand
            work.global_newton_updates+=1
            if not fresh:self.telemetry.lagged_corrections+=1;since+=1
            want_fresh=(rn>self.ratio*res or j>0 or since>=self.max_lag)
        raise RuntimeError(f'Newton global iteration cap at a={a:.7g}')
