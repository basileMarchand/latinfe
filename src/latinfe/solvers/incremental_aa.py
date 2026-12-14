"""Optional conventional displacement-only fixed point with AA (not windowed LATIN)."""
import numpy as np
from latinfe.fem import Model
from latinfe.solvers.anderson import Anderson


class IncrementalAA(Model):
    """Fixed elastic SPD preconditioner, damped, with the same AA rejection rule as LATIN.

    The physical state remains state_n for every global evaluation.
    Only at converged equilibrium is the trial constitutive state returned.
    """
    def __init__(self,m,law,depth=5,omega=.60,growth=1.15,maxit=650):
        super().__init__(m,law)
        self.depth=depth; self.omega=omega; self.growth=growth; self.maxit=maxit
        self.sweeps=self.rhs=self.rejects=self.attempts=0

    def nonlinear(self,a,old,u0,work,rtol=2e-9,elastic_factor=None):
        if elastic_factor is None:
            raise ValueError('Fixed elastic preconditioner required')
        m=self.m; u=u0.copy()
        aa=Anderson(self.depth) if self.depth else None
        fallback=None; prev=np.inf
        for k in range(1,self.maxit+1):
            self.sweeps+=1
            s,z,local,_=self.update(u,old,work,False)
            f=self.force(s)
            eq=float(np.linalg.norm(f[m.free]))
            merit=eq/max(1.,np.linalg.norm(f[m.fixed]))
            ok=np.isfinite(f).all() and np.isfinite(z).all() and np.isfinite(local) and local<=2e-9
            if fallback is not None:
                if not ok or not np.isfinite(merit) or merit>self.growth*prev:
                    self.rejects+=1; u[m.free]=fallback; fallback=None; aa.reset()
                    continue
                fallback=None
            if not ok:
                raise RuntimeError(f'Incremental-AA failed return at a={a:.6g}, sweep={k}, err={local:.2e}')
            if merit<=rtol:
                return u,s,z,eq,local
            du=-self.omega*elastic_factor.solve(f[m.free]);self.rhs+=1
            if aa is None:
                u[m.free]+=du
            else:
                base,q=aa.propose(u[m.free],du)
                u[m.free]=base
                if q is not None and k<self.maxit:
                    self.attempts+=1; fallback=base; prev=merit; u[m.free]=q
            work.global_newton_updates+=1
        raise RuntimeError(f'Incremental-AA cap at a={a:.6g}, {self.maxit} sweeps, equilibrium={merit:.2e}')
