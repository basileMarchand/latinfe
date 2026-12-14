"""LATIN global iteration and Anderson safeguard, independent of concrete material laws."""
import numpy as np
from scipy import sparse
from latinfe.fem import Factor
from latinfe.solvers.anderson import Anderson

class Latin:
    def __init__(self,model,mixed,omega,anderson_depth=0,anderson_growth=1.15,*,reject_merit_growth=True,observer=None):
        if not (0<omega<=1.):
            raise ValueError('Relaxation must be in (0,1]')
        self.model=model;self.x=mixed;self.omega=omega
        m=model.m
        H=mixed.H
        k=model.stiffness(model.T.T @ H @ model.T)
        self.factor=Factor(k[m.free][:,m.free])
        modes=getattr(m,'load_modes',None)
        if modes is None:
            self.unit=m.unit.copy()
            self.unit[m.free]=self.factor.solve(-(k@self.unit)[m.free])
        else:
            self.unit=modes.copy()
            self.unit[:,m.free]=self.factor.batch(np.ascontiguousarray(-(k@self.unit.T)[m.free])).T
        width=m.ed.shape[1]
        b=np.einsum('af,egfj->egaj',model.T,m.B,optimize=True).reshape(model.ng,6,width)
        ed=np.repeat(m.ed,model.nq,axis=0)
        self.B=sparse.coo_matrix((b.ravel(),(np.repeat(np.arange(6*model.ng),width),
                     np.broadcast_to(ed[:,None,:],b.shape).ravel())),
                     shape=(6*model.ng,m.ndof)).tocsr()
        self.B.eliminate_zeros()
        self.W=np.repeat(m.wg,6)
        self.aa=None
        self.aa_growth=anderson_growth
        self.reject_merit_growth=bool(reject_merit_growth)
        self.observer=observer
        self.aa_attempts=self.aa_rejects=0
        if anderson_depth:
            eig,V=np.linalg.eigh(H)
            Hinvhalf=(V/np.sqrt(eig))@V.T
            wg=np.sqrt(m.wg)[None,:,None]
            self.aa=Anderson(anderson_depth,lambda x: (x@Hinvhalf)*wg)
    def close(self):self.factor.close()
    def forces(self,s):
        return (self.B.T @ (s.reshape(len(s),-1)*self.W).T).T
    def eps(self,u):
        return (self.B @ u.T).T.reshape(len(u),self.model.ng,6)

    def iterate(self,a,z,u_el,s_el,tol,maxit,log=None):
        m=self.model.m;H=self.x.H;Y0=self.model.law.p.Y0
        q=s_el-self.eps(u_el) @ H.T
        q=np.ascontiguousarray(q)
        self.x.start_window()
        aa=self.aa
        if aa is not None: aa.reset()
        fallback=None
        prev_merit=np.inf
        for k in range(1,maxit+1):
            u=a[:,None]*self.unit if self.unit.ndim==1 else a@self.unit
            rhs=-self.forces(q)[:,m.free]
            u[:,m.free]+=self.factor.batch(np.ascontiguousarray(rhs.T)).T
            e=self.eps(u)
            s=e @ H.T+q
            sh,z_h,r,eh=self.x.history(z,s+e @ H.T)
            valid=np.isfinite(sh).all() and np.isfinite(z_h).all() and np.isfinite(r).all() and np.max(r)<=2e-9
            eq=gap=np.inf
            if valid:
                ff=self.forces(sh)
                eq=float((np.linalg.norm(ff[:,m.free],axis=1)/
                    np.maximum(1.,np.linalg.norm(ff[:,m.fixed],axis=1))).max())
                gap=max(float(np.linalg.norm(eh-e,axis=-1).max()*self.model.law.p.E),
                        float(np.linalg.norm(sh-s,axis=-1).max()))/Y0
            merit=max(eq,gap)
            aa_trial=fallback is not None
            invalid=not valid or not np.isfinite(merit)
            exceeds=aa_trial and not invalid and merit>self.aa_growth*prev_merit
            rejected=aa_trial and (invalid or (self.reject_merit_growth and exceeds))
            if self.observer is not None:
                self.observer(dict(sweep=k,rhs=len(a),eq=eq,gap=gap,merit=merit,
                    previous_merit=prev_merit if aa_trial else None,aa_trial=aa_trial,
                    invalid=invalid,exceeds_growth=exceeds,rejected=rejected))
            if fallback is not None:
                if rejected:
                    self.aa_rejects+=1
                    if log is not None: log(k,eq,gap)
                    q,checkpoint=fallback
                    if hasattr(self.x,'seeds'): self.x.seeds=checkpoint
                    fallback=None
                    aa.reset()
                    continue
                fallback=None
            if not valid:
                raise RuntimeError(f'Material local LATIN inadmissible at iteration {k}: {np.max(r):.2e}')
            if log is not None:log(k,eq,gap)
            if merit<=tol:
                return sh,z_h,k,eq,gap,float(r.max())
            f=self.omega*(sh-eh @ H.T-q)
            if aa is None:
                q+=f
            else:
                base,tentative=aa.propose(q,f)
                q=base
                if tentative is not None and k<maxit:
                    self.aa_attempts+=1
                    fallback=(base,getattr(self.x,'seeds',None))
                    prev_merit=merit
                    q=tentative
        raise RuntimeError(f'LATIN failed after {maxit} iterations: equilibrium={eq:.3e}, gap={gap:.3e}')
