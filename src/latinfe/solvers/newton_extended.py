"""Safeguarded cross-increment Newton + alternative GTN batches.

All global trials integrate from the same immutable increment-entry state.
Only accepted line-search iterates update the numerical root seed.
"""
from dataclasses import dataclass,asdict
from time import perf_counter
import numpy as np
from latinfe.solvers.newton import OptimizedModel,Telemetry
from latinfe.fem import Model

@dataclass
class ExtendedTelemetry(Telemetry):
    crossed_first:int=0
    cross_retries:int=0
    candidates:int=0
    active:int=0
    lanes:int=0
    root_iterations:int=0
    seeds:int=0
    root_retries:int=0
    local_s:float=0.

class ExtendedModel(OptimizedModel):
    def __init__(self,m,law,*,cross=False,material='reference',ratio=.45,max_lag=4):
        super().__init__(m,law,mode='lagged',ratio=ratio,max_lag=max_lag)
        if material not in ('reference','dense-cold','dense-warm','pack-cold','pack-warm'):
            raise ValueError(material)
        if material!='reference' and not hasattr(law,'newton_mask'):
            raise ValueError('Packed/warm roots require GTN')
        self.cross,self.material=cross,material
        self.telemetry=ExtendedTelemetry()
        self._root_seed=None
        self._last_roots=None
        self._age=0
        self._carry_usable=False
        self._empty_seed=np.full((self.ng,5),np.nan)

    def _batched_return(self,e,z,seed,need_tangent,assume_active):
        result=tuple(map(np.asarray,self.law.newton_return(e,z,seed,need_tangent,assume_active)))
        failed=np.flatnonzero(result[6])
        if len(failed):
            # Host-side branch: putting cold fallback under a vmapped cond
            # risks executing it even on all successful warm lanes. Reuse
            # the already compiled shape for the (rare) cold replay.
            other=tuple(map(np.asarray,self.law.newton_return(e,z,np.full_like(seed,np.nan),
                                                               need_tangent,assume_active)))
            result=tuple(v.copy() if j!=6 else v for j,v in enumerate(result))
            for j in (0,1,2,3,7):result[j][failed]=other[j][failed]
            result[4][failed]+=other[4][failed]
        return result

    def update(self,u,z,work,need_tangent=False):
        if self.material=='reference':return super().update(u,z,work,need_tangent)
        t=perf_counter();work.constitutive_batches+=1
        e=self.strain(u)
        seed=self._root_seed if self._root_seed is not None and self.material.endswith('warm') else self._empty_seed
        self.telemetry.candidates+=self.ng
        if self.material.startswith('pack'):
            s0,mask=map(np.asarray,self.law.newton_mask(e,z))
            ids=np.flatnonzero(mask); n=len(ids)
            s=s0.copy() if n else s0; zz=z.copy() if n else z; roots=self._empty_seed.copy()
            ct=np.broadcast_to(self.law.C,(self.ng,6,6)).copy() if need_tangent else None
            res=0.
            if n:
                size=max(128,1<<(n-1).bit_length())
                if size>self.ng:size=self.ng
                lanes=np.pad(ids,(0,size-n),constant_values=ids[-1])
                o,zin,err,x,it,use,retry,co=self._batched_return(
                    e[lanes],z[lanes],seed[lanes],need_tangent,True)
                s[ids]=o[:n];zz[ids]=zin[:n];roots[ids]=x[:n];res=float(np.max(err[:n]))
                if need_tangent:ct[ids]=co[:n]
                self.telemetry.lanes+=size
                self.telemetry.root_iterations+=int(it[:n].sum())
                self.telemetry.seeds+=int(use[:n].sum());self.telemetry.root_retries+=int(retry[:n].sum())
        else:
            s,zz,err,roots,it,use,retry,ct=self._batched_return(
                e,z,seed,need_tangent,False)
            n=int(np.sum(np.isfinite(roots[:,0])));res=float(np.max(err))
            if not need_tangent:ct=None
            self.telemetry.lanes+=self.ng
            self.telemetry.root_iterations+=int(it.sum())
            self.telemetry.seeds+=int(use.sum());self.telemetry.root_retries+=int(retry.sum())
        self.telemetry.active+=n
        self._last_roots=roots
        self.telemetry.local_s+=perf_counter()-t
        return s,zz,res,ct

    def line(self,u,du,old,res,work):
        cand=super().line(u,du,old,res,work)
        if cand is not None:self._root_seed=self._last_roots
        return cand

    def nonlinear(self,a,old,u0,work,rtol=2e-9,elastic_factor=None):
        self._root_seed=self._last_roots=None
        if elastic_factor is not None:
            return Model.nonlinear(self,a,old,u0,work,rtol,elastic_factor)
        m=self.m; u=u0.copy(); carry=None
        since=self._age if self.cross else 0
        can_cross=self.cross and self._carry_usable and self.tangent_factor is not None and since<self.max_lag
        want_fresh=not can_cross
        for it in range(60):
            if carry is None:
                s,z,local,ct=self.update(u,old,work)
                self._root_seed=self._last_roots
            else:
                s,z,local,ct=carry
            f=self.force(s)
            if not np.isfinite(f).all():
                raise RuntimeError(f'Newton material update failed at a={a:.6g}, local residual={local:.2e}')
            res=float(np.linalg.norm(f[m.free]))
            if res<=rtol*max(1.,np.linalg.norm(f[m.fixed])):
                # A bad last contraction still forces a fresh start next time.
                self._carry_usable=not want_fresh
                self._age=since
                return u,s,z,res,local
            fresh=want_fresh
            if fresh:
                _,_,_,ct=self.update(u,old,work,need_tangent=True)
                if not np.isfinite(ct).all():raise RuntimeError('Fresh tangent not finite')
                self._root_seed=self._last_roots
                self.fresh(ct,work);since=0
            elif it==0:
                self.telemetry.crossed_first+=1
            cand=self.line(u,self.direction(f),old,res,work)
            if cand is None and not fresh:
                self.telemetry.lagged_retries+=1
                self.telemetry.cross_retries+=int(it==0)
                _,_,_,ct=self.update(u,old,work,need_tangent=True)
                if not np.isfinite(ct).all():raise RuntimeError('Fresh fallback tangent not finite')
                self._root_seed=self._last_roots
                self.fresh(ct,work);since=0;fresh=True
                cand=self.line(u,self.direction(f),old,res,work)
            if cand is None:
                raise RuntimeError(f'Newton line search stalled at a={a:.7g}, residual={res:.3e}')
            u,carry,rn,j=cand
            work.global_newton_updates+=1
            if not fresh:self.telemetry.lagged_corrections+=1;since+=1
            want_fresh=(rn>self.ratio*res or j>0 or since>=self.max_lag)
        raise RuntimeError(f'Newton global iteration cap at a={a:.7g}')
