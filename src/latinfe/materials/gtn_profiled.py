"""Lossless elastic-window packing and optional return-map initialization."""
from dataclasses import dataclass,asdict
from time import perf_counter
import numpy as np
from latinfe.materials.gtn import PHI_TOL, ROOT_TOL
from latinfe.materials.gtn_mixed import MixedGTN

@dataclass
class LocalStats:
    local_seconds:float=0.
    candidate_steps:int=0
    excluded_steps:int=0
    packed_steps:int=0
    padded_steps:int=0
    plastic_returns:int=0
    plastic_iterations:int=0
    batched_lane_iterations:int=0
    warm_candidates:int=0
    warm_accepted:int=0
    cold_replays:int=0

class ProfiledMixedGTN(MixedGTN):
    MODES=('baseline','filter','warm')
    def __init__(self,law,mode,**kw):
        super().__init__(law,**kw)
        if mode not in self.MODES: raise ValueError(mode)
        self.mode=mode
        self.reset()

    def reset(self):
        self.stats=LocalStats()
        self.start_window()

    def start_window(self):
        self.seeds=None

    def snapshot(self):
        return asdict(self.stats)

    def history(self,old,q):
        start=perf_counter()
        stats=self.stats
        eps=np.ascontiguousarray(q @ self.Hinv.T)
        nt,ng,_=eps.shape
        stats.candidate_steps+=nt*ng
        if self.mode=='baseline':
            idx=np.arange(ng)
        else:
            ss,phi=map(np.asarray,self.eff.frozen(old,eps))
            # Strict cushion for roundoff only. Any doubtful point remains active.
            idx=np.flatnonzero(~np.all(phi<=PHI_TOL-1e-12,axis=0))
            ss=ss.copy()
            zz=np.broadcast_to(old,(nt,*old.shape)).copy()
            rr=np.zeros((nt,ng))
        n=len(idx)
        stats.excluded_steps+=nt*(ng-n)
        if n:
            width=ng if self.mode=='baseline' else min(ng,max(16,1<<(n-1).bit_length()))
            take=np.pad(idx,(0,width-n),mode='edge')
            args=(old[take],eps[:,take])
            has_seed=self.mode=='warm' and self.seeds is not None
            if has_seed:
                warm=self.seeds[:,take]
                stats.warm_candidates+=int(np.isfinite(warm[:,:n,0]).sum())
                data=tuple(map(np.asarray,self.eff.point_warm(*args,warm)))
            else:
                data=tuple(map(np.asarray,self.eff.point_diag(*args)))

            def account(counts,mask,accepted):
                stats.packed_steps+=nt*width
                stats.padded_steps+=nt*(width-n)
                stats.batched_lane_iterations+=width*int(counts.max(axis=1).sum())
                stats.plastic_iterations+=int(np.sum(counts[:,:n],where=mask[:,:n]))
                stats.warm_accepted+=int(accepted[:,:n].sum())

            p,z,r,x,active,it,accepted=data
            account(it,active,accepted)
            if has_seed and (not np.isfinite(z).all() or np.any(r>=ROOT_TOL)):
                stats.cold_replays+=1
                p,z,r,x,active,it,accepted=map(np.asarray,self.eff.point_diag(*args))
                account(it,active,accepted)
            stats.plastic_returns+=int(active[:,:n].sum())
            if self.mode=='baseline':
                ss,zz,rr=p,z,r
            else:
                ss[:,idx]=p[:,:n];zz[:,idx]=z[:,:n];rr[:,idx]=r[:,:n]
            if self.mode=='warm':
                seeds=np.full((nt,ng,5),np.nan)
                seeds[:,idx]=x[:,:n]
                self.seeds=seeds
        elif self.mode=='warm':
            self.seeds=None
        e=(q+zz[:,:,:6] @ self.C.T) @ self.inv_sum.T
        stats.local_seconds+=perf_counter()-start
        return ss,zz,rr,e
