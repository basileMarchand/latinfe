"""Small-memory, metric-weighted Type-II Anderson iteration."""
from collections import deque
import numpy as np

class Anderson:
    def __init__(self,depth,metric=lambda x:x,*,ridge=1e-10,step_cap=30.):
        if not isinstance(depth,int) or depth<1 or ridge<=0 or step_cap<=0:
            raise ValueError('Invalid Anderson parameters')
        self.history=deque(maxlen=depth+1)
        self.metric=metric
        self.ridge=ridge
        self.step_cap=step_cap

    def reset(self):
        self.history.clear()

    def propose(self,q,f):
        """Return (relaxed fixed-point update, optional extrapolated update)."""
        g=q+f
        # The caller may reuse q; history owns the arrays retained here.
        self.history.append((g,f.copy(),self.metric(f).ravel().copy()))
        if len(self.history)<2:
            return g,None
        gv,_,fw=zip(*self.history)
        D=np.diff(np.asarray(fw),axis=0)
        scale=np.linalg.norm(D,axis=1).max()
        if not np.isfinite(scale) or scale<=np.finfo(float).tiny:
            self.reset()
            return g,None
        D/=scale
        normal=D@D.T
        normal.flat[::len(D)+1]+=self.ridge
        coef=np.linalg.solve(normal,D@(fw[-1]/scale))
        d=np.tensordot(coef,np.diff(np.asarray(gv),axis=0),axes=(0,0))
        candidate=g-d
        if (not np.isfinite(candidate).all() or
                np.linalg.norm(self.metric(d).ravel())>self.step_cap*np.linalg.norm(fw[-1])):
            self.reset()
            return g,None
        return g,candidate
