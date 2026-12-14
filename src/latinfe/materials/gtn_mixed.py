from dataclasses import replace
import numpy as np
from latinfe.materials.gtn import GTN, DEV, VOL

class MixedGTN:
    """Physical GTN parameters, with effective elastic tensor for the mixed stage."""
    def __init__(self,law,hdev=.5,hvol=1.):
        if hdev<=0 or hvol<=0:
            raise ValueError('Search directions must be positive')
        mat=law.p
        G=mat.E/(2*(1+mat.nu)); K=mat.E/(3*(1-2*mat.nu))
        self.H=3*K*hvol*VOL+2*G*hdev*DEV
        self.Hinv=np.linalg.inv(self.H)
        self.inv_sum=np.linalg.inv(law.C+self.H)
        self.C=law.C.copy()
        Ge=G*hdev/(1+hdev); Ke=K*hvol/(1+hvol)
        Ee=9*Ke*Ge/(3*Ke+Ge); nue=(3*Ke-2*Ge)/(2*(3*Ke+Ge))
        self.eff=GTN(replace(mat,E=Ee,nu=nue))
    def start_window(self):
        pass
    def history(self,old,q):
        s,z,r=map(np.asarray,self.eff.point_history(old,q @ self.Hinv.T))
        e=(q+z[:,:,:6] @ self.C.T) @ self.inv_sum.T
        return s,z,r,e
