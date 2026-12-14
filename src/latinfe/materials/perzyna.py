"""Original JAXMAT Perzyna radial update, adapted to the cylindrical benchmark."""
from dataclasses import dataclass,replace
from time import perf_counter
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as j
import numpy as np
from jaxmat.materials.elasticity import LinearElasticIsotropic
from jaxmat.materials.elastoplasticity import InternalState
from jaxmat.tensors import SymmetricTensor2
from jaxmat.materials.plastic_surfaces import vonMises
from latinfe.materials.jaxmat_perzyna import J2Perzyna
from latinfe.mandel import I,VOL,DEV

@dataclass(frozen=True)
class Parameters:
    E:float=210000.
    nu:float=.30
    Y0:float=250.
    H:float=15000.
    sigma_ref:float=100.
    rate:float=.02
    exponent:float=2.
    dt:float=.1

class Perzyna:
    def __init__(self,p=Parameters()):
        if not (p.E>0 and -1<p.nu<.5 and p.H>=0 and min(p.Y0,p.sigma_ref,p.rate,p.dt)>0):
            raise ValueError('Non-physical Perzyna parameters')
        self.p=p
        G=p.E/(2*(1+p.nu)); K=p.E/(3*(1-2*p.nu))
        self.C=3*K*VOL+2*G*DEV
        self.law=law=J2Perzyna(LinearElasticIsotropic(E=p.E,nu=p.nu),p.Y0,p.H,p.sigma_ref,p.rate,p.exponent)
        basis=np.zeros((6,3,3))
        for i in range(3):basis[i,i,i]=1.
        for i,(a,b) in enumerate(((0,1),(0,2),(1,2)),3):basis[i,a,b]=basis[i,b,a]=1./np.sqrt(2.)
        basis=j.asarray(basis);C=j.asarray(self.C)
        def tensor(v): return SymmetricTensor2(tensor=j.einsum('a,aij->ij',v,basis))
        def mandel(t): return j.einsum('aij,ij->a',basis,t.tensor)
        def one(e,z):
            trial=tensor(C@(e-z[:6]))
            internal=InternalState(p=z[6],epsp=tensor(z[:6]))
            sig,new=law.radial(trial,internal,p.dt,law.elasticity.mu)
            s=mandel(sig);nxt=j.concatenate((mandel(new.epsp),j.reshape(new.p,(1,))))
            dp=new.p-z[6]
            f=vonMises()(sig)-p.Y0-p.H*new.p
            residual=j.abs(dp-p.dt*p.rate*(j.maximum(f,0.)/p.sigma_ref)**p.exponent)
            return s,nxt,residual
        def aux(e,z):
            s,out,err=one(e,z)
            return s,(s,out,err)
        def timeline(z,history):
            def step(old,e):
                s,new,r=one(e,old)
                return new,(s,new,r)
            return jax.lax.scan(step,z,history)[1]
        def yield_gap(s,z):
            return vonMises()(tensor(s))-p.Y0-p.H*z[6]
        self.evaluate=jax.jit(jax.vmap(one))
        self.tangent=jax.jit(jax.vmap(jax.jacfwd(aux,has_aux=True)))
        self.phi=jax.jit(jax.vmap(yield_gap))
        self.point_history=jax.jit(jax.vmap(timeline,in_axes=(0,1),out_axes=(1,1,1)))

    def initial(self,n):return np.zeros((n,7))

class MixedPerzyna:
    """Exact mixed local stage via harmonic elastic/search stiffness."""
    def __init__(self,law,hdev=.5,hvol=1.):
        if hdev<=0 or hvol<=0:raise ValueError('Positive search directions required')
        p=law.p
        G=p.E/(2*(1+p.nu));K=p.E/(3*(1-2*p.nu))
        self.H=3*K*hvol*VOL+2*G*hdev*DEV
        self.Hinv=np.linalg.inv(self.H)
        self.C=law.C.copy()
        self.inv_sum=np.linalg.inv(law.C+self.H)
        Ge=G*hdev/(1+hdev);Ke=K*hvol/(1+hvol)
        self.eff=Perzyna(replace(p,E=9*Ke*Ge/(3*Ke+Ge),nu=(3*Ke-2*Ge)/(2*(3*Ke+Ge))))
        self.local_seconds=0.
        self.local_submissions=0

    def start_window(self):pass

    def history(self,old,q):
        t=perf_counter()
        s,z,r=map(np.asarray,self.eff.point_history(old,q@self.Hinv.T))
        e=(q+z[:,:,:6]@self.C.T)@self.inv_sum.T
        self.local_seconds+=perf_counter()-t
        self.local_submissions+=q.shape[0]*q.shape[1]
        return s,z,r,e
