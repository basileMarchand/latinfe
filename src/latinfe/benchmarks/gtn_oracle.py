"""Independent tensor-form implicit GTN reference, scipy.optimize.root (MINPACK).

No material routine of LATIN/JAX is run until the separately serialized
histories are complete. Units MPa, strain. Tension-positive mean stress.
"""
import argparse
import csv
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.special import ndtr

I = np.eye(3)
SQ2 = np.sqrt(2.)

@dataclass(frozen=True)
class Parameters:
    E: float = 210000.
    nu: float = .30
    Y0: float = 250.
    H: float = 3000.
    q1: float = 1.5
    q2: float = 1.
    q3: float = 2.25
    f0: float = .018
    fc: float = .05
    ff: float = .18
    fN: float = .035
    eN: float = .045
    sN: float = .017

def vec(A):
    return np.array([A[0,0], A[1,1], A[2,2], A[0,1], A[0,2], A[1,2]])

def tensor(v):
    a,b,c,d,e,f=v
    return np.array([[a,d,e], [d,b,f], [e,f,c]])

def mandel(A):
    return vec(A)*np.array([1.,1.,1.,SQ2,SQ2,SQ2])

def dev(T):
    return T-np.trace(T)/3*I

def mise(T):
    return np.sqrt(1.5*np.sum(dev(T)**2))

class Oracle:
    def __init__(self,p=Parameters()):
        self.p=p
        self.G=p.E/(2*(1+p.nu))
        self.K=p.E/(3*(1-2*p.nu))

    def C(self,T):
        return 2*self.G*dev(T)+self.K*np.trace(T)*I

    def phi_flow(self,stress,pm,f):
        # Work in MPa. This independent routine deliberately has no clipping.
        p=self.p
        Y=p.Y0+p.H*pm
        fs=f+max(0,f-p.fc)*((1/p.q1-p.fc)/(p.ff-p.fc)-1)
        arg=p.q2*np.trace(stress)/(2*Y)
        den=2*p.q1*fs
        return ((mise(stress)/Y)**2 + den*np.cosh(arg) - 1 - p.q3*fs**2,
                3*dev(stress)/Y**2 + den*np.sinh(arg)*p.q2/(2*Y)*I)

    def advance(self,eps_argument,old,chi=None):
        ep,p_old,f_old=old
        p=self.p
        scale=p.Y0
        # For a fixed strain, strain argument is its total tensor. For a
        # prescribed stress triaxiality only deviatoric strain is prescribed.
        if chi is not None:
            etr=self.C(eps_argument-ep)
            e_vol=np.trace(ep)/3+chi*mise(etr)/(3*self.K)
            trial_strain=eps_argument+e_vol*I
        else:
            trial_strain=eps_argument
        trial=self.C(trial_strain-ep)
        if self.phi_flow(trial,p_old,f_old)[0]<=0:
            return trial_strain, trial, old, 0.
        x0=np.r_[vec(trial)/scale,0.,0.,f_old]
        if chi is not None:
            x0=np.r_[x0, e_vol*self.K/scale]

        def residual(x, return_state=False):
            stress=tensor(x[:6])*scale
            dl=x[6]*scale
            dp,f=x[7:9]
            pm=p_old+dp
            eps=eps_argument+x[9]*scale/self.K*I if chi is not None else eps_argument
            phi,N=self.phi_flow(stress,pm,f)
            dep=dl*N
            if return_state:
                return eps,stress,(ep+dep,pm,f)
            nuc=p.fN*(ndtr((pm-p.eN)/p.sN)-ndtr((p_old-p.eN)/p.sN))
            plastic_work=np.sum(stress*dep)
            r=np.r_[vec(stress-self.C(eps-ep-dep))/scale, phi,
                    dp-plastic_work/((1-f)*(p.Y0+p.H*pm)),
                    f-f_old-(1-f)*np.trace(dep)-nuc]
            if chi is not None:
                r=np.r_[r,(np.trace(stress)/3-chi*mise(stress))/scale]
            return r

        x=root(residual,x0,method='hybr',options={'xtol':2e-12}).x
        err=float(np.max(np.abs(residual(x))))
        if err>1e-10 or x[6]<-1e-12 or x[7]<-1e-12 or not 0<x[8]<p.ff:
            raise RuntimeError(f'GTN oracle invalid: {x}, residual {err}')
        return *residual(x,return_state=True),err

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def generate(oracle,chi,angle,step,max_steps,f_stop):
    m=np.array([np.cos(angle),np.sin(angle),0.])
    # Deviatoric log-free small-strain tensor with off-diagonal entries for
    # nonzero angle. This changes neither prescribed triaxiality nor f.
    N=1.5*np.outer(m,m)-.5*I
    ans=[]
    old=(np.zeros((3,3)),0.,oracle.p.f0)
    for k in range(1,max_steps+1):
        eps,s,old,err=oracle.advance(k*step*N,old,chi)
        ans.append((mandel(eps),mandel(s),np.r_[mandel(old[0]),old[1:]],err))
        if old[2]>=f_stop:
            break
    if len(ans)==max_steps and old[2]<f_stop:
        raise RuntimeError(f'target porosity not reached at triaxiality {chi}')
    return tuple(np.asarray(x) for x in zip(*ans))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('resultats'))
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    p=Parameters()
    independent=Oracle(p)
    cases=[(1/3,0.),(1.,.37),(2.,.61)]
    histories=[]
    for chi,angle in cases:
        for step in (.0004,.0002):
            print(f"Référence GTN: T={chi:.5g}, delta={step}",flush=True)
            histories.append((chi,angle,step,generate(independent,chi,angle,step,4000,.056)))
    # Serialize the untouched independent solutions before importing the prototype.
    np.savez_compressed(a.out/'gtn_oracle_chargements.npz',**{
        f'{field}_{i}':A
        for i,(*_, aaa) in enumerate(histories) for field,A in zip(('strain','stress','state','residual'),aaa)
    })
    import scipy
    import jax
    from latinfe.materials.gtn import GTN, Parameters as TestParams
    law=GTN(TestParams(**asdict(p)))
    rows=[]
    summary=[]
    for chi,angle,step,(eps,s,z,oracle_res) in histories:
        sx,zx,rr=map(np.asarray,law.point_history(law.initial(1),eps[:,None,:]))
        sx,zx=sx[:,0,:],zx[:,0,:]
        rr=rr[:,0]
        tx=np.array([np.trace(tensor(v/np.array([1.,1.,1.,SQ2,SQ2,SQ2])))/3 /
                     mise(tensor(v/np.array([1.,1.,1.,SQ2,SQ2,SQ2]))) for v in sx])
        ix=np.flatnonzero(z[:,7]>p.fc)
        assert ix.size and ix[0]>0
        assert np.isfinite(sx).all() and np.isfinite(zx).all()
        delta=(abs(sx-s).max(),abs(zx[:,:6]-z[:,:6]).max(),abs(zx[:,6]-z[:,6]).max(),abs(zx[:,7]-z[:,7]).max())
        assert delta[0]<=2e-5 and max(delta[1:])<=2e-8, (chi,step,delta)
        assert abs(tx-chi).max()<2e-8
        # Directional check using the independent tensor return at fixed strains
        # and a common old state. Exclude the coalescence kink for tangent checks.
        D=np.array([[.4,.15,0.],[.15,-.1,.07],[0.,.07,.2]])
        tol_fd=1e-8
        tangent_rel=[]
        for k in (ix[0]//2, (ix[0]+len(eps))//2):
            zold=(tensor(z[k-1,:6]/np.array([1.,1.,1.,SQ2,SQ2,SQ2])),z[k-1,6],z[k-1,7])
            total=tensor(eps[k]/np.array([1.,1.,1.,SQ2,SQ2,SQ2]))
            _,up,_,_=independent.advance(total+tol_fd*D,zold)
            _,um,_,_=independent.advance(total-tol_fd*D,zold)
            t_fd=mandel(up-um)/(2*tol_fd)
            ct,_=law.tangent(eps[k:k+1],z[k-1:k])
            t_jax=np.asarray(ct[0])@mandel(D)
            tangent_rel.append(float(np.linalg.norm(t_jax-t_fd)/np.linalg.norm(t_fd)))
        assert max(tangent_rel)<1e-5
        row=dict(triaxiality=chi,rotation_rad=angle,step_deviatoric_axial=step,steps=len(eps),
          coalescence_first_step=int(ix[0])+1, f_before=float(z[ix[0]-1,7]),f_after=float(z[ix[0],7]),
          f_end=float(z[-1,7]),kappa_end=float(z[-1,6]), max_stress_error_mpa=float(delta[0]),
          max_epsp_error=float(delta[1]), max_kappa_error=float(delta[2]), max_f_error=float(delta[3]),
          max_triaxiality_error=float(abs(tx-chi).max()), minpack_residual_max=float(oracle_res.max()),
          prototype_residual_max=float(rr.max()), directional_tangent_relative_max=max(tangent_rel),strain_sha256=digest(eps))
        summary.append(row); print(row,flush=True)
        for k in range(len(eps)):
            r=dict(triaxiality=chi,rotation_rad=angle,dstrain=step,step=k+1,scipy_f=z[k,7],jax_f=zx[k,7],
                   scipy_kappa=z[k,6],jax_kappa=zx[k,6],scipy_residual=oracle_res[k],jax_residual=rr[k],
                   triaxiality_jax=tx[k])
            for i,n in enumerate(('xx','yy','zz','xyM','xzM','yzM')):
                r[f'epsilon_{n}']=eps[k,i]
                r[f'scipy_stress_{n}_MPa']=s[k,i]
                r[f'jax_stress_{n}_MPa']=sx[k,i]
                r[f'scipy_plastic_strain_{n}']=z[k,i]
                r[f'jax_plastic_strain_{n}']=zx[k,i]
            rows.append(r)
    for filename,data in [('gtn_history.csv',rows),('gtn_summary.csv',summary)]:
        with (a.out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    (a.out/'gtn_setup.json').write_text(json.dumps(dict(gtn_parameters=asdict(p),
                        scipy=scipy.__version__,jax=jax.__version__,compiler='JAX CPU/x64',
                        reference='tensor-form MINPACK finite-difference Jacobian',
                        pressure_convention='trace(stress)/3 positive in tension',thresholds={
                            'stress_MPa':2e-5,'strains_and_f':2e-8,'tangent_relative':1e-5}),indent=2)+'\n')
if __name__=='__main__':
    main()
