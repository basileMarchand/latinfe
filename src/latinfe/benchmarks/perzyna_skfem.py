"""Independent HEXA8 J2–Perzyna verification using scikit-fem + SuperLU.

Does not import the prototype. Inputs are its previously stored HEXA8
coordinates/connectivity and reference histories, never its operators.
"""
import argparse
import csv
from dataclasses import dataclass,asdict
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import splu
from skfem import Basis, MeshHex, ElementHex1, ElementVector
import skfem

I=np.r_[np.ones(3),np.zeros(3)]
VOL=np.outer(I,I)/3.
DEV=np.eye(6)-VOL
SQ2=np.sqrt(2.)

@dataclass(frozen=True)
class Parameters:
    E:float=210000.
    nu:float=.30
    Y0:float=250.
    H:float=15000.
    sigma_ref:float=100.
    rate:float=.02
    exponent:float=2.
    dt:float=.10

VOLUME_COORDS=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                       [0,0,1],[1,0,1],[1,1,1],[0,1,1]])

class Assembly:
    def __init__(self,xyz,cells):
        positions={tuple(v):i for i,v in enumerate(VOLUME_COORDS)}
        perm=[positions[tuple(v)] for v in ElementHex1.doflocs]
        g=(1+np.array([-1.,1.])/np.sqrt(3.))/2
        q=np.array(list(product(g,repeat=3))).T
        self.mesh=MeshHex(xyz.T,cells[:,perm].T,sort_t=False)
        self.basis=Basis(self.mesh,ElementVector(ElementHex1()),quadrature=(q,np.full(8,1/8)))
        self.dx=self.basis.dx
        self.gauss_weights=self.dx.reshape(-1)
        self.gauss_positions=np.asarray(self.basis.global_coordinates()).transpose(1,2,0)
        el_dof=self.basis.element_dofs.T
        ndof=self.basis.N
        ng=len(self.gauss_weights)
        self.ng=ng
        grads=[fn[0].grad for fn in self.basis.basis] # comp, deriv, element, point
        B=np.stack([np.stack((d[0,0],d[1,1],d[2,2],(d[0,1]+d[1,0])/SQ2,
                  (d[0,2]+d[2,0])/SQ2,(d[1,2]+d[2,1])/SQ2),axis=-1) for d in grads],axis=-1)
        rows=np.repeat(np.arange(6*ng),el_dof.shape[1])
        cols=np.broadcast_to(el_dof[:,None,None,:],B.shape).ravel()
        self.B=sparse.coo_matrix((B.reshape(-1),(rows,cols)),shape=(6*ng,ndof)).tocsr()
        self.B.eliminate_zeros()
        self.Btw=(self.B.T @ sparse.diags(np.repeat(self.gauss_weights,6))).tocsr()
        self.r=np.arange(ng)
        self.ri=np.arange(ng+1)
        node_dofs=self.basis.nodal_dofs
        left=np.flatnonzero(xyz[:,0]==xyz[:,0].min())
        right=np.flatnonzero(xyz[:,0]==xyz[:,0].max())
        centre=left[np.argmin(np.sum(xyz[left,1:]**2,axis=1))]
        candidates=left[np.isclose(xyz[left,2],0.,atol=1e-14,rtol=0.)]
        radial=candidates[np.argmax(xyz[candidates,1])]
        assert np.allclose(xyz[centre,1:],0) and xyz[radial,1]>0
        self.right=node_dofs[0,right]
        self.pins=np.r_[node_dofs[1:,centre],node_dofs[2,radial]]
        self.fixed=np.unique(np.r_[node_dofs[0,left],self.right,self.pins])
        self.free=np.setdiff1d(np.arange(ndof),self.fixed)
        self.unit=np.zeros(ndof)
        self.unit[self.right]=1
    def eps(self,u):
        return (self.B @ u).reshape(-1,6)
    def internal(self,s):
        return self.Btw @ s.ravel()
    def K(self,C):
        CD=sparse.bsr_matrix((np.broadcast_to(C,(self.ng,6,6)),self.r,self.ri),shape=(6*self.ng,)*2)
        return (self.Btw @ (CD @ self.B)).tocsc()

class ReturnMap:
    def __init__(self,p=Parameters()):
        self.p=p
        self.G=p.E/(2*(1+p.nu))
        self.C=3*p.E/(3*(1-2*p.nu))*VOL + 2*self.G*DEV
    def __call__(self,eps,ep_old,p_old,tangent=False):
        p,G=self.p,self.G
        trial=(eps-ep_old)@self.C
        dev=trial@DEV
        q=np.sqrt(1.5*np.sum(dev**2,axis=1))
        r=q-p.Y0-p.H*p_old
        act=r>0.
        dp=np.zeros(len(q))
        xa=r[act]
        slope=3*G+p.H
        # Independently solve the positive-overstress backward-Euler equation
        # dp-dt*rate*((r-(3G+H)*dp)/sigma_ref)**m = 0 by bracketing.
        # This is deliberately not the prototype's closed form.
        lo,hi=np.zeros_like(xa),xa/slope
        for _ in range(52):
            mid=(lo+hi)*.5
            v=mid-p.dt*p.rate*(np.maximum((xa-slope*mid)/p.sigma_ref,0.))**p.exponent
            upper=v>0
            lo=np.where(upper,lo,mid)
            hi=np.where(upper,mid,hi)
        dp[act]=(hi+lo)/2.
        N=np.zeros_like(dev)
        N[act]=1.5*dev[act]/q[act,None]
        dep=N*dp[:,None]
        s=trial-2*G*dep
        if not tangent:
            return s,ep_old+dep,p_old+dp
        a=np.zeros(len(q));b=np.zeros(len(q))
        a[act]=dp[act]/q[act]
        dv=p.dt*p.rate*p.exponent/p.sigma_ref*np.maximum((xa-slope*dp[act])/p.sigma_ref,0.)**(p.exponent-1)
        b[act]=dv/(1+slope*dv)
        D=self.C[None,:,:] - (6*G**2*a[:,None,None])*DEV
        D += (4*G**2*(a-b)[:,None,None])*(N[:,:,None]*N[:,None,:])
        return s,ep_old+dep,p_old+dp,D

def solve(mesh,law,path,rtol=3e-11):
    amat=mesh.K(law.C)
    af=mesh.free
    unit=mesh.unit.copy()
    unit[af]=-splu(amat[af][:,af]).solve((amat@unit)[af])
    previous=0.
    u=np.zeros(len(unit))
    ep=np.zeros((mesh.ng,6));p=np.zeros(mesh.ng)
    fields=[];curve=[];diagnostics=[]
    for i,ai in enumerate(path,1):
        tic=perf_counter()
        u=u+(ai-previous)*unit
        state=None
        for it in range(41):
            if state is None:
                s,ep_new,p_new=law(mesh.eps(u),ep,p)
                r=mesh.internal(s)
            else:
                s,ep_new,p_new,r=state
            free_norm=np.linalg.norm(r[af])
            residual=free_norm/max(1.,np.linalg.norm(r[mesh.fixed]))
            if residual<=rtol:
                break
            _,_,_,ct=law(mesh.eps(u),ep,p,tangent=True)
            K=mesh.K(ct)
            du=-splu(K[af][:,af]).solve(r[af])
            for half in range(18):
                beta=2.**(-half)
                trial=u.copy()
                trial[af]+=beta*du
                sn,en,pn=law(mesh.eps(trial),ep,p)
                rn=mesh.internal(sn)
                if np.linalg.norm(rn[af])<=(1-1.e-4*beta)*free_norm:
                    state=(sn,en,pn,rn)
                    u=trial
                    break
            else:
                raise RuntimeError(f'line search failed at {i} {rtol} {residual}')
        else:
            raise RuntimeError(f'Newton failed at {i} {rtol} {residual}')
        q=np.sqrt(1.5*np.sum((s@DEV)**2,axis=1)); mean=(s@I)/3.
        wg=mesh.gauss_weights
        diss=float(((q-law.p.H*p_new)*(p_new-p)) @ wg /1000.)
        fields.append(np.c_[p_new,q,mean])
        curve.append([ai,sum(r[mesh.right]),p_new.max(),p_new@wg/wg.sum(),diss,law.p.dt])
        diagnostics.append(dict(step=i,relative_free_residual=residual,free_residual_N=free_norm,
                                newton_corrections=it,elapsed_s=perf_counter()-tic))
        if i%7==0 or i==len(path):
            print(f'{i}/{len(path)}, corrections={it}, pmax={p_new.max():.4g}, residual={residual:.2g}',flush=True)
        ep,p=ep_new,p_new
        previous=ai
    return np.array(curve),np.array(fields),diagnostics

THRESHOLDS={'quadrature_weight_mm3':1e-11,'gauss_position_mm':2e-13,'force_N':2e-3,
          'p_field':1e-7,'von_mises_MPa':2e-4,'mean_stress_MPa':2e-4,
          'mean_p':1e-8,'per_step_diss_J':1e-6,'per_cycle_diss_J':1e-5}

def decode_ref(f):
    with np.load(f,allow_pickle=False) as d:
        curve=d['newton_curve']
        if 'newton' in d.files:
            fields=d['newton']
            latin=d['latin']
        else:
            shape=tuple(d['gauss_shape'])
            def unshuffle(a):
                return np.ascontiguousarray(a.T).reshape(-1).view('<u8').reshape(shape)
            n=np.bitwise_xor.accumulate(unshuffle(d['reference_delta_bytes']),axis=0)
            fields=n.view('<f8')
            latin=(n^unshuffle(d['solver_delta_bytes'])).view('<f8')
        return dict(xyz=d['xyz_mm'],cells=d['cells'],wg=d['weights'],N=d['gauss_shape_functions'],
                    path=d['displacement_mm'],phase=d['phase'],curve=curve,fields=fields,
                    latin_curve=d['latin_curve'],latin_fields=latin,dt=float(d['time_s'][0]))

def csvwrite(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('npz',type=Path)
    parser.add_argument('--out',type=Path,default=Path('resultats'))
    parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    ref=decode_ref(a.npz)
    # Independence boundary: compare quadrature values, not the original B.
    asm=Assembly(ref['xyz'],ref['cells'])
    weight_err=float(abs(asm.gauss_weights-ref['wg']).max())
    coord_err=float(abs(asm.gauss_positions-np.einsum('qn,cnj->cqj',ref['N'],ref['xyz'][ref['cells']])).max())
    print('quadrature W, X, pins errors',weight_err,coord_err,asm.pins)
    assert weight_err<THRESHOLDS['quadrature_weight_mm3'] and coord_err<THRESHOLDS['gauss_position_mm']
    law=ReturnMap(Parameters(dt=ref['dt']))
    h=1e-8
    test=np.array([[.005,.001,0.,.0004,0.,0.],[1e-4,0.,0.,0.,0.,0.]])
    D=np.array([[.4,-.13,.14,.12,.17,-.22],[.1,0.,.1,.08,0.,0.]])
    ep=np.zeros_like(test);p=np.zeros(len(test))
    _,_,_,Ct=law(test,ep,p,tangent=True)
    sdif=(law(test+h*D,ep,p)[0]-law(test-h*D,ep,p)[0])/(2*h)
    ts=np.einsum('eab,eb->ea',Ct,D)
    np.testing.assert_allclose(sdif,ts,rtol=1e-6,atol=1e-5)
    if a.check_only:
        print('Checks passed: quadrature + independent elastic/plastic tangent')
        return
    csvwrite(a.out/'perzyna_thresholds.csv',[THRESHOLDS])
    tic=perf_counter()
    c,f,diagnostics=solve(asm,law,ref['path'])
    elapsed=perf_counter()-tic
    def discrepancy(cr,fr):
        d=abs(c-cr); e=abs(f-fr)
        return dict(quadrature_weight_mm3=weight_err,gauss_position_mm=coord_err,
                   force_N=float(d[:,1].max()),p_field=float(e[:,:,0].max()),
                   von_mises_MPa=float(e[:,:,1].max()),mean_stress_MPa=float(e[:,:,2].max()),
                   mean_p=float(d[:,3].max()),per_step_diss_J=float(d[:,4].max()),
                   per_cycle_diss_J=float(max(abs(c[i:i+28,4].sum()-cr[i:i+28,4].sum()) for i in range(0,len(c),28))))
    summ=[]
    for name in ('newton','latin'):
        row=discrepancy(ref['curve'] if name=='newton' else ref['latin_curve'],
                        ref['fields'] if name=='newton' else ref['latin_fields'])
        for key,value in row.items():
            assert value<THRESHOLDS[key], (name,key,value,THRESHOLDS[key])
        summ.append(dict(comparator=name,**row))
    csvwrite(a.out/'perzyna_summary.csv',summ)
    rs=[]
    for i,(ci,ri,li) in enumerate(zip(c,ref['curve'],ref['latin_curve'])):
        rs.append(dict(step=i+1,phase=ref['phase'][i],time_s=(i+1)*law.p.dt,displacement_mm=ci[0],
          ref_newton_force_N=ri[1],independent_force_N=ci[1],ref_latin_force_N=li[1],
          ref_newton_pmax=ri[2],independent_pmax=ci[2],ref_latin_pmax=li[2],
          ref_newton_pmean=ri[3],independent_pmean=ci[3],ref_latin_pmean=li[3],
          ref_newton_diss_J=ri[4],independent_diss_J=ci[4],ref_latin_diss_J=li[4]))
    csvwrite(a.out/'perzyna_history.csv',rs);csvwrite(a.out/'perzyna_solver_diagnostics.csv',diagnostics)
    np.savez_compressed(a.out/'perzyna_independent_fields.npz',xyz_mm=ref['xyz'],cells=ref['cells'],
        weights=asm.gauss_weights,time_s=np.arange(1,len(c)+1)*law.p.dt,field_names=['p','von_Mises_MPa','mean_stress_MPa'],
        fields=f,history=c,phase=ref['phase'])
    (a.out/'perzyna_setup.json').write_text(json.dumps(dict(solver='scikit-fem MeshHex/Basis + independent NumPy/SciPy SuperLU',
        skfem=skfem.__version__,scipy=scipy.__version__,numpy=np.__version__,parameters=asdict(law.p),
        ndof=len(asm.unit),free=len(asm.free),pins=asm.pins.tolist(),rtol=3e-11,
        quadrature='2x2x2 Gauss product on [0,1]^3 mapped via ElementHex1',
        fixture_sha256=hashlib.sha256(a.npz.read_bytes()).hexdigest(),
        source_mesh_sha256=hashlib.sha256(np.ascontiguousarray(ref['xyz']).tobytes()+np.ascontiguousarray(ref['cells']).tobytes()).hexdigest(),
        verification_elapsed_s=elapsed),indent=2)+'\n')
    print(summ)
if __name__=='__main__': main()
