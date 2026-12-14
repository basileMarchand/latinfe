import numpy as np
from scipy.optimize import brentq
from latinfe.cases.axial_perzyna import Perzyna,MixedPerzyna,solve
from latinfe.fem import Model
from latinfe.mesh.hexa import HexaCoupon
from latinfe.materials.gtn import DEV

def test_jaxmat_scalar_and_tangent_at_active_point():
    law=Perzyna()
    e=np.array([[.004,-.001,0.,.0004,0.,.0002]])
    s,z,r=map(np.asarray,law.evaluate(e,law.initial(1)))
    p=law.p
    a=1.5*p.E/(1+p.nu)+p.H
    f=np.sqrt(1.5)*np.linalg.norm((e@law.C.T)@DEV)-p.Y0
    exact=brentq(lambda dp:dp-p.dt*p.rate*(max(f-a*dp,0)/p.sigma_ref)**2,0,f/a,xtol=1e-16)
    np.testing.assert_allclose(z[0,6],exact,rtol=0,atol=2e-15)
    assert r.max()<1e-16
    d=np.array([[.2,-.12,.3,.15,-.04,.21]])
    t=np.asarray(law.tangent(e,law.initial(1))[0])
    sd=(np.asarray(law.evaluate(e+1e-8*d,law.initial(1))[0])-np.asarray(law.evaluate(e-1e-8*d,law.initial(1))[0]))/(2e-8)
    np.testing.assert_allclose(np.einsum('gij,gj->gi',t,d),sd,rtol=1e-8,atol=.002)

def test_mixed_and_physical_history_agree_at_manufactured_intersection():
    law=Perzyna();mx=MixedPerzyna(law)
    e=np.zeros((6,3,6))
    e[:,:,0]=np.array([.003,.008,.008,-.004,0,.005])[:,None]
    e[:,:,3]=np.array([1.,1.3,1.5])[None,:]*.001
    z=law.initial(3)
    s,v,_=map(np.asarray,law.point_history(z,e))
    s2,v2,r,e2=mx.history(z,s+e@mx.H.T)
    np.testing.assert_allclose(s2,s,rtol=0,atol=2e-10)
    np.testing.assert_allclose(v2,v,rtol=0,atol=2e-14)
    np.testing.assert_allclose(e2,e,rtol=0,atol=2e-14)
    assert r.max()<1e-13

def test_state_transfers_through_three_cycles_and_high_hold_relaxes():
    law=Perzyna();model=Model(HexaCoupon(8,2,1),law)
    a=np.tile([.05,.10,.20,.20,.20,.10,.0,.0],3)
    r=solve(model,a,8,method='newton-full')
    l=solve(model,a,8,method='latin',window=4)
    for h,f,*_ in (r,l):
        assert np.all(h[[4,12,20],1]<h[[2,10,18],1])
        assert np.min(np.diff(f[:,:,0],axis=0))>=-2e-13
        assert h[-1,2]>h[7,2]>0
        assert np.min(h[:,4])>=-2e-11
    np.testing.assert_allclose(r[0][:,1],l[0][:,1],rtol=0,atol=2e-3)
    np.testing.assert_allclose(r[1][:,:,0],l[1][:,:,0],rtol=0,atol=3e-8)
