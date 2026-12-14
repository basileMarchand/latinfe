import numpy as np
from latinfe.mesh.hexa import HexaCoupon
from latinfe.materials.gtn import GTN
from latinfe.fem import Model,Factor
from latinfe.solvers.latin import Latin
from latinfe.materials.gtn_mixed import MixedGTN
from latinfe.cases.axial_gtn import solve_history
from latinfe.materials.gtn_profiled import ProfiledMixedGTN

def test_hexa_affine_patch():
    m=HexaCoupon(8,4,2);law=GTN();model=Model(m,law)
    A=np.array([[.03,.024,-.008],[-.008,-.01,-.02],[.01,.026,.004]])
    u=(m.xyz@A.T+np.array([.01,-.02,.04])).ravel()
    e=(A+A.T)/2
    exact=np.array([e[0,0],e[1,1],e[2,2],np.sqrt(2)*e[0,1],np.sqrt(2)*e[0,2],np.sqrt(2)*e[1,2]])
    np.testing.assert_allclose(model.strain(u),np.broadcast_to(exact,(model.ng,6)),rtol=0,atol=2e-15)
    assert model.ng==8*m.nc and np.all(m.wg>0)
    solver=Latin(model,MixedGTN(law),.60)
    try: np.testing.assert_allclose(solver.eps(u[None])[0],model.strain(u),rtol=0,atol=2e-15)
    finally: solver.close()

def test_cylinder_elastic_poisson_and_reaction():
    m=HexaCoupon(8,4,2,depth=0.);law=GTN();model=Model(m,law)
    L=m.dims[0];E=law.p.E;nu=law.p.nu;a=.006
    K=model.stiffness(model.Cp);u=m.unit*a
    with Factor(K[m.free][:,m.free]) as sol:
        u[m.free]=sol.solve(-(K@u)[m.free])
    expected=m.xyz*np.array([1.,-nu,-nu])*a/L
    np.testing.assert_allclose(u.reshape(-1,3),expected,rtol=0,atol=2e-13)
    f=model.force(model.strain(u)@law.C.T)
    expected_force=E*a/L*(m.wg.sum()/L)
    np.testing.assert_allclose(f[m.right_x].sum(),expected_force,rtol=2e-12,atol=1e-10)
    np.testing.assert_allclose(f[m.pins],0.,rtol=0,atol=1e-9)

def test_hexa_latinnwn_agreement():
    law=GTN();model=Model(HexaCoupon(8,2,1),law)
    a=np.linspace(0.,.20,13)
    n=solve_history(model,a,method='newton-full')
    l=solve_history(model,a,method='latin',anderson_depth=5,mixed=ProfiledMixedGTN(law,'warm'))
    assert n[3]['factors_tangent'] and l[3]['anderson_attempts']
    assert n[1][:,:,1].max()>0.
    np.testing.assert_allclose(n[0][:,1],l[0][:,1],atol=1.5e-3,rtol=0)
    np.testing.assert_allclose(n[1][:,:,:2],l[1][:,:,:2],atol=3e-8,rtol=0)
