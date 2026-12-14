import numpy as np
from latinfe.cases.traction_torsion import TorsionCoupon,loading,solve
from latinfe.mesh.hexa import HexaCoupon
from latinfe.fem import Model,Factor
from latinfe.cases.axial_perzyna import Perzyna
from latinfe.materials.gtn import GTN

def mini():
    return TorsionCoupon(nx=6,ncore=2,nr=1)

def test_mesh_unchanged_and_local_bases():
    m=mini()
    orig=HexaCoupon(nx=6,ncore=2,nr=1)
    np.testing.assert_array_equal(m.xyz,orig.xyz)
    np.testing.assert_array_equal(m.cells,orig.cells)
    u=np.random.default_rng(42).normal(size=m.ndof)
    law=Perzyna()
    np.testing.assert_allclose(Model(m,law).strain(u),
                               Model(orig,law).strain(m.cartesian(u).ravel()),atol=2e-14)
    right=m.right_x//3
    rot=m.cartesian(m.load_modes[1])[right]
    np.testing.assert_allclose(rot[:,1:],m.xyz[right,1:]@np.array([[0,1.],[-1.,0.]]))

def test_loading_is_a_loop_and_not_proportional():
    _,p=loading(16,2,.52,.055,.1)
    np.testing.assert_array_equal(p[:16],p[16:])
    np.testing.assert_allclose(p[[3,7,11,15]],[[.26,.055],[.52,0],[.26,-.055],[0,0]],atol=1e-14)

def test_virtual_work_elastic_modal_decomposition():
    m=mini();model=Model(m,Perzyna())
    K=model.stiffness(model.Cp);h=m.load_modes
    u=h.copy()
    with Factor(K[m.free][:,m.free]) as sol:
        u[:,m.free]=sol.batch(np.ascontiguousarray(-(K@h.T)[m.free])).T
    stiffness=h@K@u.T
    assert np.min(np.diag(stiffness))>0.
    np.testing.assert_allclose(stiffness, u@K@u.T, atol=1e-7)
    np.testing.assert_allclose(stiffness[0,1],0.,atol=1e-7)
    f=np.random.default_rng(42).normal(size=m.ndof)
    fyz=m.cartesian(f)[m.right_x//3,1:]
    y,z=m.xyz[m.right_x//3,1:].T
    np.testing.assert_allclose(h[1]@f,y@fyz[:,1]-z@fyz[:,0])

def test_no_endpoint_only_elastic_skip():
    m=mini()
    path=np.array([[0.,0.],[0.,.042],[0.,0.]])
    results=[]
    for skip in [True,False]:
        rec,fields,win,stats=solve(m,GTN(),path,3,'reference',2e-10,skip=skip)
        assert np.max(fields[1,:,0])>0.
        results.append(fields)
    np.testing.assert_allclose(*results,atol=3e-9)
