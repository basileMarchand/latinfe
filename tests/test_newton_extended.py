import numpy as np
from latinfe.mesh.hexa import HexaCoupon
from latinfe.solvers.newton_extended import ExtendedModel
from latinfe.solvers.newton import OptimizedModel
from latinfe.fem import Work
from latinfe.cases.axial_perzyna import Perzyna,solve
from latinfe.materials.gtn import GTN

def test_gtn_newton_packed_tangent_and_warm_agree():
    m=HexaCoupon(8,2,1);law=GTN()
    z=law.initial(m.nc*8)
    z[::4,7]=.055                     # branch after coalescence
    z0=z.copy()
    eps=np.zeros((len(z),6))
    eps[::3,0]=.009;eps[::7,1]=-.004
    cold=law.tangent(eps,z)
    model=ExtendedModel(m,law,material='pack-warm')
    model.strain=lambda _: eps.copy()
    try:
        s,a,res,ct=model.update(np.zeros(m.ndof),z,Work(),True)
        np.testing.assert_allclose(s,cold[1][0],atol=1e-8,rtol=0)
        np.testing.assert_allclose(a,cold[1][1],atol=1e-10,rtol=0)
        np.testing.assert_allclose(ct,cold[0],atol=1e-6,rtol=1e-9)
        assert np.isfinite(res) and model.telemetry.active>0
        assert model.telemetry.lanes<model.telemetry.candidates
        model._root_seed=model._last_roots
        eps[::3,0]+=.00002
        cold=law.evaluate(eps,z)
        s,a,res,_=model.update(np.zeros(m.ndof),z,Work())
        np.testing.assert_allclose(s,cold[0],atol=5e-8,rtol=0)
        np.testing.assert_allclose(a,cold[1],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(z,z0)
        assert model.telemetry.seeds>0
    finally:
        model.close()

def test_refactor_on_first_crossed_tangent_failure():
    m=HexaCoupon(8,2,1);law=Perzyna()
    seq=np.r_[np.linspace(.025,.25,12),np.linspace(.25,.05,12)]
    base=OptimizedModel(m,law,mode='lagged')
    try:r=solve(base,seq,len(seq),method='newton-full')
    finally:base.close()
    model=ExtendedModel(m,law,cross=True)
    line=model.line
    forced=False
    def inject(*args):
        nonlocal forced
        if model.telemetry.crossed_first and not forced:
            forced=True
            return None
        return line(*args)
    model.line=inject
    try:s=solve(model,seq,len(seq),method='newton-full')
    finally:model.close()
    assert forced and model.telemetry.cross_retries==1
    np.testing.assert_allclose(s[0][:,1],r[0][:,1],atol=2e-3,rtol=0)
    np.testing.assert_allclose(s[1][:,:,0],r[1][:,:,0],atol=4e-8,rtol=0)
