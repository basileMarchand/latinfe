"""Cross-check elastic reactions in the polar and Cartesian representations."""
import json
import numpy as np
from latinfe.cases.traction_torsion import TorsionCoupon
from latinfe.mesh.hexa import HexaCoupon
from latinfe.fem import Model,Factor
from latinfe.cases.axial_perzyna import Perzyna

def run():
    m=TorsionCoupon()
    law=Perzyna()
    model=Model(m,law)
    cart=Model(HexaCoupon(),law)
    K=model.stiffness(model.Cp)
    h=m.load_modes
    u=h.copy()
    with Factor(K[m.free][:,m.free]) as sol:
        u[:,m.free]=sol.batch(np.ascontiguousarray(-(K@h.T)[m.free])).T
    r=K@u.T
    S=h@r
    v=(cart.stiffness(cart.Cp)@m.cartesian(u).reshape(2,m.ndof).T).T.reshape(2,m.n,3)
    x,y,z=m.xyz.T
    right=x==x.max()
    qc=np.stack([v[:,right,0].sum(axis=1),v[:,right,2]@y[right]-v[:,right,1]@z[right]])
    np.testing.assert_allclose(S,qc,rtol=1e-10,atol=5e-7)
    return dict(axial_stiffness_N_per_mm=float(S[0,0]),torsion_stiffness_N_mm_per_rad=float(S[1,1]),
                off_diagonal_entries=S[[0,1],[1,0]].tolist(),
                cartesian_reaction_difference_max=float(np.max(abs(S-qc))),
                free_residual_max=float(np.linalg.norm(r[m.free],axis=0).max()))

if __name__=='__main__':print(json.dumps(run(),indent=2))
