"""Generate fresh axial trajectories through the shared package for the independent check."""
import argparse
from pathlib import Path
import numpy as np
from latinfe.benchmarks.perzyna_skfem import decode_ref
from latinfe.cases.axial_perzyna import solve
from latinfe.fem import Model
from latinfe.materials.perzyna import Perzyna, Parameters
from latinfe.mesh.hexa import HexaCoupon

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=Path('reference/independent/fields_compact.npz'))
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    ref=decode_ref(opt.baseline)
    mesh=HexaCoupon()
    np.testing.assert_array_equal(mesh.xyz,ref['xyz'])
    np.testing.assert_array_equal(mesh.cells,ref['cells'])
    np.testing.assert_array_equal(mesh.wg,ref['wg'])
    model=Model(mesh,Perzyna(Parameters(dt=ref['dt'])))
    values={}
    for method in ('newton-full','latin'):
        h,f,*_ = solve(model,ref['path'],28,method=method,window=6)
        k='newton' if method.startswith('newton') else 'latin'
        values[k]=f; values[k+'_curve']=h
        print(k,'force error vs historic Newton',float(np.max(np.abs(h[:,1]-ref['curve'][:,1]))),flush=True)
    np.savez_compressed(opt.out,**values,xyz_mm=mesh.xyz,cells=mesh.cells,weights=mesh.wg,
        gauss_shape_functions=mesh.N,displacement_mm=ref['path'],phase=ref['phase'],
        time_s=np.arange(1,len(ref['path'])+1)*ref['dt'])

if __name__=='__main__': main()
