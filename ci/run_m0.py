"""Generate fresh LATIN and Newton results on the M0 code_aster validation inputs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from petsc4py import PETSc
from latinfe.fem import Model
from latinfe.mesh.hexa import HexaCoupon
from latinfe.cases.axial_perzyna import solve as axial_solve
from latinfe.cases.traction_torsion import TorsionCoupon, solve as modal_solve, write_csv
from latinfe.materials.perzyna import Perzyna, Parameters
from latinfe.materials.gtn import GTN

ROOT=Path(__file__).resolve().parents[1]
def combined_perzyna(o, spec):
    # Same non-proportional M0 load used for the refinement benchmark.
    with np.load(spec/'reference_mesh.npz',allow_pickle=False) as d:
        mesh=TorsionCoupon(reference_grid=(d['xyz_mm'],d['cells']))
    with (spec/'reference_history.csv').open() as stream:
        old=list(csv.DictReader(stream))
    path=np.array([[float(r[k]) for k in ('axial_mm','rotation_rad')] for r in old])
    t=np.array([float(r['time_s']) for r in old])
    results=[]
    for method,tol in [('newton',2e-9),('w1',2e-7)]:
        h,f,win,stats=modal_solve(mesh,Perzyna(Parameters(dt=.1)),path,48,method,tol)
        assert np.isfinite(f).all() and len(h)==48
        for r,ti in zip(h,t,strict=True):r['time_s']=ti
        write_csv(o/f'combined_{method}_history.csv',h)
        results.append((h,f,stats))
    cols=('force_N','torque_Nmm','p_notch','dissipation_J')
    x,y=[np.array([[float(r[k]) for k in cols] for r in v[0]]) for v in results]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    gap=np.max(np.abs(x-y),axis=0)
    rel=gap[:2]/np.max(np.abs(x[:,:2]),axis=0)
    diss=abs(x[:,3].sum()-y[:,3].sum())/abs(x[:,3].sum())
    assert max(rel)<=1e-4 and gap[2]<=5e-6 and diss<=1e-4, (rel,gap[2],diss)
    return dict(force_rel=float(rel[0]),torque_rel=float(rel[1]),
                p_notch_abs=float(gap[2]),dissipation_rel=float(diss))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('law',choices=['perzyna','gtn'])
    p.add_argument('out',type=Path)
    p.add_argument('--validation-only',action='store_true',help='Skip the extra Perzyna tension–torsion regression.')
    a=p.parse_args()
    o=a.out.resolve(); o.mkdir(parents=True,exist_ok=True)
    spec=ROOT/'validation'/a.law
    assert PETSc.Sys.hasExternalPackage('mumps') and PETSc.COMM_WORLD.size==1
    assert PETSc.ScalarType is np.float64
    meta={'elements':1152,'gauss_points':9216,'petsc':PETSc.Sys.getVersion(),'solvers':{}}
    if a.law=='perzyna':
        with np.load(spec/'fields_compact.npz',allow_pickle=False) as d:
            xyz=d['xyz_mm']; cells=d['cells']; t=d['time_s']; path=d['displacement_mm']; w=d['weights']
        mesh=HexaCoupon(reference_grid=(xyz,cells))
        np.testing.assert_allclose(mesh.wg,w,rtol=0,atol=1e-12)
        assert len(t)==84 and mesh.nc==1152
        model=Model(mesh,Perzyna(Parameters(dt=float(t[0]))))
        out={}
        for name,method in [('newton','newton-full'),('latin','latin')]:
            h,f,win,stats,_=axial_solve(model,path,28,method=method,window=6)
            assert np.isfinite(h).all() and np.isfinite(f).all() and len(h)==84
            out[name]=f;out[name+'_curve']=h
            meta['solvers'][name]=stats
        np.savez_compressed(o/'fresh_perzyna.npz',time_s=t,displacement_mm=path,**out)
        if not a.validation_only: meta['combined_perzyna_M0']=combined_perzyna(o, ROOT/'validation/gtn')
    else:
        with np.load(spec/'reference_mesh.npz',allow_pickle=False) as d:
            mesh=TorsionCoupon(reference_grid=(d['xyz_mm'],d['cells']))
            np.testing.assert_allclose(mesh.wg,d['weights'],rtol=0,atol=1e-12)
        with (spec/'reference_history.csv').open() as stream:
            h=list(csv.DictReader(stream))
        t=np.array([float(r['time_s']) for r in h])
        path=np.array([[float(r[k]) for k in ('axial_mm','rotation_rad')] for r in h])
        assert len(t)==48 and mesh.nc==1152
        for name,method,tol in [('reference','reference',2e-11),('latin_w1','w1',2e-7)]:
            h,f,win,stats=modal_solve(mesh,GTN(),path,48,method,tol)
            assert np.isfinite(f).all() and len(h)==48
            for r,ti in zip(h,t,strict=True):r['time_s']=ti
            write_csv(o/f'{name}_history.csv',h)
            np.savez_compressed(o/f'{name}_fields.npz',fields=f,time_s=t,field_names=['p','von_Mises_MPa','porosity'])
            meta['solvers'][name]=stats
    (o/'run.json').write_text(json.dumps(meta,indent=2,default=lambda v:v.item())+'\n')
    print(f'{a.law}: wrote fresh M0 results')
if __name__=='__main__':main()
