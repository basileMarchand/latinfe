"""One-cycle window ablation, fresh process per law and window size."""
import argparse, csv, hashlib, json, os, platform
from pathlib import Path
import numpy as np
from latinfe.cases.traction_torsion import GTN, Perzyna, Parameters, TorsionCoupon, loading, solve, write_csv

def rss():
    d={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmHWM:', 'VmRSS:')):
            k, val = line.split(':')
            d[k+'_KiB']=int(val.split()[0])
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('law', choices=['perzyna','gtn'])
    p.add_argument('width', type=int, choices=[1,4,8,48])
    p.add_argument('out', type=Path)
    p.add_argument('--repeats', type=int, default=2)
    a=p.parse_args()
    mesh=TorsionCoupon()
    with np.load(Path(__file__).parents[1] / 'cases' / 'reference_mesh.npz') as ref:
        for x,k in [(mesh.xyz,'xyz_mm'),(mesh.cells,'cells'),(mesh.wg,'weights')]:
            np.testing.assert_array_equal(x,ref[k])
    time,path=loading(48,1,.52,.055,.1)
    law=GTN() if a.law=='gtn' else Perzyna(Parameters(dt=.1))
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    import jax
    from petsc4py import PETSc as P
    from dataclasses import asdict
    conf=dict(law=a.law,width=a.width,steps=48,dt_s=.1,angle_rad=.055,
              axial_mm=.52,aa_depth=5,relaxation=.6,elastic_skip=False,tol=2e-7,maxit=800,
              affinity=sorted(os.sched_getaffinity(0)), material=asdict(law.p),
              mesh_sha256=hashlib.sha256(mesh.xyz.tobytes()+mesh.cells.tobytes()).hexdigest(),
              python=platform.python_version(),jax=jax.__version__,petsc=P.Sys.getVersion(),
              numpy=np.__version__,cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                                            if x.startswith('model name')),None))
    (out/'config.json').write_text(json.dumps(conf,indent=2))
    rows=[]
    for r in range(a.repeats):
        print(f'{a.law} W{a.width} start rep {r}',flush=True)
        Path('/proc/self/clear_refs').write_text('5\n')
        before=rss()
        rec,fields,win,stats=solve(mesh,law,path,48,f'w{a.width}',2e-7,skip=False,maxit=800)
        after=rss()
        for row,t in zip(rec,time,strict=True):row['time_s']=t
        assert np.isfinite(fields).all() and len(win)==(48+a.width-1)//a.width
        assert [x['first'] for x in win]==list(range(1,49,a.width))
        assert win[-1]['last']==48 and not any(x['elastic'] for x in win)
        digest=hashlib.sha256(fields.tobytes()).hexdigest()
        if r==0:
            write_csv(out/'history.csv',rec)
            write_csv(out/'windows.csv',win)
            np.savez_compressed(out/'fields.npz',fields=fields,time_s=time,
                 field_names=['p','von_Mises_MPa','mean_stress_MPa' if a.law=='perzyna' else 'porosity'])
        else:
            assert digest==rows[0]['field_sha256'],f'non deterministic result on rep {r}'
        del rec,fields,win
        rows.append(dict(law=a.law,width=a.width,rep=r,field_sha256=digest,**stats,**after,
                         baseline_RSS_KiB=before['VmRSS_KiB']))
        write_csv(out/'runs.csv',rows)
        print(f'{a.law} W{a.width} rep {r}: {stats["seconds"]:.3f}s '
              f'{after["VmHWM_KiB"]/1024:.1f} MiB {stats["sweeps"]} sweeps',flush=True)

if __name__=='__main__':main()
