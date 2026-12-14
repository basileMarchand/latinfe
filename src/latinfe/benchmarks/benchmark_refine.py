"""Fresh process per mesh/law/solver. Report cold and warm timings/RSS."""
import argparse, csv, fcntl, hashlib, json, os, resource, sys, traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
from latinfe.cases.traction_torsion import TorsionCoupon,loading,solve,write_csv
from latinfe.cases.axial_perzyna import Perzyna, Parameters
from latinfe.materials.gtn import GTN
import jax
from petsc4py import PETSc

LEVELS=[(24,4,2),(30,6,2),(36,8,3)]

def rss():
    d={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            key,val=line.split(':',1)
            d[key]=int(val.split()[0])/1024
    return d

def reset_peak():
    try: Path('/proc/self/clear_refs').write_text('5\n')
    except OSError: return False
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('level',type=int,choices=range(3))
    p.add_argument('law',choices=['perzyna','gtn'])
    p.add_argument('method',choices=['newton','w1','w8'])
    p.add_argument('--repeat',type=int,default=2)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tighten',type=float,default=1.)
    a=p.parse_args()
    o=a.out
    o.mkdir(parents=True,exist_ok=True)
    guard=(o/'.job.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX)
    if (o/'runs.csv').exists():
        with (o/'runs.csv').open() as f:
            old=list(csv.DictReader(f))
        if (len(old)==a.repeat and all(x['status']=='ok' and int(x['level'])==a.level
                and x['law']==a.law and x['method']==a.method and
                float(x['tol'])==(2e-9 if a.method=='newton' else 2e-7)*a.tighten for x in old)):
            print('Complete matched trajectory already recorded; no duplicate test.',flush=True)
            return
    geom=LEVELS[a.level]
    t0=perf_counter(); before_mesh=rss()
    m=TorsionCoupon(*geom)
    mesh_s=perf_counter()-t0
    if a.level==0:
        with np.load(Path(__file__).parents[1] / 'cases' / 'reference_mesh.npz') as ref:
            for v,k in [(m.xyz,'xyz_mm'),(m.cells,'cells'),(m.wg,'weights')]:np.testing.assert_array_equal(v,ref[k])
    dt=.1
    time,path=loading(48,1,.52,.055,dt)
    law=GTN() if a.law=='gtn' else Perzyna(Parameters(dt=dt))
    tol=(2e-9 if a.method=='newton' else 2e-7)*a.tighten
    digest=hashlib.sha256(m.xyz.tobytes()+m.cells.tobytes()).hexdigest()
    info=dict(level=a.level,law=a.law,method=a.method,nx=geom[0],ncore=geom[1],nr=geom[2],
              cells=m.nc,nodes=m.n,free=len(m.free),gauss=len(m.wg),mesh_sha256=digest,
              max_edge_mm=m.max_h,mesh_seconds=mesh_s,affinity=sorted(os.sched_getaffinity(0)),
              tol=tol,material=asdict(law.p),numpy=np.__version__,jax=jax.__version__,
              petsc=PETSc.Sys.getVersion(),python=sys.version.split()[0])
    o.joinpath('config.json').write_text(json.dumps(info,indent=2)+'\n')
    summary=[]; archive_ref=None
    for i in range(a.repeat):
        cur=rss()['VmRSS']; peak_reset=reset_peak()
        t=perf_counter()
        try:
            h,fields,win,stats=solve(m,law,path,48,a.method,tol,maxit=800)
        except Exception as e:
            summary.append(info|dict(rep=i,wall_seconds=perf_counter()-t,peak_MiB=rss()['VmHWM'],status='failed',message=str(e)))
            write_csv(o/'runs.csv',summary)
            traceback.print_exc()
            raise
        elapsed=perf_counter()-t
        mem=rss()
        arch=hashlib.sha256(fields.tobytes()).hexdigest()
        if archive_ref is not None:assert arch==archive_ref,'Repeated trajectory differs'
        archive_ref=arch
        summary.append(info|stats|dict(rep=i,wall_seconds=elapsed,peak_MiB=mem['VmHWM'],
           start_MiB=cur,end_MiB=mem['VmRSS'],peak_reset=peak_reset,initial_process_peak_MiB=before_mesh['VmHWM'],
           full_process_maxrss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,output_digest=arch,status='ok'))
        write_csv(o/'runs.csv',summary)
        for row,ts in zip(h,time):row['time_s']=ts
        if i==0:
            write_csv(o/'history.csv',h)
            write_csv(o/'windows.csv',win)
            np.savez_compressed(o/'fields.npz',p=fields[:,:,0],
               porosity=fields[:,:,2] if a.law=='gtn' else np.empty((0,0)),time_s=time)
        print(a.law,a.level,a.method,i,f'{elapsed:.3f}s',f"{mem['VmHWM']:.1f}MiB",stats['sweeps'],flush=True)
        del h,fields,win,stats
if __name__=='__main__':main()
