"""GTN M0 phase-shift, W1/W48, identical criteria and history; no elastic skip."""
import argparse, csv, hashlib, json, logging, os, platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import jax
from petsc4py import PETSc as P
from latinfe.cases.traction_torsion import GTN, ProfiledMixedGTN, TorsionCoupon, loading, solve, write_csv

BASE=2e-7
FIRST=2e-3
GRID=(FIRST,2e-4,2e-2,2e-5,BASE)
# Within each pair, alternate widths to partially counteract execution order.
SCHEDULE=((1,FIRST,'cold'),(48,FIRST,'cold'),
    (48,FIRST,'repeat'),(1,FIRST,'repeat'),
    (1,2e-4,'first_grid'),(48,2e-4,'first_grid'),
    (48,2e-2,'first_grid'),(1,2e-2,'first_grid'),
    (1,2e-5,'first_grid'),(48,2e-5,'first_grid'),
    (48,BASE,'first_grid'),(1,BASE,'first_grid'))

class CompileLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.events=[]
    def emit(self,r):
        m=r.getMessage()
        if 'Finished XLA compilation' in m:
            self.events.append(dict(logger=r.name,message=m))

def peak():
    return float(next(l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:')).split()[1])/1024.

def atomic_csv(p,rows):
    tmp=p.with_suffix('.tmp')
    write_csv(tmp,rows)
    tmp.replace(p)

def evaluate(h,fields,ref,reference_fields,budget):
    ans={}
    for k in ('force_N','torque_Nmm','p_notch'):
        r=ref[k]; v=np.array([float(x[k]) for x in h])
        d=float(np.max(np.abs(v-r)))
        if k!='p_notch':
            ans[k+'_abs_inf']=d
            ans[k+'_rel_inf']=d/float(np.max(np.abs(r)))
        else:ans[k+'_abs_inf']=d
    ans['porosity_abs_inf']=float(np.max(np.abs(fields[:,:,2]-reference_fields[:,:,2])))
    ans['score']=max(ans['force_N_rel_inf']/budget['force_and_torque_relative_max'],
                     ans['torque_Nmm_rel_inf']/budget['force_and_torque_relative_max'],
                     ans['p_notch_abs_inf']/budget['mean_notch_p_absolute_max'],
                     ans['porosity_abs_inf']/budget['gtn_porosity_field_absolute_max'])
    ans['pass_target']=ans['score']<=1.
    return ans

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--reference',type=Path,default=Path('reference/gtn'))
    a=p.parse_args()
    o=a.out;o.mkdir(exist_ok=True,parents=True)
    if (o/'runs.csv').exists():raise RuntimeError('Use a new output directory; same process matters for this sweep')
    m=TorsionCoupon()
    with np.load(Path(__file__).parents[1] / 'cases' / 'reference_mesh.npz') as d:
        for x,key in ((m.xyz,'xyz_mm'),(m.cells,'cells'),(m.wg,'weights')):np.testing.assert_array_equal(x,d[key])
    law=GTN(); mixed=ProfiledMixedGTN(law,'warm')
    time,path=loading(48,1,.52,.055,.1)
    with (a.reference/'reference_history.csv').open() as f:
        h0=list(csv.DictReader(f));assert len(h0)==48
    for j,key in enumerate(('axial_mm','rotation_rad')):
        np.testing.assert_array_equal(path[:,j],[float(r[key]) for r in h0])
    np.testing.assert_array_equal(time,[float(r['time_s']) for r in h0])
    ref={k:np.asarray([float(r[k]) for r in h0]) for k in ('force_N','torque_Nmm','p_notch')}
    with np.load(a.reference/'reference_fields.npz') as d:
        fref=d['fields'];np.testing.assert_array_equal(time,d['time_s'])
    digest=hashlib.sha256(m.xyz.tobytes()+m.cells.tobytes()).hexdigest()
    config=json.loads((a.reference/'config.json').read_text())
    assert config['mesh_sha256']==digest and config['material']==asdict(law.p)
    budget=json.loads((a.reference.parent/'budget_trajectoire.json').read_text())
    # Logging-only, no persistent disk cache; reuse the exact same effective
    # law closures/frozen/return JIT cache across all variants in a process.
    jax.config.update('jax_enable_compilation_cache',False)
    jax.config.update('jax_log_compiles',True)
    log=CompileLog();logging.getLogger('jax').addHandler(log)
    (o/'config.json').write_text(json.dumps(dict(schedule=SCHEDULE,tolerance_grid=GRID,maxit=800,
      reference_tol=config['reference_tol'],budget=budget,affinity=sorted(os.sched_getaffinity(0)),
      no_elastic_skip=True,AA_depth=5,AA_merit_growth=1.15,theta=.6,mesh_sha256=digest,material=asdict(law.p),
      np=np.__version__,jax=jax.__version__,petsc=P.Sys.getVersion(),python=platform.python_version(),
      timelog='One process, shared effective law and JIT closures, new physical state/model/factors/AA each run. RSS peak reset.',
      reference_sha256={f:hashlib.sha256((a.reference/f).read_bytes()).hexdigest()
         for f in ('config.json','reference_fields.npz','reference_history.csv')}),indent=2)+'\n')
    results=[]; prev={}
    for i,(w,tol,role) in enumerate(SCHEDULE,1):
        trace=[]; stats={}; e={}; title=f'{i:02d}_w{w}_t{tol:g}'
        k0=len(log.events)
        h=f=windows=None
        Path('/proc/self/clear_refs').write_text('5\n')
        print('BEGIN',title,role,flush=True)
        ts=perf_counter()
        try:
            h,f,windows,stats=solve(m,law,path,48,f'w{w}',tol,skip=False,maxit=800,observer=trace.append,mixed_gtn=mixed)
        except RuntimeError as err:
            status='failed'; msg=str(err)
        else:
            assert len(h)==48 and len(windows)==48//w and not any(x['elastic'] for x in windows)
            assert np.isfinite(f).all()
            e=evaluate(h,f,ref,fref,budget)
            e['field_sha256']=hashlib.sha256(f.tobytes()).hexdigest()
            if (w,tol) in prev:assert prev[w,tol]==e['field_sha256'],e
            if tol==BASE:
                with Path(f'campaign/gtn/w{w}/runs.csv').open() as fstd:
                    ref_arch=next(csv.DictReader(fstd))
                assert ref_arch['field_sha256']==e['field_sha256'],(w,tol,e)
            prev[w,tol]=e['field_sha256']
            status='ok';msg=''
        dt=perf_counter()-ts; mem=peak()
        if h is not None:
            atomic_csv(o/f'{title}_history.csv',h)
            atomic_csv(o/f'{title}_windows.csv',windows)
        atomic_csv(o/f'{title}_trace.csv',trace)
        events=log.events[k0:]
        (o/f'{title}_jit.json').write_text(json.dumps(events,indent=2)+'\n')
        telemetry=dict(attempted_sweeps=len(trace),attempted_rhs=sum(x['rhs'] for x in trace),
            windows_completed=sum(x['merit']<=tol and not x['rejected'] for x in trace),
            reject_invalid=sum(x['rejected'] and x['invalid'] for x in trace),
            reject_growth=sum(x['rejected'] and x['exceeds_growth'] for x in trace),
            cap_reached='failed after 800 iterations' in msg)
        if status=='ok':
            assert telemetry['attempted_sweeps']==stats['sweeps'] and telemetry['attempted_rhs']==stats['latin_rhs']
            assert telemetry['reject_invalid']+telemetry['reject_growth']==stats['rejections']
        else:
            # Even aborted runs retain local work accumulated up to the cap.
            stats=mixed.snapshot()
        row=dict(order=i,width=w,tol=tol,role=role,jit_compilations=len(events),status=status,reason=msg,
                 wall_seconds=dt,peak_rss_MiB=mem,**telemetry,**stats,**e)
        results.append(row);atomic_csv(o/'runs.csv',results)
        print('RUN',json.dumps(row),flush=True)
        del trace,h,f,windows

if __name__=='__main__':main()
