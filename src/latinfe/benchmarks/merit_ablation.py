"""Ablate ONLY the increased-merit rejection on GTN M0 phase-shifted traction-torsion."""
import argparse, csv, hashlib, json, os, platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import jax
from petsc4py import PETSc as P
from latinfe.cases.traction_torsion import GTN, TorsionCoupon, loading, solve, write_csv

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def peak_rss():
    return int(next(l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:')).split()[1])/1024

def errors(h, f, reference, freference):
    result={}
    for k in ('force_N','torque_Nmm','p_notch'):
        ref=np.asarray([float(r[k]) for r in reference])
        cur=np.asarray([float(r[k]) for r in h])
        e=float(np.max(np.abs(cur-ref)))
        result[k+'_max_abs_error']=e
        if k!='p_notch':
            result[k+'_max_rel_error']=e/float(np.max(np.abs(ref)))
    result['porosity_max_abs_error']=float(np.max(np.abs(f[:,:,2]-freference[:,:,2])))
    result['passes_trajectory_budget']=(result['force_N_max_rel_error']<=1e-4 and
        result['torque_Nmm_max_rel_error']<=1e-4 and
        result['p_notch_max_abs_error']<=5e-6 and result['porosity_max_abs_error']<=5e-6)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=Path('reference/gtn'))
    p.add_argument('--archived-standard',type=Path,default=Path('campaign/gtn/w1/runs.csv'))
    a=p.parse_args()
    o=a.out
    o.mkdir(parents=True,exist_ok=True)
    m=TorsionCoupon()
    with np.load(Path(__file__).parents[1] / 'cases' / 'reference_mesh.npz') as z:
        for x,k in [(m.xyz,'xyz_mm'),(m.cells,'cells'),(m.wg,'weights')]:np.testing.assert_array_equal(x,z[k])
    dt=.1; npc=48; time,path=loading(npc,1,.52,.055,dt)
    law=GTN(); tol=2e-7; cap=800
    with (a.reference/'reference_history.csv').open() as f:
        href=list(csv.DictReader(f)); assert len(href)==npc
    for j,key in enumerate(('axial_mm','rotation_rad')):
        np.testing.assert_array_equal(path[:,j],[float(r[key]) for r in href])
    np.testing.assert_array_equal(time,[float(r['time_s']) for r in href])
    with np.load(a.reference/'reference_fields.npz') as z:
        fref=z['fields'];np.testing.assert_array_equal(time,z['time_s'])
    digest_m=hashlib.sha256(m.xyz.tobytes()+m.cells.tobytes()).hexdigest()
    c=json.loads((a.reference/'config.json').read_text())
    assert c['mesh_sha256']==digest_m and c['material']==asdict(law.p)
    with a.archived_standard.open() as f:std=next(csv.DictReader(f))
    o.joinpath('config.json').write_text(json.dumps(dict(law='gtn',mesh_sha256=digest_m,
        steps=npc,width=1,cap=cap,tol=tol,dt_s=dt,axial_mm=.52,angle_rad=.055,
        omega=.6,depth=5,growth=1.15,skip=False,affinity=sorted(os.sched_getaffinity(0)),
        reference_tol=c['reference_tol'],material=asdict(law.p),numpy=np.__version__,jax=jax.__version__,
        petsc=P.Sys.getVersion(),python=platform.python_version(),reference_files_sha256={
            f:digest(a.reference/f) for f in ('config.json','reference_history.csv','reference_fields.npz')
        }),indent=2)+'\n')
    # Both variants share exactly the same material object and equal initial
    # state, with a new Model, LATIN solver and seed buffers for every run.
    # This targeted pair tests work/convergence, not speed: JIT is warmed
    # asymmetrically by the first trajectory.
    rows=[]
    for tag, guard in (('standard',True),('sans_rejet_merite',False)):
        trace=[]; stats={}; e={}
        st=perf_counter(); h=f=w=None
        print(tag, 'start',flush=True)
        try:
            h,f,w,stats=solve(m,law,path,npc,'w1',tol,skip=False,maxit=cap,
                              reject_merit_growth=guard,observer=trace.append)
        except RuntimeError as err:
            status='failed';message=str(err)
        else:
            assert len(h)==len(w)==npc and not any(x['elastic'] for x in w)
            assert np.isfinite(f).all()
            e=errors(h,f,href,fref)
            field_digest=hashlib.sha256(f.tobytes()).hexdigest()
            e['field_sha256']=field_digest
            if guard:
                assert field_digest==std['field_sha256'], (field_digest,std['field_sha256'])
            status='ok';message=''
        elapsed=perf_counter()-st
        if h is not None:
            write_csv(o/f'{tag}_history.csv',h)
            write_csv(o/f'{tag}_windows.csv',w)
        write_csv(o/f'{tag}_trace.csv',trace)
        events=dict(attempted_sweeps=len(trace),attempted_rhs=sum(x['rhs'] for x in trace),
            aa_trials=sum(x['aa_trial'] for x in trace),
            rejected_invalid=sum(x['rejected'] and x['invalid'] for x in trace),
            rejected_growth=sum(x['rejected'] and x['exceeds_growth'] for x in trace),
            accepted_growth=sum(x['exceeds_growth'] and not x['rejected'] for x in trace),
            total_growth_events=sum(x['exceeds_growth'] for x in trace),
            nonfinite_or_invalid_sweeps=sum(x['invalid'] for x in trace),
            windows_completed=sum(x['merit']<=tol and not x['rejected'] for x in trace),
            max_sweeps_in_window=max(x['sweep'] for x in trace),
            process_peak_MiB=peak_rss())
        if status=='ok':
            assert events['attempted_sweeps']==stats['sweeps'] and events['attempted_rhs']==stats['latin_rhs']
            assert events['rejected_invalid']+events['rejected_growth']==stats['rejections']
            assert events['windows_completed']==npc
        elif trace[-1]['sweep']==cap:
            assert 'failed after' in message
        if guard:
            assert events['attempted_sweeps']==int(std['sweeps'])
            assert stats['rejections']==int(std['rejections'])
        row=dict(policy=tag,reject_merit_growth=guard,status=status,message=message,elapsed_s=elapsed,
                 timing_use='informative_only_JIT_ordered_not_comparable',**events,**stats,**e)
        rows.append(row);write_csv(o/'ablation.csv',rows)
        print(row,flush=True)
        del trace,h,f,w

if __name__=='__main__':main()
