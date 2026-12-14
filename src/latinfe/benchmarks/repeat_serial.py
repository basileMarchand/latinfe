"""Paired warm GTN benchmark using archival traction-torsion implementation."""
import argparse, csv, hashlib, json, os, sys, resource, platform, logging
from pathlib import Path
from dataclasses import asdict
from time import perf_counter, process_time
from datetime import datetime, timezone
import numpy as np
from latinfe.cases.traction_torsion import TorsionCoupon,loading,solve,write_csv
from latinfe.materials.gtn_profiled import ProfiledMixedGTN
from latinfe.materials.gtn import GTN
import jax
from petsc4py import PETSc as P
from latinfe.benchmarks.benchmark_refine import LEVELS,rss,reset_peak
EVENTS=('MatLUFactorNum','MatLUFactorSym','MatMatSolve','MatSolve','MatAssemblyBegin','MatAssemblyEnd')

class Compiler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.events=[]
    def emit(self,r):
        m=r.getMessage()
        if 'Finished XLA compilation' in m:
            self.events.append(m)

def atomic_json(path,content):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content,indent=2)+'\n')
    tmp.replace(path)

def atomic_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    write_csv(tmp,rows)
    tmp.replace(path)

def utc():
    return datetime.now(timezone.utc).isoformat()

def readold(root,level,method):
    with (root/f'gtn_{level}_{method}'/'runs.csv').open() as f:
        return next(csv.DictReader(f))

def outputs(out,level,rep,solvers):
    n,nf=solvers['newton']
    l,lf=solvers['w1']
    a=np.asarray([[x[k] for k in ('force_N','torque_Nmm','p_notch')] for x in n])
    b=np.asarray([[x[k] for k in ('force_N','torque_Nmm','p_notch')] for x in l])
    diff=np.max(abs(a-b),axis=0)
    rel=diff[:2]/np.max(abs(a[:,:2]),axis=0)
    f=np.max(abs(nf-lf),axis=(0,1))
    row=dict(level=level,rep=rep,force_abs_N=float(diff[0]),torque_abs_Nmm=float(diff[1]),p_notch_abs=float(diff[2]),
            force_rel=float(rel[0]),torque_rel=float(rel[1]),p_field_abs=float(f[0]),von_mises_abs_MPa=float(f[1]),porosity_abs=float(f[2]))
    if rep==0:
        for meth,(rows,fields) in solvers.items():
            atomic_csv(out/f'M{level}_{meth}_history.csv',rows)
        assert np.isfinite(nf).all() and np.isfinite(lf).all()
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',type=int,default=2)
    parser.add_argument('--levels',type=int,nargs='+',choices=(1,2),default=(1,2))
    parser.add_argument('--pairs',type=int,default=3)
    parser.add_argument('--baseline',type=Path,default=Path('reference/paired'))
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    assert opt.pairs>=1
    assert os.sched_getaffinity(0)=={opt.cpu}, os.sched_getaffinity(0)
    out=opt.out;out.mkdir(parents=True,exist_ok=True)
    # JAX_LOG_COMPILES provides an independent audit of warmed runs. Keep only the event strings.
    jax.config.update('jax_log_compiles',True)
    audit=Compiler();jl=logging.getLogger('jax');jl.handlers=[audit];jl.propagate=False;jl.setLevel(logging.WARNING)
    P.Log.begin()
    old=opt.baseline
    methods=['newton','w1'];rows=[];diffs=[];digests={}
    kwargs=dict(cpu=opt.cpu,levels=opt.levels,paired_warm_reps=opt.pairs,jax=jax.__version__,
                numpy=np.__version__,petsc=P.Sys.getVersion(),python=sys.version,platform=platform.platform(),
                tol_newton=2e-9,tol_w1=2e-7,source='LATIN_traction_torsion_raffinement.zip',
                phase='serial; warm M1 pair then warm M2 pair before extra pairs; reverse method order each pass')
    atomic_json(out/'setup.json',kwargs)
    fixtures={}
    for lev in opt.levels:
        mesh=TorsionCoupon(*LEVELS[lev]);law=GTN()
        fixtures[lev]=(mesh,law,ProfiledMixedGTN(law,'warm'))
    ts,path=loading(48,1,.52,.055,.1)
    def pair(lev,rep):
        mesh,law,mixed=fixtures[lev]
        archive_hash=hashlib.sha256(mesh.xyz.tobytes()+mesh.cells.tobytes()).hexdigest()
        seq=(methods if rep%2==0 else methods[::-1])
        fields_by={}
        for pos,method in enumerate(seq):
            r=readold(old,lev,method)
            assert r['mesh_sha256']==archive_hash and int(r['cells'])==mesh.nc
            tol=2e-9 if method=='newton' else 2e-7
            assert float(r['tol'])==tol
            stage=P.Log.Stage(f'M{lev}-{method}-{rep}')
            stage.push()
            audit.events.clear()
            reset=reset_peak();mem0=rss();start=utc()
            cpu0=process_time();t0=perf_counter()
            print(f'START {start} M{lev} {method} pass={rep}',flush=True)
            try:
                h,f,w,stats=solve(mesh,law,path,48,method,tol,mixed_gtn=mixed if method=='w1' else None)
                elapsed=perf_counter()-t0;cpu=process_time()-cpu0
                mem=rss();end=utc()
                digest=hashlib.sha256(f.tobytes()).hexdigest()
                # Exact within this run is mandatory. Archive bit agreement is recorded, not assumed portable.
                assert digests.setdefault((lev,method),digest)==digest
                assert int(r['factors_tangent'])==stats['factors_tangent']
                assert int(r['sweeps'])==stats['sweeps']
                rec=dict(level=lev,method=method,rep=rep,phase='cold' if rep==0 else 'warm',pair_order=pos+1,
                         start_utc=start,end_utc=end,cells=mesh.nc,free=len(mesh.free),gauss=len(mesh.wg),
                         affinity=opt.cpu,tol=tol,mesh_sha256=archive_hash,wall_seconds=elapsed,process_cpu_s=cpu,
                         start_MiB=mem0['VmRSS'],peak_MiB=mem['VmHWM'],end_MiB=mem['VmRSS'],peak_reset=reset,
                         output_digest=digest,archived_digest_match=digest==r['output_digest'],
                         xla_compile_events=len(audit.events),status='ok',**stats)
                for event in EVENTS:
                    ef=P.Log.Event(event).getPerfInfo(stage)
                    rec[event+'_s']=ef['time']; rec[event+'_count']=int(ef['count'])
                for item,t in zip(h,ts):item['time_s']=t
                if rep==0:
                    atomic_csv(out/f'M{lev}_{method}_windows.csv',w)
                fields_by[method]=(h,f)
                rows.append(rec)
                atomic_csv(out/'runs.csv',rows)
                atomic_json(out/f'M{lev}_{method}_{rep}_compiler.json',audit.events)
                print(f'END {end} M{lev} {method} pass={rep} {elapsed:.3f}s RSS={mem["VmHWM"]:.1f}MiB JIT={rec["xla_compile_events"]} match={rec["archived_digest_match"]}',flush=True)
            finally:stage.pop()
        diffs.append(outputs(out,lev,rep,fields_by))
        atomic_csv(out/'pair_errors.csv',diffs)
    # A usable pair at both mesh sizes has priority over extra repeats.
    for lev in opt.levels:
        pair(lev,0);pair(lev,1)
    for rep in range(2,opt.pairs+1):
        for lev in opt.levels:
            pair(lev,rep)
if __name__=='__main__':main()
