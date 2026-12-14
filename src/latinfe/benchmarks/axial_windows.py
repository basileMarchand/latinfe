"""Cross ablation on the unchanged GTN/Perzyna cylinders, one combination/process."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter, process_time

import jax
import numpy as np
from petsc4py import PETSc as P

from latinfe.cases.axial_inputs import fixture
from latinfe.mesh.hexa import HexaCoupon
from latinfe.materials.gtn import GTN
from latinfe.fem import Model
from latinfe.cases.axial_gtn import solve_history
from latinfe.materials.gtn_profiled import ProfiledMixedGTN
from latinfe.solvers.incremental_aa import IncrementalAA
from latinfe.cases.axial_perzyna import MixedPerzyna, Perzyna, solve as solve_pz


def rss():
    mem = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmHWM:', 'VmRSS:')):
            name, value = line.split(':')
            mem[name] = int(value.split()[0]) / 1024
    return mem


def reset_peak():
    # Linux clear_refs=5 resets the resident high water mark for this process.
    try:
        Path('/proc/self/clear_refs').write_text('5\n')
        return True
    except OSError:
        return False


def table(path, names, records):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(records)


def main(args):
    out=args.out
    out.mkdir(exist_ok=True, parents=True)
    label=args.law
    m=HexaCoupon()
    a,phase,npc=fixture(label)
    with np.load(Path(__file__).parents[1] / 'cases' / 'reference_mesh.npz') as ref:
        for v,k in [(m.xyz,'xyz_mm'),(m.cells,'cells'),(m.wg,'weights')]:
            np.testing.assert_array_equal(v,ref[k])
    law=Perzyna() if label=='perzyna' else GTN()
    mixed=MixedPerzyna(law) if label=='perzyna' else ProfiledMixedGTN(law,'warm')
    z0=law.initial(m.nc*m.w.shape[1])
    # The physical yield check is the same JIT across all cells; separate its compilation.
    law.phi(np.zeros((len(z0),6)),z0).block_until_ready()
    P.Log.begin()
    summaries=[]
    for rep in range(args.repeats):
        if label=='gtn':
            mixed.reset()
        inc=args.method=='incremental'
        model=IncrementalAA(m,law,depth=args.depth,maxit=args.maxit) if inc else Model(m,law)
        stage=P.Log.Stage(f'w{args.window}-aa{args.depth}-r{rep}')
        stage.push()
        reset=reset_peak()
        baseline=rss()
        t=perf_counter(); c=process_time()
        error=None
        try:
            if label=='gtn':
                result=solve_history(model,a,method='newton-fixed' if inc else 'latin',mixed=mixed,
                    window=args.window,anderson_depth=0 if inc else args.depth,
                    latin_tol=args.tol,rtol=args.ntol,maxit=args.maxit,trace=True)
            else:
                result=solve_pz(model,a,npc,method='newton-fixed' if inc else 'latin',mixed=mixed,
                    window=args.window,anderson_depth=0 if inc else args.depth,
                    ltol=args.tol,ntol=args.ntol,maxit=args.maxit,trace=True)
        except RuntimeError as err:
            error=str(err)
        elapsed=perf_counter()-t; cpu=process_time()-c
        peak=rss()
        stage.pop()
        row=dict(law=label,method=args.method,window=args.window,aa=args.depth,rep=rep,
            pass_type=('initial' if rep==0 else 'warm'),tol=args.ntol if inc else args.tol,maxit=args.maxit,
            wall_s=elapsed,process_cpu_s=cpu,rss_start_mib=baseline['VmRSS'],
            rss_peak_mib=peak['VmHWM'],rss_end_mib=peak['VmRSS'],memory_reset_peak=reset,
            status=('ok' if error is None else 'failed'),failure=error,
            python=platform.python_version(),jax=jax.__version__,petsc=P.Sys.getVersion(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),pid=os.getpid(),
            dof=m.ndof,nfree=len(m.free),ng=model.ng,steps=len(a),
            # first pass may compile shapes from this batch/time width
            cache_dir=jax.config.jax_compilation_cache_dir)
        for k,name in [('numeric','MatLUFactorNum'),('bsolve','MatMatSolve'),('solve','MatSolve')]:
            info=P.Log.Event(name).getPerfInfo(stage)
            row['petsc_'+k+'_s']=info['time']
            row['petsc_'+k+'_count']=int(info['count'])
        if inc:
            row.update(inc_sweeps=model.sweeps,inc_rhs=model.rhs,inc_rejects=model.rejects,inc_attempts=model.attempts)
        if error is None:
            h,fields,w,stat,trace=result
            local=mixed.snapshot() if label=='gtn' and not inc else {}
            row.update(stat|local)
            row['sweeps']=sum(q[2] for q in w)
            row['rhs_window']=sum((q[1]-q[0])*q[2] for q in w)
            row['elastic_windows']=stat['elastic_groups']
            if inc:
                row['active_windows']=stat['plastic_steps']
                row['actual_max_active_window']=int(stat['plastic_steps']>0)
                row['active_width_hist']={1:stat['plastic_steps']}
            else:
                row['active_windows']=sum(q[2]>0 for q in w)
                row['actual_max_active_window']=max((q[1]-q[0] for q in w if q[2]>0),default=0)
                row['active_width_hist']={nt:sum(q[2]>0 and q[1]-q[0]==nt for q in w)
                                       for nt in range(1,args.window+1)}
            # Include one H unit-load RHS (not counted by Perzyna's public latin_rhs),
            # and the C-elastic predictor solves to quantify the real total linear RHS.
            row['rhs_total']=row['rhs_window']+int(stat['latin_factors'])+stat['elastic_rhs']+(model.rhs if inc else 0)
            assert np.isfinite(h).all() and np.isfinite(fields).all()
            assert row['sweeps']==len(trace)
            assert row['rhs_window']==stat['latin_rhs']-int(label=='gtn' and not inc)
            ref_hist=np.load(args.refdir/f'{label}_newton_history.npy',allow_pickle=False)
            ref_fields=np.load(args.refdir/f'{label}_newton_fields.npy',allow_pickle=False)
            np.testing.assert_array_equal(h[:,0],ref_hist[:,0])
            diff=np.max(np.abs(fields-ref_fields),axis=(0,1))
            row['force_max_abs_N']=float(np.max(np.abs(h[:,1]-ref_hist[:,1])))
            row['field0_max_abs']=float(diff[0])
            row['field1_max_abs']=float(diff[1])
            row['field2_max_abs']=float(diff[2])
            row['matches_reference']=bool(row['force_max_abs_N']<2e-3 and (
                diff[0]<4e-8 if label=='perzyna' else max(diff[:2])<4e-8))
            if label=='perzyna':
                row['dissip_total_J']=float(h[:,4].sum())
                row['dissip_total_abs_J']=float(abs(h[:,4].sum()-ref_hist[:,4].sum()))
            method_tag='_inc' if inc else ''
            tag=f'{label}{method_tag}_w{args.window}_aa{args.depth}_rep{rep}'
            cols=('p_max','p_mean','dissip_J','dt_s') if label=='perzyna' else ('f_max','pm_max')
            table(out/f'{tag}_history.csv',('step','phase','displ_mm','force_N',*cols),
                  [(i+1,phase[i],*v) for i,v in enumerate(h)])
            table(out/f'{tag}_windows.csv',('start_step','end_step','sweeps','max_eq','max_gap'),
                  [(i+1,j,k,eq,gap) for i,j,k,eq,gap in w])
            table(out/f'{tag}_trace.csv',('start_step','end_step','sweep','max_eq','max_gap'),trace)
            del result,h,fields,w,trace,ref_hist,ref_fields
        summaries.append(row)
        method_tag='_inc' if inc else ''
        f=out/f'{label}{method_tag}_w{args.window}_aa{args.depth}.json'
        tmp=f.with_suffix('.tmp'); tmp.write_text(json.dumps(summaries,indent=2)+'\n'); tmp.replace(f)
        print(json.dumps(row),flush=True)
        if error is not None:
            break

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--law', choices=['gtn','perzyna'], required=True)
    p.add_argument('--window',type=int,choices=[1,2,4,6,8],required=True)
    p.add_argument('--depth',type=int,choices=[0,5],required=True)
    p.add_argument('--maxit',type=int,default=500)
    p.add_argument('--method',choices=['latin','incremental'],default='latin')
    p.add_argument('--tol',type=float,default=2e-7)
    p.add_argument('--ntol',type=float,default=2e-9)
    p.add_argument('--out',type=Path,default=Path('window_results'))
    bundled=Path('reference/axial')
    p.add_argument('--refdir',type=Path,default=bundled if bundled.is_dir() else Path('../references'))
    p.add_argument('--repeats',type=int,default=1)
    args=p.parse_args()
    if args.repeats<1:
        p.error('repeats must be at least one')
    if args.method=='incremental' and args.window!=1:
        p.error('displacement-only fixed point is incremental, set --window 1')
    main(args)
