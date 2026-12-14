"""Audit serial execution and report only complete genuine warm GTN pairs."""
import argparse, csv
from datetime import datetime
from pathlib import Path
from statistics import median

def get(p):
    if not p.exists():return []
    with p.open() as f:return list(csv.DictReader(f))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    opt=cli.parse_args()
    o=opt.out
    rows=get(o/'runs.csv')
    diff=get(o/'pair_errors.csv')
    report=['# Same-core GTN refinement, traction–torsion', '',
      'Complete warm pairs exclude any trajectory with an XLA compile event. Cold/timed trajectories, process CPU time, per-stage PETSc counts and maximal full-field differences are in the raw CSVs.', '',
      'Wall clocks and Linux in-process RSS peaks are per whole trajectory. The shared process retains caches from both solvers and both meshes. RSS includes that resident data and is not an independent-method process footprint. Matrix assembly PETSc events exclude NumPy element integration and sparse construction. The paths share the same constitutive law, so their agreement is not an independent material validation.', '',
      '| Level | Pair | Order | Newton (s) | LATIN W1 AA5 (s) | Newton/LATIN | Peak Newton (MiB) | Peak LATIN (MiB) |', '|---|---:|---|---:|---:|---:|---:|---:|']
    finished={}
    prior_end=None
    for r in rows:
        a=datetime.fromisoformat(r['start_utc']);b=datetime.fromisoformat(r['end_utc'])
        assert a<=b
        if prior_end is not None:assert a>=prior_end,'Overlapping trajectories'
        prior_end=b
        assert r['affinity']=='2'
        if r['phase']!='warm' or r['status']!='ok':continue
        if int(r['xla_compile_events'])>0:
            print('Excluded compilation inside warm-labeled solve:',r['level'],r['method'],r['rep'])
            continue
        finished.setdefault((int(r['level']),int(r['rep'])),{})[r['method']]=r
    maxerrs={}
    paired={}
    for (lev,rep),vals in sorted(finished.items()):
        if sorted(vals)!=['newton','w1']:continue
        e=next((x for x in diff if int(x['level'])==lev and int(x['rep'])==rep),None)
        if e is None:continue
        n,l=vals['newton'],vals['w1']
        a,b=float(n['wall_seconds']),float(l['wall_seconds'])
        assert e
        for field in ('force_rel','torque_rel','p_notch_abs','p_field_abs','porosity_abs'):
            maxerrs[lev,field]=max(maxerrs.get((lev,field),0.),float(e[field]))
        paired.setdefault(lev,[]).append((a,b,a/b))
        order='N–L' if n['pair_order']=='1' else 'L–N'
        report.append(f"| M{lev} | {rep} | {order} | {a:.3f} | {b:.3f} | {a/b:.3f} | {float(n['peak_MiB']):.1f} | {float(l['peak_MiB']):.1f} |")
    rollup=[]
    for lev,pairs in sorted(paired.items()):
        n,l,r=zip(*pairs)
        rollup.append(dict(level=lev,paired_warm_n=len(pairs),
                           newton_median_s=median(n),newton_min_s=min(n),newton_max_s=max(n),
                           latin_w1_median_s=median(l),latin_w1_min_s=min(l),latin_w1_max_s=max(l),
                           paired_ratio_median=median(r),paired_ratio_min=min(r),paired_ratio_max=max(r),
                           **{k:v for (m,k),v in maxerrs.items() if m==lev}))
        if len(pairs)==1:report.extend(['',f'M{lev}: {len(pairs)} complete warm pair; no dispersion estimate.'])
        else:report.extend(['',f'M{lev}: {len(pairs)} complete warm pairs. Newton median {median(n):.3f} s (range {min(n):.3f}–{max(n):.3f}); LATIN median {median(l):.3f} s (range {min(l):.3f}–{max(l):.3f}); median paired ratio {median(r):.3f} (range {min(r):.3f}–{max(r):.3f}).'])
        report.append('Maximum discrepancies: '+', '.join(k+'='+f'{v:.4g}' for (m,k),v in maxerrs.items() if m==lev)+'.')
    for lev in (1,2):
        if lev not in paired:report.extend(['',f'M{lev}: no complete compilation-free warm pair in this snapshot.'])
    sm=o/'summary.tmp'
    sm.write_text('\n'.join(report)+'\n')
    sm.replace(o/'summary.md')
    if rollup:
        q=o/'warm_summary.tmp'
        with q.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rollup[0]));w.writeheader();w.writerows(rollup)
        q.replace(o/'warm_summary.csv')
        stages=[]
        for lev in sorted(paired):
            for meth in ('newton','w1'):
                selected=[m[meth] for (l,rep),m in finished.items() if l==lev and
                          len(m)==2 and any(int(e['level'])==lev and int(e['rep'])==rep for e in diff)]
                def md(k):
                    return median(float(r[k]) for r in selected)
                stages.append(dict(level=lev,method=meth,n=len(selected),
                    total_numeric_factors_per_pass=md('MatLUFactorNum_count'),
                    factorization_numeric_median_s=md('MatLUFactorNum_s'),
                    factorization_symbolic_median_s=md('MatLUFactorSym_s'),
                    local_material_median_s=md('local_s' if meth=='newton' else 'local_seconds'),
                    serial_solve_median_s=md('MatSolve_s'),
                    block_solve_median_s=md('MatMatSolve_s'),
                    shared_process_peak_rss_median_MiB=md('peak_MiB'),
                    shared_process_start_rss_median_MiB=md('start_MiB')))
        q=o/'warm_stage_summary.tmp'
        with q.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(stages[0]));w.writeheader();w.writerows(stages)
        q.replace(o/'warm_stage_summary.csv')
        tex=[r'% Supplemental output: complete compilation-free matched pairs only.',
             r'\begin{tabular}{lrrrr}',
             r'\hline',
             r'Mesh & $n$ & Newton (s) & LATIN W1--AA5 (s) & Paired $T_N/T_L$ \\',
             r'\hline']
        for r in rollup:
            def fmt(prefix):
                med=r[prefix+'_median_s']
                lo=r[prefix+'_min_s'];hi=r[prefix+'_max_s']
                return f'{med:.2f} [{lo:.2f}, {hi:.2f}]' if r['paired_warm_n']>1 else f'{med:.2f}'
            rm=r['paired_ratio_median'];rl=r['paired_ratio_min'];rh=r['paired_ratio_max']
            ratio=f'{rm:.2f} [{rl:.2f}, {rh:.2f}]' if r['paired_warm_n']>1 else f'{rm:.2f}'
            tex.append(f"M{r['level']} & {r['paired_warm_n']} & {fmt('newton')} & {fmt('latin_w1')} & {ratio} "+r'\\')
        tex += [r'\hline',r'\end{tabular}',r'% Entries with n>1 are median [min,max]. Isolated RSS is not inferred.']
        q=o/'warm_summary_tex.tmp'
        q.write_text('\n'.join(tex)+'\n')
        q.replace(o/'warm_summary.tex')
    print((o/'summary.md').read_text())
if __name__=='__main__':main()
