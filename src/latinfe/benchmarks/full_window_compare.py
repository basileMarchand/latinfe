"""Audit trajectory quality and plot the window-width ablation."""
from pathlib import Path
import argparse, csv, json
from shutil import copyfile
import numpy as np
from latinfe.cases.traction_torsion import write_csv
from latinfe.benchmarks.analyse import summarize

def audit(campaign, reference, out):
    out.mkdir(parents=True,exist_ok=True)
    copyfile(reference/'budget_trajectoire.json',out/'budget_trajectoire.json')
    all_rows=[]
    for law in ('perzyna','gtn'):
        src=campaign/law
        dest=out/law
        dest.mkdir(exist_ok=True)
        for f in ('reference_history.csv','reference_fields.npz'):
            copyfile(reference/law/f,dest/f)
        src_config=json.loads((reference/law/'config.json').read_text())
        copyfile(reference/law/'config.json',dest/'config.json')
        runs=[]
        for w in (1,8,48):
            d=src/f'w{w}'
            if not (d/'runs.csv').exists():continue
            c=json.loads((d/'config.json').read_text())
            assert c['mesh_sha256']==src_config['mesh_sha256'] and c['material']==src_config['material']
            for f in ('history.csv','windows.csv','fields.npz'):
                copyfile(d/f,dest/f'w{w}_{f}')
            with (d/'runs.csv').open() as f:
                runs.extend(dict(method=f'w{w}',cpu=c['affinity'][0],**r) for r in csv.DictReader(f))
        if not runs:continue
        write_csv(dest/'runs.csv',runs)
        errors=summarize(dest)
        for a in errors:
            group=[r for r in runs if r['method']==a['method']]
            warm=[r for r in group if int(r['rep'])>0]
            rr=warm or group
            all_rows.append(dict(law=law,width=int(group[0]['width']),cpu=group[0]['cpu'],
                              rss_peak_MiB=max(float(r['VmHWM_KiB'])/1024 for r in rr),
                              rss_baseline_MiB=max(float(r['baseline_RSS_KiB'])/1024 for r in rr),
                              local_s=float(rr[-1]['local_seconds']),
                              **a))
    write_csv(out/'summary.csv',all_rows)
    return all_rows

def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(9,6.0),layout='constrained')
    for i,law in enumerate(('perzyna','gtn')):
        group=[r for r in rows if r['law']==law and r['warm_reps'] and r['passes_trajectory_budget']]
        for j,(key,label) in enumerate((('warm_s','Temps solveur [s]'),('rss_peak_MiB','Pic RSS [MiB]'))):
            a=ax[i,j]
            b=a.bar([str(r['width']) for r in group],[r[key] for r in group],
                    color=['#bd5429' if r['width']==48 else '#176680' for r in group],width=.55)
            a.set_title(f'{("J2–Perzyna" if i==0 else "GTN")} · {label}',loc='left')
            if group:
                a.bar_label(b,fmt='%.1f' if j==0 else '%.0f',padding=3)
                a.set_ylim(0,1.19*max(r[key] for r in group))
            a.set_xlabel('Pas par fenêtre (48 = historique complet)')
            a.set_axisbelow(True);a.grid(axis='y',alpha=.2)
            a.spines[['top','right']].set_visible(False)
    fig.suptitle('LATIN–Anderson(5) · Cylindre entaillé en traction–torsion',fontsize=14)
    fig.savefig(out/'LATIN_fenetre_unique.png',dpi=180)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path);p.add_argument('reference',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    plot(audit(a.campaign,a.reference,a.out),a.out)
