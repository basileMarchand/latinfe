"""Generate full-trajectory errors at actual saved time steps and a summary figure."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from latinfe.cases.traction_torsion import write_csv

def data(p):
    return np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf-8')

def summarize(directory):
    runs=list(csv.DictReader((directory/'runs.csv').open()))
    budget=json.loads((directory.parent/'budget_trajectoire.json').read_text())
    ref=data(directory/'reference_history.csv')
    methods=list(dict.fromkeys(r['method'] for r in runs))
    pz=directory.name=='perzyna'
    with np.load(directory/'reference_fields.npz') as z:
        fr=z['fields']
    rows=[]
    for method in methods:
        h=data(directory/f'{method}_history.csv')
        for k in ('time_s','axial_mm','rotation_rad'):np.testing.assert_array_equal(h[k],ref[k])
        with np.load(directory/f'{method}_fields.npz') as z:
            fields=z['fields']
        assert fields.shape==fr.shape and np.isfinite(fields).all()
        assert (np.diff(fields[:,:,0],axis=0)>=-1e-12).all()
        if not pz:
            ff=json.loads((directory/'config.json').read_text())['material']['ff']
            assert (fields[:,:,2]>0).all() and (fields[:,:,2]<ff).all()
        win=list(csv.DictReader((directory/f'{method}_windows.csv').open()))
        assert int(win[0]['first'])==1 and int(win[-1]['last'])==len(h)
        assert all(int(b['first'])==1+int(a['last']) for a,b in zip(win,win[1:]))
        def err(k):
            return float(np.max(np.abs(h[k]-ref[k])))
        def rel(k,x):
            return 100*x/max(np.max(np.abs(ref[k])),1e-30)
        t=[float(r['seconds']) for r in runs if r['method']==method]
        valid_runs=[r for r in runs if r['method']==method]
        row=dict(method=method,cold_s=t[0],warm_s=float(np.median(t[1:])) if len(t)>1 else None,
                 warm_min_s=min(t[1:]) if len(t)>1 else None,warm_max_s=max(t[1:]) if len(t)>1 else None,
                 warm_reps=len(t)-1,force_error_N=err('force_N'),torque_error_Nmm=err('torque_Nmm'),
                 force_error_pct=rel('force_N',err('force_N')),torque_error_pct=rel('torque_Nmm',err('torque_Nmm')),
                 p_notch_error=err('p_notch'),max_p_field_error=float(np.max(np.abs(fields[:,:,0]-fr[:,:,0]))),
                 max_vm_field_error_MPa=float(np.max(np.abs(fields[:,:,1]-fr[:,:,1]))),
                 porosity_field_error=None if pz else float(np.max(np.abs(fields[:,:,2]-fr[:,:,2]))))
        if pz:
            error=np.max(np.abs(np.cumsum(h['dissipation_J']-ref['dissipation_J'])))
            row['cum_diss_error_J']=float(error)
            row['cum_diss_error_pct']=float(100*error/max(1e-30,np.max(np.abs(np.cumsum(ref['dissipation_J'])))))
        row['passes_trajectory_budget']=(max(row['force_error_pct'],row['torque_error_pct'])/100 <= budget['force_and_torque_relative_max']
               and row['p_notch_error']<=budget['mean_notch_p_absolute_max']
               and (row['cum_diss_error_pct']/100 <= budget['perzyna_cumulative_dissipation_relative_max'] if pz
                    else row['porosity_field_error'] <= budget['gtn_porosity_field_absolute_max']))
        for k in ['plastic_steps','elastic_steps','elastic_rhs','factors_tangent','sweeps','latin_rhs','rejections','phi_evals']:
            row[k]=int(valid_runs[0][k])
        rows.append(row)
    write_csv(directory/'summary.csv',rows)
    return rows

def plot(root,p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,3,figsize=(11.4,6.6),layout='constrained')
    palette=['#14588c','#248677','#cc5a30','#665191']
    for i,law in enumerate(['perzyna','gtn']):
        d=root/law
        rows=summarize(d)
        h=data(d/'reference_history.csv')
        time=np.r_[0.,h['time_s']]
        def zero(k):return np.r_[0.,h[k]]
        x=ax[i,0]
        x.plot(zero('axial_mm'),np.rad2deg(zero('rotation_rad')),color=palette[0],lw=2)
        x.scatter(zero('axial_mm')[::12],np.rad2deg(zero('rotation_rad'))[::12],c='#cc5a30',s=18)
        x.set(xlabel='Déplacement axial [mm]',ylabel='Rotation [°]',title=f'{law.upper()} : trajet imposé')
        x=ax[i,1]
        l,=x.plot(time,zero('force_N')/1000.,color=palette[0],lw=2,label='Effort')
        y=x.twinx()
        m,=y.plot(time,zero('torque_Nmm')/1000.,color=palette[2],lw=2,label='Couple')
        y.set_ylabel('Couple [N·m]',color=palette[2]);y.tick_params(axis='y',colors=palette[2])
        x.set(xlabel='Temps [s]',ylabel='Effort axial [kN]',title='Référence Newton convergée')
        x.legend(handles=[l,m],loc='upper left',frameon=False,fontsize=8)
        x=ax[i,2]
        selected=[r for r in rows if r['method']!='reference']
        tt=[r['warm_s'] if r['warm_s'] is not None else r['cold_s'] for r in selected]
        names={'newton':'Newton optimisé','w1':'LATIN W1','w4':'LATIN W4','w8':'LATIN W8'}
        bars=x.barh([names.get(r['method'],r['method']) for r in selected],tt,color=palette)
        x.bar_label(bars,fmt='%.1f s',padding=3,fontsize=9)
        x.set_xlim(0,max(tt)*1.24);x.invert_yaxis()
        x.set(xlabel='Temps [s]',title='Temps de calcul, hors export')
        for a in ax[i]: a.grid(alpha=.2);a.set_axisbelow(True)
    fig.suptitle('Traction–torsion déphasée sur cylindre entaillé — 1 152 HEXA8',fontsize=15)
    fig.savefig(p,dpi=180)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('results',type=Path)
    a.add_argument('--png',type=Path)
    a=a.parse_args()
    if a.png:plot(a.results,a.png)
    else:
        for label in ('perzyna','gtn'):summarize(a.results/label)
