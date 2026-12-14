"""GTN verification: match quadrature, input grid and the four published tight budgets."""
import argparse,csv,json,re
from itertools import product
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def fields(p):
    with np.load(p,allow_pickle=False) as d:
        return {k:d[k] for k in d.files}

def rows(p):
    return list(csv.DictReader(open(p)))

def vec(h,k):
    return np.array([float(r[k]) for r in h])

def err(x,y):
    return float(np.max(np.abs(x-y)))

def check(fresh=Path(".")):
    mesh=fields('reference_mesh.npz')
    actual=fields('aster_fields.npz')
    ref=fields('reference_fields.npz')
    times=ref['time_s']
    assert len(times)==48 and actual['fields'].shape==(48,1152,8,3)
    np.testing.assert_allclose(actual['time_s'],times,rtol=0,atol=2e-14)
    # The archived French code_aster log records attempted physical time steps.
    log=Path('aster.mess').read_text()
    steps=re.findall(r'(?:Instant de calcul|Calculation time|Computation time):\s+([0-9.eE+-]+)\s+- (?:Niveau de d.coupe|Subdivision level|Cutback level):\s+([0-9]+)',log)
    assert len(steps)==48 and all(int(level)==1 for _,level in steps)
    np.testing.assert_allclose([float(t) for t,_ in steps],times,atol=2e-13,rtol=0.)

    vert=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                   [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    loc=np.array(list(product((-1,1),repeat=3)))/np.sqrt(3)
    N=(1+loc[:,None,:]*vert[None,:,:]).prod(axis=2)/8
    gp=np.einsum('qn,cnj->cqj',N,mesh['xyz_mm'][mesh['cells']]).reshape(-1,3)
    quad=actual['gauss'].reshape(-1,4)
    distances,order=cKDTree(quad[:,:3]).query(gp)
    assert len(np.unique(order))==len(gp)==len(quad)==9216
    assert distances.max()<1e-10
    wg=mesh['weights']
    we=err(wg,quad[order,3]); assert we<1e-10
    a=actual['fields'].reshape(48,9216,3)[:,order]
    assert np.isfinite(a).all()
    assert np.min(a[:,:,0])>=-1e-10 and np.diff(a[:,:,0],axis=0).min()>=-1e-10
    assert np.min(a[:,:,2])>0.
    # Use the same physical notch ROI as the published trajectory check.
    d=np.abs(gp[:,0]-30.)
    radius=8.-1.25*(1+np.cos(np.pi*d/5))
    roi=(d<=2.5)&(np.linalg.norm(gp[:,1:],axis=-1)>=radius-1)
    assert roi.sum()==352
    pn=a[:,roi,0]@wg[roi]/wg[roi].sum()
    assert a[:,:,2].max()>.05 and a[:,:,2].max()<.18
    metrics={'steps':len(times),'cells':len(mesh['cells']),'gauss_points':len(gp),
             'gauss_xyz_mm_abs_max':float(distances.max()),'gauss_weights_mm3_abs_max':we,
             'peak_porosity':float(a[:,:,2].max()),'first_step_above_coalescence_threshold':int(np.where(a[:,:,2].max(axis=1)>.05)[0][0]+1),
             'thresholds':{'force_N_rel_inf':1e-4,'torque_Nmm_rel_inf':1e-4,'p_notch_abs_inf':5e-6,'porosity_abs_inf':5e-6}}
    curves=[times,actual['force_N'],actual['torque_Nmm'],pn,a[:,:,2].max(axis=1)]
    hdr=['time_s','aster_force_N','aster_torque_Nmm','aster_p_notch','aster_max_f']
    for label,ff,hh in [('reference','reference_fields.npz','reference_history.csv'),
                         ('latin_w1','latin_w1_fields.npz','latin_w1_history.csv')]:
        rf=fields(fresh/ff)
        h=rows(fresh/hh)
        assert np.array_equal(rf['time_s'],times) and rf['field_names'].tolist()==['p','von_Mises_MPa','porosity']
        assert np.array_equal(vec(h,'time_s'),times)
        force,torque,pnotch,fmax=[vec(h,k) for k in ('force_N','torque_Nmm','p_notch','porosity_max')]
        np.testing.assert_allclose(rf['fields'][:,roi,0]@wg[roi]/wg[roi].sum(),pnotch,rtol=0,atol=2e-15)
        np.testing.assert_allclose(rf['fields'][:,:,2].max(axis=1),fmax,rtol=0,atol=2e-15)
        m={'force_N_abs_max':err(actual['force_N'],force), 'torque_Nmm_abs_max':err(actual['torque_Nmm'],torque),
           'p_field_abs_max':err(a[:,:,0],rf['fields'][:,:,0]),'von_mises_MPa_abs_max':err(a[:,:,1],rf['fields'][:,:,1]),
           'p_notch_abs_inf':err(pn,pnotch),'porosity_abs_inf':err(a[:,:,2],rf['fields'][:,:,2])}
        m['force_N_rel_inf']=m['force_N_abs_max']/float(np.max(np.abs(force)))
        m['torque_Nmm_rel_inf']=m['torque_Nmm_abs_max']/float(np.max(np.abs(torque)))
        m['passes_tight']=all(m[k]<=limit for k,limit in metrics['thresholds'].items())
        metrics[label]=m
        curves.extend([force,torque,pnotch,fmax])
        hdr.extend(label+'_'+x for x in ('force_N','torque_Nmm','p_notch','max_f'))
    Path('comparison.json').write_text(json.dumps(metrics,indent=2)+'\n')
    np.savetxt('comparison_history.csv',np.column_stack(curves),delimiter=',',header=','.join(hdr),comments='')
    print(json.dumps(metrics,indent=2))
    assert metrics['reference']['passes_tight'] and metrics['latin_w1']['passes_tight']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh',type=Path,default=Path('.'))
    check(parser.parse_args().fresh)
