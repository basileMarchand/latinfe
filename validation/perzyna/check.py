"""Align Aster Gauss points by spatial coordinates and compare all 84 increments."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--fresh',type=Path)
opts=parser.parse_args()
with np.load('fields_compact.npz',allow_pickle=False) as d:
    d={k:d[k] for k in d.files}
with np.load('aster_fields.npz',allow_pickle=False) as r:
    g,r=(r['gauss'],{k:r[k] for k in r.files})
want=np.einsum('qn,cnj->cqj',d['gauss_shape_functions'],d['xyz_mm'][d['cells']]).reshape(-1,3)
g=g.reshape(-1,4)
dist,pick=cKDTree(g[:,:3]).query(want,k=1)
assert len(np.unique(pick))==len(pick)==len(g)
assert dist.max()<1e-10
wg=d['weights']
np.testing.assert_allclose(wg,g[pick,3],atol=1e-10,rtol=0.)
np.testing.assert_allclose(d['time_s'],r['time_s'],atol=1e-13,rtol=0.)
p=r['fields'].reshape(len(d['time_s']),-1,3)[:,pick]
dp=np.diff(p[:,:,0],axis=0,prepend=0.)
dis=((p[:,:,1]-15000*p[:,:,0])*dp)@wg/1000.
dis_cycle=dis.reshape(3,28).sum(axis=1)
def unshuffle(a):
    shape=tuple(d['gauss_shape'])
    return np.ascontiguousarray(a.T).reshape(-1).view('<u8').reshape(shape)
base=np.bitwise_xor.accumulate(unshuffle(d['reference_delta_bytes']),axis=0)
refs={'newton':base.view('<f8'),'latin':(base^unshuffle(d['solver_delta_bytes'])).view('<f8')}
curves={k:d[k+'_curve'] for k in refs}
if opts.fresh:
    with np.load(opts.fresh,allow_pickle=False) as fresh:
        for key in ('time_s','displacement_mm'):
            np.testing.assert_array_equal(fresh[key],d[key])
        refs={k:fresh[k] for k in refs}
        curves={k:fresh[k+'_curve'] for k in curves}
metrics={'compared_to':'fresh' if opts.fresh else 'archive','gauss_xyz_mm_abs_max':float(dist.max()),'gauss_weights_mm3_abs_max':float(np.max(np.abs(wg-g[pick,3])))}
limit=[1e-7,2e-4,2e-4]
for k,v in refs.items():
    c=curves[k]
    em=np.max(np.abs(p-v),axis=(0,1))
    ef=max(abs(r['force_N']-c[:,1]))
    ed=max(abs(dis_cycle-c[:,4].reshape(3,28).sum(axis=1)))
    np.testing.assert_array_less(em,limit)
    assert ef<2e-3
    assert ed<1e-5
    metrics[k]={'force_N_abs_max':float(ef),'p_abs_max':float(em[0]),'von_mises_MPa_abs_max':float(em[1]),'mean_stress_MPa_abs_max':float(em[2]),'cycle_dissipation_J_abs_max':float(ed)}
Path('comparison.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics,indent=2))
np.savetxt('comparison_history.csv',np.c_[r['time_s'],d['displacement_mm'],r['force_N'],curves['newton'][:,1],curves['latin'][:,1],p[:,:,0]@wg/wg.sum(),dis],delimiter=',',header='time_s,displacement_mm,aster_force_N,newton_force_N,latin_force_N,aster_pmean,aster_dissipation_J',comments='')
