"""Generate an ASTER mesh from the archived physical mesh without remeshing."""
import json
import sys
import numpy as np
from pathlib import Path
src=Path(sys.argv[1] if len(sys.argv)>1 else 'fields_compact.npz')
with np.load(src,allow_pickle=False) as d:
    xyz=d['xyz_mm']; cells=d['cells']; path=d['displacement_mm']; ts=d['time_s']
def groups(xyz):
    left=np.flatnonzero(xyz[:,0]==xyz[:,0].min())
    right=np.flatnonzero(xyz[:,0]==xyz[:,0].max())
    centre=left[np.argmin(np.sum(xyz[left,1:]**2,axis=1))]
    candidates=left[np.isclose(xyz[left,2],0.,atol=1e-14,rtol=0.)]
    radial=candidates[np.argmax(xyz[candidates,1])]
    return {'LEFT':left,'RIGHT':right,'CENTRE':[centre],'RADIAL':[radial]}
with open('coupon.mail','w') as f:
    f.write('TITRE\n Notched cylinder from the LATIN Perzyna benchmark\nFINSF\nCOOR_3D\n')
    for i,coords in enumerate(xyz):
        f.write(' N%06d %.15E %.15E %.15E\n'%(i,*coords))
    f.write('FINSF\nHEXA8\n')
    for i,cell in enumerate(cells):
        f.write(' E%06d '%i+' '.join('N%06d'%j for j in cell)+'\n')
    f.write('FINSF\n')
    for name,ids in groups(xyz).items():
        f.write('GROUP_NO\n '+name+'\n')
        for k in range(0,len(ids),8):
            f.write(' '+' '.join('N%06d'%j for j in ids[k:k+8])+'\n')
        f.write('FINSF\n')
    f.write('FIN\n')
assert len(path)==84 and len(cells)==1152
Path('path.json').write_text(json.dumps({'t':np.r_[0.,ts].tolist(),'u':np.r_[0.,path].tolist()}))
