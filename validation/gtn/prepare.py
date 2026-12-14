"""Reproduce the exact archived mesh, grips and prescribed time path."""
import csv,json
from pathlib import Path
import numpy as np
with np.load('reference_mesh.npz',allow_pickle=False) as d:
    xyz=d['xyz_mm'];cells=d['cells']
rows=list(csv.DictReader(open('reference_history.csv')))
assert len(rows)==48 and xyz.shape==(1425,3) and cells.shape==(1152,8)
left=np.flatnonzero(xyz[:,0]==xyz[:,0].min())
right=np.flatnonzero(xyz[:,0]==xyz[:,0].max())
radius=np.linalg.norm(xyz[:,1:],axis=1)
axis=np.r_[left[radius[left]==0],right[radius[right]==0]]
with open('coupon.mail','w') as f:
    f.write('TITRE\n GTN notched cylinder, traction-torsion\nFINSF\nCOOR_3D\n')
    for i,coords in enumerate(xyz):
        f.write(' N%06d %.15E %.15E %.15E\n'%(i,*coords))
    f.write('FINSF\nHEXA8\n')
    for i,c in enumerate(cells):
        f.write(' E%06d '%i+' '.join('N%06d'%j for j in c)+'\n')
    f.write('FINSF\n')
    for name,ids in ({'LEFT':left,'RIGHT':right,'AXIS':axis}|{'N%06d'%i:[i] for i in np.r_[left,right] if radius[i]>0}).items():
        f.write('GROUP_NO\n '+name+'\n')
        for k in range(0,len(ids),8):
            f.write(' '+' '.join('N%06d'%j for j in ids[k:k+8])+'\n')
        f.write('FINSF\n')
    f.write('FIN\n')
def links(end):
    ls=[]
    for i in end[radius[end]>0]:
        n='N%06d'%i
        y,z=xyz[i,1:]
        rr=radius[i]
        terms=[(d,float(a)) for d,a in (('DY',-z/rr),('DZ',y/rr)) if a!=0]
        ls.append([n,terms,float(rr)])
    return ls
assert len(left)+len(right)+2*len(axis)+len(links(left))+len(links(right)) == 3*len(xyz)-4045
keys={'t':'time_s','u':'axial_mm','a':'rotation_rad'}
Path('path.json').write_text(json.dumps({k:[0.]+[float(r[src]) for r in rows] for k,src in keys.items()}
                                       |{'left':links(left),'right':links(right)}))
