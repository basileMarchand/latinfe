"""Nonproportional small-strain tension/torsion on the archived notched cylinder."""
import argparse, csv, json, os, platform, hashlib
from dataclasses import asdict
from pathlib import Path
import numpy as np
from latinfe.mesh.hexa import HexaCoupon
from latinfe.materials.gtn import GTN, DEV, PHI_TOL
from latinfe.materials.gtn_profiled import ProfiledMixedGTN
from latinfe.materials.perzyna import Parameters, Perzyna
from latinfe.materials.adapters import GTNAdapter, PerzynaAdapter
from latinfe.solvers.history import SolverOptions, solve_modal

class TorsionCoupon(HexaCoupon):
    """Use nodal radial/tangential displacement coordinates only on end faces."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        x,y,z=self.xyz.T
        r=np.hypot(y,z)
        end=(x==x.min())|(x==x.max())
        rim=end&(r>0)
        self.Q=np.broadcast_to(np.eye(3),(self.n,3,3)).copy()
        self.Q[rim,1,1]=self.Q[rim,2,2]=y[rim]/r[rim]
        self.Q[rim,2,1]=z[rim]/r[rim]
        self.Q[rim,1,2]=-z[rim]/r[rim]
        self.B=np.einsum('egank,enkj->eganj',self.B.reshape(self.nc,8,6,8,3),
                         self.Q[self.cells],optimize=True).reshape(self.B.shape)
        self.fixed=np.sort(np.r_[3*np.flatnonzero(end),3*np.flatnonzero(rim)+2,
                 3*np.flatnonzero(end&~rim)+1,3*np.flatnonzero(end&~rim)+2])
        self.free=np.setdiff1d(np.arange(self.ndof),self.fixed)
        self.load_modes=np.zeros((2,self.ndof))
        self.load_modes[0,self.right_x]=1
        self.load_modes[1,self.right_x+2]=r[self.right_x//3]
        self.unit=self.load_modes[0]

    def cartesian(self,u):
        return np.einsum('nij,...nj->...ni',self.Q,np.asarray(u).reshape(*u.shape[:-1],self.n,3))

def loading(npc,cycles,axial,angle,dt):
    if npc<8 or npc%4 or cycles<1 or dt<=0 or not np.isfinite([dt,axial,angle]).all():
        raise ValueError('Need a whole number of cycles and steps per cycle divisible by 4')
    k=np.arange(1,npc*cycles+1)
    phase=2*np.pi*(k%npc)/npc
    torsion=angle*np.sin(phase)
    torsion[(k%(npc//2))==0]=0
    return dt*k,np.column_stack((axial*(1-np.cos(phase))/2,torsion))

class NotchObservables:
    """Force, torque, and Gauss fields on the grooved-cylinder benchmark."""
    def __init__(self, law, perzyna):
        self.law, self.perzyna = law, perzyna

    def allocate(self, mesh, path, ng):
        gauss=np.einsum('gn,enq->egq',mesh.N,mesh.xyz[mesh.cells]).reshape(-1,3)
        rg=np.linalg.norm(gauss[:,1:],axis=1)
        d=np.abs(gauss[:,0]-mesh.dims[0]/2)
        R=mesh.outer_radius-(mesh.outer_radius-mesh.root_radius)*.5*(1+np.cos(np.pi*d/mesh.groove_halfwidth))
        root=(d<=2.5)&(rg>=R-1)
        assert root.any()
        return [],np.empty((len(path),ng,3)),root

    def record(self, result, i, S, Z, z, elastic, model, path):
        records,fields,root=result
        mesh=model.m; h=mesh.load_modes; law=self.law; pz=self.perzyna
        previous=z[:,6]
        for a,(s,zn) in enumerate(zip(S,Z),start=i):
            force,torque=h@model.force(s)
            vm=np.sqrt(1.5)*np.linalg.norm(s@DEV,axis=-1)
            p=zn[:,6]; f=np.zeros_like(p) if pz else zn[:,7]
            diss=float(((vm-law.p.H*p)*(p-previous))@mesh.wg/1000) if pz else None
            records.append(dict(step=a+1,axial_mm=path[a,0],rotation_rad=path[a,1],
                    force_N=force,torque_Nmm=torque,p_notch=float(p[root]@mesh.wg[root]/mesh.wg[root].sum()),
                    p_max=float(p.max()),porosity_max=float(f.max()) if not pz else None,
                    dissipation_J=diss,elastic_skip=elastic))
            fields[a,:,0]=p;fields[a,:,1]=vm;fields[a,:,2]=s[:,:3].mean(axis=1) if pz else f
            previous=p

    def summary(self,result):
        return {'notch_gauss':int(result[2].sum())}

    def finish(self,result):
        return result[:2]

def solve(mesh,law,path,npc,method,tol,*,skip=True,maxit=800,reject_merit_growth=True,observer=None,mixed_gtn=None,
          anderson_depth=5,relaxation=.6):
    pz=isinstance(law,Perzyna)
    material=PerzynaAdapter(law) if pz else GTNAdapter(law,mixed_gtn)
    options=SolverOptions(elastic_skip=skip,max_sweeps=maxit,reject_merit_growth=reject_merit_growth,
                          anderson_depth=anderson_depth,relaxation=relaxation)
    return solve_modal(mesh,material,NotchObservables(law,pz),path,npc,method,tol,options=options,observer=observer)

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('law',choices=['gtn','perzyna'])
    parser.add_argument('methods',nargs='+',choices=['reference','newton','w1','w2','w4','w8','w48'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=48)
    parser.add_argument('--cycles',type=int,default=1)
    parser.add_argument('--axial',type=float,default=.52)
    parser.add_argument('--angle',type=float,default=.055)
    parser.add_argument('--dt',type=float,default=.1)
    parser.add_argument('--newton-tol',type=float,default=2e-9)
    parser.add_argument('--latin-tol',type=float,default=2e-7)
    parser.add_argument('--reference-tol',type=float,default=2e-11)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--no-elastic-skip',action='store_true')
    parser.add_argument('--anderson-depth',type=int,default=5,choices=(0,5))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    mesh=TorsionCoupon()
    with np.load(Path(__file__).with_name('reference_mesh.npz')) as ref:
        for a,k in [(mesh.xyz,'xyz_mm'),(mesh.cells,'cells'),(mesh.wg,'weights')]:
            np.testing.assert_array_equal(a,ref[k])
    time,path=loading(args.steps,args.cycles,args.axial,args.angle,args.dt)
    import jax
    from petsc4py import PETSc as P
    law=GTN() if args.law=='gtn' else Perzyna(Parameters(dt=args.dt))
    args.out.joinpath('config.json').write_text(json.dumps(vars(args)|dict(out=str(args.out),
           material=asdict(law.p),numpy=np.__version__,jax=jax.__version__,petsc=P.Sys.getVersion(),
           python=platform.python_version(),affinity=sorted(os.sched_getaffinity(0)),
           mesh_sha256=hashlib.sha256(mesh.xyz.tobytes()+mesh.cells.tobytes()).hexdigest()),indent=2))
    stats=[]
    for rep in range(args.repeats):
        for method in args.methods if rep%2==0 else args.methods[::-1]:
            tol=args.reference_tol if method=='reference' else args.newton_tol if method=='newton' else args.latin_tol
            rec,field,win,st=solve(mesh,law,path,args.steps,method,tol,skip=not args.no_elastic_skip,anderson_depth=args.anderson_depth)
            for row,ts in zip(rec,time):row['time_s']=ts
            stats.append(dict(method=method,rep=rep,tol=tol,**st))
            write_csv(args.out/'runs.csv',stats)
            if rep==0:
                write_csv(args.out/f'{method}_history.csv',rec)
                write_csv(args.out/f'{method}_windows.csv',win)
                np.savez_compressed(args.out/f'{method}_fields.npz',fields=field,time_s=time,
                     field_names=['p','von_Mises_MPa','mean_stress_MPa' if args.law=='perzyna' else 'porosity'])
            print(method,rep,st['seconds'], 'elastic',st['elastic_steps'],'sweeps',st['sweeps'],
                  'fmax', max(r['porosity_max'] or 0 for r in rec),flush=True)

if __name__=='__main__':main()
