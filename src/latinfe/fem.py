"""GTN on a notched plane-strain coupon, with cached affine elastic predictors."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from petsc4py import PETSc as P
from latinfe.mandel import PLANE

class Factor:
    def __init__(self,a):
        if not P.Sys.hasExternalPackage('mumps') or np.dtype(P.ScalarType)!=np.dtype('float64'):
            raise RuntimeError('Real double PETSc with MUMPS required')
        a=a.tocsr(copy=True);a.eliminate_zeros()
        self.m=P.Mat().createAIJ(size=a.shape,csr=(a.indptr.astype(P.IntType),a.indices.astype(P.IntType),a.data),comm=P.COMM_SELF)
        self.k=P.KSP().create(P.COMM_SELF)
        try:
            self.k.setOperators(self.m);self.k.setType('preonly')
            pc=self.k.getPC();pc.setType('lu');pc.setFactorSolverType('mumps')
            self.k.setErrorIfNotConverged(True);self.k.setUp()
        except BaseException:
            self.close()
            raise
    def solve(self,f):
        r=P.Vec().createWithArray(np.array(f,dtype=float,order='C',copy=True),comm=P.COMM_SELF)
        x=r.duplicate()
        try:
            self.k.solve(r,x);return x.array.copy()
        finally:
            x.destroy();r.destroy()
    def batch(self,rhs):
        b=P.Mat().createDense(rhs.shape,comm=P.COMM_SELF)
        x=P.Mat().createDense(rhs.shape,comm=P.COMM_SELF)
        try:
            v=b.getDenseArray()
            v[...]=rhs
            del v
            b.assemble()
            self.k.matSolve(b,x)
            return x.getDenseArray().copy()
        finally:
            x.destroy();b.destroy()
    def close(self):
        self.k.destroy();self.m.destroy()
    def __enter__(self): return self
    def __exit__(self,*_):self.close()

@dataclass
class Work:
    factors_elastic:int=0
    factors_tangent:int=0
    phi_evals:int=0
    global_newton_updates:int=0
    constitutive_batches:int=0
    plastic_steps:int=0
    elastic_steps:int=0
    elastic_groups:int=0
    elastic_rhs:int=0

class Model:
    def __init__(self,mesh,law):
        self.m=mesh;self.law=law
        self.T=getattr(mesh,'transform',PLANE)
        self.ncomp=self.T.shape[1]
        self.nq=mesh.w.shape[1]
        self.Cp=self.T.T @ law.C @ self.T
        self.ng=mesh.nc*self.nq
    def strain(self,u):
        e=np.einsum('egaj,ej->ega',self.m.B,u[self.m.ed],optimize=True).reshape(self.ng,self.ncomp)
        return e @ self.T.T
    def force(self,s):
        mesh=self.m
        t=(s @ self.T).reshape(mesh.nc,self.nq,self.ncomp)
        f=np.einsum('egaj,ega,eg->ej',mesh.B,t,mesh.w,optimize=True)
        return np.bincount(mesh.ed.ravel(),weights=f.ravel(),minlength=mesh.ndof)
    def stiffness(self,Cp):
        mesh=self.m
        c=np.broadcast_to(Cp,(self.ng,self.ncomp,self.ncomp)).reshape(mesh.nc,self.nq,self.ncomp,self.ncomp)
        k=np.einsum('egai,egab,egbj,eg->eij',mesh.B,c,mesh.B,mesh.w,optimize=True)
        return sparse.coo_matrix((k.ravel(),mesh.iu),shape=(mesh.ndof,mesh.ndof)).tocsr()
    def update(self,u,z,work,need_tangent=False):
        work.constitutive_batches+=1
        e=self.strain(u)
        if need_tangent:
            c,values=self.law.tangent(e,z)
            Ct=np.asarray(c)
        else:
            values=self.law.evaluate(e,z)
            Ct=None
        s,zz,err=map(np.asarray,values)
        return s,zz,float(np.max(err)),Ct

    def nonlinear(self,a,old,u0,work,rtol=2e-9,elastic_factor=None):
        m=self.m; u=u0.copy()
        carry=None
        for it in range(60 if elastic_factor is None else 650):
            s,z,local,ct=self.update(u,old,work,elastic_factor is None) if carry is None else carry
            f=self.force(s)
            if not np.isfinite(f).all() or (ct is not None and not np.isfinite(ct).all()):
                raise RuntimeError(f'Material local or tangent rejected at a={a:.6g}, local residual={local:.2e}')
            res=float(np.linalg.norm(f[m.free]))
            if res<=rtol*max(1.,np.linalg.norm(f[m.fixed])):
                return u,s,z,res,local
            du=np.zeros(m.ndof)
            if elastic_factor is None:
                Ct=self.T.T @ ct @ self.T if self.ncomp!=6 else ct
                k=self.stiffness(Ct)
                with Factor(k[m.free][:,m.free]) as sol:
                    du[m.free]=sol.solve(-f[m.free]);work.factors_tangent+=1
            else:
                du[m.free]=elastic_factor.solve(-f[m.free])
            for j in range(16):
                beta=.5**j
                un=u+beta*du
                candidate=self.update(un,old,work)
                trial=candidate[0]
                fn=self.force(trial)
                rn=np.linalg.norm(fn[m.free])
                if np.isfinite(rn) and rn<=(1-1e-4*beta)*res:
                    u=un
                    if elastic_factor is not None:carry=candidate
                    break
            else:
                raise RuntimeError(f'Global line search stalled at a={a:.7g}, residual={res:.3e}')
            work.global_newton_updates+=1
        raise RuntimeError(f'Newton global iteration cap at a={a:.7g}')
