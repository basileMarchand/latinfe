"""Geometry and quadrature for a single-edge-notched Q4 mesh."""
import numpy as np
from scipy import sparse

def ij(ed):
    shape=(len(ed),ed.shape[1],ed.shape[1])
    return np.broadcast_to(ed[:,:,None],shape).ravel(),np.broadcast_to(ed[:,None,:],shape).ravel()

class NotchMesh:
    """Single smooth geometric notch on y=0, centered at x=L/2."""
    def __init__(self,nx=48,ny=24,L=60.,W=16.,depth=5.,radius_x=6.):
        if nx<4 or nx%2 or ny<2 or not (0<depth<W) or not (0<radius_x<L/2):
            raise ValueError('Invalid mesh geometry')
        ss=np.linspace(-1,1,nx+1)
        xs=L/2*(1+np.sinh(2.4*ss)/np.sinh(2.4))
        yy=np.linspace(0,1,ny+1)
        xx,y=np.meshgrid(xs,yy,indexing='ij')
        delta=np.abs(xx-L/2)
        notch=np.where(delta<radius_x,.5*depth*(1+np.cos(np.pi*delta/radius_x)),0.)
        self.xy=np.column_stack((xx.ravel(),(notch+(W-notch)*y).ravel()))
        j=np.arange(len(self.xy)).reshape(nx+1,ny+1)
        self.cells=np.column_stack([j[:-1,:-1].ravel(),j[1:,:-1].ravel(),
                                    j[1:,1:].ravel(),j[:-1,1:].ravel()])
        self.n=len(self.xy); self.ndof=2*self.n; self.nc=len(self.cells)
        self.ed=(2*self.cells[:,:,None]+[0,1]).reshape(self.nc,8)
        self.right_x=2*j[-1]
        self.fixed=np.sort(np.r_[2*j[0],self.right_x,2*j[0,0]+1])
        self.free=np.setdiff1d(np.arange(self.ndof),self.fixed)
        self.unit=np.zeros(self.ndof); self.unit[self.right_x]=1.
        signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
        b,w,values,grad=[],[],[],[]
        for s in (-1/np.sqrt(3),1/np.sqrt(3)):
            for t in (-1/np.sqrt(3),1/np.sqrt(3)):
                n=np.prod(1+signs*np.array([s,t]),axis=1)/4
                dn=signs*(1+signs[:,::-1]*[t,s])/4
                J=self.xy[self.cells].transpose(0,2,1) @ dn
                det=np.linalg.det(J)
                if (det<=0).any():
                    raise ValueError('Inverted element')
                gr=dn @ np.linalg.inv(J)
                bi=np.zeros((self.nc,3,8))
                bi[:,0,::2]=gr[:,:,0];bi[:,1,1::2]=gr[:,:,1]
                bi[:,2,::2]=gr[:,:,1];bi[:,2,1::2]=gr[:,:,0]
                b.append(bi); w.append(det);values.append(n);grad.append(gr)
        self.B=np.stack(b,axis=1); self.w=np.stack(w,axis=1)
        self.N=np.asarray(values); self.G=np.stack(grad,axis=1)
        qp=np.arange(4*self.nc).reshape(self.nc,4)
        self.Nop=sparse.coo_matrix((np.broadcast_to(self.N,(self.nc,4,4)).ravel(),
                  (np.repeat(qp.ravel(),4),
                   np.broadcast_to(self.cells[:,None,:],(self.nc,4,4)).ravel())),
                  shape=(4*self.nc,self.n)).tocsr()
        gmat=np.einsum('egia,egja,eg->eij',self.G,self.G,self.w,optimize=True)
        self.id=ij(self.cells);self.iu=ij(self.ed)
        self.grad=sparse.coo_matrix((gmat.ravel(),self.id),shape=(self.n,self.n)).tocsr()
        self.wg=self.w.ravel()
        self.volume=self.Nop.T @ self.wg
        self.max_h=float(np.max(np.linalg.norm(np.roll(self.xy[self.cells],-1,axis=1)-self.xy[self.cells],axis=2)))
