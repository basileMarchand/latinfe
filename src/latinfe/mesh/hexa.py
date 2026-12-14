"""Body-fitted 3D single-edge-notched coupon, full-integration HEXA8."""
from itertools import product
import numpy as np
from latinfe.mesh.q4 import ij

# VTK_HEXAHEDRON ordering, with the x and y local axes in the lower quadrilateral.
SIGNS=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])

def section(ncore,nr):
    """Unit disk: central square plus a ring mesh, all conforming Q4."""
    if ncore<2 or ncore%2 or nr<1:
        raise ValueError('Require even ncore >= 2 and nr >= 1')
    n=ncore
    t=np.linspace(-.48,.48,n+1)
    Y,Z=np.meshgrid(t,t,indexing='ij')
    yz=np.column_stack((Y.ravel(),Z.ravel()))
    j=np.arange(len(yz)).reshape(n+1,n+1)
    quads=np.column_stack([j[:-1,:-1].ravel(),j[1:,:-1].ravel(),j[1:,1:].ravel(),j[:-1,1:].ravel()])
    edge=np.r_[j[:-1,0],j[-1,:-1],j[:0:-1,-1],j[0,:0:-1]]
    core=yz[edge]
    circle=core/np.linalg.norm(core,axis=1)[:,None]
    prev=edge
    for a in np.linspace(0,1,nr+1)[1:]:
        idx=np.arange(len(yz),len(yz)+len(edge))
        yz=np.vstack((yz,core+a*(circle-core)))
        quads=np.vstack((quads,np.column_stack([prev,idx,np.roll(idx,-1),np.roll(prev,-1)])))
        prev=idx
    return yz,quads,j[n//2,n//2],prev[len(edge)//4+n//2]

class HexaCoupon:
    """Full 360-degree circumferential groove in a cylindrical tensile bar."""
    def __init__(self,nx=24,ncore=4,nr=2,L=60.,R=8.,depth=2.5,halfwidth=5.,*,reference_grid=None):
        if nx<4 or nx%2 or not (0<=depth<R) or not (0<halfwidth<L/2):
            raise ValueError('Invalid grooved-cylinder dimensions')
        ss=np.linspace(-1.,1.,nx+1)
        xs=L/2*(1+np.sinh(2.4*ss)/np.sinh(2.4))
        d=np.abs(xs-L/2)
        r=R-np.where(d<halfwidth,.5*depth*(1+np.cos(np.pi*d/halfwidth)),0.)
        yz,q,center,radial=section(ncore,nr)
        ns=len(yz)
        self.xyz=np.column_stack((np.repeat(xs,ns),(r[:,None,None]*yz).reshape(-1,2)))
        self.xy=self.xyz
        lo=q[None,:,:]+ns*np.arange(nx)[:,None,None]
        hi=lo+ns
        self.cells=np.stack((lo[:,:,0],hi[:,:,0],hi[:,:,1],lo[:,:,1],
                             lo[:,:,3],hi[:,:,3],hi[:,:,2],lo[:,:,2]),axis=-1).reshape(-1,8)
        if reference_grid is not None:
            xyz_ref, cells_ref = reference_grid
            # Verify topology and the analytic geometry, then use the exact
            # archived coordinates for assembly (not the host's transcendentals).
            np.testing.assert_array_equal(self.cells, cells_ref)
            np.testing.assert_allclose(self.xyz, xyz_ref, rtol=0., atol=1e-12)
            self.xyz = np.array(xyz_ref, copy=True)
            self.xy = self.xyz
            self.cells = np.array(cells_ref, copy=True)
            xs = self.xyz[::ns, 0].copy()
        self.n=len(self.xyz);self.ndof=3*self.n;self.nc=len(self.cells)
        self.ed=(3*self.cells[:,:,None]+np.arange(3)).reshape(self.nc,24)
        self.right_x=3*(nx*ns+np.arange(ns))
        # Two transverse constraints at the centre, one at the positive-Y
        # edge in the same cross-section. Traction-free lateral surface.
        self.pins=np.array([3*center+1,3*center+2,3*radial+2])
        self.fixed=np.sort(np.r_[3*np.arange(ns),self.right_x,self.pins])
        self.free=np.setdiff1d(np.arange(self.ndof),self.fixed)
        self.unit=np.zeros(self.ndof);self.unit[self.right_x]=1.
        self.axial_nodes=xs
        self.radii=r
        self.section_cells=q
        self.section_xy=yz
        self.nx,self.ncore,self.nr=nx,ncore,nr
        self.outer_radius=R
        self.root_radius=R-depth
        self.groove_halfwidth=halfwidth
        self.dims=(L,2*R,2*R)
        self.transform=np.eye(6)
        self.iu=ij(self.ed)
        ev=self.xyz[self.cells]
        b=[];w=[];values=[]
        for pt in product((-1/np.sqrt(3),1/np.sqrt(3)),repeat=3):
            r=1+SIGNS*np.asarray(pt)
            N=r.prod(axis=1)/8
            dn=np.column_stack([SIGNS[:,a]*np.prod(r[:,np.arange(3)!=a],axis=1)/8 for a in range(3)])
            J=ev.transpose(0,2,1)@dn
            det=np.linalg.det(J)
            if np.any(det<=0): raise ValueError('Inverted HEXA8')
            gr=dn@np.linalg.inv(J)
            bi=np.zeros((self.nc,6,24))
            for a in range(3):bi[:,a,a::3]=gr[:,:,a]
            for k,(a,c) in enumerate(((0,1),(0,2),(1,2)),start=3):
                bi[:,k,a::3]=gr[:,:,c]/np.sqrt(2)
                bi[:,k,c::3]=gr[:,:,a]/np.sqrt(2)
            b.append(bi);w.append(det);values.append(N)
        self.B=np.stack(b,axis=1)
        self.w=np.stack(w,axis=1)
        self.N=np.asarray(values)
        self.wg=self.w.ravel()
        self.max_h=float(max(np.linalg.norm(ev[:,a]-ev[:,c],axis=1).max() for a,c in
                       [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]))
