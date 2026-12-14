"""Small-strain associated GTN return mapping, double precision, Mandel notation."""
from dataclasses import dataclass
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as j
from jax.scipy.special import ndtr
import numpy as np
from latinfe.mandel import I, VOL, DEV, PLANE
PHI_TOL=2e-10
ROOT_TOL=2e-11

@dataclass(frozen=True)
class Parameters:
    E:float=210000.
    nu:float=.30
    Y0:float=250.
    H:float=3000.
    q1:float=1.5
    q2:float=1.
    q3:float=2.25
    f0:float=.018
    fc:float=.050
    ff:float=.18
    fN:float=.035
    eN:float=.045
    sN:float=.017

class GTN:
    def __init__(self,p=Parameters()):
        if not (0<p.f0<p.fc<p.ff<1 and p.q1>0 and p.q2>0 and p.q3>0 and p.H>=0 and p.sN>0):
            raise ValueError('Invalid GTN parameters')
        self.p=p
        G=p.E/(2*(1+p.nu)); K=p.E/(3*(1-2*p.nu))
        self.C=3*K*VOL+2*G*DEV
        self.S=np.linalg.inv(self.C)
        C=j.asarray(self.C); S=j.asarray(self.S); dv=j.asarray(DEV); ident=j.asarray(I)
        gm,km,h=G/p.Y0,K/p.Y0,p.H/p.Y0
        # The positive root of (1-q1 f*)² with default q3=q1².
        if abs(p.q3-p.q1*p.q1)>1e-10:
            raise ValueError('This prototype requires q3=q1² for the f-star cap')
        fu=1./p.q1
        def effective(f):
            return j.where(f<=p.fc,f,p.fc+(fu-p.fc)*(f-p.fc)/(p.ff-p.fc))
        def terms(q,m,pm,f):
            y=1+h*pm
            fs=effective(f)
            arg=j.clip(1.5*p.q2*m/y,-30.,30.)
            phi=(q/y)**2+2*p.q1*fs*j.cosh(arg)-1-p.q3*fs*fs
            tr=3*p.q1*p.q2*fs*j.sinh(arg)/y
            return phi,tr,y

        def equations(x,b):
            qt,mt,oldpm,oldf=b
            q,m,lam,da,f=x
            phi,tr,y=terms(q,m,oldpm+da,f)
            nuc=p.fN*(ndtr((oldpm+da-p.eN)/p.sN)-ndtr((oldpm-p.eN)/p.sN))
            return j.array([q*(1+6*gm*lam/y**2)-qt,
                m+km*lam*tr-mt,phi,da-lam*(2*(q/y)**2+m*tr)/((1-f)*y),
                f-oldf-(1-f)*lam*tr-nuc])
        jac=jax.jacfwd(equations,argnums=0)

        def trial_root(b):
            return j.array([b[0],b[1],0.,0.,b[3]])

        def root_iter(b,x0):
            def cond(branch):
                i,x,n=branch
                return (i<32)&(n>ROOT_TOL)&j.isfinite(n)
            def step(branch):
                i,x,n=branch
                dx=j.linalg.solve(jac(x,b),equations(x,b))
                def accept(ls_state):
                    k,t,r=ls_state
                    return (k<15)&(~j.isfinite(r)|(r>=n))
                def backtrack(ls_state):
                    k,_,_=ls_state
                    y=x-(.5**k)*dx
                    valid=(y[0]>=-1e-12)&(y[2]>=-1e-12)&(y[3]>=-1e-12)&(y[4]>1e-9)&(y[4]<p.ff)
                    v=j.where(valid,j.max(j.abs(equations(y,b))),j.inf)
                    return k+1,y,v
                _,y,r=jax.lax.while_loop(accept,backtrack,(0,x,j.inf))
                return i+1,y,r
            return jax.lax.while_loop(cond,step,(0,x0,j.max(j.abs(equations(x0,b)))))

        @jax.custom_jvp
        def root(b):
            return root_iter(b,trial_root(b))[1]
        @root.defjvp
        def root_derivative(prim,tang):
            (b,),(db,)=prim,tang
            x=root(b)
            rlin=jax.jvp(lambda v:equations(x,v),(b,),(db,))[1]
            return x,-j.linalg.solve(jac(x,b),rlin)

        def invariants(s):
            dev=dv @ s
            m=j.dot(s,ident)/3.
            q=j.sqrt(j.maximum(1.5*j.dot(dev,dev),1e-30))
            return dev,q,m
        def phi(s,z):
            _,q,m=invariants(s/p.Y0)
            return terms(q,m,z[6],z[7])[0]
        def update(e,z,seed=None,diagnostics=False):
            # Diagnostics count selected plastic iterations separately from
            # batched lanes occupied by the solver, including elastic lanes.
            tr=C @ (e-z[:6])
            dev,q,m=invariants(tr/p.Y0)
            qp=z[6]; fp=z[7]
            v=terms(q,m,qp,fp)[0]
            def plastic():
                b=j.array([q,m,qp,fp])
                accepted=j.asarray(False)
                if diagnostics:
                    trial=trial_root(b)
                    initial=trial
                    if seed is not None:
                        valid=(v>PHI_TOL)&j.isfinite(seed).all()&(seed[0]>=0)&(seed[2]>=0)&(seed[3]>=0)&(seed[4]>1e-9)&(seed[4]<p.ff)
                        n0=j.max(j.abs(equations(trial,b)))
                        nw=j.max(j.abs(equations(seed,b)))
                        accepted=valid&j.isfinite(nw)&(nw<n0)
                        initial=j.where(accepted,seed,trial)
                    it,x,_=root_iter(b,initial)
                else:
                    x=root(b)
                s,pressure,lam,da,f=x
                _,_,y=terms(s,pressure,qp+da,f)
                sig=p.Y0*(dev/(1+6*gm*lam/y**2)+pressure*ident)
                err=j.max(j.abs(equations(x,b)))
                # Refuse loss of the local branch rather than delete material silently.
                ok=(err<2e-9)&(f<p.ff)&(da>=-1e-11)&(lam>=-1e-11)
                nxt=j.concatenate((e-S @ sig,j.array([qp+da,f])))
                nan=j.where(ok,1.,j.nan)
                if diagnostics:
                    return sig*nan,nxt*nan,err,x,it,accepted
                return sig*nan,nxt*nan,err
            def elastic():
                return tr,z,j.asarray(0.,dtype=e.dtype)
            is_plastic=v>PHI_TOL
            if diagnostics:
                # The history kernel is vmapped. This explicit selection
                # matches baseline control flow, retaining actual loop counts.
                sig,zz,res,x,it,accepted=plastic()
                es,ez,er=elastic()
                return (j.where(is_plastic,sig,es),j.where(is_plastic,zz,ez),
                        j.where(is_plastic,res,er),j.where(is_plastic,x,j.nan),
                        is_plastic,it,accepted)
            return jax.lax.cond(is_plastic,plastic,elastic)

        def one(e,z):
            return update(e,z)

        def diag_timeline(z,history,seeds=None):
            def step(zp,inp):
                e,seed=inp if seeds is not None else (inp,None)
                out=update(e,zp,seed,True)
                return out[1],out
            return jax.lax.scan(step,z,(history,seeds) if seeds is not None else history)[1]

        axes=(1,)*7
        self.point_diag=jax.jit(jax.vmap(diag_timeline,in_axes=(0,1),out_axes=axes))
        self.point_warm=jax.jit(jax.vmap(diag_timeline,in_axes=(0,1,1),out_axes=axes))

        def frozen_timeline(z,history):
            def trial(e):
                stress=C @ (e-z[:6])
                return stress,phi(stress,z)
            return jax.vmap(trial)(history)
        self.frozen=jax.jit(jax.vmap(frozen_timeline,in_axes=(0,1),out_axes=(1,1)))

        def aux(e,z):
            s,out,err=one(e,z)
            return s,(s,out,err)
        def timeline(z, history):
            def step(zp,e):
                sig,zz,res=one(e,zp)
                return zz,(sig,zz,res)
            return jax.lax.scan(step,z,history)[1]
        self.point_history=jax.jit(jax.vmap(timeline,in_axes=(0,1),out_axes=(1,1,1)))
        self.evaluate=jax.jit(jax.vmap(one,in_axes=(0,0)))
        self.tangent=jax.jit(jax.vmap(jax.jacfwd(aux,has_aux=True),in_axes=(0,0)))
        self.phi=jax.jit(jax.vmap(phi,in_axes=(0,0)))

        # Newton fast path: distinguish the physical input state z from an
        # optional numerical root seed; tangent is the implicit derivative at
        # the accepted root, so no rerun of local Newton in its JVP.
        def seed_ok(b, seed):
            admissible=(j.isfinite(seed).all()&(seed[0]>=0)&(seed[2]>=0)&
                        (seed[3]>=0)&(seed[4]>1e-9)&(seed[4]<p.ff))
            n=j.max(j.abs(equations(seed,b)))
            n0=j.max(j.abs(equations(trial_root(b),b)))
            return admissible&j.isfinite(n)&(n<n0)

        def trial_vars(e,z):
            trial=C @ (e-z[:6])
            dev,q,m=invariants(trial/p.Y0)
            return trial,dev,j.array([q,m,z[6],z[7]])

        def stress_from(e,z,x):
            _,dev,b=trial_vars(e,z)
            _,_,y=terms(x[0],x[1],b[2]+x[3],x[4])
            return p.Y0*(dev/(1+6*gm*x[2]/y**2)+x[1]*ident)

        def mask_point(e,z):
            s,_,b=trial_vars(e,z)
            return s,terms(b[0],b[1],b[2],b[3])[0]>PHI_TOL

        def fast_point(e,z,seed,need_tangent,assume_active):
            trial,_,b=trial_vars(e,z)
            active=terms(b[0],b[1],b[2],b[3])[0]>PHI_TOL
            def plastic():
                use=active&seed_ok(b,seed)
                cold=trial_root(b)
                it,x,_=root_iter(b,j.where(use,seed,cold))
                def valid(x):
                    err=j.max(j.abs(equations(x,b)))
                    return (err<2e-9)&(x[4]<p.ff)&(x[3]>=-1e-11)&(x[2]>=-1e-11)
                retry=use&(~valid(x))
                sig=stress_from(e,z,x)
                err=j.max(j.abs(equations(x,b)))
                nxt=j.concatenate((e-S @ sig,j.array([b[2]+x[3],x[4]])))
                good=valid(x)
                sig=j.where(good,sig,j.nan);nxt=j.where(good,nxt,j.nan)
                ct=C
                if need_tangent:
                    # Independent partials w.r.t. strain at fixed root and
                    # w.r.t. root at fixed strain; then implicit chain rule.
                    r_e=jax.jacfwd(lambda ep:equations(x,trial_vars(ep,z)[2]))(e)
                    x_e=-j.linalg.solve(jac(x,b),r_e)
                    sig_e,sig_x=jax.jacfwd(stress_from,argnums=(0,2))(e,z,x)
                    ct=sig_e+sig_x @ x_e
                    ct=j.where(good,ct,j.nan)
                return sig,nxt,err,x,it,use,retry,ct
            def elastic():
                return (trial,z,j.asarray(0.,dtype=e.dtype),j.full((5,),j.nan,dtype=e.dtype),
                        j.asarray(0,dtype=j.int64),j.asarray(False),j.asarray(False),C)
            if assume_active:return plastic()
            return jax.lax.cond(active,plastic,elastic)
        self.newton_mask=jax.jit(jax.vmap(mask_point))
        self.newton_return=jax.jit(jax.vmap(fast_point,in_axes=(0,0,0,None,None)),static_argnums=(3,4))


    def initial(self,n):
        z=np.zeros((n,8))
        z[:,7]=self.p.f0
        return z
