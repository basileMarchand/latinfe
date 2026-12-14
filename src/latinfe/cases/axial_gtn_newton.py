from dataclasses import asdict
from time import perf_counter
import numpy as np
from latinfe.materials.gtn import PHI_TOL
from latinfe.fem import Factor, Work

def solve(model,a,*,mode='adaptive',block=16,rtol=2e-9,monitor=None):
    if mode not in ('pointwise','fixed','adaptive') or not len(a) or block<1:
        raise ValueError('Invalid policy')
    m=model.m;law=model.law;a=np.asarray(a,dtype=float);n=len(a)
    if a.ndim!=1 or not np.isfinite(a).all():
        raise ValueError('Invalid loading')
    clock=perf_counter();w=Work()
    z=law.initial(model.ng)
    hist=np.empty((n,7)); ffield=np.empty((n,model.ng))
    events=[]
    K=model.stiffness(model.Cp)
    with Factor(K[m.free][:,m.free]) as f:
        w.factors_elastic=1
        unit=m.unit.copy();unit[m.free]=f.solve(-(K @ unit)[m.free]);w.elastic_rhs+=1
        sig_u=model.strain(unit) @ law.C.T
        F_u=model.force(sig_u)[m.right_x].sum()
        def zero_load(z):
            nonlocal u0,s0,F0
            u0=np.zeros(m.ndof)
            rhs=model.force(z[:,:6] @ law.C.T)
            if np.any(rhs[m.free]!=0.):
                u0[m.free]=f.solve(rhs[m.free]);w.elastic_rhs+=1
            s0=(model.strain(u0)-z[:,:6]) @ law.C.T
            F0=model.force(s0)[m.right_x].sum()
            phi_cache.clear()
        phi_cache={};u0=s0=F0=None
        zero_load(z)
        def phi(q):
            q=float(q)
            if q not in phi_cache:
                phi_cache[q]=float(np.max(np.asarray(law.phi(s0+q*sig_u,z))))
                w.phi_evals+=1
            return phi_cache[q]
        def admissible(seq):
            return max(phi(np.min(seq)),phi(np.max(seq)))<=PHI_TOL
        def put(b,e,react,active,eq=0.,rlo=0.,df=0.):
            hist[b:e,0]=a[b:e]
            hist[b:e,1]=react
            hist[b:e,2]=z[:,7].max()
            hist[b:e,3]=z[:,6].max()
            hist[b:e,4]=df
            hist[b:e,5]=eq
            hist[b:e,6]=rlo
            ffield[b:e]=z[:,7]
            events.append((b,e,active))
            if active:w.plastic_steps+=e-b
            else:w.elastic_steps+=e-b;w.elastic_groups+=1
        i=0
        while i<n:
            if phi(a[i])<=PHI_TOL:
                j=i+1
                if mode=='fixed' and i%block==0:
                    e=min(i+block,n)
                    if admissible(a[i:e]):j=e
                if mode=='adaptive':
                    if admissible(a[i:n]):
                        j=n
                    else:
                        lo,hi=i+1,n
                        while hi-lo>1:
                            k=(lo+hi)//2
                            if admissible(a[i:k]):lo=k
                            else:hi=k
                        j=lo
                put(i,j,F0+a[i:j]*F_u,False)
            else:
                u,stress,nxt,res,loc=model.nonlinear(a[i],z,u0+a[i]*unit,w,rtol)
                reaction=model.force(stress)[m.right_x].sum()
                change=float(np.max(nxt[:,7]-z[:,7])); z=nxt
                j=i+1
                put(i,j,reaction,True,res,loc,change);zero_load(z)
            if monitor is not None:monitor(i,j,hist[j-1],z,w)
            i=j
    return hist,ffield,events,asdict(w)|dict(seconds=perf_counter()-clock)
