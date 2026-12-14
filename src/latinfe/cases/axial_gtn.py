from dataclasses import asdict
from time import perf_counter
import numpy as np
from latinfe.materials.gtn import PHI_TOL
from latinfe.fem import Factor, Work
from latinfe.solvers.latin import Latin
from latinfe.materials.gtn_mixed import MixedGTN

def solve_history(model,path,*,method,window=6,rtol=2e-9,latin_tol=2e-7,
                  maxit=500,hdev=.5,hvol=1.,omega=.60,mixed=None,trace=False,
                  anderson_depth=0,anderson_growth=1.15):
    if method not in ('newton-full','newton-fixed','latin') or window<1:
        raise ValueError('Invalid algorithm or window')
    if not isinstance(anderson_depth,int) or anderson_depth<0 or not np.isfinite(anderson_growth) or anderson_growth<=0.:
        raise ValueError('Invalid Anderson safeguard')
    if anderson_depth and method!='latin':
        raise ValueError('Anderson applies to LATIN only')
    a=np.asarray(path,dtype=float);m=model.m;law=model.law;n=len(a)
    if a.ndim!=1 or not n or not np.isfinite(a).all():
        raise ValueError('Invalid history')
    clock=perf_counter();w=Work()
    z=law.initial(model.ng)
    fields=np.empty((n,model.ng,3)); hist=np.empty((n,4))
    signed=[];win=[];solver=None
    latin_iter=latin_rhs=0
    la_max_eq=la_max_gap=0.
    if method=='latin':
        mx=MixedGTN(law,hdev,hvol) if mixed is None else mixed
        solver=Latin(model,mx,omega,anderson_depth,anderson_growth)
    if solver is not None:
        latin_rhs=1
    try:
        K=model.stiffness(model.Cp)
        with Factor(K[m.free][:,m.free]) as factor:
            w.factors_elastic=1
            uu=m.unit.copy()
            uu[m.free]=factor.solve(-(K@uu)[m.free]);w.elastic_rhs+=1
            ds=model.strain(uu) @ law.C.T
            Fr=float(model.force(ds)[m.right_x].sum())
            u0=None;s0=None;F0=0.;memo={}
            def refresh():
                nonlocal u0,s0,F0
                u0=np.zeros(m.ndof)
                if z[:,6].max()>0.:
                    f=model.force(z[:,:6] @ law.C.T)
                    u0[m.free]=factor.solve(f[m.free]);w.elastic_rhs+=1
                s0=(model.strain(u0)-z[:,:6]) @ law.C.T
                F0=float(model.force(s0)[m.right_x].sum())
                memo.clear()
            refresh()
            def phi(x):
                x=float(x)
                if x not in memo:
                    memo[x]=float(np.max(np.asarray(law.phi(s0+x*ds,z))))
                    w.phi_evals+=1
                return memo[x]
            def safe(i,j):
                return max(phi(a[i:j].min()),phi(a[i:j].max()))<=PHI_TOL
            def output(i,k,s,zs):
                if s is None:
                    hist[i:k,1]=F0+a[i:k]*Fr
                    fields[i:k,:,0]=z[:,7];fields[i:k,:,1]=z[:,6]
                    fields[i:k,:,2]=np.einsum('tga,a->tg',s0[None]+a[i:k,None,None]*ds[None],np.array([1.,1.,1.,0.,0.,0.]))/3
                else:
                    hist[i:k,1]=[model.force(si)[m.right_x].sum() for si in s]
                    fields[i:k,:,0]=zs[:,:,7];fields[i:k,:,1]=zs[:,:,6]
                    fields[i:k,:,2]=(s[:,:,0]+s[:,:,1]+s[:,:,2])/3
                hist[i:k,0]=a[i:k]
                hist[i:k,2]=fields[i:k,:,0].max(axis=1)
                hist[i:k,3]=fields[i:k,:,1].max(axis=1)
            i=0
            while i<n:
                if phi(a[i])<=PHI_TOL:
                    lo,hi=i+1,n
                    if safe(i,n):lo=n
                    else:
                        while hi-lo>1:
                            m0=(hi+lo)//2
                            if safe(i,m0):lo=m0
                            else:hi=m0
                    output(i,lo,None,None)
                    w.elastic_steps+=lo-i;w.elastic_groups+=1
                    win.append((i,lo,0,0.,0.));i=lo;continue
                if method=='latin':
                    end=i+1
                    # Do not drag a long hold or a reversal into an active window.
                    if end<n:
                        direction=np.sign(a[end]-a[i])
                        while direction!=0 and end<n and end-i<window and np.sign(a[end]-a[end-1])==direction:
                            end+=1
                    q=a[i:end]
                    def rec(k,eq,gap):
                        if trace:signed.append((i+1,end,k,eq,gap))
                    try:
                        s,zh,k,eq,gap,_=solver.iterate(q,z,
                            u0+q[:,None]*uu,s0+q[:,None,None]*ds,latin_tol,maxit,rec)
                    except RuntimeError as err:
                        raise RuntimeError(f'window {i+1}:{end}, a∈[{q.min():.6g},{q.max():.6g}]: {err}') from err
                    output(i,end,s,zh)
                    z=zh[-1]
                    w.plastic_steps+=end-i
                    latin_iter+=k;latin_rhs+=(end-i)*k
                    la_max_eq=max(la_max_eq,eq);la_max_gap=max(la_max_gap,gap)
                    win.append((i,end,k,eq,gap));i=end
                else:
                    u,s,zz,res,_=model.nonlinear(a[i],z,u0+a[i]*uu,w,rtol,
                                   elastic_factor=factor if method=='newton-fixed' else None)
                    output(i,i+1,s[None],zz[None]);z=zz;w.plastic_steps+=1
                    win.append((i,i+1,0,res,0.));i+=1
                refresh()
    finally:
        if solver is not None:
            solver.close()
    return hist,fields,win,asdict(w)|dict(latin_iterations=latin_iter,
        latin_rhs=latin_rhs,latin_factors=int(solver is not None),
        latin_max_eq=la_max_eq,latin_max_gap=la_max_gap,
        anderson_attempts=solver.aa_attempts if solver is not None else 0,
        anderson_rejects=solver.aa_rejects if solver is not None else 0,seconds=perf_counter()-clock),signed
