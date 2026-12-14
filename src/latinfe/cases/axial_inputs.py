import numpy as np

LABELS=['rampe','palier haut','décharge','palier bas']
def gtn_history(peak,increment):
    seg=[('rampe',.88*peak,None),('décharge',.74*peak,22),
         ('recharge',.84*peak,24),('palier',.84*peak,12),
         ('nouveau maximum',peak,None),('décharge finale',.78*peak,22)]
    u=[];l=[];a=0.
    for phase,b,n in seg:
        n=max(1,int(np.ceil(abs(b-a)/increment))) if n is None else n
        u.extend(np.linspace(a,b,n+1)[1:])
        l.extend([phase]*n);a=b
    return np.asarray(u),np.asarray(l)

def pz_history(peak,ramp=8,hold=6):
    a=np.r_[np.linspace(0,peak,ramp+1)[1:],np.full(hold,peak),
            np.linspace(peak,0,ramp+1)[1:],np.zeros(hold)]
    phase=np.repeat(LABELS,[ramp,hold,ramp,hold])
    return np.tile(a,3),np.tile(phase,3),len(a)

def fixture(label):
    if label=='perzyna':
        a,phase,npc=pz_history(.64,8,6)
    else:
        a,phase=gtn_history(.64,.02);npc=0
    return a,phase,npc
