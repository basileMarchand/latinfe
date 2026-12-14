import numpy as np
I=np.array([1.,1.,1.,0.,0.,0.])
VOL=np.outer(I,I)/3.
DEV=np.eye(6)-VOL
# Map plane-strain engineering [exx,eyy,gxy] into full 3D Mandel strain.
PLANE=np.zeros((6,3)); PLANE[0,0]=PLANE[1,1]=1.;PLANE[3,2]=1/np.sqrt(2.)
