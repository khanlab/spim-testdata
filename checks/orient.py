import numpy as np,h5py,zarr,sys
from PIL import Image
from scipy import ndimage as ndi
r=zarr.open_group(zarr.storage.ZipStore('dist/spim-brain-26um.ozx',mode='r'),mode='r'); v=r['1'][0,2].astype(float); print(v.shape)
f=h5py.File(sys.argv[1],'r'); g=f['DataSet/ResolutionLevel 3/TimePoint 0/Channel 2']; w=g['Data'][:132,:320,:270].astype(float)
def prep(p,n=(200,128)): 
    p=p-np.percentile(p,20); p=np.clip(p,0,np.percentile(p,99)); return p/p.max()
A=prep(v.max(0)); B=prep(w.max(0))
# crop to tissue boxes and compare the four in-plane flips
def box(p):
    m=ndi.gaussian_filter(p,3)>.15; y,x=np.where(m); q=p[y.min():y.max(),x.min():x.max()]; return ndi.zoom(q,(200/q.shape[0],128/q.shape[1]),order=1)
a,b=box(A),box(B)
for n,q in dict(same=a,flip_y=a[::-1],flip_x=a[:,::-1],flip_xy=a[::-1,::-1]).items(): print(n,round(np.corrcoef(q.ravel(),b.ravel())[0,1],3))
z=[v[k*v.shape[0]//4] for k in (1,2,3)]; 
im=np.hstack([a,b,*[box(prep(q)) for q in z]]); Image.fromarray((np.clip(im,0,1)*255).astype('u1')).resize((im.shape[1]*2,im.shape[0]*2)).save('/local/scratch/orient.png')
