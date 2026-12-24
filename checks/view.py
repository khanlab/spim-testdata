import zarr,numpy as np,sys
from PIL import Image
def rgb(n,lev,axis,idx):
    r=zarr.open_group(zarr.storage.ZipStore(f'dist/{n}.ozx',mode='r'),mode='r')[lev][0]
    p=np.take(r,idx,axis=axis+1).astype(float); o=[]
    for c in p: lo,hi=np.percentile(c,[2,99.7]); o.append(np.clip((c-lo)/(hi-lo),0,1))
    return o
c=rgb('spim-crop-3um','0',0,64); b=rgb('spim-brain-26um','0',0,130)
Image.fromarray((np.hstack(c)*255).astype('u1')).save('/local/scratch/crop.png')
Image.fromarray((np.hstack(b)*255).astype('u1')).save('/local/scratch/brain.png')
