"""Recovered tile offsets and stitched output of a retiled dataset against the truth.
python checks/verify.py OUT/brain-26um DIST"""
import json,sys,zarr,numpy as np,zipfile,tempfile,os
from pathlib import Path
k=Path(sys.argv[1]); dist=Path(sys.argv[2])
ds=json.loads((k/'dataset.json').read_text()); tr=json.loads((k/'truth/tiles.json').read_text())['tiles']
A=np.load(k/'affines.npz'); names=sorted(A.files,key=lambda s:int(s.split('_')[-1])) 
got=np.array([A[n][:3,3] for n in names]); want=np.array([t['offset_um_zyx'] for t in tr])
sp=np.array(ds['tiles']['voxel_um_zyx'])
reg=np.any(got!=0,axis=1)|False
d=(got-want)/sp; m=np.median(d[1:],axis=0); print('common shift px',m.round(2))
for t,g,w,e in zip(tr,got/sp,want/sp,d-m): print(t['tile'],'got',g.round(2),'true',w,'error',e.round(2))
z=zarr.open_group(str(k/'stitched.ome.zarr'),mode='r'); s=z['0'][:].reshape(3,*z['0'].shape[-3:]).astype(float)
ms=dict(z.attrs)['multiscales'][0]['datasets'][0]['coordinateTransformations']; o=np.array(ms[1]['translation'][-3:])
r=zarr.open_group(zarr.storage.ZipStore(str(dist/(ds['name']+'.ozx')),mode='r'),mode='r'); at=dict(r.attrs)['ome']; ro=np.array(at['multiscales'][0]['datasets'][0]['coordinateTransformations'][1]['translation'][-3:])
R=r['0'][0].astype(float); print('stitched',s.shape,'ref',R.shape,'orientation',dict(r.attrs)['xyz_orientation'])
off=np.rint((ro-o)/sp - m*0).astype(int); print('origin difference px (ref - stitched)',((ro-o)/sp).round(2))
best=None
from itertools import product
for q in product(range(-2,3),range(-4,5),range(-4,5)):
    a=np.array(q)+off; sl=[slice(20+a[i],20+a[i]+R.shape[i+1]-40) for i in range(3)]
    S=s[2][tuple(sl)][::4,::4,::4]; T=R[2][tuple(slice(20,n-20) for n in R.shape[1:])][::4,::4,::4]
    if S.shape!=T.shape: continue
    c=np.corrcoef(S.ravel(),T.ravel())[0,1]
    if best is None or c>best[0]: best=(c,q)
print('best YoPro correlation, shift px',best)
