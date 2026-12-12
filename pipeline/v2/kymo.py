"""Kymograph: one rectified line (near treble edge, v~0.96) per frame stacked over time. Locked track => straight vertical fret stripes."""
import os

import json,cv2,numpy as np,sys
from ecc_track import recs,interp_row,uOf
from hand_modes import board_H
ri,ci,ej,out,a,b=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6])
hd=recs[ri]['hdClips'][ci];bt=recs[ri]['boardTracks'];wN,w12=bt.get('wNut',.067),bt.get('w12',.083)
E=json.load(open(ej));cap=cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"+hd['src'].split('?')[0]);vf=cap.get(5)
us=np.linspace(-0.02,uOf(13),900);cols={'lab':[],'ecc':[]}
cap.set(1,a)
for k in range(a,b):
  ok,f=cap.read()
  if not ok:break
  for key,r in (('lab',interp_row(hd['p'],hd['fps'],k/vf)),('ecc',E['p'][k])):
    if r is None: cols[key].append(np.zeros((900,3),np.uint8)); continue
    H=board_H(r,wN,w12);rows=[]
    for v in (0.93,0.96,0.99):
      P=np.float32([[u,(v-.5)*(wN+(w12-wN)*(u/.5))] for u in us])[None]
      q=cv2.perspectiveTransform(P,H)[0]
      rows.append(cv2.remap(f,q[:,0].reshape(1,-1).astype(np.float32),q[:,1].reshape(1,-1).astype(np.float32),cv2.INTER_LINEAR))
    cols[key].append(np.max(np.stack(rows),0)[0])
L=np.stack(cols['lab']);R=np.stack(cols['ecc'])
L=cv2.resize(L,(900,L.shape[0]*2),interpolation=cv2.INTER_NEAREST);R=cv2.resize(R,(900,R.shape[0]*2),interpolation=cv2.INTER_NEAREST)
for im,t in ((L,'hand labels'),(R,'ECC tracked')): cv2.putText(im,t,(10,25),0,.8,(0,255,255),2)
cv2.imwrite(out,np.hstack([L,np.full((L.shape[0],8,3),255,np.uint8),R]),[1,85])
