import os
import json,cv2,numpy as np,sys
from ecc_track import recs,interp_row,uOf
from hand_modes import board_H
ri,ci,ej,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4]; ks=[int(x) for x in sys.argv[5].split(',')]
hd=recs[ri]['hdClips'][ci];bt=recs[ri]['boardTracks'];wN,w12=bt.get('wNut',.067),bt.get('w12',.083)
E=json.load(open(ej)) if ej!='-' else None
cap=cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"+hd['src'].split('?')[0]);vf=cap.get(5)
pl=lambda u,v:[u,(v-.5)*(wN+(w12-wN)*(u/.5))]
ims=[]
for k in ks:
  cap.set(1,k);ok,f=cap.read()
  rows=[(interp_row(hd['p'],hd['fps'],k/vf),(0,0,255))]+([(E['p'][k],(0,255,0))] if E else [])
  for r,c in rows:
    H=board_H(r,wN,w12)
    for fr in range(0,16):
      p=cv2.perspectiveTransform(np.float32([[pl(uOf(fr),0),pl(uOf(fr),1)]]),H)[0].astype(int);cv2.line(f,tuple(p[0]),tuple(p[1]),c,1)
  cv2.putText(f,str(k),(10,30),0,1,(255,255,0),2);ims.append(f)
if len(ims)%2: ims.append(ims[0]*0)
cv2.imwrite(out,np.vstack([np.hstack(ims[i:i+2]) for i in range(0,len(ims),2)]),[1,75])
