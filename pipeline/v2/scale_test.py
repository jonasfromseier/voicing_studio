import os
import cv2,numpy as np,json
from ecc_track import recs,pl,uOf,interp_row,H_from_row
hd=recs[1]['hdClips'][0];bt=recs[1]['boardTracks'];wN,w12=bt.get('wNut',.067),bt.get('w12',.083)
cap=cv2.VideoCapture(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")) + "/"+hd['src'].split('?')[0]);vf=cap.get(5)
mc=cv2.VideoCapture('/tmp/sam/sk1_sam.mp4')
T=cv2.imread('/tmp/sam/sk1_T2.png',0).astype(np.float32)
X0,X1,Y0,Y1,S=-0.03,float(uOf(15.5)),-0.066,0.066,1500.0
CW,CH=int((X1-X0)*S),int((Y1-Y0)*S);A=np.array([[S,0,-X0*S],[0,S,-Y0*S],[0,0,1]]);Ai=np.linalg.inv(A)
yy,xx=np.mgrid[0:CH,0:CW];Xc=xx/S+X0;Yc=yy/S+Y0;halfw=.5*(wN+(w12-wN)*(Xc/.5))
tmask=((np.abs(Yc)<halfw*1.12)&(Xc>-0.02)&(Xc<uOf(15))).astype(np.uint8)
crit=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,1e-5)
for k in [0,50,100,150,200]:
  cap.set(1,k);mc.set(1,k);_,f=cap.read();_,m=mc.read()
  g=cv2.GaussianBlur(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32),(5,5),1.2)
  hand=cv2.dilate((m[...,0]>127).astype(np.uint8),np.ones((9,9)))
  H0=H_from_row(interp_row(hd['p'],hd['fps'],k/vf),wN,w12)
  res=[]
  for s in [0.7,0.8,0.9,1.0,1.1,1.25,1.4]:
    init=H0@np.diag([s,1,1])@Ai
    bm=cv2.warpPerspective(tmask,init,(960,540),flags=cv2.INTER_NEAREST);mask=((bm>0)&(hand==0)).astype(np.uint8)
    try: cc,Wr=cv2.findTransformECC(T,g,init.astype(np.float32),cv2.MOTION_HOMOGRAPHY,crit,mask,3)
    except cv2.error: cc=-1
    res.append((s,round(cc,3)))
  print(k,res)
