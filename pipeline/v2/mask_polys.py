"""Convert SAM2 mask videos -> compact per-frame hand polygons (JSON) for in-browser Path2D compositing.
Output: {"w":960,"h":540,"fps":25,"f":[ [poly, poly...] | 0 , ...]} where poly = flat [x0,y0,dx1,dy1,...] (first abs, then deltas),
integer pixel coords in HD-clip space. Holes kept as separate polys (fill with evenodd)."""
import cv2, json, sys, numpy as np
tag, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(f"/tmp/sam/{tag}_sam.mp4"); fps = cap.get(5)
frames = []; npts = 0
k3 = np.ones((3, 3), np.uint8)
while True:
    ok, m = cap.read()
    if not ok: break
    a = (m[..., 0] > 127).astype(np.uint8)
    if a.mean() > 0.40: frames.append(0); continue   # SAM garbage (e.g. off-neck shot)
    a = cv2.morphologyEx(a, cv2.MORPH_OPEN, k3)
    a = cv2.dilate(a, k3)                              # tiny safety margin so finger edges stay real
    cs, hier = cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cs:
        if abs(cv2.contourArea(c)) < 120: continue
        c = cv2.approxPolyDP(c, 0.9, True).reshape(-1, 2)
        if len(c) < 3: continue
        d = np.vstack([c[:1], np.diff(c, axis=0)]).reshape(-1)
        polys.append(d.astype(int).tolist()); npts += len(c)
    frames.append(polys if polys else 0)
json.dump({"w": 960, "h": 540, "fps": fps, "f": frames}, open(out, "w"), separators=(",", ":"))
import os
print(tag, len(frames), "frames", npts, "pts", os.path.getsize(out) // 1024, "KB")
