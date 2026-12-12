"""Zoomed crop with fine rulers. usage: zoom.py CLIPKEY IDX x0,y0,x1,y1 [scale] [out]"""
import sys, cv2
import fretview as F
key, idx = sys.argv[1], int(sys.argv[2])
x0, y0, x1, y1 = [int(v) for v in sys.argv[3].split(",")]
s = int(sys.argv[4]) if len(sys.argv) > 4 else 4
out = sys.argv[5] if len(sys.argv) > 5 else f"/tmp/z_{key}_{idx}.jpg"
d = F.load(); ri, ci = F.CLIPS[key]; c = d[ri][ci]
im = F.frame(c["src"], idx)[y0:y1, x0:x1]
im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
H, W = im.shape[:2]
for x in range((x0 // 10) * 10, x1 + 1, 10):
    if x < x0: continue
    L = 22 if x % 50 == 0 else 9; X = (x - x0) * s
    cv2.line(im, (X, 0), (X, L), (0, 255, 0), 2); cv2.line(im, (X, H - 1), (X, H - 1 - L), (0, 255, 0), 2)
    if x % 50 == 0:
        cv2.putText(im, str(x), (X + 3, 42), 0, 0.8, (0, 255, 0), 2)
        cv2.putText(im, str(x), (X + 3, H - 28), 0, 0.8, (0, 255, 0), 2)
for y in range((y0 // 10) * 10, y1 + 1, 10):
    if y < y0: continue
    L = 22 if y % 50 == 0 else 9; Y = (y - y0) * s
    cv2.line(im, (0, Y), (L, Y), (0, 255, 0), 2); cv2.line(im, (W - 1, Y), (W - 1 - L, Y), (0, 255, 0), 2)
    if y % 50 == 0:
        cv2.putText(im, str(y), (26, Y + 8), 0, 0.8, (0, 255, 0), 2)
        cv2.putText(im, str(y), (W - 80, Y + 8), 0, 0.8, (0, 255, 0), 2)
cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, 90]); print(out)
