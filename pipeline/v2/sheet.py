"""Sheet of several frames of one clip, 1x scale with rulers, optional grid from P list.
usage: sheet.py CLIPKEY idx1,idx2,... out.jpg [--grid] [--labels labels.json]
"""
import sys, json, cv2, numpy as np
import fretview as F

def main():
    a = sys.argv[1:]
    key = a[0]; idxs = [int(x) for x in a[1].split(",")]; out = a[2]
    d = F.load(); ri, ci = F.CLIPS[key]; c = d[ri][ci]
    Pover = None
    if "--P" in a:
        import importlib; Pover = json.load(open(a[a.index("--P") + 1]))[key]
    tiles = []
    for i in idxs:
        im = F.frame(c["src"], i)
        P = Pover[i] if Pover else c["p"][min(i, len(c["p"]) - 1)]
        t = F.draw(im, P, 1, "--grid" in a)
        cv2.putText(t, f"{key} #{i} t={c['t0'] + i / c['fps']:.1f}", (40, 60), 0, 1.0, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

main()
