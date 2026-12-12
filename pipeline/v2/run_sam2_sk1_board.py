"""Segment the entire fretboard (frets 0..20) on sk1 using fal SAM2 video. FAL_KEY must be in env."""
import os

import urllib.request, fal_client, cv2, numpy as np

VID = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "media/margaret1_hd_w1.mp4")
OUT_MP4 = "/tmp/sam/sk1_board_sam.mp4"
HAND_MP4 = "/tmp/sam/sk1_sam.mp4"
CHK_JPG = "/tmp/sam/sk1_board_sam_chk.jpg"

F, B = 1, 0
PTS = [
    (0, 120, 450, F), (0, 250, 385, F), (0, 650, 210, F), (0, 775, 160, F),
    (0, 460, 340, B), (0, 890, 115, B), (0, 150, 300, B), (0, 600, 360, B), (0, 20, 390, B),
    (140, 100, 460, F), (140, 280, 390, F), (140, 750, 195, F),
    (140, 560, 300, B), (140, 900, 130, B), (140, 200, 250, B), (140, 700, 350, B),
    (280, 100, 465, F), (280, 310, 375, F), (280, 750, 185, F),
    (280, 560, 300, B), (280, 900, 135, B), (280, 200, 250, B), (280, 700, 350, B),
    (444, 90, 485, F), (444, 200, 435, F), (444, 340, 375, F), (444, 670, 235, F),
    (444, 530, 300, B), (444, 850, 150, B), (444, 60, 400, B), (444, 230, 500, B), (444, 400, 200, B),
    (560, 100, 485, F), (560, 260, 415, F), (560, 690, 225, F), (560, 790, 180, F),
    (560, 510, 340, B), (560, 880, 120, B), (560, 250, 250, B), (560, 700, 380, B),
    (690, 120, 470, F), (690, 320, 385, F), (690, 500, 305, F), (690, 770, 185, F),
    (690, 680, 280, B), (690, 880, 130, B), (690, 300, 220, B), (690, 20, 430, B),
]

def render_check():
    vcap = cv2.VideoCapture(VID)
    bcap = cv2.VideoCapture(OUT_MP4)
    hcap = cv2.VideoCapture(HAND_MP4)
    frames = [0, 60, 140, 220, 280, 360, 444, 480, 560, 620, 660, 693]
    tiles = []
    for fi in frames:
        vcap.set(1, fi); okv, f = vcap.read()
        bcap.set(1, fi); okb, bm = bcap.read()
        hcap.set(1, fi); okh, hm = hcap.read()
        assert okv and okb and okh, f"read failed at {fi}: {okv} {okb} {okh}"
        b = cv2.cvtColor(bm, cv2.COLOR_BGR2GRAY) > 127
        h = cv2.cvtColor(hm, cv2.COLOR_BGR2GRAY) > 127
        vis = b & (~h)
        ov = f.astype(np.float32)
        # board_mask in green tint, visible_board in cyan tint
        ov[b] = ov[b] * 0.65 + np.array([0, 200, 0], np.float32) * 0.35
        ov[vis] = f[vis].astype(np.float32) * 0.6 + np.array([255, 255, 0], np.float32) * 0.4
        # draw contour of board mask in bright green
        cnts, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        im = np.clip(ov, 0, 255).astype(np.uint8)
        cv2.drawContours(im, cnts, -1, (0, 255, 0), 2)
        im = cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"f={fi} (G=board C=vis)", (8, 22), 0, 0.55, (0, 0, 0), 3)
        cv2.putText(im, f"f={fi} (G=board C=vis)", (8, 22), 0, 0.55, (0, 255, 255), 1)
        tiles.append(im)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]
    cv2.imwrite(CHK_JPG, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", CHK_JPG, "total b frames:", int(bcap.get(7)))

if __name__ == "__main__":
    import sys
    if "--check-only" not in sys.argv:
        url = fal_client.upload_file(VID)
        res = fal_client.subscribe("fal-ai/sam2/video", arguments={
            "video_url": url, "apply_mask": False,
            "prompts": [{"frame_index": f, "x": x, "y": y, "label": l} for f, x, y, l in PTS],
        })
        urllib.request.urlretrieve(res["video"]["url"], OUT_MP4)
        print("downloaded", OUT_MP4, flush=True)
    render_check()
