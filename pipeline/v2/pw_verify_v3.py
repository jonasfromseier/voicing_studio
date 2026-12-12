import os
import asyncio, cv2, numpy as np
from playwright.async_api import async_playwright

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"

def stitch(pairs, out_path, cols=3):
    tiles = []
    tw, th = 640, 420
    for lbl, path in pairs:
        im = cv2.imread(path)
        assert im is not None, f"missing {path}"
        h, w = im.shape[:2]
        sc = min(tw / w, th / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        c = np.zeros((th, tw, 3), np.uint8)
        c[:nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.putText(c, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(c, lbl, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(c)
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((th, tw, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])

async def wait_hd_sync(pg, substr, target_t=None):
    for _ in range(45):
        st = await pg.evaluate("""() => {
            const hd = document.getElementById('hdPlayer');
            const vp = document.getElementById('videoPlayer');
            return {
                vpT: vp ? vp.currentTime : -1,
                hdSrc: hd ? hd.currentSrc : '',
                hdT: hd ? hd.currentTime : -1,
                hdReady: hd ? hd.readyState : 0
            };
        }""")
        if substr in st["hdSrc"] and st["hdReady"] >= 2 and (target_t is None or abs(st["hdT"] - target_t) < 0.8):
            return st
        await pg.wait_for_timeout(200)
    return st

async def seek_via_rail(pg, rec_idx, target_t):
    box = await pg.locator("#progressRail").bounding_box()
    assert box is not None and box["width"] > 0
    dur = await pg.evaluate(f"window.__PRACTICE_RECORDINGS__[{rec_idx}].timeline.duration")
    frac = max(0.0, min(1.0, target_t / dur))
    await pg.mouse.click(box["x"] + frac * box["width"], box["y"] + box["height"] / 2)

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        errors = []
        pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
        pg.on("response", lambda r: errors.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None)

        await pg.goto("http://localhost:8765/index.html")
        await pg.wait_for_timeout(1800)
        stage = pg.locator("#videoStage")
        shots = []

        # 1) Willie sk1 (rec 1, zoomed-out f~444 -> 57.0 + 444/25 = 74.76s -> clip t=17.76s)
        await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
        await pg.wait_for_timeout(1200)
        await seek_via_rail(pg, 1, 74.76)
        st_sk1 = await wait_hd_sync(pg, "margaret1_hd_w1.mp4", target_t=17.76)
        await pg.wait_for_timeout(1200)
        print("SK1 state:", st_sk1)

        # Toggle Fret Markers: Numbers -> Grid on OFF
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.wait_for_timeout(400)
        await stage.screenshot(path=OUT + "pwv3_sk1_grid.png"); shots.append(("sk1 Neck Grid", OUT + "pwv3_sk1_grid.png"))
        # Back to Numbers for Clean Board/Neon/False Colour
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        for mode in ["board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1000)
            await stage.screenshot(path=OUT + f"pwv3_sk1_{mode}.png"); shots.append((f"sk1 Neck {mode}", OUT + f"pwv3_sk1_{mode}.png"))
        await pg.evaluate("document.querySelector('[data-view=\"hand\"]').click()")
        for mode in ["board", "neon"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(900)
            await stage.screenshot(path=OUT + f"pwv3_sk1_{mode}_h.png"); shots.append((f"sk1 Hand {mode}", OUT + f"pwv3_sk1_{mode}_h.png"))

        # 2) Tom tom1 (rec 0, 30fps, t~14.22s -> clip t=4.72s)
        await pg.evaluate("document.querySelector('[data-view=\"follow\"]').click()")
        await pg.evaluate("document.querySelector('[data-hand=\"off\"]').click()")
        await pg.evaluate("document.querySelectorAll('#recList > *')[0].click()")
        await pg.wait_for_timeout(1200)
        await seek_via_rail(pg, 0, 14.22)
        st_tom = await wait_hd_sync(pg, "tom_hd_w1.mp4", target_t=4.72)
        await pg.wait_for_timeout(1200)
        print("TOM1 state:", st_tom)
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.wait_for_timeout(400)
        await stage.screenshot(path=OUT + "pwv3_tom_grid.png"); shots.append(("tom1 Neck Grid", OUT + "pwv3_tom_grid.png"))
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        for mode in ["board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1000)
            await stage.screenshot(path=OUT + f"pwv3_tom_{mode}.png"); shots.append((f"tom1 Neck {mode}", OUT + f"pwv3_tom_{mode}.png"))

        # 3) Willie r1a (rec 3, t~38.0s -> clip t=5.0s)
        await pg.evaluate("document.querySelector('[data-hand=\"off\"]').click()")
        await pg.evaluate("document.querySelectorAll('#recList > *')[3].click()")
        await pg.wait_for_timeout(1200)
        await seek_via_rail(pg, 3, 38.0)
        st_r1a = await wait_hd_sync(pg, "margaret_reels_hd_w1a.mp4", target_t=5.0)
        await pg.wait_for_timeout(1200)
        print("R1A state:", st_r1a)
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.wait_for_timeout(400)
        await stage.screenshot(path=OUT + "pwv3_r1a_grid.png"); shots.append(("r1a Neck Grid", OUT + "pwv3_r1a_grid.png"))
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.evaluate("document.getElementById('popFretsToggle').click()")
        await pg.evaluate("document.querySelector('[data-hand=\"board\"]').click()")
        await pg.wait_for_timeout(1000)
        await stage.screenshot(path=OUT + "pwv3_r1a_board.png"); shots.append(("r1a Neck board", OUT + "pwv3_r1a_board.png"))

        stitch(shots, OUT + "v3_app_verify.jpg", cols=3)
        print("ERRORS:", len(errors))
        for e in errors:
            print(" ", e)
        await b.close()

asyncio.run(main())
