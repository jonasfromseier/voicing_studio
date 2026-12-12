import os
import asyncio, cv2, numpy as np
from playwright.async_api import async_playwright

OUT = os.path.dirname(os.path.abspath(__file__)) + "/"

def stitch(pairs, out_path, cols=4):
    tiles = []
    target_w, target_h = 640, 420
    for label, path in pairs:
        im = cv2.imread(path)
        assert im is not None, f"missing {path}"
        h, w = im.shape[:2]
        sc = min(target_w / w, target_h / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_h, target_w, 3), np.uint8)
        canvas[:nh, :nw] = rs
        cv2.putText(canvas, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(canvas, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        tiles.append(canvas)
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((target_h, target_w, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])

async def wait_hd_sync(pg, substr):
    for _ in range(40):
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
        if substr in st["hdSrc"] and st["hdReady"] >= 2:
            return st
        await pg.wait_for_timeout(250)
    return st

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        errors = []
        hand_reqs = {}
        pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
        pg.on("response", lambda r: (
            hand_reqs.__setitem__(r.url.split("/")[-1].split("?")[0], r.status) if "/data/hands/" in r.url else None,
            errors.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None
        ))

        await pg.goto("http://localhost:8765/index.html")
        await pg.wait_for_timeout(2000)

        # 1) Willie (rec 1, sk1, measure 25)
        await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
        await pg.wait_for_timeout(1500)
        await pg.mouse.click(5, 5)
        for _ in range(25):
            await pg.keyboard.press("ArrowDown")
            await pg.wait_for_timeout(50)
        st_w = await wait_hd_sync(pg, "margaret1_hd_w1.mp4")
        await pg.wait_for_timeout(1500)
        print("WILLIE state:", st_w)

        stage = pg.locator("#videoStage")
        willie_shots = []
        await stage.screenshot(path=OUT + "pwv_w_off.png")
        willie_shots.append(("Willie Neck OFF", OUT + "pwv_w_off.png"))
        for mode in ["spot", "board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1200)
            p_out = OUT + f"pwv_w_{mode}.png"
            await stage.screenshot(path=p_out)
            willie_shots.append((f"Willie Neck {mode}", p_out))

        await pg.evaluate("document.querySelector('[data-view=\"hand\"]').click()")
        for mode in ["board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1000)
            p_out = OUT + f"pwv_w_{mode}_hand.png"
            await stage.screenshot(path=p_out)
            willie_shots.append((f"Willie Hand {mode}", p_out))

        stitch(willie_shots, OUT + "pwh_verify_willie.jpg", cols=4)

        # 2) Tom (rec 0, tom1 @ 30fps, measure 7 -> t~14.2s, inside 9.5..26.2)
        await pg.evaluate("document.querySelector('[data-view=\"follow\"]').click()")
        await pg.evaluate("document.querySelector('[data-hand=\"off\"]').click()")
        await pg.evaluate("document.querySelectorAll('#recList > *')[0].click()")
        await pg.wait_for_timeout(1500)
        await pg.mouse.click(5, 5)
        for _ in range(6):
            await pg.keyboard.press("ArrowDown")
            await pg.wait_for_timeout(80)
        st_t = await wait_hd_sync(pg, "tom_hd_w1.mp4")
        await pg.wait_for_timeout(1500)
        print("TOM state:", st_t)

        tom_shots = []
        await stage.screenshot(path=OUT + "pwv_t_off.png")
        tom_shots.append(("Tom Neck OFF", OUT + "pwv_t_off.png"))
        for mode in ["board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1200)
            p_out = OUT + f"pwv_t_{mode}.png"
            await stage.screenshot(path=p_out)
            tom_shots.append((f"Tom Neck {mode}", p_out))

        await pg.evaluate("document.querySelector('[data-view=\"hand\"]').click()")
        for mode in ["board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1000)
            p_out = OUT + f"pwv_t_{mode}_hand.png"
            await stage.screenshot(path=p_out)
            tom_shots.append((f"Tom Hand {mode}", p_out))

        stitch(tom_shots, OUT + "pwh_verify_tom.jpg", cols=4)

        print("HAND MASKS LOADED:", hand_reqs)
        print("ERRORS:", len(errors))
        for e in errors:
            print(" ", e)
        await b.close()

asyncio.run(main())
