"""Playwright verification for Tom Anderson (tom1 & tom2) board overlay alignment & nut/binding proportions,
plus Skinner (sk1) regression check. Saves user-facing artifact tom_nut_align_fix_ab.jpg.
"""
import asyncio
import json
import os
import subprocess
import time
import cv2
import numpy as np
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
TMP = "/tmp/pw_tom_nut"
os.makedirs(TMP, exist_ok=True)


async def wait_hd_sync(pg, substr, vp_target_t, hd_target_t):
    st = {}
    for _ in range(55):
        st = await pg.evaluate("""() => {
            const hd = document.getElementById('hdPlayer');
            const vp = document.getElementById('videoPlayer');
            return {
                vpT: vp ? vp.currentTime : -1,
                vpReady: vp ? vp.readyState : 0,
                vpSeeking: vp ? vp.seeking : true,
                hdSrc: hd ? hd.currentSrc : '',
                hdT: hd ? hd.currentTime : -1,
                hdReady: hd ? hd.readyState : 0,
                hdSeeking: hd ? hd.seeking : true
            };
        }""")
        if (
            substr in st["hdSrc"]
            and st["hdReady"] >= 2 and not st["hdSeeking"]
            and st["vpReady"] >= 2 and not st["vpSeeking"]
            and abs(st["vpT"] - vp_target_t) < 0.65
            and abs(st["hdT"] - hd_target_t) < 0.50
        ):
            return st
        await pg.wait_for_timeout(150)
    return st


async def seek_via_rail(pg, rec_idx, target_t):
    box = await pg.locator("#progressRail").bounding_box()
    assert box is not None and box["width"] > 0
    dur = await pg.evaluate(f"window.__PRACTICE_RECORDINGS__[{rec_idx}].timeline.duration")
    frac = max(0.0, min(1.0, target_t / dur))
    await pg.mouse.click(box["x"] + frac * box["width"], box["y"] + box["height"] / 2)


async def set_mode(pg, hand_mode):
    await pg.evaluate(f"document.querySelector('[data-hand=\"{hand_mode}\"]').click()")
    await pg.wait_for_timeout(450)


def zoom_nut_region(img):
    """Crop the right-end nut & frets 0..4 area of stageCanvas and upscale 2x for sharp visual audit."""
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.25), int(h * 0.65)
    x0, x1 = int(w * 0.65), int(w * 0.91)
    crop = img[y0:y1, x0:x1]
    return cv2.resize(crop, (w // 2, h), interpolation=cv2.INTER_CUBIC)


def build_tile(img_path, label, include_zoom=True):
    im = cv2.imread(img_path)
    assert im is not None, f"Missing {img_path}"
    tw, th = 640, 340
    h, w = im.shape[:2]
    if include_zoom:
        sc = min(420 / w, th / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        left = np.zeros((th, 420, 3), np.uint8)
        yoff = (th - nh) // 2
        left[yoff:yoff + nh, :nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)

        crop = im[int(h * 0.27):int(h * 0.64), int(w * 0.66):int(w * 0.90)]
        macro = cv2.resize(crop, (220, th), interpolation=cv2.INTER_CUBIC)
        cv2.line(macro, (0, 0), (0, th), (80, 80, 80), 2)
        tile = np.hstack([left, macro])
        cv2.putText(tile, "NUT ZOOM", (428, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 90), 1, cv2.LINE_AA)
    else:
        sc = min(tw / w, th / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        tile = np.zeros((th, tw, 3), np.uint8)
        yoff = (th - nh) // 2
        xoff = (tw - nw) // 2
        tile[yoff:yoff + nh, xoff:xoff + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)

    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 190), 1, cv2.LINE_AA)
    return tile


async def run():
    srv = subprocess.Popen(
        ["python3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve_voicing_studio.py"), "8766"],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            pg = await b.new_page(viewport={"width": 1280, "height": 840}, device_scale_factor=2)
            pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
            pg.on("response", lambda r: errors.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None)

            await pg.goto("http://127.0.0.1:8766/index.html")
            await pg.wait_for_timeout(1800)

            stage = pg.locator("#videoStage")

            meta = await pg.evaluate("""() => ({
                scriptSrc: Array.from(document.scripts).find(s => s.src.includes('recordings.js'))?.src,
                tomLengths: window.__PRACTICE_RECORDINGS__[0].hdClips.map(c => c.p.length),
                sample100: window.__PRACTICE_RECORDINGS__[0].hdClips[0].p[100].slice(0,4)
            })""")
            print("Browser loaded:", meta)

            tom1_cases = [
                (10.2, "tom1 10.2s (f~21 pan-in)"),
                (14.5, "tom1 14.5s (f~150)"),
                (17.8, "tom1 17.8s (f~250)"),
                (22.1, "tom1 22.1s (f~378 tilt)"),
            ]
            for t, lbl in tom1_cases:
                await seek_via_rail(pg, 0, t)
                st = await wait_hd_sync(pg, "tom_hd_w1", t, t - 9.5)
                await pg.wait_for_timeout(500)
                print(f"Seek {lbl}:", st)
                await set_mode(pg, "off")
                await stage.screenshot(path=f"{TMP}/t1_{t}_off.png")
                await set_mode(pg, "board")
                await stage.screenshot(path=f"{TMP}/t1_{t}_board.png")
                if t == 17.8:
                    await set_mode(pg, "studio")
                    await stage.screenshot(path=f"{TMP}/t1_{t}_studio.png")

            await seek_via_rail(pg, 0, 48.3)
            st2 = await wait_hd_sync(pg, "tom_hd_w2", 48.3, 48.3 - 46.0)
            await pg.wait_for_timeout(500)
            print("Seek tom2 48.3s:", st2)
            await set_mode(pg, "off")
            await stage.screenshot(path=f"{TMP}/t2_48.3_off.png")
            await pg.locator("#btnBoardToggle").click()
            await pg.wait_for_timeout(450)
            hm_board = await pg.evaluate("document.getElementById('btnBoardToggle').textContent")
            await stage.screenshot(path=f"{TMP}/t2_48.3_board.png")
            await pg.locator("#btnBoardToggle").click()
            await pg.wait_for_timeout(450)
            hm_black = await pg.evaluate("document.getElementById('btnBoardToggle').textContent")
            await stage.screenshot(path=f"{TMP}/t2_48.3_studio.png")
            print(f"Dock toggle labels verified: board='{hm_board}', studio='{hm_black}'")

            await set_mode(pg, "off")
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            await pg.wait_for_timeout(1200)
            await seek_via_rail(pg, 1, 65.0)
            st_sk = await wait_hd_sync(pg, "margaret1_hd_w1", 65.0, 65.0 - 57.0)
            await pg.wait_for_timeout(500)
            print("Seek sk1 65.0s:", st_sk)
            await stage.screenshot(path=f"{TMP}/sk1_65_off.png")
            await set_mode(pg, "board")
            await stage.screenshot(path=f"{TMP}/sk1_65_board.png")
            await set_mode(pg, "studio")
            await stage.screenshot(path=f"{TMP}/sk1_65_studio.png")

            await b.close()
    finally:
        srv.terminate()
        srv.wait()

    print(f"ERRORS: {len(errors)}")
    for e in errors:
        print(" ", e)
    assert len(errors) == 0, f"Playwright had errors: {errors}"

    # Assemble visual audit sheet (6 rows x 2 columns)
    rows = [
        np.hstack([build_tile(f"{TMP}/t1_10.2_off.png", "tom1 f~21 Real Video (OFF)"),
                   build_tile(f"{TMP}/t1_10.2_board.png", "tom1 f~21 Clean Board (Fixed Nut)")]),
        np.hstack([build_tile(f"{TMP}/t1_17.8_off.png", "tom1 f~250 Real Video (OFF)"),
                   build_tile(f"{TMP}/t1_17.8_board.png", "tom1 f~250 Clean Board (Fixed Nut)")]),
        np.hstack([build_tile(f"{TMP}/t1_22.1_off.png", "tom1 f~378 Real Video (OFF)"),
                   build_tile(f"{TMP}/t1_22.1_board.png", "tom1 f~378 Clean Board (Fixed Nut)")]),
        np.hstack([build_tile(f"{TMP}/t2_48.3_off.png", "tom2 f~70 Real Video (OFF)"),
                   build_tile(f"{TMP}/t2_48.3_board.png", "tom2 f~70 Clean Board (Tight Nut)")]),
        np.hstack([build_tile(f"{TMP}/t1_17.8_studio.png", "tom1 Studio Black (6mm Round Dots)", False),
                   build_tile(f"{TMP}/t2_48.3_studio.png", "tom2 Studio Black (Tight Nut/Bind)", False)]),
        np.hstack([build_tile(f"{TMP}/sk1_65_board.png", "sk1 Regression: Clean Board", False),
                   build_tile(f"{TMP}/sk1_65_studio.png", "sk1 Regression: Studio Black", False)]),
    ]
    out_img = f"{ART}/tom_nut_align_fix_ab.jpg"
    cv2.imwrite(out_img, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved user artifact:", out_img)


if __name__ == "__main__":
    asyncio.run(run())
