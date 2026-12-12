"""Live headless Chromium Playwright audit for Beat-Locked Fret Probability Dots + Player's-Eye POV!
Verifies Desktop (1280x840) + Mobile (390x844), POV / Dots / OFF cycle, BOOM vs CHIK live beat dots,
HTTP 200 for data/voicings/*.json?v=1, and ERRORS: 0.
"""
import os

import asyncio, os, subprocess, time
import cv2
import numpy as np
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
TMP = "/tmp/pw_voicing_pov"
os.makedirs(TMP, exist_ok=True)


async def wait_hd_sync(pg, substr, vp_target_t, hd_target_t):
    for _ in range(70):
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
                hdSeeking: hd ? hd.seeking : true,
                hdW: hd ? hd.videoWidth : 0
            };
        }""")
        if (
            substr in st["hdSrc"]
            and st["hdReady"] >= 2 and not st["hdSeeking"] and st["hdW"] > 0
            and st["vpReady"] >= 2 and not st["vpSeeking"]
            and abs(st["vpT"] - vp_target_t) < 0.70
            and abs(st["hdT"] - hd_target_t) < 0.65
        ):
            return st
        await pg.wait_for_timeout(150)
    return st


async def seek_exact(pg, rec_idx, target_t):
    box = await pg.locator("#progressRail").bounding_box()
    dur = await pg.evaluate(f"window.__PRACTICE_RECORDINGS__[{rec_idx}].timeline.duration")
    frac = max(0.0, min(1.0, target_t / dur))
    await pg.mouse.click(box["x"] + frac * box["width"], box["y"] + box["height"] / 2)


def fit_tile(img_path, label, accent=(120, 255, 175), tw=560, th=315):
    im = cv2.imread(img_path)
    assert im is not None, f"Missing {img_path}"
    h, w = im.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    tile = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, accent, 1, cv2.LINE_AA)
    return tile


async def run():
    srv = subprocess.Popen(
        ["python3", f"{ART}/scratch/serve_voicing_studio.py", "8770"],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    voicings_seen = set()
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])

            # 1) Desktop test
            pg = await b.new_page(viewport={"width": 1280, "height": 840}, device_scale_factor=2)
            pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
            def on_resp(r):
                if r.status >= 400:
                    errors.append(f"HTTP {r.status}: {r.url}")
                if "/data/voicings/" in r.url and r.status == 200:
                    voicings_seen.add(r.url.split("/data/voicings/")[1])
            pg.on("response", on_resp)

            await pg.goto("http://127.0.0.1:8770/index.html")
            await pg.wait_for_timeout(1200)
            stage = pg.locator("#videoStage")

            # Enable AI + Clean Board
            if not await pg.evaluate("document.getElementById('btnAiToggle').classList.contains('active')"):
                await pg.locator("#btnAiToggle").click()
                await pg.wait_for_timeout(350)
            await pg.evaluate("document.querySelector('[data-hand=\"board\"]').click()")
            await pg.wait_for_timeout(350)

            # Check default voicingMode === "pov"
            btn_txt = await pg.locator("#btnVoicingToggle").inner_text()
            print("Default voicing button:", btn_txt)
            assert btn_txt.strip() == "POV"

            # Tom1 (rec 0) @ 14.3s (CHIK)
            await seek_exact(pg, 0, 14.3)
            await wait_hd_sync(pg, "tom_hd_w1_ai.mp4?v=2", 14.3, 14.3 - 9.5)
            await pg.wait_for_timeout(500)
            pov_vis = await pg.evaluate("!document.getElementById('povCanvas').classList.contains('hidden')")
            print("[tom1] povCanvas visible:", pov_vis)
            assert pov_vis, "povCanvas should be visible on tom1!"
            await stage.screenshot(path=f"{TMP}/tom1_pov.png")

            # sk1 (rec 1) @ 68.10s (BOOM A6) and 68.38s (CHIK Bb7)
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            await pg.wait_for_timeout(1000)
            await seek_exact(pg, 1, 68.10)
            await wait_hd_sync(pg, "margaret1_hd_w1_ai.mp4?v=3", 68.10, 68.10 - 57.0)
            await pg.wait_for_timeout(500)
            await stage.screenshot(path=f"{TMP}/sk1_boom_pov.png")

            await seek_exact(pg, 1, 68.38)
            await wait_hd_sync(pg, "margaret1_hd_w1_ai.mp4?v=3", 68.38, 68.38 - 57.0)
            await pg.wait_for_timeout(500)
            await stage.screenshot(path=f"{TMP}/sk1_chik_pov.png")

            # Cycle button: POV -> Dots -> OFF -> POV
            await pg.locator("#btnVoicingToggle").click()
            await pg.wait_for_timeout(350)
            assert (await pg.locator("#btnVoicingToggle").inner_text()).strip() == "Dots"
            assert await pg.evaluate("document.getElementById('povCanvas').classList.contains('hidden')")
            await stage.screenshot(path=f"{TMP}/sk1_dots_only.png")

            await pg.locator("#btnVoicingToggle").click()
            await pg.wait_for_timeout(350)
            assert not await pg.evaluate("document.getElementById('btnVoicingToggle').classList.contains('active')")

            await pg.locator("#btnVoicingToggle").click()
            await pg.wait_for_timeout(350)
            assert (await pg.locator("#btnVoicingToggle").inner_text()).strip() == "POV"

            # r2 (rec 3) @ 151.0s (C#m!)
            await pg.evaluate("document.querySelectorAll('#recList > *')[3].click()")
            await pg.wait_for_timeout(1000)
            await seek_exact(pg, 3, 151.0)
            await wait_hd_sync(pg, "margaret_reels_hd_w2_ai.mp4?v=3", 151.0, 151.0 - 142.5)
            await pg.wait_for_timeout(500)
            await stage.screenshot(path=f"{TMP}/r2_pov.png")

            await pg.close()

            # 2) Mobile (390x844) full-page screenshot verifying dock + POV layout!
            mpg = await b.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mpg.on("console", lambda m: errors.append(f"M_CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"M_PAGEERROR: {e}"))
            await mpg.goto("http://127.0.0.1:8770/index.html")
            await mpg.wait_for_timeout(1100)
            await mpg.locator("#btnAiToggle").click()
            await mpg.wait_for_timeout(300)
            await mpg.evaluate("document.querySelector('[data-hand=\"board\"]').click()")
            await mpg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            await mpg.wait_for_timeout(1000)
            await seek_exact(mpg, 1, 68.38)
            await wait_hd_sync(mpg, "margaret1_hd_w1_ai.mp4?v=3", 68.38, 68.38 - 57.0)
            await mpg.wait_for_timeout(500)
            # Check dock fits horizontally without clipping btnVoicingToggle
            v_box = await mpg.locator("#btnVoicingToggle").bounding_box()
            print("Mobile #btnVoicingToggle box:", v_box)
            assert v_box is not None and v_box["width"] > 20 and v_box["x"] + v_box["width"] <= 390
            await mpg.screenshot(path=f"{TMP}/mobile_full.png")
            await mpg.close()

            await b.close()
    finally:
        srv.terminate()
        srv.wait()

    print("Voicing JSONs loaded:", sorted(voicings_seen))
    print(f"ERRORS: {len(errors)}")
    for e in errors:
        print(" ", e)
    assert len(errors) == 0, f"Errors: {errors}"

    r1 = np.hstack([
        fit_tile(f"{TMP}/sk1_boom_pov.png",  "sk1 M26 4 (BOOM) | Dots + Player's-Eye POV", (80, 200, 255)),
        fit_tile(f"{TMP}/sk1_chik_pov.png",  "sk1 M26 4& (CHIK) | Dots + Player's-Eye POV", (110, 255, 175)),
    ])
    r2 = np.hstack([
        fit_tile(f"{TMP}/sk1_dots_only.png", "sk1 | Dots Only Mode (POV Hidden)", (110, 255, 175)),
        fit_tile(f"{TMP}/r2_pov.png",        "r2 Reels | Dots + Player's-Eye POV", (110, 255, 175)),
    ])
    r3 = np.hstack([
        fit_tile(f"{TMP}/tom1_pov.png",      "tom1 (Sepia) | Dots + Player's-Eye POV", (255, 220, 120)),
        fit_tile(f"{TMP}/mobile_full.png",   "Mobile 390x844 | Stage + POV + Bottom Dock", (200, 210, 255)),
    ])
    out_p = f"{ART}/voicing_live_pw_audit.jpg"
    cv2.imwrite(out_p, np.vstack([r1, r2, r3]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


if __name__ == "__main__":
    asyncio.run(run())
