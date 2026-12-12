"""Playwright verification for Step 1 full-neck Kling AI integration (sk1, tom1, tom2).
Checks AI ON/OFF, Board OFF / Clean Board / Studio Black, Q Hand + Neck zoom,
and writes user-facing audit artifact fullneck_ai_v2_audit.jpg.
"""
import asyncio
import os
import subprocess
import time
import cv2
import numpy as np
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))
TMP = "/tmp/pw_fullneck_v2"
os.makedirs(TMP, exist_ok=True)


async def wait_hd_sync(pg, substr, vp_target_t, hd_target_t):
    st = {}
    for _ in range(60):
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


async def set_hand_mode(pg, hand_mode):
    await pg.evaluate(f"document.querySelector('[data-hand=\"{hand_mode}\"]').click()")
    await pg.wait_for_timeout(450)


async def set_view_mode(pg, view_mode):
    await pg.evaluate(f"document.querySelector('[data-view=\"{view_mode}\"]').click()")
    await pg.wait_for_timeout(450)


async def ensure_ai(pg, want_on):
    is_on = await pg.evaluate("document.getElementById('btnAiToggle').classList.contains('active')")
    if bool(is_on) != bool(want_on):
        await pg.locator("#btnAiToggle").click()
        await pg.wait_for_timeout(500)


def fit_tile(img_path, label, accent=(120, 255, 160), tw=640, th=360):
    im = cv2.imread(img_path)
    assert im is not None, f"Missing {img_path}"
    h, w = im.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    tile = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, accent, 1, cv2.LINE_AA)
    return tile


async def run():
    srv = subprocess.Popen(
        ["python3", f"{ART}/scratch/serve_voicing_studio.py", "8767"],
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

            await pg.goto("http://127.0.0.1:8767/index.html")
            await pg.wait_for_timeout(1600)

            stage = pg.locator("#videoStage")

            meta = await pg.evaluate("""() => ({
                scriptSrc: Array.from(document.scripts).find(s => s.src.includes('recordings.js'))?.src,
                rec0Ai: window.__PRACTICE_RECORDINGS__[0].hdClips.map(c => [c.hand, c.aiSrc, c.aiFullNeck]),
                rec1Ai: window.__PRACTICE_RECORDINGS__[1].hdClips.map(c => [c.hand, c.aiSrc, c.aiFullNeck]),
            })""")
            print("Loaded meta:", meta)
            assert meta["rec0Ai"][0][2] is True and "v=2" in meta["rec0Ai"][0][1]
            assert meta["rec0Ai"][1][2] is True and "v=2" in meta["rec0Ai"][1][1]
            assert meta["rec1Ai"][0][2] is True and "v=2" in meta["rec1Ai"][0][1]

            # 1) Tom Anderson (rec[0]): turn AI ON, test tom1 @ 17.8s and tom2 @ 48.3s
            await ensure_ai(pg, True)
            await set_view_mode(pg, "follow")

            await seek_via_rail(pg, 0, 17.8)
            st_t1 = await wait_hd_sync(pg, "tom_hd_w1_ai.mp4?v=2", 17.8, 17.8 - 9.5)
            print("tom1 @ 17.8s AI ON:", st_t1)
            assert "tom_hd_w1_ai.mp4?v=2" in st_t1["hdSrc"]
            await pg.wait_for_timeout(450)
            await set_hand_mode(pg, "off")
            await stage.screenshot(path=f"{TMP}/tom1_off.png")
            await set_hand_mode(pg, "board")
            await stage.screenshot(path=f"{TMP}/tom1_board.png")
            await set_hand_mode(pg, "studio")
            await stage.screenshot(path=f"{TMP}/tom1_studio.png")

            await seek_via_rail(pg, 0, 48.3)
            st_t2 = await wait_hd_sync(pg, "tom_hd_w2_ai.mp4?v=2", 48.3, 48.3 - 46.0)
            print("tom2 @ 48.3s AI ON:", st_t2)
            assert "tom_hd_w2_ai.mp4?v=2" in st_t2["hdSrc"]
            await pg.wait_for_timeout(450)
            await set_hand_mode(pg, "board")
            await stage.screenshot(path=f"{TMP}/tom2_board.png")
            await set_hand_mode(pg, "studio")
            await stage.screenshot(path=f"{TMP}/tom2_studio.png")

            # 2) Skinner (rec[1]): t = 72.6s (user's exact screenshot moment!)
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            await pg.wait_for_timeout(1200)
            await ensure_ai(pg, True)

            # Q Hand zoom
            await set_view_mode(pg, "hand")
            await seek_via_rail(pg, 1, 72.6)
            st_sk = await wait_hd_sync(pg, "margaret1_hd_w1_ai.mp4?v=2", 72.6, 72.6 - 57.0)
            print("sk1 @ 72.6s Q Hand AI ON:", st_sk)
            assert "margaret1_hd_w1_ai.mp4?v=2" in st_sk["hdSrc"]
            await pg.wait_for_timeout(500)

            await set_hand_mode(pg, "off")
            await stage.screenshot(path=f"{TMP}/sk1_hand_off.png")
            await set_hand_mode(pg, "board")
            await stage.screenshot(path=f"{TMP}/sk1_hand_board.png")
            await set_hand_mode(pg, "studio")
            await stage.screenshot(path=f"{TMP}/sk1_hand_studio.png")

            # AI OFF + Clean Board fallback check in Q Hand
            await ensure_ai(pg, False)
            st_sk_fb = await wait_hd_sync(pg, "margaret1_hd_w1.mp4", 72.6, 72.6 - 57.0)
            print("sk1 @ 72.6s Q Hand AI OFF fallback:", st_sk_fb)
            assert "_ai.mp4" not in st_sk_fb["hdSrc"] and "margaret1_hd_w1.mp4" in st_sk_fb["hdSrc"]
            await set_hand_mode(pg, "board")
            await pg.wait_for_timeout(450)
            await stage.screenshot(path=f"{TMP}/sk1_hand_fallback_board.png")

            # Neck zoom with AI ON
            await ensure_ai(pg, True)
            await set_view_mode(pg, "follow")
            st_sk_n = await wait_hd_sync(pg, "margaret1_hd_w1_ai.mp4?v=2", 72.6, 72.6 - 57.0)
            print("sk1 @ 72.6s Neck AI ON:", st_sk_n)
            await pg.wait_for_timeout(450)
            await set_hand_mode(pg, "board")
            await stage.screenshot(path=f"{TMP}/sk1_neck_board.png")
            await set_hand_mode(pg, "studio")
            await stage.screenshot(path=f"{TMP}/sk1_neck_studio.png")

            # Also verify Board dock toggle cycle label works cleanly
            await pg.locator("#btnBoardToggle").click()
            await pg.wait_for_timeout(200)
            b_lbl = await pg.evaluate("document.getElementById('btnBoardToggle').textContent")
            print("Board toggle after studio ->", b_lbl)

            await b.close()
    finally:
        srv.terminate()
        srv.wait()

    print(f"ERRORS: {len(errors)}")
    for e in errors:
        print(" ", e)
    assert len(errors) == 0, f"Playwright had errors: {errors}"

    rows = [
        np.hstack([
            fit_tile(f"{TMP}/sk1_hand_off.png", "sk1 t=72.6s Q Hand | AI ON + Board OFF (Full Scene)", (255, 220, 90)),
            fit_tile(f"{TMP}/sk1_hand_board.png", "sk1 t=72.6s Q Hand | AI ON + Clean Board (Full Kling Neck)", (80, 255, 140)),
        ]),
        np.hstack([
            fit_tile(f"{TMP}/sk1_hand_studio.png", "sk1 t=72.6s Q Hand | AI ON + Studio Black (Zero Cut Seam)", (80, 255, 140)),
            fit_tile(f"{TMP}/sk1_hand_fallback_board.png", "sk1 t=72.6s Q Hand | AI OFF + Clean Board (2D Fallback)", (120, 200, 255)),
        ]),
        np.hstack([
            fit_tile(f"{TMP}/sk1_neck_board.png", "sk1 t=72.6s Neck | AI ON + Clean Board", (80, 255, 140)),
            fit_tile(f"{TMP}/sk1_neck_studio.png", "sk1 t=72.6s Neck | AI ON + Studio Black", (80, 255, 140)),
        ]),
        np.hstack([
            fit_tile(f"{TMP}/tom1_off.png", "tom1 t=17.8s Neck | AI ON + Board OFF", (255, 220, 90)),
            fit_tile(f"{TMP}/tom1_board.png", "tom1 t=17.8s Neck | AI ON + Clean Board (Kling Sepia Neck)", (80, 255, 140)),
        ]),
        np.hstack([
            fit_tile(f"{TMP}/tom1_studio.png", "tom1 t=17.8s Neck | AI ON + Studio Black", (80, 255, 140)),
            fit_tile(f"{TMP}/tom2_studio.png", "tom2 t=48.3s Neck | AI ON + Studio Black", (80, 255, 140)),
        ]),
    ]
    out_img = f"{ART}/fullneck_ai_v2_audit.jpg"
    cv2.imwrite(out_img, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved user artifact:", out_img)


if __name__ == "__main__":
    asyncio.run(run())
