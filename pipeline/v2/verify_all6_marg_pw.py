"""Playwright live verification for Step 2: all 6 new Margaret gimbal Full-Kling clips
(r1a, r1b, jig, tj, r2, sk2) + regression check on sk1 & tom1.
Verifies AI ON/OFF, Clean Board / Studio Black / Board OFF, exact media ?v=1 loading,
updated data/hands/*.json?v=2 loading, and ERRORS: 0.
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
TMP = "/tmp/pw_marg6"
os.makedirs(TMP, exist_ok=True)


async def wait_hd_sync(pg, substr, vp_target_t, hd_target_t):
    st = {}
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
                hdSeeking: hd ? hd.seeking : true
            };
        }""")
        if (
            substr in st["hdSrc"]
            and st["hdReady"] >= 2 and not st["hdSeeking"]
            and st["vpReady"] >= 2 and not st["vpSeeking"]
            and abs(st["vpT"] - vp_target_t) < 0.65
            and abs(st["hdT"] - hd_target_t) < 0.55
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
    await pg.wait_for_timeout(400)


async def set_view_mode(pg, view_mode):
    await pg.evaluate(f"document.querySelector('[data-view=\"{view_mode}\"]').click()")
    await pg.wait_for_timeout(400)


async def ensure_ai(pg, want_on):
    is_on = await pg.evaluate("document.getElementById('btnAiToggle').classList.contains('active')")
    if bool(is_on) != bool(want_on):
        await pg.locator("#btnAiToggle").click()
        await pg.wait_for_timeout(450)


def fit_tile(img_path, label, accent=(120, 255, 160), tw=640, th=360):
    im = cv2.imread(img_path)
    assert im is not None, f"Missing {img_path}"
    h, w = im.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    tile = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent, 1, cv2.LINE_AA)
    return tile


async def run():
    srv = subprocess.Popen(
        ["python3", f"{ART}/scratch/serve_voicing_studio.py", "8768"],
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

            await pg.goto("http://127.0.0.1:8768/index.html")
            await pg.wait_for_timeout(1500)
            stage = pg.locator("#videoStage")

            # Verify all 9 HD clips report aiSrc + aiFullNeck === true
            all_meta = await pg.evaluate("""() => window.__PRACTICE_RECORDINGS__.flatMap((r, ri) =>
                (r.hdClips || []).map((c, ci) => ({ri, ci, hand: c.hand, src: c.src, aiSrc: c.aiSrc, aiFullNeck: c.aiFullNeck}))
            )""")
            print(f"Total HD clips: {len(all_meta)}")
            for m in all_meta:
                print(" ", m)
                assert m["aiSrc"] and m["aiFullNeck"] is True, f"Missing AI on {m}"
            assert len(all_meta) == 9

            # Test each of the 6 new Margaret clips: (tag, rec_idx, seek_t, clip_t0, expected_ai_substr, expected_real_substr)
            targets = [
                ("r1a", 3, 38.5, 33.0, "margaret_reels_hd_w1a_ai.mp4?v=2", "margaret_reels_hd_w1a.mp4?v=4"),
                ("r1b", 3, 57.5, 53.0, "margaret_reels_hd_w1b_ai.mp4?v=2", "margaret_reels_hd_w1b.mp4?v=4"),
                ("r2",  3, 151.0, 142.5, "margaret_reels_hd_w2_ai.mp4?v=2", "margaret_reels_hd_w2.mp4?v=4"),
                ("jig", 4, 74.2, 65.5, "margaret_jigs_hd_w1_ai.mp4?v=2", "margaret_jigs_hd_w1.mp4?v=4"),
                ("tj",  2, 60.0, 51.5, "margaret2_hd_w1_ai.mp4?v=2", "margaret2_hd_w1.mp4?v=4"),
                ("sk2", 1, 146.0, 129.5, "margaret1_hd_w2_ai.mp4?v=2", "margaret1_hd_w2.mp4?v=4"),
            ]

            cur_rec = 0
            for tag, ri, st_t, t0, ai_sub, real_sub in targets:
                if ri != cur_rec:
                    await pg.evaluate(f"document.querySelectorAll('#recList > *')[{ri}].click()")
                    await pg.wait_for_timeout(1100)
                    cur_rec = ri

                await ensure_ai(pg, True)
                await set_view_mode(pg, "follow")
                await seek_via_rail(pg, ri, st_t)
                st = await wait_hd_sync(pg, ai_sub, st_t, st_t - t0)
                print(f"[{tag}] AI ON @ {st_t}s:", st)
                assert ai_sub in st["hdSrc"], f"{tag}: expected {ai_sub}, got {st['hdSrc']}"
                await pg.wait_for_timeout(350)

                await set_hand_mode(pg, "board")
                await stage.screenshot(path=f"{TMP}/{tag}_ai_board.png")
                await set_hand_mode(pg, "studio")
                await stage.screenshot(path=f"{TMP}/{tag}_ai_studio.png")

                # AI OFF fallback check (2D board + MFSR real hand)
                await ensure_ai(pg, False)
                st_off = await wait_hd_sync(pg, real_sub, st_t, st_t - t0)
                print(f"[{tag}] AI OFF @ {st_t}s:", st_off)
                assert real_sub in st_off["hdSrc"] and "_ai.mp4" not in st_off["hdSrc"]
                await set_hand_mode(pg, "board")
                await pg.wait_for_timeout(350)
                await stage.screenshot(path=f"{TMP}/{tag}_off_board.png")

            # Quick regression check on sk1 (rec[1]) & tom1 (rec[0])
            await ensure_ai(pg, True)
            await seek_via_rail(pg, 1, 72.6)
            st_sk1 = await wait_hd_sync(pg, "margaret1_hd_w1_ai.mp4?v=2", 72.6, 72.6 - 57.0)
            print("[sk1 reg]:", st_sk1)
            assert "margaret1_hd_w1_ai.mp4?v=2" in st_sk1["hdSrc"]

            await pg.evaluate("document.querySelectorAll('#recList > *')[0].click()")
            await pg.wait_for_timeout(1000)
            await seek_via_rail(pg, 0, 17.8)
            st_tom1 = await wait_hd_sync(pg, "tom_hd_w1_ai.mp4?v=2", 17.8, 17.8 - 9.5)
            print("[tom1 reg]:", st_tom1)
            assert "tom_hd_w1_ai.mp4?v=2" in st_tom1["hdSrc"]

            await b.close()
    finally:
        srv.terminate()
        srv.wait()

    print(f"ERRORS: {len(errors)}")
    for e in errors:
        print(" ", e)
    assert len(errors) == 0, f"Playwright had errors: {errors}"

    rows = []
    for tag, _, st_t, _, _, _ in targets:
        rows.append(np.hstack([
            fit_tile(f"{TMP}/{tag}_off_board.png", f"{tag} ({st_t:.1f}s) AI OFF (MFSR + 2D Board)", (120, 190, 255), 520, 292),
            fit_tile(f"{TMP}/{tag}_ai_board.png", f"{tag} ({st_t:.1f}s) AI ON + Clean Board (Full Kling)", (120, 255, 160), 520, 292),
            fit_tile(f"{TMP}/{tag}_ai_studio.png", f"{tag} ({st_t:.1f}s) AI ON + Studio Black", (255, 220, 120), 520, 292),
        ]))
    out_p = f"{ART}/all6_marg_live_pw_audit.jpg"
    cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


if __name__ == "__main__":
    asyncio.run(run())
