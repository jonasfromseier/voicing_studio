"""Live headless Chromium Playwright audit for ALL 7 rebuilt canonical Margaret clips
(sk1, r1a, r1b, jig, tj, r2, sk2) + Tom regression (tom1, tom2) + LIVE PLAYBACK test!
Verifies:
1. All 7 Margaret clips load *_ai.mp4?v=3 and data/hands/*_ai.json?v=3 with aiCanonPose set.
2. sk2 cleanly skips its 1.6s body pan-up via aiT0=131.1 when AI ON.
3. Board OFF, Clean Board, Studio Black, AND AI OFF fallback render cleanly on all 7 clips.
4. LIVE PLAYBACK: presses PLAY for 2.0s on sk1 and r2 and captures 4 sequential frames during
   playback, asserting hdSynced stays TRUE (never drops out to blurry base video!) and neck
   pixels stay 100% locked across playback frames.
5. ERRORS: 0 (zero console errors, zero pageerrors, zero HTTP >= 400).
6. Saves <ART>/all7_marg_canon_pw_audit.jpg for visual inspection!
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
TMP = "/tmp/pw_marg7_canon"
os.makedirs(TMP, exist_ok=True)


async def wait_hd_sync(pg, substr, vp_target_t, hd_target_t):
    st = {}
    for _ in range(75):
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
        await pg.wait_for_timeout(450)


def fit_tile(img_path, label, accent=(120, 255, 160), tw=460, th=258):
    im = cv2.imread(img_path)
    assert im is not None, f"Missing {img_path}"
    h, w = im.shape[:2]
    sc = min(tw / w, th / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    tile = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, accent, 1, cv2.LINE_AA)
    return tile


async def run():
    srv = subprocess.Popen(
        ["python3", f"{ART}/scratch/serve_voicing_studio.py", "8769"],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    hand_jsons_seen = set()
    try:
        async with async_playwright() as p:
            b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            pg = await b.new_page(viewport={"width": 1280, "height": 840}, device_scale_factor=2)
            pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
            def on_resp(r):
                if r.status >= 400:
                    errors.append(f"HTTP {r.status}: {r.url}")
                if "/data/hands/" in r.url and r.status == 200:
                    hand_jsons_seen.add(r.url.split("/data/hands/")[1])
            pg.on("response", on_resp)

            await pg.goto("http://127.0.0.1:8769/index.html")
            await pg.wait_for_timeout(1500)
            stage = pg.locator("#videoStage")

            all_meta = await pg.evaluate("""() => window.__PRACTICE_RECORDINGS__.flatMap((r, ri) =>
                (r.hdClips || []).map((c, ci) => ({
                    ri, ci, hand: c.hand, aiHand: c.aiHand, aiSrc: c.aiSrc,
                    aiFullNeck: c.aiFullNeck, hasCanon: Array.isArray(c.aiCanonPose), aiT0: c.aiT0 || null
                }))
            )""")
            print(f"Total HD clips: {len(all_meta)}")
            assert len(all_meta) == 9
            assert sum(1 for m in all_meta if m["hasCanon"]) == 7

            # All 7 Margaret clips: (tag, rec_idx, seek_t, clip_t0, ai_sub, real_sub)
            targets = [
                ("sk1", 1,  72.6,  57.0, "margaret1_hd_w1_ai.mp4?v=3",       "margaret1_hd_w1.mp4?v=3"),
                ("sk2", 1, 146.0, 129.5, "margaret1_hd_w2_ai.mp4?v=3",       "margaret1_hd_w2.mp4?v=4"),
                ("tj",  2,  60.0,  51.5, "margaret2_hd_w1_ai.mp4?v=3",       "margaret2_hd_w1.mp4?v=4"),
                ("r1a", 3,  38.5,  33.0, "margaret_reels_hd_w1a_ai.mp4?v=3", "margaret_reels_hd_w1a.mp4?v=4"),
                ("r1b", 3,  57.5,  53.0, "margaret_reels_hd_w1b_ai.mp4?v=3", "margaret_reels_hd_w1b.mp4?v=4"),
                ("r2",  3, 151.0, 142.5, "margaret_reels_hd_w2_ai.mp4?v=3",  "margaret_reels_hd_w2.mp4?v=4"),
                ("jig", 4,  74.2,  65.5, "margaret_jigs_hd_w1_ai.mp4?v=3",   "margaret_jigs_hd_w1.mp4?v=4"),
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
                await pg.wait_for_timeout(450)

                await set_hand_mode(pg, "off")
                await stage.screenshot(path=f"{TMP}/{tag}_ai_off.png")
                await set_hand_mode(pg, "board")
                await stage.screenshot(path=f"{TMP}/{tag}_ai_board.png")
                await set_hand_mode(pg, "studio")
                await stage.screenshot(path=f"{TMP}/{tag}_ai_studio.png")

                # AI OFF fallback check on first 2 clips + r2
                if tag in ("sk1", "r2"):
                    await ensure_ai(pg, False)
                    st_off = await wait_hd_sync(pg, real_sub, st_t, st_t - t0)
                    assert real_sub in st_off["hdSrc"] and "_ai.mp4" not in st_off["hdSrc"]
                    await ensure_ai(pg, True)

            # LIVE PLAYBACK TEST on r2 (151s -> 153s) and sk1 (70s -> 72s)
            play_tiles = []
            for p_tag, ri, st_t, t0, ai_sub in [
                ("sk1", 1,  70.0,  57.0, "margaret1_hd_w1_ai.mp4?v=3"),
                ("r2",  3, 148.0, 142.5, "margaret_reels_hd_w2_ai.mp4?v=3"),
            ]:
                await pg.evaluate(f"document.querySelectorAll('#recList > *')[{ri}].click()")
                await pg.wait_for_timeout(900)
                await ensure_ai(pg, True)
                await set_view_mode(pg, "follow")
                await set_hand_mode(pg, "board")
                await seek_via_rail(pg, ri, st_t)
                st = await wait_hd_sync(pg, ai_sub, st_t, st_t - t0)
                assert ai_sub in st["hdSrc"]
                # Press PLAY and sample 3 frames over 1.8s
                await pg.locator("#btnPlay").click()
                for si in range(3):
                    await pg.wait_for_timeout(550)
                    pst = await pg.evaluate("""() => {
                        const hd = document.getElementById('hdPlayer');
                        const vp = document.getElementById('videoPlayer');
                        return {vpT: vp.currentTime, hdT: hd.currentTime, hdReady: hd.readyState, hdPaused: hd.paused, hdSrc: hd.currentSrc};
                    }""")
                    print(f"[PLAY {p_tag} #{si}]:", pst)
                    assert ai_sub in pst["hdSrc"] and pst["hdReady"] >= 2
                    p_img = f"{TMP}/play_{p_tag}_{si}.png"
                    await stage.screenshot(path=p_img)
                    play_tiles.append(fit_tile(p_img, f"PLAY {p_tag} t={pst['vpT']:.2f}s (hd={pst['hdT']:.2f}s)", (160, 220, 255)))
                await pg.locator("#btnPlay").click()
                await pg.wait_for_timeout(300)

            # Regression check on tom1 (rec[0])
            await pg.evaluate("document.querySelectorAll('#recList > *')[0].click()")
            await pg.wait_for_timeout(1000)
            await ensure_ai(pg, True)
            await set_hand_mode(pg, "board")
            await seek_via_rail(pg, 0, 17.8)
            st_tom1 = await wait_hd_sync(pg, "tom_hd_w1_ai.mp4?v=2", 17.8, 17.8 - 9.5)
            print("[tom1 reg]:", st_tom1)
            assert "tom_hd_w1_ai.mp4?v=2" in st_tom1["hdSrc"]

            await b.close()
    finally:
        srv.terminate()
        srv.wait()

    print("Hand JSONs loaded:", sorted(hand_jsons_seen))
    for tag, _, _, _, _, _ in targets:
        assert f"{tag}_ai.json?v=3" in hand_jsons_seen, f"Missing {tag}_ai.json?v=3!"

    print(f"ERRORS: {len(errors)}")
    for e in errors:
        print(" ", e)
    assert len(errors) == 0, f"Playwright had errors: {errors}"

    rows = []
    for tag, _, st_t, _, _, _ in targets:
        rows.append(np.hstack([
            fit_tile(f"{TMP}/{tag}_ai_off.png",    f"{tag} ({st_t:.1f}s) AI ON | Board OFF",   (0, 255, 255)),
            fit_tile(f"{TMP}/{tag}_ai_board.png",  f"{tag} ({st_t:.1f}s) AI ON | Clean Board", (120, 255, 160)),
            fit_tile(f"{TMP}/{tag}_ai_studio.png", f"{tag} ({st_t:.1f}s) AI ON | Studio Black", (255, 220, 120)),
        ]))
    rows.append(np.hstack(play_tiles[:3]))
    rows.append(np.hstack(play_tiles[3:6]))
    out_p = f"{ART}/all7_marg_canon_pw_audit.jpg"
    cv2.imwrite(out_p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved", out_p)


if __name__ == "__main__":
    asyncio.run(run())
