#!/usr/bin/env python3
"""Playwright verification for Real + Mild Sharp everywhere across index.html (all 5 video recs,
Clean Board & Studio Black hand modes, zero AI buttons/requests) and golden.html (Real + Mild Sharp only,
no .img-btn, frame stepper working cleanly).
"""
import asyncio
import os
import subprocess
import time
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"


async def verify_index_hd_clip(pg, rec_idx, target_t, expected_substr):
    await pg.evaluate(f"document.querySelectorAll('#recList > *')[{rec_idx}].click()")
    await pg.wait_for_timeout(350)
    # Seek into the HD close-up window by clicking the beat/measure closest to target_t or clicking progressRail
    await pg.evaluate(f"""(() => {{
        const rec = window.__PRACTICE_RECORDINGS__[{rec_idx}];
        const dur = rec?.timeline?.duration || 60;
        const rail = document.getElementById('progressRail');
        const rect = rail.getBoundingClientRect();
        const x = rect.left + Math.max(0.01, Math.min(0.99, {target_t} / dur)) * rect.width;
        const y = rect.top + rect.height * 0.5;
        rail.dispatchEvent(new PointerEvent('pointerdown', {{ bubbles: true, clientX: x, clientY: y, pointerId: 1 }}));
        window.dispatchEvent(new PointerEvent('pointerup', {{ bubbles: true, clientX: x, clientY: y, pointerId: 1 }}));
    }})()""")
    ok_state = None
    for _ in range(40):
        ok_state = await pg.evaluate("""(() => {
            const hd = document.getElementById('hdPlayer');
            const v = document.getElementById('videoPlayer');
            return {
                hdSrc: hd ? hd.currentSrc || hd.src || '' : '',
                hdReady: hd ? hd.readyState : 0,
                hdW: hd ? hd.videoWidth : 0,
                hdH: hd ? hd.videoHeight : 0,
                vReady: v ? v.readyState : 0,
                vt: v ? v.currentTime : -1,
            };
        })()""")
        if ok_state["hdW"] == 960 and ok_state["hdReady"] >= 2 and expected_substr in ok_state["hdSrc"]:
            break
        await pg.wait_for_timeout(150)
    assert expected_substr in ok_state["hdSrc"], f"rec={rec_idx} expected {expected_substr} in {ok_state}"
    assert "v=5" in ok_state["hdSrc"], f"rec={rec_idx} expected v=5 cache-buster in {ok_state}"
    assert "_ai.mp4" not in ok_state["hdSrc"], f"rec={rec_idx} unexpected _ai.mp4: {ok_state}"
    assert ok_state["hdW"] == 960 and ok_state["hdH"] == 540 and ok_state["hdReady"] >= 2, f"rec={rec_idx} HD failed decode: {ok_state}"
    return ok_state


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8776"],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    seen_urls = []

    def track_resp(r):
        seen_urls.append((r.status, r.url))
        if r.status >= 400:
            errors.append(f"HTTP {r.status}: {r.url}")
        if "_ai.mp4" in r.url or "_ai.json" in r.url:
            errors.append(f"UNEXPECTED AI ASSET REQUESTED: {r.url}")

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])

            # 1) DESKTOP 1280x860: index.html checks across all 5 video recordings & hand highlight modes
            ctx = await browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
            pg = await ctx.new_page()
            pg.on("console", lambda m: errors.append(f"INDEX CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"INDEX PAGEERROR: {e}"))
            pg.on("response", track_resp)

            await pg.goto("http://127.0.0.1:8776/index.html")
            for _ in range(30):
                if await pg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await pg.wait_for_timeout(150)

            assert await pg.locator("#btnAiToggle").count() == 0, "#btnAiToggle still exists in DOM!"
            assert await pg.locator("#popAiHandToggle").count() == 0, "#popAiHandToggle still exists in DOM!"

            rec_check = await pg.evaluate("""(() => {
                const recs = window.__PRACTICE_RECORDINGS__ || [];
                const badAi = [];
                const badSharp = [];
                recs.forEach((r, ri) => (r.hdClips || []).forEach((c, ci) => {
                    for (const k of ['aiSrc', 'aiHand', 'aiFullNeck', 'aiCanonPose', 'aiT0']) {
                        if (k in c) badAi.push(`${ri}:${ci}:${k}`);
                    }
                    if (c.mildSharpened !== true || !String(c.src).includes('v=5')) {
                        badSharp.push(`${ri}:${ci}:${c.src}:${c.mildSharpened}`);
                    }
                }));
                return { nRecs: recs.length, badAi, badSharp };
            })()""")
            print("[recordings.js schema check]", rec_check)
            assert rec_check["badAi"] == [], f"AI keys still present: {rec_check['badAi']}"
            assert rec_check["badSharp"] == [], f"Missing mildSharpened/?v=5: {rec_check['badSharp']}"

            # Test all 5 video recordings HD close-up loading
            targets = [
                (0, 14.0, "tom_hd_w1.mp4"),
                (1, 62.0, "margaret1_hd_w1.mp4"),
                (2, 58.0, "margaret2_hd_w1.mp4"),
                (3, 38.0, "margaret_reels_hd_w1a.mp4"),
                (4, 108.0, "margaret_jigs_hd_w1.mp4"),
            ]
            for ri, t_seek, substr in targets:
                st = await verify_index_hd_clip(pg, ri, t_seek, substr)
                print(f"[HD decode rec={ri}]", st)

            # Test Clean Board and Studio Black on tom1 (rec=0) and sk1 (rec=1)
            for ri, t_seek, substr, hand_tag in [
                (0, 14.0, "tom_hd_w1.mp4", "tom1.json"),
                (1, 62.0, "margaret1_hd_w1.mp4", "sk1.json"),
            ]:
                await verify_index_hd_clip(pg, ri, t_seek, substr)
                for hmode in ("board", "studio"):
                    await pg.locator("#btnViewPop").click()
                    await pg.locator(f'[data-hand="{hmode}"]').click()
                    for _ in range(30):
                        if any(hand_tag in u and st == 200 for st, u in seen_urls):
                            break
                        await pg.wait_for_timeout(120)
                    await pg.wait_for_timeout(150)
                    await pg.keyboard.press("Escape")
                    await pg.evaluate("document.getElementById('popView')?.classList.add('hidden')")
                    assert any(hand_tag in u and st == 200 for st, u in seen_urls), f"Expected 200 for {hand_tag} in {hmode}"
                # Reset hand highlight off cleanly
                await pg.locator("#btnViewPop").click()
                await pg.locator('[data-hand="off"]').click()
                await pg.evaluate("document.getElementById('popView')?.classList.add('hidden')")

            # Desktop screenshot on Skinner sk1 M25 (in HD close-up window)
            await verify_index_hd_clip(pg, 1, 59.5, "margaret1_hd_w1.mp4")
            await pg.wait_for_timeout(300)
            out_idx_desk = os.path.join(ART, "real_sharp_everywhere_index_desktop.png")
            await pg.screenshot(path=out_idx_desk)
            print("Saved", out_idx_desk)
            await ctx.close()

            # 2) MOBILE 390x844 on Tom M6 HD close-up
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOB CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOB PAGEERROR: {e}"))
            mpg.on("response", track_resp)
            await mpg.goto("http://127.0.0.1:8776/index.html")
            for _ in range(30):
                if await mpg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await mpg.wait_for_timeout(150)
            mob_ov = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            assert mob_ov <= 1, f"Mobile horizontal overflow: {mob_ov}"
            await verify_index_hd_clip(mpg, 0, 12.0, "tom_hd_w1.mp4")
            await mpg.wait_for_timeout(300)
            out_idx_mob = os.path.join(ART, "real_sharp_everywhere_index_mobile.png")
            await mpg.screenshot(path=out_idx_mob)
            print("Saved", out_idx_mob)
            await mctx.close()

            # 3) GOLDEN REVIEW: golden.html (1280x860)
            gctx = await browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
            gpg = await gctx.new_page()
            gpg.on("console", lambda m: errors.append(f"GOLDEN CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            gpg.on("pageerror", lambda e: errors.append(f"GOLDEN PAGEERROR: {e}"))
            gpg.on("response", track_resp)
            await gpg.goto("http://127.0.0.1:8776/golden.html")
            for _ in range(40):
                ready = await gpg.evaluate("!document.getElementById('cardBox').classList.contains('hidden')")
                if ready:
                    break
                await gpg.wait_for_timeout(150)
            assert await gpg.locator(".img-btn").count() == 0, ".img-btn still exists in golden.html!"

            # Wait for extra frames JSON to finish loading so frame stepper enables
            for _ in range(40):
                disabled = await gpg.evaluate("document.querySelector('[data-foff=\"-1\"]').disabled")
                if not disabled:
                    break
                await gpg.wait_for_timeout(150)

            g_info0 = await gpg.evaluate("""(() => {
                const imgs = Array.from(document.querySelectorAll('#imgGrid img'));
                return {
                    count: imgs.length,
                    w0: imgs[0]?.naturalWidth || 0,
                    h0: imgs[0]?.naturalHeight || 0,
                    badge: document.querySelector('#cardBox .pill')?.textContent || '',
                };
            })()""")
            print("[Golden initial]", g_info0)
            assert g_info0["count"] == 1 and g_info0["w0"] > 0, f"Bad golden image: {g_info0}"

            await gpg.locator('[data-foff="-1"]').click()
            await gpg.wait_for_timeout(120)
            g_m1 = await gpg.evaluate("""(() => ({
                cap: document.querySelector('#imgGrid .img-cap')?.textContent || '',
                w: document.querySelector('#imgGrid img')?.naturalWidth || 0,
            }))()""")
            assert "Real + Mild Sharp" in g_m1["cap"] and "-1f" in g_m1["cap"] and g_m1["w"] > 0, f"Bad -1f state: {g_m1}"

            await gpg.locator('[data-foff="1"]').click()
            await gpg.wait_for_timeout(120)
            g_p1 = await gpg.evaluate("""(() => ({
                cap: document.querySelector('#imgGrid .img-cap')?.textContent || '',
                w: document.querySelector('#imgGrid img')?.naturalWidth || 0,
            }))()""")
            assert "Real + Mild Sharp" in g_p1["cap"] and "+1f" in g_p1["cap"] and g_p1["w"] > 0, f"Bad +1f state: {g_p1}"

            await gpg.locator('[data-foff="0"]').click()
            await gpg.wait_for_timeout(150)
            out_g = os.path.join(ART, "real_sharp_everywhere_golden.png")
            await gpg.screenshot(path=out_g)
            print("Saved", out_g)
            await gctx.close()
            await browser.close()
    finally:
        srv.terminate()
        srv.wait()

    print("TOTAL ERRORS:", len(errors))
    for e in errors:
        print("  ERR:", e)
    assert not errors, f"Playwright found {len(errors)} errors"
    assert any("golden_review.json?v=4" in u and st == 200 for st, u in seen_urls), "Missing golden_review.json?v=4"
    assert any("golden_frames_sk1.json?v=2" in u and st == 200 for st, u in seen_urls), "Missing golden_frames_sk1.json?v=2"
    print("ALL REAL+SHARP EVERYWHERE PLAYWRIGHT CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
