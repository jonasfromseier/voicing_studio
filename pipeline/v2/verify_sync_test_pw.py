"""Playwright verification for sync_test.html + media/sync_test/*.mp4 on Desktop and Mobile."""
import asyncio
import os
import subprocess
import time

from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"


async def wait_video_ready(pg):
    await pg.wait_for_function(
        """() => {
            const v = document.getElementById('syncVideo');
            return v && v.readyState >= 1 && v.videoWidth > 0 && Number.isFinite(v.duration) && v.duration > 6.5;
        }""",
        timeout=15000,
    )
    return await pg.evaluate(
        """() => {
            const v = document.getElementById('syncVideo');
            const doc = document.documentElement;
            return {
                videoWidth: v.videoWidth,
                videoHeight: v.videoHeight,
                duration: v.duration,
                currentSrc: v.currentSrc,
                playbackRate: v.playbackRate,
                scrollWidth: doc.scrollWidth,
                clientWidth: doc.clientWidth,
            };
        }"""
    )


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/v2/serve_voicing_studio.py", "8777"],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])

            # --- 1) DESKTOP 1280x860 ---
            ctx = await browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
            pg = await ctx.new_page()
            pg.on("console", lambda m: errors.append(f"DESKTOP CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"DESKTOP PAGEERROR: {e}"))
            pg.on("response", lambda r: errors.append(f"DESKTOP HTTP {r.status}: {r.url}") if r.status >= 400 else None)

            await pg.goto("http://127.0.0.1:8777/sync_test.html", wait_until="networkidle")
            meta0 = await wait_video_ready(pg)
            print("[Desktop init]", meta0)
            assert meta0["videoWidth"] == 626 and meta0["videoHeight"] == 480, meta0
            assert meta0["duration"] > 6.5, meta0
            assert meta0["scrollWidth"] <= meta0["clientWidth"], meta0

            # Switch offsets 0 -> -320 -> -360
            await pg.click('.off-btn[data-ms="-320"]')
            meta_m320 = await wait_video_ready(pg)
            assert meta_m320["currentSrc"].endswith("/end_m320.mp4"), meta_m320
            assert "−320 ms" in await pg.inner_text("#badgeOffset")

            await pg.click('.off-btn[data-ms="-360"]')
            meta_m360 = await wait_video_ready(pg)
            assert meta_m360["currentSrc"].endswith("/end_m360.mp4"), meta_m360
            assert "−360 ms" in await pg.inner_text("#badgeOffset")

            # Speed 50% and Loop Final Hits on Clip 1
            await pg.click('.spd-btn[data-spd="50"]')
            await pg.click("#btnLoopFinal")
            await pg.wait_for_timeout(150)
            vstate = await pg.evaluate("(() => { const v = document.getElementById('syncVideo'); return {rate: v.playbackRate, t: v.currentTime}; })()")
            print("[Desktop Clip1 50% + LoopFinal]", vstate)
            assert abs(vstate["rate"] - 0.5) < 0.01, vstate
            assert 3.4 <= vstate["t"] <= 7.1, vstate

            # Blind Test toggle on -> check no "ms" in 6 offset buttons -> Reveal
            await pg.click("#btnBlind")
            blind_texts = await pg.evaluate("Array.from(document.querySelectorAll('#offsetGrid .off-btn')).map(b => b.innerText)")
            print("[Desktop Blind buttons]", blind_texts)
            assert len(blind_texts) == 6
            assert all("ms" not in t.lower() for t in blind_texts), f"Leaked ms in blind mode: {blind_texts}"
            assert "ms" not in (await pg.inner_text("#badgeOffset")).lower()

            await pg.click("#btnReveal")
            rev_texts = await pg.evaluate("Array.from(document.querySelectorAll('#offsetGrid .off-btn')).map(b => b.innerText)")
            assert any("ms" in t.lower() for t in rev_texts)

            # Switch to Clip 2 -> verify duration and src -> back to Clip 1 at -320 ms for screenshot
            await pg.click("#tabClipSk1")
            meta_sk1 = await wait_video_ready(pg)
            print("[Desktop Clip2]", meta_sk1)
            assert meta_sk1["currentSrc"].endswith("/sk1_m360.mp4"), meta_sk1
            assert meta_sk1["duration"] > 7.5, meta_sk1
            assert meta_sk1["scrollWidth"] <= meta_sk1["clientWidth"], meta_sk1

            # Reset to clean Clip 1 @ -320ms, 100%, t=4.48s (downstroke frame) for nice Desktop screenshot
            await pg.click("#tabClipEnd")
            await wait_video_ready(pg)
            await pg.click('.off-btn[data-ms="-320"]')
            await wait_video_ready(pg)
            await pg.click('.spd-btn[data-spd="100"]')
            await pg.evaluate("(() => { const v = document.getElementById('syncVideo'); v.currentTime = 4.48; })()")
            await pg.wait_for_function("() => document.getElementById('syncVideo').readyState >= 2", timeout=10000)
            await pg.wait_for_timeout(150)
            await pg.screenshot(path=os.path.join(ART, "sync_test_desktop.png"), full_page=True)
            await ctx.close()

            # --- 2) MOBILE 390x844 ---
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOBILE CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOBILE PAGEERROR: {e}"))
            mpg.on("response", lambda r: errors.append(f"MOBILE HTTP {r.status}: {r.url}") if r.status >= 400 else None)

            await mpg.goto("http://127.0.0.1:8777/sync_test.html", wait_until="networkidle")
            mmeta = await wait_video_ready(mpg)
            print("[Mobile init]", mmeta)
            assert mmeta["videoWidth"] == 626 and mmeta["videoHeight"] == 480, mmeta
            assert mmeta["scrollWidth"] <= mmeta["clientWidth"], f"Mobile horizontal overflow: {mmeta}"

            await mpg.click('.off-btn[data-ms="-320"]')
            await wait_video_ready(mpg)
            await mpg.evaluate("(() => { const v = document.getElementById('syncVideo'); v.currentTime = 4.48; })()")
            await mpg.wait_for_function("() => document.getElementById('syncVideo').readyState >= 2", timeout=10000)
            await mpg.wait_for_timeout(150)
            await mpg.screenshot(path=os.path.join(ART, "sync_test_mobile.png"), full_page=True)
            await mctx.close()

            await browser.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    assert not errors, "Playwright errors:\n" + "\n".join(errors)
    print("ALL SYNC_TEST PLAYWRIGHT VERIFICATION CHECKS PASSED (0 errors, 0 overflow)!")


if __name__ == "__main__":
    asyncio.run(main())
