"""Playwright verification for Tom (tom1 M4..M12 + tom2 M22..M27) and Skinner Set 1 (sk1 M24..M36 + sk2 M60..M75)."""
import os

import asyncio
import json
import subprocess
import time
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8774"],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    loaded_urls = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])

            # --- 1) DESKTOP 1280x860 ---
            ctx = await browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=2)
            pg = await ctx.new_page()
            pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))

            def on_resp(r):
                if r.status >= 400:
                    errors.append(f"HTTP {r.status}: {r.url}")
                if "/data/voicings/" in r.url and r.status == 200:
                    loaded_urls.append(r.url)

            pg.on("response", on_resp)
            await pg.goto("http://127.0.0.1:8774/index.html")
            for _ in range(30):
                if await pg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await pg.wait_for_timeout(150)

            # Verify Tom Anderson (rec=0) loads tom.json and renders TAB + chord cards on M5..M13 & M24..M28
            tom_stats = await pg.evaluate("""(() => {
                const cards = document.querySelectorAll('.bar-chord-strip .chord-card').length;
                const tabBars = document.querySelectorAll('.wave-frame.has-tab').length;
                const ms = window.__PRACTICE_RECORDINGS__[0].measures;
                const m1_h = document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0;
                const m5_mi = ms.findIndex(m => m.num === 5);
                const m13_mi = ms.findIndex(m => m.num === 13);
                const m24_mi = ms.findIndex(m => m.num === 24);
                const m5_h = document.querySelector(`.bar-block[data-mi="${m5_mi}"] .wave-frame.has-tab`)?.clientHeight || 0;
                const m13_h = document.querySelector(`.bar-block[data-mi="${m13_mi}"] .wave-frame.has-tab`)?.clientHeight || 0;
                const m24_h = document.querySelector(`.bar-block[data-mi="${m24_mi}"] .wave-frame.has-tab`)?.clientHeight || 0;
                const m13_start = ms[m13_mi]?.start;
                return { nBars: ms.length, cards, tabBars, m1_h, m5_mi, m5_h, m13_mi, m13_h, m13_start, m24_mi, m24_h };
            })()""")
            print("[Desktop rec=0 Tom]", tom_stats)
            assert any("tom.json" in u for u in loaded_urls), f"tom.json not fetched: {loaded_urls}"
            assert tom_stats["nBars"] == 28, f"Expected 28 Tom bars: {tom_stats}"
            assert abs(tom_stats["m13_start"] - 24.811) < 0.005, f"Expected M13 start 24.811s: {tom_stats}"
            assert tom_stats["cards"] >= 25, f"Too few Tom chord cards: {tom_stats}"
            assert tom_stats["tabBars"] >= 14, f"Expected >=14 TAB bars on Tom (tom1+tom2), got {tom_stats}"
            assert tom_stats["m1_h"] == 82, f"Expected M1 non-TAB height 82, got {tom_stats['m1_h']}"
            assert tom_stats["m5_h"] == 158 and tom_stats["m13_h"] == 158 and tom_stats["m24_h"] == 158, f"Expected height 158: {tom_stats}"

            # Scroll to M12..M13 on Tom, select M13 (24.811s), take screenshot
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{tom_stats['m13_mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{tom_stats['m13_mi']}'] .wave-frame").click()
            await pg.wait_for_timeout(600)
            tom_png = f"{ART}/tom_app_notation_desktop.png"
            await pg.screenshot(path=tom_png)
            print("Saved", tom_png)

            # Open popover on Tom M13 and verify dropdown + close
            await pg.locator(f".bar-block[data-mi='{tom_stats['m13_mi']}'] .chord-card").first.click()
            await pg.wait_for_timeout(300)
            assert await pg.evaluate("!document.getElementById('popVoicing').classList.contains('hidden')"), "Tom popover failed to open"
            n_tom_opts = await pg.evaluate("document.querySelectorAll('#vpSelect option').length")
            assert n_tom_opts >= 4, f"Expected >=4 Tom options, got {n_tom_opts}"
            await pg.locator("#vpClose").click()
            await pg.wait_for_timeout(150)

            # Switch to Skinner Set 1 (rec=1) and verify BOTH sk1 (M24..M36) AND sk2 (M60..M75)
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            for _ in range(30):
                n_tb = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
                if n_tb >= 25:
                    break
                await pg.wait_for_timeout(150)

            sk_stats = await pg.evaluate("""(() => {
                const cards = document.querySelectorAll('.bar-chord-strip .chord-card').length;
                const tabBars = document.querySelectorAll('.wave-frame.has-tab').length;
                const ms = window.__PRACTICE_RECORDINGS__[1].measures;
                const m26_mi = ms.findIndex(m => m.num === 26);
                const m62_mi = ms.findIndex(m => m.num === 62);
                const m68_mi = ms.findIndex(m => m.num === 68);
                return {
                    cards, tabBars,
                    m26_h: document.querySelector(`.bar-block[data-mi="${m26_mi}"] .wave-frame.has-tab`)?.clientHeight || 0,
                    m62_mi,
                    m62_h: document.querySelector(`.bar-block[data-mi="${m62_mi}"] .wave-frame.has-tab`)?.clientHeight || 0,
                    m68_mi,
                    m68_h: document.querySelector(`.bar-block[data-mi="${m68_mi}"] .wave-frame.has-tab`)?.clientHeight || 0,
                };
            })()""")
            print("[Desktop rec=1 Skinner sk1+sk2]", sk_stats)
            assert any("sk1.json" in u for u in loaded_urls), f"sk1.json not fetched: {loaded_urls}"
            assert sk_stats["tabBars"] >= 28, f"Expected >=28 TAB bars across sk1+sk2, got {sk_stats}"
            assert sk_stats["m26_h"] == 158 and sk_stats["m62_h"] == 158 and sk_stats["m68_h"] == 158, f"Bad bar heights: {sk_stats}"

            # Scroll to M66..M70 (modulation boundary A Major -> D Minor!) and screenshot
            m66_mi = await pg.evaluate("window.__PRACTICE_RECORDINGS__[1].measures.findIndex(m => m.num === 66)")
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m66_mi}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{sk_stats['m68_mi']}'] .wave-frame").click()
            await pg.wait_for_timeout(600)
            sk2_png = f"{ART}/sk2_app_notation_desktop.png"
            await pg.screenshot(path=sk2_png)
            print("Saved", sk2_png)

            await ctx.close()

            # --- 2) MOBILE 390x844 check on Tom M12..M13 ---
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOB CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOB PAGEERROR: {e}"))
            await mpg.goto("http://127.0.0.1:8774/index.html")
            for _ in range(30):
                if await mpg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await mpg.wait_for_timeout(150)
            mob_ov = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            print("[Mobile rec=0 Tom] horizontal overflow:", mob_ov)
            assert mob_ov <= 1, f"Mobile horizontal overflow: {mob_ov}"
            await mpg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{tom_stats['m13_mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await mpg.locator(f".bar-block[data-mi='{tom_stats['m13_mi']}'] .wave-frame").click()
            await mpg.wait_for_timeout(500)
            mob_png = f"{ART}/scratch/verify_tom_m13_mobile.png"
            await mpg.screenshot(path=mob_png)
            print("Saved", mob_png)
            await mctx.close()
            await browser.close()
    finally:
        srv.terminate()
        srv.wait()

    print("ERRORS COUNT:", len(errors))
    for e in errors:
        print("  ERR:", e)
    assert not errors, f"Found {len(errors)} errors"
    print("ALL PLAYWRIGHT ASSERTIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
