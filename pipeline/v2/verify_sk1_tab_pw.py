"""Playwright verification for repaired Bar 26 measures, full-sk1 Rhythm+TAB notation,
mini chord diagrams, dropdown proposal picker, interactive SVG fretboard editor, and localStorage persistence.
"""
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
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8772"],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    voicings_200 = []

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
                if "/data/voicings/sk1.json" in r.url and r.status == 200:
                    voicings_200.append(r.url)

            pg.on("response", on_resp)
            await pg.goto("http://127.0.0.1:8772/index.html")
            await pg.wait_for_timeout(1200)

            # Verify Tom Anderson (rec 0) has zero regressions (.wave-frame height == 82)
            tom_h = await pg.evaluate("document.querySelector('.wave-frame')?.clientHeight || 0")
            print("[Desktop rec=0 Tom] .wave-frame height:", tom_h)
            assert tom_h == 82, f"Expected Tom wave-frame height 82, got {tom_h}"

            # Switch to Skinner (rec 1)
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            for _ in range(30):
                n_cards = await pg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length")
                if n_cards > 0:
                    break
                await pg.wait_for_timeout(150)

            assert voicings_200, "Did not observe HTTP 200 for data/voicings/sk1.json"

            # Explicit Bar 26 & full-recording measure-duration assertions
            m_stats = await pg.evaluate("""(() => {
                const ms = window.__PRACTICE_RECORDINGS__[1].measures;
                const durs = ms.map(m => m.end - m.start);
                const beatGaps = ms.flatMap(m => (m.beats || []).map(b => b.end - b.t));
                const m26 = ms.find(m => m.num === 26);
                const m54 = ms.find(m => m.num === 54);
                return {
                    length: ms.length,
                    maxBarDur: Math.max(...durs),
                    maxBeatGap: Math.max(...beatGaps),
                    m26: m26 ? { start: m26.start, end: m26.end, dur: m26.end - m26.start, nbeats: (m26.beats || []).length } : null,
                    m54: m54 ? { start: m54.start, end: m54.end, dur: m54.end - m54.start, nbeats: (m54.beats || []).length } : null
                };
            })()""")
            print("[Desktop sk1 measures]", m_stats)
            assert m_stats["length"] == 84, f"Expected 84 measures, got {m_stats['length']}"
            assert m_stats["maxBarDur"] <= 2.70, f"maxBarDur {m_stats['maxBarDur']} > 2.70"
            assert m_stats["maxBeatGap"] <= 0.45, f"maxBeatGap {m_stats['maxBeatGap']} > 0.45"
            assert m_stats["m26"] and 2.1 <= m_stats["m26"]["dur"] <= 2.5 and m_stats["m26"]["nbeats"] == 8, f"Bad M26: {m_stats['m26']}"
            assert m_stats["m54"] and 1.8 <= m_stats["m54"]["dur"] <= 2.3 and m_stats["m54"]["nbeats"] == 8, f"Bad M54: {m_stats['m54']}"

            n_cards = await pg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length")
            n_tab_bars = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
            print(f"[Desktop rec=1 sk1] chord cards={n_cards}, has-tab bars={n_tab_bars}")
            assert n_cards > 20, f"Expected >20 chord cards across sk1, got {n_cards}"
            assert n_tab_bars >= 10, f"Expected >=10 bars with TAB in sk1, got {n_tab_bars}"

            # Jump to Bar 26 so Bar 26..29 are visible in desktop screenshot
            m26_mi = await pg.evaluate("window.__PRACTICE_RECORDINGS__[1].measures.findIndex(m => m.num === 26)")
            m29_mi = await pg.evaluate("window.__PRACTICE_RECORDINGS__[1].measures.findIndex(m => m.num === 29)")
            assert m26_mi >= 0 and m29_mi >= 0
            await pg.evaluate(f"""(() => {{
                const blk = document.querySelector('.bar-block[data-mi="{m26_mi}"]');
                blk.scrollIntoView({{ block: 'start' }});
            }})()""")
            await pg.locator(f'.bar-block[data-mi="{m26_mi}"] .wave-frame').click()
            await pg.wait_for_timeout(700)

            m26_h = await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m26_mi}\"] .wave-frame.has-tab')?.clientHeight || 0")
            desk_fit = await pg.evaluate(f"""(() => {{
                const sc = document.querySelector('.sheet-scroll');
                const gr = document.querySelector('.sheet-grid');
                const blk = document.querySelector('.bar-block[data-mi="{m26_mi}"]');
                const wf = blk.querySelector('.wave-frame');
                const scR = sc.getBoundingClientRect();
                const wfR = wf.getBoundingClientRect();
                return {{
                    gridW: gr.scrollWidth, scW: sc.clientWidth,
                    wfW: wf.clientWidth, wfLeft: wfR.left, wfRight: wfR.right,
                    scLeft: scR.left, scRight: scR.right
                }};
            }})()""")
            print(f"[Desktop M26] .wave-frame.has-tab height={m26_h}, fit={desk_fit}")
            assert m26_h == 158, f"Expected M26 wave-frame.has-tab height 158, got {m26_h}"
            assert desk_fit["wfLeft"] >= desk_fit["scLeft"] - 1 and desk_fit["wfRight"] <= desk_fit["scRight"] + 1, f"Desktop M26 clipped: {desk_fit}"
            assert desk_fit["gridW"] <= desk_fit["scW"] + 2, f"Desktop grid wider than scroll container: {desk_fit}"

            desktop_p = f"{ART}/sk1_app_notation_desktop.png"
            await pg.screenshot(path=desktop_p)
            print("Saved", desktop_p)

            # Open #popVoicing on Bar 29 (A -> D -> C#dim7 live there after Bar 26 fix)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m29_mi}\"]')?.scrollIntoView({{ block: 'center' }})")
            await pg.locator(f'.bar-block[data-mi="{m29_mi}"] .chord-card').first.click()
            await pg.wait_for_timeout(350)
            pop_open = await pg.evaluate("!document.getElementById('popVoicing').classList.contains('hidden')")
            assert pop_open, "#popVoicing did not open when clicking a chord-card!"

            # Click Beat 2 pill inside popover (must stay open!)
            await pg.locator('#popVoicing .vp-beat-pill:has-text("2")').first.click()
            await pg.wait_for_timeout(250)
            pop_still_open = await pg.evaluate("!document.getElementById('popVoicing').classList.contains('hidden')")
            assert pop_still_open, "#popVoicing auto-closed after clicking .vp-beat-pill!"
            n_opts = await pg.evaluate("document.querySelectorAll('#vpSelect option').length")
            print("[Popover M29 Beat 2] dropdown options count:", n_opts)
            assert n_opts >= 4, f"Expected >= 4 options in #vpSelect, got {n_opts}"

            # Change voicing via dropdown (#vpSelect) -> option index "1" (second proposal)
            await pg.select_option("#vpSelect", "1")
            await pg.wait_for_timeout(250)
            ls_raw = await pg.evaluate("localStorage.getItem('vs_voicing_edits_v1_margaret_robertson_set1')")
            ls_obj = json.loads(ls_raw or "{}")
            print("[After <select>] localStorage edits:", ls_obj)
            assert "29:2" in ls_obj, f"Missing 29:2 edit in localStorage: {ls_obj}"

            # Click first visible SVG fretboard cell on string 1 & click Save
            first_cell = pg.locator('#vpSvgWrap rect[data-s="1"]').first
            await first_cell.wait_for(state="visible", timeout=5000)
            await first_cell.click()
            await pg.wait_for_timeout(150)
            await pg.locator("#vpSaveBtn").click()
            await pg.wait_for_timeout(250)
            ls_after_svg = json.loads(await pg.evaluate("localStorage.getItem('vs_voicing_edits_v1_margaret_robertson_set1')"))
            assert ls_after_svg["29:2"].get("custom") is True, f"Expected custom SVG edit saved, got {ls_after_svg}"
            has_edited_cls = await pg.evaluate(f"document.querySelectorAll('.bar-block[data-mi=\"{m29_mi}\"] .chord-card.edited').length > 0")
            assert has_edited_cls, "Expected .chord-card.edited on M29 after saving!"

            pop_p = f"{ART}/sk1_app_notation_popover.png"
            await pg.screenshot(path=pop_p)
            print("Saved", pop_p)

            # Reset 29:2 cleanly and close popover
            await pg.locator("#vpResetBtn").click()
            await pg.wait_for_timeout(150)
            await pg.locator("#vpClose").click()
            await pg.wait_for_timeout(150)

            # Test TAB & Chords toggle OFF and back ON
            await pg.locator("#btnViewPop").click()
            await pg.wait_for_timeout(150)
            await pg.locator("#popTabToggle").click()
            await pg.wait_for_timeout(250)
            off_h = await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m26_mi}\"] .wave-frame')?.clientHeight || 0")
            assert off_h == 82, f"Expected height 82 when TAB toggled OFF, got {off_h}"
            await pg.locator("#popTabToggle").click()
            await pg.wait_for_timeout(250)
            on_h = await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m26_mi}\"] .wave-frame.has-tab')?.clientHeight || 0")
            assert on_h == 158, f"Expected height 158 when TAB toggled back ON, got {on_h}"
            await ctx.close()

            # --- 2) MOBILE 390x844 ---
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOB CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOB PAGEERROR: {e}"))
            await mpg.goto("http://127.0.0.1:8772/index.html")
            await mpg.wait_for_timeout(1000)
            await mpg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            for _ in range(30):
                if await mpg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await mpg.wait_for_timeout(150)
            await mpg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m26_mi}\"]')?.scrollIntoView({{ block: 'center' }})")
            await mpg.locator(f'.bar-block[data-mi="{m26_mi}"] .wave-frame').click()
            await mpg.wait_for_timeout(600)
            mob_ov = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            mob_h = await mpg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m26_mi}\"] .wave-frame.has-tab')?.clientHeight || 0")
            mob_fit = await mpg.evaluate(f"""(() => {{
                const sc = document.querySelector('.sheet-scroll');
                const gr = document.querySelector('.sheet-grid');
                const wf = document.querySelector('.bar-block[data-mi="{m26_mi}"] .wave-frame');
                const scR = sc.getBoundingClientRect();
                const wfR = wf.getBoundingClientRect();
                return {{
                    gridW: gr.scrollWidth, scW: sc.clientWidth,
                    wfW: wf.clientWidth, wfLeft: wfR.left, wfRight: wfR.right,
                    scLeft: scR.left, scRight: scR.right
                }};
            }})()""")
            print(f"[Mobile M26] horizontal overflow={mob_ov}px, has-tab height={mob_h}, fit={mob_fit}")
            assert mob_ov <= 1, f"Mobile horizontal overflow detected: {mob_ov}px"
            assert mob_h == 158, f"Expected mobile M26 height 158, got {mob_h}"
            assert mob_fit["wfLeft"] >= mob_fit["scLeft"] - 1 and mob_fit["wfRight"] <= mob_fit["scRight"] + 1, f"Mobile M26 clipped: {mob_fit}"
            assert mob_fit["gridW"] <= mob_fit["scW"] + 2, f"Mobile grid wider than scroll container: {mob_fit}"
            mob_p = f"{ART}/sk1_app_notation_mobile.png"
            await mpg.screenshot(path=mob_p)
            print("Saved", mob_p)
            await mctx.close()
            await browser.close()
    finally:
        srv.terminate()

    print("ERRORS COUNT:", len(errors))
    for e in errors:
        print("  ERR:", e)
    assert not errors, f"Playwright reported errors: {errors}"
    print("ALL PLAYWRIGHT ASSERTIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
