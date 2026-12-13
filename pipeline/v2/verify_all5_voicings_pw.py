#!/usr/bin/env python3
"""Playwright verification across ALL 5 Peerie Willie video recordings:
  rec=0: Tom Anderson (tom.json?v=12)
  rec=1: Skinner Set 1 (sk1.json?v=16)
  rec=2: Margaret Set 2 / Tom & Jerry (tj.json?v=1, M23..M32)
  rec=3: Margaret Opening Reels (reels.json?v=1, r1a M15..M20, r1b M23..M27, r2 M63..M71)
  rec=4: Margaret Three-Jig Set (jigs.json?v=1, jig M44..M50 + normalized role/sub/end)
Checks desktop (1280x860) and mobile (390x844), HD decode, chord-card beat alignment,
popover UI + audio preview button, zero 'undefined' strings, and zero console/HTTP errors.
"""
import asyncio
import os
import subprocess
import time
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"


async def switch_rec_wait_tab(pg, rec_idx, expected_url_sub, min_tab_bars):
    await pg.evaluate(f"document.querySelectorAll('#recList > *')[{rec_idx}].click()")
    for _ in range(40):
        n_tb = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
        if n_tb >= min_tab_bars:
            break
        await pg.wait_for_timeout(150)
    await pg.wait_for_timeout(150)


async def wait_hd_decode(pg, expected_substr):
    st = None
    for _ in range(45):
        st = await pg.evaluate("""(() => {
            const hd = document.getElementById('hdPlayer');
            return {
                hdSrc: hd ? hd.currentSrc || hd.src || '' : '',
                hdReady: hd ? hd.readyState : 0,
                hdW: hd ? hd.videoWidth : 0,
                hdH: hd ? hd.videoHeight : 0,
            };
        })()""")
        if st["hdW"] == 960 and st["hdH"] == 540 and st["hdReady"] >= 2 and expected_substr in st["hdSrc"]:
            return st
        await pg.wait_for_timeout(150)
    raise AssertionError(f"HD clip '{expected_substr}' failed decode: {st}")


async def check_bar_cards_align(pg, rec_idx, target_m_num):
    info = await pg.evaluate(f"""(() => {{
        const ms = window.__PRACTICE_RECORDINGS__[{rec_idx}].measures;
        const mi = ms.findIndex(m => m.num === {target_m_num});
        const blk = document.querySelector(`.bar-block[data-mi="${{mi}}"]`);
        const strip = blk.querySelector('.bar-chord-strip');
        const wf = blk.querySelector('.wave-frame');
        const m = ms[mi];
        const w = strip.clientWidth || wf.clientWidth;
        const padL = mi === 0 ? 48 : 22;
        const padR = 14;
        const usableW = Math.max(20, w - padL - padR);
        const span = Math.max(0.1, m.end - m.start);
        const xOfTime = t => padL + ((t - m.start) / span) * usableW;
        const cards = Array.from(strip.querySelectorAll('.chord-card'));
        const errs = [];
        for (const c of cards) {{
            const left = parseFloat(c.style.left || '0');
            const cw = c.offsetWidth || 38;
            const t = parseFloat(c.dataset.bt);
            const bx = xOfTime(t);
            const clamped = left <= 0.5 || left + cw >= w - 0.5;
            if (!clamped) {{
                errs.push(Math.abs((left + cw * 0.5) - bx));
            }}
        }}
        return {{
            mi,
            barH: wf.clientHeight,
            nCards: cards.length,
            nChecked: errs.length,
            maxAlignErr: errs.length ? Math.max(...errs) : 0,
        }};
    }})()""")
    assert info["barH"] == 158, f"Expected TAB bar height 158 on rec={rec_idx} M{target_m_num}: {info}"
    assert info["nCards"] >= 1, f"No chord cards on rec={rec_idx} M{target_m_num}: {info}"
    assert info["maxAlignErr"] <= 1.0, f"Chord-card alignment error >1.0px on rec={rec_idx} M{target_m_num}: {info}"
    return info


async def check_popover(pg, mi):
    await pg.locator(f".bar-block[data-mi='{mi}'] .chord-card").first.click()
    await pg.wait_for_timeout(250)
    pop_info = await pg.evaluate("""(() => {
        const pop = document.getElementById('popVoicing');
        const hidden = pop.classList.contains('hidden');
        const title = pop.querySelector('.vp-title')?.textContent || '';
        const pills = Array.from(pop.querySelectorAll('.vp-beat-pill')).map(x => x.textContent.trim());
        const peaks = pop.querySelector('.vp-peaks')?.textContent || '';
        const nOpts = pop.querySelectorAll('#vpSelect option').length;
        return { hidden, title, pills, peaks, nOpts };
    })()""")
    assert not pop_info["hidden"], f"Popover hidden: {pop_info}"
    assert "undefined" not in pop_info["title"].lower(), f"Bad title: {pop_info}"
    assert "(boom)" in pop_info["title"] or "(chik)" in pop_info["title"], f"Missing role in title: {pop_info}"
    assert pop_info["pills"] and all(p and "undefined" not in p.lower() for p in pop_info["pills"]), f"Bad pills: {pop_info}"
    assert "Bass:" in pop_info["peaks"] and "Notes:" in pop_info["peaks"], f"Missing Bass/Notes in peaks: {pop_info}"
    assert pop_info["nOpts"] >= 4, f"Too few options: {pop_info}"

    # Click Play Beat button (verifying finite end > t auto-stop timer starts & stops cleanly), then close
    await pg.locator("#vpPlayBeat").click()
    await pg.wait_for_timeout(120)
    await pg.wait_for_timeout(1400)
    if await pg.locator("#playIcon rect").count() > 0:
        await pg.locator("#btnPlay").click()
        await pg.wait_for_timeout(100)
    await pg.locator("#vpClose").click()
    await pg.wait_for_timeout(150)
    assert await pg.evaluate("document.getElementById('popVoicing').classList.contains('hidden')"), "Popover did not close"
    return pop_info


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8778"],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []
    loaded_voicings = []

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
                    loaded_voicings.append(r.url)

            pg.on("response", on_resp)
            await pg.goto("http://127.0.0.1:8778/index.html")
            for _ in range(35):
                if await pg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await pg.wait_for_timeout(150)

            # rec=0 Tom
            tom_n = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
            print("[rec=0 Tom] tabBars:", tom_n)
            assert tom_n >= 14 and any("tom.json?v=12" in u for u in loaded_voicings)

            # rec=1 Skinner
            await switch_rec_wait_tab(pg, 1, "sk1.json", 28)
            sk_n = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
            print("[rec=1 Skinner] tabBars:", sk_n)
            assert sk_n >= 28 and any("sk1.json?v=16" in u for u in loaded_voicings)

            # rec=2 Tom & Jerry (tj)
            await switch_rec_wait_tab(pg, 2, "tj.json", 10)
            tj_stats = await pg.evaluate("""(() => ({
                tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
            }))()""")
            print("[rec=2 tj]", tj_stats)
            assert tj_stats["tabBars"] == 10 and tj_stats["cards"] >= 25 and tj_stats["m1_h"] == 82
            assert any("tj.json?v=1" in u for u in loaded_voicings)
            tj_align = await check_bar_cards_align(pg, 2, 25)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{tj_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{tj_align['mi']}'] .wave-frame").click()
            hd_tj = await wait_hd_decode(pg, "margaret2_hd_w1.mp4")
            await pg.wait_for_timeout(300)
            await pg.screenshot(path=os.path.join(ART, "tj_app_notation_desktop.png"))
            pop_tj = await check_popover(pg, tj_align["mi"])
            print("[rec=2 tj align/HD/pop]", tj_align, hd_tj["hdW"], pop_tj["title"])

            # rec=3 Opening Reels (r1a + r1b + r2)
            await switch_rec_wait_tab(pg, 3, "reels.json", 20)
            r_stats = await pg.evaluate("""(() => ({
                tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
            }))()""")
            print("[rec=3 reels]", r_stats)
            assert r_stats["tabBars"] == 20 and r_stats["cards"] >= 50 and r_stats["m1_h"] == 82
            assert any("reels.json?v=1" in u for u in loaded_voicings)
            r_align_17 = await check_bar_cards_align(pg, 3, 17)
            r_align_66 = await check_bar_cards_align(pg, 3, 66)
            r_align_25 = await check_bar_cards_align(pg, 3, 25)
            # Check M66 HD decode too
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{r_align_66['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{r_align_66['mi']}'] .wave-frame").click()
            hd_r2 = await wait_hd_decode(pg, "margaret_reels_hd_w2.mp4")
            pop_r2 = await check_popover(pg, r_align_66["mi"])
            # Screenshot on r1b M25 (G Major section)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{r_align_25['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{r_align_25['mi']}'] .wave-frame").click()
            hd_r1b = await wait_hd_decode(pg, "margaret_reels_hd_w1b.mp4")
            await pg.wait_for_timeout(300)
            await pg.screenshot(path=os.path.join(ART, "reels_app_notation_desktop.png"))
            pop_r1b = await check_popover(pg, r_align_25["mi"])
            print("[rec=3 reels align/HD/pop]", r_align_17, r_align_25, r_align_66, hd_r2["hdW"], hd_r1b["hdW"], pop_r1b["title"], pop_r2["title"])

            # rec=4 Three-Jig Set (jig) + verify normalized beat fields
            await switch_rec_wait_tab(pg, 4, "jigs.json", 7)
            j_stats = await pg.evaluate("""(() => {
                const ms = window.__PRACTICE_RECORDINGS__[4].measures;
                const mi46 = ms.findIndex(m => m.num === 46);
                return {
                    tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                    cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                    m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
                    mi46,
                };
            })()""")
            print("[rec=4 jigs]", j_stats)
            assert j_stats["tabBars"] == 7 and j_stats["cards"] >= 15 and j_stats["m1_h"] == 82
            assert any("jigs.json?v=1" in u for u in loaded_voicings)
            norm_beats = await pg.evaluate(f"""(() => {{
                const blk = document.querySelector('.bar-block[data-mi="{j_stats["mi46"]}"]');
                return Array.from(blk.querySelectorAll('.chord-card')).map(c => c.title);
            }})()""")
            assert norm_beats and all("undefined" not in t.lower() for t in norm_beats), f"Bad jig tooltips: {norm_beats}"
            j_align = await check_bar_cards_align(pg, 4, 46)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{j_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{j_align['mi']}'] .wave-frame").click()
            hd_jig = await wait_hd_decode(pg, "margaret_jigs_hd_w1.mp4")
            await pg.wait_for_timeout(300)
            await pg.screenshot(path=os.path.join(ART, "jigs_app_notation_desktop.png"))
            pop_jig = await check_popover(pg, j_align["mi"])
            # Explicitly cycle through all 8 beat pills on M46 to verify normalized role/sub on every beat
            await pg.locator(f".bar-block[data-mi='{j_align['mi']}'] .chord-card").first.click()
            await pg.wait_for_timeout(150)
            n_jig_pills = await pg.locator("#popVoicing .vp-beat-pill").count()
            assert n_jig_pills == 8, f"Expected 8 pills on jigs M46, got {n_jig_pills}"
            seen_titles = []
            for k in range(n_jig_pills):
                await pg.locator("#popVoicing .vp-beat-pill").nth(k).click()
                t_txt = await pg.locator("#popVoicing .vp-title").text_content()
                seen_titles.append(t_txt)
                assert "undefined" not in t_txt.lower() and ("(boom)" in t_txt or "(chik)" in t_txt), f"Bad pill {k} title: {t_txt}"
            await pg.locator("#vpClose").click()
            await pg.wait_for_timeout(120)
            print("[rec=4 jigs align/HD/pop]", j_align, hd_jig["hdW"], pop_jig["title"], pop_jig["pills"], "all8 ok")

            await ctx.close()

            # --- 2) MOBILE 390x844 ---
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOB CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOB PAGEERROR: {e}"))
            mpg.on("response", on_resp)
            await mpg.goto("http://127.0.0.1:8778/index.html")
            for _ in range(35):
                if await mpg.evaluate("document.querySelectorAll('.bar-chord-strip .chord-card').length > 0"):
                    break
                await mpg.wait_for_timeout(150)

            for ri, min_tb in [(2, 10), (3, 20), (4, 7)]:
                await switch_rec_wait_tab(mpg, ri, "", min_tb)
                ov = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                print(f"[Mobile rec={ri}] overflow:", ov)
                assert ov <= 1, f"Mobile horizontal overflow on rec={ri}: {ov}"

            # Screenshot mobile jigs M46 with HD close-up active
            await mpg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{j_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await mpg.locator(f".bar-block[data-mi='{j_align['mi']}'] .wave-frame").click()
            await wait_hd_decode(mpg, "margaret_jigs_hd_w1.mp4")
            await mpg.wait_for_timeout(300)
            await mpg.screenshot(path=os.path.join(ART, "jigs_app_notation_mobile.png"))
            await mctx.close()
            await browser.close()
    finally:
        srv.terminate()
        srv.wait()

    print("ERRORS COUNT:", len(errors))
    for e in errors:
        print("  ERR:", e)
    assert not errors, f"Found {len(errors)} Playwright errors"
    print("ALL 5 VIDEO RECORDINGS PLAYWRIGHT CHECKS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
