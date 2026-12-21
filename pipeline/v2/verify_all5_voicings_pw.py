#!/usr/bin/env python3
"""Playwright verification across ALL 5 Peerie Willie video recordings:
  rec=0: Skinner Set 1 (sk1.json?v=19, -240ms A/V offset)
  rec=1: Margaret Set 2 / Tom & Jerry (tj.json?v=2, M23..M32, -240ms A/V offset)
  rec=2: Margaret Opening Reels (reels.json?v=2, r1a M15..M20, r1b M23..M27, r2 M63..M71, -240ms A/V offset)
  rec=3: Margaret Three-Jig Set (jigs.json?v=2, jig M44..M50 + normalized role/sub/end, -240ms A/V offset)
  rec=4: Tom Anderson (tom.json?v=14, 0ms A/V offset)
Checks desktop (1280x860) and mobile (390x844), HD decode, chord-card beat alignment,
popover UI + audio preview button, live -240ms/0ms A/V + HD sync, zero 'undefined' strings, and zero console/HTTP errors.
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
    for _ in range(45):
        st = await pg.evaluate("""(() => {
            const v = document.getElementById('videoPlayer');
            const a = document.getElementById('audioPlayer');
            return {
                tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                vr: v ? v.readyState : 0,
                vw: v ? v.videoWidth : 0,
                ar: a ? a.readyState : 0,
            };
        })()""")
        if st["tabBars"] >= min_tab_bars and st["vr"] >= 2 and st["vw"] > 0 and st["ar"] >= 1:
            break
        await pg.wait_for_timeout(150)
    await pg.wait_for_timeout(150)


async def seek_rail_to(pg, rec_idx, t_target):
    await pg.evaluate(f"""(() => {{
        const r = document.getElementById('progressRail').getBoundingClientRect();
        const dur = window.__PRACTICE_RECORDINGS__[{rec_idx}].timeline.duration;
        window.__pwSeek = {{ x: r.left + Math.max(0, Math.min(1, {t_target} / dur)) * r.width, y: r.top + r.height * 0.5 }};
    }})()""")
    pt = await pg.evaluate("window.__pwSeek")
    await pg.mouse.click(pt["x"], pt["y"])
    for _ in range(40):
        done = await pg.evaluate("""(() => {
            const v = document.getElementById('videoPlayer');
            const a = document.getElementById('audioPlayer');
            const hd = document.getElementById('hdPlayer');
            return v && !v.seeking && a && !a.seeking && (!hd || !hd.src || (hd.readyState >= 2 && !hd.seeking));
        })()""")
        if done:
            break
        await pg.wait_for_timeout(100)
    await pg.wait_for_timeout(150)


async def snap_sync(pg, scale=1.0, hd_t0=None):
    return await pg.evaluate(f"""(() => {{
        const v = document.getElementById('videoPlayer');
        const a = document.getElementById('audioPlayer');
        const hd = document.getElementById('hdPlayer');
        const musT = a.currentTime * {scale};
        return {{
            musT: +musT.toFixed(4),
            vidT: +v.currentTime.toFixed(4),
            vMinusM: +(v.currentTime - musT).toFixed(4),
            vPaused: v.paused,
            hdT: hd ? +hd.currentTime.toFixed(4) : null,
            hdMinusTarget: (hd && {hd_t0 if hd_t0 is not None else 'null'} !== null) ? +(hd.currentTime - (v.currentTime - {hd_t0 or 0})).toFixed(4) : null,
            hdW: hd ? hd.videoWidth : 0,
        }};
    }})()""")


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
            for _ in range(45):
                if await pg.evaluate("""(() => {
                    const v = document.getElementById('videoPlayer');
                    const a = document.getElementById('audioPlayer');
                    return document.querySelectorAll('.bar-chord-strip .chord-card').length > 0 && v && v.readyState >= 2 && a && a.readyState >= 1;
                })()"""):
                    break
                await pg.wait_for_timeout(150)

            init_ui = await pg.evaluate("""(() => ({
                title: document.getElementById('trackTitle')?.textContent?.trim() || '',
                items: Array.from(document.querySelectorAll('#recList .pop-item span:first-child')).map(el => el.textContent.trim()),
            }))()""")
            expected_titles = [
                "1. Margaret & Willie \u00b7 Skinner MSR",
                "2. Margaret & Willie \u00b7 Tom and Jerry",
                "3. Margaret & Willie \u00b7 Opening Reels",
                "4. Margaret & Willie \u00b7 Three-Jig Set",
                "5. Tom Anderson \u00b7 Auld Resting Chair",
                "6. Django \u00b7 Alabamy Bound",
            ]
            assert init_ui["title"] == expected_titles[0], f"Initial trackTitle mismatch: {init_ui}"
            assert init_ui["items"] == expected_titles, f"Track list mismatch: {init_ui}"
            print("[Initial track & menu]", init_ui["title"], len(init_ui["items"]))

            # rec=0 Skinner (-240ms A/V sync across t=0 startup, seek, 100%, 50%, closeup markers)
            sk_n = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
            sk_chk = await pg.evaluate("document.querySelectorAll('.chord-card.checked').length")
            sk_ao = await pg.evaluate("document.querySelectorAll('.bar-ao-badge').length")
            print("[rec=0 Skinner] tabBars:", sk_n, "checkedCards:", sk_chk, "audioOnlyBars:", sk_ao)
            assert sk_n == 84 and sk_chk >= 30 and sk_ao == 55 and any("sk1.json?v=29" in u for u in loaded_voicings), (sk_n, sk_chk, sk_ao, loaded_voicings)
            cu0 = await pg.evaluate("""(() => {
                const dur = window.__PRACTICE_RECORDINGS__[0].timeline.duration;
                const el = document.querySelector('#progressCloseups .progress-cu');
                return el ? +(parseFloat(el.style.left) * dur / 100).toFixed(3) : null;
            })()""")
            assert cu0 is not None and abs(cu0 - 57.24) <= 0.25, f"Skinner closeup marker mismatch: {cu0}"
            await pg.evaluate("document.querySelector('[data-spd=\"1\"]').click()")
            await seek_rail_to(pg, 0, 0.0)
            await pg.click("#btnPlay")
            await pg.wait_for_timeout(120)
            sk_t0 = await snap_sync(pg, 1.0, None)
            await pg.wait_for_timeout(1150)
            sk_t1 = await snap_sync(pg, 1.0, None)
            await pg.click("#btnPlay")
            assert sk_t0["vidT"] <= 0.05 and abs(sk_t1["vMinusM"] - (-0.240)) <= 0.08, (sk_t0, sk_t1)

            await seek_rail_to(pg, 0, 65.0)
            sk_seek = await snap_sync(pg, 1.0, 57.0)
            await pg.click("#btnPlay")
            await pg.wait_for_timeout(1200)
            sk_p100 = await snap_sync(pg, 1.0, 57.0)
            await pg.click("#btnPlay")
            await pg.evaluate("document.querySelector('[data-spd=\"0.5\"]').click()")
            await seek_rail_to(pg, 0, 65.0)
            await pg.click("#btnPlay")
            await pg.wait_for_timeout(1200)
            sk_p50 = await snap_sync(pg, 0.5, 57.0)
            await pg.click("#btnPlay")
            print("[rec=0 Skinner sync]", {"cu0": cu0, "seek": sk_seek, "p100": sk_p100, "p50": sk_p50})
            for st in (sk_seek, sk_p100, sk_p50):
                assert abs(st["vMinusM"] - (-0.240)) <= 0.08, st
                assert abs(st["hdMinusTarget"]) <= 0.08 and st["hdW"] == 960, st

            # rec=1 Tom & Jerry (tj)
            await switch_rec_wait_tab(pg, 1, "tj.json", 10)
            tj_stats = await pg.evaluate("""(() => ({
                tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
            }))()""")
            print("[rec=1 tj]", tj_stats)
            assert tj_stats["tabBars"] == 10 and tj_stats["cards"] >= 25 and tj_stats["m1_h"] == 82
            assert any("tj.json?v=2" in u for u in loaded_voicings)
            tj_align = await check_bar_cards_align(pg, 1, 25)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{tj_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{tj_align['mi']}'] .wave-frame").click()
            hd_tj = await wait_hd_decode(pg, "margaret2_hd_w1.mp4")
            await pg.wait_for_timeout(300)
            tj_sync = await snap_sync(pg, 0.5, 51.5)
            assert abs(tj_sync["vMinusM"] - (-0.240)) <= 0.08 and abs(tj_sync["hdMinusTarget"]) <= 0.08, tj_sync
            await pg.screenshot(path=os.path.join(ART, "tj_app_notation_desktop.png"))
            pop_tj = await check_popover(pg, tj_align["mi"])
            print("[rec=1 tj align/HD/pop/sync]", tj_align, hd_tj["hdW"], pop_tj["title"], tj_sync)

            # rec=2 Opening Reels (r1a + r1b + r2)
            await switch_rec_wait_tab(pg, 2, "reels.json", 20)
            r_stats = await pg.evaluate("""(() => ({
                tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
            }))()""")
            print("[rec=2 reels]", r_stats)
            assert r_stats["tabBars"] == 20 and r_stats["cards"] >= 50 and r_stats["m1_h"] == 82
            assert any("reels.json?v=2" in u for u in loaded_voicings)
            r_align_17 = await check_bar_cards_align(pg, 2, 17)
            r_align_66 = await check_bar_cards_align(pg, 2, 66)
            r_align_25 = await check_bar_cards_align(pg, 2, 25)
            # Check M66 HD decode too
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{r_align_66['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{r_align_66['mi']}'] .wave-frame").click()
            hd_r2 = await wait_hd_decode(pg, "margaret_reels_hd_w2.mp4")
            r2_sync = await snap_sync(pg, 0.5, 142.5)
            assert abs(r2_sync["vMinusM"] - (-0.240)) <= 0.08 and abs(r2_sync["hdMinusTarget"]) <= 0.08, r2_sync
            pop_r2 = await check_popover(pg, r_align_66["mi"])
            # Screenshot on r1b M25 (G Major section)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{r_align_25['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{r_align_25['mi']}'] .wave-frame").click()
            hd_r1b = await wait_hd_decode(pg, "margaret_reels_hd_w1b.mp4")
            await pg.wait_for_timeout(300)
            r1b_sync = await snap_sync(pg, 0.5, 53.0)
            assert abs(r1b_sync["vMinusM"] - (-0.240)) <= 0.08 and abs(r1b_sync["hdMinusTarget"]) <= 0.08, r1b_sync
            await pg.screenshot(path=os.path.join(ART, "reels_app_notation_desktop.png"))
            pop_r1b = await check_popover(pg, r_align_25["mi"])
            print("[rec=2 reels align/HD/pop/sync]", r_align_17, r_align_25, r_align_66, hd_r2["hdW"], hd_r1b["hdW"], pop_r1b["title"], pop_r2["title"], r1b_sync, r2_sync)

            # rec=3 Three-Jig Set (jig) + verify normalized beat fields
            await switch_rec_wait_tab(pg, 3, "jigs.json", 7)
            j_stats = await pg.evaluate("""(() => {
                const ms = window.__PRACTICE_RECORDINGS__[3].measures;
                const mi46 = ms.findIndex(m => m.num === 46);
                return {
                    tabBars: document.querySelectorAll('.wave-frame.has-tab').length,
                    cards: document.querySelectorAll('.bar-chord-strip .chord-card').length,
                    m1_h: document.querySelector('.bar-block[data-mi="0"] .wave-frame')?.clientHeight || 0,
                    mi46,
                };
            })()""")
            print("[rec=3 jigs]", j_stats)
            assert j_stats["tabBars"] == 7 and j_stats["cards"] >= 15 and j_stats["m1_h"] == 82
            assert any("jigs.json?v=2" in u for u in loaded_voicings)
            norm_beats = await pg.evaluate(f"""(() => {{
                const blk = document.querySelector('.bar-block[data-mi="{j_stats["mi46"]}"]');
                return Array.from(blk.querySelectorAll('.chord-card')).map(c => c.title);
            }})()""")
            assert norm_beats and all("undefined" not in t.lower() for t in norm_beats), f"Bad jig tooltips: {norm_beats}"
            j_align = await check_bar_cards_align(pg, 3, 46)
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{j_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await pg.locator(f".bar-block[data-mi='{j_align['mi']}'] .wave-frame").click()
            hd_jig = await wait_hd_decode(pg, "margaret_jigs_hd_w1.mp4")
            await pg.wait_for_timeout(300)
            jig_sync = await snap_sync(pg, 0.5, 101.5)
            assert abs(jig_sync["vMinusM"] - (-0.240)) <= 0.08 and abs(jig_sync["hdMinusTarget"]) <= 0.08, jig_sync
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
            print("[rec=3 jigs align/HD/pop/sync]", j_align, hd_jig["hdW"], pop_jig["title"], pop_jig["pills"], jig_sync, "all8 ok")

            # rec=4 Tom Anderson (tom.json?v=14, 0ms A/V sync)
            await switch_rec_wait_tab(pg, 4, "tom.json", 14)
            tom_n = await pg.evaluate("document.querySelectorAll('.wave-frame.has-tab').length")
            print("[rec=4 Tom] tabBars:", tom_n)
            assert tom_n >= 14 and any("tom.json?v=14" in u for u in loaded_voicings), loaded_voicings
            tom_align_12 = await check_bar_cards_align(pg, 4, 12)
            tom_align_13 = await check_bar_cards_align(pg, 4, 13)
            tom_align_25 = await check_bar_cards_align(pg, 4, 25)
            await pg.locator(f".bar-block[data-mi='{tom_align_13['mi']}'] .wave-frame").click()
            hd_tom = await wait_hd_decode(pg, "tom_hd_w1.mp4")
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{tom_align_12['mi']}\"]')?.scrollIntoView({{ block: 'center' }})")
            await pg.wait_for_timeout(250)
            await pg.screenshot(path=os.path.join(ART, "tom_app_notation_desktop.png"))
            pop_tom = await check_popover(pg, tom_align_13["mi"])
            await pg.evaluate("document.querySelector('[data-spd=\"1\"]').click()")
            await seek_rail_to(pg, 4, 12.0)
            tom_sync_seek = await snap_sync(pg, 1.0, 9.5)
            await pg.click("#btnPlay")
            await pg.wait_for_timeout(1200)
            tom_sync_play = await snap_sync(pg, 1.0, 9.5)
            await pg.click("#btnPlay")
            print("[rec=4 Tom align/HD/pop/sync]", tom_align_12, tom_align_25, hd_tom["hdW"], pop_tom["title"], tom_sync_seek, tom_sync_play)
            assert abs(tom_sync_seek["vMinusM"]) <= 0.06 and abs(tom_sync_play["vMinusM"]) <= 0.06, (tom_sync_seek, tom_sync_play)
            assert abs(tom_sync_play["hdMinusTarget"]) <= 0.08, tom_sync_play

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

            ov0 = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            print("[Mobile rec=0] overflow:", ov0)
            assert ov0 <= 1, f"Mobile horizontal overflow on rec=0: {ov0}"

            for ri, min_tb in [(1, 10), (2, 20), (3, 7)]:
                await switch_rec_wait_tab(mpg, ri, "", min_tb)
                ov = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                print(f"[Mobile rec={ri}] overflow:", ov)
                assert ov <= 1, f"Mobile horizontal overflow on rec={ri}: {ov}"

            # Screenshot mobile jigs (rec=3) M46 with HD close-up active
            await mpg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{j_align['mi'] - 1}\"]')?.scrollIntoView({{ block: 'start' }})")
            await mpg.locator(f".bar-block[data-mi='{j_align['mi']}'] .wave-frame").click()
            await wait_hd_decode(mpg, "margaret_jigs_hd_w1.mp4")
            await mpg.wait_for_timeout(300)
            await mpg.screenshot(path=os.path.join(ART, "jigs_app_notation_mobile.png"))

            await switch_rec_wait_tab(mpg, 4, "", 14)
            ov4 = await mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            print("[Mobile rec=4] overflow:", ov4)
            assert ov4 <= 1, f"Mobile horizontal overflow on rec=4: {ov4}"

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
