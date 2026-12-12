"""Playwright end-to-end verification of pre-rendered Bungee slow-speed audio
and neural-restored stems across all 6 recordings in Voicing Studio.
"""
import os

import asyncio
import subprocess
import time
from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8774"],
        cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    errors = []

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
            ctx = await browser.new_context(viewport={"width": 1280, "height": 860}, device_scale_factor=1)
            pg = await ctx.new_page()
            pg.on("console", lambda m: errors.append(f"CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            pg.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
            pg.on("response", lambda r: errors.append(f"HTTP {r.status}: {r.url}") if r.status >= 400 else None)

            await pg.goto("http://127.0.0.1:8774/index.html")
            await pg.wait_for_timeout(1200)

            # 1. Inspect all 6 recordings metadata: verify audio + audioSlow for guitar, mix, violin
            rec_meta = await pg.evaluate("""(() => {
                return window.__PRACTICE_RECORDINGS__.map(r => ({
                    id: r.id,
                    dur: r.timeline?.duration,
                    audioKeys: Object.keys(r.audio || {}),
                    slowKeys: Object.keys(r.audioSlow || {}),
                    slowRates: Object.fromEntries(
                        Object.entries(r.audioSlow || {}).map(([k, v]) => [k, Object.keys(v).sort()])
                    )
                }));
            })()""")
            assert len(rec_meta) == 6, f"Expected 6 recordings, got {len(rec_meta)}"
            for rm in rec_meta:
                print("[REC META]", rm)
                for st in ("mix", "guitar", "violin"):
                    assert st in rm["audioKeys"], f"{rm['id']} missing audio.{st}"
                    assert st in rm["slowKeys"], f"{rm['id']} missing audioSlow.{st}"
                    assert rm["slowRates"][st] == ["0.25", "0.5", "0.75"], f"{rm['id']} bad slow rates for {st}: {rm['slowRates'][st]}"

            # 2. Test speed switching, stem switching, playback, seek preservation, and video sync on Skinner Set 1 (rec=1)
            await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
            await pg.wait_for_timeout(1000)

            # Verify default speed is 50% and uses pre-rendered _50.mp3 at native playbackRate=1.0
            st0 = await pg.evaluate("""(() => {
                const a = document.getElementById('audioPlayer');
                return { src: a.src, rate: a.playbackRate, dur: a.duration, ready: a.readyState };
            })()""")
            print("[Skinner initial 50%]", st0)
            assert "_guitar_50.mp3" in st0["src"], f"Expected _guitar_50.mp3, got {st0['src']}"
            assert abs(st0["rate"] - 1.0) < 0.01, f"Expected native playbackRate 1.0, got {st0['rate']}"
            assert 360.0 <= st0["dur"] <= 375.0, f"Expected ~369s duration for 50% sk1, got {st0['dur']}"

            # Click Bar 29 wave-frame center -> seeks to midpoint of Bar 29, verify audio.currentTime == 2.0 * vT
            m29_mi = await pg.evaluate("window.__PRACTICE_RECORDINGS__[1].measures.findIndex(m => m.num === 29)")
            m29_info = await pg.evaluate(f"(() => {{ const m = window.__PRACTICE_RECORDINGS__[1].measures[{m29_mi}]; return {{ start: m.start, end: m.end }}; }})()")
            m29_start = m29_info["start"]
            await pg.evaluate(f"document.querySelector('.bar-block[data-mi=\"{m29_mi}\"]').scrollIntoView({{block:'center'}})")
            await pg.locator(f'.bar-block[data-mi="{m29_mi}"] .wave-frame').click()
            await pg.wait_for_timeout(600)

            st_m29 = await pg.evaluate("""(() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { aT: a.currentTime, vT: v.currentTime, aRate: a.playbackRate };
            })()""")
            print(f"[Skinner M29 @ 50%] bar=[{m29_info['start']:.3f}..{m29_info['end']:.3f}] | got:", st_m29)
            assert m29_info["start"] - 0.1 <= st_m29["vT"] <= m29_info["end"] + 0.1, f"vT outside M29: {st_m29}"
            assert abs(st_m29["aT"] - st_m29["vT"] * 2.0) < 0.15, f"50% audio/video ratio mismatch: {st_m29}"
            m29_start = st_m29["vT"]

            # Start playback at 50% for 1.5s, verify both audio and video advance in lockstep
            await pg.click("#btnPlay")
            await pg.wait_for_timeout(1500)
            st_play50 = await pg.evaluate("""(() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { paused: a.paused, aT: a.currentTime, musFromA: a.currentTime * 0.5, vT: v.currentTime, aRate: a.playbackRate, vRate: v.playbackRate };
            })()""")
            print("[Skinner playing 50%]", st_play50)
            assert not st_play50["paused"], "Audio should be playing at 50%"
            assert abs(st_play50["aRate"] - 1.0) < 0.01
            assert abs(st_play50["musFromA"] - st_play50["vT"]) < 0.45, f"Video/audio drift at 50%: {st_play50}"
            assert st_play50["musFromA"] > m29_start + 0.35, f"Audio did not advance: {st_play50}"

            # Switch speed live 50% -> 25% while playing!
            await pg.click("#btnSpeed")
            await pg.locator('[data-spd="0.25"]').click()
            await pg.wait_for_timeout(1400)
            st_play25 = await pg.evaluate("""(() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { src: a.src, paused: a.paused, aT: a.currentTime, musFromA: a.currentTime * 0.25, vT: v.currentTime, aRate: a.playbackRate, dur: a.duration };
            })()""")
            print("[Skinner switched live -> 25%]", st_play25)
            assert "_guitar_25.mp3" in st_play25["src"], f"Expected _guitar_25.mp3, got {st_play25['src']}"
            assert not st_play25["paused"], "Audio should keep playing after 50%->25% switch"
            assert abs(st_play25["aRate"] - 1.0) < 0.01
            assert 730.0 <= st_play25["dur"] <= 745.0, f"Bad 25% dur: {st_play25['dur']}"
            assert abs(st_play25["musFromA"] - st_play50["musFromA"]) < 1.5, f"Time jumped on 50%->25% switch! before={st_play50['musFromA']}, after={st_play25['musFromA']}"
            assert abs(st_play25["musFromA"] - st_play25["vT"]) < 0.45, f"Video/audio drift at 25%: {st_play25}"

            # Switch speed live 25% -> 100% while playing!
            await pg.click("#btnSpeed")
            await pg.locator('[data-spd="1"]').click()
            await pg.wait_for_timeout(1000)
            st_play100 = await pg.evaluate("""(() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { src: a.src, paused: a.paused, aT: a.currentTime, vT: v.currentTime, aRate: a.playbackRate, dur: a.duration };
            })()""")
            print("[Skinner switched live -> 100%]", st_play100)
            assert "_guitar.mp3" in st_play100["src"], f"Expected _guitar.mp3, got {st_play100['src']}"
            assert not st_play100["paused"], "Audio should keep playing after 25%->100% switch"
            assert abs(st_play100["aRate"] - 1.0) < 0.01
            assert 180.0 <= st_play100["dur"] <= 190.0
            assert abs(st_play100["aT"] - st_play100["vT"]) < 0.45, f"Video/audio drift at 100%: {st_play100}"

            # Switch stem live Guitar -> Violin -> Mix at 75%
            await pg.click("#btnSpeed")
            await pg.locator('[data-spd="0.75"]').click()
            await pg.wait_for_timeout(600)
            for stem_key in ("violin", "mix", "guitar"):
                await pg.click("#btnMixerPop")
                await pg.locator(f'[data-stem="{stem_key}"]').click()
                await pg.wait_for_timeout(700)
                st_st = await pg.evaluate("""(() => {
                    const a = document.getElementById('audioPlayer');
                    return { src: a.src, paused: a.paused, aT: a.currentTime, aRate: a.playbackRate, ready: a.readyState };
                })()""")
                print(f"[Skinner 75% stem={stem_key}]", st_st)
                assert f"_{stem_key}_75.mp3" in st_st["src"], f"Expected _{stem_key}_75.mp3, got {st_st['src']}"
                assert abs(st_st["aRate"] - 1.0) < 0.01
                assert not st_st["paused"]

            # Pause and check every remaining recording loads its 50% guitar MP3 cleanly
            await pg.click("#btnPlay")
            await pg.click("#btnSpeed")
            await pg.locator('[data-spd="0.5"]').click()
            await pg.wait_for_timeout(400)

            for idx in range(6):
                await pg.evaluate(f"document.querySelectorAll('#recList > *')[{idx}].click()")
                await pg.wait_for_timeout(800)
                info = await pg.evaluate("""(() => {
                    const a = document.getElementById('audioPlayer');
                    const stemsVis = [...document.querySelectorAll('[data-stem]')].filter(b => !b.classList.contains('hidden')).map(b => b.dataset.stem);
                    return { src: a.src, dur: a.duration, ready: a.readyState, rate: a.playbackRate, stemsVis };
                })()""")
                print(f"[Rec {idx}]", info)
                assert "_guitar_50.mp3" in info["src"], f"Rec {idx} did not load _guitar_50.mp3: {info}"
                assert info["ready"] >= 1 and info["dur"] > 50, f"Rec {idx} audio failed to load metadata: {info}"
                assert set(info["stemsVis"]) == {"guitar", "mix", "violin"}, f"Rec {idx} missing stem buttons: {info['stemsVis']}"

            await browser.close()
    finally:
        srv.terminate()
        srv.wait()

    print("ERRORS COUNT:", len(errors))
    for e in errors:
        print("  ERR:", e)
    assert len(errors) == 0, f"Found {len(errors)} errors"
    print("ALL SLOW-AUDIO PLAYWRIGHT ASSERTIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
