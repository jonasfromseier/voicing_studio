"""Playwright verification for golden.html + data/golden_review.json on Desktop and Mobile."""
import asyncio
import os
import re
import subprocess
import time

from playwright.async_api import async_playwright

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce"


async def check_images_and_overflow(pg, label):
    info = await pg.evaluate("""(() => {
        const doc = document.documentElement;
        const imgs = Array.from(document.querySelectorAll('#imgGrid img'));
        const spec = document.getElementById('barSpec');
        const det = document.getElementById('detectedAudio');
        const rows = det ? Array.from(det.querySelectorAll('.det-row')).map(r => r.querySelector('.det-lbl')?.textContent?.trim() || '') : [];
        const pills = det ? Array.from(det.querySelectorAll('.note-pill')).map(el => el.textContent.trim()) : [];
        return {
            scrollWidth: doc.scrollWidth,
            clientWidth: doc.clientWidth,
            nImgs: imgs.length,
            imgDims: imgs.map(im => [im.naturalWidth, im.naturalHeight]),
            specDims: spec ? [spec.naturalWidth, spec.naturalHeight] : [0, 0],
            detRows: rows,
            detPills: pills,
        };
    })()""")
    print(f"[{label}] layout:", info)
    assert info["scrollWidth"] <= info["clientWidth"], f"{label} horizontal overflow: {info}"
    assert info["nImgs"] == 2, f"{label} expected 2 images in Both mode: {info}"
    assert all(w > 0 and h > 0 for w, h in info["imgDims"]), f"{label} broken neck img: {info}"
    assert info["specDims"][0] > 0 and info["specDims"][1] > 0, f"{label} broken spec img: {info}"
    assert info["detRows"] == ["BASS HEARD", "NOTES DETECTED"] or [r.upper() for r in info["detRows"]] == ["BASS HEARD", "NOTES DETECTED"], f"{label} bad det rows: {info}"
    assert len(info["detPills"]) >= 2, f"{label} expected note pills: {info}"
    assert any("Prev boom:" in p for p in info["detPills"]), f"{label} expected Prev boom pill on card 1 (CHIK): {info}"


async def main():
    srv = subprocess.Popen(
        ["python3", f"{REPO}/pipeline/experiments/serve_voicing_studio.py", "8776"],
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

            await pg.goto("http://127.0.0.1:8776/golden.html", wait_until="networkidle")
            await pg.wait_for_selector("#cardBox:not(.hidden)")
            await pg.wait_for_selector("#btnFramePrev:not([disabled])")
            await check_images_and_overflow(pg, "Desktop-init")

            pos0 = await pg.inner_text("#posCounter")
            assert pos0 == "1 / 72", f"Expected 1 / 72, got {pos0}"
            done0 = await pg.inner_text("#cntDone")
            assert done0 == "0 / 72", f"Expected 0 / 72, got {done0}"
            assert await pg.inner_text("#frameInfo") == "0 ms (beat)"

            # Frame stepper check: step back 1 frame, verify src updates and naturalWidth > 0, then return to 0
            srcs0 = await pg.evaluate("Array.from(document.querySelectorAll('#imgGrid img')).map(i => i.src)")
            await pg.click("#btnFramePrev")
            finfo_m1 = await pg.inner_text("#frameInfo")
            assert "-40 ms" in finfo_m1, f"Expected -40 ms in frameInfo, got {finfo_m1}"
            srcs_m1 = await pg.evaluate("Array.from(document.querySelectorAll('#imgGrid img')).map(i => [i.src, i.naturalWidth, i.naturalHeight])")
            assert all(w > 0 and h > 0 for _, w, h in srcs_m1), f"Broken -1f images: {srcs_m1}"
            assert srcs_m1[0][0] != srcs0[0] and srcs_m1[1][0] != srcs0[1], "Images did not change on -1f step!"
            await pg.click('.foff-btn[data-foff="0"]')
            assert await pg.inner_text("#frameInfo") == "0 ms (beat)"

            # Hear button on option 1
            await pg.click('[data-synth="0"]')
            await pg.wait_for_timeout(150)

            # Card 1: Pick option 1
            await pg.click('[data-pick="0"]')
            assert await pg.inner_text("#cntDone") == "1 / 72"

            # Card 2: Next -> None of these -> type custom tab
            await pg.click("#btnNext")
            assert await pg.inner_text("#posCounter") == "2 / 72"
            await pg.click("#btnNone")
            await pg.wait_for_selector("#customTabInput")
            await pg.click("#customTabInput")
            await pg.keyboard.type("5-x-5-6-5-x")
            typed_val = await pg.input_value("#customTabInput")
            assert typed_val == "5-x-5-6-5-x", f"Custom input lost chars: {typed_val}"

            # Card 3: Next -> Can't tell
            await pg.click("#btnNext")
            assert await pg.inner_text("#posCounter") == "3 / 72"
            await pg.click("#btnCant")
            assert await pg.inner_text("#cntDone") == "3 / 72"

            # Reload page and verify localStorage persistence
            await pg.reload(wait_until="networkidle")
            await pg.wait_for_selector("#cardBox:not(.hidden)")
            assert await pg.inner_text("#cntDone") == "3 / 72"
            assert await pg.inner_text("#cntPick") == "1"
            assert await pg.inner_text("#cntNone") == "1"
            assert await pg.inner_text("#cntCant") == "1"

            # Navigate back to card 2 and verify custom tab restored
            await pg.click("#btnNext")
            assert await pg.input_value("#customTabInput") == "5-x-5-6-5-x"

            # Copy results check
            await pg.click("#btnCopy")
            await pg.wait_for_selector("#verdictBox:not(.hidden)")
            verdict_txt = await pg.input_value("#verdictText")
            lines = [ln for ln in verdict_txt.splitlines() if ln.strip()]
            print("Exported verdict:\n" + verdict_txt)
            assert len(lines) == 4, f"Expected 1 header + 3 lines, got {len(lines)}: {lines}"
            assert lines[0].startswith("# Voicing Studio Golden Review v1 (done 3/72 | picked 1 | none 1 | cant 1)")
            assert re.match(r"^(sk1|sk2|tom1|tom2) \d+:\d+: [0-9x-]+$", lines[1]), f"Bad pick line: {lines[1]}"
            assert re.match(r"^(sk1|sk2|tom1|tom2) \d+:\d+: NONE:5-x-5-6-5-x$", lines[2]), f"Bad none line: {lines[2]}"
            assert re.match(r"^(sk1|sk2|tom1|tom2) \d+:\d+: CANT$", lines[3]), f"Bad cant line: {lines[3]}"
            await pg.click("#btnCloseVerdict")

            # Filter to Skinner 2 -> assert 20 items and at least one beat shows Key of Dm
            await pg.click('.clip-btn[data-clip="sk2"]')
            assert await pg.inner_text("#posCounter") == "1 / 20"
            sk2_keys = []
            for i in range(20):
                sk2_keys.append(await pg.inner_text("#beatKey"))
                if i < 19:
                    await pg.click("#btnNext")
            assert "Key of Dm" in sk2_keys and "Key of A" in sk2_keys, f"Unexpected sk2 keys: {set(sk2_keys)}"

            # Reset to All, clear test answers via Reset all dialog, return to card 1 for clean screenshot
            pg.once("dialog", lambda d: asyncio.create_task(d.accept()))
            await pg.click("#btnResetAll")
            await pg.wait_for_timeout(150)
            assert await pg.inner_text("#cntDone") == "0 / 72"
            await pg.click('.clip-btn[data-clip="all"]')
            assert await pg.inner_text("#posCounter") == "1 / 72"
            await pg.wait_for_timeout(150)
            await pg.screenshot(path=os.path.join(ART, "golden_review_desktop.png"), full_page=True)
            await ctx.close()

            # --- 2) MOBILE 390x844 ---
            mctx = await browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2)
            mpg = await mctx.new_page()
            mpg.on("console", lambda m: errors.append(f"MOBILE CONSOLE {m.type}: {m.text}") if m.type == "error" else None)
            mpg.on("pageerror", lambda e: errors.append(f"MOBILE PAGEERROR: {e}"))
            mpg.on("response", lambda r: errors.append(f"MOBILE HTTP {r.status}: {r.url}") if r.status >= 400 else None)

            await mpg.goto("http://127.0.0.1:8776/golden.html", wait_until="networkidle")
            await mpg.wait_for_selector("#cardBox:not(.hidden)")
            await mpg.wait_for_selector("#btnFramePrev:not([disabled])")
            await check_images_and_overflow(mpg, "Mobile-init")
            assert await mpg.inner_text("#posCounter") == "1 / 72"
            await mpg.screenshot(path=os.path.join(ART, "golden_review_mobile.png"), full_page=True)
            await mctx.close()

            await browser.close()
    finally:
        srv.terminate()
        srv.wait(timeout=5)

    assert not errors, "Playwright errors:\n" + "\n".join(errors)
    print("ALL PLAYWRIGHT VERIFICATION CHECKS PASSED (0 errors, 0 overflow)!")


if __name__ == "__main__":
    asyncio.run(main())
