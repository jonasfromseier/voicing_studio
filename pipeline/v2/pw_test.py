import os
import asyncio, sys
from playwright.async_api import async_playwright
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900})
        logs = []
        pg.on("console", lambda m: logs.append(m.text))
        pg.on("pageerror", lambda e: logs.append("PAGEERROR " + str(e)))
        await pg.goto("http://localhost:8765/index.html")
        await pg.wait_for_timeout(2500)
        await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
        await pg.wait_for_timeout(2500)
        can = await pg.evaluate("document.createElement('video').canPlayType('video/mp4; codecs=\"avc1.42E01E\"')")
        print("h264:", repr(can))
        r = await pg.locator("#progressRail").bounding_box()
        t = float(sys.argv[1]) if len(sys.argv) > 1 else 60.3
        await pg.mouse.click(5, 5)
        for _ in range(25):
            await pg.keyboard.press("ArrowDown"); await pg.wait_for_timeout(60)
        await pg.wait_for_timeout(3000)
        print(await pg.evaluate("({a:document.getElementById('audioPlayer').currentTime, v:document.getElementById('videoPlayer').currentTime, vr:document.getElementById('videoPlayer').readyState, hd:document.getElementById('hdPlayer').currentSrc, hdr:document.getElementById('hdPlayer').readyState, hdt:document.getElementById('hdPlayer').currentTime, canvasHidden:document.getElementById('stageCanvas').className, rail:JSON.stringify(document.getElementById('progressRail').getBoundingClientRect())})"))
        stage = pg.locator("#videoStage")
        await stage.screenshot(path=OUT + "pw_0_base.png")
        await pg.evaluate("document.getElementById('popStringsToggle').click()")
        await pg.wait_for_timeout(800)
        await stage.screenshot(path=OUT + "pw_1_strings.png")
        await pg.evaluate("document.getElementById('popBestFrameToggle').click()")
        await pg.wait_for_timeout(2500)
        print("after best:", await pg.evaluate("document.getElementById('hdPlayer').currentTime"))
        await stage.screenshot(path=OUT + "pw_2_best.png")
        await pg.evaluate("document.getElementById('btnStepFwd').click()")
        await pg.wait_for_timeout(2000)
        await stage.screenshot(path=OUT + "pw_3_step.png")
        print("\n".join(logs[-15:]))
        await b.close()

asyncio.run(main())
