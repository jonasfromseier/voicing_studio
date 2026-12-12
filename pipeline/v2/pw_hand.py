import os
import asyncio, sys
from playwright.async_api import async_playwright
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2)
        logs = []
        pg.on("console", lambda m: logs.append(m.text))
        pg.on("pageerror", lambda e: logs.append("PAGEERROR " + str(e)))
        await pg.goto("http://localhost:8765/index.html")
        await pg.wait_for_timeout(2500)
        await pg.evaluate("document.querySelectorAll('#recList > *')[1].click()")
        await pg.wait_for_timeout(2500)
        await pg.mouse.click(5, 5)
        for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 25):
            await pg.keyboard.press("ArrowDown"); await pg.wait_for_timeout(60)
        await pg.wait_for_timeout(3000)
        print(await pg.evaluate("({v:document.getElementById('videoPlayer').currentTime, hd:document.getElementById('hdPlayer').currentSrc, hdt:document.getElementById('hdPlayer').currentTime})"))
        stage = pg.locator("#videoStage")
        await stage.screenshot(path=OUT + "pwh_off.png")
        for mode in ["spot", "board", "neon", "false"]:
            await pg.evaluate(f"document.querySelector('[data-hand=\"{mode}\"]').click()")
            await pg.wait_for_timeout(1500)
            await stage.screenshot(path=OUT + f"pwh_{mode}.png")
        await pg.evaluate("document.querySelector('[data-view=\"hand\"]').click()")
        await pg.wait_for_timeout(1500)
        await stage.screenshot(path=OUT + "pwh_false_handzoom.png")
        await pg.evaluate("document.querySelector('[data-hand=\"board\"]').click()")
        await pg.wait_for_timeout(1000)
        await stage.screenshot(path=OUT + "pwh_board_handzoom.png")
        print("\n".join(logs[-15:]))
        await b.close()

asyncio.run(main())
