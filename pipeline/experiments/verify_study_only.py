import functools
import http.server
import socketserver
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

ARTIFACT_HTML = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/peerie_willie_voicing_transcriber.html")
SITE_DIR = Path("/home/antigravity/voicing-studio")
SCREENSHOT_PATH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch/study_only_verify.png")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes=") and Path(path).is_file():
            size = Path(path).stat().st_size
            spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            end = int(e_str) if e_str else size - 1
            end = min(end, size - 1)
            length = end - start + 1
            ctype = self.guess_type(path)
            self.send_response(206)
            self.send_header("Content-type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            f = open(path, "rb")
            f.seek(start)
            return f
        return super().send_head()

    def copyfile(self, source, outputfile):
        if hasattr(self, "headers") and self.headers.get("Range") and hasattr(source, "read"):
            range_hdr = self.headers.get("Range")
            if range_hdr.startswith("bytes="):
                spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                path = self.translate_path(self.path)
                if Path(path).is_file():
                    size = Path(path).stat().st_size
                    end = int(e_str) if e_str else size - 1
                    end = min(end, size - 1)
                    rem = end - start + 1
                    while rem > 0:
                        chunk = source.read(min(65536, rem))
                        if not chunk:
                            break
                        outputfile.write(chunk)
                        rem -= len(chunk)
                    return
        return super().copyfile(source, outputfile)

    def log_message(self, format, *args):
        pass


def verify_target(pw, label, url, take_screenshot=False):
    browser = pw.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 900})
    page = ctx.new_page()
    page_errors = []
    console_errors = []
    bad_responses = []

    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("response", lambda resp: bad_responses.append(f"{resp.status} {resp.url}") if resp.status >= 400 else None)

    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("#recordingTabs button")

    for sel in ["#tabStudy", "#tabGrips", "#tabMoves", "#gripsView", "#movesView", "#moveAudio"]:
        cnt = page.locator(sel).count()
        assert cnt == 0, f"[{label}] Expected {sel} count=0, got {cnt}"

    tabs = page.locator("#recordingTabs button")
    tab_count = tabs.count()
    assert tab_count == 4, f"[{label}] Expected 4 recording tabs, got {tab_count}"

    # Switch through all 4 recordings
    rec_info = []
    for i in range(tab_count):
        tabs.nth(i).click()
        page.wait_for_timeout(250)
        if i in (0, 1, 2):
            page.wait_for_function(
                "() => { const v = document.getElementById('videoPlayer'); return v && v.videoWidth > 0; }",
                timeout=5000,
            )
            vid_dims = page.evaluate("""() => {
                const v = document.getElementById('videoPlayer');
                return [v.videoWidth, v.videoHeight];
            }""")
        else:
            ao_hidden = page.locator("#audioOnlyStage").evaluate("el => el.classList.contains('hidden')")
            assert not ao_hidden, f"[{label}] Expected #audioOnlyStage visible for audio-only recording"
            vid_dims = [0, 0]
        tab_txt = tabs.nth(i).inner_text()
        chord_txt = page.locator("#chordSymbol").inner_text()
        bar_txt = page.locator("#barTitle").inner_text()
        rec_info.append((i + 1, tab_txt, chord_txt, bar_txt, vid_dims))

    # Test speed buttons and verify playbackRate
    speed_btns = page.locator(".speed-btn")
    assert speed_btns.count() == 3, f"[{label}] Expected 3 speed buttons, got {speed_btns.count()}"
    expected_rates = [0.5, 0.75, 1.0]
    for j in range(speed_btns.count()):
        speed_btns.nth(j).click()
        page.wait_for_timeout(80)
        rate = page.evaluate("() => document.getElementById('audioPlayer').playbackRate")
        assert abs(rate - expected_rates[j]) < 1e-6, f"[{label}] Expected rate {expected_rates[j]}, got {rate}"

    # Switch to recording 3 (Set 2) for Close-Up, Play/Pause, and Editor toggle
    tabs.nth(2).click()
    page.wait_for_function(
        "() => { const v = document.getElementById('videoPlayer'); return v && v.videoWidth > 0; }",
        timeout=5000,
    )
    time_before = page.locator("#timeDisplay").inner_text()
    page.locator("#btnNextCloseup").click()
    page.wait_for_timeout(250)
    time_after = page.locator("#timeDisplay").inner_text()
    assert time_after != time_before or "00:00.0 /" not in time_after, f"[{label}] #timeDisplay did not update after #btnNextCloseup: before={time_before!r} after={time_after!r}"

    # Exercise Play / Pause twice to verify togglePlay() without stopMovePlayback()
    page.locator("#btnPlay").click()
    page.wait_for_timeout(250)
    page.locator("#btnPlay").click()
    page.wait_for_timeout(150)

    # Toggle #editorSheet open and closed
    btn_edit = page.locator("#btnToggleEditor")
    btn_edit.click()
    page.wait_for_timeout(150)
    editor_opened = not page.locator("#editorSheet").evaluate("el => el.classList.contains('hidden')")
    assert editor_opened, f"[{label}] #editorSheet did not open"

    btn_edit.click()
    page.wait_for_timeout(150)
    editor_closed = page.locator("#editorSheet").evaluate("el => el.classList.contains('hidden')")
    assert editor_closed, f"[{label}] #editorSheet did not close"

    if take_screenshot:
        page.screenshot(path=str(SCREENSHOT_PATH), full_page=False)

    assert len(page_errors) == 0, f"[{label}] pageerrors: {page_errors}"
    assert len(console_errors) == 0, f"[{label}] console errors: {console_errors}"
    assert len(bad_responses) == 0, f"[{label}] HTTP >=400: {bad_responses}"

    print(f"[{label}] PASS: 0 errors, tabs={tab_count}, editor_opened={editor_opened}, editor_closed={editor_closed}, closeup_time={time_after}")
    for idx, tab_txt, chord_txt, bar_txt, dims in rec_info:
        print(f"   Rec {idx}: video={dims[0]}x{dims[1]} | {tab_txt} | chord={chord_txt} | {bar_txt}")
    ctx.close()
    browser.close()


def main():
    assert ARTIFACT_HTML.is_file(), f"Missing artifact: {ARTIFACT_HTML}"
    art_size = ARTIFACT_HTML.stat().st_size
    assert art_size < 4 * 1024 * 1024, f"Artifact too big: {art_size} bytes"
    print(f"Artifact size: {art_size:,} bytes ({art_size / 1024 / 1024:.2f} MiB)")

    handler = functools.partial(RangeHandler, directory=str(SITE_DIR))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        with sync_playwright() as pw:
            verify_target(pw, "standalone_artifact", f"file://{ARTIFACT_HTML}", take_screenshot=False)
            verify_target(pw, "gh_pages_streaming", f"http://127.0.0.1:{port}/index.html", take_screenshot=True)
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
