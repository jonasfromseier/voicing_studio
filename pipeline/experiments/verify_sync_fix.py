import functools
import http.server
import socketserver
import sys
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright

SITE_DIR = Path("/home/antigravity/voicing-studio")
ARTIFACT_HTML = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/peerie_willie_voicing_transcriber.html")
SCREENSHOT = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/6352e34d-938d-43dc-90a3-c72468b85dce/scratch/sync_fixed_verify.png")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_head(self):
        path = self.translate_path(self.path)
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes=") and Path(path).is_file():
            size = Path(path).stat().st_size
            spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            end = min(int(e_str) if e_str else size - 1, size - 1)
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            f = open(path, "rb")
            f.seek(start)
            return f
        return super().send_head()

    def copyfile(self, source, outputfile):
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr.split("=", 1)[1].split(",")[0].strip()
            s_str, e_str = spec.split("-", 1)
            start = int(s_str) if s_str else 0
            path = self.translate_path(self.path)
            if Path(path).is_file():
                size = Path(path).stat().st_size
                end = min(int(e_str) if e_str else size - 1, size - 1)
                rem = end - start + 1
                try:
                    while rem > 0:
                        chunk = source.read(min(65536, rem))
                        if not chunk:
                            break
                        outputfile.write(chunk)
                        rem -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
        try:
            return super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def test_url(pw, label: str, url: str, expect_canvas_pip: bool, take_shot: bool = False):
    browser = pw.chromium.launch(headless=True)
    ctx = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    errs, cerrs, bad = [], [], []
    page.on("pageerror", lambda e: errs.append(str(e)))
    page.on("console", lambda m: cerrs.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: bad.append(f"{r.status} {r.url}") if r.status >= 400 else None)

    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("#recordingTabs button")

    for sel in ["#tabStudy", "#tabGrips", "#tabMoves", "#gripsView", "#movesView", "#moveAudio"]:
        assert page.locator(sel).count() == 0, f"[{label}] unexpected {sel}"

    for idx in (0, 1, 2):
        page.locator("#recordingTabs button").nth(idx).click()
        page.wait_for_function(
            "() => { const v = document.getElementById('videoPlayer'); const a = document.getElementById('audioPlayer'); return v && v.readyState >= 3 && a && a.readyState >= 3; }",
            timeout=10000,
        )
        page.locator("#btnNextCloseup").click()
        page.wait_for_timeout(350)
        page.locator("#btnPlay").click()
        print(f"[{label}] Rec {idx+1}:", flush=True)
        settled_drifts = []
        for s in range(6):
            page.wait_for_timeout(500)
            st = page.evaluate("""() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                const p = document.getElementById('pipVideo');
                const c = document.getElementById('pipCanvas');
                let canvasNonEmpty = false;
                if (c && !c.classList.contains('hidden') && c.width > 0 && c.height > 0) {
                    const ctx = c.getContext('2d');
                    const d = ctx.getImageData(0, 0, c.width, c.height).data;
                    let sum = 0, cnt = 0;
                    for (let i = 0; i < d.length; i += 64) { sum += d[i] + d[i+1] + d[i+2]; cnt++; }
                    canvasNonEmpty = (sum / Math.max(1, cnt) / 3) > 15;
                }
                return {
                    a: +a.currentTime.toFixed(3), a_p: a.paused, a_r: +a.playbackRate.toFixed(3),
                    v: +v.currentTime.toFixed(3), v_p: v.paused, v_r: +v.playbackRate.toFixed(3), v_rs: v.readyState, v_sk: v.seeking,
                    dv: +(v.currentTime - a.currentTime).toFixed(3),
                    p_hid: p.classList.contains('hidden'),
                    c_hid: c.classList.contains('hidden'),
                    c_ok: canvasNonEmpty,
                    dp: p.src ? +(p.currentTime - a.currentTime).toFixed(3) : 0,
                };
            }""")
            print("  ", st, flush=True)
            if s >= 2:
                assert not st["a_p"] and not st["v_p"], f"[{label}] Rec {idx+1} not playing: {st}"
                assert not st["v_sk"], f"[{label}] Rec {idx+1} stuck seeking: {st}"
                settled_drifts.append(abs(st["dv"]))
                if expect_canvas_pip:
                    assert not st["c_hid"] and st["p_hid"] and st["c_ok"], f"[{label}] Rec {idx+1} canvas PiP not active/painted: {st}"
                else:
                    assert abs(st["dp"]) < 0.06, f"[{label}] Rec {idx+1} fallback pipVideo drift too high: {st}"

        max_drift = max(settled_drifts)
        assert max_drift < 0.060, f"[{label}] Rec {idx+1} max settled |dv|={max_drift:.3f}s >= 0.060s"

        # On Rec 3, test mid-playback stem switch (Mix -> Guitar) and 0.75x speed!
        if idx == 2:
            if take_shot:
                page.screenshot(path=str(SCREENSHOT), full_page=False)
            page.locator("#btnSrcGuitar").click()
            page.wait_for_timeout(1200)
            st_g = page.evaluate("""() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { a: +a.currentTime.toFixed(3), v: +v.currentTime.toFixed(3), dv: +(v.currentTime - a.currentTime).toFixed(3), a_p: a.paused, v_p: v.paused };
            }""")
            print("   after Guitar stem switch:", st_g, flush=True)
            assert not st_g["a_p"] and not st_g["v_p"] and abs(st_g["dv"]) < 0.05, f"[{label}] stem switch desync: {st_g}"

            page.locator('.speed-btn[data-speed="0.75"]').click()
            page.wait_for_timeout(1000)
            st_sp = page.evaluate("""() => {
                const a = document.getElementById('audioPlayer');
                const v = document.getElementById('videoPlayer');
                return { a: +a.currentTime.toFixed(3), v: +v.currentTime.toFixed(3), dv: +(v.currentTime - a.currentTime).toFixed(3), a_r: a.playbackRate };
            }""")
            print("   after 0.75x speed:", st_sp, flush=True)
            assert abs(st_sp["a_r"] - 0.75) < 1e-6 and abs(st_sp["dv"]) < 0.05, f"[{label}] speed change desync: {st_sp}"
            page.locator('.speed-btn[data-speed="1"]').click()

        page.locator("#btnPlay").click()
        page.wait_for_timeout(150)

    assert not errs and not cerrs and not bad, f"[{label}] errors: page={errs} console={cerrs} http={bad}"
    print(f"[{label}] ALL SYNC CHECKS PASSED!", flush=True)
    ctx.close()
    browser.close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        with sync_playwright() as pw:
            test_url(pw, "live_gh_pages", "https://jonasfromseier.github.io/voicing_studio/", expect_canvas_pip=True, take_shot=True)
        return

    sz = ARTIFACT_HTML.stat().st_size
    assert sz < 4 * 1024 * 1024, f"Standalone artifact exceeds 4 MiB: {sz}"
    print(f"Standalone artifact: {sz:,} bytes ({sz/1024/1024:.2f} MiB)")

    handler = functools.partial(RangeHandler, directory=str(SITE_DIR))
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            test_url(pw, "local_gh_pages", f"http://127.0.0.1:{port}/index.html", expect_canvas_pip=True, take_shot=True)
            test_url(pw, "standalone_file", f"file://{ARTIFACT_HTML}", expect_canvas_pip=False, take_shot=False)
    finally:
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()
