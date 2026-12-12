import http.server
import os
import socketserver
import sys
from pathlib import Path

ROOT_DIR = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))).resolve()

MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".mp4": "video/mp4",
    ".mp3": "audio/mpeg",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def guess_type(self, path):
        ext = os.path.splitext(str(path))[1].lower()
        if ext in MIME_OVERRIDES:
            return MIME_OVERRIDES[ext]
        return super().guess_type(path)

    def _serve_file(self, send_body: bool):
        fs_path = Path(self.translate_path(self.path))
        if fs_path.is_dir():
            for idx in ("index.html", "index.htm"):
                candidate = fs_path / idx
                if candidate.is_file():
                    fs_path = candidate
                    break
            else:
                self.send_error(403, "Directory listing forbidden")
                return

        if not fs_path.is_file():
            self.send_error(404, "File not found")
            return

        size = fs_path.stat().st_size
        ctype = self.guess_type(fs_path)
        range_hdr = self.headers.get("Range")

        if range_hdr:
            if not range_hdr.startswith("bytes="):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            spec = range_hdr.split("=", 1)[1].split(",", 1)[0].strip()
            if "-" not in spec:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            s_str, e_str = spec.split("-", 1)
            try:
                if not s_str and not e_str:
                    raise ValueError("Empty range")
                if not s_str:
                    suffix = int(e_str)
                    if suffix <= 0:
                        raise ValueError("Non-positive suffix length")
                    start = max(0, size - suffix)
                    end = size - 1
                else:
                    start = int(s_str)
                    end = int(e_str) if e_str else size - 1
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            if size == 0 or start < 0 or start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            end = min(end, size - 1)
            length = end - start + 1

            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            if not send_body:
                return

            try:
                with fs_path.open("rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return
        else:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            if not send_body:
                return

            try:
                with fs_path.open("rb") as f:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return

    def do_GET(self):
        self._serve_file(send_body=True)

    def do_HEAD(self):
        self._serve_file(send_body=False)

    def log_message(self, format, *args):
        pass


class ThreadedRangeServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    httpd = ThreadedRangeServer(("0.0.0.0", port), RangeHTTPRequestHandler)
    print(f"READY: serving {ROOT_DIR} on http://0.0.0.0:{port} (HTTP/1.1 + Range)", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
