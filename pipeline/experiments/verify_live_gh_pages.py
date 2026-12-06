import time
import urllib.error
import urllib.request

BASE = "https://jonasfromseier.github.io/voicing_studio"


def check(path: str, byte_range: str | None = None):
    url = f"{BASE}{path}"
    headers = {"User-Agent": "voicing-studio-verifier"}
    if byte_range:
        headers["Range"] = byte_range
    req = urllib.request.Request(url, method="HEAD", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}


def main():
    deadline = time.time() + 45
    while True:
        st, hdrs = check("/")
        if st == 200:
            print(f"GET/HEAD / -> HTTP {st} (content-type={hdrs.get('content-type')}, length={hdrs.get('content-length')})")
            break
        if time.time() >= deadline:
            raise SystemExit(f"Live site returned HTTP {st} after 45s: {hdrs}")
        print(f"Waiting for CDN propagation (got HTTP {st})...", flush=True)
        time.sleep(3)

    st_js, h_js = check("/data/recordings.js")
    print(f"HEAD /data/recordings.js -> HTTP {st_js} (length={h_js.get('content-length')})")
    assert st_js == 200, f"recordings.js returned {st_js}"

    for mp in ("/media/tom_video.mp4", "/media/margaret2_video.mp4", "/media/django_guitar.mp3"):
        st_m, h_m = check(mp, byte_range="bytes=0-1023")
        print(f"HEAD {mp} [Range: bytes=0-1023] -> HTTP {st_m} (content-range={h_m.get('content-range')}, accept-ranges={h_m.get('accept-ranges')})")
        assert st_m == 206 and h_m.get("content-range"), f"Expected 206 + content-range for {mp}, got {st_m} {h_m}"

    print("LIVE_GH_PAGES_VERIFIED: OK")


if __name__ == "__main__":
    main()
