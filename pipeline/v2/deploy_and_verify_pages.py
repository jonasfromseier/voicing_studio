import json
import os
import sys
import time
import urllib.error
import urllib.request

OWNER = "jonasfromseier"
REPO = "voicing_studio"
MODE = sys.argv[1] if len(sys.argv) > 1 else "workflow"
TOK = os.environ["GH_PUSH_PAT"].strip()


def gh(method: str, path: str, body: dict | None = None):
    url = f"https://api.github.com{path}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {
        "Authorization": f"Bearer {TOK}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "voicing-studio-uploader",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read().decode(errors="replace")
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
        return e.code, parsed


def main():
    payload = (
        {"build_type": "workflow"}
        if MODE == "workflow"
        else {"build_type": "legacy", "source": {"branch": "main", "path": "/"}}
    )
    st, res = gh("POST", f"/repos/{OWNER}/{REPO}/pages", payload)
    print("POST /pages:", st, res)
    if st == 409:
        st, res = gh("PUT", f"/repos/{OWNER}/{REPO}/pages", payload)
        print("PUT /pages:", st, res)
    if st not in (200, 201, 204):
        raise SystemExit(f"Failed enabling Pages ({st}): {res}")

    if MODE == "workflow":
        time.sleep(3)
        rs, rdata = gh("GET", f"/repos/{OWNER}/{REPO}/actions/runs?per_page=5")
        runs = rdata.get("workflow_runs", []) if isinstance(rdata, dict) else []
        print("Initial workflow_runs:", len(runs))
        if not runs:
            ds, dres = gh(
                "POST",
                f"/repos/{OWNER}/{REPO}/actions/workflows/pages.yml/dispatches",
                {"ref": "main"},
            )
            print("POST dispatch pages.yml:", ds, dres)

        deadline = time.time() + 180
        last_summary = None
        while time.time() < deadline:
            rs, rdata = gh("GET", f"/repos/{OWNER}/{REPO}/actions/runs?per_page=5")
            runs = rdata.get("workflow_runs", []) if isinstance(rdata, dict) else []
            if runs:
                latest = runs[0]
                summary = (latest.get("id"), latest.get("status"), latest.get("conclusion"), latest.get("html_url"))
                if summary != last_summary:
                    print("Action run:", summary, flush=True)
                    last_summary = summary
                if latest.get("status") == "completed":
                    assert latest.get("conclusion") == "success", f"Workflow failed: {latest}"
                    break
            time.sleep(5)
        else:
            raise SystemExit("Timed out waiting for GitHub Actions Pages workflow")
    else:
        # Legacy branch Pages build
        rs, bres = gh("POST", f"/repos/{OWNER}/{REPO}/pages/builds")
        print("POST /pages/builds:", rs, bres)
        deadline = time.time() + 180
        last_status = None
        while time.time() < deadline:
            gs, gdata = gh("GET", f"/repos/{OWNER}/{REPO}/pages/builds/latest")
            st_val = gdata.get("status") if isinstance(gdata, dict) else gdata
            if st_val != last_status:
                print("Legacy build status:", gs, st_val, flush=True)
                last_status = st_val
            if st_val == "built":
                break
            if st_val == "errored":
                raise SystemExit(f"Legacy Pages build errored: {gdata}")
            time.sleep(5)
        else:
            raise SystemExit("Timed out waiting for legacy GitHub Pages build")

    ps, pdata = gh("GET", f"/repos/{OWNER}/{REPO}/pages")
    print("GET /pages:", ps, {k: pdata.get(k) for k in ("html_url", "status", "build_type", "source", "https_enforced")} if isinstance(pdata, dict) else pdata)
    assert ps == 200 and isinstance(pdata, dict) and pdata.get("html_url"), f"Unexpected /pages response: {pdata}"
    print("LIVE_URL:", pdata["html_url"], flush=True)


if __name__ == "__main__":
    main()
