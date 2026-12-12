import base64
import json
import os
import subprocess
import time
import urllib.request

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OWNER = "jonasfromseier"
REPO = "voicing_studio"
TOK = os.environ["GH_PUSH_PAT"].strip()


def gh(method: str, path: str, body=None):
    req = urllib.request.Request(
        f"https://api.github.com{path}",
        data=(json.dumps(body).encode() if body is not None else None),
        method=method,
        headers={
            "Authorization": f"Bearer {TOK}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "voicing-studio-uploader",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read().decode()
        return r.status, (json.loads(raw) if raw.strip() else {})


def main():
    _, runs_before = gh("GET", f"/repos/{OWNER}/{REPO}/actions/runs?per_page=3")
    prev_id = runs_before["workflow_runs"][0]["id"] if runs_before.get("workflow_runs") else 0

    basic = base64.b64encode(f"x-access-token:{TOK}".encode()).decode()
    hdr = f"Authorization: Basic {basic}"
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    res = subprocess.run(
        ["git", "-C", REPO_DIR, "-c", "http.postBuffer=524288000", "-c", f"http.https://github.com/.extraHeader={hdr}", "push", "origin", "main"],
        env=env,
        text=True,
        capture_output=True,
    )
    print("PUSH_RC:", res.returncode, flush=True)
    if res.stdout:
        print("STDOUT:", res.stdout.replace(TOK, "***").replace(basic, "***").strip(), flush=True)
    if res.stderr:
        print("STDERR:", res.stderr.replace(TOK, "***").replace(basic, "***").strip(), flush=True)
    assert res.returncode == 0, "git push failed"

    deadline = time.time() + 180
    last = None
    while time.time() < deadline:
        time.sleep(5)
        _, runs = gh("GET", f"/repos/{OWNER}/{REPO}/actions/runs?per_page=3")
        for r in runs.get("workflow_runs", []):
            rid = r["id"]
            if rid != prev_id:
                cur = (rid, r["status"], r["conclusion"], r["html_url"])
                if cur != last:
                    print("Action run:", cur, flush=True)
                    last = cur
                if r["status"] == "completed":
                    assert r["conclusion"] == "success", f"Deploy failed: {r}"
                    print("DEPLOY_SUCCESS:", cur, flush=True)
                    return
                break
    raise SystemExit("Timed out waiting for GitHub Pages deploy")


if __name__ == "__main__":
    main()
