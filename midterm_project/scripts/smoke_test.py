"""Start Waitress, verify real HTTP requests, save evidence, then stop the server."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_request import test_service


def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = dict(os.environ, PORT=str(port))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    with (reports / "service.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "serve.py"], cwd=ROOT, env=environment,
                                   stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=flags)
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 20
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Service exited; inspect reports/service.log.")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                        health = json.load(response)
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Service did not become ready; inspect reports/service.log.")
                    time.sleep(0.1)
            prediction = test_service(url)
            invalid = urllib.request.Request(f"{url}/predict", data=b'{"Revenue":true}', headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(invalid, timeout=5)
                raise AssertionError("Invalid session was accepted.")
            except urllib.error.HTTPError as error:
                assert error.code == 400, error.code
                invalid_response = json.load(error)
            evidence = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "server": "Waitress",
                        "health": {"status_code": 200, "response": health},
                        "predict": {"status_code": 200, "request_file": "examples/session.json", "response": prediction},
                        "invalid_request": {"status_code": 400, "response": invalid_response}}
            (reports / "api_smoke_test.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print("Live HTTP checks passed. Evidence saved to reports/api_smoke_test.json.")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
