"""Send a health check and a sample prediction to a running local or Docker API."""

import argparse
import json
from pathlib import Path
import urllib.request

EXAMPLE = Path(__file__).resolve().parent / "examples" / "session.json"


def test_service(url="http://localhost:9696"):
    url = url.rstrip("/")
    with urllib.request.urlopen(f"{url}/health", timeout=10) as response:
        health = json.load(response)
    assert health["status"] == "ok", health
    payload = EXAMPLE.read_bytes()
    request = urllib.request.Request(f"{url}/predict", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        prediction = json.load(response)
    assert 0 <= prediction["purchase_probability"] <= 1, prediction
    assert prediction["purchase_prediction"] == (prediction["purchase_probability"] >= prediction["threshold"])
    print(json.dumps({"health": health, "prediction": prediction}, indent=2))
    return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:9696")
    test_service(parser.parse_args().url)
