"""Download the original UCI CSV without Kaggle credentials or extra libraries."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import urllib.request

PROJECT_DIR = Path(__file__).resolve().parent
CSV_URL = "https://archive.ics.uci.edu/static/public/468/data.csv"
EXPECTED_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
DEFAULT_PATH = PROJECT_DIR / "data" / "online_shoppers_intention.csv"


def verify_data(content):
    """Pin the source bytes, so a changed download cannot silently change results."""
    digest = hashlib.sha256(content).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Dataset checksum mismatch: {digest}. Verify the source before changing the expected hash.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    if not reader.fieldnames or "Revenue" not in reader.fieldnames or "PageValues" not in reader.fieldnames:
        raise ValueError("Download does not contain the expected UCI dataset columns.")
    rows = sum(1 for _ in reader)
    if rows != 12330:
        raise ValueError(f"Expected 12,330 UCI sessions, found {rows}.")
    return rows


def download_data(output=DEFAULT_PATH):
    output = Path(output)
    if output.exists():
        verify_data(output.read_bytes())
        print(f"Verified existing data: {output}")
        return output
    request = urllib.request.Request(CSV_URL, headers={"User-Agent": "ML-Zoomcamp-midterm/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    rows = verify_data(content)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(output)
    print(f"Downloaded {rows:,} rows to {output}")
    print(f"SHA256: {EXPECTED_SHA256}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    download_data(args.output)

