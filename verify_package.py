"""Check the extracted release using the Python standard library."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
def verify(entries):
    for name, expected in entries.items():
        file = root / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or changed file: {name}")
    print("Verified", len(entries), "files")

if __name__ == "__main__":
    verify(json.loads((root/"MANIFEST.json").read_bytes()))
    frozen = json.loads((root/"experiments/cesnet/final_test/freeze.json").read_bytes())["sha256"]
    raw = "datasets/raw/CESNET-AGG23.zip"
    if not (root/raw).exists():
        frozen.pop(raw)
        print("Raw CESNET archive excluded. Checking frozen project files.")
    verify(frozen)
