"""Fetch the pinned CESNET-AGG23 release without extracting arbitrary paths."""
import hashlib
from pathlib import Path

ARCHIVE = Path("datasets/raw/CESNET-AGG23.zip")
URL = "https://zenodo.org/api/records/8053021/files/CESNET-AGG23.zip/content"
SIZE = 130924347


def verify(data):
    if hashlib.md5(data).hexdigest() != "54d10d53c97b007d0e1818518f96c896":
        raise ValueError("Archive differs from the Zenodo release")


if __name__ == "__main__":
    if ARCHIVE.exists():
        verify(ARCHIVE.read_bytes())
    else:
        import requests
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        part = ARCHIVE.with_suffix(".zip.part")
        offset = part.stat().st_size if part.exists() else 0
        if offset < SIZE:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(URL, headers=headers, stream=True, timeout=60) as response:
                response.raise_for_status()
                resume = response.status_code == 206
                if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected file range")
                with part.open("ab" if resume else "wb") as output:
                    for chunk in response.iter_content(65536):
                        output.write(chunk)
        verify(part.read_bytes())
        part.rename(ARCHIVE)
    print("Verified", ARCHIVE)
