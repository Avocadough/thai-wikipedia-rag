"""Download and verify the iApp Thai Wikipedia QA dataset (Zenodo record 4539916)."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import verify_zip_md5

ZENODO_DATA_URL = "https://zenodo.org/records/4539916/files/data.zip?download=1"


def main() -> None:
    settings = Settings.from_env()
    dest = settings.data_zip_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        md5 = verify_zip_md5(dest, settings.expected_zip_md5)
        print(f"Dataset already present and verified: {dest} (MD5: {md5})")
        return

    print(f"Downloading iApp Thai Wikipedia QA dataset from {ZENODO_DATA_URL}...")
    with httpx.stream("GET", ZENODO_DATA_URL, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)

    md5 = verify_zip_md5(dest, settings.expected_zip_md5)
    print(f"Downloaded and verified: {dest} (MD5: {md5})")


if __name__ == "__main__":
    main()
