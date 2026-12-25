"""Download the NHANES public-use files listed in data/manifest.json from CDC and check their SHA-256.

Usage: python download_data.py
Files go to data/raw/. A file whose checksum differs is reported: CDC may have revised it since the study.
"""
import hashlib, json, os, sys, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(ROOT, "data", "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    different, failed = [], []
    for item in manifest:
        path = os.path.join(RAW, item["file"])
        if not os.path.exists(path):
            try:
                request = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=300) as response:
                    content = response.read()
            except OSError as error:
                failed.append(item["file"])
                print("FAILED", item["file"], type(error).__name__)
                continue
            with open(path, "wb") as f:
                f.write(content)
        if sha256(path) != item["sha256"]:
            different.append(item["file"])
            print("CHECKSUM DIFFERS", item["file"])
    print(f"{len(manifest)} files listed, {len(failed)} not downloaded, {len(different)} with a different checksum")
    return 1 if failed or different else 0


if __name__ == "__main__":
    sys.exit(main())
