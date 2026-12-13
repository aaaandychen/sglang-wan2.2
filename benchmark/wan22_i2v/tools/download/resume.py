import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

root = Path(os.environ.get("WAN_DATA_ROOT") or (Path(__file__).resolve().parents[2] / ".local/data-root").read_text().strip())
variants = ("Wan2.2-T2V-A14B-Diffusers", "Wan2.2-I2V-A14B-Diffusers")
base = "https://modelscope.cn/api/v1/models/Wan-AI"
groups = collections.defaultdict(list)


def fetch_listing(variant):
    url = f"{base}/{variant}/repo/files?Revision=master&Recursive=true"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as reply:
                return json.load(reply)["Data"]["Files"]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, size, sha):
    if path.stat().st_size != size or checksum(path) != sha:
        raise RuntimeError(f"Size or SHA-256 mismatch: {path}")


for variant in variants:
    entries = [entry for entry in fetch_listing(variant) if entry.get("Type") == "blob"]
    assert any(entry["Path"] == "model_index.json" for entry in entries), variant
    for entry in entries:
        parts = PurePosixPath(entry["Path"])
        assert not parts.is_absolute() and ".." not in parts.parts
        sha = entry["Sha256"].lower()
        assert re.fullmatch("[0-9a-f]{64}", sha), entry["Path"]
        size = entry["Size"]
        url = f"{base}/{variant}/repo?" + urllib.parse.urlencode(
            {"Revision": "master", "FilePath": entry["Path"]}
        )
        groups[(sha, size)].append((root / variant / parts, url))
    print("listing", variant, len(entries), sum(entry["Size"] for entry in entries), flush=True)
print("unique", len(groups), sum(size for sha, size in groups), flush=True)


def download_one(key, paths):
    sha, size = key
    destination, url = paths[0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != size:
            raise RuntimeError(f'Size mismatch for previously verified file: {destination}')
    else:
        temporary = destination.with_name(destination.name + ".wan22.part")
        variant = destination.relative_to(root).parts[0]
        relative = urllib.parse.quote(destination.relative_to(root / variant).as_posix())
        alternate_urls = (
            url,
            f"https://modelscope.cn/models/Wan-AI/{variant}/resolve/master/{relative}",
            f"https://hf-mirror.com/Wan-AI/{variant}/resolve/main/{relative}?download=true",
        )
        for attempt in range(9):
            attempt_url = alternate_urls[attempt % len(alternate_urls)]
            current = temporary.stat().st_size if temporary.exists() else -1
            if current != size:
                if current > size:
                    temporary.unlink()
                result = subprocess.run(
                    ["curl", "--fail", "--silent", "--show-error", "--location",
                     "--connect-timeout", "15", "--speed-limit", "32768", "--speed-time", "100",
                     "--continue-at", "-", "--output", str(temporary), attempt_url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if result.returncode:
                    print("retry", attempt + 1, destination.relative_to(root), "curl", result.returncode, flush=True)
            if temporary.exists() and temporary.stat().st_size == size:
                try:
                    verify(temporary, size, sha)
                except RuntimeError:
                    print("retry checksum", destination.relative_to(root), flush=True)
                    temporary.unlink()
                else:
                    if destination.exists():
                        verify(destination, size, sha)
                        temporary.unlink()
                    else:
                        temporary.replace(destination)
                    break
            time.sleep(min(60, 5 * (attempt + 1)))
        else:
            raise RuntimeError(f"Download failed: {destination}")
    for alias, _ in paths[1:]:
        alias.parent.mkdir(parents=True, exist_ok=True)
        if alias.exists():
            if alias.stat().st_size != size:
                raise RuntimeError(f'Size mismatch for previously verified alias: {alias}')
            continue
        try:
            os.link(destination, alias)
        except OSError:
            temporary = alias.with_name(alias.name + ".wan22.copy")
            shutil.copyfile(destination, temporary)
            verify(temporary, size, sha)
            temporary.replace(alias)
    return len(paths), size


counts = 0
verified_bytes = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    pending = {
        pool.submit(download_one, key, paths): paths[0][0]
        for key, paths in sorted(groups.items(), key=lambda item: -item[0][1])
    }
    for task in concurrent.futures.as_completed(pending):
        files, size = task.result()
        counts += files
        verified_bytes += size
        print("verified", counts, verified_bytes, pending[task].relative_to(root), flush=True)
for variant in variants:
    index = json.loads((root / variant / "model_index.json").read_text())
    print("ready", variant, index["_class_name"], flush=True)
