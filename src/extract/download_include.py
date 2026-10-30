"""
Download ONLY the INCLUDE videos for the words we need, not all 56.8 GB.

Run (from the project root):
    python -m src.extract.download_include --vocab data/splits/vocab_10.txt --list-only
        -> shows which videos would be downloaded and the total size (downloads only a few KB)
    python -m src.extract.download_include --vocab data/splits/vocab_10.txt
        -> downloads them into data/raw/include/<Category>/<NN. Word>/MVI_xxxx.MOV

THE TRICK
INCLUDE is published as big .zip files (one or more per category, ~1-2 GB each).
A zip file keeps its "table of contents" (the central directory) at the END
of the file. Zenodo supports HTTP "Range" requests, which means "send me only
bytes X to Y". So we can:
  1. read just the table of contents (a few KB) to see what's inside, then
  2. fetch just the bytes of the videos we want.
Python's built-in zipfile module does the zip parsing; we only give it a
file-like object that fetches bytes over HTTP when it reads or seeks.

Resumable: a video that already exists with the right size is skipped.
Files are written to a .part name and renamed when complete.
"""

import argparse
import io
import json
import os
import re
import time
import urllib.request
import zipfile

RECORD_API = "https://zenodo.org/api/records/4010759"
SPLITS = ["data/splits/include/include_train.txt",
          "data/splits/include/include_val.txt",
          "data/splits/include/include_test.txt"]


def norm_word(folder):
    """'48. Thank you' -> 'thankyou' (same style as INCLUDE's label_map)."""
    return re.sub(r"[^a-z]", "", re.sub(r"^\s*\d+\s*\.\s*", "", folder).lower())


class HttpRangeFile(io.RawIOBase):
    """
    A read-only, seekable 'file' whose bytes live on a web server.
    Every read becomes an HTTP Range request. Small reads go through a 1 MB
    block cache, because zipfile does many tiny reads while parsing headers.
    """

    BLOCK = 1 << 20  # 1 MB

    def __init__(self, url, size):
        super().__init__()
        self.url, self.size, self.pos = url, size, 0
        self._block_start, self._block = -1, b""
        self.bytes_fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _get(self, start, end):
        """Fetch bytes [start, end) with retries."""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206:
                        raise IOError(f"server ignored Range request (HTTP {r.status})")
                    data = r.read()
                self.bytes_fetched += len(data)
                return data
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)  # wait 1, 2, 4, 8 s, then give up

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n >= self.BLOCK:  # big read (video data): fetch directly
            data = self._get(self.pos, self.pos + n)
        else:  # small read: serve from the cached 1 MB block
            if not (self._block_start <= self.pos and self.pos + n <= self._block_start + len(self._block)):
                self._block_start = self.pos
                self._block = self._get(self.pos, min(self.pos + self.BLOCK, self.size))
            off = self.pos - self._block_start
            data = self._block[off:off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def words_to_categories(words):
    """Use INCLUDE's own split lists to find which category each word lives in."""
    cats = {}
    for path in SPLITS:
        for line in open(path, encoding="utf-8"):
            parts = line.strip().split("/")
            if len(parts) >= 3 and norm_word(parts[1]) in words:
                cats.setdefault(norm_word(parts[1]), parts[0])
    return cats


def zenodo_files():
    with urllib.request.urlopen(RECORD_API, timeout=60) as r:
        rec = json.load(r)
    return {f["key"]: (f["links"]["self"], f["size"]) for f in rec["files"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True, help="text file, one word per line (INCLUDE label style)")
    ap.add_argument("--out", default="data/raw/include")
    ap.add_argument("--list-only", action="store_true", help="show what would be downloaded, then stop")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    args = ap.parse_args()

    words = {w.strip() for w in open(args.vocab, encoding="utf-8") if w.strip()}
    cats = words_to_categories(words)
    missing = sorted(words - set(cats))
    if missing:
        print(f"NOT in INCLUDE (skipped): {', '.join(missing)}")
    needed_cats = sorted(set(cats.values()))
    print(f"{len(cats)} words in {len(needed_cats)} categories: {', '.join(needed_cats)}")

    files = zenodo_files()
    plan = []  # (zip key, url, zip size, ZipInfo)
    fetched_for_listing = 0
    for key in sorted(files):
        if not key.endswith(".zip") or not any(key.startswith(c + "_") for c in needed_cats):
            continue
        url, size = files[key]
        f = HttpRangeFile(url, size)
        with zipfile.ZipFile(f) as z:
            for info in z.infolist():
                parts = info.filename.replace("\\", "/").split("/")
                if info.is_dir() or len(parts) < 2:
                    continue
                if any(norm_word(p) in words for p in parts[:-1]):
                    plan.append((key, url, size, info))
        fetched_for_listing += f.bytes_fetched

    total = sum(i.compress_size for *_, i in plan)
    zips = sorted({k for k, *_ in plan})
    print(f"Read zip tables of contents: {fetched_for_listing / 1e6:.1f} MB downloaded so far")
    print(f"To download: {len(plan)} videos, {total / 1e9:.2f} GB, from {len(zips)} zip parts")
    per_word = {}
    for *_, info in plan:
        w = next(norm_word(p) for p in info.filename.split("/")[:-1] if norm_word(p) in words)
        per_word[w] = per_word.get(w, 0) + 1
    print("Videos per word:", ", ".join(f"{w} {n}" for w, n in sorted(per_word.items())))
    if args.list_only:
        print("Example paths:", *[i.filename for *_, i in plan[:3]], sep="\n  ")
        return

    def fetch(job):
        """Download one video. Each call opens its own connection, so jobs can run in parallel."""
        key, url, size, info = job
        rel = info.filename.replace("\\", "/")
        if not rel.split("/")[0] in needed_cats:  # keep Category/Word/file layout
            rel = f"{key.rsplit('_', 1)[0]}/{rel}"
        dest = os.path.join(args.out, *rel.split("/"))
        if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
            return rel, True
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with zipfile.ZipFile(HttpRangeFile(url, size)) as z, z.open(info) as src, \
                open(dest + ".part", "wb") as out:
            while chunk := src.read(4 << 20):
                out.write(chunk)
        os.replace(dest + ".part", dest)
        return rel, False

    # Threads are fine here: the work is waiting on the network, not the CPU.
    # Zenodo seems to cap speed per connection, so a few at once is faster overall.
    from concurrent.futures import ThreadPoolExecutor
    done = skipped = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for rel, was_there in pool.map(fetch, plan):
            done += 1
            skipped += was_there
            if not was_there:
                print(f"[{done}/{len(plan)}] {rel}  ({(time.perf_counter() - t0) / 60:.1f} min elapsed)",
                      flush=True)
    print(f"Done: {done} videos in {args.out} ({skipped} were already there)")


if __name__ == "__main__":
    main()
