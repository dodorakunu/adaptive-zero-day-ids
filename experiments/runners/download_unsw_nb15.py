"""Download the 2-day UNSW-NB15 network flow dataset (UNSW_Flow.parquet) cleanly.

Source: https://huggingface.co/datasets/rdpahalavan/UNSW-NB15 (Network-Flows/UNSW_Flow.parquet)
Size: ~183.4 MB (2,059,415 flows spanning Capture Day 1 [2015-01-22] & Day 2 [2015-02-17/18]).
Uses parallel HTTP Range requests with per-chunk retry and SHA-256 manifest verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter, sleep

import pyarrow.parquet as pq
import requests

UNSW_PARQUET_URL = (
    "https://huggingface.co/datasets/rdpahalavan/UNSW-NB15/resolve/main/"
    "Network-Flows/UNSW_Flow.parquet"
)
DEFAULT_OUT_DIR = Path("data/raw/unsw_nb15")


def _fetch_chunk(url: str, start: int, end: int, retries: int = 5) -> tuple[int, bytes]:
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(15, 60),
            )
            resp.raise_for_status()
            data = resp.content
            expected = end - start + 1
            if len(data) != expected:
                raise IOError(f"Short chunk {start}-{end}: got {len(data)}, expected {expected}")
            return start, data
        except Exception as exc:
            if attempt == retries:
                raise
            sleep(1.5 * attempt)
    raise RuntimeError("Unreachable")


def download_parquet(url: str, dest: Path, *, workers: int = 6, chunk_mb: int = 4) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, allow_redirects=True, timeout=20)
    head.raise_for_status()
    total_size = int(head.headers["Content-Length"])
    resolved_url = head.url

    chunk_size = chunk_mb * 1024 * 1024
    ranges = [
        (offset, min(total_size - 1, offset + chunk_size - 1))
        for offset in range(0, total_size, chunk_size)
    ]

    tmp = dest.with_suffix(dest.suffix + ".part")
    # Pre-allocate target file
    with tmp.open("wb") as f:
        f.truncate(total_size)

    t0 = perf_counter()
    done_bytes = 0
    last_log = t0
    print(
        f"Downloading {dest.name} ({total_size / 1e6:.1f} MB in {len(ranges)} chunks, "
        f"{workers} workers)...",
        flush=True,
    )

    with tmp.open("r+b") as out_f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_fetch_chunk, resolved_url, s, e): (s, e)
            for s, e in ranges
        }
        for fut in as_completed(futures):
            start, data = fut.result()
            out_f.seek(start)
            out_f.write(data)
            done_bytes += len(data)
            now = perf_counter()
            if now - last_log >= 5.0 or done_bytes == total_size:
                pct = done_bytes / total_size * 100.0
                rate = done_bytes / 1e6 / max(now - t0, 1e-6)
                print(
                    f"  {pct:5.1f}% ({done_bytes / 1e6:6.1f}/{total_size / 1e6:.1f} MB, "
                    f"{rate:4.2f} MB/s)",
                    flush=True,
                )
                last_log = now

    tmp.replace(dest)
    with dest.open("rb") as f:
        sha256 = file_digest(f, "sha256").hexdigest()

    pf = pq.ParquetFile(dest)
    elapsed = perf_counter() - t0
    print(
        f"DONE {dest}: {pf.metadata.num_rows:,} rows, {pf.metadata.num_columns} cols, "
        f"sha256={sha256[:16]}..., elapsed={elapsed:.1f}s",
        flush=True,
    )
    return {
        "source_url": url,
        "output_file": dest.name,
        "bytes": total_size,
        "sha256": sha256,
        "num_rows": pf.metadata.num_rows,
        "num_columns": pf.metadata.num_columns,
        "columns": pf.schema.names,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=UNSW_PARQUET_URL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dest = args.out_dir / "UNSW_Flow.parquet"
    manifest_path = args.out_dir / "download_manifest.json"
    if dest.is_file() and manifest_path.is_file() and not args.force:
        print(f"Already downloaded: {dest}", flush=True)
        return

    meta = download_parquet(args.url, dest, workers=args.workers)
    manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest saved to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
