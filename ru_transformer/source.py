from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .io import checksum, output_dir, write_json

REPO = "wikimedia/wikipedia"
REVISION = "727c5c336521d6b3a47873b029630de3bfd89b97"
CONFIG = "20231101.ru"
SHARD_COUNT = 21
DEFAULT_OFFSETS = [20_000, 200_000, 700_000, 1_400_000]
FIELDS = ("id", "title", "url", "text")
RAW_SCHEMA = pa.schema([(name, pa.string()) for name in FIELDS])


def distribute(limit: int, starts: list[int]) -> list[tuple[int, int]]:
    if not starts or limit < len(starts) or len(set(starts)) != len(starts):
        raise ValueError("Provide unique sample starts and at least one row per start.")
    return [(start, limit // len(starts) + int(i < limit % len(starts))) for i, start in enumerate(starts)]


def fetch_parquet(writer: pq.ParquetWriter, limit: int, shards: list[int]) -> dict:
    from huggingface_hub import HfFileSystem

    files = []
    filesystem = HfFileSystem()
    for shard, count in distribute(limit, shards):
        if shard not in range(SHARD_COUNT):
            raise ValueError(f"Shard numbers must be between 0 and {SHARD_COUNT - 1}.")
        name = f"{CONFIG}/train-{shard:05d}-of-{SHARD_COUNT:05d}.parquet"
        remote = f"datasets/{REPO}@{REVISION}/{name}"
        print(f"Reading {count} Wikipedia articles from {name}", flush=True)
        with filesystem.open(remote, "rb", block_size=4 * 1024**2) as stream:
            rows = []
            for batch in pq.ParquetFile(stream).iter_batches(columns=list(FIELDS), batch_size=64):
                rows.extend(islice(batch.to_pylist(), count - len(rows)))
                if len(rows) == count:
                    break
            if len(rows) != count:
                raise ValueError(f"{name} contains fewer than {count} rows.")
            writer.write_table(pa.Table.from_pylist(rows, schema=RAW_SCHEMA))
        files.append({"file": name, "first_rows": count})
    return {"transport": "parquet", "samples": files}


def verify_revision(session, viewer_revision: str) -> None:
    def shard_fingerprints(revision: str) -> dict:
        response = session.get(
            f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/{CONFIG}",
            timeout=(10, 30),
        )
        response.raise_for_status()
        return {
            entry["path"]: (entry["size"], entry.get("lfs", {}).get("oid", entry["oid"]))
            for entry in response.json()
            if entry["type"] == "file" and entry["path"].endswith(".parquet")
        }

    if viewer_revision == REVISION:
        return
    pinned = shard_fingerprints(REVISION)
    if len(pinned) != SHARD_COUNT or pinned != shard_fingerprints(viewer_revision):
        raise ValueError("The viewer data differs from the pinned revision. Use --transport parquet.")


def fetch_viewer(writer: pq.ParquetWriter, limit: int, offsets: list[int]) -> dict:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    ranges = distribute(limit, offsets)
    ordered = sorted(ranges)
    if ordered[0][0] < 0 or any(a + length > b for (a, length), (b, _) in zip(ordered, ordered[1:])):
        raise ValueError("Viewer sample ranges must be nonnegative and disjoint.")

    viewer_revision = None
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
        )))
        for start, count in ranges:
            print(f"Reading {count} Wikipedia articles at row {start}", flush=True)
            for offset in range(start, start + count, 32):
                length = min(32, start + count - offset)
                response = session.get(
                    "https://datasets-server.huggingface.co/rows",
                    params={
                        "dataset": REPO, "config": CONFIG, "split": "train",
                        "offset": offset, "length": length,
                    },
                    timeout=(10, 30),
                )
                response.raise_for_status()
                revision = response.headers.get("x-revision")
                if not revision:
                    raise ValueError("The dataset viewer did not report its revision.")
                if viewer_revision is None:
                    verify_revision(session, revision)
                    viewer_revision = revision
                elif revision != viewer_revision:
                    raise ValueError("The dataset viewer revision changed during the download.")
                items = response.json()["rows"]
                if [item["row_idx"] for item in items] != list(range(offset, offset + length)):
                    raise ValueError(f"Incomplete Wikipedia page at row {offset}.")
                if any(set(FIELDS) & set(item["truncated_cells"]) for item in items):
                    raise ValueError(f"The viewer truncated a requested document at row {offset}.")
                rows = [{field: item["row"][field] for field in FIELDS} for item in items]
                writer.write_table(pa.Table.from_pylist(rows, schema=RAW_SCHEMA))
    return {
        "transport": "dataset-viewer",
        "viewer_revision": viewer_revision,
        "samples": [{"offset": offset, "rows": count} for offset, count in ranges],
    }


def fetch_wikipedia(
    destination: Path,
    limit: int,
    transport: str = "viewer",
    offsets: list[int] | None = None,
    shards: list[int] | None = None,
) -> dict:
    if transport not in ("viewer", "parquet"):
        raise ValueError(f"Unknown Wikipedia transport: {transport}")
    with output_dir(destination) as target:
        documents = target / "documents.parquet"
        with pq.ParquetWriter(documents, RAW_SCHEMA, compression="zstd") as writer:
            sample = (
                fetch_viewer(writer, limit, DEFAULT_OFFSETS if offsets is None else offsets)
                if transport == "viewer"
                else fetch_parquet(writer, limit, [0] if shards is None else shards)
            )
        manifest = {
            "dataset": REPO,
            "revision": REVISION,
            "config": CONFIG,
            "license": ["CC-BY-SA-3.0", "GFDL"],
            **sample,
            "rows": limit,
            "sha256": checksum(documents),
        }
        write_json(target / "source.json", manifest)
    return manifest
