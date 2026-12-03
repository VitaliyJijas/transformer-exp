from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import blake2b, sha256
from itertools import chain
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .io import checksum, output_dir, read_json, version_id, write_json
from .source import FIELDS, RAW_SCHEMA
from .text import clean_text, prefix_size, shingles

DOCUMENT_SCHEMA = RAW_SCHEMA.append(pa.field("group_id", pa.string()))
SPLITS = ("baseline_train", "dedup_train", "validation", "test")


@dataclass(frozen=True)
class CorpusConfig:
    min_chars: int = 80
    threshold: str = "0.8"
    seed: int = 42
    validation_fraction: float = 0.1
    test_fraction: float = 0.1


def input_records(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        rows = pq.read_table(path).to_pylist()
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        raise ValueError("Provide a Parquet or JSONL corpus, or a fetch output directory.")
    normalized = []
    ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each document must be an object.")
        raw_id = row.get("id")
        if type(raw_id) not in (str, int) or not str(raw_id).strip():
            raise ValueError("Each document must have a nonempty string or integer id.")
        values = {name: row.get(name, "") for name in FIELDS}
        values["id"] = str(raw_id)
        if not isinstance(row.get("text"), str) or any(
            not isinstance(value, str) for value in values.values()
        ):
            raise ValueError(f"Invalid document fields for ID {raw_id}.")
        if values["id"] in ids:
            raise ValueError(f"Repeated document ID {raw_id}.")
        ids.add(values["id"])
        normalized.append(values)
    return normalized


def exact_representatives(documents: list[dict]) -> tuple[list[dict], list[tuple[str, str]]]:
    first_by_text = {}
    representatives = []
    exact_edges = []
    for row in sorted(documents, key=lambda row: row["id"]):
        digest = sha256(row["text"].encode("utf-8")).digest()
        if digest in first_by_text:
            exact_edges.append((first_by_text[digest], row["id"]))
        else:
            first_by_text[digest] = row["id"]
            representatives.append(row)
    return representatives, exact_edges


def similar_pairs(representatives: list[dict], threshold: Fraction) -> list[tuple[str, str]]:
    """Find all pairs above the threshold using a Jaccard prefix filter."""
    buckets = defaultdict(list)
    sets = {}
    edges = []
    numerator, denominator = threshold.numerator, threshold.denominator
    for row in representatives:
        doc_id = row["id"]
        ordered = shingles(row["text"])
        prefix = ordered[:prefix_size(len(ordered), threshold)]
        features = set(ordered)
        candidates = set(chain.from_iterable(buckets[key] for key in prefix))
        for candidate in sorted(candidates):
            other = sets[candidate]
            shorter, longer = sorted((len(features), len(other)))
            if shorter * denominator < longer * numerator:
                continue
            overlap = len(features & other)
            if overlap * denominator >= (len(features) + len(other) - overlap) * numerator:
                edges.append((candidate, doc_id))
        sets[doc_id] = features
        for key in prefix:
            buckets[key].append(doc_id)
    return edges


def cluster_ids(documents: list[dict], edges: list[tuple[str, str]]) -> dict[str, str]:
    parent = {row["id"]: row["id"] for row in documents}

    def root(doc_id: str) -> str:
        while doc_id != parent[doc_id]:
            parent[doc_id] = parent[parent[doc_id]]
            doc_id = parent[doc_id]
        return doc_id

    for left, right in edges:
        low, high = sorted((root(left), root(right)))
        parent[high] = low
    return {doc_id: root(doc_id) for doc_id in parent}


def order_key(seed: int, doc_id: str) -> bytes:
    return blake2b(f"{seed}\0{doc_id}".encode("utf-8"), digest_size=16).digest()


def make_splits(documents: list[dict], groups: dict[str, str], config: CorpusConfig) -> dict:
    group_ids = sorted(set(groups.values()), key=lambda value: (order_key(config.seed, value), value))
    count = len(group_ids)
    validation_count = max(1, int(count * config.validation_fraction))
    test_count = max(1, int(count * config.test_fraction))
    if validation_count + test_count >= count:
        raise ValueError("At least three usable groups and a nonempty training split are required.")
    validation = set(group_ids[:validation_count])
    test = set(group_ids[validation_count:validation_count + test_count])
    splits = {name: [] for name in SPLITS}
    for row in sorted(documents, key=lambda row: (order_key(config.seed, row["id"]), row["id"])):
        group_id = groups[row["id"]]
        row = dict(row, group_id=group_id)
        representative = row["id"] == group_id
        if group_id in validation:
            if representative:
                splits["validation"].append(row)
        elif group_id in test:
            if representative:
                splits["test"].append(row)
        else:
            splits["baseline_train"].append(row)
            if representative:
                splits["dedup_train"].append(row)
    return splits


def prepare(
    source: Path,
    destination: Path,
    config: CorpusConfig,
    engine: str = "local",
    spark_master: str = "local[2]",
) -> dict:
    threshold = Fraction(config.threshold)
    if not 0 < threshold <= 1 or config.min_chars < 1:
        raise ValueError("The Jaccard threshold must be in (0, 1] and min_chars positive.")
    if not 0 < config.validation_fraction + config.test_fraction < 1 or min(
        config.validation_fraction, config.test_fraction
    ) <= 0:
        raise ValueError("Validation and test fractions must be positive and sum to less than one.")
    source_meta = read_json(source / "source.json") if source.is_dir() else None
    data = source / "documents.parquet" if source.is_dir() else source
    source_hash = checksum(data)
    if source_meta and source_hash != source_meta["sha256"]:
        raise ValueError("The raw corpus does not match the source manifest.")
    records = input_records(data)
    if engine == "spark":
        from .spark_corpus import clean_and_find_pairs

        documents, exact_edges, near_edges = clean_and_find_pairs(records, config, threshold, spark_master)
    elif engine == "local":
        documents = [
            dict(row, text=text)
            for row in records
            if (text := clean_text(row["text"], config.min_chars)) is not None
        ]
        reps, exact_edges = exact_representatives(documents)
        near_edges = similar_pairs(reps, threshold)
    else:
        raise ValueError(f"Unknown preparation engine: {engine}")
    groups = cluster_ids(documents, exact_edges + near_edges)
    splits = make_splits(documents, groups, config)
    identity = {"format": 1, "source_sha256": source_hash, "config": asdict(config)}
    manifest = {
        **identity,
        "corpus_id": version_id(identity),
        "engine": engine,
        "source": source_meta,
        "raw_documents": len(records),
        "clean_documents": len(documents),
        "filtered_documents": len(records) - len(documents),
        "exact_duplicates": len(exact_edges),
        "near_duplicate_pairs": len(near_edges),
        "near_duplicates": len(documents) - len(exact_edges) - len(set(groups.values())),
        "splits": {},
    }
    with output_dir(destination) as stage:
        for name, rows in splits.items():
            path = stage / f"{name}.parquet"
            pq.write_table(pa.Table.from_pylist(rows, schema=DOCUMENT_SCHEMA), path, compression="zstd")
            manifest["splits"][name] = {
                "documents": len(rows),
                "groups": len({row["group_id"] for row in rows}),
                "sha256": checksum(path),
            }
        write_json(stage / "manifest.json", manifest)
    return manifest
