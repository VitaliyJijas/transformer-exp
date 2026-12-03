from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .corpus import SPLITS, input_records
from .io import checksum, output_dir, read_json, write_json
from .source import FIELDS, RAW_SCHEMA


def add_training_copies(source: Path, corpus: Path, destination: Path, copies: int) -> dict:
    """Build a controlled sample by adding one exact copy to each selected training article."""
    data = source / "documents.parquet" if source.is_dir() else source
    manifest = read_json(corpus / "manifest.json")
    if checksum(data) != manifest["source_sha256"]:
        raise ValueError("The prepared corpus was created from a different source.")
    for name in SPLITS:
        if checksum(corpus / f"{name}.parquet") != manifest["splits"][name]["sha256"]:
            raise ValueError(f"The prepared {name} file has changed.")
    training = pq.read_table(corpus / "dedup_train.parquet", columns=list(FIELDS)).to_pylist()
    if not 1 <= copies <= len(training):
        raise ValueError(f"Choose between 1 and {len(training)} training articles to copy.")
    records = input_records(data)
    original_by_id = {row["id"]: row for row in records}
    ids = set(original_by_id)
    inserted = []
    for row in training[:copies]:
        original = original_by_id[row["id"]]
        copied_id = original["id"] + "~copy"
        while copied_id in ids:
            copied_id += "~copy"
        ids.add(copied_id)
        records.append(dict(original, id=copied_id))
        inserted.append({"original_id": original["id"], "copy_id": copied_id})

    with output_dir(destination) as stage:
        target = stage / "documents.parquet"
        pq.write_table(pa.Table.from_pylist(records, schema=RAW_SCHEMA), target, compression="zstd")
        description = {
            "dataset": "controlled duplicates",
            "base_wikipedia_source": manifest["source"],
            "base_corpus_id": manifest["corpus_id"],
            "rows": len(records),
            "copies": inserted,
            "sha256": checksum(target),
        }
        write_json(stage / "source.json", description)
    return description
