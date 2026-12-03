from fractions import Fraction
from itertools import combinations
import json

import pyarrow.parquet as pq
import pytest

from ru_transformer.corpus import CorpusConfig, SPLITS, prepare, shingles, similar_pairs
from ru_transformer.stress import add_training_copies


@pytest.fixture
def raw_documents(tmp_path):
    path = tmp_path / "source.jsonl"
    docs = [
        {"id": f"{index:02}", "text": " ".join(f"слово{index}номер{word}" for word in range(40))}
        for index in range(20)
    ]
    docs.extend((
        dict(docs[0], id="00-exact"),
        dict(docs[0], id="00-near", text=docs[0]["text"] + " продолжение статьи"),
        {"id": "short", "text": "   пыль   "},
    ))
    path.write_text("\n".join(json.dumps(doc, ensure_ascii=False) for doc in docs), encoding="utf-8")
    return path


def test_prefix_filter_matches_the_exact_jaccard_join():
    sentences = [
        "один два три четыре пять шесть семь восемь девять десять",
        "один два три четыре пять шесть семь восемь девять десять еще",
        "ноль один два три четыре пять шесть семь восемь",
        "первое второе третье четвертое пятое",
        "первое второе",
        "слово",
    ]
    rows = [{"id": str(index), "text": text} for index, text in enumerate(sentences)]
    for threshold in (Fraction(1, 3), Fraction(2, 3), Fraction(4, 5), Fraction(1, 1)):
        expected = set()
        for left, right in combinations(rows, 2):
            a, b = set(shingles(left["text"])), set(shingles(right["text"]))
            if Fraction(len(a & b), len(a | b)) >= threshold:
                expected.add((left["id"], right["id"]))
        assert set(similar_pairs(rows, threshold)) == expected


def test_document_groups_never_cross_splits_and_are_versioned(raw_documents, tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    manifest = prepare(raw_documents, first, CorpusConfig())
    rerun = prepare(raw_documents, second, CorpusConfig())
    assert manifest["filtered_documents"] == 1
    assert manifest["exact_duplicates"] == 1
    assert manifest["near_duplicates"] == 1
    assert manifest["near_duplicate_pairs"] == 1
    assert manifest["corpus_id"] == rerun["corpus_id"]
    assert manifest["splits"] == rerun["splits"]

    data = {part: pq.read_table(first / f"{part}.parquet").to_pylist() for part in SPLITS}
    groups = {name: {row["group_id"] for row in rows} for name, rows in data.items()}
    assert groups["baseline_train"] == groups["dedup_train"]
    for left, right in combinations(("baseline_train", "validation", "test"), 2):
        assert groups[left].isdisjoint(groups[right])
    for part in ("dedup_train", "validation", "test"):
        assert len(data[part]) == len(groups[part])


def test_controlled_copies_preserve_holdouts_and_dedup_training(raw_documents, tmp_path):
    original, raw_stress, stressed = (tmp_path / name for name in ("original", "stress-raw", "stress"))
    original_manifest = prepare(raw_documents, original, CorpusConfig())
    add_training_copies(raw_documents, original, raw_stress, copies=4)
    stress_manifest = prepare(raw_stress, stressed, CorpusConfig())
    for name in ("dedup_train", "validation", "test"):
        assert stress_manifest["splits"][name] == original_manifest["splits"][name]
    assert stress_manifest["exact_duplicates"] == original_manifest["exact_duplicates"] + 4
    assert stress_manifest["splits"]["baseline_train"]["documents"] == (
        original_manifest["splits"]["baseline_train"]["documents"] + 4
    )
