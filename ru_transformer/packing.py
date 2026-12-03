from array import array
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .corpus import SPLITS
from .io import checksum, output_dir, read_json, version_id, write_json

SPECIAL = ("[UNK]", "[PAD]", "[BOS]", "[EOS]")


def parquet_text_batches(path: Path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["text"]):
        yield batch.column(0).to_pylist()


def train_tokenizer(path: Path, vocab_size: int, context: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE(unk_token=SPECIAL[0]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        parquet_text_batches(path),
        trainer=trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=list(SPECIAL),
            show_progress=False,
        ),
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=SPECIAL[0],
        pad_token=SPECIAL[1],
        bos_token=SPECIAL[2],
        eos_token=SPECIAL[3],
        model_max_length=context,
        model_input_names=["input_ids", "attention_mask"],
    )


def pack_file(path: Path, tokenizer, context: int) -> tuple[np.ndarray, int]:
    stream = array("i", [tokenizer.bos_token_id])
    for texts in parquet_text_batches(path):
        for encoded in tokenizer.backend_tokenizer.encode_batch(texts, add_special_tokens=False):
            stream.extend(encoded.ids)
            stream.append(tokenizer.eos_token_id)
    blocks = (len(stream) - 1) // context
    if blocks == 0:
        raise ValueError(f"{path.name} has too few tokens for a complete context of {context}.")
    ids = np.asarray(stream, dtype=np.int32)
    windows = np.lib.stride_tricks.sliding_window_view(ids, context + 1)[::context]
    return np.ascontiguousarray(windows), len(stream) - 1 - blocks * context


def pack(corpus: Path, destination: Path, context: int, vocab_size: int) -> dict:
    if context < 2 or vocab_size < 256 + len(SPECIAL):
        raise ValueError("Use a context of at least two and a vocabulary of at least 260.")
    metadata = read_json(corpus / "manifest.json")
    for name in SPLITS:
        if checksum(corpus / f"{name}.parquet") != metadata["splits"][name]["sha256"]:
            raise ValueError(f"The corpus checksum for {name} has changed.")
    with output_dir(destination) as stage:
        tokenizer = train_tokenizer(corpus / "dedup_train.parquet", vocab_size, context)
        tokenizer.save_pretrained(stage / "tokenizer")
        identity = {
            "format": 1,
            "corpus_id": metadata["corpus_id"],
            "context": context,
            "tokenizer_sha256": checksum(stage / "tokenizer" / "tokenizer.json"),
            "vocab_size": len(tokenizer),
        }
        manifest = {**identity, "packed_id": version_id(identity), "splits": {}}
        for name in SPLITS:
            blocks, tail = pack_file(corpus / f"{name}.parquet", tokenizer, context)
            output = stage / f"{name}.npy"
            np.save(output, blocks, allow_pickle=False)
            manifest["splits"][name] = {
                "blocks": len(blocks),
                "target_tokens": len(blocks) * context,
                "discarded_tail_tokens": tail,
                "sha256": checksum(output),
            }
        write_json(stage / "manifest.json", manifest)
    return manifest


def load_blocks(root: Path, name: str, manifest: dict):
    target = root / f"{name}.npy"
    if checksum(target) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"The packed checksum for {name} has changed.")
    return np.load(target, mmap_mode="r", allow_pickle=False)
