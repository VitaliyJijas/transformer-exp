from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ru_transformer.corpus import SPLITS
from ru_transformer.io import checksum, write_json
from ru_transformer.model import ModelConfig, make_model, transfer_weights
from ru_transformer.packing import pack
from ru_transformer.training import TrainingConfig, train


class TokenizerStub(SimpleNamespace):
    def __len__(self):
        return 260


def test_transfer_copies_old_layers_and_preserves_new_layer_initialization():
    tokenizer = TokenizerStub(bos_token_id=2, eos_token_id=3, pad_token_id=1)
    torch.manual_seed(7)
    source = make_model(ModelConfig(16, 16, 4, 4), tokenizer)
    torch.manual_seed(42)
    target = make_model(ModelConfig(16, 16, 4, 6), tokenizer)
    new_layers = {
        name: tensor.clone()
        for name, tensor in target.state_dict().items()
        if name.startswith(("transformer.h.4.", "transformer.h.5."))
    }
    transfer_weights(source, target)
    for name, tensor in source.state_dict().items():
        assert torch.equal(target.state_dict()[name], tensor)
    for name, tensor in new_layers.items():
        assert torch.equal(target.state_dict()[name], tensor)
    assert target.lm_head.weight.data_ptr() == target.transformer.wte.weight.data_ptr()


def test_training_respects_token_budget_and_uses_shared_holdouts(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    manifest = {"corpus_id": "test", "splits": {}}
    for name in SPLITS:
        path = corpus / f"{name}.parquet"
        text = "Северное сияние бывает видно в тёмную ночь. " * 20
        pq.write_table(pa.table({"text": [text]}), path)
        manifest["splits"][name] = {"sha256": checksum(path)}
    write_json(corpus / "manifest.json", manifest)
    packed = tmp_path / "packed"
    pack(corpus, packed, context=16, vocab_size=280)

    windows = np.load(packed / "test.npy", allow_pickle=False)
    assert windows.shape[1] == 17
    assert np.array_equal(windows[:-1, -1], windows[1:, 0])
    config = TrainingConfig(tokens=32, batch_size=2, hidden_size=16, heads=4, threads=1, eval_blocks=2)
    result = train(packed, tmp_path / "run", config, "dedup", 4)
    assert result["history"][-1]["tokens"] == result["train_tokens"] == 32
    assert result["test"]["tokens"] == 32
    assert result["test"]["perplexity"] > 1

    invalid = TrainingConfig(tokens=17, batch_size=2, threads=1)
    with pytest.raises(ValueError, match="multiple"):
        train(packed, tmp_path / "invalid", invalid, "baseline", 4)
    assert not (tmp_path / "invalid").exists()
