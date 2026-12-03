from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import distributed as dist
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from .io import output_dir, read_json, write_json
from .model import ModelConfig, make_model, next_token_loss
from .packing import load_blocks


def worker(rank, packed, stage, rendezvous, world_size, batch_size, steps, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    store = dist.FileStore(rendezvous, world_size)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size, timeout=timedelta(seconds=90))
    try:
        manifest = read_json(packed / "manifest.json")
        blocks = load_blocks(packed, "dedup_train", manifest)
        tokenizer = AutoTokenizer.from_pretrained(packed / "tokenizer", local_files_only=True)
        architecture = ModelConfig(manifest["context"], hidden_size=48, heads=4, layers=4)
        model = DistributedDataParallel(make_model(architecture, tokenizer))
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        dataset = range(len(blocks))
        sampler = DistributedSampler(dataset, world_size, rank, shuffle=True, seed=seed, drop_last=True)
        sampler.set_epoch(0)
        batches = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)
        used = []
        for step, indices in enumerate(batches):
            batch = torch.tensor(blocks[indices.tolist()], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = next_token_loss(model, batch)
            loss.backward()
            optimizer.step()
            used.append({"step": step + 1, "block_ids": indices.tolist(), "local_loss": loss.item()})
            if len(used) == steps:
                break
        digest = sha256()
        for parameter in model.module.parameters():
            digest.update(parameter.detach().numpy().tobytes())
        write_json(stage / f"rank-{rank}.json", {
            "rank": rank, "batches": used, "parameter_sha256": digest.hexdigest(),
        })
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run_ddp(packed: Path, destination: Path, world_size: int, batch_size: int, steps: int, seed: int) -> dict:
    if world_size < 2 or batch_size < 1 or steps < 1:
        raise ValueError("DDP requires at least two processes and a positive batch size and step count.")
    if not dist.is_available() or not dist.is_gloo_available():
        raise ValueError("This PyTorch build does not provide the Gloo distributed backend.")
    manifest = read_json(packed / "manifest.json")
    if manifest["splits"]["dedup_train"]["blocks"] < world_size * batch_size * steps:
        raise ValueError("Not enough distinct blocks for the requested DDP batches.")
    with output_dir(destination) as stage, TemporaryDirectory(prefix="ru-ddp-") as temp:
        rendezvous = str(Path(temp) / "rendezvous")
        spawn(worker, args=(packed.resolve(), stage, rendezvous, world_size, batch_size, steps, seed), nprocs=world_size)
        ranks = [read_json(stage / f"rank-{rank}.json") for rank in range(world_size)]
        lists = [batch["block_ids"] for rank in ranks for batch in rank["batches"]]
        unique = {block for ids in lists for block in ids}
        if len(lists) != world_size * steps or len(unique) != world_size * batch_size * steps:
            raise RuntimeError("The distributed sampler did not provide the expected distinct blocks.")
        hashes = {rank["parameter_sha256"] for rank in ranks}
        if len(hashes) != 1:
            raise RuntimeError("The trained parameters differ between ranks.")
        report = {
            "packed_id": manifest["packed_id"],
            "backend": "gloo",
            "world_size": world_size,
            "steps_per_rank": steps,
            "batch_size_per_rank": batch_size,
            "unique_blocks": len(unique),
            "global_training_tokens": len(unique) * manifest["context"],
            "parameter_sha256": hashes.pop(),
            "ranks": [f"rank-{rank}.json" for rank in range(world_size)],
        }
        write_json(stage / "summary.json", report)
    return report
