import argparse
import gc
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from captioning.captioner_vit import load_captioning_model
from captioning.train_captioner import (
    DATA_DIR, CaptionDataset, split_dataset, train_one_epoch,
    validate, save_model, load_best_model, evaluate
)

METRICS = ["BLEU", "BERTScore_F1"]

def sample_seeds(count):
    rng = random.Random(2026)
    seeds, used = [], set()
    while len(seeds) < count:
        seed = rng.randrange(2**31)
        if seed not in used:
            seeds.append(seed)
            used.add(seed)
    return seeds


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(frame, path):
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def update_csv(frame, path, seed, seed_order):
    if path.is_file():
        previous = pd.read_csv(path, float_precision="round_trip")
        frame = pd.concat([previous.loc[previous["seed"] != seed], frame], ignore_index=True)
    frame = frame.sort_values("seed", key=lambda column: column.map(seed_order), kind="stable")
    write_csv(frame, path)


def run_one(args, train_set, val_set, seed):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda", generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model_args = SimpleNamespace(
        baseline=args.baseline, vit_ckpt=args.vit_ckpt,
        cls_ckpt=args.cls_ckpt, seg_ckpt=args.seg_ckpt,
        adapter_ckpt=None, qwen_name=args.qwen_name,
        seg_grid_size=args.seg_grid_size
    )

    model = load_captioning_model(model_args).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    with TemporaryDirectory(prefix="caption_multiseed_", dir="/tmp") as temp:
        temp_dir = Path(temp)

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_loss = validate(model, val_loader, device)

            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            print(f"Seed {seed} | Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}", flush=True)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                save_model(model, temp_dir)
                print("Best model saved.", flush=True)

        del optimizer, trainable_params
        model = load_best_model(model, temp_dir, device)
        metrics = evaluate(model, val_loader, device, temp_dir, args.max_new_tokens)
        predictions = pd.read_csv(temp_dir / "val_predictions.csv", keep_default_na=False)

    epochs = pd.DataFrame(history)
    result = pd.DataFrame([{
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "BLEU": metrics["BLEU"],
        "BERTScore_F1": metrics["BERTScore_F1"],
        "val_samples": metrics["val_samples"]
    }])

    for frame in (predictions, epochs, result):
        frame.insert(0, "seed", seed)
        frame.insert(0, "baseline", args.baseline)

    del model, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions, epochs, result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--baseline", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--vit_ckpt", type=str, required=True)
    parser.add_argument("--cls_ckpt", type=str, default=None)
    parser.add_argument("--seg_ckpt", type=str, default=None)
    parser.add_argument("--qwen_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--seg_grid_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="captioner_checkpoints")
    parser.add_argument("--data_dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--start_run", type=int, default=1)

    args = parser.parse_args()

    if not 1 <= args.start_run <= args.runs <= 5:
        parser.error("Expected 1 <= start_run <= runs <= 5")

    all_seeds = sample_seeds(5)
    seeds = all_seeds[args.start_run - 1:args.runs]
    seed_order = {seed: i for i, seed in enumerate(all_seeds)}

    output_dir = Path(args.output_dir) / f"baseline_{args.baseline}" / "multiseed"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fixed dataset split, independent of training seeds
    dataset = CaptionDataset(args.data_dir)
    train_set, val_set = split_dataset(dataset)

    split = {
        "split_seed": 42,
        "train": [dataset.samples[i][2] for i in train_set.indices],
        "val": [dataset.samples[i][2] for i in val_set.indices]
    }

    split_path = output_dir / "dataset_split.json"

    if split_path.is_file():
        if json.loads(split_path.read_text()) != split:
            raise RuntimeError("Dataset split has changed.")
    else:
        split_path.write_text(json.dumps(split, indent=2))

    config = vars(args).copy()
    config["data_dir"] = str(args.data_dir)
    config["split_seed"] = 42
    config["seeds"] = all_seeds
    config_path = output_dir / "training_config.json"
    fixed_config = {k: v for k, v in config.items() if k not in {"start_run", "runs", "save_checkpoints"}}

    if config_path.is_file():
        if json.loads(config_path.read_text()) != fixed_config:
            raise RuntimeError("Training configuration has changed.")
    else:
        config_path.write_text(json.dumps(fixed_config, indent=4))

    print(f"Baseline {args.baseline} | Train: {len(train_set)} | Val: {len(val_set)}")
    print(f"Seeds: {seeds}", flush=True)

    for seed in seeds:
        print(f"\n========== Training seed {seed} ==========", flush=True)

        predictions, epochs, result = run_one(args, train_set, val_set, seed)

        update_csv(predictions, output_dir / "predictions.csv", seed, seed_order)
        update_csv(epochs, output_dir / "epoch_metrics.csv", seed, seed_order)
        update_csv(result, output_dir / "results_by_seed.csv", seed, seed_order)

        results = pd.read_csv(output_dir / "results_by_seed.csv", float_precision="round_trip")
        summary = results[METRICS].agg(["mean", "std"]).T.rename_axis("metric").reset_index()
        summary.insert(0, "runs", len(results))
        write_csv(summary, output_dir / "results_mean_sd.csv")

        print(result.to_string(index=False), flush=True)
        print(f"Completed {len(results)}/5 seeds.", flush=True)

    print("\n========== Final Results ==========")
    print(summary.to_string(index=False))
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()