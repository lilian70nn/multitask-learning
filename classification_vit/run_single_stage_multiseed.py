import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from classification_vit.classification_dataloader import FindingDataset
from classification_vit.train_classification import initialize_vit_classifier
from classification_vit.hierarchical import train_independent_model
from classification_vit.hierarchical_utils import calculate_metrics


METRICS = ["accuracy", "macro_precision", "macro_sensitivity", "macro_specificity", "macro_f1", "weighted_f1"]


def sample_seeds(count):
    rng = random.Random(42)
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


def load_inputs(args):
    split = json.loads(args.split_file.read_text())
    label_to_idx = split["label_to_idx"]
    names = sorted(label_to_idx, key=label_to_idx.get)

    if [label_to_idx[name] for name in names] != list(range(len(names))):
        raise ValueError("Expected consecutive class indices starting at zero.")

    train = [(args.data_dir / path, int(label)) for path, label in split["train"]]
    val = [(args.data_dir / path, int(label)) for path, label in split["val"]]

    if not train or not val:
        raise ValueError("The saved split must contain both training and validation images.")

    return names, train, val


def make_datasets(train, val):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    val_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    return FindingDataset(train, train_tf), FindingDataset(val, val_tf)


def class_probabilities(logits, edl):
    logits = logits.float()
    if edl:
        alpha = F.softplus(logits) + 1.0
        return alpha / alpha.sum(dim=1, keepdim=True)
    return logits.softmax(dim=1)


@torch.inference_mode()
def evaluate_and_record(model, val_loader, val, names, edl, device):
    model.to(device).eval()
    rows, all_targets, all_preds = [], [], []

    for images, targets in val_loader:
        probs = class_probabilities(model(images.to(device)), edl)
        preds = probs.argmax(dim=1)
        entropy = torch.special.entr(probs).sum(dim=1)

        target_list = targets.tolist()
        pred_list = preds.cpu().tolist()
        all_targets.extend(target_list)
        all_preds.extend(pred_list)

        for target, pred, h, p in zip(target_list, pred_list, entropy.cpu().tolist(), probs.cpu().tolist()):
            path, expected_target = val[len(rows)]
            if target != expected_target:
                raise ValueError(f"Validation order mismatch at {path}")

            row = {"image_path": str(path), "true_label": names[target], "pred_label": names[pred], "correct": int(target == pred), "entropy": h}
            row.update({f"prob_{name}": value for name, value in zip(names, p)})
            rows.append(row)

    if len(rows) != len(val):
        raise ValueError("Validation prediction count does not match the saved split.")

    predictions = pd.DataFrame(rows)
    metrics, _ = calculate_metrics(all_targets, all_preds, len(names), class_names=names)
    scores = {key: float(metrics[key]) for key in METRICS}
    scores["mean_leaf_entropy"] = float(predictions["entropy"].mean())

    return predictions, scores


def run_one(args, seed, inputs):
    names, train, val = inputs
    edl = args.method == "edl"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nTraining {args.method.upper()} | seed={seed}", flush=True)
    set_seed(seed)

    options = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    train_ds, val_ds = make_datasets(train, val)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **options)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **options)

    model = initialize_vit_classifier(num_classes=len(names), ckpt_path=args.ckpt)

    with TemporaryDirectory(prefix="cls_weights_", dir="/tmp") as temp:
        checkpoint = Path(temp) / "best.pt"
        model, _ = train_independent_model(model, train_loader, val_loader, args.epochs, checkpoint, edl=edl, name="Single-stage")

    eval_loader = DataLoader(val_ds, batch_size=32, shuffle=False, **options)
    return evaluate_and_record(model, eval_loader, val, names, edl, device)


def write_csv(frame, path):
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["ce", "edl"], required=True)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if not 1 <= args.runs <= 2**31 or args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid runs, epochs, batch size, or worker count.")

    inputs = load_inputs(args)
    seeds = sample_seeds(args.runs)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    prediction_frames, metric_rows = [], []
    print(f"Method: {args.method.upper()} | Seeds: {seeds}", flush=True)

    for seed in seeds:
        predictions, scores = run_one(args, seed, inputs)

        metric_rows.append({"method": args.method, "seed": seed, **scores})
        results = pd.DataFrame(metric_rows)
        write_csv(results, out / "results_by_seed.csv")

        predictions.insert(0, "seed", seed)
        predictions.insert(0, "method", args.method)
        prediction_frames.append(predictions)
        write_csv(pd.concat(prediction_frames, ignore_index=True), out / "predictions.csv")

        print(f"Seed {seed} | Val accuracy: {scores['accuracy']:.4f} | Val Macro-F1: {scores['macro_f1']:.4f}", flush=True)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = results[METRICS + ["mean_leaf_entropy"]].agg(["mean", "std"]).T
    write_csv(summary.rename_axis("metric").reset_index(), out / "results_mean_sd.csv")

    print("\n========== Final Results ==========")
    print(summary.to_string())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()