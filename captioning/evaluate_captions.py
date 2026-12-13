from pathlib import Path
import os
import csv
import json
import argparse
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser(description="LLM-based caption evaluation")
parser.add_argument("--csv_path", type=Path, required=True, help="Path to predictions CSV")
parser.add_argument("--batch_size", type=int, default=4)
args = parser.parse_args()

CSV_PATH = args.csv_path.expanduser().resolve()
OUTPUT_PATH = CSV_PATH.with_name(f"{CSV_PATH.stem}_evaluated.csv")

if not CSV_PATH.is_file():
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

MODEL = "Qwen/Qwen2.5-7B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
model.eval()

PROMPT = """
You are evaluating the factual consistency of generated gastrointestinal endoscopy captions against reference captions.

Compare the clinical and visual content, including anatomical location, abnormalities, clinical findings, presence or absence of findings, instruments, and descriptive attributes such as color, number, and spatial location.

Evaluate semantic meaning rather than exact wording. Important omissions should reduce the consistency score but should not be counted as contradictions. Explicit factual contradictions should reduce the consistency score and set contradiction to 1. Unsupported additional information should not automatically be treated as incorrect or contradictory.

Consistency Score:
- 2: The main clinical and anatomical information is preserved, without explicit factual contradictions or important omissions.
- 1: The caption is partially consistent but contains important omissions or minor factual discrepancies.
- 0: The caption contains major factual contradictions or fails to capture the main clinical content.

Contradiction:
- 0: No explicit factual contradiction is present.
- 1: At least one explicit factual contradiction is present.

Do not treat additional information as a contradiction solely because it is not mentioned in the reference. Preserve distinctions between confirmed, uncertain, and absent findings. If the reference is ambiguous, do not infer a contradiction from the ambiguous information.

Return only a valid JSON object with two integer fields: consistency_score and contradiction.
"""

@torch.inference_mode()
def evaluate_batch(pairs):
    texts = []

    for reference, prediction in pairs:
        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps({"reference": reference, "prediction": prediction}, ensure_ascii=False)}
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    inputs = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    responses = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    results = []
    for response in responses:
        start = response.index("{")
        end = response.rindex("}") + 1
        result = json.loads(response[start:end])
        assert result["consistency_score"] in [0, 1, 2]
        assert result["contradiction"] in [0, 1]
        results.append(result)

    return results


# Load predictions
df = pd.read_csv(CSV_PATH)
required = {"baseline", "seed", "image_id", "reference", "prediction"}
assert required.issubset(df.columns), f"Missing columns: {required - set(df.columns)}"
assert not df.duplicated(["baseline", "seed", "image_id"]).any()
assert not df[["reference", "prediction"]].isna().any().any()

fields = list(df.columns) + ["consistency_score", "contradiction"]
completed = set()
cache = {}

# Resume from existing results
if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
    previous = pd.read_csv(OUTPUT_PATH)
    for row in previous.itertuples(index=False):
        completed.add((row.baseline, row.seed, row.image_id))
        cache[(row.reference, row.prediction)] = {
            "consistency_score": row.consistency_score,
            "contradiction": row.contradiction
        }

print(f"Input: {CSV_PATH}")
print(f"Output: {OUTPUT_PATH}")
print(f"Total predictions: {len(df)}")
print(f"Already evaluated: {len(completed)}")

pending = [row for row in df.to_dict("records") if (row["baseline"], row["seed"], row["image_id"]) not in completed]

with OUTPUT_PATH.open("a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)

    if f.tell() == 0:
        writer.writeheader()

    with tqdm(total=len(df), initial=len(completed), desc="Evaluating captions") as pbar:
        for i in range(0, len(pending), args.batch_size):
            batch = pending[i:i + args.batch_size]
            pairs = [(row["reference"], row["prediction"]) for row in batch]
            missing = list(dict.fromkeys(pair for pair in pairs if pair not in cache))

            if missing:
                scores = evaluate_batch(missing)
                cache.update(zip(missing, scores))

            for row, pair in zip(batch, pairs):
                writer.writerow({**row, **cache[pair]})
                completed.add((row["baseline"], row["seed"], row["image_id"]))
                f.flush()

            pbar.update(len(batch))

# Calculate metrics for each seed
evaluated = pd.read_csv(OUTPUT_PATH)
metrics = ["consistency_score", "contradiction"]
by_seed = evaluated.groupby(["baseline", "seed"])[metrics].mean().reset_index()

print("\n========== RESULTS BY SEED ==========")
print(by_seed.to_string(index=False))

print("\n========== FINAL RESULTS ==========")
for baseline, group in by_seed.groupby("baseline"):
    print(f"\nBaseline {baseline} | Seeds: {len(group)}")
    print(f"Consistency Score: {group['consistency_score'].mean():.4f} ± {group['consistency_score'].std():.4f}")
    print(f"Contradiction Rate: {group['contradiction'].mean():.4f} ± {group['contradiction'].std():.4f}")

print(f"\nResults saved to: {OUTPUT_PATH}")