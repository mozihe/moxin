"""
Vision-Language quality benchmark for MoXin VLM.

Samples image-question pairs from the SFT dataset, generates answers,
and compares with ground truth using multiple metrics.

Usage:
    python -u -m test.vlm_bench
    python -u -m test.vlm_bench --ckpt_name sft_vlm.pth --num_samples 50
    python -u -m test.vlm_bench --show_responses
"""

import argparse
import io
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.moxin_vlm_model import MoXinVLM


# ========================== Model Loading ==========================

def load_model(args):
    config = MoXinConfig()
    tokenizer = AutoTokenizer.from_pretrained("tokenizer/moxin_tokenizer")

    checkpoint = Path(args.out_dir) / args.ckpt_name
    if not checkpoint.is_file():
        print(f"Error: checkpoint not found: {checkpoint}")
        sys.exit(1)

    model = MoXinVLM(config)
    state_dict = torch.load(checkpoint, map_location="cpu")
    filtered = {k: v for k, v in state_dict.items() if "mask" not in k}
    model.load_state_dict(filtered, strict=False)

    device = torch.device(args.device)
    model = model.eval().to(device)
    return model, tokenizer, config, device


# ========================== Generation ==========================

@torch.inference_mode()
def generate_answer(model, tokenizer, config, device, image, question, max_new=256):
    image_token = model.image_special_token
    content = f"{image_token}\n{question}"
    messages = [{"role": "user", "content": content}]
    chat_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )[-config.max_seq_len - 1:]
    input_ids = tokenizer(chat_prompt)["input_ids"]
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)

    pixel = MoXinVLM.image2tensor(image, model.processor).to(device).unsqueeze(0)

    outputs = model.generate(
        input_tensor,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new,
        temperature=0.1,
        top_p=0.9,
        stream=True,
        pad_token_id=tokenizer.pad_token_id,
        pixel_tensors=pixel,
    )
    answer = ""
    for y in outputs:
        answer = tokenizer.decode(y[0].tolist(), skip_special_tokens=True)
    return answer


# ========================== Metrics ==========================

def char_overlap(pred: str, ref: str) -> float:
    if not ref:
        return 0.0
    pred_chars = set(pred)
    ref_chars = set(ref)
    if not ref_chars:
        return 0.0
    return len(pred_chars & ref_chars) / len(ref_chars)


def ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(all_token_lists, n):
    total = []
    for tokens in all_token_lists:
        total.extend(ngrams(tokens, n))
    if not total:
        return 0.0
    return len(set(total)) / len(total)


def repetition_ratio(tokens, n=4):
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(grams)


def bleu_1(pred_tokens, ref_tokens):
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_counts = Counter(ref_tokens)
    clipped = 0
    for tok in set(pred_tokens):
        clipped += min(pred_tokens.count(tok), ref_counts.get(tok, 0))
    precision = clipped / len(pred_tokens)
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(pred_tokens), 1)))
    return bp * precision


# ========================== Dataset Sampling ==========================

def load_samples(data_path, num_samples, seed):
    table = pq.read_table(data_path)
    total = len(table)
    rng = random.Random(seed)
    indices = rng.sample(range(total), min(num_samples, total))

    samples = []
    for idx in indices:
        convs = json.loads(table["conversations"][idx].as_py())
        image_bytes = table["image_bytes"][idx].as_py()

        question, reference = None, None
        for turn in convs:
            if turn["role"] == "user":
                question = turn["content"].replace("<image>", "").strip()
            elif turn["role"] == "assistant":
                reference = turn["content"]

        if question and reference and image_bytes:
            try:
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                samples.append((image, question, reference))
            except Exception:
                continue

    return samples


# ========================== Main Eval ==========================

def run_eval(args):
    print("=" * 60)
    print("  VLM Quality Benchmark")
    print("=" * 60)
    print(f"  Checkpoint : {args.out_dir}/{args.ckpt_name}")
    print(f"  Data       : {args.data_path}")
    print(f"  Samples    : {args.num_samples}")
    print(f"  Device     : {args.device}")
    print(f"  Seed       : {args.seed}")
    print()

    model, tokenizer, config, device = load_model(args)

    print("  Loading samples …")
    samples = load_samples(args.data_path, args.num_samples, args.seed)
    print(f"  Loaded {len(samples)} valid samples")
    print()

    results = []
    all_pred_ids = []
    total_overlap = 0.0
    total_bleu = 0.0
    total_rep = 0.0

    for i, (image, question, reference) in enumerate(samples):
        prediction = generate_answer(
            model, tokenizer, config, device, image, question, args.max_new_tokens
        )
        pred_ids = tokenizer(prediction, add_special_tokens=False)["input_ids"]
        ref_ids = tokenizer(reference, add_special_tokens=False)["input_ids"]
        all_pred_ids.append(pred_ids)

        co = char_overlap(prediction, reference)
        b1 = bleu_1(pred_ids, ref_ids)
        rr = repetition_ratio(pred_ids)
        total_overlap += co
        total_bleu += b1
        total_rep += rr

        results.append((question, reference, prediction, co, b1))
        print(f"  [{i + 1:>3d}/{len(samples)}]  CharOverlap={co:.2f}  BLEU-1={b1:.2f}  len={len(pred_ids)}", flush=True)

    n = max(len(samples), 1)
    avg_overlap = total_overlap / n
    avg_bleu = total_bleu / n
    avg_rep = total_rep / n
    avg_len = sum(len(g) for g in all_pred_ids) / max(len(all_pred_ids), 1)
    d1 = distinct_n(all_pred_ids, 1)
    d2 = distinct_n(all_pred_ids, 2)
    d3 = distinct_n(all_pred_ids, 3)
    empty_rate = sum(1 for g in all_pred_ids if len(g) == 0) / n

    print()
    print("=" * 60)
    print("  Results")
    print("=" * 60)
    print(f"    Samples            : {len(samples)}")
    print(f"    Avg CharOverlap    : {avg_overlap:.3f}   (字符重叠率，越高=越贴近参考)")
    print(f"    Avg BLEU-1         : {avg_bleu:.3f}   (词级精确度，越高越好)")
    print(f"    Avg Length (tokens): {avg_len:.1f}")
    print(f"    Distinct-1         : {d1:.3f}   (词汇多样性)")
    print(f"    Distinct-2         : {d2:.3f}")
    print(f"    Distinct-3         : {d3:.3f}")
    print(f"    Avg Repetition     : {avg_rep:.3f}   (4-gram重复率，越低越好)")
    print(f"    Empty Rate         : {empty_rate:.1%}")
    print("=" * 60)

    if args.show_responses:
        print()
        print("-" * 60)
        print("  Sample Responses")
        print("-" * 60)
        for q, ref, pred, co, b1 in results[:args.show_count]:
            print(f"  Q: {q[:80]}")
            print(f"  R: {ref[:120]}{'…' if len(ref) > 120 else ''}")
            print(f"  P: {pred[:120]}{'…' if len(pred) > 120 else ''}")
            print(f"     CharOverlap={co:.2f}  BLEU-1={b1:.2f}")
            print()

    return {
        "char_overlap": avg_overlap,
        "bleu_1": avg_bleu,
        "avg_len": avg_len,
        "distinct_1": d1,
        "distinct_2": d2,
        "distinct_3": d3,
        "repetition": avg_rep,
        "empty_rate": empty_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="VLM Quality Benchmark for MoXin")
    parser.add_argument("--out_dir", default="out", type=str)
    parser.add_argument("--ckpt_name", default="sft_vlm.pth", type=str)
    parser.add_argument("--data_path", default="dataset/data/sft_vlm_data.parquet", type=str)
    parser.add_argument("--num_samples", default=30, type=int, help="Number of samples to evaluate")
    parser.add_argument("--max_new_tokens", default=256, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--show_responses", action="store_true", default=False)
    parser.add_argument("--show_count", default=10, type=int, help="Number of responses to show")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
