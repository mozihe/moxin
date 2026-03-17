"""
C-Eval benchmark for MoXin models.

Evaluates on the C-Eval val set (52 subjects) using next-token logits
over A/B/C/D. Supports base SFT model and LoRA-augmented model.

Usage:
    # SFT model
    python -m test.ceval_bench --ckpt_name sft02.pth

    # LoRA model
    python -m test.ceval_bench --ckpt_name sft02.pth --lora_path out/moxin-lora.pt

    # With few-shot
    python -m test.ceval_bench --ckpt_name sft02.pth --few_shot 5
"""

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.lora import LoRAInjector, find_linear_targets
from model.moxin_model import MoXinModel

CATEGORY_MAP = {
    "STEM": [
        "advanced_mathematics", "college_chemistry", "college_physics",
        "computer_architecture", "computer_network", "discrete_mathematics",
        "electrical_engineer", "high_school_biology", "high_school_chemistry",
        "high_school_mathematics", "high_school_physics", "metrology_engineer",
        "middle_school_biology", "middle_school_chemistry",
        "middle_school_mathematics", "middle_school_physics",
        "operating_system", "probability_and_statistics", "veterinary_medicine",
    ],
    "Social Science": [
        "business_administration", "college_economics", "education_science",
        "environmental_impact_assessment_engineer", "fire_engineer",
        "high_school_geography", "high_school_politics", "law", "logic",
        "mao_zedong_thought", "marxism", "modern_chinese_history",
        "professional_tour_guide", "sports_science", "tax_accountant",
        "teacher_qualification", "urban_and_rural_planner",
    ],
    "Humanities": [
        "art_studies", "chinese_language_and_literature", "high_school_chinese",
        "ideological_and_moral_cultivation", "legal_professional",
    ],
    "Other": [
        "accountant", "basic_medicine", "civil_servant", "clinical_medicine",
        "college_programming", "plant_protection", "physician",
    ],
}

SUBJECT_TO_CATEGORY = {}
for cat, subjects in CATEGORY_MAP.items():
    for s in subjects:
        SUBJECT_TO_CATEGORY[s] = cat

CHOICES = ["A", "B", "C", "D"]


def format_question(row, include_answer=False):
    question = row["question"]
    options = "\n".join(f"{ch}. {row[ch]}" for ch in CHOICES)
    text = f"{question}\n{options}"
    if include_answer:
        text += f"\n答案：{row['answer']}"
    else:
        text += "\n答案："
    return text


def build_prompt(subject_name, row, dev_rows=None, few_shot=0):
    """Build evaluation prompt with optional few-shot examples from dev set."""
    header = f"以下是关于{subject_name}的单项选择题，请直接给出正确答案的选项。\n\n"

    examples = ""
    if dev_rows and few_shot > 0:
        for i, dev_row in enumerate(dev_rows[:few_shot]):
            examples += format_question(dev_row, include_answer=True) + "\n\n"

    question = format_question(row, include_answer=False)
    return header + examples + question


def load_model(args):
    config = MoXinConfig()
    tokenizer = AutoTokenizer.from_pretrained("tokenizer/moxin_tokenizer")

    checkpoint = Path(args.out_dir) / args.ckpt_name
    if not checkpoint.is_file():
        print(f"Error: checkpoint not found: {checkpoint}")
        sys.exit(1)

    state_dict = torch.load(checkpoint, map_location="cpu")
    model = MoXinModel(config)
    filtered = {k: v for k, v in state_dict.items() if "mask" not in k}
    model.load_state_dict(filtered, strict=False)

    injector = None
    if args.lora_path and os.path.isfile(args.lora_path):
        injector = LoRAInjector(model)
        targets = find_linear_targets(model, args.lora_patterns)
        injector.attach(
            targets,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=0.0,
            fan_in_fan_out=False,
        )
        lora_sd = torch.load(args.lora_path, map_location="cpu")
        injector.load_lora_state_dict(lora_sd, strict=False)
        if args.merge:
            injector.merge_all()
        print(f"  LoRA loaded: {args.lora_path}  ({len(targets)} targets)")

    device = torch.device(args.device)
    model = model.eval().to(device)
    return model, tokenizer, config, device


@torch.inference_mode()
def predict_choice(model, tokenizer, device, prompt, choice_ids, max_seq_len):
    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    chat_text = chat_text[-max_seq_len:]
    input_ids = tokenizer(chat_text)["input_ids"]
    input_ids = torch.tensor(input_ids, device=device).unsqueeze(0)

    logits, _, _ = model(input_ids)
    last_logits = logits[0, -1, :]
    choice_logits = last_logits[choice_ids]
    pred_idx = choice_logits.argmax().item()
    return CHOICES[pred_idx]


SUBJECT_ZH = {
    "advanced_mathematics": "高等数学",
    "college_chemistry": "大学化学",
    "college_physics": "大学物理",
    "computer_architecture": "计算机组成",
    "computer_network": "计算机网络",
    "discrete_mathematics": "离散数学",
    "electrical_engineer": "电气工程师",
    "high_school_biology": "高中生物",
    "high_school_chemistry": "高中化学",
    "high_school_mathematics": "高中数学",
    "high_school_physics": "高中物理",
    "metrology_engineer": "计量工程师",
    "middle_school_biology": "初中生物",
    "middle_school_chemistry": "初中化学",
    "middle_school_mathematics": "初中数学",
    "middle_school_physics": "初中物理",
    "operating_system": "操作系统",
    "probability_and_statistics": "概率统计",
    "veterinary_medicine": "兽医学",
    "business_administration": "工商管理",
    "college_economics": "大学经济学",
    "education_science": "教育学",
    "environmental_impact_assessment_engineer": "环境影响评价工程师",
    "fire_engineer": "消防工程师",
    "high_school_geography": "高中地理",
    "high_school_politics": "高中政治",
    "law": "法学",
    "logic": "逻辑学",
    "mao_zedong_thought": "毛泽东思想",
    "marxism": "马克思主义",
    "modern_chinese_history": "近代史",
    "professional_tour_guide": "导游资格",
    "sports_science": "体育学",
    "tax_accountant": "税务师",
    "teacher_qualification": "教师资格",
    "urban_and_rural_planner": "城乡规划师",
    "art_studies": "艺术学",
    "chinese_language_and_literature": "中国语言文学",
    "high_school_chinese": "高中语文",
    "ideological_and_moral_cultivation": "思想道德修养",
    "legal_professional": "法律职业资格",
    "accountant": "注册会计师",
    "basic_medicine": "基础医学",
    "civil_servant": "公务员",
    "clinical_medicine": "临床医学",
    "college_programming": "大学编程",
    "plant_protection": "植物保护",
    "physician": "医师资格",
}


def run_eval(args):
    print("=" * 60)
    print("  C-Eval Benchmark")
    print("=" * 60)
    print(f"  Checkpoint : {args.out_dir}/{args.ckpt_name}")
    print(f"  LoRA       : {args.lora_path or 'none'}")
    print(f"  Device     : {args.device}")
    print(f"  Few-shot   : {args.few_shot}")
    print()

    model, tokenizer, config, device = load_model(args)

    choice_ids = [
        tokenizer.encode(ch, add_special_tokens=False)[0] for ch in CHOICES
    ]

    print("Loading C-Eval dataset …")
    all_subjects = list(SUBJECT_TO_CATEGORY.keys())
    if args.subjects:
        all_subjects = [s for s in all_subjects if s in args.subjects]

    subject_acc = {}
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    total_correct = 0
    total_count = 0

    for subj in all_subjects:
        zh_name = SUBJECT_ZH.get(subj, subj)
        try:
            val_path = hf_hub_download(
                "ceval/ceval-exam",
                f"{subj}/val-00000-of-00001.parquet",
                repo_type="dataset",
            )
            val_df = pd.read_parquet(val_path)
        except Exception as e:
            print(f"  [SKIP] {zh_name} ({subj}): {e}")
            continue

        if len(val_df) == 0:
            continue

        dev_rows = None
        if args.few_shot > 0:
            try:
                dev_path = hf_hub_download(
                    "ceval/ceval-exam",
                    f"{subj}/dev-00000-of-00001.parquet",
                    repo_type="dataset",
                )
                dev_rows = pd.read_parquet(dev_path).to_dict("records")
            except Exception:
                pass

        correct = 0
        count = len(val_df)

        for _, row in val_df.iterrows():
            prompt = build_prompt(zh_name, row, dev_rows, args.few_shot)
            pred = predict_choice(
                model, tokenizer, device, prompt, choice_ids, config.max_seq_len
            )
            if pred == row["answer"]:
                correct += 1

        acc = correct / count if count > 0 else 0.0
        subject_acc[subj] = (correct, count, acc)
        cat = SUBJECT_TO_CATEGORY.get(subj, "Other")
        cat_correct[cat] += correct
        cat_total[cat] += count
        total_correct += correct
        total_count += count

        print(f"  {zh_name:<16s}  {correct:>3d}/{count:<3d}  acc={acc:.1%}")

    print()
    print("-" * 48)
    print("  Category Results")
    print("-" * 48)
    for cat in ["STEM", "Social Science", "Humanities", "Other"]:
        c, t = cat_correct[cat], cat_total[cat]
        a = c / t if t > 0 else 0.0
        print(f"  {cat:<20s}  {c:>4d}/{t:<4d}  acc={a:.1%}")

    overall = total_correct / total_count if total_count > 0 else 0.0
    print("-" * 48)
    print(f"  {'Overall':<20s}  {total_correct:>4d}/{total_count:<4d}  acc={overall:.1%}")
    print("=" * 60)

    return overall


def main():
    parser = argparse.ArgumentParser(description="C-Eval Benchmark for MoXin")
    parser.add_argument("--out_dir", default="out", type=str)
    parser.add_argument("--ckpt_name", default="sft02.pth", type=str)
    parser.add_argument("--lora_path", default=None, type=str)
    parser.add_argument("--lora_rank", default=16, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_patterns", nargs="*", default=None)
    parser.add_argument("--merge", action="store_true", default=False)
    parser.add_argument("--few_shot", default=0, type=int, help="Number of few-shot examples from dev set (0=zero-shot)")
    parser.add_argument("--subjects", nargs="*", default=None, help="Only eval these subjects (default: all)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
