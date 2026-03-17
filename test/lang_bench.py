"""
Chinese language ability benchmark for MoXin models.

Measures:
  1. Perplexity on Chinese text passages (lower = better language modeling)
  2. Generation quality: vocabulary diversity, repetition, coherence

Usage:
    python -u -m test.lang_bench --ckpt_name sft02.pth
    python -u -m test.lang_bench --ckpt_name sft02.pth --lora_path out/moxin-lora.pt
    python -u -m test.lang_bench --ckpt_name sft02.pth --text_file my_corpus.txt
"""

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.lora import LoRAInjector, find_linear_targets
from model.moxin_model import MoXinModel

# ---------------------------------------------------------------------------
# Built-in Chinese passages for perplexity evaluation (diverse domains)
# ---------------------------------------------------------------------------
EVAL_PASSAGES = [
    # Science
    "光合作用是植物利用太阳光能将二氧化碳和水转化为有机物并释放氧气的过程。"
    "这一过程主要在叶绿体中进行，分为光反应和暗反应两个阶段。"
    "光反应发生在类囊体膜上，利用光能分解水分子产生氧气和还原性辅酶。"
    "暗反应则在叶绿体基质中进行，利用光反应的产物将二氧化碳固定为有机物。",

    # History
    "丝绸之路是古代连接中国与西方的重要商业贸易通道。"
    "这条路线起源于西汉时期，张骞出使西域后逐渐形成。"
    "商人们沿着这条道路运输丝绸、瓷器、茶叶等商品到中亚和欧洲。"
    "同时，西方的玻璃、宝石和香料也通过丝绸之路传入中国。"
    "丝绸之路不仅促进了经济交流，还推动了文化和技术的传播。",

    # Literature
    "明月几时有，把酒问青天。不知天上宫阙，今夕是何年。"
    "我欲乘风归去，又恐琼楼玉宇，高处不胜寒。"
    "起舞弄清影，何似在人间。转朱阁，低绮户，照无眠。"
    "不应有恨，何事长向别时圆。人有悲欢离合，月有阴晴圆缺，此事古难全。"
    "但愿人长久，千里共婵娟。",

    # Daily life
    "每天早晨起床后，我会先喝一杯温水，然后花十分钟做简单的拉伸运动。"
    "早餐通常是一碗粥配上一个鸡蛋和一些蔬菜。"
    "吃完早餐后收拾好桌面，背上书包出门。"
    "路上大概需要二十分钟，我喜欢戴着耳机听播客。",

    # Technology
    "深度学习是机器学习的一个分支，通过构建多层神经网络来学习数据的层次化表示。"
    "卷积神经网络在图像识别领域取得了巨大成功，而循环神经网络则擅长处理序列数据。"
    "近年来，基于注意力机制的Transformer架构成为自然语言处理的主流方法。"
    "大规模预训练语言模型展现出了强大的文本理解和生成能力。",

    # Geography
    "长江发源于青藏高原的唐古拉山脉，全长约六千三百公里，是中国最长的河流。"
    "长江流经青海、西藏、四川、云南、重庆、湖北、湖南、江西、安徽、江苏、上海等省市。"
    "三峡大坝是世界上规模最大的水电站，位于湖北省宜昌市。"
    "长江流域是中国经济最发达的区域之一，养育了全国三分之一的人口。",

    # Philosophy
    "孔子认为仁是做人的根本，主张以仁爱之心对待他人。"
    "他提出了己所不欲勿施于人的道德准则，强调个人修养和社会和谐。"
    "在教育方面，孔子倡导有教无类，认为每个人都应该有受教育的机会。"
    "他的思想对中国文化产生了深远影响，被后世尊为至圣先师。",

    # Economics
    "市场经济通过供给和需求的关系来调节商品的价格和产量。"
    "当某种商品供不应求时，价格会上涨，促使生产者增加产量。"
    "反之，当供过于求时，价格会下降，生产者则会减少生产。"
    "政府通过财政政策和货币政策来宏观调控经济运行。",
]

# ---------------------------------------------------------------------------
# Diverse prompts for generation quality evaluation
# ---------------------------------------------------------------------------
GEN_PROMPTS = [
    "请用一段话介绍你自己。",
    "春天来了，描写一下你眼中的春天。",
    "为什么读书很重要？",
    "如果你能穿越到古代，你想去哪个朝代？",
    "请写一首关于月亮的短诗。",
    "描述一下你最喜欢的一道菜。",
    "你觉得人工智能会取代人类的工作吗？",
    "给一个正在学习编程的初学者一些建议。",
    "用简单的话解释一下什么是黑洞。",
    "写一个关于友情的小故事开头。",
]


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


# ========================== Perplexity ==========================

@torch.inference_mode()
def compute_perplexity(model, tokenizer, device, passages, max_seq_len):
    """Compute per-token perplexity over a list of text passages."""
    total_nll = 0.0
    total_tokens = 0

    for passage in passages:
        ids = tokenizer(passage, add_special_tokens=False)["input_ids"]
        if len(ids) < 2:
            continue
        ids = ids[:max_seq_len]
        input_ids = torch.tensor(ids, device=device).unsqueeze(0)

        logits, _, _ = model(input_ids)
        # shift: predict token[i+1] from position[i]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        n = shift_labels.numel()
        total_nll += loss.item()
        total_tokens += n

    avg_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(avg_nll)
    return ppl, total_tokens


# ====================== Generation Quality ======================

@torch.inference_mode()
def generate_response(model, tokenizer, config, device, prompt, max_new=256, temperature=0.85, top_p=0.85):
    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )[-config.max_seq_len:]
    input_ids = tokenizer(chat_text)["input_ids"]
    input_ids = torch.tensor(input_ids, device=device).unsqueeze(0)

    output = model.generate(
        input_ids,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        stream=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = output[0, input_ids.size(1):].tolist()
    if tokenizer.eos_token_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(tokenizer.eos_token_id)]
    return tokenizer.decode(gen_ids, skip_special_tokens=True), gen_ids


def ngrams(tokens, n):
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(all_token_lists, n):
    """Distinct-N: ratio of unique n-grams to total n-grams across all responses."""
    total = []
    for tokens in all_token_lists:
        total.extend(ngrams(tokens, n))
    if not total:
        return 0.0
    return len(set(total)) / len(total)


def repetition_ratio(tokens, n=4):
    """Fraction of n-grams that appear more than once within a single response."""
    grams = ngrams(tokens, n)
    if not grams:
        return 0.0
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return repeated / len(grams)


def eval_generation(model, tokenizer, config, device, prompts, max_new=256):
    all_gen_ids = []
    all_texts = []
    total_rep = 0.0

    for prompt in prompts:
        text, gen_ids = generate_response(model, tokenizer, config, device, prompt, max_new)
        all_gen_ids.append(gen_ids)
        all_texts.append(text)
        total_rep += repetition_ratio(gen_ids)

    avg_len = sum(len(g) for g in all_gen_ids) / max(len(all_gen_ids), 1)
    d1 = distinct_n(all_gen_ids, 1)
    d2 = distinct_n(all_gen_ids, 2)
    d3 = distinct_n(all_gen_ids, 3)
    avg_rep = total_rep / max(len(prompts), 1)
    empty_rate = sum(1 for g in all_gen_ids if len(g) == 0) / max(len(all_gen_ids), 1)

    return {
        "avg_length": avg_len,
        "distinct_1": d1,
        "distinct_2": d2,
        "distinct_3": d3,
        "avg_repetition": avg_rep,
        "empty_rate": empty_rate,
        "responses": list(zip(prompts, all_texts)),
    }


# ========================== Main ==========================

def run_eval(args):
    print("=" * 60)
    print("  Language Ability Benchmark")
    print("=" * 60)
    print(f"  Checkpoint : {args.out_dir}/{args.ckpt_name}")
    print(f"  LoRA       : {args.lora_path or 'none'}")
    print(f"  Device     : {args.device}")
    print()

    model, tokenizer, config, device = load_model(args)

    # --- Perplexity ---
    passages = EVAL_PASSAGES
    if args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if paragraphs:
            passages = paragraphs
            print(f"  Loaded {len(passages)} passages from {args.text_file}")

    print("  [1/2] Computing perplexity …")
    ppl, n_tokens = compute_perplexity(model, tokenizer, device, passages, config.max_seq_len)

    print()
    print("-" * 48)
    print("  Perplexity (困惑度)")
    print("-" * 48)
    print(f"    Passages    : {len(passages)}")
    print(f"    Tokens      : {n_tokens}")
    print(f"    Perplexity  : {ppl:.2f}")
    ppl_note = "越低越好，表示模型对中文文本的预测能力越强"
    print(f"    ({ppl_note})")

    # --- Generation Quality ---
    print()
    print(f"  [2/2] Evaluating generation quality ({len(GEN_PROMPTS)} prompts) …")
    gen = eval_generation(model, tokenizer, config, device, GEN_PROMPTS, max_new=args.max_new_tokens)

    print()
    print("-" * 48)
    print("  Generation Quality (生成质量)")
    print("-" * 48)
    print(f"    Avg Length (tokens) : {gen['avg_length']:.1f}")
    print(f"    Distinct-1         : {gen['distinct_1']:.3f}")
    print(f"    Distinct-2         : {gen['distinct_2']:.3f}")
    print(f"    Distinct-3         : {gen['distinct_3']:.3f}")
    print(f"    Avg Repetition     : {gen['avg_repetition']:.3f}")
    print(f"    Empty Rate         : {gen['empty_rate']:.1%}")
    print()
    print("    Distinct-N: 词汇多样性，越高越好 (1.0=完全不重复)")
    print("    Repetition: 4-gram 重复率，越低越好")

    if args.show_responses:
        print()
        print("-" * 48)
        print("  Sample Responses")
        print("-" * 48)
        for prompt, resp in gen["responses"]:
            print(f"  Q: {prompt}")
            preview = resp[:200] + ("…" if len(resp) > 200 else "")
            print(f"  A: {preview}")
            print()

    print("=" * 60)
    return ppl, gen


def main():
    parser = argparse.ArgumentParser(description="Language Ability Benchmark for MoXin")
    parser.add_argument("--out_dir", default="out", type=str)
    parser.add_argument("--ckpt_name", default="sft02.pth", type=str)
    parser.add_argument("--lora_path", default=None, type=str)
    parser.add_argument("--lora_rank", default=16, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_patterns", nargs="*", default=None)
    parser.add_argument("--merge", action="store_true", default=False)
    parser.add_argument("--text_file", default=None, type=str, help="Custom text file for perplexity (paragraphs separated by blank lines)")
    parser.add_argument("--max_new_tokens", default=256, type=int)
    parser.add_argument("--show_responses", action="store_true", default=False, help="Print generated responses")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
