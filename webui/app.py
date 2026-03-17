import argparse
import base64
import io
import json
import os
import sys
import threading
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from flask import Flask, Response, jsonify, render_template, request
from PIL import Image
from transformers import AutoTokenizer

from config.moxin_config import MoXinConfig
from model.lora import LoRAInjector, find_linear_targets
from model.moxin_model import MoXinModel
from model.moxin_vlm_model import MoXinVLM

app = Flask(__name__)


def parse_patterns(raw: str) -> Optional[List[str]]:
    if not raw:
        return None
    patterns = [item.strip() for item in raw.replace(",", " ").split() if item.strip()]
    return patterns or None


class ChatService:

    def __init__(self, args):
        self.args = args
        self.config = MoXinConfig()
        self.tokenizer = AutoTokenizer.from_pretrained("tokenizer/moxin_tokenizer")
        self.llm_model = None
        self.vlm_model = None
        self.injector = None
        self.device = None
        self.lock = threading.Lock()
        self.llm_ready = False
        self.vlm_ready = False
        self.error_message = None

    def load_models(self):
        args = self.args
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable, please switch device to cpu.")
        self.device = torch.device(args.device)
        self._load_llm(args)
        self._load_vlm(args)

    def _load_llm(self, args):
        checkpoint = Path(args.out_dir) / args.base_ckpt_name
        if not checkpoint.is_file():
            print(f"[WebUI] LLM checkpoint not found: {checkpoint}, skipping")
            return

        state_dict = torch.load(checkpoint, map_location="cpu")
        model = MoXinModel(self.config)
        filtered = {k: v for k, v in state_dict.items() if "mask" not in k}
        model.load_state_dict(filtered, strict=False)

        injector = LoRAInjector(model)
        patterns = parse_patterns(" ".join(args.lora_patterns or []))
        targets = find_linear_targets(model, patterns)
        injector.attach(targets, rank=args.lora_rank, alpha=args.lora_alpha,
                        dropout=args.lora_dropout, fan_in_fan_out=False)

        if args.lora_path and os.path.isfile(args.lora_path):
            lora_sd = torch.load(args.lora_path, map_location="cpu")
            injector.load_lora_state_dict(lora_sd, strict=False)
            print(f"[WebUI] LoRA loaded: {args.lora_path}")

        if args.merge:
            injector.merge_all()

        self.llm_model = model.eval().to(self.device)
        self.injector = injector
        self.llm_ready = True
        print(f"[WebUI] LLM loaded: {checkpoint}")

    def _load_vlm(self, args):
        checkpoint = Path(args.out_dir) / args.vlm_ckpt_name
        if not checkpoint.is_file():
            print(f"[WebUI] VLM checkpoint not found: {checkpoint}, skipping")
            return

        model = MoXinVLM(self.config)
        state_dict = torch.load(checkpoint, map_location="cpu")
        filtered = {k: v for k, v in state_dict.items() if "mask" not in k}
        model.load_state_dict(filtered, strict=False)

        self.vlm_model = model.eval().to(self.device)
        self.vlm_ready = True
        print(f"[WebUI] VLM loaded: {checkpoint}")

    # ── LLM: 与 base_chat.py / lora_test.py 完全对齐 ──

    def _build_llm_inputs(self, messages, prompt, history_rounds):
        if history_rounds > 0:
            messages = messages[-(history_rounds * 2):]
        else:
            messages = []
        messages = list(messages)
        messages.append({"role": "user", "content": prompt})
        chat_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )[-self.config.max_seq_len - 1:]
        input_ids = self.tokenizer(chat_prompt)["input_ids"]
        return torch.tensor(input_ids, device=self.device).unsqueeze(0), messages

    def generate_llm_stream(self, prompt, messages, temperature, top_p, history_rounds, max_new_tokens):
        if not self.llm_ready:
            yield json.dumps({"error": "LLM 模型未加载"}) + "\n"
            return

        with self.lock:
            inputs, next_messages = self._build_llm_inputs(
                messages, prompt.strip(), int(history_rounds)
            )
            outputs = self.llm_model.generate(
                inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                stream=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            answer = ""
            history_idx = 0
            for tokens in outputs:
                answer = self.tokenizer.decode(
                    tokens[0].tolist(), skip_special_tokens=True
                )
                history_idx = len(answer)
                yield json.dumps({"token": answer, "done": False}) + "\n"

        next_messages.append({"role": "assistant", "content": answer})
        yield json.dumps({"token": answer, "done": True, "messages": next_messages}) + "\n"

    # ── VLM ──

    def _build_vlm_inputs(self, prompt):
        image_token = self.vlm_model.image_special_token
        full_prompt = f"{image_token}\n{prompt}"
        messages = [{"role": "user", "content": full_prompt}]
        chat_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )[-self.config.max_seq_len - 1:]
        input_ids = self.tokenizer(chat_prompt)["input_ids"]
        return torch.tensor(input_ids, device=self.device).unsqueeze(0)

    def _decode_image(self, image_b64: str) -> Image.Image:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw = base64.b64decode(image_b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def generate_vlm_stream(self, prompt, image_b64, temperature, top_p, max_new_tokens):
        if not self.vlm_ready:
            yield json.dumps({"error": "VLM 模型未加载"}) + "\n"
            return
        if not image_b64:
            yield json.dumps({"error": "VLM 模式需要上传图片"}) + "\n"
            return

        try:
            image = self._decode_image(image_b64)
        except Exception as e:
            yield json.dumps({"error": f"图片解析失败: {e}"}) + "\n"
            return

        with self.lock:
            input_tensor = self._build_vlm_inputs(prompt.strip())
            pixel = MoXinVLM.image2tensor(
                image, self.vlm_model.processor
            ).to(self.device).unsqueeze(0)

            outputs = self.vlm_model.generate(
                input_tensor,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                stream=True,
                pad_token_id=self.tokenizer.pad_token_id,
                pixel_tensors=pixel,
            )
            answer = ""
            for tokens in outputs:
                answer = self.tokenizer.decode(
                    tokens[0].tolist(), skip_special_tokens=True
                )
                yield json.dumps({"token": answer, "done": False}) + "\n"

        yield json.dumps({"token": answer, "done": True, "messages": []}) + "\n"


service: Optional[ChatService] = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def api_status():
    return jsonify({
        "llm_ready": service.llm_ready if service else False,
        "vlm_ready": service.vlm_ready if service else False,
        "error": service.error_message if service else "Service not initialized",
        "defaults": {
            "temperature": service.args.temperature,
            "top_p": service.args.top_p,
            "history_rounds": service.args.history_cnt,
            "max_new_tokens": service.args.max_new_tokens,
        } if service else {},
    })


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True)
    mode = data.get("mode", "llm")
    prompt = data.get("prompt", "")
    temperature = data.get("temperature", service.args.temperature)
    top_p = data.get("top_p", service.args.top_p)
    max_new_tokens = data.get("max_new_tokens", service.args.max_new_tokens)

    if not prompt or not prompt.strip():
        return Response("data: {}\n\n", mimetype="text/event-stream")

    def event_stream():
        if mode == "vlm":
            image_b64 = data.get("image", "")
            gen = service.generate_vlm_stream(
                prompt, image_b64, temperature, top_p, max_new_tokens
            )
        else:
            messages = data.get("messages", [])
            history_rounds = data.get("history_rounds", service.args.history_cnt)
            gen = service.generate_llm_stream(
                prompt, messages, temperature, top_p, history_rounds, max_new_tokens
            )
        for chunk in gen:
            yield f"data: {chunk}\n\n"

    return Response(event_stream(), mimetype="text/event-stream")


def build_parser():
    parser = argparse.ArgumentParser(description="MoXin Chat WebUI (LLM + VLM)")
    parser.add_argument("--out_dir", default="out", type=str)
    parser.add_argument("--base_ckpt_name", default="sft02.pth", type=str)
    parser.add_argument("--vlm_ckpt_name", default="sft_vlm.pth", type=str)
    parser.add_argument("--lora_path", default="out/moxin-lora.pt", type=str)
    parser.add_argument("--lora_rank", default=16, type=int)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.0, type=float)
    parser.add_argument("--lora_patterns", nargs="*", default=None)
    parser.add_argument("--merge", action="store_true", default=False)
    parser.add_argument("--temperature", default=0.85, type=float)
    parser.add_argument("--top_p", default=0.85, type=float)
    parser.add_argument("--history_cnt", default=0, type=int)
    parser.add_argument("--max_new_tokens", default=512, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str)
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=7860, type=int)
    parser.add_argument("--debug", action="store_true", default=False)
    return parser


def main():
    global service
    args = build_parser().parse_args()

    service = ChatService(args)
    try:
        service.load_models()
    except Exception as exc:
        service.error_message = str(exc)
        print(f"[WebUI] Model load failed: {exc}")

    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
