import json
import os
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import AutoTokenizer


def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            yield data['text']

def train_tokenizer():
    data_path = 'dataset/data/tokenizer_data.jsonl'
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    special_tokens = [
        "<|unk|>", "<|pad|>", "<|start|>", "<|end|>",
        "<|user|>", "<|assistant|>", "<|system|>"
    ]
    trainer = trainers.BpeTrainer(vocab_size=9600, special_tokens=special_tokens, show_progress=True, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(load_data(data_path), trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    for tok in special_tokens:
        assert tokenizer.token_to_id(tok) is not None, f"Missing token: {tok}"
    tokenizer_dir = "tokenizer/moxin_tokenizer"
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))
    tokenizer.model.save(tokenizer_dir)
    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": {
            str(tokenizer.token_to_id(tok)): {
                "content": tok,
                "lstrip": False,
                "normalized": False,
                "rstrip": False,
                "single_word": False,
                "special": True
            } for tok in special_tokens
        },
        "additional_special_tokens": ["<|user|>", "<|assistant|>", "<|system|>"],
        "bos_token": "<|start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|end|>",
        "legacy": True,
        "model_max_length": 32768,
        "pad_token": "<|pad|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "unk_token": "<|unk|>",
        "chat_template": "{% if messages[0]['role'] == 'system' %}{{'<|start|><|system|>' + messages[0]['content'] + '<|end|>' }}{% else %}{{'<|start|><|system|>你是 墨心，是一个人工智能助手。<|end|>'}}{% endif %}{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|start|><|user|>' + message['content'] +'<|end|>' }}{% elif message['role'] == 'assistant' %}{{ '<|start|><|assistant|>' + message['content'] +'<|end|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|start|><|assistant|>' }}{% endif %}"
    }
    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)


def eval_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("tokenizer/moxin_tokenizer")
    messages = [
        {"role": "system", "content": "你是 moxin，是一个人工智能助手。"},
        {"role": "user", "content": "你叫什么？"},
        {"role": "assistant", "content": "知道还问，我叫 moxin"}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False)
    print("Prompt 模板：\n" + prompt)

if __name__ == "__main__":
    train_tokenizer()
    eval_tokenizer()
