"""Offline assets for smoke tests: a tiny random Qwen3 model and a toy dataset.

Usage: ``python tests/tiny_assets.py OUTPUT_DIR`` writes ``OUTPUT_DIR/model`` and
``OUTPUT_DIR/train.jsonl``. Nothing is downloaded, so the whole training pipeline can
be exercised on CPU in about a minute.
"""

from __future__ import annotations

import json
import string
import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<unk>"]


def build_tokenizer() -> PreTrainedTokenizerFast:
    """Build a character-level tokenizer with a ChatML template."""
    vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
    for char in string.printable:
        vocab.setdefault(char, len(vocab))
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        unk_token="<unk>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=CHAT_TEMPLATE,
    )


def build_assets(output_dir: Path, num_questions: int = 16) -> tuple[Path, Path]:
    """Write the tiny model and dataset, returning their paths."""
    model_dir = output_dir / "model"
    tokenizer = build_tokenizer()
    config = AutoConfig.for_model(
        "qwen3",
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=None,
    )
    AutoModelForCausalLM.from_config(config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    data_path = output_dir / "train.jsonl"
    rows = [{"prompt": f"What is {i} + {i}?", "solution": str(2 * i)} for i in range(num_questions)]
    data_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return model_dir, data_path


if __name__ == "__main__":
    MODEL_DIR, DATA_PATH = build_assets(Path(sys.argv[1]))
    print(f"model: {MODEL_DIR}\ndataset: {DATA_PATH}")
