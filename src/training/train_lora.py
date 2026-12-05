"""Skrip fine-tuning LoRA/QLoRA pada base model compact (Qwen2.5-1.5B-Instruct) untuk B5 & A4.

Dirancang untuk berjalan:
- Otomatis 4-bit NF4 QLoRA di Google Colab T4 / Kaggle GPU (~3-5 menit untuk 70 sampel train.jsonl)
- Fallback FP32 LoRA jika dijalankan di CPU lokal.

Menyimpan bobot adapter & training_logs.json ke:
    experiments/models/lora_adapters/qwen25_1_5b_pkb_lora/
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml
from torch.utils.data import Dataset

from src.training.prepare_sft_data import prepare_sft_dataset


LOGGER = logging.getLogger("pkb_jatim.train_lora")


class SFTChatDataset(Dataset):
    """Dataset PyTorch sederhana dengan loss masking pada prompt (loss hanya pada respons assistant)."""

    def __init__(self, jsonl_path: Path, tokenizer: Any, max_seq_length: int = 1024) -> None:
        self.samples: list[dict[str, list[int]]] = []
        rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        for row in rows:
            msgs = row["messages"]
            prompt_msgs = msgs[:-1]
            full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

            full_ids = tokenizer(full_text, truncation=True, max_length=max_seq_length)["input_ids"]
            prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_seq_length)["input_ids"]

            labels = list(full_ids)
            prompt_len = min(len(prompt_ids), len(labels))
            for i in range(prompt_len):
                labels[i] = -100

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def _collate_pad(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad)
        attn_mask.append(x["attention_mask"] + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def train_lora(
    config_path: Path | str = "configs/ablations/a4_lora.yaml",
    epochs_override: int | None = None,
) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["training"]
    sft_path = Path(cfg["sft_output_path"])
    tr_sft_path = sft_path.parent / "sft_qlora_train.jsonl"
    val_sft_path = sft_path.parent / "sft_qlora_val.jsonl"
    if not tr_sft_path.is_file() or not val_sft_path.is_file():
        prepare_sft_dataset(config_path)

    base_model_name = cfg["base_model"]
    out_dir = Path(cfg["adapter_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    epochs = int(epochs_override or cfg.get("num_train_epochs", 3))
    max_seq = int(cfg.get("max_seq_length", 1024))

    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    use_4bit = bool(cfg.get("use_4bit_qlora_on_cuda", True)) and use_cuda

    LOGGER.info("Memuat tokenizer & base model %s (cuda=%s, 4bit=%s) ...", base_model_name, use_cuda, use_4bit)
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if use_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["device_map"] = "auto"
    elif use_cuda:
        model_kwargs["torch_dtype"] = torch.float16
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    if use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(cfg.get("target_modules", ["q_proj", "v_proj"])),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable_params, total_params = model.get_nb_trainable_parameters()
    LOGGER.info("Trainable LoRA params: %d / %d (%.3f%%)", trainable_params, total_params, 100.0 * trainable_params / total_params)

    train_dataset = SFTChatDataset(tr_sft_path, tokenizer=tokenizer, max_seq_length=max_seq)
    val_dataset = SFTChatDataset(val_sft_path, tokenizer=tokenizer, max_seq_length=max_seq)
    if use_cuda:
        model.config.use_cache = False
    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        per_device_eval_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        gradient_checkpointing=use_cuda,
        fp16=use_cuda,
        bf16=False,
        seed=seed,
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=lambda b: _collate_pad(b, tokenizer.pad_token_id),
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    elapsed_sec = round(time.perf_counter() - t0, 2)

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    log_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": base_model_name,
        "adapter_dir": out_dir.as_posix(),
        "device": "cuda" if use_cuda else "cpu",
        "quantization": "4bit_nf4_qlora" if use_4bit else "fp32_or_fp16_lora",
        "num_train_examples": len(train_dataset),
        "num_val_examples": len(val_dataset),
        "epochs": epochs,
        "lora_r": lora_cfg.r,
        "lora_alpha": lora_cfg.lora_alpha,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "elapsed_seconds": elapsed_sec,
        "seed": seed,
    }
    (out_dir / "training_logs.json").write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Adapter LoRA & training_logs.json tersimpan di %s", out_dir)
    return log_payload


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tuning LoRA/QLoRA PKB Jawa Timur (B5 / A4)")
    parser.add_argument("--config", default="configs/ablations/a4_lora.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    res = train_lora(args.config, epochs_override=args.epochs)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
