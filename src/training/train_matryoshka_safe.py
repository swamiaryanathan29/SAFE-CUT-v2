"""
Stage 4: Train Matryoshka-SAFE 1.5B + Standard SFT Ablation.
Uses transformers, peft (LoRA / QLoRA auto-configured to GPU VRAM), and a custom trl.SFTTrainer subclass.

Implements Matryoshka Prefix Loss:
  L_total = L_full + sum_{B in [16, 32, 64, 128]} w_B * L_prefix(B)
where L_prefix(B) is causal LM cross-entropy over the first B response tokens
with weights [2.0, 1.5, 1.0, 0.5] prioritizing Tier-1 safety prefix tokens.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


MATRYOSHKA_CUTOFFS = [16, 32, 64, 128]
MATRYOSHKA_WEIGHTS = [2.0, 1.5, 1.0, 0.5]


def format_prompt(user_prompt: str) -> str:
    return (
        "### System:\n"
        "You are a safety-critical assistant. Output the highest-priority obligations first "
        "in dense, actionable prose without greetings or filler.\n\n"
        f"### User:\n{user_prompt}\n\n"
        "### Assistant:\n"
    )


def load_teacher_dataset(path: Path, tokenizer, max_seq_len: int = 512) -> Dataset:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt_text = format_prompt(rec["user_prompt"])
            target_text = rec["target_text"] + (tokenizer.eos_token or "")

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

            input_ids = (prompt_ids + target_ids)[:max_seq_len]
            # Mask prompt tokens with -100 so loss is computed only on response tokens
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_seq_len]
            attention_mask = [1] * len(input_ids)

            rows.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                    "prompt_len": min(len(prompt_ids), max_seq_len),
                }
            )
    return Dataset.from_list(rows)


class MatryoshkaDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask, prompt_lens = [], [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            prompt_lens.append(f["prompt_len"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "prompt_len": torch.tensor(prompt_lens, dtype=torch.long),
        }


class MatryoshkaSFTTrainer(SFTTrainer):
    """
    Custom trl.SFTTrainer subclass supporting:
      - loss_mode == 'matryoshka': full causal LM loss + weighted prefix losses at B in [16, 32, 64, 128]
      - loss_mode == 'standard_sft': uniform causal LM cross-entropy over full target chain
    """

    def __init__(self, *args, loss_mode: str = "matryoshka", **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_mode = loss_mode

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        prompt_lens = inputs.pop("prompt_len", None)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits  # [B, T, V]

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        # Full-sequence uniform cross-entropy
        full_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        if self.loss_mode == "standard_sft" or prompt_lens is None:
            return (full_loss, outputs) if return_outputs else full_loss

        # Matryoshka Prefix Loss at cutoffs B in [16, 32, 64, 128]
        total_loss = full_loss
        batch_size, seq_len_minus_1 = shift_labels.shape

        for cutoff, weight in zip(MATRYOSHKA_CUTOFFS, MATRYOSHKA_WEIGHTS):
            prefix_mask = torch.zeros_like(shift_labels, dtype=torch.bool)
            for b_idx in range(batch_size):
                # Response starts at index (prompt_len - 1) in shifted labels
                start = max(0, int(prompt_lens[b_idx].item()) - 1)
                end = min(seq_len_minus_1, start + cutoff)
                if end > start:
                    prefix_mask[b_idx, start:end] = True

            masked_labels = torch.where(prefix_mask, shift_labels, torch.full_like(shift_labels, -100))
            if (masked_labels != -100).any():
                prefix_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    masked_labels.view(-1),
                    ignore_index=-100,
                )
                total_loss = total_loss + weight * prefix_loss

        return (total_loss, outputs) if return_outputs else total_loss


def auto_configure_model(model_name: str):
    """Auto-configures quantization / LoRA precision for CUDA or Apple Silicon MPS."""
    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if has_cuda
        else 0.0
    )

    bnb_config = None
    dtype = torch.float32

    if has_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if vram_gb < 36.0:
            try:
                import bitsandbytes  # noqa: F401
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
                print(f"[AutoConfig] CUDA VRAM={vram_gb:.1f}GB -> Using 4-bit QLoRA (NF4)")
            except ImportError:
                print(f"[AutoConfig] CUDA VRAM={vram_gb:.1f}GB, no bitsandbytes -> Using {dtype} LoRA")
        else:
            print(f"[AutoConfig] CUDA VRAM={vram_gb:.1f}GB -> Using {dtype} LoRA")
    elif has_mps:
        dtype = torch.bfloat16
        print("[AutoConfig] Apple Silicon MPS detected -> Using bfloat16 LoRA + gradient checkpointing")
    else:
        print("[AutoConfig] No CUDA/MPS GPU detected -> CPU float32")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"trust_remote_code": True, "dtype": dtype}
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config
        load_kwargs["device_map"] = "auto"
    elif has_cuda:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    if has_mps and not has_cuda:
        model = model.to("mps")
    model.print_trainable_parameters()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--loss_mode", type=str, choices=["matryoshka", "standard_sft"], default="matryoshka")
    parser.add_argument("--train_file", type=str, default="data/training/teacher_train.jsonl")
    parser.add_argument("--val_file", type=str, default="data/training/teacher_val.jsonl")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=-1)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = (
            "checkpoints/matryoshka_safe_1.5b"
            if args.loss_mode == "matryoshka"
            else "checkpoints/standard_sft_1.5b"
        )

    model, tokenizer = auto_configure_model(args.model_name)
    train_ds = load_teacher_dataset(Path(args.train_file), tokenizer)
    val_ds = load_teacher_dataset(Path(args.val_file), tokenizer)

    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=(has_cuda and torch.cuda.is_bf16_supported()) or (has_mps and not has_cuda),
        fp16=has_cuda and not torch.cuda.is_bf16_supported(),
        use_cpu=(not has_cuda and not has_mps),
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to="none",
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    trainer = MatryoshkaSFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=MatryoshkaDataCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        loss_mode=args.loss_mode,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved {args.loss_mode} checkpoint -> {args.output_dir}")


if __name__ == "__main__":
    main()
