"""DPO on teacher datasets: the teacher's best answer against answers clearly worse than it (by rollout noise).

    uv run --group train python -m bubbleshooter.train.dpo --data datasets/teacher_v2_*.jsonl --out runs/dpo_v1
"""
import argparse
import glob
import json
from pathlib import Path

from . import data


def main():
    parser = argparse.ArgumentParser(description="DPO fine-tuning of the decider on teacher preference pairs")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--init-adapter", help="LoRA to start from, e.g. an SFT run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--outcome")
    parser.add_argument("--min-z", type=float, default=1.0)
    parser.add_argument("--min-z-gap", type=float, default=2.0, help="keep a pair only if best - other >= this many SE")
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="only build and count the pairs")
    args = parser.parse_args()

    paths = sorted({p for pattern in args.data for p in glob.glob(pattern)})
    examples, stats = data.load_examples(paths, args.outcome, args.min_z)
    train_set, held = data.split(examples, args.holdout)
    train_pairs = data.preference_pairs(train_set, args.min_z_gap)
    held_pairs = data.preference_pairs(held, args.min_z_gap)
    print(json.dumps({**stats, "train_pairs": len(train_pairs), "holdout_pairs": len(held_pairs)}), flush=True)
    if args.dry_run:
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    bf16 = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if bf16 else torch.float32)
    peft_config = None
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        peft_config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, task_type="CAUSAL_LM", target_modules="all-linear")
    config = DPOConfig(
        output_dir=str(Path(args.out)), beta=args.beta, learning_rate=args.lr, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum, bf16=bf16,
        logging_steps=10, eval_strategy="epoch" if held_pairs else "no", save_strategy="epoch", report_to=[],
    )
    trainer = DPOTrainer(
        model=model, args=config, train_dataset=Dataset.from_list(train_pairs),
        eval_dataset=Dataset.from_list(held_pairs) if held_pairs else None,
        processing_class=tokenizer, peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(Path(args.out) / "adapter"))


if __name__ == "__main__":
    main()
