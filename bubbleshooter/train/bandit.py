"""Offline policy-gradient fine-tuning of the decider on teacher datasets (full-information bandit).

For each position the model's log-probability of every candidate's JSON answer is computed; a softmax over them is
the policy over the shortlist. The loss maximises its expected advantage with a KL leash to the starting model:

    loss = -sum_i pi_i * z_i  +  beta * KL(pi || pi_ref)  +  mass_weight * -log sum_i exp(logp_i)

The first term is the exact GRPO objective for a group that holds every possible answer (no sampling, no noisy
argmax label); the last keeps probability on the four valid answers, so constrained decoding is not needed.
pi_ref is the starting policy (base model, or base + --init-adapter, e.g. an SFT LoRA), scored once before training.

    uv run --group train python -m bubbleshooter.train.bandit --data datasets/teacher_v2_*.jsonl \
        --model Qwen/Qwen3-4B-Instruct-2507 --out runs/bandit_v1
"""
import argparse
import glob
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import data

# model.train() would otherwise kernelize layers with kernels downloaded from the Hub, which needs a publisher check
# against the Hub API and crashes the run when that API refuses (HTTP 429 without a token).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

def completion_text(tokenizer, system, prompt, answer):
    """(prefix, completion) as the chat template renders them; completion includes the end-of-turn token."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}], tokenize=False)
    if full.startswith(prefix):
        return prefix, full[len(prefix):].rstrip("\n")
    return prefix, answer + (tokenizer.eos_token or "")


def encode_example(tokenizer, example):
    """Token ids of the shared prefix and of each answer's completion."""
    prefix = None
    completions = []
    for answer in example.answers:
        text_prefix, completion = completion_text(tokenizer, example.system, example.prompt, answer)
        prefix = prefix or tokenizer(text_prefix, add_special_tokens=False)["input_ids"]
        completions.append(tokenizer(completion, add_special_tokens=False)["input_ids"])
    return prefix, completions


def answer_logprobs(model, prefix, completions, device):
    """Summed log-probability of each completion after `prefix`, one forward pass over the batch of answers."""
    seqs = [prefix + c for c in completions]
    width = max(len(s) for s in seqs)
    pad = 0
    ids = torch.full((len(seqs), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    target = torch.zeros((len(seqs), width), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, device=device)
        mask[i, : len(s)] = 1
        target[i, len(prefix): len(s)] = True
    # Only the answer tokens need logits: computing them for the whole prompt over a 150k vocabulary costs gigabytes.
    # logits_to_keep keeps the last `keep` positions, i.e. from the one that predicts the first answer token.
    start = len(prefix)
    keep = width - start + 1
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[:, :-1].float()
    labels = ids[:, start:]
    token_logp = torch.gather(F.log_softmax(logits, dim=-1), 2, labels.unsqueeze(-1)).squeeze(-1)
    return (token_logp * target[:, start:]).sum(dim=1)


def bandit_loss(logp, ref_logp, adv, beta=0.05, mass_weight=0.1):
    """Loss for one position; logp, ref_logp, adv are 1-D tensors over the candidates."""
    log_pi = F.log_softmax(logp, dim=0)
    pi = log_pi.exp()
    log_ref = F.log_softmax(ref_logp, dim=0)
    expected = (pi * adv).sum()
    kl = (pi * (log_pi - log_ref)).sum()
    mass = -torch.logsumexp(logp, dim=0)
    loss = -expected + beta * kl + mass_weight * mass
    return loss, {"expected_adv": expected.item(), "kl": kl.item(), "shortlist_logmass": -mass.item()}


def load_model(name, init_adapter, lora_r, lora_alpha, dtype):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        config = LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, config)
    return tokenizer, model


@torch.no_grad()
def score(model, encoded, device, desc="scoring"):
    model.eval()
    return [answer_logprobs(model, prefix, completions, device).cpu()
            for prefix, completions in tqdm(encoded, desc=desc, unit="pos", mininterval=2, dynamic_ncols=True)]


def evaluate(examples, logps):
    choices = [int(torch.argmax(lp)) for lp in logps]
    mass = sum(torch.logsumexp(lp, 0).exp().item() for lp in logps) / max(1, len(logps))
    return {**data.choice_metrics(examples, choices), "shortlist_mass": round(mass, 4)}


def train(args):
    paths = sorted({p for pattern in args.data for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"no files match {args.data}")
    examples, stats = data.load_examples(paths, args.outcome, args.min_z, args.clip)
    train_set, held = data.split(examples, args.holdout)
    if args.max_examples:
        train_set = train_set[: args.max_examples]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    log = (out / "log.jsonl").open("w", encoding="utf-8")

    def emit(record):
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()

    emit({"files": paths, **stats, "train": len(train_set), "holdout": len(held), "args": vars(args)})
    emit({"baseline_holdout": data.baseline_metrics(held)})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer, model = load_model(args.model, args.init_adapter, args.lora_r, args.lora_alpha, dtype)
    model.to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    enc_train = [encode_example(tokenizer, e) for e in train_set]
    enc_held = [encode_example(tokenizer, e) for e in held]
    ref_train = score(model, enc_train, device, "reference (train)")
    emit({"step": 0, "holdout": evaluate(held, score(model, enc_held, device, "eval (holdout)")),
          "train_start": evaluate(train_set, ref_train)})

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    order = list(range(len(train_set)))
    rng = random.Random(args.seed)
    step, started = 0, time.time()
    for epoch in range(args.epochs):
        rng.shuffle(order)
        model.train()
        running = {}
        bar = tqdm(order, desc=f"epoch {epoch + 1}/{args.epochs}", unit="pos", mininterval=2, dynamic_ncols=True)
        for n, idx in enumerate(bar, 1):
            prefix, completions = enc_train[idx]
            logp = answer_logprobs(model, prefix, completions, device)
            adv = torch.tensor(train_set[idx].advantages, device=device)
            loss, parts = bandit_loss(logp, ref_train[idx].to(device), adv, args.beta, args.mass_weight)
            (loss / args.accum).backward()
            for k, v in {"loss": loss.item(), **parts}.items():
                running[k] = running.get(k, 0.0) + v
            if n % args.accum == 0 or n == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    count = args.accum * args.log_every
                    means = {k: round(v / count, 4) for k, v in running.items()}
                    bar.set_postfix(step=step, loss=means["loss"], adv=means["expected_adv"], kl=means["kl"])
                    line = json.dumps({"step": step, "epoch": epoch, **means, "elapsed_s": round(time.time() - started)})
                    tqdm.write(line)
                    log.write(line + "\n")
                    log.flush()
                    running = {}
                if args.eval_every and step % args.eval_every == 0:
                    emit({"step": step, "holdout": evaluate(held, score(model, enc_held, device, "eval (holdout)"))})
                    model.train()
        bar.close()
        emit({"step": step, "epoch": epoch, "holdout": evaluate(held, score(model, enc_held, device, "eval (holdout)"))})
        model.save_pretrained(out / f"adapter_epoch{epoch}")
    model.save_pretrained(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    if args.merge_out:
        model.merge_and_unload().save_pretrained(args.merge_out)
        tokenizer.save_pretrained(args.merge_out)
    log.close()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the decider on teacher values (offline full-information bandit)")
    parser.add_argument("--data", nargs="+", required=True, help="schema-2 dataset files or globs")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--init-adapter", help="LoRA to start from (e.g. an SFT run); it is also the KL reference")
    parser.add_argument("--out", required=True, help="new run directory")
    parser.add_argument("--merge-out", help="also save the merged model here (for GGUF conversion / LM Studio)")
    parser.add_argument("--outcome", help="relabel preset (teacher.OUTCOMES); default: each file's .meta.json")
    parser.add_argument("--min-z", type=float, default=1.0, help="drop positions whose candidates are all within this many SE")
    parser.add_argument("--clip", type=float, default=3.0)
    parser.add_argument("--holdout", type=float, default=0.1, help="fraction of games held out for evaluation")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.05, help="KL weight to the starting policy")
    parser.add_argument("--mass-weight", type=float, default=0.1, help="weight of keeping probability on the shortlist")
    parser.add_argument("--accum", type=int, default=16, help="positions per optimizer step")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
