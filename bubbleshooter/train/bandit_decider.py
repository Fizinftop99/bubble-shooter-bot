"""Offline policy-gradient fine-tuning of a one-pass decider model (Mapika/decider-*) on teacher datasets.

Same full-information bandit as bandit.py, but with the decider's native readout instead of generated JSON: the
position is rendered in decider-ai's plain layout,

    Context:\n<rules and board>\n\nQuestion: <question>\nOptions:\n(A) row r col c: ...\n(B) ...\nAnswer: (

and the policy over the shortlist is the softmax of the option-letter logits at the final " (" token, one forward pass
per position. The loss is bandit.bandit_loss without the shortlist-mass term (the readout only ever looks at the
letters; their share of the full softmax is still logged as shortlist_mass):

    loss = -sum_i pi_i * z_i  +  beta * KL(pi || pi_ref)

During training every position shows its options in one random order of its own (fixed by --seed and the position,
the same in every epoch), so the model cannot learn "A is the rule's pick". The reference policy is scored in that same
order, so the KL term compares like with like: the model has a strong letter bias, and a reference read in another
order would put KL near 1 before any training. Evaluation uses the shortlist order the live bot sends (rule score,
best first).

    uv run --group train python -m bubbleshooter.train.bandit_decider --data "datasets/teacher_v2_*.jsonl" \
        --model Mapika/decider-0.8b --out runs/decider08_v1 --merge-out runs/decider08_v1/merged

Checkpoints: every --save-every optimizer steps, on Ctrl-C and at each epoch end the adapter, the optimizer and the
position go to <out>/checkpoint, and the reference policy to <out>/reference.pt. The same command plus --resume
continues where it stopped (same order, same option shuffles, same KL anchor). --time-limit stops cleanly after that
many seconds, so a long run can go in slices.

--reference runs/<earlier run> reuses that run's reference.pt (and its step-0 holdout metrics) instead of scoring the
starting policy again, which takes ~15 min on the full dataset. Only arguments that change the training set, the
option orders or the starting policy must match (REFERENCE_KEYS); lr, beta, epochs and the like may differ.
"""
import argparse
import glob
import json
import logging
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import data
from .bandit import bandit_loss
from ..decider import SYSTEM_PROMPT
from ..sim.prompts import prompt_from_record

# transformers' model.train() otherwise kernelizes layers with kernels downloaded from the Hub (kernels-community/*),
# which needs a publisher check against the Hub API and crashes the run when that API refuses (429 without a token).
# The local flash-linear-attention kernels are used either way.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# causal_conv1d has no Windows build; its torch fallback costs ~4% of a step (measured), so the warning only adds noise
logging.getLogger("transformers.integrations.hub_kernels").addFilter(
    lambda record: "causal_conv1d" not in record.getMessage())

LETTERS = "ABCDEFGHIJ"  # decider-ai's narrow labels: up to 10 options render as "(A) ..", one token per letter

RULES = SYSTEM_PROMPT.split("You are given a few promising cells")[0].strip()
QUESTION = "Which reachable cell should this shot hit to keep the game going as long as possible?"


@dataclass(frozen=True)
class DeciderExample:
    base: data.Example  # values, advantages, teacher and rule choice (indices in record order)
    context: str
    options: tuple  # option text per candidate, in record order


def option_text(candidate):
    wipe = f", removes the last bubble of {candidate['wiped']} colour(s)" if candidate["wiped"] else ""
    return f"row {candidate['row']} col {candidate['col']}: {candidate['why']}{wipe}"


def context_from_record(record):
    """Rules and the board as the live prompt shows them, without the candidate list (that becomes the options)."""
    board = prompt_from_record(record).split("\nReachable cells:")[0]
    return f"{RULES}\n\n{board}"


def load_examples(paths, outcome=None, min_z=1.0, clip=3.0):
    examples, seen, dropped = [], 0, 0
    for path in paths:
        cfg = data.config_for_file(path, outcome)
        for record in data.read_jsonl([path]):
            seen += 1
            base = data.make_example(record, cfg, min_z, clip)
            if base is None:
                dropped += 1
                continue
            examples.append(DeciderExample(base, context_from_record(record),
                                           tuple(option_text(c) for c in record["candidates"])))
    return examples, {"records": seen, "examples": len(examples), "within_noise_dropped": dropped}


def split(examples, fraction):
    train = [e for e in examples if not data.is_holdout(e.base.seed, fraction)]
    held = [e for e in examples if data.is_holdout(e.base.seed, fraction)]
    return train, held


def letter_ids(tokenizer, n):
    ids = []
    for letter in LETTERS[:n]:
        tok = tokenizer.encode(letter, add_special_tokens=False)
        assert len(tok) == 1, f"label {letter!r} is not one token"
        ids.append(tok[0])
    return ids


def encode(tokenizer, example, order, max_ctx_tokens=32768):
    """Token ids in decider-ai's plain layout (prompt.build, one question, narrow labels); order[j] is the record
    index of the candidate shown as letter j. The answer slot is the last token."""
    assert len(order) <= len(LETTERS)
    ctx = tokenizer.encode("Context:\n" + example.context, add_special_tokens=False)[:max_ctx_tokens]
    lines = [f"\n\nQuestion: {QUESTION}\nOptions:"]
    lines += [f"\n({LETTERS[j]}) {example.options[i]}" for j, i in enumerate(order)]
    lines.append("\nAnswer: (")
    return ctx + tokenizer.encode("".join(lines), add_special_tokens=False)


def option_logits(model, ids, labels, device):
    """Full-vocabulary log-softmax at the answer slot, restricted to the option labels (shown order)."""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
    return F.log_softmax(logits, dim=-1)[labels]


def option_logits_batch(model, batch_ids, labels, device, pad_id):
    """option_logits for several prompts in one forward pass; labels[i] are the label ids of prompt i. Prompts are
    left-padded, so every answer slot is the last position. Padding is masked: Qwen3.5 zeroes padded inputs before its
    linear-attention layers (their state stays empty) and masks them in full attention; positions are given
    explicitly so every prompt starts at 0, as unbatched."""
    width = max(len(s) for s in batch_ids)
    ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_ids), width), dtype=torch.long)
    for i, s in enumerate(batch_ids):
        ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, width - len(s):] = 1
    ids, mask = ids.to(device), mask.to(device)
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, logits_to_keep=1).logits[:, -1].float()
    logp = F.log_softmax(logits, dim=-1)
    return [logp[i, lab] for i, lab in enumerate(labels)]


def pad_id_of(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def in_record_order(shown, order):
    """Values indexed by shown letter -> values indexed by record candidate."""
    out = torch.empty_like(shown)
    out[torch.tensor(order, device=shown.device)] = shown
    return out


def load_model(name, init_adapter, lora_r, lora_alpha, dtype):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        # "all-linear" covers the full-attention projections, the gated-delta-net projections of the linear-attention
        # layers and the MLPs (lm_head excluded)
        config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                            target_modules="all-linear")
        model = get_peft_model(model, config)
    return tokenizer, model


@torch.no_grad()
def score(model, tokenizer, examples, device, max_ctx_tokens, desc="scoring", orders=None, batch_size=16):
    """Option log-probabilities (full softmax) per example, indexed in record order. orders[i] is the order the
    options of example i are shown in (default: record order, the shortlist order the bot sends). Prompts of similar
    length are batched together to keep padding small."""
    model.eval()
    orders = orders or [list(range(len(e.options))) for e in examples]
    encoded = [encode(tokenizer, e, o, max_ctx_tokens) for e, o in zip(examples, orders)]
    by_length = sorted(range(len(examples)), key=lambda i: len(encoded[i]))
    out = [None] * len(examples)
    pad = pad_id_of(tokenizer)
    with tqdm(total=len(examples), desc=desc, unit="pos", mininterval=2, dynamic_ncols=True) as bar:
        for c in range(0, len(by_length), batch_size):
            chunk = by_length[c:c + batch_size]
            shown = option_logits_batch(model, [encoded[i] for i in chunk],
                                        [letter_ids(tokenizer, len(orders[i])) for i in chunk], device, pad)
            for i, lp in zip(chunk, shown):
                out[i] = in_record_order(lp, orders[i]).cpu()
            bar.update(len(chunk))
    return out


def evaluate(examples, logps):
    choices = [int(torch.argmax(lp)) for lp in logps]
    mass = sum(torch.logsumexp(lp, 0).exp().item() for lp in logps) / max(1, len(logps))
    return {**data.choice_metrics([e.base for e in examples], choices), "shortlist_mass": round(mass, 4)}


def copy_decider_config(model_name, target):
    """decider-ai reads decider_config.json (temperature, layout) next to the weights; keep it with the outputs."""
    try:
        if Path(model_name).is_dir():
            source = Path(model_name) / "decider_config.json"
        else:
            from huggingface_hub import hf_hub_download
            source = Path(hf_hub_download(model_name, "decider_config.json"))
        if source.exists():
            shutil.copy(source, Path(target) / "decider_config.json")
    except Exception as error:  # a raw base model has none
        print(f"decider_config.json not copied: {error}", flush=True)


CHECKPOINT = "checkpoint"
# arguments that fix the training data, its order and the reference: a resumed run must use the same ones
RESUME_KEYS = ("data", "model", "init_adapter", "outcome", "min_z", "clip", "holdout", "max_examples", "max_holdout",
               "max_ctx_tokens", "accum", "no_shuffle", "seed", "lora_r", "lora_alpha", "reference_layout")
# arguments that fix reference.pt: the training set, its option orders and the starting policy (a fresh LoRA starts at
# zero, so its rank does not matter); --reference may borrow another run's reference only if these match
REFERENCE_KEYS = ("data", "model", "init_adapter", "outcome", "min_z", "clip", "holdout", "max_examples",
                  "max_ctx_tokens", "no_shuffle", "seed", "reference_layout")
# how reference.pt is laid out; runs made before it was scored in the training order have none and cannot be resumed
REFERENCE_LAYOUT = "shown-order-per-position"


def checkpoint_dir(out):
    """The latest complete checkpoint, or None. `.old` is what is left when a save was cut between its two renames."""
    for name in (CHECKPOINT, CHECKPOINT + ".old"):
        if (out / name / "state.json").exists():
            return out / name
    return None


def save_checkpoint(out, model, optimizer, state):
    """Adapter, optimizer and position, written to a temporary folder and swapped in, so an interrupted save never
    leaves a broken checkpoint behind."""
    tmp, final, old = out / (CHECKPOINT + ".tmp"), out / CHECKPOINT, out / (CHECKPOINT + ".old")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    model.save_pretrained(tmp / "adapter", save_embedding_layers=False)
    torch.save(optimizer.state_dict(), tmp / "optimizer.pt")
    (tmp / "state.json").write_text(json.dumps(state), encoding="utf-8")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


def epoch_order(n, seed, epoch):
    """Order of the training positions in an epoch; depends only on (seed, epoch), so a resumed run repeats it."""
    order = list(range(n))
    random.Random(f"{seed}-{epoch}").shuffle(order)
    return order


def shown_order(n_options, seed, idx, shuffle):
    """Order the options of training position `idx` are shown in: random per position, the same in every epoch (the
    reference is scored in it too)."""
    shown = list(range(n_options))
    if shuffle:
        random.Random(f"{seed}-{idx}").shuffle(shown)
    return shown


def borrowed_reference(source, run_args):
    """(reference.pt path, its run's step-0 holdout record or None) of run directory `source`, checked against this run."""
    src = Path(source)
    if src.is_file():
        src = src.parent
    if not (src / "reference.pt").exists() or not (src / "run_args.json").exists():
        raise SystemExit(f"--reference {source}: needs a run directory with reference.pt and run_args.json")
    saved = json.loads((src / "run_args.json").read_text(encoding="utf-8"))
    changed = {k: (saved.get(k), run_args.get(k)) for k in REFERENCE_KEYS if saved.get(k) != run_args.get(k)}
    if changed:
        raise SystemExit(f"--reference {source} was scored with different arguments (there, here): {changed}")
    step0 = None
    if saved.get("max_holdout") == run_args.get("max_holdout") and (src / "log.jsonl").exists():
        for line in (src / "log.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record.get("step") == 0 and "holdout" in record:
                step0 = record
                break
    return src / "reference.pt", step0


def train(args):
    paths = sorted({p for pattern in args.data for p in glob.glob(pattern)})
    if not paths:
        raise SystemExit(f"no files match {args.data}")
    out = Path(args.out)
    run_args = {**vars(args), "reference_layout": REFERENCE_LAYOUT}
    borrowed = borrowed_reference(args.reference, run_args) if args.reference and not args.resume else None
    if args.resume:
        if not (out / "reference.pt").exists():
            raise SystemExit(f"{out} has no reference.pt: nothing to resume, start without --resume")
        saved = json.loads((out / "run_args.json").read_text(encoding="utf-8"))
        if saved.get("reference_layout") != REFERENCE_LAYOUT:
            raise SystemExit(f"{out} was started by an older version whose reference is in another option order "
                             "(its KL is off); start a new run instead of resuming this one")
        changed = {k: (saved.get(k), run_args.get(k)) for k in RESUME_KEYS if saved.get(k) != run_args.get(k)}
        if changed:
            raise SystemExit(f"--resume with different arguments (saved, now): {changed}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / "run_args.json").write_text(json.dumps(run_args, indent=1), encoding="utf-8")

    examples, stats = load_examples(paths, args.outcome, args.min_z, args.clip)
    train_set, held = split(examples, args.holdout)
    if args.max_examples:
        train_set = train_set[: args.max_examples]
    if args.max_holdout:
        held = held[: args.max_holdout]
    log = (out / "log.jsonl").open("a" if args.resume else "w", encoding="utf-8")

    def emit(record):
        print(json.dumps(record), flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()

    ckpt = checkpoint_dir(out) if args.resume else None
    state = json.loads((ckpt / "state.json").read_text(encoding="utf-8")) if ckpt else {"epoch": 0, "position": 0, "step": 0}
    if args.resume:
        emit({"resume": {**state, "from": str(ckpt) if ckpt else "start (no checkpoint yet)"}})
    else:
        emit({"files": paths, **stats, "train": len(train_set), "holdout": len(held), "args": run_args})
        emit({"baseline_holdout": data.baseline_metrics([e.base for e in held])})

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    adapter = ckpt / "adapter" if ckpt else args.init_adapter
    tokenizer, model = load_model(args.model, adapter, args.lora_r, args.lora_alpha, dtype)
    model.to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    def holdout_metrics():
        return evaluate(held, score(model, tokenizer, held, device, args.max_ctx_tokens, "eval (holdout)",
                                    batch_size=args.score_batch_size))

    if args.resume:
        ref_train = torch.load(out / "reference.pt")
        assert len(ref_train) == len(train_set), "reference.pt does not match the training set"
    elif borrowed:
        ref_file, step0 = borrowed
        ref_train = torch.load(ref_file)
        assert len(ref_train) == len(train_set), f"{ref_file} does not match the training set"
        shutil.copyfile(ref_file, out / "reference.pt")
        holdout = step0["holdout"] if step0 else holdout_metrics()
        emit({"step": 0, "holdout": holdout, "train_start": evaluate(train_set, ref_train),
              "reference_from": str(ref_file), "holdout_reused": step0 is not None})
    else:
        # reference policy in record order (the shuffled training orders map back to it); saved so a resumed run
        # neither recomputes it nor drifts its KL anchor to the checkpoint
        orders = [shown_order(len(e.options), args.seed, i, not args.no_shuffle) for i, e in enumerate(train_set)]
        ref_train = score(model, tokenizer, train_set, device, args.max_ctx_tokens, "reference (train)", orders,
                          batch_size=args.score_batch_size)
        torch.save(ref_train, out / "reference.pt")
        emit({"step": 0, "holdout": holdout_metrics(), "train_start": evaluate(train_set, ref_train)})

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    if ckpt:
        optimizer.load_state_dict(torch.load(ckpt / "optimizer.pt"))
    step, started = state["step"], time.time()
    deadline = started + args.time_limit if args.time_limit else None
    total = len(train_set)
    epoch, boundary = state["epoch"], state["position"]  # last position whose gradient is in the weights

    def save(position, note):
        save_checkpoint(out, model, optimizer, {"epoch": epoch, "position": position, "step": step})
        where = f"epoch {epoch + 1}, position {position}/{total}" if epoch < args.epochs else "all epochs"
        tqdm.write(f"checkpoint: {where}, step {step} ({note})")

    stopped = None
    try:
        while epoch < args.epochs:
            order = epoch_order(total, args.seed, epoch)
            start = boundary
            if start < total:
                model.train()
                running, seen = {}, 0
                bar = tqdm(total=total, initial=start, desc=f"epoch {epoch + 1}/{args.epochs}", unit="pos",
                           mininterval=2, dynamic_ncols=True)
                pad = pad_id_of(tokenizer)
                n = start
                while n < total:
                    # one optimizer step over the next `accum` positions, run as micro-batches of --batch-size
                    group_end = min(n + args.accum, total)
                    for c in range(n, group_end, args.batch_size):
                        chunk = order[c:min(c + args.batch_size, group_end)]
                        shown = [shown_order(len(train_set[i].options), args.seed, i, not args.no_shuffle) for i in chunk]
                        lps = option_logits_batch(
                            model, [encode(tokenizer, train_set[i], o, args.max_ctx_tokens) for i, o in zip(chunk, shown)],
                            [letter_ids(tokenizer, len(o)) for o in shown], device, pad)
                        losses = []
                        for idx, o, lp in zip(chunk, shown, lps):
                            logp = in_record_order(lp, o)
                            adv = torch.tensor(train_set[idx].base.advantages, device=device)
                            loss, parts = bandit_loss(logp, ref_train[idx].to(device), adv, args.beta, mass_weight=0.0)
                            losses.append(loss)
                            parts["shortlist_logmass"] = torch.logsumexp(logp.detach(), 0).item()
                            for k, v in {"loss": loss.item(), **parts}.items():
                                running[k] = running.get(k, 0.0) + v
                            seen += 1
                        (torch.stack(losses).sum() / args.accum).backward()
                        bar.update(len(chunk))
                    n = group_end
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    boundary = n
                    if step % args.log_every == 0:
                        means = {k: round(v / seen, 4) for k, v in running.items()}
                        bar.set_postfix(step=step, loss=means["loss"], adv=means["expected_adv"], kl=means["kl"])
                        line = json.dumps({"step": step, "epoch": epoch, **means, "elapsed_s": round(time.time() - started)})
                        tqdm.write(line)
                        log.write(line + "\n")
                        log.flush()
                        running, seen = {}, 0
                    if args.eval_every and step % args.eval_every == 0:
                        emit({"step": step, "holdout": holdout_metrics()})
                        model.train()
                    if deadline and time.time() > deadline and n < total:
                        stopped = "time limit"
                        save(n, stopped)
                        break
                    if args.save_every and step % args.save_every == 0 and n < total:
                        save(n, "periodic")
                bar.close()
                if stopped:
                    break
                save(total, "epoch trained, holdout pending")
            emit({"step": step, "epoch": epoch, "holdout": holdout_metrics()})
            model.save_pretrained(out / f"adapter_epoch{epoch}", save_embedding_layers=False)
            epoch, boundary = epoch + 1, 0
            save(0, "epoch done")
            if deadline and time.time() > deadline and epoch < args.epochs:
                stopped = "time limit"
                break
    except KeyboardInterrupt:
        # the weights and the optimizer are as of the last optimizer step; gradients accumulated since are dropped
        optimizer.zero_grad(set_to_none=True)
        stopped = "interrupted"
        save(boundary, stopped)
    if stopped:
        emit({"stopped": stopped, "epoch": epoch, "position": boundary, "step": step})
        print(f"Stopped ({stopped}). Continue with the same command plus --resume.", flush=True)
        log.close()
        return
    model.save_pretrained(out / "adapter", save_embedding_layers=False)
    tokenizer.save_pretrained(out / "adapter")
    copy_decider_config(args.model, out / "adapter")
    if args.merge_out:
        model.merge_and_unload().save_pretrained(args.merge_out)
        tokenizer.save_pretrained(args.merge_out)
        copy_decider_config(args.model, args.merge_out)
    emit({"done": True, "step": step})
    log.close()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a one-pass decider model on teacher values (full-information bandit)")
    parser.add_argument("--data", nargs="+", required=True, help="schema-2 dataset files or globs")
    parser.add_argument("--model", default="Mapika/decider-0.8b")
    parser.add_argument("--init-adapter", help="LoRA to start from; it is also the KL reference")
    parser.add_argument("--out", required=True, help="run directory (new, or an interrupted one with --resume)")
    parser.add_argument("--resume", action="store_true", help="continue the run in --out from its last checkpoint")
    parser.add_argument("--reference", help="earlier run directory whose reference.pt (same data, model, init adapter, "
                                            "seed) to reuse instead of scoring it again (~15 min)")
    parser.add_argument("--save-every", type=int, default=100, help="optimizer steps between checkpoints (0: only at epoch ends)")
    parser.add_argument("--time-limit", type=float, default=0, help="seconds; then save a checkpoint and stop (0: no limit)")
    parser.add_argument("--merge-out", help="also save the merged model here (loadable by decider-ai)")
    parser.add_argument("--outcome", help="relabel preset (teacher.OUTCOMES); default: each file's .meta.json")
    parser.add_argument("--min-z", type=float, default=1.0, help="drop positions whose candidates are all within this many SE")
    parser.add_argument("--clip", type=float, default=3.0)
    parser.add_argument("--holdout", type=float, default=0.1, help="fraction of games held out for evaluation")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-holdout", type=int, default=0)
    parser.add_argument("--max-ctx-tokens", type=int, default=32768)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.05, help="KL weight to the starting policy")
    parser.add_argument("--accum", type=int, default=16, help="positions per optimizer step")
    # measured on an RTX 5060 Ti 16 GB with decider-0.8b (~460-token prompts): training 5.9 pos/s at batch 1, 10.1 at 2,
    # 10.9 at 4 (8 GB), out of memory at 8; gradient checkpointing fits 8-32 but runs at ~7 pos/s. Scoring: 14.3 pos/s
    # at batch 1, 25.2 at 8, no gain beyond.
    parser.add_argument("--batch-size", type=int, default=4, help="training positions per forward/backward pass")
    parser.add_argument("--score-batch-size", type=int, default=8, help="positions per forward pass when scoring")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--no-shuffle", action="store_true", help="keep options in shortlist order during training")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        train(args)
    except Exception:
        # keep the traceback next to the run: the console it was printed to may be gone by the time anyone looks
        import traceback
        if Path(args.out).is_dir():
            with (Path(args.out) / "error.log").open("a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{traceback.format_exc()}\n")
        raise


if __name__ == "__main__":
    main()
