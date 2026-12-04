"""Training examples for the decider from teacher datasets (schema 2), without the simulator.

Every record carries the teacher's rollouts for all of its candidates, so each position is a full-information
bandit: the value of every answer the model may give is known. Instead of the teacher's argmax (a hard, noisy
label) the examples keep one advantage per candidate, measured in units of rollout noise:

    z_i = (value_i - mean(values)) / sqrt(mean(se_j^2))

A position whose candidates all lie within noise of each other (max |z| < min_z) teaches nothing but noise and is
dropped. Pure Python: torch is only needed by bandit.py and dpo.py.
"""
import json
import math
import statistics
import zlib
from dataclasses import dataclass
from pathlib import Path

from ..sim import relabel
from ..sim.dataset import meta_path
from ..sim.prompts import SYSTEM_PROMPT, answer_from_record, prompt_from_record

SE_FLOOR = 1e-3  # all rollouts of every candidate agreed: treat the spread as tiny, not zero


@dataclass(frozen=True)
class Example:
    seed: int
    shot: int
    system: str
    prompt: str
    answers: tuple  # JSON answer text per candidate, in record order
    values: tuple  # teacher value per candidate (outcome function of the training run)
    advantages: tuple  # z per candidate, clipped
    chosen: int  # argmax of values (first on ties), as the teacher would pick
    rule_choice: int


def read_jsonl(paths):
    records = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def config_for_file(path, outcome=None):
    """TeacherConfig to score `path` with: the named preset, else the one its .meta.json records."""
    if outcome:
        return relabel.config_for(outcome)
    meta = meta_path(path)
    if not meta.exists():
        raise SystemExit(f"{meta} is missing: pass --outcome to say how to score {path}")
    return relabel.config_from_meta(meta)


def advantages(values, errors, clip=3.0):
    """Centred values divided by the pooled standard error, clipped to [-clip, clip]."""
    mean = statistics.fmean(values)
    finite = [e for e in errors if math.isfinite(e)]
    pooled = math.sqrt(statistics.fmean([e * e for e in finite])) if finite else 1.0
    scale = max(pooled, SE_FLOOR)
    return tuple(max(-clip, min(clip, (v - mean) / scale)) for v in values)


def make_example(record, cfg, min_z=1.0, clip=3.0):
    """Example for one record, or None when its candidates cannot be told apart from rollout noise."""
    values = relabel.candidate_values(record, cfg)
    errors = relabel.standard_errors(record, cfg)
    adv = advantages(values, errors, clip)
    if max(abs(a) for a in adv) < min_z:
        return None
    return Example(
        seed=record["seed"],
        shot=record["shot"],
        system=SYSTEM_PROMPT,
        prompt=prompt_from_record(record),
        answers=tuple(answer_from_record(record, i) for i in range(len(record["candidates"]))),
        values=tuple(values),
        advantages=adv,
        chosen=relabel.first_argmax(values),
        rule_choice=record["rule_choice"],
    )


def load_examples(paths, outcome=None, min_z=1.0, clip=3.0):
    """Examples from every file; returns (examples, stats)."""
    examples, seen, dropped = [], 0, 0
    for path in paths:
        cfg = config_for_file(path, outcome)
        for record in read_jsonl([path]):
            seen += 1
            example = make_example(record, cfg, min_z, clip)
            if example is None:
                dropped += 1
            else:
                examples.append(example)
    return examples, {"records": seen, "examples": len(examples), "within_noise_dropped": dropped}


def is_holdout(seed, fraction):
    """Stable split by game: every position of a seed lands on the same side."""
    return zlib.crc32(str(seed).encode()) % 10_000 < fraction * 10_000


def split(examples, holdout_fraction):
    train = [e for e in examples if not is_holdout(e.seed, holdout_fraction)]
    held = [e for e in examples if is_holdout(e.seed, holdout_fraction)]
    return train, held


def regret(example, choice):
    """Teacher value lost by picking `choice` instead of the best candidate."""
    return max(example.values) - example.values[choice]


def choice_metrics(examples, choices):
    """Accuracy against the teacher, agreement with the rule and mean regret of `choices` (one index per example)."""
    n = max(1, len(examples))
    return {
        "examples": len(examples),
        "teacher_accuracy": round(sum(c == e.chosen for e, c in zip(examples, choices)) / n, 4),
        "agrees_with_rule": round(sum(c == e.rule_choice for e, c in zip(examples, choices)) / n, 4),
        "mean_regret": round(sum(regret(e, c) for e, c in zip(examples, choices)) / n, 4),
    }


def baseline_metrics(examples):
    """What the rule and the teacher itself score on the same examples (the teacher's regret is 0 by definition)."""
    return {"rule": choice_metrics(examples, [e.rule_choice for e in examples])}


def preference_pairs(examples, min_z_gap=2.0):
    """DPO pairs: the best answer against every answer at least `min_z_gap` noise units worse."""
    pairs = []
    for e in examples:
        best = e.chosen
        for i, a in enumerate(e.advantages):
            if i != best and e.advantages[best] - a >= min_z_gap:
                pairs.append(
                    {
                        "prompt": [{"role": "system", "content": e.system}, {"role": "user", "content": e.prompt}],
                        "chosen": [{"role": "assistant", "content": e.answers[best]}],
                        "rejected": [{"role": "assistant", "content": e.answers[i]}],
                    }
                )
    return pairs
