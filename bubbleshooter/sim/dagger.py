"""On-policy data (DAgger): the model plays, the rollout teacher labels every position the model reached.

A decider trained only on the teacher's games never sees the boards its own mistakes lead to. Here the shot that is
fired comes from the model (served like in live play, see decider.ModelDecider and MODEL_URL), or from the teacher
with probability --teacher-mix, while every position is valued by the teacher exactly as in sim/dataset.py. Records
are schema 2 with one extra field, "played" ("model", "rule" on a model fallback, or "teacher"), so the files mix
with teacher datasets for train/bandit.py.

    uv run --group fast python -m bubbleshooter.sim.dagger --games 8 --seed-start 5001 --workers 4 \
        --out datasets/dagger_r1_s5001-5008.jsonl
"""
import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ..config import load_settings
from ..decider import ModelDecider
from .dataset import DATASET_CONFIG, DATASET_OUTCOME, encode, make_meta, make_record, meta_path
from .engine import SimGame
from .runner import weights_from_overrides
from .teacher import OUTCOMES, RolloutTeacher, TeacherConfig

MIX_SEED_SALT = 0xDA66E7


def play_game(seed, max_shots, cfg, decider, teacher_mix=0.0):
    """One game shot by `decider` (any object with decide()), labelled by the teacher. Returns (outcome, shots, records)."""
    weights = weights_from_overrides({})
    game = SimGame(seed)
    teacher = RolloutTeacher(weights, cfg, seed).bind(game)
    mix = random.Random(seed ^ MIX_SEED_SALT)
    records = []
    while not game.is_over and game.shots < max_shots:
        teacher.last_values = []
        shooter, bubbles = game.shooter_color(), game.bubbles()
        label = teacher.decide(shooter, bubbles)
        if label is None:
            break
        record = make_record(seed, game, teacher)
        if teacher_mix and mix.random() < teacher_mix:
            shot, played = label, "teacher"
        else:
            shot = decider.decide(shooter, bubbles, game.next_color(), game.lives) or label
            played = getattr(shot, "source", "model")
        if record is not None:
            record["played"] = played
            records.append(record)
        game.shoot((shot.x, shot.y))
    outcome = "won" if game.won else "lost" if game.lost else "limit"
    return outcome, game.shots, records


def _job(job):
    seed, max_shots, cfg, teacher_mix = job
    settings = load_settings()
    decider = ModelDecider(weights_from_overrides({}), settings.decider)
    started = time.time()
    outcome, shots, records = play_game(seed, max_shots, cfg, decider, teacher_mix)
    return seed, outcome, shots, records, decider.summary(), time.time() - started


def main():
    parser = argparse.ArgumentParser(description="Let the model play in the simulator and label its positions with the teacher")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4, help="parallel games; each sends requests to MODEL_URL")
    parser.add_argument("--max-shots", type=int, default=1200)
    parser.add_argument("--teacher-mix", type=float, default=0.0, help="probability that the teacher fires the shot instead")
    parser.add_argument("--outcome", choices=sorted(OUTCOMES), default=DATASET_OUTCOME)
    parser.add_argument("--out", required=True, help="output .jsonl; never overwritten")
    args = parser.parse_args()
    cfg = TeacherConfig(
        top_k=DATASET_CONFIG.top_k, rollouts=DATASET_CONFIG.rollouts, depth=DATASET_CONFIG.depth, fast_rule=True,
        **OUTCOMES[args.outcome],
    )
    seeds = list(range(args.seed_start, args.seed_start + args.games))
    out, meta = Path(args.out), meta_path(args.out)
    for path in (out, meta):
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with meta.open("x", encoding="utf-8") as fh:
        json.dump({**make_meta(cfg, args.outcome, seeds, args.max_shots), "dagger": {"teacher_mix": args.teacher_mix}}, fh, indent=2)
    started, total = time.time(), 0
    with out.open("x", encoding="utf-8", newline="\n") as fh, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_job, (seed, args.max_shots, cfg, args.teacher_mix)) for seed in seeds]
        for future in as_completed(futures):
            seed, outcome, shots, records, summary, seconds = future.result()
            fh.write("".join(encode(r) + "\n" for r in records))
            fh.flush()
            total += len(records)
            print(f"  seed {seed}: {outcome:5} shots {shots:4d} records {len(records):4d} ({seconds:.0f}s) {summary}", flush=True)
    print(f"games {len(seeds)}, records {total}, {time.time() - started:.0f}s wall -> {out}", flush=True)


if __name__ == "__main__":
    main()
