import math

import pytest

from bubbleshooter.decider import Decision
from bubbleshooter.sim import dagger, dataset, relabel
from bubbleshooter.sim.teacher import OUTCOMES, TeacherConfig
from bubbleshooter.train import data

CFG = TeacherConfig(top_k=4, rollouts=3, depth=2, fast_rule=True, **OUTCOMES["noscore"])


@pytest.fixture(scope="module")
def records():
    _, _, recs, _ = dataset.play_game(1001, 8, CFG)
    assert recs
    return recs


def test_advantages_are_centred_and_scaled_by_pooled_error():
    adv = data.advantages([1.0, 3.0], [1.0, 1.0], clip=10)
    assert adv == (-1.0, 1.0)
    assert data.advantages([0.0, 100.0], [1.0, 1.0], clip=3) == (-3.0, 3.0)
    assert all(math.isfinite(a) for a in data.advantages([1.0, 2.0], [0.0, 0.0]))


def test_examples_match_relabel_and_prompts(records):
    for r in records:
        e = data.make_example(r, CFG, min_z=0)
        assert e.values == tuple(relabel.candidate_values(r, CFG))
        assert e.chosen == relabel.first_argmax(list(e.values))
        assert len(e.answers) == len(r["candidates"]) == len(e.advantages)
        assert abs(sum(e.advantages)) < 1e-9 or max(abs(a) for a in e.advantages) == 3.0
        assert f'"row": {r["candidates"][e.chosen]["row"]}' in e.answers[e.chosen]


def test_min_z_drops_positions_within_noise(records):
    kept = [data.make_example(r, CFG, min_z=1e9) for r in records]
    assert all(e is None for e in kept)


def test_split_keeps_games_together(records):
    examples = [data.make_example(r, CFG, min_z=0) for r in records]
    train, held = data.split(examples, 0.5)
    assert len(train) + len(held) == len(examples)
    assert not ({e.seed for e in train} & {e.seed for e in held})


def test_metrics_and_pairs(records):
    examples = [data.make_example(r, CFG, min_z=0) for r in records]
    best = data.choice_metrics(examples, [e.chosen for e in examples])
    assert best["teacher_accuracy"] == 1.0 and best["mean_regret"] == 0.0
    for pair in data.preference_pairs(examples, min_z_gap=0.5):
        assert pair["chosen"] != pair["rejected"]
        assert pair["prompt"][0]["role"] == "system"


class FirstCandidate:
    """Stand-in for the model: always the rule's shot (the teacher's first candidate)."""

    source = "model"

    def __init__(self, teacher_cfg):
        self.calls = 0

    def decide(self, shooter, bubbles, next_color=None, lives=None):
        from bubbleshooter.sim.runner import weights_from_overrides
        from bubbleshooter import strategy

        self.calls += 1
        x, y, reason = strategy.choose_target(shooter, bubbles, weights=weights_from_overrides({}))
        return Decision(x, y, reason, source="model")


def test_dagger_records_positions_the_model_reached():
    decider = FirstCandidate(CFG)
    outcome, shots, recs = dagger.play_game(1001, 6, CFG, decider)
    assert decider.calls == shots
    assert recs and all(r["played"] == "model" for r in recs)
    assert all(r["schema"] == dataset.SCHEMA for r in recs)
    _, _, mixed = dagger.play_game(1001, 6, CFG, FirstCandidate(CFG), teacher_mix=1.0)
    assert all(r["played"] == "teacher" for r in mixed)
