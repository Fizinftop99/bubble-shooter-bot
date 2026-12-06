"""The rollout teacher as a live decider: rebuild a SimGame from what the bot sees, then let the teacher pick.

The live bot only sees the board, the bubble in hand, the next bubble and the lives, which is all the teacher uses:
its rollouts get a fresh RNG anyway, and with the "noscore" outcome the score does not matter. Two things cannot be
read from the screen and are estimated: max_lives (the lives a push resets to; tracked from the lives counter
jumping up) and the shot count (only seeds the rollouts).

When the screen does not fit the simulator (a colour it does not know, or a row whose shift is not the one the
simulator gives that row) the shot falls back to the rule and the reason is counted, so a live run shows how often
the teacher really decided.
"""
import statistics

from ..decider import Decision, RuleDecider, cell_address
from ..vision import COLOR_TOLERANCE, color_distance
from .engine import PALETTE, START_LIVES, SimGame
from .teacher import OUTCOMES, RolloutTeacher, TeacherConfig


def fast_rule_available():
    try:
        from .. import strategy_fast  # noqa: F401
    except ImportError:
        return False
    return True


def teacher_config(rollouts=5, depth=8, top_k=4, outcome="noscore"):
    return TeacherConfig(top_k=top_k, rollouts=rollouts, depth=depth, fast_rule=fast_rule_available(),
                         **OUTCOMES[outcome])


def palette_index(color):
    """Index of the simulator colour nearest to a screen colour, or None if none is close enough."""
    best = min(range(len(PALETTE)), key=lambda i: color_distance(PALETTE[i], color))
    return best if color_distance(PALETTE[best], color) < COLOR_TOLERANCE else None


class LiveTeacherDecider:
    name = "teacher"

    def __init__(self, weights, cfg=None, log=None):
        self._teacher = RolloutTeacher(weights, cfg or teacher_config())
        self._rule = RuleDecider(weights)
        self._log = log
        self._shots = 0
        self._max_lives = START_LIVES
        self._last_lives = None
        self.latencies_ms = []
        self.fallbacks = {}
        self.model_shots = 0
        self.disagreements = 0

    def sim_state(self, shooter_color, bubbles, next_color=None, lives=None):
        """(SimGame, None) for the screen state, or (None, reason) if it cannot be mapped."""
        board = {}
        for b in bubbles:
            row, col = cell_address((b["x"], b["y"], b["row"]))
            if b["shifted"] != (row % 2 == 1):
                return None, "row shift differs from simulator"
            index = palette_index(b["color"])
            if index is None:
                return None, "unknown colour"
            board[(col, row)] = index
        ready = palette_index(shooter_color)
        if ready is None:
            return None, "unknown colour"
        queue = palette_index(next_color) if next_color is not None else ready
        if queue is None:
            queue = ready
        if lives is not None:
            if self._last_lives is not None and lives > self._last_lives:
                self._max_lives = lives  # a push refilled the magazine to the new maximum
            self._last_lives = lives
            self._max_lives = max(self._max_lives, lives)
        game = SimGame(self._shots)
        game.board = board
        game.ready, game.queue = ready, queue
        game.lives = START_LIVES if lives is None else lives
        game.max_lives = self._max_lives
        game.score = game.pushes = 0
        game.shots = self._shots
        return game, None

    def decide(self, shooter_color, bubbles, next_color=None, lives=None):
        self._shots += 1
        game, problem = self.sim_state(shooter_color, bubbles, next_color, lives)
        if game is None:
            self.fallbacks[problem] = self.fallbacks.get(problem, 0) + 1
            rule = self._rule.decide(shooter_color, bubbles)
            decision = None if rule is None else Decision(rule.x, rule.y, rule.reason, source="rule", fallback=problem)
            return self._record(decision, bubbles)
        decision = self._teacher.bind(game).decide(game.shooter_color(), game.bubbles())
        if decision is not None and decision.source == "teacher":
            self.latencies_ms.append(decision.latency_ms)
            self.model_shots += 1
            self.disagreements += not decision.agrees_with_rule
        return self._record(decision, bubbles)

    def _record(self, decision, bubbles):
        if self._log and decision is not None:
            self._log.write(decision, len(bubbles))
        return decision

    def summary(self):
        fallback_total = sum(self.fallbacks.values())
        asked = self.model_shots + fallback_total
        if not asked:
            return "teacher decider: no decisions"
        reasons = ", ".join(f"{k}: {v}" for k, v in sorted(self.fallbacks.items())) or "none"
        latency = ""
        if self.latencies_ms:
            ordered = sorted(self.latencies_ms)
            p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
            latency = f", latency mean {statistics.mean(ordered):.0f} ms / p95 {p95:.0f} ms"
        return (
            f"teacher decider: {self.model_shots} rollout decisions, fallback rate {fallback_total / asked:.1%} "
            f"({reasons}){latency}, differs from rule in {self.disagreements} of {self.model_shots}"
        )
