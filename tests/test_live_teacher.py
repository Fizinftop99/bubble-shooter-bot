from bubbleshooter.config import StrategyWeights
from bubbleshooter.sim.engine import SimGame
from bubbleshooter.sim.live_teacher import LiveTeacherDecider, palette_index, teacher_config
from bubbleshooter.sim.engine import PALETTE


def screen(game):
    return game.shooter_color(), game.bubbles(), game.next_color(), game.lives


def test_palette_index_takes_nearby_screen_colours():
    for i, (r, g, b) in enumerate(PALETTE):
        assert palette_index((r, g, b)) == i
        assert palette_index((min(255, r + 12), max(0, g - 10), b)) == i
    assert palette_index((128, 128, 128)) is None


def test_sim_state_rebuilds_what_the_screen_shows():
    game = SimGame(7)
    for _ in range(25):  # pops, drops and lost lives move the state away from the opening board
        game.shoot((200 + 7 * game.shots % 200, 250))
        if game.is_over:
            break
    decider = LiveTeacherDecider(StrategyWeights(), teacher_config(rollouts=2, depth=2))
    twin, problem = decider.sim_state(*screen(game))
    assert problem is None
    assert twin.board == game.board
    assert (twin.ready, twin.queue, twin.lives) == (game.ready, game.queue, game.lives)


def test_live_teacher_plays_a_simulated_game_without_fallbacks():
    game = SimGame(3)
    decider = LiveTeacherDecider(StrategyWeights(), teacher_config(rollouts=2, depth=4))
    for _ in range(40):
        if game.is_over:
            break
        decision = decider.decide(*screen(game))
        game.shoot((decision.x, decision.y))
    assert decider.fallbacks == {}
    assert decider.model_shots > 0
    assert "teacher decider" in decider.summary()


def test_shift_mismatch_falls_back_to_the_rule():
    game = SimGame(1)
    shooter, bubbles, next_color, lives = screen(game)
    bubbles = [{**b, "shifted": not b["shifted"]} if b["row"] == 0 else b for b in bubbles]
    decider = LiveTeacherDecider(StrategyWeights(), teacher_config(rollouts=2, depth=2))
    decision = decider.decide(shooter, bubbles, next_color, lives)
    assert decision.source == "rule" and decision.fallback == "row shift differs from simulator"
