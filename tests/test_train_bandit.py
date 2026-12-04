import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from bubbleshooter.train import bandit  # noqa: E402


def tiny_model():
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=64,
    )
    return transformers.LlamaForCausalLM(config)


def test_answer_logprobs_match_per_sequence_scoring():
    model = tiny_model().eval()
    prefix, completions = [1, 5, 7, 9], [[11, 12], [13], [14, 15, 16]]
    batch = bandit.answer_logprobs(model, prefix, completions, "cpu")
    for i, c in enumerate(completions):
        ids = torch.tensor([prefix + c])
        logp = torch.log_softmax(model(input_ids=ids).logits[0, :-1], -1)
        expected = sum(logp[len(prefix) - 1 + j, t] for j, t in enumerate(c))
        assert torch.isclose(batch[i], expected, atol=1e-4)


def test_loss_moves_probability_to_positive_advantage():
    logp = torch.zeros(3, requires_grad=True)
    adv = torch.tensor([1.0, 0.0, -1.0])
    loss, parts = bandit.bandit_loss(logp, torch.zeros(3), adv, beta=0.0, mass_weight=0.0)
    loss.backward()
    assert logp.grad[0] < 0 < logp.grad[2]
    assert parts["kl"] == pytest.approx(0.0)


def test_training_a_tiny_model_raises_expected_advantage():
    model = tiny_model()
    prefix, completions = [1, 2, 3], [[10, 4], [11, 4], [12, 4]]
    adv = torch.tensor([2.0, 0.0, -2.0])
    ref = bandit.answer_logprobs(model, prefix, completions, "cpu").detach()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(30):
        loss, parts = bandit.bandit_loss(bandit.answer_logprobs(model, prefix, completions, "cpu"), ref, adv, beta=0.01)
        first = first if first is not None else parts["expected_adv"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert parts["expected_adv"] > first + 0.5
