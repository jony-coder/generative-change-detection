"""PyTorch model tests (skipped automatically if torch is not installed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gcd.models import ConditionalFlowMatching, ConditionalRealNVP, train  # noqa: E402


def test_flow_is_invertible_and_normalised():
    torch.manual_seed(0)
    m = ConditionalRealNVP(context=24, horizon=8, n_layers=4)
    for p in m.parameters():  # break the identity init so the test is meaningful
        p.data += 0.05 * torch.randn_like(p)
    ctx, x = torch.randn(64, 24), torch.randn(64, 8)
    h = m.encoder(ctx)
    z = x
    for layer in m.layers:
        z, _ = layer(z, h)
    for layer in reversed(m.layers):
        z = layer.inverse(z, h)
    assert torch.allclose(z, x, atol=1e-4)
    assert torch.isfinite(m.log_prob(x, ctx)).all()
    assert m.sample(ctx[:3], 5).shape == (3, 5, 8)


def test_flow_density_integrates_to_one_in_1d():
    # horizon=2 so we can integrate numerically on a grid
    torch.manual_seed(0)
    m = ConditionalRealNVP(context=8, horizon=2, n_layers=4)
    for p in m.parameters():
        p.data += 0.05 * torch.randn_like(p)
    g = torch.linspace(-8, 8, 321)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    pts = torch.stack([xx.ravel(), yy.ravel()], 1)
    ctx = torch.randn(1, 8).expand(len(pts), 8)
    with torch.no_grad():
        mass = torch.exp(m.log_prob(pts, ctx)).sum() * (g[1] - g[0]) ** 2
    assert abs(mass.item() - 1.0) < 0.02


def test_models_learn_a_simple_conditional():
    rng = np.random.default_rng(0)
    ctx = rng.standard_normal((2000, 16)).astype(np.float32)
    fut = (ctx[:, -1:] + 0.1 * rng.standard_normal((2000, 4))).astype(np.float32)  # future = last value + noise
    for M in (ConditionalRealNVP, ConditionalFlowMatching):
        m = M(16, 4)
        info = train(m, ctx, fut, epochs=15, verbose=False, device="cpu")
        assert info["history"][-1]["val"] < info["history"][0]["val"]
    s = m.sample(torch.tensor(ctx[:200]), 64).mean(1).numpy()
    assert np.corrcoef(s[:, 0], ctx[:200, -1])[0, 1] > 0.8
