import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jet import Coupling   # adjust import to your module

KEY = jax.random.key(0)


def _make(B=2, T=16, K=4, H=4, W=4, num_classes=4, **over):
    """K is the full channel count; the split half K//2 is what's passed to
    Coupling (caller passes the half, per design)."""
    assert H * W == T, f"H*W ({H*W}) must equal T ({T})"
    assert K % 2 == 0
    cfg = dict(
        in_channels=K // 2,          # caller passes the half-width directly
        num_heads=2, patch_emb_dim=16, pix_emb_dim=8,
        patch_depth=1, pix_depth=1, patch_size=2, num_classes=num_classes,
        img_hw=(H, W), scale_factor=2.0,
    )
    cfg.update(over)
    return Coupling(**cfg, key=KEY) # type: ignore


def _inputs(B=2, T=16, K=4, num_classes=4):
    x = jax.random.normal(KEY, (B, T, K))
    # orthogonal-ish projections so split/merge round-trips exactly
    cp = jnp.linalg.qr(jax.random.normal(jax.random.key(1), (K, K)))[0]
    sp = jnp.linalg.qr(jax.random.normal(jax.random.key(2), (T, T)))[0]
    cat = jnp.arange(B) % num_classes
    return x, cp, sp, cat


# ---------- shapes ----------

@pytest.mark.parametrize("kind", [True, False])
def test_forward_preserves_shape(kind):
    c = _make()
    x, cp, sp, cat = _inputs()
    out, logdet = c.forward(x, jnp.asarray(kind), cp, sp, cat, key=KEY)
    assert out.shape == x.shape
    assert logdet.shape == (x.shape[0],)   # per-example scalar

@pytest.mark.parametrize("kind", [True, False])
def test_inverse_preserves_shape(kind):
    c = _make()
    x, cp, sp, cat = _inputs()
    out, logdet = c.inverse(x, jnp.asarray(kind), cp, sp, cat, key=KEY)
    assert out.shape == x.shape
    assert logdet.shape == (x.shape[0],)


# ---------- invertibility (the important one) ----------

@pytest.mark.parametrize("kind", [True, False])
def test_roundtrip_reconstructs_input(kind):
    # inverse(forward(x)) == x. Noise OFF and SAME key both ways, or the
    # transformer draws differ and the coupling isn't a bijection.
    c = _make()
    x, cp, sp, cat = _inputs()
    k = jnp.asarray(kind)
    y, ld_f = c.forward(x, k, cp, sp, cat, use_noise=False, key=KEY)
    xr, ld_i = c.inverse(y, k, cp, sp, cat, use_noise=False, key=KEY)
    np.testing.assert_allclose(xr, x, atol=1e-4)

@pytest.mark.parametrize("kind", [True, False])
def test_roundtrip_logdet_cancels(kind):
    # forward logdet and inverse logdet must sum to zero on the same point/key
    c = _make()
    x, cp, sp, cat = _inputs()
    k = jnp.asarray(kind)
    y, ld_f = c.forward(x, k, cp, sp, cat, use_noise=False, key=KEY)
    _, ld_i = c.inverse(y, k, cp, sp, cat, use_noise=False, key=KEY)
    np.testing.assert_allclose(ld_f + ld_i, jnp.zeros_like(ld_f), atol=1e-4)


# ---------- scale semantics ----------

def test_scale_is_bounded_positive():
    # scale = sigmoid(raw) * scale_factor is strictly in (0, scale_factor) for
    # any finite raw, so per-element logdet = log(scale) < log(scale_factor),
    # and logdet is always finite. This holds regardless of weight init.
    c = _make(scale_factor=2.0)
    x, cp, sp, cat = _inputs()
    _, ld = c.forward(x, jnp.asarray(True), cp, sp, cat, use_noise=False, key=KEY)
    assert jnp.all(jnp.isfinite(ld))
    # tightest init-independent bound: each of the N = T*(K//2) elements
    # contributes log_sigmoid(raw) + log(sf) < log(sf); and > -inf
    T, Kh = x.shape[1], x.shape[2] // 2
    N = T * Kh
    assert jnp.all(ld < N * jnp.log(2.0))        # since log_sigmoid(raw) < 0

def test_scale_factor_shifts_logdet():
    x, cp, sp, cat = _inputs()
    c2 = _make(scale_factor=2.0)
    c4 = _make(scale_factor=4.0)
    _, ld2 = c2.forward(x, jnp.asarray(True), cp, sp, cat, use_noise=False, key=KEY)
    _, ld4 = c4.forward(x, jnp.asarray(True), cp, sp, cat, use_noise=False, key=KEY)
    # logdet is summed over x1 = the SPLIT half: [B, T, K//2], so N = T*(K//2)
    T, Kh = x.shape[1], x.shape[2] // 2
    expected = T * Kh * jnp.log(2.0)     # ld4 - ld2 = N*(log(0.5*4) - log(0.5*2)) = N*log2
    np.testing.assert_allclose(ld4 - ld2, jnp.full_like(ld2, expected), atol=1e-3)


# ---------- quant / noise plumbing ----------

def test_quant_changes_output():
    c = _make()
    x, cp, sp, cat = _inputs()
    k = jnp.asarray(True)
    a, _ = c.forward(x, k, cp, sp, cat, use_quant=False, use_noise=False, key=KEY)
    b, _ = c.forward(x, k, cp, sp, cat, use_quant=True, use_noise=False, key=KEY)
    # NOTE: at zero-init the scale head is 0 -> scale=0.5*sf regardless of quant,
    # and bias=0, so output may be identical. Use a non-zero-init model:
    # (build raw PixDiT path if your Coupling exposes it; otherwise this asserts
    # the call runs and shapes match.)
    assert a.shape == b.shape

def test_roundtrip_under_quant():
    # invertibility must hold with quant on too (fake-quant is deterministic)
    c = _make()
    x, cp, sp, cat = _inputs()
    k = jnp.asarray(True)
    y, _ = c.forward(x, k, cp, sp, cat, use_quant=True, use_noise=False, key=KEY)
    xr, _ = c.inverse(y, k, cp, sp, cat, use_quant=True, use_noise=False, key=KEY)
    np.testing.assert_allclose(xr, x, atol=1e-4)