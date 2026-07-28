import jax
import jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx

from common import (
    BayesianDense,
    BayesianRotaryAttention,
    BayesianRMSNorm,
    _round_ste,
    _grad_scale,
    _fake_quant,
)

KEY = jax.random.key(0)
B, I, O = 4, 5, 6

# ---------- _round_ste ----------

def test_round_ste_forward_matches_round():
    x = jnp.array([-1.4, -0.5, 0.2, 0.5, 2.9])
    np.testing.assert_allclose(_round_ste(x), jnp.round(x))

def test_round_ste_gradient_is_identity():
    g = jax.grad(lambda x: _round_ste(x).sum())(jnp.array([0.2, 1.7, -3.3]))
    np.testing.assert_allclose(g, jnp.ones(3))

# ---------- _grad_scale ----------

def test_grad_scale_forward_is_noop():
    s = jnp.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(_grad_scale(s, 0.1), s)

def test_grad_scale_scales_gradient():
    factor = 0.25
    g = jax.grad(lambda s: _grad_scale(s, factor).sum())(jnp.array([1.0, 2.0]))
    np.testing.assert_allclose(g, jnp.full(2, factor))

# ---------- _fake_quant ----------

def test_fake_quant_range_is_signed():
    w = jnp.linspace(-5, 5, 101)
    scale = jnp.array(0.1)
    out = _fake_quant(w, scale, bits=4)
    levels = jnp.unique(jnp.round(out / jnp.abs(scale)))
    assert levels.min() < 0
    assert levels.min() >= -8 and levels.max() <= 7

def test_fake_quant_collapse_regression():
    out = _fake_quant(jnp.linspace(-1, 1, 50), jnp.array(0.05), bits=4)
    assert jnp.unique(out).size > 1

def test_fake_quant_is_on_grid():
    w = jax.random.normal(KEY, (64,))
    scale = jnp.array(0.03)
    out = _fake_quant(w, scale, bits=8)
    idx = jnp.argmax(jnp.abs(out))
    grid = jnp.round(jnp.clip(w / (jnp.abs(scale) + 1e-12), -128, 127))
    eff = out[idx] / grid[idx]
    ratios = out / eff
    np.testing.assert_allclose(ratios, jnp.round(ratios), atol=1e-4)

def test_fake_quant_clips_outliers():
    out = _fake_quant(jnp.array([1e3, -1e3]), jnp.array(1.0), bits=4)
    assert out[0] > 0 and out[1] < 0
    assert jnp.abs(out[0]) <= 7 * 2

def test_fake_quant_gradient_flows_to_weights_and_scale():
    w = jax.random.normal(KEY, (16,))
    scale = jnp.array(0.1)
    gw, gs = jax.grad(lambda w, s: _fake_quant(w, s, 4).sum(), argnums=(0, 1))(w, scale)
    assert jnp.any(gw != 0)
    assert gs != 0

# ---------- BayesianDense construction ----------

@pytest.mark.parametrize("use_bias", [True, False])
def test_dense_constructs_both_bias_modes(use_bias):
    layer = BayesianDense(I, O, use_bias=use_bias, key=KEY)
    assert layer.w_mu.shape == (I, O)

def test_dense_w_scale_shape_is_output():
    layer = BayesianDense(I, O, key=KEY)
    assert layer.w_scale.shape == (O,)

# ---------- BayesianDense forward ----------
# call signature: layer(x, use_quant, use_noise, key=...)

def test_dense_output_shape():
    layer = BayesianDense(I, O, key=KEY)
    x = jax.random.normal(KEY, (B, I))
    out = layer(x, False, False, key=KEY)
    assert out.shape == (B, O)

def test_dense_batched_leading_dims():
    layer = BayesianDense(I, O, key=KEY)
    x = jax.random.normal(KEY, (2, 3, I))
    out = layer(x, False, False, key=KEY)
    assert out.shape == (2, 3, O)

def test_dense_noise_off_is_deterministic():
    # noise OFF at call time -> key must not matter
    layer = BayesianDense(I, O, std_initializer=lambda k, s: jnp.ones(s), key=KEY)
    x = jax.random.normal(KEY, (B, I))
    a = layer(x, False, False, key=jax.random.key(1))
    b = layer(x, False, False, key=jax.random.key(2))
    np.testing.assert_allclose(a, b)

def test_dense_noise_on_is_stochastic():
    # nonzero std at construction, noise ON at call time -> key changes output
    layer = BayesianDense(I, O, std_initializer=lambda k, s: jnp.ones(s), key=KEY)
    x = jax.random.normal(KEY, (B, I))
    a = layer(x, False, True, key=jax.random.key(1))
    b = layer(x, False, True, key=jax.random.key(2))
    assert not jnp.allclose(a, b)

def test_dense_noise_flag_toggles_determinism():
    # same model, same key: noise off is a subset of noise on being different
    layer = BayesianDense(I, O, std_initializer=lambda k, s: jnp.ones(s), key=KEY)
    x = jax.random.normal(KEY, (B, I))
    off = layer(x, False, False, key=KEY)
    on = layer(x, False, True, key=KEY)
    assert not jnp.allclose(off, on)   # noise term shifts the output

def test_dense_quant_changes_output_but_keeps_shape():
    layer = BayesianDense(I, O, bits=4, key=KEY)
    x = jax.random.normal(KEY, (B, I))
    out_fp = layer(x, False, False, key=KEY)   # quant off
    out_q = layer(x, True, False, key=KEY)     # quant on
    assert out_fp.shape == out_q.shape == (B, O)
    assert not jnp.allclose(out_fp, out_q)

# ---------- jit / static branches ----------

def test_dense_jits_with_quant_branch():
    layer = BayesianDense(I, O, bits=8, key=KEY)
    x = jax.random.normal(KEY, (B, I))
    # use_quant / use_noise are Python bools -> static args, branches resolve at trace time
    fn = eqx.filter_jit(lambda m, x, q, n: m(x, q, n, key=KEY))
    out = fn(layer, x, True, False)
    assert out.shape == (B, O)

# ---------- BayesianRMSNorm ----------
# call signature: norm(h, use_quant, use_noise, key=...)

def test_rmsnorm_constructs():
    norm = BayesianRMSNorm(8)
    assert norm.w_mu.shape == (8,)

def test_rmsnorm_normalizes():
    norm = BayesianRMSNorm(8)
    h = jax.random.normal(KEY, (2, 4, 8)) * 10 + 3
    out = norm(h, False, False, key=KEY)
    rms = jnp.sqrt(jnp.mean(out ** 2, axis=-1))
    np.testing.assert_allclose(rms, jnp.ones_like(rms), atol=1e-3)

def test_rmsnorm_output_shape_preserved():
    norm = BayesianRMSNorm(8, bits=8)
    h = jax.random.normal(KEY, (2, 4, 8))
    assert norm(h, True, False, key=KEY).shape == (2, 4, 8)

# ---------- BayesianRotaryAttention ----------
# call signature: attn(x, pos, mask, use_quant, use_noise, inference=False, *, key=...)

def _attn_inputs(dim=16, num_heads=4, N=9):
    head_dim = dim // num_heads
    x = jax.random.normal(KEY, (B, N, dim))
    pos = jax.random.normal(KEY, (N, head_dim // 2))   # per-head RoPE table
    mask = jnp.ones((N, N), dtype=bool)
    return x, pos, mask

def test_attention_output_shape():
    dim, num_heads = 16, 4
    attn = BayesianRotaryAttention(dim, num_heads=num_heads, key=KEY)
    x, pos, mask = _attn_inputs(dim, num_heads)
    out = attn(x, pos, mask, False, False, inference=True, key=KEY)
    assert out.shape == (B, 9, dim)

def test_attention_quant_changes_output():
    dim, num_heads = 16, 4
    attn = BayesianRotaryAttention(dim, num_heads=num_heads, bits=4, key=KEY)
    x, pos, mask = _attn_inputs(dim, num_heads)
    out_fp = attn(x, pos, mask, False, False, inference=True, key=KEY)
    out_q = attn(x, pos, mask, True, False, inference=True, key=KEY)
    assert out_fp.shape == out_q.shape
    assert not jnp.allclose(out_fp, out_q)


if __name__ == "__main__":
    test_dense_quant_changes_output_but_keeps_shape()