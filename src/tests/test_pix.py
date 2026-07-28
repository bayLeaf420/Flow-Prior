import jax, jax.numpy as jnp
import numpy as np
import pytest
import equinox as eqx

from common import (
    BayesianDense, BayesianMLP, BayesianFeedForward,
    BayesianFinalLayer, BayesianRMSNorm, BayesianRotaryAttention,
)
import pixel_vit as M

KEY = jax.random.key(0)


def _flags():
    return [(False, False), (True, False), (False, True), (True, True)]

# ---------- BayesianMLP ----------

@pytest.mark.parametrize("uq,un", _flags())
def test_mlp_shape_all_flags(uq, un):
    mlp = BayesianMLP(16, mlp_ratio=4.0, key=KEY)
    x = jax.random.normal(KEY, (2, 7, 16))
    out = mlp(x, uq, un, inference=True, key=KEY)
    assert out.shape == x.shape

def test_mlp_quant_changes_output():
    mlp = BayesianMLP(16, key=KEY)
    x = jax.random.normal(KEY, (2, 7, 16))
    a = mlp(x, False, False, inference=True, key=KEY)
    b = mlp(x, True, False, inference=True, key=KEY)
    assert not jnp.allclose(a, b)

def test_mlp_inference_disables_dropout():
    mlp = BayesianMLP(16, drop=0.5, key=KEY)
    x = jax.random.normal(KEY, (2, 7, 16))
    # inference=True => deterministic wrt dropout; noise off => fully deterministic
    a = mlp(x, False, False, inference=True, key=jax.random.key(1))
    b = mlp(x, False, False, inference=True, key=jax.random.key(2))
    np.testing.assert_allclose(a, b, atol=1e-5)

# ---------- BayesianFeedForward (SwiGLU) ----------

@pytest.mark.parametrize("uq,un", _flags())
def test_ff_shape_all_flags(uq, un):
    ff = BayesianFeedForward(16, hidden_dim=64, key=KEY)
    x = jax.random.normal(KEY, (2, 5, 16))
    out = ff(x, uq, un, key=KEY)
    assert out.shape == x.shape

def test_ff_hidden_dim_two_thirds():
    # SwiGLU shrinks hidden to int(2*hidden/3); w1 maps dim->hidden
    ff = BayesianFeedForward(16, hidden_dim=64, key=KEY)
    assert ff.w1.w_mu.shape == (16, int(2 * 64 / 3))
    assert ff.w2.w_mu.shape == (int(2 * 64 / 3), 16)

def test_ff_no_bias():
    ff = BayesianFeedForward(16, hidden_dim=64, key=KEY)
    assert ff.w1.use_bias is False and ff.w2.use_bias is False

def test_ff_quant_changes_output():
    ff = BayesianFeedForward(16, hidden_dim=64, key=KEY)
    x = jax.random.normal(KEY, (2, 5, 16))
    a = ff(x, False, False, key=KEY)
    b = ff(x, True, False, key=KEY)
    assert not jnp.allclose(a, b)

# ---------- BayesianFinalLayer ----------

@pytest.mark.parametrize("uq,un", _flags())
def test_final_shape_all_flags(uq, un):
    fl = BayesianFinalLayer(16, out_channels=3, key=KEY)
    x = jax.random.normal(KEY, (2, 5, 16))
    out = fl(x, uq, un, key=KEY)
    assert out.shape == (2, 5, 3)

def test_final_has_bias():
    fl = BayesianFinalLayer(16, out_channels=3, key=KEY)
    assert fl.linear.use_bias is True

# ---------- AugmentedDiTBlock ----------

def test_patch_block_shape():
    D, groups, N = 32, 4, 6
    blk = M.AugmentedDiTBlock(D, groups, key=KEY)
    x = jax.random.normal(KEY, (2, N, D))
    c = jax.random.normal(KEY, (2, 1, D))
    head_dim = D // groups
    pos = jax.random.normal(KEY, (N, head_dim // 2))
    out = blk(x, c, pos, None, True, False, False, key=KEY)  # use_class_embed=True
    assert out.shape == (2, N, D)

def test_patch_block_no_class_embed_ignores_c():
    # use_class_embed=False => modulation is 1.0, c never read; pass a dummy
    D, groups, N = 32, 4, 6
    blk = M.AugmentedDiTBlock(D, groups, key=KEY)
    x = jax.random.normal(KEY, (2, N, D))
    head_dim = D // groups
    pos = jax.random.normal(KEY, (N, head_dim // 2))
    out = blk(x, None, pos, None, False, False, False, key=KEY)
    assert out.shape == (2, N, D)

# ---------- PiTBlock ----------

def test_pit_block_shape():
    pixel_dim, ctx, p, groups = 8, 32, 2, 4
    H = W = 8
    P2 = p * p
    Hs, Ws = H // p, W // p
    BL = 2 * Hs * Ws
    blk = M.PiTBlock(pixel_dim, ctx, patch_size=p, num_heads=groups, key=KEY)
    x = jax.random.normal(KEY, (BL, P2, pixel_dim))
    s_cond = jax.random.normal(KEY, (BL, ctx))
    out = blk(x, s_cond, H, W, p, False, False, None, key=KEY)
    assert out.shape == (BL, P2, pixel_dim)

def test_pit_block_wrong_pixel_dim_raises():
    blk = M.PiTBlock(8, 32, patch_size=2, num_heads=4, key=KEY)
    x = jax.random.normal(KEY, (4, 4, 7))    # 7 != pixel_dim 8
    s_cond = jax.random.normal(KEY, (4, 32))
    with pytest.raises(ValueError):
        blk(x, s_cond, 4, 4, 2, False, False, None, key=KEY)

# ---------- PixDiT smoke ----------

def test_pixdit_constructs_and_runs():
    # small config; will surface the field-declaration and unbound-c bugs
    model = M.make_pixdit(
        key=KEY, in_channels=3, num_groups=2, hidden_size=16,
        pixel_hidden_size=8, patch_depth=1, pixel_depth=1, patch_size=2,
        num_classes=4,
    )
    x = jax.random.normal(KEY, (2, 3, 8, 8))
    y = jnp.array([0, 1])
    scale, bias = model(x, y, False, False, True, key=KEY)
    assert scale.shape == (2, 3, 8, 8)
    assert bias.shape == (2, 3, 8, 8)

def test_pixdit_quant_changes_output():
    # NOTE: use raw PixDiT, not make_pixdit — _init_weights zeros the final
    # layers, so a make_pixdit model outputs all-zeros and quant can't show through.
    model = M.PixDiT(
        key=KEY, in_channels=3, num_groups=2, hidden_size=16,
        pixel_hidden_size=8, patch_depth=1, pixel_depth=1, patch_size=2,
        num_classes=4,
    )
    x = jax.random.normal(KEY, (2, 3, 8, 8))
    y = jnp.array([0, 1])
    s_fp, _ = model(x, y, False, False, True, key=KEY)
    s_q, _ = model(x, y, True, False, True, key=KEY)
    assert not jnp.allclose(s_fp, s_q)

def test_pixdit_zero_init_final_layers():
    # make_pixdit zeros the final projections -> output is all zeros at init
    model = M.make_pixdit(
        key=KEY, in_channels=3, num_groups=2, hidden_size=16,
        pixel_hidden_size=8, patch_depth=1, pixel_depth=1, patch_size=2,
        num_classes=4,
    )
    assert jnp.all(model.final_layer_scale.linear.w_mu == 0)
    assert jnp.all(model.final_layer_bias.linear.w_mu == 0)
    x = jax.random.normal(KEY, (2, 3, 8, 8))
    y = jnp.array([0, 1])
    scale, bias = model(x, y, False, False, True, key=KEY)
    np.testing.assert_allclose(scale, 0.0)
    np.testing.assert_allclose(bias, 0.0)
    

def test_pixdit_scale_bias_differ():
    # regression for bug #6: bias head must consume x_bias, not x_pixels,
    # so scale and bias outputs should differ (different blocks + heads)
    model = M.make_pixdit(
        key=KEY, in_channels=3, num_groups=2, hidden_size=16,
        pixel_hidden_size=8, patch_depth=1, pixel_depth=1, patch_size=2,
        num_classes=4,
    )
    x = jax.random.normal(KEY, (2, 3, 8, 8))
    y = jnp.array([0, 1])
    scale, bias = model(x, y, False, False, True, key=KEY)
    # after _init_weights zeros the final layers they'd both be ~0; this test is
    # meaningful only pre-zero-init, so build without it:
    raw = M.PixDiT(key=KEY, in_channels=3, num_groups=2, hidden_size=16,
                   pixel_hidden_size=8, patch_depth=1, pixel_depth=1,
                   patch_size=2, num_classes=4)
    scale, bias = raw(x, y, False, False, True, key=KEY)
    assert not jnp.allclose(scale, bias)