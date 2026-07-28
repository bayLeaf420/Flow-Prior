import jax
import jax.numpy as jnp
import numpy as np
import math
import pytest
import equinox as eqx

import losses as L
from losses import (
    _gaussian_kl_divergence, _standard_normal_logprob, _uniform_dequantize,
    _log1mexp, bayesian_kl_loss, erf_reconstruction_loss,
    compute_flow_loss, compute_flow_validation_loss, LossAux,
)
from common import BayesianDense, BayesianRMSNorm
from jet import Model

KEY = jax.random.key(0)


# ============ _gaussian_kl_divergence ============

def test_kl_zero_when_equal():
    # KL(p || p) = 0 exactly
    mu = jax.random.normal(KEY, (5, 3))
    std = jnp.abs(jax.random.normal(jax.random.key(1), (5, 3))) + 0.1
    kl = _gaussian_kl_divergence(mu, std, mu, std)
    np.testing.assert_allclose(kl, 0.0, atol=1e-4)

def test_kl_matches_closed_form_scalar():
    # single 1-D Gaussian vs standard normal: KL = 0.5(sigma^2 + mu^2 - 1 - 2 ln sigma)
    mu, std = 0.7, 1.5
    expected = 0.5 * (std**2 + mu**2 - 1.0 - 2.0 * math.log(std))
    kl = _gaussian_kl_divergence(jnp.array([mu]), jnp.array([std]), 0.0, 1.0)
    np.testing.assert_allclose(kl, expected, atol=1e-5)

def test_kl_nonnegative():
    # KL >= 0 for any posterior vs any prior
    for seed in range(5):
        k = jax.random.key(seed)
        mu = jax.random.normal(k, (8,))
        std = jnp.abs(jax.random.normal(k, (8,))) + 0.05
        kl = _gaussian_kl_divergence(mu, std, 0.0, 1.0)
        assert kl >= -1e-5

def test_kl_handles_negative_std_via_abs():
    # a sign-flipped std must give the same KL as its magnitude
    mu = jnp.array([0.3, -0.2])
    std = jnp.array([0.8, 1.2])
    kl_pos = _gaussian_kl_divergence(mu, std, 0.0, 1.0)
    kl_neg = _gaussian_kl_divergence(mu, -std, 0.0, 1.0)
    np.testing.assert_allclose(kl_pos, kl_neg, atol=1e-6)

def test_kl_finite_at_zero_std():
    # the +1e-12 floor keeps it finite (not nan/inf) when std collapses to 0
    kl = _gaussian_kl_divergence(jnp.array([0.0]), jnp.array([0.0]), 0.0, 1.0)
    assert jnp.isfinite(kl)


# ============ _standard_normal_logprob ============

def test_stdnorm_logprob_matches_formula():
    z = jax.random.normal(KEY, (4, 3, 2))
    got = _standard_normal_logprob(z)
    # per-example: sum over non-batch of -0.5(z^2 + log 2pi)
    D = z[0].size
    want = jnp.sum(-0.5 * (z**2 + math.log(2 * math.pi)).reshape(4, -1), axis=1)
    np.testing.assert_allclose(got, want, atol=1e-5)
    assert got.shape == (4,)

def test_stdnorm_logprob_peaks_at_zero():
    # density is maximized at z=0, so logprob(0) > logprob(anything else)
    zero = jnp.zeros((1, 5))
    off = jnp.ones((1, 5))
    assert _standard_normal_logprob(zero)[0] > _standard_normal_logprob(off)[0]


# ============ _uniform_dequantize ============

def test_dequant_noise_in_range():
    # centered noise now lives in [-1/(2L), 1/(2L))
    x = jnp.zeros((3, 4, 4, 2))
    xd, ld = _uniform_dequantize(x, KEY, num_levels=256.0)
    u = xd - x
    half = 0.5 / 256.0
    assert jnp.all(u >= -half) and jnp.all(u < half)

def test_dequant_noise_is_centered():
    # mean of the noise should sit near 0, not +half_bin (the old [0,1/L) bias)
    x = jnp.zeros((256, 16, 16, 3))               # large sample for a tight mean
    xd, _ = _uniform_dequantize(x, KEY, num_levels=256.0)
    u = xd - x
    np.testing.assert_allclose(jnp.mean(u), 0.0, atol=1e-4)

def test_dequant_correction_unchanged_by_centering():
    # the -D*log(L) term depends only on interval width, which centering doesn't touch
    x = jnp.zeros((2, 4, 4, 3))
    _, ld = _uniform_dequantize(x, KEY, num_levels=256.0)
    D = 4 * 4 * 3
    np.testing.assert_allclose(ld, jnp.full((2,), -D * math.log(256.0)), atol=1e-4)
    assert ld.shape == (2,)

def test_dequant_shape_preserved():
    x = jax.random.uniform(KEY, (2, 8, 8, 3))
    xd, _ = _uniform_dequantize(x, KEY)
    assert xd.shape == x.shape

# ============ _log1mexp ============

def test_log1mexp_matches_naive_midrange():
    # for moderately negative x, compare to a direct log(1 - exp(x))
    x = jnp.array([-0.5, -1.0, -2.0, -5.0])
    got = _log1mexp(x)
    want = jnp.log(1.0 - jnp.exp(x))
    np.testing.assert_allclose(got, want, atol=1e-5)

def test_log1mexp_finite_near_zero():
    # x just below 0 must stay finite (the clamp guards log1mexp(0) = -inf)
    assert jnp.isfinite(_log1mexp(jnp.array(-1e-9)))


# ============ erf_reconstruction_loss ============

def test_erf_recon_nonnegative():
    B = 2
    mean = jax.random.uniform(KEY, (B, 4, 4, 3))
    lnvar = jnp.zeros((B, 4, 4, 3))
    target = jax.random.uniform(jax.random.key(1), (B, 4, 4, 3))
    loss = erf_reconstruction_loss(mean, lnvar, target)
    assert loss >= 0.0 and jnp.isfinite(loss)

def test_erf_recon_lower_when_mean_matches():
    # NLL should drop when the predicted mean sits on the target
    target = jnp.full((1, 2, 2, 1), 0.5)
    lnvar = jnp.full((1, 2, 2, 1), -6.0)          # fairly confident
    good = erf_reconstruction_loss(target, lnvar, target)
    bad = erf_reconstruction_loss(target + 0.3, lnvar, target)
    assert good < bad


# ============ bayesian_kl_loss ============

def _tiny_model():
    return Model(
        image_shape=(8, 8, 2), depth=2, block_depth=1, emb_dim=16, num_heads=2,
        ps=2, patch_size=2, num_classes=4, pix_emb_dim=8, pix_depth=1,
        kinds=("channels", "spatial"), key=KEY,
    )

def test_bayesian_kl_finds_all_modules():
    # a single BayesianDense: KL should equal the manual sum of its w and b terms
    layer = BayesianDense(4, 6, use_bias=True,
                          std_initializer=lambda k, s: jnp.ones(s) * 0.5, key=KEY)
    total = bayesian_kl_loss(layer, prior_std=1.0)
    manual = (_gaussian_kl_divergence(layer.w_mu, layer.w_std, 0.0, 1.0)
              + _gaussian_kl_divergence(layer.b_mu, layer.b_std, 0.0, 1.0))
    np.testing.assert_allclose(total, manual, atol=1e-4)

def test_bayesian_kl_skips_placeholder_bias():
    # use_bias=False: only the weight term should count, not the zero placeholder
    layer = BayesianDense(4, 6, use_bias=False,
                          std_initializer=lambda k, s: jnp.ones(s) * 0.5, key=KEY)
    total = bayesian_kl_loss(layer, prior_std=1.0)
    weight_only = _gaussian_kl_divergence(layer.w_mu, layer.w_std, 0.0, 1.0)
    np.testing.assert_allclose(total, weight_only, atol=1e-4)

def test_bayesian_kl_ignores_quant_scales():
    # KL must not depend on w_scale/b_scale (they're LSQ scales, not distributions).
    # Perturb w_scale and confirm the KL is unchanged.
    layer = BayesianDense(4, 6, key=KEY)
    bumped = eqx.tree_at(lambda m: m.w_scale, layer, layer.w_scale + 5.0)
    np.testing.assert_allclose(
        bayesian_kl_loss(layer), bayesian_kl_loss(bumped), atol=1e-6
    )

def test_bayesian_kl_traverses_nested_model():
    m = _tiny_model()
    kl = bayesian_kl_loss(m)
    assert jnp.isfinite(kl) and kl > 0.0   # many Bayesian layers, std-init ~0 -> large


# ============ compute_flow_loss ============

def _flow_inputs(B=2, H=8, W=8, C=2, num_classes=4):
    x = jax.random.uniform(KEY, (B, H, W, C))     # pixel-ish in [0,1]
    y = jnp.arange(B) % num_classes
    return x, y

def test_flow_loss_runs_and_shapes():
    m = _tiny_model()
    x, y = _flow_inputs()
    total, aux = compute_flow_loss(m, x, KEY, kl_weight_scale=jnp.asarray(1e-3), context=y)
    assert total.shape == () and jnp.isfinite(total)
    assert isinstance(aux, LossAux)
    assert aux.latent_kl_divergence == 0.0           # flow has no latent KL
    np.testing.assert_allclose(aux.reconstruction_loss + aux.weight_kl_divergence,
                               total, atol=1e-4)

def test_flow_loss_weight_kl_scales():
    # weight_kl term is linear in kl_weight_scale
    m = _tiny_model()
    x, y = _flow_inputs()
    _, a1 = compute_flow_loss(m, x, KEY, kl_weight_scale=jnp.asarray(1.0),
                              context=y, use_noise=False)
    _, a2 = compute_flow_loss(m, x, KEY, kl_weight_scale=jnp.asarray(2.0),
                              context=y, use_noise=False)
    np.testing.assert_allclose(a2.weight_kl_divergence,
                               2.0 * a1.weight_kl_divergence, rtol=1e-4)

def test_flow_loss_differentiable():
    # gradient must flow to the Bayesian params (this is the training signal)
    m = _tiny_model()
    x, y = _flow_inputs()
    def loss_fn(model):
        total, _ = compute_flow_loss(model, x, KEY, jnp.asarray(1e-3),
                                     context=y, use_noise=False)
        return total
    grads = eqx.filter_grad(loss_fn)(m)
    # some weight-mean leaf should have a nonzero gradient
    leaves = [g for g in jax.tree_util.tree_leaves(grads) if eqx.is_inexact_array(g)]
    assert any(jnp.any(g != 0) for g in leaves)


# ============ compute_flow_validation_loss ============

def test_validation_is_deterministic_in_weights():
    # noise OFF => repeated calls with the SAME key are identical; and since weights
    # are fixed, two different MODEL-noise keys shouldn't matter (noise is off).
    m = _tiny_model()
    x, y = _flow_inputs()
    a = compute_flow_validation_loss(m, x, KEY, context=y)
    b = compute_flow_validation_loss(m, x, KEY, context=y)
    np.testing.assert_allclose(a, b, atol=1e-5)

def test_validation_finite():
    m = _tiny_model()
    x, y = _flow_inputs()
    v = compute_flow_validation_loss(m, x, KEY, context=y)
    assert jnp.isfinite(v)