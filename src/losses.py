import jax
import jax.numpy as jnp
import equinox as eqx

from common import BayesianDense, BayesianRMSNorm, _fake_quant
from jet import Model
from typing import NamedTuple
from jaxtyping import Array, Float, Int, PRNGKeyArray


class LossAux(NamedTuple):
    reconstruction_loss: Float[Array, ""]
    latent_kl_divergence: Float[Array, ""]
    weight_kl_divergence: Float[Array, ""]


def erf_reconstruction_loss(
    mean: Float[Array, "B H W C"],
    lnvar: Float[Array, "B H W C"],
    target: Float[Array, "B H W C"],
    bin_width: float = 1 / 255,
    low_edge: float = 0.0,
    high_edge: float = 1.0,
) -> Float[Array, ""]:
    """Discretized-Gaussian NLL (nats) per image, summed over pixels.

    Interior bins integrate the Gaussian over [target - half_bin, target + half_bin].
    The lowest bin (target == low_edge) integrates (-inf, low_edge + half_bin],
    and the highest bin (target == high_edge) integrates [high_edge - half_bin, +inf),
    so saturated pixels get their full tail mass (PixelCNN++-style edge handling).
    """
    lnvar = jnp.clip(lnvar, -25.0, 25.0)
    inv_std = jnp.exp(-0.5 * lnvar)
    half_bin = 0.5 * bin_width

    lower = (target - half_bin - mean) * inv_std
    upper = (target + half_bin - mean) * inv_std

    # --- interior: stable log(Phi(upper) - Phi(lower)) ---
    flip = (lower + upper) > 0.0
    a = jnp.where(flip, -upper, lower)              # smaller edge
    b = jnp.where(flip, -lower, upper)              # larger edge (b >= a)
    log_cdf_a = jax.scipy.special.log_ndtr(a)
    log_cdf_b = jax.scipy.special.log_ndtr(b)
    delta = log_cdf_a - log_cdf_b                   # <= 0
    log_prob_interior = log_cdf_b + _log1mexp(delta)

    # --- boundary bins ---
    log_prob_low = jax.scipy.special.log_ndtr(upper)
    log_prob_high = jax.scipy.special.log_ndtr(-lower)

    # --- select per pixel ---
    at_low = target <= low_edge + half_bin
    at_high = target >= high_edge - half_bin
    log_prob = jnp.where(
        at_low, log_prob_low,
        jnp.where(at_high, log_prob_high, log_prob_interior),
    )

    nll = -log_prob
    return jnp.mean(jnp.sum(nll, axis=(1, 2, 3)))


def _log1mexp(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Stable log(1 - exp(x)) for x <= 0 (Mächler's two-branch form)."""
    x = jnp.minimum(x, -1e-7)          # keep strictly negative: log1mexp(0) = -inf otherwise
    return jnp.where(
        x > -jnp.log(2.0),
        jnp.log(-jnp.expm1(x)),
        jnp.log1p(-jnp.exp(x)),
    )


def _gaussian_kl_divergence(
    post_mu: Float[Array, "..."],
    post_std: Float[Array, "..."],
    prior_mu: Float[Array, "..."] | float,
    prior_std: Float[Array, "..."] | float,
) -> Float[Array, ""]:
    """
    KL-divergence of a Gaussian posterior w.r.t. a Gaussian prior, parameterized
    by standard deviations. Posterior is the approximating distribution, prior the
    assumed true one.

    Args:
      post_mu: posterior mean, any shape.
      post_std: posterior std (diagonal), any broadcastable shape. abs() is applied
        so a sign-flipped std is treated as its magnitude.
      prior_mu: prior mean, any broadcastable shape (or scalar).
      prior_std: prior std, any broadcastable shape (or scalar).

    Returns:
      Scalar D_kl(post || prior), summed over all axes.
    """
    post_std = jnp.absolute(post_std) + 1e-12    # keep positive; avoid log(0)/div-by-0
    prior_std = jnp.absolute(prior_std) + 1e-12

    elementwise_kl = (
        jnp.log(prior_std / post_std)
        + (post_std**2 + (post_mu - prior_mu)**2) / (2.0 * prior_std**2)
        - 0.5
    )
    return jnp.sum(elementwise_kl)   # sum over all axes


def bayesian_kl_loss(
    model: eqx.Module,
    prior_mu: float = 0.0,
    prior_std: float = 1.0,
) -> Float[Array, ""]:
    """Total KL divergence of all Bayesian weights against a Gaussian prior.

    Walks the module tree, finds every BayesianDense / BayesianRMSNorm, and sums
    _gaussian_kl_divergence(mu, std, prior_mu, prior_std) over each of their
    (w_mu, w_std) and (b_mu, b_std) parameters. This is the KL term of the ELBO;
    scale it by a beta (or 1/dataset_size) at the call site.

    Args:
      model: any eqx.Module containing Bayesian submodules (PixDiT, Model, etc.).
      prior_mu, prior_std: the shared Gaussian prior (default standard normal).

    Returns:
      Scalar total KL, summed over every Bayesian parameter in the model.
    """
    def _is_bayesian(node) -> bool:
        return isinstance(node, (BayesianDense, BayesianRMSNorm))

    modules = [
        n for n in jax.tree_util.tree_leaves(model, is_leaf=_is_bayesian)
        if _is_bayesian(n)
    ]

    total = jnp.asarray(0.0)
    for m in modules:
        total = total + _gaussian_kl_divergence(m.w_mu, m.w_std, prior_mu, prior_std)
        if isinstance(m, BayesianDense) and m.use_bias:
            total = total + _gaussian_kl_divergence(m.b_mu, m.b_std, prior_mu, prior_std)

    return total


def bayesian_recon_loss(
    model: eqx.Module,
    base_model: eqx.Module,
) -> Float[Array, '']:

    def _is_bayesian(node):
        return isinstance(node, (BayesianDense, BayesianRMSNorm))
    
    model_modules = [
        n for n in jax.tree_util.tree_leaves(model, is_leaf=_is_bayesian) if _is_bayesian(n)
    ]
    base_modules = [
        n for n in jax.tree_util.tree_leaves(base_model, is_leaf=_is_bayesian) if _is_bayesian(n)
    ]
    total = jnp.asarray(0.0)
    for m, b in zip(model_modules, base_modules):
        total += erf_reconstruction_loss(b.w_mu, b.w_std, _fake_quant(m.w_mu, m.w_scale, m.bits))
        if isinstance(model, BayesianDense) and m.use_bias:
            total += erf_reconstruction_loss(b.b_mu, b.b_std, _fake_quant(m.w_mu, m.w_scale, m.bits))
    return total


def _standard_normal_logprob(z: Float[Array, "B ..."]) -> Float[Array, "B"]:
    """log N(z; 0, I) per example, summed over all non-batch axes -> [B]."""
    logp = -0.5 * (z**2 + jnp.log(2.0 * jnp.pi))
    return jnp.sum(logp, axis=tuple(range(1, z.ndim)))


def _uniform_dequantize(
    x: Float[Array, "B H W C"],
    key: PRNGKeyArray,
    num_levels: float = 256.0,
) -> tuple[Float[Array, "B H W C"], Float[Array, "B"]]:
    """Add centered uniform noise to discrete pixel data and return the log-lik correction.

    Discrete x has no continuous density. Dequantizing with u ~ U[-1/(2L), 1/(2L))
    turns it into continuous data whose continuous-flow NLL is a valid VARIATIONAL
    LOWER BOUND on the discrete log-likelihood (Theis et al., 2016), given a
    -log(L) per-dimension correction. Centering the noise on 0 keeps x_deq centered
    on the original pixel value rather than biased upward by half a bin.

    Returns:
        x_deq: x + u, same shape.
        logdet_dequant: per-example [B] correction, -D*log(L) (D = dims/example).
                        Depends only on the interval WIDTH (1/L), unchanged by centering.
    """
    half = 0.5 / num_levels
    u = jax.random.uniform(key, x.shape, minval=-half, maxval=half)   # U[-1/2L, 1/2L)
    x_deq = x + u
    D = x[0].size
    logdet_dequant = jnp.full((x.shape[0],), -D * jnp.log(num_levels))
    return x_deq, logdet_dequant


def compute_flow_loss(
    model: Model,
    x: Float[Array, "B H W C"],
    key: PRNGKeyArray,
    kl_weight_scale: Float[Array, ""],
    use_quant: bool,
    use_noise: bool,
    context: Int[Array, "B"] | None = None,
    use_class_embed: bool = False,
    prior_std: float = 1.0,
    num_levels: float = 256.0,
) -> tuple[Float[Array, ""], LossAux]:
    """Flow training loss: dequantized NLL (bits/dim-compatible) + Bayesian weight KL.

    log p(x) >= log p_base(z) + logdet_flow + logdet_dequant,  z = forward(x + u),
    with u ~ U[-1/2L, 1/2L). Loss = mean batch NLL + kl_weight_scale * (weight KL / B).

    Args:
        x: discrete pixel image in [0, 1], [B, H, W, C]. Must NOT be pre-dequantized.
        key: PRNG key; split for dequant noise and the Bayesian weight noise.
        kl_weight_scale: 1/n_images_per_epoch (weight KL acts once per epoch).
        num_levels: quantization levels (256 for 8-bit).
    """
    B = x.shape[0]
    k_deq, k_model = jax.random.split(key)

    x_deq, logdet_dequant = _uniform_dequantize(x, k_deq, num_levels)

    z, logdet_flow = model.forward(
        x_deq, context, use_quant=use_quant, use_noise=use_noise,
        use_class_embed=use_class_embed, key=k_model,
    )
    log_px = _standard_normal_logprob(z) + logdet_flow + logdet_dequant   # [B]
    nll = jnp.mean(-log_px)

    weight_kl = kl_weight_scale * bayesian_kl_loss(model, prior_std=prior_std) / B

    total = nll + weight_kl
    return total, LossAux(
        reconstruction_loss=nll,
        latent_kl_divergence=jnp.asarray(0.0),
        weight_kl_divergence=weight_kl,
    )


def compute_flow_validation_loss(
    model: Model,
    x: Float[Array, "B H W C"],
    key: PRNGKeyArray,
    context: Int[Array, "B"] | None = None,
    use_class_embed: bool = True,
    use_quant: bool=False,
    num_levels: float = 256.0,
) -> Float[Array, ""]:
    """Validation NLL: dequantized, noise OFF, quant OFF (deterministic bound)."""
    k_deq, k_model = jax.random.split(key)
    x_deq, logdet_dequant = _uniform_dequantize(x, k_deq, num_levels)
    z, logdet_flow = model.forward(
        x_deq, context, use_quant=use_quant, use_noise=False,
        use_class_embed=use_class_embed, key=k_model,
    )
    log_px = _standard_normal_logprob(z) + logdet_flow + logdet_dequant
    return jnp.mean(-log_px)