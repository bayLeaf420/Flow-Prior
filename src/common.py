import jax
import jax.numpy as jnp
import numpy as np
import jax.nn.initializers as init
import equinox as eqx
from jaxtyping import Float, Array, PRNGKeyArray, Bool, Complex64
from typing import Callable, Optional

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = jnp.arange(grid_size, dtype=jnp.float32)
    grid_w = jnp.arange(grid_size, dtype=jnp.float32)
    grid = jnp.meshgrid(grid_w, grid_h)  # here w goes first
    grid = jnp.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = jnp.concatenate(
            [jnp.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )
    return pos_embed


# np -> jnp is enough
def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = jnp.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


# np -> jnp is enough
def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = jnp.arange(embed_dim // 2, dtype=jnp.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = jnp.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = jnp.sin(out)  # (M, D/2)
    emb_cos = jnp.cos(out)  # (M, D/2)

    emb = jnp.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


# stays same
def apply_adaln(x, shift, scale):
    return x * (1 + scale) + shift



def precompute_freqs_cis_2d(dim, height, width, theta=10000.0, scale=16.0):
    """... builds on host with numpy so the result is a constant under any trace."""
    x_pos = np.linspace(0, scale, width)
    y_pos = np.linspace(0, scale, height)
    y_pos, x_pos = np.meshgrid(y_pos, x_pos, indexing="ij")
    y_pos, x_pos = y_pos.reshape(-1), x_pos.reshape(-1)
    assert dim % 4 == 0
    freqs = 1.0 / (theta ** (np.arange(0, dim, 4, dtype=np.float32)[: dim // 4] / dim))
    x_freqs = np.outer(x_pos, freqs).astype(np.float32)
    y_freqs = np.outer(y_pos, freqs).astype(np.float32)
    x_cis = np.cos(x_freqs) + 1j * np.sin(x_freqs)
    y_cis = np.cos(y_freqs) + 1j * np.sin(y_freqs)
    freqs_cis = np.concatenate([x_cis[..., None], y_cis[..., None]], axis=-1)
    return jax.lax.stop_gradient(jnp.asarray(freqs_cis.reshape(height * width, -1).astype(jnp.complex64)))


def precompute_freqs_cis_ex2d(
    dim: int, height: int, width: int, theta: float = 10000.0, scale: float | tuple[float, float] = 1.0,
) -> Complex64[Array, 'N D//2']:
    """As precompute_freqs_cis_2d, but grid extent scales with H/W (per-axis scale)."""
    if isinstance(scale, float):
        scale = (scale, scale)                                   # per-axis (x, y)
    x_pos = jnp.linspace(0, width * scale[0], width)             # type: ignore
    y_pos = jnp.linspace(0, height * scale[1], height)           # type: ignore
    y_pos, x_pos = jnp.meshgrid(y_pos, x_pos, indexing="ij")
    y_pos, x_pos = y_pos.reshape(-1), x_pos.reshape(-1)          # [H*W] each

    freqs = 1.0 / (theta ** (jnp.arange(0, dim, 4)[: dim // 4].astype(jnp.float32) / dim))
    x_freqs = jnp.outer(x_pos, freqs).astype(jnp.float32)        # [H*W, D//4]
    y_freqs = jnp.outer(y_pos, freqs).astype(jnp.float32)        # [H*W, D//4]

    x_cis = jax.lax.complex(jnp.cos(x_freqs), jnp.sin(x_freqs))
    y_cis = jax.lax.complex(jnp.cos(y_freqs), jnp.sin(y_freqs))

    freqs_cis = jnp.concatenate([x_cis[..., None], y_cis[..., None]], axis=-1)
    return jax.lax.stop_gradient(freqs_cis.reshape(height * width, -1))                  # [H*W, D//2]


def apply_rotary_emb(
    xq: Float[Array, 'B N H D'],
    xk: Float[Array, 'B N H D'],
    freqs_cis: Complex64[Array, 'N D//2'],
) -> tuple[Float[Array, 'B N H D'], Float[Array, 'B N H D']]:
    """Apply 2D RoPE to q and k via complex multiplication."""
    freqs_cis = freqs_cis[None, :, None, :]                      # broadcast over B, H

    def to_complex(x):
        """[..., D] real -> [..., D//2] complex (pairs as (re, im))."""
        x = x.astype(jnp.float32).reshape(*x.shape[:-1], -1, 2)
        return jax.lax.complex(x[..., 0], x[..., 1])

    def to_real(x):
        """[..., D//2] complex -> [..., D] real (interleave re, im)."""
        x = jnp.stack([jnp.real(x), jnp.imag(x)], axis=-1)
        return x.reshape(*x.shape[:-2], -1)

    xq_out = to_real(to_complex(xq) * freqs_cis)
    xk_out = to_real(to_complex(xk) * freqs_cis)
    return xq_out.astype(xq.dtype), xk_out.astype(xk.dtype)


def _round_ste(w: Array) -> Array:
    """Round with straight-through gradient (forward: round, backward: identity)."""
    return w + jax.lax.stop_gradient(jnp.round(w) - w)


def _grad_scale(s: Array, factor: float | Float) -> Array:
    """Identity in forward; scales the gradient by `factor` in backward."""
    return s * factor + jax.lax.stop_gradient(s - s * factor)


def _fake_quant(w: Array, scale: Array, bits: int) -> Array:
    """Symmetric per-channel LSQ fake-quantization of `w` (float in, float out)."""
    q_neg = -(2 ** (bits - 1))          # -8 for int4
    q_pos = 2 ** (bits - 1) - 1         #  7 for int4
    grad_factor = 1.0 / jnp.sqrt(w.shape[0] * q_pos)
    scale = jnp.abs(scale) + 1e-12      # scale must be positive
    scale = _grad_scale(scale, grad_factor)
    w = jnp.clip(w / scale, q_neg, q_pos)
    return _round_ste(w) * scale


class BayesianDense(eqx.Module):
    """Bayesian linear layer (local reparam) with weight-only LSQ QAT."""

    w_mu: Float[Array, 'I O']
    w_std: Float[Array, 'I O']
    b_mu: Float[Array, 'O']
    b_std: Float[Array, 'O']
    w_scale: Float[Array, 'O']          # per-output-channel weight scale
    b_scale: Float[Array, '']           # per-tensor bias scale

    use_bias: bool = eqx.field(static=True)
    bits: int = eqx.field(static=True)

    def __init__(
        self, din: int, dout: int,
        mu_initializer: Callable = init.lecun_normal(),
        std_initializer: Callable = init.constant(1.0),
        use_bias: bool = True,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Init weight/bias means, stds, and per-channel LSQ scales."""
        self.use_bias = use_bias
        self.bits = bits

        rdin = 1.0 / float(din)
        keys = jax.random.split(key, 3)
        self.w_mu = mu_initializer(keys[0], (din, dout)) 
        self.w_std = std_initializer(keys[1], (din, dout)) * rdin

        self.b_mu = jnp.zeros((dout,)) if use_bias else jnp.zeros((dout,))
        self.b_std = std_initializer(keys[2], (dout,)) * rdin if use_bias else jnp.zeros((dout,))

        q_pos = 2 ** (bits - 1) - 1
        w_mag = jnp.mean(jnp.abs(self.w_mu), axis=0)
        self.w_scale = jnp.maximum(2.0 * w_mag / jnp.sqrt(q_pos), 1e-4)
        self.b_scale = jnp.maximum(2.0 * jnp.mean(jnp.abs(self.b_mu)) / jnp.sqrt(q_pos), 1e-4)

    def __call__(
        self, x: Float[Array, 'B ... I'], use_quant: bool, use_noise: bool, key: PRNGKeyArray,
    ) -> Float[Array, 'B ... O']:
        """Forward pass; quantizes weights when use_quant, adds reparam noise when use_noise."""
        keys = jax.random.split(key)
        w_mu = self.w_mu

        if use_quant:
            w_mu = _fake_quant(w_mu, self.w_scale, self.bits)

        out = x @ w_mu

        if use_noise:
            w_std = self.w_std
            x_var = (x ** 2) @ (w_std ** 2)
            out = out + jax.random.normal(keys[0], x_var.shape) * jnp.sqrt(x_var + 1e-12)

        if self.use_bias:
            b_mu = self.b_mu
            if use_quant:
                b_mu = _fake_quant(b_mu, self.b_scale, self.bits)
            out = out + b_mu
            if use_noise:
                out = out + jax.random.normal(keys[1], out.shape) * jnp.abs(self.b_std)

        return out


class BayesianRMSNorm(eqx.Module):
    """Bayesian RMSNorm with an optionally quantized, noisy gain."""

    w_mu: Float[Array, 'H']
    w_std: Float[Array, 'H']
    w_scale: Float[Array, '']           # per-tensor gain scale

    variance_epsilon: float = eqx.field(static=True)
    bits: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_size: int,
        bits: int = 8,
        eps: float = 1e-6,
    ) -> None:
        """Init unit gain, zero std, and a scalar LSQ scale."""
        self.w_mu = jnp.ones(hidden_size) 
        rdims = 1.0 / float(hidden_size)
        self.w_std = jnp.ones(hidden_size) * rdims

        q_pos = 2 ** (bits - 1) - 1
        self.w_scale = jnp.maximum(2.0 * jnp.mean(jnp.abs(self.w_mu)) / jnp.sqrt(q_pos), 1e-4)
        self.variance_epsilon = eps
        self.bits = bits

    def __call__(
        self, h: Float[Array, 'B ... H'], use_quant: bool, use_noise: bool, *, key: PRNGKeyArray,
    ) -> Float[Array, 'B ... H']:
        """RMS-normalize `h` over the last axis and apply the gain."""
        input_dtype = h.dtype
        h = h.astype(jnp.float32)
        variance = jnp.mean(jnp.square(h), axis=-1, keepdims=True)
        h = h * jax.lax.rsqrt(variance + self.variance_epsilon)

        w = self.w_mu
        if use_quant:
            w = _fake_quant(w, self.w_scale, self.bits)
        if use_noise:
            w = w + jnp.abs(self.w_std) * jax.random.normal(key, self.w_mu.shape)

        return (w * h).astype(input_dtype)


class BayesianRotaryAttention(eqx.Module):
    """Multi-head attention with 2D RoPE and Bayesian projections."""

    qkv: BayesianDense
    proj: BayesianDense
    q_norm: Optional[BayesianRMSNorm]
    k_norm: Optional[BayesianRMSNorm]
    attn_drop: eqx.nn.Dropout
    proj_drop: eqx.nn.Dropout

    dim: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    att_scale: float = eqx.field(static=True)
    use_qk_norm: bool = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        use_qk_norm: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build qkv/proj projections, optional q/k norms, and dropout."""
        assert dim % num_heads == 0, (
            f"dim should be divisible by num_heads, got {dim} % {num_heads} == {dim % num_heads}"
        )
        keys = jax.random.split(key, 2)

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.att_scale = self.head_dim ** -0.5
        self.use_qk_norm = use_qk_norm

        self.qkv = BayesianDense(dim, dim * 3, use_bias=qkv_bias, bits=bits, key=keys[0])
        self.q_norm = BayesianRMSNorm(self.head_dim, bits=bits) if use_qk_norm else None
        self.k_norm = BayesianRMSNorm(self.head_dim, bits=bits) if use_qk_norm else None

        self.attn_drop = eqx.nn.Dropout(attn_drop)
        self.proj = BayesianDense(dim, dim, bits=bits, key=keys[1])
        self.proj_drop = eqx.nn.Dropout(proj_drop)

    def __call__(
        self,
        x: Float[Array, 'B N C'],
        pos: Float[Array, 'N D//2'],
        mask: Bool[Array, 'N N'] | None,
        use_quant: bool,
        use_noise: bool,
        inference: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, 'B N C']:
        """Project to q/k/v, apply RoPE + attention, then output projection."""
        keys = jax.random.split(key, 5)
        B, N, C = x.shape
        qkv = self.qkv(x, use_quant, use_noise, key=keys[0]).reshape(
            (B, N, 3, self.num_heads, self.head_dim)
        )
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B N H D] each

        if self.use_qk_norm:
            q = self.q_norm(q, use_quant, use_noise, key=keys[1])  # type: ignore
            k = self.k_norm(k, use_quant, use_noise, key=keys[2])  # type: ignore

        q, k = apply_rotary_emb(q, k, freqs_cis=pos)  # [B N H D]

        x = jax.nn.dot_product_attention(q, k, v, mask=mask, scale=self.att_scale)
        x = x.reshape(B, N, C)
        x = self.proj(x, use_quant, use_noise, key=keys[3])
        x = self.proj_drop(x, key=keys[4], inference=inference)
        return x
    

class BayesianMLP(eqx.Module):
    """Two-layer MLP with Bayesian quantized projections and GELU."""

    fc1: BayesianDense
    act: Callable
    fc2: BayesianDense
    drop: eqx.nn.Dropout

    def __init__(
        self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0,
        bits: int = 8, *, key: PRNGKeyArray,
    ) -> None:
        """Build fc1/fc2 as BayesianDense; GELU activation; shared dropout."""
        keys = jax.random.split(key)
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = BayesianDense(dim, hidden_dim, bits=bits, key=keys[0])
        self.act = jax.nn.gelu
        self.fc2 = BayesianDense(hidden_dim, dim, bits=bits, key=keys[1])
        self.drop = eqx.nn.Dropout(drop)

    def __call__(
        self,
        x: Float[Array, 'B ... D'],
        use_quant: bool,
        use_noise: bool,
        inference: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, 'B ... D']:
        """fc1 -> GELU -> drop -> fc2 -> drop, threading quant/noise flags through."""
        keys = jax.random.split(key, 4)
        x = self.fc1(x, use_quant, use_noise, key=keys[0])
        x = self.act(x)
        x = self.drop(x, key=keys[1], inference=inference)
        x = self.fc2(x, use_quant, use_noise, key=keys[2])
        x = self.drop(x, key=keys[3], inference=inference)
        return x
    

class BayesianFeedForward(eqx.Module):
    """SwiGLU-style gated FFN (w2(silu(w1(x)) * w3(x))) with Bayesian quantized linears."""

    w1: BayesianDense
    w2: BayesianDense
    w3: BayesianDense

    def __init__(
        self, dim: int, hidden_dim: int, bits: int = 8, *, key: PRNGKeyArray,
    ) -> None:
        """Build w1/w3 (dim -> hidden) and w2 (hidden -> dim), all bias-free."""
        hidden_dim = int(2 * hidden_dim / 3)
        keys = jax.random.split(key, 3)
        self.w1 = BayesianDense(dim, hidden_dim, use_bias=False, bits=bits, key=keys[0])
        self.w3 = BayesianDense(dim, hidden_dim, use_bias=False, bits=bits, key=keys[1])
        self.w2 = BayesianDense(hidden_dim, dim, use_bias=False, bits=bits, key=keys[2])

    def __call__(
        self,
        x: Float[Array, 'B ... D'],
        use_quant: bool,
        use_noise: bool,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, 'B ... D']:
        """w2(silu(w1(x)) * w3(x)), each linear taking its own noise key."""
        keys = jax.random.split(key, 3)
        gate = jax.nn.silu(self.w1(x, use_quant, use_noise, key=keys[0]))
        value = self.w3(x, use_quant, use_noise, key=keys[1])
        return self.w2(gate * value, use_quant, use_noise, key=keys[2])
    

class BayesianFinalLayer(eqx.Module):
    """Final RMSNorm + linear projection, both Bayesian and quantizable."""

    norm: BayesianRMSNorm
    linear: BayesianDense

    def __init__(
        self, hidden_size: int, out_channels: int, bits: int = 8, *, key: PRNGKeyArray,
    ) -> None:
        """Build the norm (no key needed) and the output projection."""
        self.norm = BayesianRMSNorm(hidden_size, bits=bits)
        self.linear = BayesianDense(
            hidden_size, out_channels, 
            mu_initializer=init.constant(0.0), # 0 so that sigmoid (0) = 0.5 and bias = 0 straight up 
            std_initializer=init.constant(1e-4),
            use_bias=True, bits=bits, key=key
        )

    def __call__(
        self,
        x: Float[Array, 'B ... H'],
        use_quant: bool,
        use_noise: bool,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, 'B ... O']:
        """RMSNorm then project to out_channels, threading quant/noise through both."""
        keys = jax.random.split(key)
        x = self.norm(x, use_quant, use_noise, key=keys[0])
        x = self.linear(x, use_quant, use_noise, key=keys[1])
        return x