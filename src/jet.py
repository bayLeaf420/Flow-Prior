import jax
import jax.numpy as jnp
import equinox as eqx
import einops
import itertools
from jaxtyping import Array, Float, Int, Bool, PRNGKeyArray

from pixel_vit import PixDiT, _patch_pos


# =====================================================================
# Coupling
# =====================================================================

class Coupling(eqx.Module):
    """Affine coupling layer with a PixDiT predicting bias/scale.

    Channel-wise (kind=True) and spatial (kind=False) couplings share one
    transformer, selected at call time via jax.lax.cond. Tokens flow as
    [B, T, Kh] (Kh = post-split half-width); they are reshaped to an image
    [B, Kh, H, W] for PixDiT with H*W == T.
    """

    transformer: PixDiT
    scale_factor: float = eqx.field(static=True)
    img_hw: tuple[int, int] = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,          # POST-SPLIT half-width (= x1.shape[-1])
        num_heads: int,
        patch_emb_dim: int,
        pix_emb_dim: int,
        patch_depth: int,
        pix_depth: int,
        patch_size: int,
        num_classes: int,
        img_hw: tuple[int, int],
        scale_factor: float = 1.8,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build the PixDiT that predicts (raw_scale, bias) for the split half."""
        keys = jax.random.split(key)
        self.scale_factor = float(scale_factor)
        self.img_hw = (int(img_hw[0]), int(img_hw[1]))
        self.transformer = PixDiT(
            in_channels=in_channels,
            num_groups=num_heads,
            hidden_size=patch_emb_dim,
            pixel_hidden_size=pix_emb_dim,
            patch_depth=patch_depth,
            pixel_depth=pix_depth,
            patch_size=patch_size,
            num_classes=num_classes,
            bits=bits,
            key=keys[0],
        )

    # ---- channel-wise split / merge ----

    def _split_channels(
        self, x: Float[Array, "B T K"], channel_proj: Float[Array, "K K"]
    ) -> tuple[Float[Array, "B T Kh"], Float[Array, "B T Kh"]]:
        """Mix channels by channel_proj, split in half along the channel axis."""
        x = jnp.einsum("ijk,kl->ijl", x, channel_proj, precision="highest")
        x1, x2 = jnp.split(x, 2, axis=-1)
        return x1, x2

    def _merge_channels(
        self, x1: Float[Array, "B T Kh"], x2: Float[Array, "B T Kh"],
        channel_proj: Float[Array, "K K"],
    ) -> Float[Array, "B T K"]:
        """Inverse of _split_channels."""
        x = jnp.concatenate([x1, x2], axis=-1)
        x = jnp.einsum("ijk,kl->ijl", x, channel_proj.T, precision="highest")
        return x

    # ---- spatial split / merge ----

    def _split_spatial(
        self, x: Float[Array, "B T K"], spatial_proj: Float[Array, "T T"]
    ) -> tuple[Float[Array, "B Th2 Kh"], Float[Array, "B Th2 Kh"]]:
        """Mix tokens by spatial_proj, split along the token axis, then fold a
        factor of 2 from channels back onto tokens so the shape matches the
        channel-wise path ([B, T, Kh])."""
        x = jnp.einsum("ijk,jl->ilk", x, spatial_proj, precision="highest")
        x1, x2 = jnp.split(x, 2, axis=-2)
        cut = lambda a: einops.rearrange(a, "... n (s c) -> ... (n s) c", s=2)
        x1, x2 = jax.tree.map(cut, (x1, x2))
        return x1, x2

    def _merge_spatial(
        self, x1: Float[Array, "B Th2 Kh"], x2: Float[Array, "B Th2 Kh"],
        spatial_proj: Float[Array, "T T"],
    ) -> Float[Array, "B T K"]:
        """Inverse of _split_spatial."""
        uncut = lambda a: einops.rearrange(a, "... (n s) c -> ... n (s c)", s=2)
        x1, x2 = jax.tree.map(uncut, (x1, x2))
        x = jnp.concatenate([x1, x2], axis=-2)
        x = jnp.einsum("ijk,jl->ilk", x, spatial_proj.T, precision="highest")
        return x

    # ---- transformer wrapper: tokens <-> image, sigmoid-squashed scale ----

    def _predict(
        self,
        x1: Float[Array, "B T Kh"],
        category: Int[Array, "B"] | None,
        use_quant: bool,
        use_noise: bool,
        use_class_embed: bool,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B T Kh"], Float[Array, "B T Kh"], Float[Array, "B"]]:
        """Run PixDiT on x1 and return (bias, scale, logdet).

        scale = sigmoid(raw_scale) * scale_factor (strictly in (0, scale_factor));
        logdet = sum over non-batch axes of log_sigmoid(raw_scale) + log(scale_factor).
        """
        B, T, Kh = x1.shape
        H, W = self.img_hw
        if H * W != T:
            raise ValueError(f"img_hw {self.img_hw} implies {H * W} tokens but x1 has T={T}")

        # tokens -> image: [B, T, Kh] -> [B, H, W, Kh] -> [B, Kh, H, W]
        img = x1.reshape(B, H, W, Kh).transpose(0, 3, 1, 2)

        # first head is the raw scale logit, second is bias
        raw_scale_img, bias_img = self.transformer(
            img, category, use_quant, use_noise, use_class_embed, key=key # type: ignore
        )

        to_tok = lambda a: a.transpose(0, 2, 3, 1).reshape(B, T, Kh)
        raw_scale, bias = to_tok(raw_scale_img), to_tok(bias_img)

        # Soft clamp
        raw_scale = 5.0 * jnp.tanh(raw_scale / 5.0)

        scale = jax.nn.sigmoid(raw_scale) * self.scale_factor
        logdet = jax.nn.log_sigmoid(raw_scale) + jnp.log(self.scale_factor)
        logdet = jnp.sum(logdet, axis=tuple(range(1, logdet.ndim)))   # [B]
        return bias, scale, logdet

    # ---- forward / inverse ----

    def forward(
        self,
        x: Float[Array, "B T K"],
        kind: Bool[Array, ""],
        channel_proj: Float[Array, "K K"],
        spatial_proj: Float[Array, "T T"],
        category: Int[Array, "B"] | None = None,
        use_quant: bool = False,
        use_noise: bool = False,
        use_class_embed: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B T K"], Float[Array, "B"]]:
        """Channel (kind=True) or spatial (kind=False) coupling. Returns (x, logdet)."""
        x1, x2 = jax.lax.cond(
            kind,
            lambda z: self._split_channels(z, channel_proj),
            lambda z: self._split_spatial(z, spatial_proj),
            x,
        ) # type: ignore
        bias, scale, logdet = self._predict(
            x1, category, use_quant, use_noise, use_class_embed, key=key
        )
        x2 = (x2 + bias) * scale
        x = jax.lax.cond(
            kind,
            lambda z1, z2: self._merge_channels(z1, z2, channel_proj),
            lambda z1, z2: self._merge_spatial(z1, z2, spatial_proj),
            x1, x2,
        )
        return x, logdet

    def inverse(
        self,
        x: Float[Array, "B T K"],
        kind: Bool[Array, ""],
        channel_proj: Float[Array, "K K"],
        spatial_proj: Float[Array, "T T"],
        category: Int[Array, "B"] | None = None,
        use_quant: bool = False,
        use_noise: bool = False,
        use_class_embed: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B T K"], Float[Array, "B"]]:
        """Inverse coupling. Returns (x, -logdet)."""
        x1, x2 = jax.lax.cond(
            kind,
            lambda z: self._split_channels(z, channel_proj),
            lambda z: self._split_spatial(z, spatial_proj),
            x,
        )
        bias, scale, logdet = self._predict(
            x1, category, use_quant, use_noise, use_class_embed, key=key
        )
        x2 = (x2 / scale) - bias
        x = jax.lax.cond(
            kind,
            lambda z1, z2: self._merge_channels(z1, z2, channel_proj),
            lambda z1, z2: self._merge_spatial(z1, z2, spatial_proj),
            x1, x2,
        )
        return x, -logdet


# =====================================================================
# Projection buffers (frozen, never trained)
# =====================================================================

def _channels_coupling_init(
    depth: int, image_shape: tuple[int, int, int], ps: int, proj_kinds: tuple[str, ...]
) -> Float[Array, "depth C C"]:
    """Stacked channel-permutation matrices, one [C, C] per layer (C = c*ps*ps)."""
    assert image_shape[-3] % ps == 0 and image_shape[-2] % ps == 0
    C = image_shape[-1] * ps * ps
    w = jnp.zeros((depth, C, C))
    k = jax.random.key(0)
    for i, kind in enumerate(proj_kinds):
        if kind == "random":
            p = jax.random.permutation(jax.random.fold_in(k, i), C)
            w = w.at[i, p, jnp.arange(C)].set(1.0)
        elif kind == "zero":
            pass
        else:
            raise ValueError(f"Unknown channel proj kind: {kind}")
    return w


def _spatial_coupling_init(
    depth: int, image_shape: tuple[int, int, int], ps: int, proj_kinds: tuple[str, ...]
) -> Float[Array, "depth N N"]:
    """Stacked spatial-shuffle matrices, one [N, N] per layer (N = nh*nw tokens)."""
    assert image_shape[-3] % ps == 0 and image_shape[-2] % ps == 0
    nh, nw = image_shape[-3] // ps, image_shape[-2] // ps
    N = nh * nw
    w = jnp.zeros((depth, N, N))
    for i, kind in enumerate(proj_kinds):
        if kind.startswith("vstripes"):
            idx1, idx2 = jnp.arange(N)[::2], jnp.arange(1, N)[::2]
        elif kind.startswith("hstripes"):
            idx1 = jnp.where((jnp.arange(N) // nw) % 2 == 0, size=N // 2)[0]
            idx2 = jnp.where((jnp.arange(N) // nw) % 2 == 1, size=N // 2)[0]
        elif kind.startswith("checkerboard"):
            vals = jnp.arange(N).reshape(nh, nw) + jnp.arange(nh).reshape(nh, 1)
            idx1 = jnp.where((vals.flatten() % 2) == 0, size=N // 2)[0]
            idx2 = jnp.where((vals.flatten() % 2) == 1, size=N // 2)[0]
        elif kind == "zero":
            continue
        else:
            raise ValueError(f"Unknown spatial proj kind: {kind}")
        if kind.endswith("-inv"):
            idx1, idx2 = idx2, idx1
        w = w.at[i, idx1, jnp.arange(N // 2)].set(1.0)
        w = w.at[i, idx2, jnp.arange(N // 2, N)].set(1.0)
    return w


def _interleave(depth, kinds, channel_projs, spatial_projs):
    """Expand the (kinds, projs) cycles into per-layer (kind_int, c_kind, s_kind)."""
    def gen():
        ks = itertools.cycle(kinds)
        cc = itertools.cycle(channel_projs)
        sc = itertools.cycle(spatial_projs)
        while True:
            k = next(ks)
            if k == "channels":
                yield 1, next(cc), "zero"
            elif k == "spatial":
                yield 0, "zero", next(sc)
            else:
                raise ValueError(f"Unknown coupling kind: {k}")
    kind_ints, c_kinds, s_kinds = zip(*itertools.islice(gen(), depth))
    return jnp.array(kind_ints), c_kinds, s_kinds


# =====================================================================
# Model (the flow)
# =====================================================================

class Model(eqx.Module):
    """Jet normalizing flow: a stack of `depth` couplings run with fori_loop.

    Layer parameters are stacked on a leading [depth] axis and dynamically
    indexed inside the loop; the channel/spatial projection matrices and the
    per-layer kinds are frozen buffers.
    """

    couplings: Coupling                 # stacked: array leaves carry a leading [depth]
    c_proj: Float[Array, "depth C C"]   # frozen buffer
    s_proj: Float[Array, "depth N N"]   # frozen buffer
    kinds: Int[Array, "depth"]          # 1 = channels, 0 = spatial

    depth: int 
    ps: int
    H: int 
    W: int 
    C: int

    def __init__(
        self,
        image_shape: tuple[int, int, int],   # (H, W, C), NHWC
        depth: int = 2,
        block_depth: int = 1,
        emb_dim: int = 256,
        num_heads: int = 4,
        scale_factor: float = 2.0,
        ps: int = 4,
        channels_coupling_projs=("random",),
        spatial_coupling_projs=("checkerboard", "checkerboard-inv"),
        kinds=("channels", "channels", "spatial"),
        patch_size: int = 2,
        num_classes: int = 1000,
        pix_emb_dim: int = 64,
        pix_depth: int = 4,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build frozen projections and a vmapped stack of identical couplings."""
        self.depth = int(depth)
        self.ps = int(ps)

        kind_ints, c_kinds, s_kinds = _interleave(
            depth, kinds, channels_coupling_projs, spatial_coupling_projs
        )
        self.kinds = kind_ints
        self.c_proj = _channels_coupling_init(depth, image_shape, ps, c_kinds)
        self.s_proj = _spatial_coupling_init(depth, image_shape, ps, s_kinds)

        self.H, self.W, self.C = image_shape
        nh, nw = self.H // ps, self.W // ps
        token_dim = self.C * ps * ps
        assert token_dim % 2 == 0, f"token_dim {token_dim} must be even to split in half"
        half = token_dim // 2            # PixDiT sees the split half
        img_hw = (nh, nw)                   # tokens reshape to this grid

        # pre-warm so the table is a host constant before any fori_loop trace touches it
        _patch_pos(emb_dim // num_heads, nh, nw)
        
        keys = jax.random.split(key, depth)
        make = lambda k: Coupling(
            in_channels=half, num_heads=num_heads, patch_emb_dim=emb_dim,
            pix_emb_dim=pix_emb_dim, patch_depth=block_depth, pix_depth=pix_depth,
            patch_size=patch_size, num_classes=num_classes, img_hw=img_hw,
            scale_factor=scale_factor, bits=bits, key=k,
        )
        self.couplings = eqx.filter_vmap(make)(keys)



    def _run(
        self,
        x: Float[Array, "B H W C"],
        context: Int[Array, "B"] | None,
        use_quant: bool,
        use_noise: bool,
        use_class_embed: bool,
        reverse: bool,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B H W C"], Float[Array, "B"]]:
        """Shared forward/inverse driver: patchify, fori_loop over layers, unpatchify."""
        params, static = eqx.partition(self.couplings, eqx.is_inexact_array)
        c_proj = jax.lax.stop_gradient(self.c_proj)   # frozen
        s_proj = jax.lax.stop_gradient(self.s_proj)

        x = einops.rearrange(x, "b (h hp) (w wp) c -> b (h w) (hp wp c)", hp=self.ps, wp=self.ps)
        B = x.shape[0]

        def body(i, carry):
            x, logdet, k = carry
            idx = self.depth - 1 - i if reverse else i   # reverse layer order for inverse
            layer = eqx.combine(jax.tree.map(lambda a: a[idx], params), static)
            k, sub = jax.random.split(k)
            fn = layer.inverse if reverse else layer.forward
            x, ld = fn(
                x, self.kinds[idx], c_proj[idx], s_proj[idx], context,
                use_quant, use_noise, use_class_embed, key=sub,
            )
            return x, logdet + ld, k

        x, logdet, _ = jax.lax.fori_loop(0, self.depth, body, (x, jnp.zeros((B,)), key))

        # h = jnp.round(x.shape[1] ** 0.5).astype(int)
        # x = einops.rearrange(x, "b (h w) (hp wp c) -> b (h hp) (w wp) c", hp=self.ps, wp=self.ps, h=self.H, w=self.W, c=self.C)
        # Remove this line (it's unused and was causing tracers before):
        # h = jnp.round(x.shape[1] ** 0.5).astype(int)

        # Compute patch dimensions once (they are static):
        h_patches = self.H // self.ps
        w_patches = self.W // self.ps

        # Then unpatchify:
        x = einops.rearrange(
            x,
            "b (h w) (hp wp c) -> b (h hp) (w wp) c",
            hp=self.ps,
            wp=self.ps,
            h=h_patches,
            w=w_patches,
            c=self.C,
        )
        return x, logdet

    def forward(
        self,
        x: Float[Array, "B H W C"],
        context: Int[Array, "B"] | None = None,
        use_quant: bool = False,
        use_noise: bool = False,
        use_class_embed: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B H W C"], Float[Array, "B"]]:
        """Data -> latent. Returns (z, total_logdet summed over layers)."""
        return self._run(x, context, use_quant, use_noise, use_class_embed, reverse=False, key=key)

    def inverse(
        self,
        x: Float[Array, "B H W C"],
        context: Int[Array, "B"] | None = None,
        use_quant: bool = False,
        use_noise: bool = False,
        use_class_embed: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B H W C"], Float[Array, "B"]]:
        """Latent -> data. Runs layers in reverse; returns (x, total_logdet)."""
        return self._run(x, context, use_quant, use_noise, use_class_embed, reverse=True, key=key)
            