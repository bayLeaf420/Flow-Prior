import jax
import jax.numpy as jnp
import equinox as eqx

from typing import Type, Callable
from jaxtyping import Array, Float, Complex64, PRNGKeyArray
import functools


from common import (
    BayesianDense,
    BayesianFeedForward,
    BayesianMLP,
    BayesianRMSNorm,
    BayesianRotaryAttention,
    BayesianFinalLayer,
    apply_adaln,
    get_2d_sincos_pos_embed,
    get_2d_sincos_pos_embed_from_grid,
    precompute_freqs_cis_2d,
)


def _patch_pos(head_dim: int, hs: int, ws: int) -> Complex64[Array, "L Dh"]:
    """Cached 2D RoPE table for an hs x ws patch grid; folded into the trace by jit."""
    return precompute_freqs_cis_2d(head_dim, hs, ws)


def _patchify(x: Float[Array, "B C H W"], p: int) -> Float[Array, "B L Cp2"]:
    """Unfold [B,C,H,W] into patch tokens [B, Hs*Ws, C*p*p] (channel-major within patch)."""
    B, C, H, W = x.shape
    Hs, Ws = H // p, W // p
    x = x.reshape(B, C, Hs, p, Ws, p)
    x = jnp.transpose(x, (0, 2, 4, 1, 3, 5))       # [B, Hs, Ws, C, p, p]
    return x.reshape(B, Hs * Ws, C * p * p)        # [B, L, C*p^2]


def _unpatchify(
    x: Float[Array, "B L Cp2"], p: int, H: int, W: int, C: int
) -> Float[Array, "B C H W"]:
    """Fold patch tokens back to an image; exact inverse of _patchify."""
    Hs, Ws = H // p, W // p
    B = x.shape[0]
    x = x.reshape(B, Hs, Ws, C, p, p)
    x = jnp.transpose(x, (0, 3, 1, 4, 2, 5))       # [B, C, Hs, p, Ws, p]
    return x.reshape(B, C, H, W)


def _rope_pos(
    rope_fn: Callable, head_dim: int, height: int, width: int
) -> Complex64[Array, "L Dh"]:
    """2D RoPE table for an (height, width) grid; a trace-time constant under jit."""
    return rope_fn(head_dim, height, width)


class ClassEmbedder(eqx.Module):
    """Class-label embedding table, scaled down at init for stability."""

    embedding_table: eqx.nn.Embedding
    num_classes: int = eqx.field(static=True)

    def __init__(self, num_classes: int, hidden_size: int, *, key: PRNGKeyArray) -> None:
        """Build the embedding table and rescale its weights by 0.02."""
        emb = eqx.nn.Embedding(num_classes, hidden_size, key=key)
        # FIX: cannot mutate a frozen submodule in place (self.x.weight *= ...);
        # rebuild the table functionally instead.
        self.embedding_table = eqx.tree_at(lambda e: e.weight, emb, emb.weight * 0.02)
        self.num_classes = num_classes

    def __call__(self, labels: Float[Array, "B"]) -> Float[Array, "B D"]:
        """Look up label embeddings."""
        return jax.vmap(self.embedding_table)(labels)


class PatchTokenEmbedder(eqx.Module):
    """Linear patch projection with an optional post-norm."""

    in_chans: int
    embed_dim: int
    proj: BayesianDense
    norm: eqx.nn.LayerNorm | eqx.nn.Identity

    def __init__(
        self,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Type | None = None,
        use_bias: bool = True,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build the projection and (optionally) a norm layer."""
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = BayesianDense(in_chans, embed_dim, use_bias=use_bias, bits=bits, key=key)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else eqx.nn.Identity()

    def __call__(
        self,
        x: Float[Array, "B L Cin"],
        use_quant: bool,
        use_noise: bool,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "B L D"]:
        """Project then normalize patch tokens."""
        return self.norm(self.proj(x, use_quant, use_noise, key=key))


class AugmentedDiTBlock(eqx.Module):
    """Patch-stream DiT block: adaLN-modulated attention + MLP with residual gates."""

    norm1: BayesianRMSNorm
    attn: BayesianRotaryAttention
    norm2: BayesianRMSNorm
    mlp: BayesianFeedForward
    adaLN_modulation: Callable | BayesianDense

    def __init__(
        self, hidden_size: int, groups: int, mlp_ratio: float = 4.0,
        adaLN_modulation: Callable | None = None, bits: int = 8,
        *, key: PRNGKeyArray,
    ) -> None:
        """Build norms, attention, MLP, and the 6-way adaLN projection."""
        keys = jax.random.split(key, 3)
        self.norm1 = BayesianRMSNorm(hidden_size, bits=bits, eps=1e-6)
        self.attn = BayesianRotaryAttention(
            hidden_size, num_heads=groups, qkv_bias=False, bits=bits, key=keys[0]
        )
        self.norm2 = BayesianRMSNorm(hidden_size, bits=bits, eps=1e-6)  # FIX: was missing bits
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = BayesianFeedForward(hidden_size, mlp_hidden_dim, bits=bits, key=keys[1])
        self.adaLN_modulation = (
            adaLN_modulation if adaLN_modulation is not None
            else BayesianDense(hidden_size, 6 * hidden_size, use_bias=True, bits=bits, key=keys[2])
            # FIX: was missing bits
        )

    def __call__(
        self,
        x: Float[Array, "B L D"],
        c: Float[Array, "B 1 D"] | None,
        pos: Complex64[Array, "L Dh"],
        mask: Float[Array, "L L"] | None,
        use_class_embed: bool,
        use_quant: bool,
        use_noise: bool,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "B L D"]:
        """Modulate, attend, and MLP with adaLN shift/scale/gate."""
        keys = jax.random.split(key, 5)  # FIX: was 4, keys[3] was reused
        if use_class_embed:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(
                self.adaLN_modulation(c, use_quant, use_noise, key=keys[0]), 6, axis=-1 # type: ignore
                # FIX: arg order was (use_noise, use_quant) — swapped
            )
        else:
            shift_msa = scale_msa = shift_mlp = scale_mlp = jnp.asarray(0.0)
            gate_msa = gate_mlp = jnp.asarray(1.0)

        x = x + gate_msa * self.attn(
            apply_adaln(self.norm1(x, use_quant, use_noise, key=keys[1]), shift_msa, scale_msa),
            pos, mask, use_quant, use_noise, key=keys[2],
        )
        x = x + gate_mlp * self.mlp(
            apply_adaln(self.norm2(x, use_quant, use_noise, key=keys[3]), shift_mlp, scale_mlp),
            use_quant, use_noise, key=keys[4],   # FIX: was keys[3] (collision with norm2)
        )
        return x


class PixelTokenEmbedder(eqx.Module):
    """Project pixels to the pixel-stream width and add 2D sincos positions."""

    in_channels: int
    hidden_size_output: int
    use_pixel_abs_pos: bool
    proj: BayesianDense

    def __init__(
        self, in_channels: int, hidden_size_output: int,
        use_pixel_abs_pos: bool = True, bits: int = 8, *, key: PRNGKeyArray,
    ) -> None:
        """Build the channel projection."""
        self.in_channels = int(in_channels)
        self.hidden_size_output = int(hidden_size_output)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.proj = BayesianDense(self.in_channels, self.hidden_size_output, bits=bits, key=key)

    def _fetch_pixel_pos_image(self, height: int, width: int, dtype) -> Float[Array, "HW D"]:
        """2D sincos positional table for an height x width grid."""
        if height == width:
            return get_2d_sincos_pos_embed(self.hidden_size_output, height)
        grid_h = jnp.arange(height, dtype=jnp.float32)
        grid_w = jnp.arange(width, dtype=jnp.float32)
        grid = jnp.stack(jnp.meshgrid(grid_w, grid_h), axis=0).reshape(2, 1, height, width)
        return get_2d_sincos_pos_embed_from_grid(self.hidden_size_output, grid)

    def __call__(
        self,
        inputs: Float[Array, "B C H W"],
        use_quant: bool,
        use_noise: bool,
        img_height: int | None = None,
        img_width: int | None = None,
        patch_size: int | None = None,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "BL P2 D"]:
        """Embed every pixel and regroup into per-patch pixel tokens."""
        if inputs.ndim != 4:
            raise ValueError("PixelTokenEmbedder expects inputs of shape [B,C,H,W]")
        assert img_height is not None and img_width is not None and patch_size is not None
        B, C, H, W = inputs.shape
        assert H == img_height and W == img_width
        assert (H % patch_size == 0) and (W % patch_size == 0)
        Hs, Ws = H // patch_size, W // patch_size
        P2 = patch_size * patch_size

        x = jnp.permute_dims(inputs, (0, 2, 3, 1))         # [B,C,H,W] -> [B,H,W,C]
        x = self.proj(x, use_quant, use_noise, key=key)    # FIX: key was positional
        if self.use_pixel_abs_pos:
            pos_full = self._fetch_pixel_pos_image(H, W, inputs.dtype)
            pos_full = pos_full.reshape(H, W, self.hidden_size_output)
            x = x + pos_full[jnp.newaxis, :, :, :]

        x = x.reshape(B, Hs, patch_size, Ws, patch_size, self.hidden_size_output)
        x = jnp.permute_dims(x, (0, 1, 3, 2, 4, 5))        # [B, Hs, Ws, P, P, D]
        return x.reshape(B * Hs * Ws, P2, self.hidden_size_output)  # [B*L, P^2, D]


class PiTBlock(eqx.Module):
    """Pixel block: adaLN-modulate pixels, compress each patch to one attention token,
    attend across the L patches, expand back, then per-pixel MLP.
    BL = B*L flattened patch-batch, P2 = patch_size**2, C = pixel_dim."""

    pixel_dim: int
    context_dim: int
    patch_size: int
    attn_dim: int
    num_heads: int
    n_mod: int
    adaln_post_modulation: bool
    rope_fn: Callable = eqx.field(static=True)

    compress_to_attn: BayesianDense
    expand_from_attn: BayesianDense
    norm1: BayesianRMSNorm
    attn: BayesianRotaryAttention
    norm2: BayesianRMSNorm
    mlp: BayesianMLP
    adaLN_modulation: BayesianDense

    def __init__(
        self,
        pixel_hidden_size: int,
        patch_hidden_size: int,
        patch_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_hidden_size: int | None = None,
        attn_num_heads: int | None = None,
        rope_fn: Callable | None = None,
        adaln_post_modulation: bool = False,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build compress/expand projections, attention, MLP, and adaLN.
        rope_fn must be a module-level function; a lambda/partial defeats the cache."""
        self.pixel_dim = int(pixel_hidden_size)
        self.context_dim = int(patch_hidden_size)
        self.patch_size = int(patch_size)
        self.attn_dim = int(attn_hidden_size) if attn_hidden_size is not None else self.context_dim
        self.num_heads = int(attn_num_heads) if attn_num_heads is not None else int(num_heads)
        assert self.attn_dim % self.num_heads == 0, (
            f"attn_dim {self.attn_dim} not divisible by num_heads {self.num_heads}"
        )
        self.adaln_post_modulation = bool(adaln_post_modulation)
        self.n_mod = 4 if self.adaln_post_modulation else 6
        self.rope_fn = rope_fn if rope_fn is not None else precompute_freqs_cis_2d

        p2 = self.patch_size * self.patch_size
        keys = jax.random.split(key, 5)

        self.compress_to_attn = BayesianDense(p2 * self.pixel_dim, self.attn_dim, use_bias=True, bits=bits, key=keys[0])
        self.expand_from_attn = BayesianDense(self.attn_dim, p2 * self.pixel_dim, use_bias=True, bits=bits, key=keys[1])
        self.norm1 = BayesianRMSNorm(self.pixel_dim, bits=bits, eps=1e-6)
        self.attn = BayesianRotaryAttention(
            self.attn_dim, num_heads=self.num_heads, qkv_bias=False, bits=bits, key=keys[2]
        )
        self.norm2 = BayesianRMSNorm(self.pixel_dim, bits=bits, eps=1e-6)
        self.mlp = BayesianMLP(self.pixel_dim, mlp_ratio=mlp_ratio, bits=bits, key=keys[3])
        self.adaLN_modulation = BayesianDense(
            self.context_dim, self.n_mod * self.pixel_dim * p2, use_bias=True, bits=bits, key=keys[4]
        )

    def __call__(
        self,
        x: Float[Array, "BL P2 C"],
        s_cond: Float[Array, "BL context"],
        image_height: int,
        image_width: int,
        patch_size: int,
        use_quant: bool,
        use_noise: bool,
        mask: Float[Array, "L L"] | None = None,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "BL P2 C"]:
        """One dual-level pixel block. image_* and patch_size are static ints (retrace on change)."""
        keys = jax.random.split(key, 10)
        BL, P2, C = x.shape
        if C != self.pixel_dim:
            raise ValueError(f"PiTBlock expected pixel_dim={self.pixel_dim}, got {C}")
        assert image_height % patch_size == 0 and image_width % patch_size == 0
        Hs, Ws = image_height // patch_size, image_width // patch_size
        L = Hs * Ws
        B = BL // L

        cond = self.adaLN_modulation(s_cond, use_quant, use_noise, key=keys[0]).reshape(
            BL, P2, self.n_mod * self.pixel_dim
        )

        if self.adaln_post_modulation:
            scale1, shift1, scale2, shift2 = jnp.split(cond, 4, axis=-1)
            x_norm = self.norm1(x, use_quant, use_noise, key=keys[1])
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(cond, 6, axis=-1)
            x_norm = apply_adaln(self.norm1(x, use_quant, use_noise, key=keys[2]), shift_msa, scale_msa)

        # --- patch-level attention ---
        x_flat = x_norm.reshape(BL, P2 * self.pixel_dim)
        x_comp = self.compress_to_attn(x_flat, use_quant, use_noise, key=keys[3]).reshape(B, L, self.attn_dim)
        pos_comp = _rope_pos(self.rope_fn, self.attn_dim // self.num_heads, Hs, Ws)
        attn_out = self.attn(x_comp, pos_comp, mask, use_quant, use_noise, key=keys[4])
        attn_exp = self.expand_from_attn(
            attn_out.reshape(B * L, self.attn_dim), use_quant, use_noise, key=keys[5],
        ).reshape(BL, P2, self.pixel_dim)

        # --- residual branches ---
        if self.adaln_post_modulation:
            x = x + attn_exp * (1 + scale1) + shift1
            x = x + self.mlp(
                self.norm2(x, use_quant, use_noise, key=keys[6]), use_quant, use_noise, key=keys[7]
            ) * (1 + scale2) + shift2
        else:
            x = x + gate_msa * attn_exp
            x = x + gate_mlp * self.mlp(
                apply_adaln(self.norm2(x, use_quant, use_noise, key=keys[8]), shift_mlp, scale_mlp),
                use_quant, use_noise, key=keys[9],
            )
        return x


class PixDiT(eqx.Module):
    """Two-level pixel diffusion transformer: patch stream conditions a pixel stream."""

    in_channels: int
    out_channels: int
    hidden_size: int
    num_groups: int
    patch_depth: int
    pixel_depth: int
    patch_size: int
    pixel_hidden_size: int
    num_classes: int
    use_pixel_abs_pos: bool
    pit_adaln_post_modulation: bool
    bits: int = eqx.field(static=True)

    pixel_embedder: PixelTokenEmbedder
    s_embedder: PatchTokenEmbedder
    y_embedder: ClassEmbedder
    patch_blocks: list[AugmentedDiTBlock]
    pixel_blocks: list[PiTBlock]
    scale_blk: PiTBlock            # FIX: was assigned but never declared as a field
    bias_blk: PiTBlock             # FIX: same
    final_layer_scale: BayesianFinalLayer   # FIX: same
    final_layer_bias: BayesianFinalLayer     # FIX: same

    def __init__(
        self,
        in_channels: int = 4,
        num_groups: int = 12,
        hidden_size: int = 1152,
        pixel_hidden_size: int = 64,
        patch_depth: int = 18,
        pixel_depth: int = 4,
        patch_size: int = 2,
        num_classes: int = 1000,
        use_pixel_abs_pos: bool = True,
        pit_adaln_post_modulation: bool = False,
        bits: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        """Build embedders, both block stacks, the scale/bias PiT heads, and final layers."""
        self.in_channels = int(in_channels)
        self.out_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_groups = int(num_groups)
        self.patch_depth = int(patch_depth)
        self.pixel_depth = int(pixel_depth)
        self.patch_size = int(patch_size)
        self.pixel_hidden_size = int(pixel_hidden_size)
        self.num_classes = int(num_classes)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.pit_adaln_post_modulation = bool(pit_adaln_post_modulation)
        self.bits = int(bits)
        if self.pixel_depth <= 0:
            raise ValueError("PixDiT expects pixel_depth > 0 to preserve the dual-level pipeline")

        keys = jax.random.split(key, 7 + self.pixel_depth + self.patch_depth)
        self.pixel_embedder = PixelTokenEmbedder(
            self.in_channels, self.pixel_hidden_size,
            use_pixel_abs_pos=self.use_pixel_abs_pos, bits=self.bits, key=keys[0],
        )
        self.s_embedder = PatchTokenEmbedder(
            self.in_channels * self.patch_size ** 2, self.hidden_size, bits=self.bits, key=keys[1],
        )
        self.y_embedder = ClassEmbedder(self.num_classes + 1, self.hidden_size, key=keys[2])

        self.patch_blocks = [
            AugmentedDiTBlock(self.hidden_size, self.num_groups, bits=self.bits, key=keys[3 + i])
            for i in range(self.patch_depth)
        ]
        self.pixel_blocks = [
            PiTBlock(
                self.pixel_hidden_size, self.hidden_size,
                patch_size=self.patch_size, num_heads=self.num_groups, mlp_ratio=4.0,
                adaln_post_modulation=self.pit_adaln_post_modulation, bits=self.bits,
                key=keys[i + self.patch_depth + 3],
            )
            for i in range(self.pixel_depth)
        ]
        self.scale_blk = PiTBlock(
            self.pixel_hidden_size, self.hidden_size,
            patch_size=self.patch_size, num_heads=self.num_groups, mlp_ratio=4.0,
            adaln_post_modulation=self.pit_adaln_post_modulation, bits=self.bits,
            key=keys[3 + self.pixel_depth + self.patch_depth],
        )
        self.bias_blk = PiTBlock(
            self.pixel_hidden_size, self.hidden_size,
            patch_size=self.patch_size, num_heads=self.num_groups, mlp_ratio=4.0,
            adaln_post_modulation=self.pit_adaln_post_modulation, bits=self.bits,
            key=keys[4 + self.pixel_depth + self.patch_depth],
        )
        self.final_layer_scale = BayesianFinalLayer(
            self.pixel_hidden_size, self.out_channels, 
            bits=self.bits,
            key=keys[5 + self.pixel_depth + self.patch_depth],
        )
        self.final_layer_bias = BayesianFinalLayer(
            self.pixel_hidden_size, self.out_channels, bits=self.bits,
            key=keys[6 + self.pixel_depth + self.patch_depth],
        )

    def _init_weights(self, key: PRNGKeyArray) -> "PixDiT":
        """Xavier on s_embedder proj; y-table ~N(0,0.02); final layers + all adaLN zeroed."""
        model = self
        k = jax.random.key(0)

        # s_embedder.proj: xavier_uniform on w_mu, zero bias mean
        w = model.s_embedder.proj.w_mu
        d_in, d_out = w.shape
        lim = jnp.sqrt(6.0 / (d_in + d_out))
        k, ks = jax.random.split(k)
        model = eqx.tree_at(
            lambda m: (m.s_embedder.proj.w_mu, m.s_embedder.proj.b_mu),   # FIX: was .weight/.bias
            model,
            replace=(
                jax.random.uniform(ks, w.shape, minval=-lim, maxval=lim),
                jnp.zeros_like(model.s_embedder.proj.b_mu),
            ),
        )

        # y_embedder table ~ N(0, 0.02)
        k, ky = jax.random.split(k)
        yt = model.y_embedder.embedding_table.weight
        model = eqx.tree_at(
            lambda m: m.y_embedder.embedding_table.weight,
            model, replace=0.02 * jax.random.normal(ky, yt.shape),
        )

        # FIX: removed the t_embedder block entirely — t_embedder is not a field.

        # both final layers' linear -> zero mean
        model = eqx.tree_at(
            lambda m: (
                m.final_layer_scale.linear.w_mu, m.final_layer_scale.linear.b_mu,
                m.final_layer_bias.linear.w_mu, m.final_layer_bias.linear.b_mu,
            ),
            model,
            replace=(
                jnp.zeros_like(model.final_layer_scale.linear.w_mu),
                jnp.zeros_like(model.final_layer_scale.linear.b_mu),
                jnp.zeros_like(model.final_layer_bias.linear.w_mu),
                jnp.zeros_like(model.final_layer_bias.linear.b_mu),
            ),
        )

        # every adaLN_modulation -> zero mean (patch, pixel, and the two heads)
        def adaln_leaves(m: "PixDiT") -> tuple:
            outs = []
            for b in m.patch_blocks:
                outs += [b.adaLN_modulation.w_mu, b.adaLN_modulation.b_mu]
            for b in list(m.pixel_blocks) + [m.scale_blk, m.bias_blk]:
                outs += [b.adaLN_modulation.w_mu, b.adaLN_modulation.b_mu]
            return tuple(outs)

        cur = adaln_leaves(model)
        model = eqx.tree_at(adaln_leaves, model, replace=tuple(jnp.zeros_like(x) for x in cur))
        return model

    def __call__(
        self,
        x: Float[Array, "B C H W"],
        y: Float[Array, "B"],
        use_quant: bool,
        use_noise: bool,
        use_class_embed: bool,
        s: Float[Array, "B L D"] | None = None,
        mask: Float[Array, "L L"] | None = None,
        *,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, "B C H W"], Float[Array, "B C H W"]]:
        """Run the patch stream (if s is None) then the pixel stream; return (scale, bias) images."""
        keys = jax.random.split(key, 6 + self.patch_depth + self.pixel_depth)

        B, _, H, W = x.shape
        pos = _patch_pos(self.hidden_size // self.num_groups, H // self.patch_size, W // self.patch_size)
        x_patches = _patchify(x, self.patch_size)

        c = None  # FIX: was unbound when use_class_embed=False
        if use_class_embed:
            y_emb = self.y_embedder(y).reshape(B, 1, self.hidden_size)
            c = jax.nn.silu(y_emb)
        if s is None:
            s = self.s_embedder(x_patches, use_quant, use_noise, key=keys[0])
            for i, block in enumerate(self.patch_blocks):
                s = block(s, c, pos, mask, use_class_embed, use_quant, use_noise, key=keys[i + 1])
            s = jax.nn.silu(s)

        bs, length, _ = s.shape
        s_cond = s.reshape(bs * length, self.hidden_size)
        x_pixels = self.pixel_embedder(
            x, use_quant, use_noise, img_height=H, img_width=W, patch_size=self.patch_size,
            key=keys[self.patch_depth + 1],
        )
        for i, blk in enumerate(self.pixel_blocks):
            x_pixels = blk(
                x_pixels, s_cond, H, W, self.patch_size, use_quant, use_noise, mask,
                key=keys[i + self.patch_depth + 2],
            )

        x_scale = self.scale_blk(
            x_pixels, s_cond, H, W, self.patch_size, use_quant, use_noise, mask,
            key=keys[self.pixel_depth + self.patch_depth + 2],
        )
        x_bias = self.bias_blk(
            x_pixels, s_cond, H, W, self.patch_size, use_quant, use_noise, mask,
            key=keys[self.pixel_depth + self.patch_depth + 3],
        )

        x_pixels_scale = self.final_layer_scale(
            x_scale, use_quant, use_noise, key=keys[self.pixel_depth + self.patch_depth + 4]
        )
        x_pixels_bias = self.final_layer_bias(
            x_bias, use_quant, use_noise, key=keys[self.pixel_depth + self.patch_depth + 5]
            # FIX: was x_pixels — bias_blk's output was being discarded
        )
        P2 = self.patch_size * self.patch_size

        x_pixels_scale = x_pixels_scale.reshape(B, length, P2 * self.out_channels)
        x_pixels_bias = x_pixels_bias.reshape(B, length, P2 * self.out_channels)

        x_img_scale = _unpatchify(x_pixels_scale, self.patch_size, H, W, self.out_channels)
        x_img_bias = _unpatchify(x_pixels_bias, self.patch_size, H, W, self.out_channels)
        return x_img_scale, x_img_bias


def make_pixdit(*, key: PRNGKeyArray, **kwargs) -> PixDiT:
    """Construct a PixDiT and apply the functional weight init."""
    k1, k2 = jax.random.split(key)
    return PixDiT(**kwargs, key=k1)._init_weights(k2)