import os
import dataclasses
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.sharding as jshard
import equinox as eqx
import optax
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import orbax.checkpoint as ocp
from jaxtyping import PRNGKeyArray, Array, Float

from data_cifar import (
    iterate_shuffled_batches, load_cifar10_test, load_cifar10_train, validation_iterator,
)
from jet import Model
from losses import compute_flow_loss, compute_flow_validation_loss


# --- meshes: built once, referenced by config ---
_mesh = jax.make_mesh(
    (len(jax.devices()),), ("batch",), axis_types=(jax.sharding.AxisType.Auto,)
)
_DATA_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec("batch"))
_MODEL_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec())


@dataclasses.dataclass
class ModelConfig:
    """Args for Model(**vars(cfg), key=...). Field names match Model.__init__.
    No key here — main derives it from TrainConfig.master_key."""
    image_shape: tuple[int, int, int] = (32, 32, 3)
    depth: int = 24
    block_depth: int = 1
    emb_dim: int = 32
    num_heads: int = 8
    scale_factor: float = 2.0
    ps: int = 4
    patch_size: int = 2
    pix_emb_dim: int = 32
    pix_depth: int = 1
    kinds: tuple[str, ...] = ("channels", "channels", "spatial", "spatial")
    channels_coupling_projs: tuple[str, ...] = ("random",)
    spatial_coupling_projs: tuple[str, ...] = ("checkerboard", "checkerboard-inv")
    num_classes: int = 1
    bits: int = 8


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Static training knobs. Immutable; carries no arrays except via optim state."""
    optim: optax.GradientTransformation
    kl_weight_scale: float
    num_epochs: tuple[int, int] = (240, 300)
    batch_size: int = 1280
    validate_every: int = 5
    master_key: int = 22
    data_dir: str = os.path.abspath(os.environ.get("DATA_DIR", "./data"))
    check_dirs: tuple[str, str] = (
        os.path.abspath(os.path.join(os.environ.get("CHECKPOINT_DIR", "./checkpoints"), "float32")),
        os.path.abspath(os.path.join(os.environ.get("CHECKPOINT_DIR", "./checkpoints"), "qat")),
    )
    data_sharding: jshard.NamedSharding = _DATA_SHARDING
    model_sharding: jshard.NamedSharding = _MODEL_SHARDING


class TrainState(eqx.Module):
    """Mutable-by-replacement training state. A pytree, so jit traces it directly.
    No PRNGKey: per-step randomness is derived from (master_key, epoch, step)."""
    model: Model
    opt_state: optax.OptState
    best_val: Float[Array, ""]
    use_quant: bool = eqx.field(static=True)
    use_noise: bool = eqx.field(static=True)


# ============ key derivation: one scheme, one place ============

def phase_keys(master_key: int, epoch_global: int):
    """Deterministic (train, val) keys for a global epoch index. The val offset
    keeps validation dequant noise from colliding with training-step keys."""
    root = jax.random.key(master_key)
    return jax.random.fold_in(root, epoch_global), jax.random.fold_in(root, 10**6 + epoch_global)


def model_key(master_key: int):
    return jax.random.fold_in(jax.random.key(master_key), 0)


# ============ bpd conversion: tied to image_shape, not a bare 3072 ============

def to_bpd(nats, image_shape):
    d = image_shape[0] * image_shape[1] * image_shape[2]
    return float(nats / (jnp.log(2.0) * d))


# ============ batching ============

def batched(images, batch_size):
    """Yield contiguous batches, dropping a ragged tail."""
    n = images.shape[0] // batch_size
    for i in range(n):
        yield jnp.asarray(images[i * batch_size:(i + 1) * batch_size])


# ============ steps ============

@eqx.filter_jit
def train_step(x, key, state, config):
    """One optimizer step. Model/opt replicated, x sharded over the batch axis."""
    model, opt_state = eqx.filter_shard((state.model, state.opt_state), config.model_sharding)
    x = eqx.filter_shard(x, config.data_sharding)

    def loss_fn(m):
        return compute_flow_loss(
            m, x, key, config.kl_weight_scale,
            use_quant=state.use_quant, use_noise=state.use_noise,
            context=None, use_class_embed=False, num_levels=256.0,
        )

    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
    updates, opt_state = config.optim.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    model, opt_state = eqx.filter_shard((model, opt_state), config.model_sharding)

    state = eqx.tree_at(lambda s: (s.model, s.opt_state), state, (model, opt_state))
    return state, loss, aux


@eqx.filter_jit
def validation_step(model, x, key, config, *, use_quant):
    """Validation NLL: weight-noise OFF; quantization follows the phase."""
    model = eqx.filter_shard(model, config.model_sharding)
    x = eqx.filter_shard(x, config.data_sharding)
    return compute_flow_validation_loss(
        model, x, key, context=None, use_class_embed=False,
        use_quant=use_quant, num_levels=256.0,
    )


# ============ epoch drivers ============

def train_one_epoch(state, config, train_images, epoch_key):
    """One pass over the shuffled training set; per-step keys fold from epoch_key."""
    shuffle_key, step_root = jax.random.split(epoch_key)
    perm = jax.random.permutation(shuffle_key, train_images.shape[0])
    shuffled = train_images[perm]
    loss = aux = None
    for i, xb in enumerate(batched(shuffled, config.batch_size)):
        state, loss, aux = train_step(xb, jax.random.fold_in(step_root, i), state, config)
    assert aux is not None
    return state, loss, aux


def run_validation(model, val_images, use_quant, key, config):
    """Mean validation NLL over the test set."""
    total, n = jnp.asarray(0.0), 0
    for xb in batched(val_images, config.batch_size):
        key, sk = jax.random.split(key)
        total = total + validation_step(model, xb, sk, config, use_quant=use_quant)
        n += 1
    return total / float(n)


# ============ checkpointing ============

def param_count(model):
    return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array)))


def build_manager(filepath: str):
    """Best-val-loss manager, keeping the 3 best."""
    options = ocp.CheckpointManagerOptions(
        max_to_keep=3, best_fn=lambda m: m["validation_loss"], best_mode="min",
    )
    return ocp.CheckpointManager(filepath, item_names=("params",), options=options)


def save_if_best(manager, model, step, val_loss):
    """Save ONLY inexact-array params; recombined with static leaves on restore."""
    params = eqx.filter(model, eqx.is_inexact_array)
    manager.save(
        step,
        args=ocp.args.Composite(params=ocp.args.StandardSave(params)),
        metrics={"validation_loss": float(val_loss)},
    )
    print(f"  saved checkpoint @ step {step} (val_loss={val_loss:.4f})")


def restore_best(manager, template_model):
    """Restore params into a fresh skeleton (supplies structure + shapes/dtypes)."""
    best_step = manager.best_step()
    if best_step is None:
        return template_model
    params_template = eqx.filter(template_model, eqx.is_inexact_array)
    restored = manager.restore(
        best_step,
        args=ocp.args.Composite(params=ocp.args.StandardRestore(params_template)),
    )
    static = eqx.filter(template_model, eqx.is_inexact_array, inverse=True)
    return eqx.combine(restored["params"], static)


# ============ phase driver ============

def log_epoch(phase, epoch, loss, aux, val_bpd):
    print(
        f"[{phase}] epoch {epoch}: loss={loss:.4f}"
        f" nll={aux.reconstruction_loss:.4f}"
        f" weight_kl={aux.weight_kl_divergence:.4f}"
        f" | val_bpd={val_bpd:.4f}"
    )


def to_sharding(tree, sharding):
    arrays = eqx.filter(tree, eqx.is_array)
    static = eqx.filter(tree, eqx.is_array, inverse=True)
    return eqx.combine(jax.device_put(arrays, sharding), static)


def run_phase(state, config, manager, train_images, val_images, n_epochs, epoch_offset, image_shape):
    """Train one phase. Pure w.r.t. logging: returns (state, train_bpd, val_bpd)."""
    phase = "QAT" if state.use_quant else "no-QAT"
    train_arr, val_arr = [], []

    for epoch in range(n_epochs):
        tk, vk = phase_keys(config.master_key, epoch_offset + epoch)
        state, loss, aux = train_one_epoch(state, config, train_images, tk)

        val_bpd = float("nan")
        if epoch % config.validate_every == 0 or epoch == n_epochs - 1:
            avg_val = run_validation(state.model, val_images, state.use_quant, vk, config)
            val_bpd = to_bpd(avg_val, image_shape)
            if avg_val < state.best_val:
                state = eqx.tree_at(lambda s: s.best_val, state, avg_val)
                save_if_best(manager, state.model, epoch_offset + epoch, avg_val)

        log_epoch(phase, epoch, loss, aux, val_bpd)
        train_arr.append(to_bpd(loss, image_shape))
        val_arr.append(val_bpd)

    return state, train_arr, val_arr


# ============ plotting ============

def plot_curves(train_hist, val_hist, qat_start, path="training_curves.png"):
    clean_val = pd.Series(val_hist).interpolate(method="linear").to_numpy()
    epochs = np.arange(len(train_hist))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, np.asarray(train_hist), label="train")
    plt.plot(epochs, clean_val, label="val (interp)")
    plt.axvline(qat_start, color="gray", ls="--", lw=1, label="QAT start")
    plt.xlabel("epoch"); plt.ylabel("bits / dim"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=600); plt.show()


# ============ main ============

def main(model_config: ModelConfig, train_config: TrainConfig):
    """Train the flow: float32 phase, then QAT phase.

    Build the two configs and call:

        mc = ModelConfig(depth=24, emb_dim=32)          # architecture; no key
        tc = TrainConfig(
            optim=optax.adam(3e-4),
            kl_weight_scale=1.0 / (50000 // 1280),      # micro-batch / dataset
            num_epochs=(240, 300),
            batch_size=1280,
            master_key=22,                              # the ONLY seed
        )
        main(mc, tc)

    Every key (model init, per-epoch shuffle, per-step noise, validation dequant)
    folds from tc.master_key, so a given (mc, tc) reproduces exactly. TrainState is
    built internally; the caller never constructs it.
    """
    train_images, _ = load_cifar10_train(train_config.data_dir)
    val_images, _ = load_cifar10_test(train_config.data_dir)

    mk = model_key(train_config.master_key)
    model = Model(**vars(model_config), key=mk)
    print(f"parameter count: {param_count(model):,}")

    opt_state = to_sharding(
        train_config.optim.init(eqx.filter(model, eqx.is_inexact_array)),
        train_config.model_sharding,
    )
    state = TrainState(
        model=to_sharding(model, train_config.model_sharding),
        opt_state=opt_state,
        best_val=jnp.asarray(float("inf")),
        use_quant=False,
        use_noise=True,
    )

    managers = tuple(build_manager(d) for d in train_config.check_dirs)
    offsets = (0, train_config.num_epochs[0])
    train_hist, val_hist = [], []

    for idx in range(2):
        state = eqx.tree_at(
            lambda s: (s.best_val, s.use_quant),
            state, (jnp.asarray(float("inf")), bool(idx)),
        )
        state, t, v = run_phase(
            state, train_config, managers[idx], train_images, val_images,
            n_epochs=train_config.num_epochs[idx],
            epoch_offset=offsets[idx],
            image_shape=model_config.image_shape,
        )
        train_hist += t; val_hist += v

    # restore best from whichever phase actually ran (prefer QAT)
    managers[1].wait_until_finished()
    src = managers[1] if managers[1].best_step() is not None else managers[0]
    best_model = restore_best(src, Model(**vars(model_config), key=mk))

    plot_curves(train_hist, val_hist, train_config.num_epochs[0])
    return best_model