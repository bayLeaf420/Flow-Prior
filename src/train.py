import os
from data_cifar import iterate_shuffled_batches, load_cifar10_test, load_cifar10_train, validation_iterator
import jax
import jax.numpy as jnp
import jax.sharding as jshard
import equinox as eqx
from jet import Model
from losses import compute_flow_loss, compute_flow_validation_loss
import optax
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import orbax.checkpoint as ocp

# --- config ---
NUM_EPOCHS = (240, 300)          # (no-QAT, QAT) phases
BATCH_SIZE = 1280
VALIDATE_EVERY = 5
MASTER_KEY = 107
NUM_LEVELS = 256.0
LEARNING_RATE = 1e-3
CHECKPOINT_DIR = os.path.abspath(os.environ.get("CHECKPOINT_DIR", "./checkpoints"))
LOADING_DIR = os.path.abspath(os.environ.get('LOADING_DIR', './model'))

# --- multi-GPU sharding: data-parallel over one "batch" mesh axis ---
_num_devices = len(jax.devices())
_mesh = jax.make_mesh((_num_devices,), ("batch",), axis_types=(jax.sharding.AxisType.Auto,))
DATA_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec("batch"))
MODEL_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec())   # replicated


@eqx.filter_jit
def train_step(model, opt_state, optim, x, key, kl_weight_scale, use_quant):
    """One optimizer step. Model/opt replicated, x sharded over the batch axis;
    XLA inserts the gradient all-reduce automatically (no manual pmean)."""
    model, opt_state = eqx.filter_shard((model, opt_state), MODEL_SHARDING)
    x = eqx.filter_shard(x, DATA_SHARDING)

    def loss_fn(m):
        total, aux = compute_flow_loss(
            m, x, key, kl_weight_scale,
            use_quant=use_quant, use_noise=True,
            context=None, use_class_embed=False, num_levels=NUM_LEVELS,
        )
        return total, aux

    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
    updates, opt_state = optim.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    model, opt_state = eqx.filter_shard((model, opt_state), MODEL_SHARDING)
    return model, opt_state, loss, aux


@eqx.filter_jit
def validation_step(model, x, use_quant, key):
    """Validation NLL: noise OFF, quant OFF (deterministic bound). No class embed."""
    model = eqx.filter_shard(model, MODEL_SHARDING)
    x = eqx.filter_shard(x, DATA_SHARDING)
    return compute_flow_validation_loss(
        model, x, key, context=None, use_class_embed=False, use_quant=use_quant, num_levels=NUM_LEVELS,
    )


def build_model(key):
    return Model(
        image_shape=(32, 32, 3),
        depth=36,
        block_depth=1,
        emb_dim=32,
        num_heads=8,
        scale_factor=2.0,
        ps=2,
        patch_size=4,
        pix_emb_dim=32,
        pix_depth=1,
        kinds=("channels","channels", "spatial", "spatial"),   # FIX: "channel"->"channels"
        channels_coupling_projs=("random",),
        spatial_coupling_projs=("checkerboard", "checkerboard-inv"),
        num_classes=1,
        bits=8,
        key=key,
    )


def param_count(model):
    return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array)))


# ============ Orbax checkpointing (params only) ============

def build_manager(filepath: str):
    """Best-val-loss manager, keeping the 3 best."""
    options = ocp.CheckpointManagerOptions(
        max_to_keep=3,
        best_fn=lambda m: m["validation_loss"],
        best_mode="min",
    )
    return ocp.CheckpointManager(filepath, item_names=("params",), options=options)


def save_if_best(manager, model, step, val_loss):
    """Save ONLY inexact-array params. Filtering out non-arrays avoids Orbax choking
    on static config leaves and the PRNGKey (key<fry>) dtype; recombined on restore."""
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


def run_validation(model, val_images, batch_size, use_quant, key):
    """Mean validation NLL over the test set. Returns (avg, updated_key)."""
    batches = val_images.shape[0] // batch_size
    total = jnp.asarray(0.0)
    for xb, _ in validation_iterator(val_images, jnp.zeros(len(val_images)), batch_size, batches):
        key, sk = jax.random.split(key)
        total = total + validation_step(model, jnp.asarray(xb), use_quant, sk)
    return total / float(batches), key


def train_one_epoch(model, opt_state, optim, train_images, kl_weight_scale,
                    batch_size, use_quant, key):
    key, shuffle_key = jax.random.split(key)
    batches = train_images.shape[0] // batch_size
    loss, aux = jnp.asarray(0.0), None
    dummy_labels = jnp.zeros(len(train_images), dtype=jnp.int32)
    for xb, _ in iterate_shuffled_batches(train_images, dummy_labels, shuffle_key, batch_size, batches):
        key, sk = jax.random.split(key)
        model, opt_state, loss, aux = train_step(
            model, opt_state, optim, jnp.asarray(xb), sk, kl_weight_scale, use_quant,
        )
    assert aux is not None
    return model, opt_state, loss, aux, key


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


def main():
    key = jax.random.key(MASTER_KEY)
    model_key, train_key = jax.random.split(key)

    train_images, _ = load_cifar10_train()
    val_images, _ = load_cifar10_test()
    batches = len(train_images) // BATCH_SIZE
    kl_weight_scale = jnp.asarray(1.0 / batches)

    manager = build_manager(CHECKPOINT_DIR)
    loadmanager = build_manager(LOADING_DIR)
    # Build a skeleton (always needed — Orbax restores INTO this structure).
    model = build_model(model_key)
    print(f"parameter count: {param_count(model):,}")

    # If a checkpoint exists, load its params into the skeleton; else keep the
    # fresh init. restore_best returns the skeleton unchanged when there's none.
    if manager.best_step() is not None:
        model = restore_best(manager, model)
        model = to_sharding(model, MODEL_SHARDING)       
        print(f"manager_name: {manager}")
        print(f"resumed from checkpoint (best step {manager.best_step()})")
    else:
        print("no checkpoint found — training from scratch")

    # opt_state must be init'd from the (possibly restored) model's params
    optim = optax.adamw(LEARNING_RATE)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))
    opt_state = to_sharding(opt_state, MODEL_SHARDING)

    rln2 = 1.0 / jnp.log(2.0)
    num_dims = 32 * 32 * 3
    train_loss_array, val_loss_array = [], []

    print([l.shape for l in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_inexact_array))
       if jnp.issubdtype(l.dtype, jnp.complexfloating)])

    def training_loop(idx, use_quant, key, best_val, epoch_offset):
        nonlocal model, opt_state
        phase = "QAT" if use_quant else "no-QAT"
        for epoch in range(NUM_EPOCHS[idx]):
            model, opt_state, loss, aux, key = train_one_epoch(
                model, opt_state, optim, train_images, kl_weight_scale,
                BATCH_SIZE, use_quant, key,
            )
            val_bpd = float("nan")
            is_val = epoch % VALIDATE_EVERY == 0 or epoch == NUM_EPOCHS[idx] - 1
            if is_val:
                avg_val, key = run_validation(model, val_images, BATCH_SIZE, use_quant, key)
                val_bpd = float((avg_val * rln2) / num_dims)
                if avg_val < best_val:
                    best_val = avg_val
                    save_if_best(manager, model, epoch_offset + epoch, avg_val)
            log_epoch(phase, epoch, loss, aux, val_bpd)
            train_loss_array.append(float((loss * rln2) / num_dims))
            val_loss_array.append(val_bpd)
        return key, best_val

    # single best_val threaded across both phases; global step via epoch_offset
    k1, k2 = jax.random.split(train_key)
    k1, best = training_loop(0, False, k1, float("inf"), epoch_offset=0)
    training_loop(1, True, k2, best, epoch_offset=NUM_EPOCHS[0])

    manager.wait_until_finished()   # Orbax saves async; block before exit
    model = restore_best(manager, build_model(model_key))   # reload best params

    # --- plot: train + interpolated val on one graph ---
    clean_val = pd.Series(val_loss_array).interpolate(method="linear").to_numpy()
    epochs = np.arange(NUM_EPOCHS[0] + NUM_EPOCHS[1])
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, np.asarray(train_loss_array), label="train")
    plt.plot(epochs, clean_val, label="val (interp)")
    plt.axvline(NUM_EPOCHS[0], color="gray", ls="--", lw=1, label="QAT start")
    plt.xlabel("epoch")
    plt.ylabel("bits / dim")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=600)
    plt.show()