# type: ignore
"""
Unit + integration tests for the training module.

Tier 1 (pure functions): real correctness assertions, no model, no I/O.
Tier 2 (integration): a genuine tiny Model + real losses, exercising the
training loop end to end. Small enough for CPU, fast on a Colab GPU.

Run:
    pip install pytest
    XLA_PYTHON_CLIENT_PREALLOCATE=false pytest test_train.py -v -x

Rename `train_mod` below to your actual module name.
"""

import os
import math
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax
import equinox as eqx
import pytest

import train_copy as T           # <-- your training module
from jet import Model
from losses import LossAux


# ============================================================
# Fixtures
# ============================================================

def tiny_config() -> T.ModelConfig:
    """8x8x3 flow, depth 2. Every code path, minimal cost."""
    return T.ModelConfig(
        image_shape=(8, 8, 3),
        depth=2,
        block_depth=1,
        emb_dim=16,
        num_heads=2,                 # head_dim = 8
        scale_factor=2.0,
        ps=2,                        # token_dim = 3*4 = 12, half = 6
        patch_size=2,                # img_hw = (4, 4) -> L = 4
        pix_emb_dim=8,
        pix_depth=1,
        kinds=("channels", "spatial"),
        channels_coupling_projs=("random",),
        spatial_coupling_projs=("checkerboard", "checkerboard-inv"),
        num_classes=1,
        bits=8,
    )


IMG_SHAPE = (8, 8, 3)


@pytest.fixture(autouse=True)
def no_sharding(monkeypatch):
    """Neutralize sharding so tests are device-count agnostic.

    train_step / validation_step reach eqx.filter_shard via the module's own
    `eqx` binding, so patch T.eqx.filter_shard specifically. Also patch
    to_sharding, which main-path helpers call directly.
    """
    monkeypatch.setattr(T, "to_sharding", lambda tree, sharding: tree)
    monkeypatch.setattr(T.eqx, "filter_shard", lambda x, s: x)


@pytest.fixture
def state_and_config():
    mc = tiny_config()
    model = Model(**vars(mc), key=T.model_key(0))
    cfg = T.TrainConfig(
        optim=optax.adam(1e-3),
        kl_weight_scale=1e-4,
        num_epochs=(2, 2),
        batch_size=4,
        validate_every=1,
        master_key=22,
    )
    opt_state = cfg.optim.init(eqx.filter(model, eqx.is_inexact_array))
    state = T.TrainState(
        model=model,
        opt_state=opt_state,
        best_val=jnp.asarray(float("inf")),
        use_quant=False,
        use_noise=True,
    )
    return state, cfg, mc


def batch(n=4):
    """A real-shaped image batch in [0, 1)."""
    return jax.random.uniform(jax.random.key(7), (n, *IMG_SHAPE))


# ============================================================
# Tier 1: pure functions
# ============================================================

class TestPhaseKeys:
    def test_deterministic(self):
        a1, b1 = T.phase_keys(22, 5)
        a2, b2 = T.phase_keys(22, 5)
        assert jnp.array_equal(a1, a2)
        assert jnp.array_equal(b1, b2)

    def test_train_val_differ(self):
        # The whole point of the 10**6 offset.
        tk, vk = T.phase_keys(22, 5)
        assert not jnp.array_equal(tk, vk)

    def test_distinct_epochs_distinct_keys(self):
        k0, _ = T.phase_keys(22, 0)
        k1, _ = T.phase_keys(22, 1)
        assert not jnp.array_equal(k0, k1)

    def test_distinct_master_keys_distinct(self):
        k0, _ = T.phase_keys(0, 5)
        k1, _ = T.phase_keys(1, 5)
        assert not jnp.array_equal(k0, k1)

    def test_no_train_val_collision_across_epochs(self):
        # Compare underlying key data, not key objects. A too-small offset
        # would let a val key equal some other epoch's train key.
        def raw(k):
            return bytes(np.asarray(jax.random.key_data(k)))
        train = {raw(T.phase_keys(22, e)[0]) for e in range(2000)}
        val = {raw(T.phase_keys(22, e)[1]) for e in range(2000)}
        assert train.isdisjoint(val)


class TestModelKey:
    def test_deterministic(self):
        assert jnp.array_equal(T.model_key(22), T.model_key(22))

    def test_collides_with_epoch_zero_train_key(self):
        # KNOWN OVERLAP: model_key = fold_in(root, 0); phase_keys train at
        # epoch 0 = fold_in(root, 0). Identical draw. Harmless (different
        # consumption contexts) but documented. Change model_key to
        # fold_in(root, -1) and flip this assertion if you want them disjoint.
        assert jnp.array_equal(T.model_key(22), T.phase_keys(22, 0)[0])


class TestToBpd:
    def test_known_value(self):
        # bpd = nats / (ln2 * D); nats = ln2*D -> bpd == 1.
        d = 32 * 32 * 3
        nats = jnp.asarray(math.log(2.0) * d)
        assert T.to_bpd(nats, (32, 32, 3)) == pytest.approx(1.0, abs=1e-5)

    def test_zero(self):
        assert T.to_bpd(jnp.asarray(0.0), (32, 32, 3)) == pytest.approx(0.0)

    def test_scales_inversely_with_dims(self):
        nats = jnp.asarray(100.0)
        big = T.to_bpd(nats, (32, 32, 3))
        small = T.to_bpd(nats, (16, 16, 3))
        assert small == pytest.approx(4.0 * big, rel=1e-5)

    def test_returns_python_float(self):
        # Must be concrete: it gets appended to a list pandas later interpolates.
        out = T.to_bpd(jnp.asarray(5.0), (32, 32, 3))
        assert isinstance(out, float)


class TestBatched:
    def test_count_and_shape(self):
        imgs = np.arange(10 * 4).reshape(10, 4).astype(np.float32)
        out = list(T.batched(imgs, 3))
        assert len(out) == 3                       # 10 // 3, tail dropped
        assert all(b.shape == (3, 4) for b in out)

    def test_drops_ragged_tail(self):
        imgs = np.arange(10).reshape(10, 1).astype(np.float32)
        out = list(T.batched(imgs, 3))
        assert float(out[-1][-1, 0]) == 8.0        # index 9 dropped

    def test_exact_multiple_keeps_all(self):
        imgs = np.arange(9).reshape(9, 1).astype(np.float32)
        out = list(T.batched(imgs, 3))
        assert len(out) == 3
        assert float(out[-1][-1, 0]) == 8.0

    def test_returns_jax_arrays(self):
        out = list(T.batched(np.zeros((6, 2), np.float32), 3))
        assert all(isinstance(b, jax.Array) for b in out)

    def test_order_preserved(self):
        imgs = np.arange(6).reshape(6, 1).astype(np.float32)
        flat = jnp.concatenate(list(T.batched(imgs, 2))).ravel()
        assert jnp.array_equal(flat, jnp.arange(6))


# ============================================================
# Tier 2: integration — real tiny model, real losses
# ============================================================

class TestTrainStep:
    def test_returns_state_finite_loss(self, state_and_config):
        state, cfg, _ = state_and_config
        new, loss, aux = T.train_step(batch(), jax.random.key(1), state, cfg)
        assert isinstance(new, T.TrainState)
        assert isinstance(aux, LossAux)
        assert jnp.isfinite(loss)

    def test_updates_some_param(self, state_and_config):
        state, cfg, _ = state_and_config
        new, _, _ = T.train_step(batch(), jax.random.key(1), state, cfg)
        before = jax.tree_util.tree_leaves(eqx.filter(state.model, eqx.is_inexact_array))
        after = jax.tree_util.tree_leaves(eqx.filter(new.model, eqx.is_inexact_array))
        assert len(before) == len(after)
        assert any(not jnp.array_equal(a, b) for a, b in zip(before, after))

    def test_static_fields_preserved(self, state_and_config):
        state, cfg, _ = state_and_config
        new, _, _ = T.train_step(batch(), jax.random.key(1), state, cfg)
        assert new.use_quant == state.use_quant
        assert new.use_noise == state.use_noise

    def test_deterministic_given_key(self, state_and_config):
        state, cfg, _ = state_and_config
        x, k = batch(), jax.random.key(1)
        s1, l1, _ = T.train_step(x, k, state, cfg)
        s2, l2, _ = T.train_step(x, k, state, cfg)
        assert float(l1) == float(l2)
        a = jax.tree_util.tree_leaves(eqx.filter(s1.model, eqx.is_inexact_array))
        b = jax.tree_util.tree_leaves(eqx.filter(s2.model, eqx.is_inexact_array))
        assert all(jnp.array_equal(x, y) for x, y in zip(a, b))


class TestQAT:
    def test_qat_forward_finite(self, state_and_config):
        # If this fails, QAT init still zeroes something (w_scale floor / round).
        state, cfg, _ = state_and_config
        state = eqx.tree_at(lambda s: s.use_quant, state, True)
        _, loss, _ = T.train_step(batch(), jax.random.key(1), state, cfg)
        assert jnp.isfinite(loss)

    def test_qat_retrace_changes_nothing_static(self, state_and_config):
        state, cfg, _ = state_and_config
        qstate = eqx.tree_at(lambda s: s.use_quant, state, True)
        new, _, _ = T.train_step(batch(), jax.random.key(1), qstate, cfg)
        assert new.use_quant is True


class TestTrainOneEpoch:
    def test_consumes_all_batches(self, state_and_config):
        state, cfg, _ = state_and_config
        imgs = jax.random.uniform(jax.random.key(0), (12, *IMG_SHAPE))   # 3 batches
        new, loss, aux = T.train_one_epoch(state, cfg, imgs, jax.random.key(0))
        assert aux is not None
        assert jnp.isfinite(loss)

    def test_deterministic_given_key(self, state_and_config):
        state, cfg, _ = state_and_config
        imgs = jax.random.uniform(jax.random.key(0), (12, *IMG_SHAPE))
        k = jax.random.key(3)
        s1, l1, _ = T.train_one_epoch(state, cfg, imgs, k)
        s2, l2, _ = T.train_one_epoch(state, cfg, imgs, k)
        assert float(l1) == float(l2)
        a = jax.tree_util.tree_leaves(eqx.filter(s1.model, eqx.is_inexact_array))
        b = jax.tree_util.tree_leaves(eqx.filter(s2.model, eqx.is_inexact_array))
        assert all(jnp.array_equal(x, y) for x, y in zip(a, b))

    def test_different_keys_diverge(self, state_and_config):
        state, cfg, _ = state_and_config
        imgs = jax.random.uniform(jax.random.key(0), (12, *IMG_SHAPE))
        s1, _, _ = T.train_one_epoch(state, cfg, imgs, jax.random.key(3))
        s2, _, _ = T.train_one_epoch(state, cfg, imgs, jax.random.key(4))
        a = jax.tree_util.tree_leaves(eqx.filter(s1.model, eqx.is_inexact_array))
        b = jax.tree_util.tree_leaves(eqx.filter(s2.model, eqx.is_inexact_array))
        assert any(not jnp.array_equal(x, y) for x, y in zip(a, b))


class TestRunValidation:
    def test_scalar_and_finite(self, state_and_config):
        state, cfg, _ = state_and_config
        val = jax.random.uniform(jax.random.key(1), (8, *IMG_SHAPE))     # 2 batches
        out = T.run_validation(state.model, val, False, jax.random.key(0), cfg)
        assert out.ndim == 0
        assert jnp.isfinite(out)

    def test_same_key_same_result(self, state_and_config):
        # Only randomness left with use_noise=False is dequant noise, seeded by
        # the passed key. Same key -> same number.
        state, cfg, _ = state_and_config
        val = jax.random.uniform(jax.random.key(1), (8, *IMG_SHAPE))
        a = T.run_validation(state.model, val, False, jax.random.key(0), cfg)
        b = T.run_validation(state.model, val, False, jax.random.key(0), cfg)
        assert float(a) == pytest.approx(float(b))

    def test_different_key_differs(self, state_and_config):
        state, cfg, _ = state_and_config
        val = jax.random.uniform(jax.random.key(1), (8, *IMG_SHAPE))
        a = T.run_validation(state.model, val, False, jax.random.key(0), cfg)
        b = T.run_validation(state.model, val, False, jax.random.key(123), cfg)
        assert float(a) != float(b)


class TestCheckpointing:
    def test_roundtrip(self, state_and_config):
        state, cfg, mc = state_and_config
        with tempfile.TemporaryDirectory() as d:
            mgr = T.build_manager(os.path.join(d, "ckpt"))
            T.save_if_best(mgr, state.model, step=0, val_loss=1.23)
            mgr.wait_until_finished()
            template = Model(**vars(mc), key=T.model_key(999))   # different init
            restored = T.restore_best(mgr, template)
            a = jax.tree_util.tree_leaves(eqx.filter(state.model, eqx.is_inexact_array))
            b = jax.tree_util.tree_leaves(eqx.filter(restored, eqx.is_inexact_array))
            assert all(jnp.allclose(x, y) for x, y in zip(a, b))

    def test_restore_empty_returns_template(self, state_and_config):
        _, _, mc = state_and_config
        with tempfile.TemporaryDirectory() as d:
            mgr = T.build_manager(os.path.join(d, "ckpt"))
            template = Model(**vars(mc), key=T.model_key(999))
            restored = T.restore_best(mgr, template)
            a = jax.tree_util.tree_leaves(eqx.filter(template, eqx.is_inexact_array))
            b = jax.tree_util.tree_leaves(eqx.filter(restored, eqx.is_inexact_array))
            assert all(jnp.array_equal(x, y) for x, y in zip(a, b))

    def test_keeps_only_three_best(self, state_and_config):
        state, _, _ = state_and_config
        with tempfile.TemporaryDirectory() as d:
            mgr = T.build_manager(os.path.join(d, "ckpt"))
            for step, vl in enumerate([5.0, 4.0, 3.0, 2.0, 1.0]):
                T.save_if_best(mgr, state.model, step, vl)
            mgr.wait_until_finished()
            assert mgr.best_step() == 4              # lowest val_loss
            assert len(mgr.all_steps()) <= 3


class TestParamCount:
    def test_positive_and_stable(self, state_and_config):
        _, _, mc = state_and_config
        m1 = Model(**vars(mc), key=T.model_key(0))
        m2 = Model(**vars(mc), key=T.model_key(0))
        assert T.param_count(m1) > 0
        assert T.param_count(m1) == T.param_count(m2)


class TestPlot:
    def test_runs(self, tmp_path):
        T.plot_curves(
            [1.0, 0.9, 0.8, 0.7],
            [1.1, float("nan"), float("nan"), 0.75],
            qat_start=2, path=str(tmp_path / "c.png"),
        )
        assert (tmp_path / "c.png").exists()