import jax
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from collections.abc import Callable
import dataclasses


class MyMod(eqx.Module):
    lin1: eqx.nn.Linear
    relu: Callable

    def __init__(self, din, dout, *, key):
        self.lin1 = eqx.nn.Linear(din, dout, key=key, dtype=jnp.bfloat16)
        self.relu = jax.nn.relu

    def __call__(self, x):
        return self.relu(self.lin1(x))


class Scale(eqx.Module):
    m: jax.Array

    def __call__(self, x):
        return self.m * jnp.sum(x)


def test_tree_map():
    # model = RMSNorm(3)
    model = MyMod(4, 3, key=jax.random.key(0))
    traced, static = eqx.partition(model, eqx.is_array)
    traced = jtu.tree_map(lambda x: x**3, traced)
    print(f"\n{'-' * 23}\nTraced:\n{jtu.tree_leaves_with_path(traced)}")
    # model = eqx.


def test_filter_partition():
    model = MyMod(4, 5, key=jax.random.key(33))
    params, nonparams = eqx.partition(model, eqx.is_array)
    print(f"Params:\n{jtu.tree_leaves(params)}\n")
    print(f"{'-' * 20}\nstatic: {jtu.tree_leaves(nonparams)}")
    params, nonparams = eqx.partition(model, eqx.is_inexact_array)
    print(f"{'-' * 20}Params:\n{jtu.tree_leaves(params)}\n")
    print(f"{'-' * 20}\nstatic: {jtu.tree_leaves(nonparams)}")
    print(f"{'-' * 20}\nModel linear: {model}")


def test_grad():
    scale = Scale(jnp.asarray(5.0))

    def _calc_scale(model, x):
        return model(x)

    x = jnp.asarray(10.0)
    # grad_m, grad_x = eqx.filter_grad(_calc_scale)((scale, x))
    # print(f"\n{"-"*33}\nD_m={jtu.tree_leaves(grad_m)}")
    # print(f"\n{"-"*33}\nD_x={jtu.tree_leaves(grad_x)}")

    params, static = eqx.partition(scale, eqx.is_inexact_array)
    grad_m, grad_x = jax.grad(_calc_scale, argnums=(0, 1))(scale, x)
    print(jtu.tree_leaves(grad_m), jtu.tree_leaves(grad_x))


def test_surgery():
    model = eqx.nn.MLP(
        10, 4, 6, 7, jax.nn.silu, eqx.nn.Identity(), key=jax.random.key(0)
    )
    eqx.tree_pprint(model)
    new_model = eqx.tree_at(
        lambda mlp: mlp.layers[-1],
        model,
        replace=eqx.nn.Linear(6, 3, key=jax.random.key(9)),
    )
    # new_model = dataclasses.replace(new_model, out_size=3)
    object.__setattr__(new_model, "out_size", 3)
    eqx.tree_pprint(new_model)


def test_freeze():
    class FrozenLayer(eqx.nn.Linear):
        pass

    class myModel(eqx.Module):
        layers: list
        act1: Callable

        def __init__(self, din: int, dhid: int, dout: int, act: Callable, *, key):
            self.layers = []
            keys = jax.random.split(key)
            self.layers.append(eqx.nn.Linear(din, dhid, use_bias=False, key=keys[0]))
            self.act1 = act
            self.layers.append(FrozenLayer(dhid, dout, use_bias=False, key=keys[1]))  # type: ignore

        def __call__(self, x):
            x = self.layers[0](x)
            x = self.act1(x)
            x = self.layers[1](x)
            return x

    model = myModel(3, 5, 4, eqx.nn.Identity(), key=jax.random.key(10))

    is_frozen = lambda x: isinstance(x, FrozenLayer)
    filter_spec = jtu.tree_map(
        lambda n: jtu.tree_map(lambda _: False, n) if is_frozen(n) else True,
        model,
        is_leaf=is_frozen,  # Fucking Amazing function man
    )

    diff_model, static_model = eqx.partition(model, filter_spec)

    @eqx.filter_value_and_grad
    def loss(diff_model, static_model, x):
        """Static model is 2nd arg therefore not differentiated"""
        return jnp.sum(eqx.combine(diff_model, static_model)(x))

    x = jax.random.normal(jax.random.key(0), (3,))
    value, grad = loss(diff_model, static_model, x)
    # eqx.tree_pprint(grad)
    # print(jtu.tree_leaves(grad))


def test_vmap_the_init():
    keys = jnp.tile(jax.random.key(0), (10,))
    model = eqx.filter_vmap(lambda k: eqx.nn.Linear(3, 4, use_bias=False, key=k))(keys)
    eqx.tree_pprint(model)
    print(jtu.tree_leaves(model))


if __name__ == "__main__":
    # test_filter_partition()
    # test_tree_map()
    # test_grad()
    # test_surgery()
    # test_freeze()
    test_vmap_the_init()
