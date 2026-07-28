import os
import jax
import jax.numpy as jnp
import jax.sharding as jshard
import equinox as eqx
import optax
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import orbax.checkpoint as ocp

from jet import Model
from losses import compute_flow_loss, compute_flow_validation_loss, LossAux
from data_cifar import (
    load_cifar10_train, load_cifar10_test,
    iterate_shuffled_batches, validation_iterator,
)
# ---CONFIG---
NUM_EPOCHS = 1000 
BATCH_SIZE = 128
VAL_EVERY = 5 
MASTER_KEY = 98
NUM_LEVELS = 256.0
LEARNING_RATE = 1e-5 # slow for overfitting one img 

# --- multi-GPU sharding: data-parallel over one "batch" mesh axis ---
_num_devices = len(jax.devices())
_mesh = jax.make_mesh((_num_devices,), ("batch",), axis_types=(jax.sharding.AxisType.Auto,))
DATA_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec("batch"))
MODEL_SHARDING = jshard.NamedSharding(_mesh, jshard.PartitionSpec())   # replicated

e

