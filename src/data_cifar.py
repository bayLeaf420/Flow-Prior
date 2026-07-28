import jax 
import jax.numpy as jnp 
from jaxtyping import Array, Float, Int, UInt8
import numpy as np 
import pickle 
import os 

def _unpickle_input(full_path):
    with open(full_path, 'rb') as f:
        images_dict = pickle.load(f, encoding='bytes')
    return images_dict


def load_cifar10_train(filepath):
    """Load the CIFAR-10 ARFF file and return (images, labels) as NumPy arrays.
    
    Returns:
        images: shape (N, 32, 32, 3) float32, values in [0, 255]
        labels: shape (N,) int32, values 0..9
    """
    data = np.zeros((5, 10000, 3072))
    labels = np.zeros((5, 10000))
    print(f"Data batches array shape: {data.shape}")
    for i in range(5):
        path = os.path.join(filepath, f'data_batch_{i + 1}')
        print(f"Loading batch from path {path}")
        data_dict = _unpickle_input(path)
        data[i] = data_dict[b'data']
        labels[i] = np.asarray(data_dict[b'labels'], dtype=np.int32)
        
    data = data.reshape(50000, 3072)
    data = data.astype(np.float32) / 256.0
    data = data.reshape(50000, 3, 32, 32).transpose(0, 2, 3, 1) # [B H W C]    
    print(f"Succesfully loaded image dataset of shape {data.shape}") 

    labels = labels.reshape(50000)
    print(f"Succesfully loaded labels dataset of shape {labels.shape}")
    return data, labels


def load_cifar10_test(filepath: str):
    path = os.path.join(filepath, 'test_batch')
    data_dict = _unpickle_input(path)
    data = data_dict[b'data'] # Already np array of shape (10000, 3072)
    data = data.astype(np.float32) / 256.0
    data = data.reshape(10000, 3, 32, 32).transpose(0, 2, 3, 1) # [B H W C]      
    labels = jnp.asarray(data_dict[b'labels']) # Becomes np array of shape (10000,)

    return data, labels


# ----------------------------------------------------------------------
# The batch iterators remain unchanged
# ----------------------------------------------------------------------
def iterate_shuffled_batches(
    images: jax.Array,
    labels: jax.Array,
    shuffle_key: jax.Array,
    batch_size: int,
    num_batches: int,
):
    """Shuffle once, yield (image, label) batches."""
    permutation = jax.random.permutation(shuffle_key, images.shape[0])
    shuffled_images = images[permutation]
    shuffled_labels = labels[permutation]
    for batch_index in range(num_batches):
        start = batch_index * batch_size
        end = start + batch_size
        yield shuffled_images[start:end], shuffled_labels[start:end]


def validation_iterator(
    images: jax.Array, labels: jax.Array, batch_size: int, num_batches: int
):
    for batch_index in range(num_batches):
        start = batch_index * batch_size
        end = start + batch_size
        yield images[start:end], labels[start:end]