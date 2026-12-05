"""TensorFlow/Keras helpers for the legacy notebook legacy/train_siamese_tensorflow.ipynb.

This was the project's first training approach. It has been superseded by the PyTorch
notebook (train_siamese_torch.ipynb with snn_match.training_torch) and is kept only so the
old notebook still runs. TensorFlow is an optional dependency: ``pip install -e ".[tensorflow]"``.

Loading, leakage checks, evaluation and plots are framework-free and live in snn_match.training.
"""

import numpy as np

from .training import StationData, check_encoder_meta, write_encoder_meta


def random_crop(x, max_shift: int, training: bool):
    """Crop [B, npts, 3] to [B, npts - 2*max_shift, 3]: random offset in training, centred else.

    The random offset (up to +-max_shift samples around the P-aligned centre) teaches the encoder
    to tolerate small pick errors, like the lag search in calculate-cc.
    """
    import tensorflow as tf

    if max_shift <= 0:
        return x
    n = tf.shape(x)[1] - 2 * max_shift
    if not training:
        return x[:, max_shift:max_shift + n]
    b = tf.shape(x)[0]
    off = tf.random.uniform([b], 0, 2 * max_shift + 1, dtype=tf.int32)
    idx = off[:, None] + tf.range(n)[None, :]
    return tf.gather(x, idx, batch_dims=1)


def triplet_dataset(X, triplets, batch_size, shuffle=False, seed=0):
    """tf.data of (anchor, positive, negative) batches gathered from X by index (no copies)."""
    import tensorflow as tf

    Xt = tf.constant(X)
    T = tf.constant(triplets.astype(np.int32))
    if shuffle:
        # Permute the whole index array in one op per epoch (a fresh seed each iteration),
        # instead of ds.shuffle(len(triplets)), which fills a ~1M-element buffer one element
        # at a time at the start of every epoch.
        ds = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=True).take(1)
        ds = ds.flat_map(lambda s: tf.data.Dataset.from_tensor_slices(
            tf.random.experimental.stateless_shuffle(T, seed=tf.stack([s, 0]))))
    else:
        ds = tf.data.Dataset.from_tensor_slices(T)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda t: (tf.gather(Xt, t[:, 0]), tf.gather(Xt, t[:, 1]), tf.gather(Xt, t[:, 2])),
                num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def embed(encoder, X, max_shift: int, batch_size: int = 256) -> np.ndarray:
    """Encodings of every window (centred crop), [n, emb_dim]."""
    out = []
    for i in range(0, len(X), batch_size):
        xb = random_crop(X[i:i + batch_size], max_shift, training=False)
        out.append(np.asarray(encoder(xb, training=False)))
    return np.concatenate(out)


def save_encoder(encoder, path, data: StationData, settings: dict = None, history=None) -> None:
    """Save the encoder (.keras) plus <path>.json: stations, dataset, input shape, settings, the
    per-epoch training history (for load_history / plot_history) and the events it was trained
    on (used by load_encoder to detect dev/test leakage)."""
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    encoder.save(path)
    write_encoder_meta(path, data, encoder.input_shape[1:], encoder.output_shape[-1],
                       settings, history)


def load_encoder(path, data: StationData, input_shape):
    """Load a saved encoder and check it against these stations and dataset.

    Raises if its input shape differs from ``input_shape`` (window length or MAX_SHIFT_S
    changed). Warns if some loaded stations were not in its training data, or if it was trained
    on events that are dev/test events here: its scores on those events would then be inflated.
    """
    import tensorflow as tf

    encoder = tf.keras.models.load_model(path, compile=False)
    have = tuple(encoder.input_shape[1:])
    if have != tuple(input_shape):
        raise ValueError(f"{path} takes input {have} but this dataset/notebook needs "
                         f"{tuple(input_shape)} (window length or MAX_SHIFT_S differ)")
    check_encoder_meta(path, data)
    return encoder
