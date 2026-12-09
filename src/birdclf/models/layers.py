"""Custom Keras layers. Registered so saved .keras models load without extra code
(just `import birdclf.models.layers` before keras.models.load_model)."""
import keras
import tensorflow as tf


@keras.saving.register_keras_serializable(package="birdclf")
class SpecAugment(keras.layers.Layer):
    """Zero out random frequency bands and time spans (training only).

    Input (B, F, T, C), already normalized, so 0 = the mean value.
    Forces the model not to rely on one band (e.g. an insect line) or one moment.
    """

    def __init__(self, freq_mask=16, time_mask=32, n_masks=2, **kwargs):
        super().__init__(**kwargs)
        self.freq_mask, self.time_mask, self.n_masks = freq_mask, time_mask, n_masks

    def _mask(self, batch, size, max_width, axis):
        width = tf.random.uniform([batch], 0, max_width + 1, dtype=tf.int32)
        start = tf.random.uniform([batch], 0, 1) * tf.cast(size - width, tf.float32)
        start = tf.cast(start, tf.int32)
        pos = tf.range(size)[None, :]                                  # (1, size)
        inside = (pos >= start[:, None]) & (pos < (start + width)[:, None])
        m = 1.0 - tf.cast(inside, self.compute_dtype)                  # (B, size)
        return m[:, :, None, None] if axis == 1 else m[:, None, :, None]

    def call(self, x, training=None):
        if not training:
            return x
        shape = tf.shape(x)
        b, f, t = shape[0], shape[1], shape[2]
        for _ in range(self.n_masks):
            x = x * self._mask(b, f, self.freq_mask, axis=1)
            x = x * self._mask(b, t, self.time_mask, axis=2)
        return x

    def get_config(self):
        return {**super().get_config(), "freq_mask": self.freq_mask,
                "time_mask": self.time_mask, "n_masks": self.n_masks}


@keras.saving.register_keras_serializable(package="birdclf")
class FreqMean(keras.layers.Layer):
    """(B, F, T, C) -> (B, T, C): collapse frequency, keep time for attention."""

    def call(self, x):
        return tf.reduce_mean(x, axis=1)


@keras.saving.register_keras_serializable(package="birdclf")
class AttentionPool(keras.layers.Layer):
    """Attention pooling over time (SED-style).

    frame_logits (B, T, K): class scores per time step
    att_logits   (B, T, K): how much each time step matters, per class
    -> clip logits (B, K) = sum_t softmax_t(att) * frame_logits

    With weak (recording-level) labels, the model learns by itself WHERE in the
    5 s the bird is; the attention weights can be shown in the dashboard.
    """

    def call(self, inputs):
        frame_logits, att_logits = inputs
        att = tf.nn.softmax(att_logits, axis=1)
        return tf.reduce_sum(att * frame_logits, axis=1)
