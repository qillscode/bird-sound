"""Model builders: cnn (from scratch), effnet (ImageNet fine-tune), effnet_att (+ attention pooling)."""
import keras
from keras import layers

from birdclf.models.layers import AttentionPool, FreqMean, SpecAugment


def _input_block(input_shape, norm, augment, aug_cfg):
    inp = keras.Input(input_shape, name="spectrogram")      # (n_mels, frames, 1)
    x = norm(inp)
    if augment:
        x = layers.GaussianNoise(aug_cfg["noise_std"])(x)
        x = SpecAugment(aug_cfg["freq_mask"], aug_cfg["time_mask"], aug_cfg["n_masks"])(x)
    return inp, x


def build_cnn(input_shape, n_classes, norm, augment, aug_cfg):
    """4 blocks of 2x(Conv-BN-ReLU) + MaxPool. ~1.2M params: small enough for ~4k windows."""
    inp, x = _input_block(input_shape, norm, augment, aug_cfg)
    for filters in [32, 64, 128, 256]:
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="cnn")


def _effnet_features(input_shape, norm, augment, aug_cfg):
    inp, x = _input_block(input_shape, norm, augment, aug_cfg)
    x = layers.Concatenate(axis=-1)([x, x, x])               # 1 -> 3 channels for ImageNet weights
    base = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", include_preprocessing=False,
        input_shape=(*input_shape[:2], 3),
    )
    base.trainable = False
    # training=False keeps BatchNorm statistics frozen even after unfreezing
    # (standard Keras fine-tuning practice for small datasets)
    feats = base(x, training=False)                           # (B, F/32, T/32, 1280)
    return inp, feats


def build_effnet(input_shape, n_classes, norm, augment, aug_cfg):
    inp, f = _effnet_features(input_shape, norm, augment, aug_cfg)
    x = layers.GlobalAveragePooling2D()(f)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    return keras.Model(inp, out, name="effnet")


def build_effnet_att(input_shape, n_classes, norm, augment, aug_cfg):
    inp, f = _effnet_features(input_shape, norm, augment, aug_cfg)
    x = FreqMean()(f)                                         # (B, T', 1280), T' ~ 10 steps of 0.5 s
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    frame_logits = layers.Dense(n_classes, name="frame_logits")(x)
    att_logits = layers.Dense(n_classes, name="att_logits")(x)
    clip_logits = AttentionPool()([frame_logits, att_logits])
    out = layers.Softmax(name="probs")(clip_logits)
    return keras.Model(inp, out, name="effnet_att")


BUILDERS = {"cnn": build_cnn, "effnet": build_effnet, "effnet_att": build_effnet_att}


def get_backbone(model):
    """The pretrained sub-model inside a functional model, or None (cnn)."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    return None
