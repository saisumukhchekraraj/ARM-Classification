"""ARM-Net: RM-Net feature extractor + LGAM + classification head.

This implementation preserves the supplied RM-Net feature-extractor structure
and inserts LGAM immediately before GlobalAveragePooling2D.

Expected feature-map shape at the LGAM input for input_shape=(224, 224, 3):
    (None, 14, 14, 256)

Required files in the same directory:
    rmf_block.py
    sab.py
    self_attention.py
    cab.py
    lgam.py
"""

import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    ReLU,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dropout,
    Dense,
)
from tensorflow.keras.models import Model

try:
    from .rmf_block import rmf_block
    from .lgam import local_global_attention_module
except ImportError:
    from rmf_block import rmf_block
    from lgam import local_global_attention_module


def conv_bn_relu(inputs, filters, name, bn_momentum=0.9):
    """Apply Conv2D -> BatchNormalization -> ReLU."""
    x = Conv2D(
        filters=filters,
        kernel_size=3,
        padding="same",
        name=f"{name}_conv",
    )(inputs)

    x = BatchNormalization(momentum=bn_momentum, name=f"{name}_bn")(x)
    x = ReLU(name=f"{name}_relu")(x)

    return x


def build_arm_net(
    input_shape=(224, 224, 3),
    num_classes=2,
    dropout_rate=0.5,
    bn_momentum=0.9,
):
    """Build ARM-Net by adding LGAM to the supplied RM-Net architecture.

    Architecture:
        Input
        -> Conv-BN-ReLU-MaxPool
        -> Conv-BN-ReLU-MaxPool
        -> RMF Block 1 (32 filters) -> MaxPool
        -> RMF Block 2 (64 filters) -> MaxPool
        -> RMF Block 3 (128 filters)
        -> LGAM (SAB || self-attention -> Add -> CAB)
        -> Global Average Pooling
        -> Dropout
        -> Dense-Softmax

    Returns:
        A Keras Model.
    """
    inputs = Input(shape=input_shape, name="input_image")

    # 1. Initial convolutional stem
    x = conv_bn_relu(inputs, 16, "stem1", bn_momentum=bn_momentum)
    x = MaxPooling2D(pool_size=2, name="stem1_pool")(x)

    x = conv_bn_relu(x, 16, "stem2", bn_momentum=bn_momentum)
    x = MaxPooling2D(pool_size=2, name="stem2_pool")(x)

    # 2. RMF Block 1
    x, _ = rmf_block(x, filters=32, name="rmf1", bn_momentum=bn_momentum)
    x = MaxPooling2D(pool_size=2, name="rmf1_pool")(x)

    # 3. RMF Block 2
    x, _ = rmf_block(x, filters=64, name="rmf2", bn_momentum=bn_momentum)
    x = MaxPooling2D(pool_size=2, name="rmf2_pool")(x)

    # 4. RMF Block 3
    x, _ = rmf_block(x, filters=128, name="rmf3", bn_momentum=bn_momentum)

    # 5. Local-global attention (the only architectural addition to RM-Net)
    x = local_global_attention_module(x, name="lgam")

    # 6. Classification head
    x = GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = Dropout(dropout_rate, name="dropout")(x)
    outputs = Dense(
        num_classes,
        activation="softmax",
        name="classifier",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="ARM_Net")
    n_bn = sum(isinstance(l, BatchNormalization) for l in model.layers)
    assert n_bn == 23, f"Expected 23 BN layers, found {n_bn}"
    return model


if __name__ == "__main__":
    model = build_arm_net()
    model.summary()

    trainable_params = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )
    non_trainable_params = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.non_trainable_weights
    )

    print("\nTotal parameters:", model.count_params())
    print("Trainable parameters:", trainable_params)
    print("Non-trainable parameters:", non_trainable_params)
    print("Output shape:", model.output_shape)

    # Inspect the tensor immediately before LGAM and immediately after it.
    lgam_input = model.get_layer("lgam_sab_channel_avg").input
    lgam_output = model.get_layer("lgam_cab_multiply").output
    lgam_probe = Model(
        inputs=model.input,
        outputs=[lgam_input, lgam_output],
        name="ARM_Net_LGAM_shape_probe",
    )
    print("LGAM input shape:", lgam_probe.output[0].shape)
    print("LGAM output shape:", lgam_probe.output[1].shape)
