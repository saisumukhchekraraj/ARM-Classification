"""Spatial Attention Block (SAB) for ARM-Net.

Paper operation:
    Input F [B, H, W, C]
      -> cross-channel average pooling [B, H, W, 1]
      -> cross-channel max pooling     [B, H, W, 1]
      -> concatenate                   [B, H, W, 2]
      -> ReLU
      -> 1x1 convolution + sigmoid     [B, H, W, 1]
      -> element-wise multiplication with F
      -> output                        [B, H, W, C]

This module uses channels-last TensorFlow/Keras tensors.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Layer,
    Concatenate,
    ReLU,
    Conv2D,
    Multiply,
)


@tf.keras.utils.register_keras_serializable(package="ARMNet")
class ChannelAveragePooling(Layer):
    """Average across channels independently at every spatial position."""

    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=-1, keepdims=True)


@tf.keras.utils.register_keras_serializable(package="ARMNet")
class ChannelMaxPooling(Layer):
    """Maximum across channels independently at every spatial position."""

    def call(self, inputs):
        return tf.reduce_max(inputs, axis=-1, keepdims=True)


def spatial_attention_block(inputs, name="sab"):
    """Apply the paper's spatial attention block.

    Args:
        inputs: 4-D feature tensor with shape [batch, height, width, channels].
        name: Prefix used to identify the block's layers.

    Returns:
        Refined feature tensor with the same shape as `inputs`.
    """
    avg_map = ChannelAveragePooling(name=f"{name}_channel_avg")(inputs)
    max_map = ChannelMaxPooling(name=f"{name}_channel_max")(inputs)

    pooled = Concatenate(
        axis=-1,
        name=f"{name}_concat",
    )([avg_map, max_map])

    pooled = ReLU(name=f"{name}_relu")(pooled)

    attention_map = Conv2D(
        filters=1,
        kernel_size=1,
        padding="same",
        activation="sigmoid",
        name=f"{name}_attention_conv",
    )(pooled)

    output = Multiply(name=f"{name}_multiply")([inputs, attention_map])

    return output


if __name__ == "__main__":
    # Standalone shape and parameter-count check using the RM-Net LGAM input.
    sample = tf.keras.Input(shape=(14, 14, 256), name="sample_features")
    refined = spatial_attention_block(sample)
    sab_model = tf.keras.Model(sample, refined, name="SAB_test")

    sab_model.summary()
    print("Input shape: ", sab_model.input_shape)
    print("Output shape:", sab_model.output_shape)
    print("SAB parameters:", sab_model.count_params())
