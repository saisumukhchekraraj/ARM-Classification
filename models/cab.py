"""Channel Attention Block (CAB) for ARM-Net.

Paper operation:
    Input F_agg [B, H, W, C]
      -> global max pooling             [B, 1, 1, C]
      -> 1x1 convolution, C/8 channels
      -> ReLU
      -> 1x1 convolution, C channels
      -> sigmoid                        [B, 1, 1, C]
      -> element-wise multiplication with F_agg
      -> output                         [B, H, W, C]

This module uses channels-last TensorFlow/Keras tensors.
"""

from tensorflow.keras.layers import (
    Conv2D,
    GlobalMaxPooling2D,
    Multiply,
    ReLU,
    Reshape,
)


def channel_attention_block(inputs, name="cab"):
    """Apply the paper's channel attention block.

    Args:
        inputs: 4-D feature tensor [batch, height, width, channels].
        name: Prefix used to identify the block's layers.

    Returns:
        Channel-refined feature tensor with the same shape as `inputs`.

    Raises:
        ValueError: If the channel count is not statically known or is not
            divisible by 8.
    """
    channels = inputs.shape[-1]

    if channels is None:
        raise ValueError(
            "CAB requires a statically known channel dimension."
        )

    if channels % 8 != 0:
        raise ValueError(
            f"Input channels must be divisible by 8; received {channels}."
        )

    reduced_channels = channels // 8

    # Global max pooling summarizes each channel into one descriptor.
    channel_descriptor = GlobalMaxPooling2D(
        keepdims=True,
        name=f"{name}_global_max_pool",
    )(inputs)

    # Bottleneck channel transformation: C -> C/8 -> C.
    channel_weights = Conv2D(
        filters=reduced_channels,
        kernel_size=1,
        padding="same",
        name=f"{name}_reduce_conv",
    )(channel_descriptor)
    channel_weights = ReLU(name=f"{name}_relu")(channel_weights)

    channel_weights = Conv2D(
        filters=channels,
        kernel_size=1,
        padding="same",
        activation="sigmoid",
        name=f"{name}_expand_conv",
    )(channel_weights)

    # Broadcast [B, 1, 1, C] channel weights across H and W.
    output = Multiply(name=f"{name}_multiply")(
        [inputs, channel_weights]
    )

    return output


if __name__ == "__main__":
    from tensorflow.keras.layers import Input
    from tensorflow.keras.models import Model

    # Standalone shape and parameter-count check using the RM-Net LGAM input.
    sample = Input(shape=(14, 14, 256), name="sample_features")
    refined = channel_attention_block(sample)
    cab_model = Model(sample, refined, name="CAB_test")

    cab_model.summary()
    print("Input shape: ", cab_model.input_shape)
    print("Output shape:", cab_model.output_shape)
    print("CAB parameters:", cab_model.count_params())
