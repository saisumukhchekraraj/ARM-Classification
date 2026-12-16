"""Self-attention block (SB) for ARM-Net.

Paper operation:
    Input F [B, H, W, C]
      -> three 1x1 projections, each with C' = C/8 channels
      -> reshape each projection to [B, H*W, C']
      -> attention = softmax(Q @ K^T)             [B, H*W, H*W]
      -> context   = attention @ V                [B, H*W, C']
      -> reshape context to [B, H, W, C']
      -> 1x1 convolution to C channels + ReLU
      -> output [B, H, W, C]

The implementation uses channels-last TensorFlow/Keras tensors. The spatial
dimensions and channel count must be known when the model is constructed.
"""

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Conv2D,
    Dot,
    Input,
    ReLU,
    Reshape,
    Softmax,
)


def self_attention_block(inputs, name="self_attention"):
    """Apply the paper's spatial self-attention block.

    Args:
        inputs: 4-D feature tensor [batch, height, width, channels].
        name: Prefix used to identify the block's layers.

    Returns:
        Feature tensor with the same shape as `inputs`.

    Raises:
        ValueError: If the channel count or spatial dimensions are not static,
            or if the channel count is not divisible by 8.
    """
    shape = inputs.shape
    height, width, channels = shape[1], shape[2], shape[3]

    if height is None or width is None or channels is None:
        raise ValueError(
            "Self-attention requires static height, width, and channel "
            "dimensions when building the model."
        )

    if channels % 8 != 0:
        raise ValueError(
            f"Input channels must be divisible by 8; received {channels}."
        )

    reduced_channels = channels // 8
    spatial_positions = height * width

    # Three learned 1x1 projections: query, key, and value.
    query = Conv2D(
        reduced_channels, kernel_size=1, padding="same",
        name=f"{name}_query_conv",
    )(inputs)
    key = Conv2D(
        reduced_channels, kernel_size=1, padding="same",
        name=f"{name}_key_conv",
    )(inputs)
    value = Conv2D(
        reduced_channels, kernel_size=1, padding="same",
        name=f"{name}_value_conv",
    )(inputs)

    # Convert spatial feature maps into sequences of length H*W.
    query = Reshape(
        (spatial_positions, reduced_channels),
        name=f"{name}_query_reshape",
    )(query)
    key = Reshape(
        (spatial_positions, reduced_channels),
        name=f"{name}_key_reshape",
    )(key)
    value = Reshape(
        (spatial_positions, reduced_channels),
        name=f"{name}_value_reshape",
    )(value)

    # Pairwise spatial affinities: [B, H*W, H*W].
    affinity = Dot(
        axes=(2, 2),
        name=f"{name}_query_key_dot",
    )([query, key])
    attention = Softmax(
        axis=-1,
        name=f"{name}_attention_softmax",
    )(affinity)

    # Aggregate value features using the learned spatial attention.
    context = Dot(
        axes=(2, 1),
        name=f"{name}_attention_value_dot",
    )([attention, value])

    context = Reshape(
        (height, width, reduced_channels),
        name=f"{name}_context_reshape",
    )(context)

    output = Conv2D(
        channels,
        kernel_size=1,
        padding="same",
        name=f"{name}_output_conv",
    )(context)
    output = ReLU(name=f"{name}_output_relu")(output)

    return output


if __name__ == "__main__":
    # Standalone shape and parameter-count check using the RM-Net LGAM input.
    sample = Input(shape=(14, 14, 256), name="sample_features")
    refined = self_attention_block(sample)
    attention_model = Model(sample, refined, name="self_attention_test")

    attention_model.summary()
    print("Input shape: ", attention_model.input_shape)
    print("Output shape:", attention_model.output_shape)
    print("Self-attention parameters:", attention_model.count_params())
