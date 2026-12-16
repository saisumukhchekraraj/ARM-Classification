"""Local Global Attention Module (LGAM) for ARM-Net.

The module combines the two parallel branches described in the ARM-Net paper:
    1. Spatial Attention Block (SAB)
    2. Spatial self-attention block

Their outputs are added element-wise, then refined by the Channel Attention
Block (CAB).

    F [B, H, W, C]
      ├── SAB(F) ──────────┐
      └── SelfAttention(F) ├── element-wise addition
                           └── CAB ──> output [B, H, W, C]

The input and output feature dimensions are identical.
"""

from tensorflow.keras.layers import Add

try:
    from .sab import spatial_attention_block
    from .self_attention import self_attention_block
    from .cab import channel_attention_block
except ImportError:
    from sab import spatial_attention_block
    from self_attention import self_attention_block
    from cab import channel_attention_block


def local_global_attention_module(inputs, name="lgam"):
    """Apply SAB and self-attention in parallel, then CAB.

    Args:
        inputs: 4-D channels-last feature tensor [batch, height, width, channels].
        name: Prefix used to identify the module's layers.

    Returns:
        Attention-refined feature tensor with the same shape as `inputs`.
    """
    spatial_features = spatial_attention_block(
        inputs,
        name=f"{name}_sab",
    )

    global_features = self_attention_block(
        inputs,
        name=f"{name}_self_attention",
    )

    # Both branches preserve [B, H, W, C], so element-wise addition is valid.
    aggregated_features = Add(name=f"{name}_add")(
        [spatial_features, global_features]
    )

    output = channel_attention_block(
        aggregated_features,
        name=f"{name}_cab",
    )

    return output


if __name__ == "__main__":
    from tensorflow.keras.layers import Input
    from tensorflow.keras.models import Model

    # Standalone check using the RM-Net feature-map dimensions.
    sample = Input(shape=(14, 14, 256), name="sample_features")
    refined = local_global_attention_module(sample)
    lgam_model = Model(sample, refined, name="LGAM_test")

    lgam_model.summary()
    print("Input shape: ", lgam_model.input_shape)
    print("Output shape:", lgam_model.output_shape)
    print("LGAM parameters:", lgam_model.count_params())
    print("Trainable parameters:", sum(
        int(weight.shape.num_elements())
        for weight in lgam_model.trainable_weights
    ))
    print("Non-trainable parameters:", sum(
        int(weight.shape.num_elements())
        for weight in lgam_model.non_trainable_weights
    ))
