
import tensorflow as tf
from tensorflow.keras.layers import (
    Conv2D,
    BatchNormalization,
    ReLU,
    Concatenate,
    Add
)


def conv_bn_relu(x, filters, kernel_size, name, bn_momentum=0.9):
    """
    Conv2D -> BatchNormalization -> ReLU
    """
    x = Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        padding="same",
        use_bias=False,
        name=f"{name}_conv"
    )(x)

    x = BatchNormalization(
        momentum=bn_momentum,
        name=f"{name}_bn"
    )(x)

    x = ReLU(
        name=f"{name}_relu"
    )(x)

    return x


def rmf_block(inputs, filters=None, name="rmf", bn_momentum=0.9):
    """
    Residual Multiscale Feature Learning Block.

    Input:  H x W x C
    Output: H x W x 2C

    Returns:
        output: Final RMF feature map
        features: Intermediate feature maps for inspection
    """

    # Determine base channel count
    if filters is None:
        filters = inputs.shape[-1]

    if filters is None:
        raise ValueError("Input channel dimension must be known.")

    filters = int(filters)
    output_filters = 2 * filters

    # 1. Four chained 3x3 convolutions
    f1 = conv_bn_relu(
        inputs, filters, 3, f"{name}_rf3", bn_momentum=bn_momentum
    )

    f2 = conv_bn_relu(
        f1, filters, 3, f"{name}_rf5", bn_momentum=bn_momentum
    )

    f3 = conv_bn_relu(
        f2, filters, 3, f"{name}_rf7", bn_momentum=bn_momentum
    )

    f4 = conv_bn_relu(
        f3, filters, 3, f"{name}_rf9", bn_momentum=bn_momentum
    )

   # 2. Concatenate multiscale feature maps
    concat_features = Concatenate(
     axis=-1,
     name=f"{name}_concat"
)([f1, f2, f3, f4])

# 3. Project 4C -> 2C
    multiscale = conv_bn_relu(
     concat_features,
     output_filters,
     1,
     f"{name}_projection",
     bn_momentum=bn_momentum
)
    # 4. Residual branch: C -> 2C
    residual = conv_bn_relu(
        inputs,
        output_filters,
        1,
        f"{name}_residual",
        bn_momentum=bn_momentum
    )

    # 5. Element-wise addition
    merged = Add(
        name=f"{name}_addition"
    )([multiscale, residual])

    # 6. Final 1x1 convolution
    output = conv_bn_relu(
        merged,
        output_filters,
        1,
        f"{name}_output",
        bn_momentum=bn_momentum
    )

    features = {
    "rf3": f1,
    "rf5": f2,
    "rf7": f3,
    "rf9": f4,
    "concatenated": concat_features,
    "projected": multiscale,
    "residual": residual,
    "merged": merged,
    "output": output
}

    return output, features
