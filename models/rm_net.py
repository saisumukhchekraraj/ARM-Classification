
import tensorflow as tf

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    ReLU,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dropout,
    Dense
)

from tensorflow.keras.models import Model

try:
    from .rmf_block import rmf_block
except ImportError:
    from rmf_block import rmf_block


def conv_bn_relu(inputs, filters, name, bn_momentum=0.9):
    """
    Conv2D -> BatchNormalization -> ReLU
    """

    x = Conv2D(
        filters=filters,
        kernel_size=3,
        padding="same",
        name=f"{name}_conv"
    )(inputs)

    x = BatchNormalization(
        momentum=bn_momentum,
        name=f"{name}_bn"
    )(x)

    x = ReLU(
        name=f"{name}_relu"
    )(x)

    return x


def build_rm_net(
    input_shape=(224, 224, 3),
    num_classes=2,
    dropout_rate=0.5,
    bn_momentum=0.9
):
    """
    Build RM-Net (without LGAM).

    Architecture:
        Input
        -> Conv-BN-ReLU-MaxPool
        -> Conv-BN-ReLU-MaxPool
        -> RMF Block 1 (32 filters)
        -> MaxPool
        -> RMF Block 2 (64 filters)
        -> MaxPool
        -> RMF Block 3 (128 filters)
        -> GAP
        -> Dropout
        -> Dense-Softmax

    Returns:
        model: Complete RM-Net classifier
    """

    inputs = Input(
        shape=input_shape,
        name="input_image"
    )

    # ---------------------------------
    # 1. Initial convolutional stem
    # ---------------------------------

    x = conv_bn_relu(
        inputs, 16, "stem1", bn_momentum=bn_momentum
    )

    x = MaxPooling2D(
        pool_size=2,
        name="stem1_pool"
    )(x)

    x = conv_bn_relu(
        x, 16, "stem2", bn_momentum=bn_momentum
    )

    x = MaxPooling2D(
        pool_size=2,
        name="stem2_pool"
    )(x)

    # ---------------------------------
    # 2. RMF Block 1
    # ---------------------------------

    x, _ = rmf_block(
        x,
        filters=32,
        name="rmf1",
        bn_momentum=bn_momentum
    )

    x = MaxPooling2D(
        pool_size=2,
        name="rmf1_pool"
    )(x)

    # ---------------------------------
    # 3. RMF Block 2
    # ---------------------------------

    x, _ = rmf_block(
        x,
        filters=64,
        name="rmf2",
        bn_momentum=bn_momentum
    )

    x = MaxPooling2D(
        pool_size=2,
        name="rmf2_pool"
    )(x)

    # ---------------------------------
    # 4. RMF Block 3
    # ---------------------------------

    x, _ = rmf_block(
        x,
        filters=128,
        name="rmf3",
        bn_momentum=bn_momentum
    )

    # ---------------------------------
    # 5. Classification head
    # ---------------------------------

    x = GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = Dropout(
        dropout_rate,
        name="dropout"
    )(x)

    outputs = Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(x)

    # ---------------------------------
    # 6. Build model
    # ---------------------------------

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="RM_Net"
    )

    return model


if __name__ == "__main__":

    model = build_rm_net()

    model.summary()

    print("\nTotal parameters:",
          model.count_params())

    print("Trainable parameters:",
          sum(
              tf.keras.backend.count_params(w)
              for w in model.trainable_weights
          ))

    print("Non-trainable parameters:",
          sum(
              tf.keras.backend.count_params(w)
              for w in model.non_trainable_weights
          ))

    print("\nOutput shape:", model.output_shape)
