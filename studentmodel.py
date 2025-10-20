import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from math import log2
import tensorflow as tf
import tensorflow.keras.layers as L
from tensorflow.keras.models import Model


def mlp(x, cf):
    x = L.Dense(cf["mlp_dim"], activation="gelu")(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    x = L.Dense(cf["hidden_dim"])(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    return x


def transformer_encoder(x, cf):
    skip_1 = x
    x = L.LayerNormalization()(x)
    x = L.MultiHeadAttention(num_heads=cf["num_heads"], key_dim=cf["hidden_dim"])(x, x)
    x = L.Add()([x, skip_1])

    skip_2 = x
    x = L.LayerNormalization()(x)
    x = mlp(x, cf)
    x = L.Add()([x, skip_2])

    return x
    # x = L.LSTM(cf["hidden_dim"], return_sequences=True)(x)
    # x = L.LayerNormalization()(x)

    # # MLP layer
    # x = mlp(x, cf)

    # return x


def conv_block(x, num_filters, kernel_size=3):
    x = L.Conv2D(num_filters, kernel_size=kernel_size, padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    return x


def deconv_block(x, num_filters, strides=2):
    x = L.Conv2DTranspose(num_filters, kernel_size=2, padding="same", strides=strides)(
        x
    )
    return x


def build_unetr_student_2d(cf):
    """Inputs"""
    input_shape = (
        cf["num_patches"],
        cf["patch_size"] * cf["patch_size"] * cf["num_channels"],
    )
    inputs = L.Input(input_shape)  ## (None, 256, 3072)

    """ Patch + Position Embeddings """
    patch_embed = L.Dense(cf["hidden_dim"])(inputs)  ## (None, 256, 768)

    positions = tf.range(start=0, limit=cf["num_patches"], delta=1)  ## (256,)
    pos_embed = L.Embedding(input_dim=cf["num_patches"], output_dim=cf["hidden_dim"])(
        positions
    )  ## (256, 768)
    x = patch_embed + pos_embed  ## (None, 256, 768)

    """ Transformer Encoder """
    skip_connection_index = [1, 2]
    skip_connections = []

    for i in range(1, 2 + 1, 1):
        x = transformer_encoder(x, cf)

        if i in skip_connection_index:
            skip_connections.append(x)

    """ CNN Decoder """
    z3, z6 = skip_connections

    ## Reshaping
    z0 = L.Reshape((cf["image_size"], cf["image_size"], cf["num_channels"]))(inputs)
    print(z0.shape)

    shape = (
        cf["image_size"] // cf["patch_size"],
        cf["image_size"] // cf["patch_size"],
        cf["hidden_dim"],
    )
    z3 = L.Reshape(shape)(z3)
    z6 = L.Reshape(shape)(z6)


    ## Additional layers for managing different patch sizes
    total_upscale_factor = int(log2(cf["patch_size"]))
    upscale = total_upscale_factor - 4

    if upscale >= 2:  ## Patch size 16 or greater
        z3 = deconv_block(z3, z3.shape[-1], strides=2**upscale)
        z6 = deconv_block(z6, z6.shape[-1], strides=2**upscale)
     
        # print(z3.shape, z6.shape, z9.shape, z12.shape)

    if upscale < 0:  ## Patch size less than 16
        p = 2 ** abs(upscale)
        z3 = L.MaxPool2D((p, p))(z3)
        z6 = L.MaxPool2D((p, p))(z6)
        
    print("z3 ", z3.shape)
    print("z6 ", z6.shape)
    # print("z9 ", z9.shape)
    # print("z12 ", z12.shape)
    # ## Decoder 1
    print("input", x.shape)
    x = deconv_block(z6, 128)

    s = deconv_block(z3, 128)
    s = conv_block(s, 128)

    x = L.Concatenate()([x, s])

    x = conv_block(x, 128)
    x = conv_block(x, 128)
    print("1st block", x.shape)

    ## Decoder 4
    x = deconv_block(x, 16)

    s = conv_block(z0, 16)
    s = conv_block(s, 16)
    x = deconv_block(x, 16)
    x = deconv_block(x, 16)
    x = L.Concatenate()([x, s])
    x = conv_block(x, 16)
    x = conv_block(x, 16)
    print("2nd block", x.shape)
    """ Output """
    outputs = L.Conv2D(1, kernel_size=1, padding="same", activation="sigmoid")(x)

    return Model(inputs, outputs, name="UNETR_2D")


if __name__ == "__main__":
    config = {}
    config["image_size"] = 512
    config["num_layers"] = 12
    config["hidden_dim"] = 64
    config["mlp_dim"] = 128
    config["num_heads"] = 3
    config["dropout_rate"] = 0.1
    config["patch_size"] = 1
    config["num_patches"] = (config["image_size"] ** 2) // (config["patch_size"] ** 2)
    config["num_channels"] = 3

    model = build_unetr_student_2d(config)
    model.summary()
