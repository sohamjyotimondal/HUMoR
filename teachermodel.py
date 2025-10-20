import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from math import log2
import tensorflow as tf
import tensorflow.keras.layers as L
from tensorflow.keras.models import Model

# Global list to store gating logits for load balancing loss
gating_logits_list = []


def mlp(x, cf):
    x = L.Dense(cf["mlp_dim"], activation="gelu")(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    x = L.Dense(cf["hidden_dim"])(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    return x


def transformer_expert(x, cf):
    skip_1 = x
    x = L.LayerNormalization()(x)
    x = L.MultiHeadAttention(num_heads=cf["num_heads"], key_dim=cf["hidden_dim"])(x, x)
    x = L.Add()([x, skip_1])

    skip_2 = x
    x = L.LayerNormalization()(x)
    x = mlp(x, cf)
    x = L.Add()([x, skip_2])

    return x


def transformer_encoder(x, cf, layer_idx):
    # Mixture of Experts
    expert_outputs = []
    for expert in range(cf["num_experts"]):
        expert_x = transformer_expert(x, cf)
        expert_outputs.append(expert_x)

    # Stack expert outputs
    expert_outputs = tf.stack(
        expert_outputs, axis=1
    )  # Shape: [..., num_experts, seq_len, hidden_dim]

    # Top-k gating
    gating_input = tf.reduce_mean(x, axis=1)  # Average over sequence length
    top_k_gates, top_indices = top_k_gating(
        gating_input, cf["num_experts"], cf["top_k"], layer_idx
    )

    # Reshape gates for broadcasting
    top_k_gates = tf.expand_dims(
        tf.expand_dims(top_k_gates, axis=2), axis=3
    )  # Shape: [..., top_k, 1, 1]

    # Gather top-k expert outputs
    batch_size = tf.shape(x)[0]
    seq_len = tf.shape(x)[1]
    batch_indices = tf.reshape(tf.range(batch_size), [batch_size, 1, 1])
    batch_indices = tf.tile(batch_indices, [1, cf["top_k"], 1])
    top_indices = tf.expand_dims(top_indices, axis=-1)
    gather_indices = tf.concat([batch_indices, top_indices], axis=-1)

    top_k_experts = tf.gather_nd(
        expert_outputs, gather_indices
    )  # Shape: [..., top_k, seq_len, hidden_dim]

    # Compute weighted sum of top-k expert outputs
    combined_output = tf.reduce_sum(top_k_experts * top_k_gates, axis=1)

    return combined_output


def top_k_gating(x, num_experts, top_k, layer_idx):
    global gating_logits_list

    # Gating network
    gating_logits = L.Dense(
        num_experts, use_bias=False, name=f"gating_dense_{layer_idx}"
    )(x)

    # Store gating logits for load balancing loss
    gating_logits_list.append(gating_logits)

    # Get top k experts
    top_logits, top_indices = tf.math.top_k(gating_logits, k=top_k)

    # Normalize the top k logits
    top_k_gates = tf.nn.softmax(top_logits)

    return top_k_gates, top_indices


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


def load_balancing_loss(cf, importance_weight=0.01):
    """
    Compute load balancing loss to encourage uniform expert usage.

    Args:
        cf: Configuration dictionary
        importance_weight: Weight for the load balancing loss term

    Returns:
        Load balancing loss value
    """
    global gating_logits_list

    if len(gating_logits_list) == 0:
        return 0.0

    total_loss = 0.0
    num_layers = len(gating_logits_list)

    for gating_logits in gating_logits_list:
        # Compute routing probabilities for all experts
        routing_probs = tf.nn.softmax(
            gating_logits, axis=-1
        )  # Shape: [batch_size, num_experts]

        # Compute the fraction of tokens routed to each expert (mean across batch)
        expert_usage = tf.reduce_mean(routing_probs, axis=0)  # Shape: [num_experts]

        # Compute coefficient of variation (CV) for load balancing
        # Lower CV means more balanced distribution
        mean_usage = tf.reduce_mean(expert_usage)
        std_usage = tf.math.reduce_std(expert_usage)
        cv = std_usage / (mean_usage + 1e-10)

        # Alternative: Use variance as load balancing loss
        # Minimize variance to encourage uniform distribution
        variance_loss = tf.reduce_mean(tf.square(expert_usage - mean_usage))

        total_loss += variance_loss

    # Average over all layers
    avg_loss = total_loss / tf.cast(num_layers, tf.float32)

    return importance_weight * avg_loss


class UNETR_MoE(Model):
    """
    Custom UNETR model with Mixture of Experts and load balancing loss.
    """

    def __init__(self, base_model, cf, load_balance_weight=0.01, **kwargs):
        super(UNETR_MoE, self).__init__(**kwargs)
        self.base_model = base_model
        self.cf = cf
        self.load_balance_weight = load_balance_weight

    def call(self, inputs, training=None):
        return self.base_model(inputs, training=training)

    def train_step(self, data):
        global gating_logits_list
        gating_logits_list = []  # Reset for each batch

        x, y = data

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)

            # Compute primary loss
            loss = self.compiled_loss(y, y_pred, regularization_losses=self.losses)

            # Add load balancing loss
            lb_loss = load_balancing_loss(self.cf, self.load_balance_weight)
            total_loss = loss + lb_loss

        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)

        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        # Update metrics
        self.compiled_metrics.update_state(y, y_pred)

        # Return metrics with load balancing loss
        metrics = {m.name: m.result() for m in self.metrics}
        metrics["lb_loss"] = lb_loss
        metrics["total_loss"] = total_loss

        return metrics

    def test_step(self, data):
        global gating_logits_list
        gating_logits_list = []  # Reset for each batch

        x, y = data
        y_pred = self(x, training=False)

        # Compute primary loss
        loss = self.compiled_loss(y, y_pred, regularization_losses=self.losses)

        # Add load balancing loss
        lb_loss = load_balancing_loss(self.cf, self.load_balance_weight)
        total_loss = loss + lb_loss

        # Update metrics
        self.compiled_metrics.update_state(y, y_pred)

        # Return metrics with load balancing loss
        metrics = {m.name: m.result() for m in self.metrics}
        metrics["lb_loss"] = lb_loss
        metrics["total_loss"] = total_loss

        return metrics


def build_unetr_2d(cf):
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
    skip_connection_index = [1, 2, 3, 4]
    skip_connections = []

    for i in range(1, 4 + 1, 1):
        x = transformer_encoder(x, cf, i)

        if i in skip_connection_index:
            skip_connections.append(x)

    """ CNN Decoder """
    z3, z6, z9, z12 = skip_connections

    ## Reshaping
    z0 = L.Reshape((cf["image_size"], cf["image_size"], cf["num_channels"]))(inputs)

    shape = (
        cf["image_size"] // cf["patch_size"],
        cf["image_size"] // cf["patch_size"],
        cf["hidden_dim"],
    )
    z3 = L.Reshape(shape)(z3)
    z6 = L.Reshape(shape)(z6)
    z9 = L.Reshape(shape)(z9)
    z12 = L.Reshape(shape)(z12)

    ## Additional layers for managing different patch sizes
    total_upscale_factor = int(log2(cf["patch_size"]))
    upscale = total_upscale_factor - 4

    if upscale >= 2:  ## Patch size 16 or greater
        z3 = deconv_block(z3, z3.shape[-1], strides=2**upscale)
        z6 = deconv_block(z6, z6.shape[-1], strides=2**upscale)
        z9 = deconv_block(z9, z9.shape[-1], strides=2**upscale)
        z12 = deconv_block(z12, z12.shape[-1], strides=2**upscale)
        # print(z3.shape, z6.shape, z9.shape, z12.shape)

    if upscale < 0:  ## Patch size less than 16
        p = 2 ** abs(upscale)
        z3 = L.MaxPool2D((p, p))(z3)
        z6 = L.MaxPool2D((p, p))(z6)
        z9 = L.MaxPool2D((p, p))(z9)
        z12 = L.MaxPool2D((p, p))(z12)

    ## Decoder 1
    x = deconv_block(z12, 128)

    s = deconv_block(z9, 128)
    s = conv_block(s, 128)

    x = L.Concatenate()([x, s])

    x = conv_block(x, 128)
    x = conv_block(x, 128)

    ## Decoder 2
    x = deconv_block(x, 64)

    s = deconv_block(z6, 64)
    s = conv_block(s, 64)
    s = deconv_block(s, 64)
    s = conv_block(s, 64)

    x = L.Concatenate()([x, s])
    x = conv_block(x, 64)
    x = conv_block(x, 64)

    ## Decoder 3
    x = deconv_block(x, 32)

    s = deconv_block(z3, 32)
    s = conv_block(s, 32)
    s = deconv_block(s, 32)
    s = conv_block(s, 32)
    s = deconv_block(s, 32)
    s = conv_block(s, 32)

    x = L.Concatenate()([x, s])
    x = conv_block(x, 32)
    x = conv_block(x, 32)

    ## Decoder 4
    x = deconv_block(x, 16)

    s = conv_block(z0, 16)
    s = conv_block(s, 16)

    x = L.Concatenate()([x, s])
    x = conv_block(x, 16)
    x = conv_block(x, 16)

    """ Output """
    outputs = L.Conv2D(1, kernel_size=1, padding="same", activation="sigmoid")(x)

    base_model = Model(inputs, outputs, name="UNETR_2D_Base")

    # Wrap with custom model that includes load balancing loss
    model = UNETR_MoE(base_model, cf, load_balance_weight=0.01, name="UNETR_2D")

    return model


if __name__ == "__main__":
    config = {}
    config["image_size"] = 512
    config["num_layers"] = 12
    config["hidden_dim"] = 64
    config["mlp_dim"] = 128
    config["num_heads"] = 6
    config["dropout_rate"] = 0.1
    config["patch_size"] = 1
    config["num_patches"] = (config["image_size"] ** 2) // (config["patch_size"] ** 2)
    config["num_channels"] = 3
    config["num_experts"] = 5  # Number of experts
    config["top_k"] = 3  # Top-k gating (not used in expert choice routing)

    model = build_unetr_2d(config)
    model.summary()
