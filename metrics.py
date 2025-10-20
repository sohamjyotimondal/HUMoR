import numpy as np
import tensorflow as tf


smooth = 1e-15


def dice_coef(y_true, y_pred, smooth=1e-7):
    y_true = tf.keras.layers.Flatten()(y_true)
    y_pred = tf.keras.layers.Flatten()(y_pred)

    # Clip prediction values to avoid NaN's
    y_pred = tf.clip_by_value(y_pred, 0, 1)

    intersection = tf.reduce_sum(y_true * y_pred)
    return (2.0 * intersection + smooth) / tf.maximum(
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth, 1e-7
    )


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


def compute_load_balancing_loss(
    gating_logits_list, num_experts, importance_weight=0.01
):
    if len(gating_logits_list) == 0:
        return 0.0

    total_loss = 0.0

    for gating_logits in gating_logits_list:
        
        routing_probs = tf.nn.softmax(gating_logits, axis=-1)
        expert_usage = tf.reduce_mean(routing_probs, axis=0)

        mean_usage = tf.reduce_mean(expert_usage)
        variance_loss = tf.reduce_mean(tf.square(expert_usage - mean_usage))

        total_loss += variance_loss

    avg_loss = total_loss / tf.cast(len(gating_logits_list), tf.float32)

    return importance_weight * avg_loss


def compute_loss(self, x, y, y_pred):
    teacher_pred = self.teacher(x, training=False)
    student_loss = self.student_loss_fn(y, y_pred)
    distillation_loss = self.distillation_loss_fn(
        tf.nn.softmax(teacher_pred / self.temperature, axis=1),
        tf.nn.softmax(y_pred / self.temperature, axis=1),
    ) * (self.temperature**2)
    loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss
    return loss
