import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import cv2
from glob import glob
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    CSVLogger,
    ReduceLROnPlateau,
    EarlyStopping,
)
from tensorflow.keras.optimizers import Adam, SGD
from sklearn.model_selection import train_test_split
from patchify import patchify
import keras
from keras import layers

from studentmodel import build_unetr_student_2d as build_unetr_2d
from metrics import dice_loss, dice_coef


""" UNETR  Configration """
cf = {}
cf["image_size"] = 256
cf["num_channels"] = 3
cf["num_layers"] = 12
cf["hidden_dim"] = 128
cf["mlp_dim"] = 32
cf["num_heads"] = 3
cf["dropout_rate"] = 0.1
cf["patch_size"] = 16
cf["num_experts"] = 3  # Number of experts
cf["top_k"] = 2  # Top-k gating

cf["num_patches"] = (cf["image_size"] ** 2) // (cf["patch_size"] ** 2)
cf["flat_patches_shape"] = (
    cf["num_patches"],
    cf["patch_size"] * cf["patch_size"] * cf["num_channels"],
)


def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def load_dataset(path, split=0.1):
    """Loading the images and masks"""
    X = sorted(glob(os.path.join(path, "images", "*.png")))
    Y = sorted(glob(os.path.join(path, "masks", "*.png")))

    """ Spliting the data into training and testing """
    split_size = int(len(X) * split)

    train_x, valid_x = train_test_split(X, test_size=split, random_state=42)
    train_y, valid_y = train_test_split(Y, test_size=split, random_state=42)

    train_x, test_x = train_test_split(train_x, test_size=split, random_state=42)
    train_y, test_y = train_test_split(train_y, test_size=split, random_state=42)

    return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)


def read_image(path):
    path = path.decode()
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    image = cv2.resize(image, (cf["image_size"], cf["image_size"]))
    image = image / 255.0

    """ Processing to patches """
    patch_shape = (cf["patch_size"], cf["patch_size"], cf["num_channels"])
    patches = patchify(image, patch_shape, cf["patch_size"])
    patches = np.reshape(patches, cf["flat_patches_shape"])
    patches = patches.astype(np.float32)

    return patches


def read_mask(path):
    path = path.decode()
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (cf["image_size"], cf["image_size"]))
    mask = mask / 255.0
    mask = mask.astype(np.float32)
    mask = np.expand_dims(mask, axis=-1)
    return mask


def tf_parse(x, y):
    def _parse(x, y):
        x = read_image(x)
        y = read_mask(y)
        return x, y

    x, y = tf.numpy_function(_parse, [x, y], [tf.float32, tf.float32])
    x.set_shape(cf["flat_patches_shape"])
    y.set_shape([cf["image_size"], cf["image_size"], 1])
    return x, y


def tf_dataset(X, Y, batch=2):
    ds = tf.data.Dataset.from_tensor_slices((X, Y))
    ds = ds.map(tf_parse).batch(batch).prefetch(10)
    return ds


class Distiller(keras.Model):
    def __init__(self, student, teacher):
        super().__init__()
        self.teacher = teacher
        self.student = student

    def compile(
        self,
        optimizer,
        metrics,
        student_loss_fn,
        distillation_loss_fn,
        alpha=0.1,
        temperature=3,
    ):
        """Configure the distiller.

        Args:
            optimizer: Keras optimizer for the student weights
            metrics: Keras metrics for evaluation
            student_loss_fn: Loss function of difference between student
                predictions and ground-truth
            distillation_loss_fn: Loss function of difference between soft
                student predictions and soft teacher predictions
            alpha: weight to student_loss_fn and 1-alpha to distillation_loss_fn
            temperature: Temperature for softening probability distributions.
                Larger temperature gives softer distributions.
        """
        super().compile(optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature

    def compute_loss(
        self, x=None, y=None, y_pred=None, sample_weight=None, allow_empty=False
    ):
        teacher_pred = self.teacher(x, training=False)
        student_loss = self.student_loss_fn(y, y_pred)

        distillation_loss = self.distillation_loss_fn(
            tf.nn.softmax(teacher_pred / self.temperature, axis=1),
            tf.nn.softmax(y_pred / self.temperature, axis=1),
        ) * (self.temperature**2)

        loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss
        return loss

    def call(self, x):
        return self.student(x)

    # def train_step(self, data):
    #     x, y = data
    #     with tf.GradientTape() as tape:
    #         y_pred = self.student(x, training=True)
    #         loss = self.compute_loss(x, y, y_pred)
    #     trainable_vars = self.student.trainable_variables
    #     gradients = tape.gradient(loss, trainable_vars)
    #     self.optimizer.apply_gradients(zip(gradients, trainable_vars))
    #     self.compiled_metrics.update_state(y, y_pred)
    #     return {"loss": loss, **{m.name: m.result() for m in self.metrics}}

    # def test_step(self, data):
    #     x, y = data
    #     y_pred = self.student(x, training=False)
    #     loss = self.compute_loss(x, y, y_pred)
    #     self.compiled_metrics.update_state(y, y_pred)
    #     return {"loss": loss, **{m.name: m.result() for m in self.metrics}}

    # def call(self, x):
    #     return self.student(x)


if __name__ == "__main__":
    """Seeding"""
    np.random.seed(42)
    tf.random.set_seed(42)

    """ Directory for storing files """
    filedir = "distilled/2_enc"
    create_dir(filedir)

    """ Hyperparameters """
    batch_size = 4
    lr = 0.1
    num_epochs = 70
    model_path = os.path.join(filedir, "model")
    csv_path = os.path.join(filedir, "log.csv")

    """ Dataset """
    dataset_path = "brain-tumor-segmentation"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(
        dataset_path
    )

    print(f"Train: \t{len(train_x)} - {len(train_y)}")
    print(f"Valid: \t{len(valid_x)} - {len(valid_y)}")
    print(f"Test: \t{len(test_x)} - {len(test_y)}")

    train_dataset = tf_dataset(train_x, train_y, batch=batch_size)
    valid_dataset = tf_dataset(valid_x, valid_y, batch=batch_size)

    """ Model """
    student_model = build_unetr_2d(
        cf,
    )
    teacher_model = tf.keras.models.load_model(
        "final_try/model.h5",
        custom_objects={"dice_loss": dice_loss, "dice_coef": dice_coef},
    )
    # student_model.compile(loss=dice_loss, optimizer=SGD(lr), metrics=[dice_coef, "acc"])
    # model.summary()

    callbacks = [
        # ModelCheckpoint(model_path, verbose=1)
        ReduceLROnPlateau(
            monitor="val_dice_loss", factor=0.1, patience=5, min_lr=1e-7, verbose=1
        ),
        CSVLogger(csv_path),
        EarlyStopping(monitor="val_dice_loss", patience=20, restore_best_weights=False),
    ]

    distiller = Distiller(student=student_model, teacher=teacher_model)
    distiller.compile(
        optimizer=keras.optimizers.Adam(lr=lr),
        metrics=[dice_coef, "acc", dice_loss],
        student_loss_fn=dice_loss,
        distillation_loss_fn=keras.losses.KLDivergence(),
        alpha=0.2,
        temperature=2,
    )

    # Distill teacher to student
    distiller.fit(
        train_dataset,
        epochs=num_epochs,
        validation_data=valid_dataset,
        callbacks=callbacks,
    )

    # Evaluate student on test dataset
    distiller.evaluate(valid_dataset)
    distiller.student.save(filedir + "/final_student_model.h5", save_format="h5")
