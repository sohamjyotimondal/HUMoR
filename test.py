import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import cv2
from tqdm import tqdm
import tensorflow as tf
from patchify import patchify
from trainstudent import load_dataset, create_dir
from metrics import dice_loss, dice_coef
from time import time
import csv

""" UNETR  Configration """
cf = {}
cf["image_size"] = 256
cf["num_channels"] = 3
cf["num_layers"] = 12
cf["hidden_dim"] = 128
cf["mlp_dim"] = 32
cf["num_heads"] = 6
cf["dropout_rate"] = 0.1
cf["patch_size"] = 16
cf["num_patches"] = (cf["image_size"] ** 2) // (cf["patch_size"] ** 2)
cf["flat_patches_shape"] = (
    cf["num_patches"],
    cf["patch_size"] * cf["patch_size"] * cf["num_channels"],
)


if __name__ == "__main__":
    """Seeding"""
    np.random.seed(42)
    tf.random.set_seed(42)

    """ Directory for storing files """
    create_dir(f"results")

    """ Load the model """
    directory = "files_er3"
    directory2 = "files_unetr"
    model_path = os.path.join(directory, "model.h5")
    model = tf.keras.models.load_model(
        model_path, custom_objects={"dice_loss": dice_loss, "dice_coef": dice_coef}
    )
    model_path2 = os.path.join(directory2, "model.h5")
    model2 = tf.keras.models.load_model(
        model_path2, custom_objects={"dice_loss": dice_loss, "dice_coef": dice_coef}
    )
    """ Dataset """
    dataset_path = "brain-tumor-segmentation"
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(
        dataset_path
    )

    print(f"Train: \t{len(train_x)} - {len(train_y)}")
    print(f"Valid: \t{len(valid_x)} - {len(valid_y)}")
    print(f"Test: \t{len(test_x)} - {len(test_y)}")

    pred_time = []
    pred_time2 = []
    """ Prediction """
    for x, y in tqdm(zip(test_x, test_y), total=len(test_x)):
        """Extracting the name"""
        name = x.split("/")[-1]

        """ Reading the image """
        image = cv2.imread(x, cv2.IMREAD_COLOR)
        image = cv2.resize(image, (cf["image_size"], cf["image_size"]))
        x = image / 255.0

        patch_shape = (cf["patch_size"], cf["patch_size"], cf["num_channels"])
        patches = patchify(x, patch_shape, cf["patch_size"])
        patches = np.reshape(patches, cf["flat_patches_shape"])
        patches = patches.astype(np.float32)
        patches = np.expand_dims(patches, axis=0)

        """ Read Mask """
        mask = cv2.imread(y, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (cf["image_size"], cf["image_size"]))
        mask = mask / 255.0
        mask = np.expand_dims(mask, axis=-1)
        mask = np.concatenate([mask, mask, mask], axis=-1)

        """#save prediction time Prediction """

        avg_time = 0
        avg_time2 = 0
        for i in range(50):
            start = time()
            pred = model.predict(patches, verbose=0)[0]
            end = time()
            avg_time += end - start
            start2 = time()
            pred2 = model2.predict(patches, verbose=0)[0]
            end2 = time()
            avg_time2 += end2 - start2

        avg_time /= 50
        pred_time.append(avg_time)
        avg_time2 /= 50
        pred_time2.append(avg_time2)

        pred = np.concatenate([pred, pred, pred], axis=-1)

        """ Save final mask """
        line = np.ones((cf["image_size"], 10, 3)) * 255
        cat_images = np.concatenate([image, line, mask * 255, line, pred * 255], axis=1)
        save_image_path = os.path.join("results", name)
        cv2.imwrite(save_image_path, cat_images)

    # save prediction time with path,time as first line as it is csv
    with open(f"{directory}/prediction_time.csv", "w") as f:
        f.write("path,time\n")
        for i in range(len(test_x)):
            f.write(f"{test_x[i]},{pred_time[i]}\n")

    with open(f"{directory2}/prediction_time.csv", "w") as f:
        f.write("path,time\n")
        for i in range(len(test_x)):
            f.write(f"{test_x[i]},{pred_time2[i]}\n")
