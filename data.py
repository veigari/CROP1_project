# =============================================================================
# DATA
# =============================================================================

import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


# =============================================================================
# LINES GENERATION
# =============================================================================

def generate_line_image(image_size=28, n_vertical=2, n_horizontal=2, thickness=1):
    img = np.zeros((image_size, image_size), dtype=np.float32)

    cols = np.random.choice(image_size, n_vertical, replace=False)
    for c in cols:
        img[:, max(0, c-thickness):min(image_size, c+thickness+1)] = 1.0

    rows = np.random.choice(image_size, n_horizontal, replace=False)
    for r in rows:
        img[max(0, r-thickness):min(image_size, r+thickness+1), :] = 1.0

    return img


def generate_lines_dataset(n_samples, image_size=28, n_vertical=2, n_horizontal=2, thickness=1):
    data = np.zeros((n_samples, image_size * image_size), dtype=np.float32)

    for i in range(n_samples):
        img = generate_line_image(image_size, n_vertical, n_horizontal, thickness)
        data[i] = img.reshape(-1)

    return data


# =============================================================================
# MNIST + SPLIT
# =============================================================================

def load_mnist(image_size=28):
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32") / 255.0

    x_train = x_train.reshape(-1, image_size * image_size)
    x_test  = x_test.reshape(-1, image_size * image_size)

    # One-hot
    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)

    # Split train / val
    split = int(0.91667 * len(x_train))
    x_val = x_train[split:]
    y_val = y_train[split:]

    x_train = x_train[:split]
    y_train = y_train[:split]

    return x_train, y_train, x_val, y_val, x_test, y_test


# =============================================================================
# DATASET BUILDER (CROP)
# =============================================================================

def build_dataset(CONFIG):
    image_size = CONFIG["IMAGE_SIZE"]
    noise      = CONFIG["NOISE"]
    lines_mode = CONFIG["LINES"]

    # ---------------- MNIST ----------------
    x_train, y_train, x_val, y_val, x_test, y_test = load_mnist(image_size)

    # ---------------- LINES PARAMS ----------------
    if lines_mode == "COARSE":
        thickness, n_vertical, n_horizontal = 1, 2, 2
    elif lines_mode == "THIN":
        thickness, n_vertical, n_horizontal = 0, 7, 7
    else:
        raise ValueError(f"Unknown LINES mode: {lines_mode}")

    # ---------------- LINES DATA ----------------
    n_train = x_train.shape[0] #// 10
    n_val   = x_val.shape[0]   #// 10
    n_test  = x_test.shape[0]  #// 10

    x_train_lines = generate_lines_dataset(n_train, image_size, n_vertical, n_horizontal, thickness)
    x_val_lines   = generate_lines_dataset(n_val,   image_size, n_vertical, n_horizontal, thickness)
    x_test_lines  = generate_lines_dataset(n_test,  image_size, n_vertical, n_horizontal, thickness)

    # ---------------- LABELS (11 classes) ----------------
    def expand_labels(y):
        y_exp = np.zeros((y.shape[0], 11), dtype=np.float32)
        y_exp[:, :10] = y
        return y_exp

    y_train_exp = expand_labels(y_train)
    y_val_exp   = expand_labels(y_val)
    y_test_exp  = expand_labels(y_test)

    y_lines_train = np.zeros((x_train_lines.shape[0], 11), dtype=np.float32)
    y_lines_train[:, 10] = 1.0

    y_lines_val = np.zeros((x_val_lines.shape[0], 11), dtype=np.float32)
    y_lines_val[:, 10] = 1.0

    y_lines_test = np.zeros((x_test_lines.shape[0], 11), dtype=np.float32)
    y_lines_test[:, 10] = 1.0

    # ---------------- COMBINE ----------------
    x_train_total = np.concatenate([x_train, x_train_lines], axis=0)
    y_train_total = np.concatenate([y_train_exp, y_lines_train], axis=0)

    x_val_total = np.concatenate([x_val, x_val_lines], axis=0)
    y_val_total = np.concatenate([y_val_exp, y_lines_val], axis=0)

    x_test_total = np.concatenate([x_test, x_test_lines], axis=0)
    y_test_total = np.concatenate([y_test_exp, y_lines_test], axis=0)

    # ---------------- SHUFFLE ----------------
    def shuffle(x, y):
        perm = np.random.permutation(x.shape[0])
        return x[perm], y[perm]

    x_train_total, y_train_total = shuffle(x_train_total, y_train_total)
    x_val_total, y_val_total     = shuffle(x_val_total, y_val_total)
    x_test_total, y_test_total   = shuffle(x_test_total, y_test_total)


    # ---------------- OVERLAPPING ----------------

    if noise == "LINES":
        # Training --------------------------------
        x_train_total = x_train_total
        y_train_total = y_train_total
        x_val_total   = x_val_total
        y_val_total   = y_val_total
        # Testing ---------------------------------
        x_test        = x_test
        y_test        = y_test        
        x_test_1      = x_test_lines
        y_test_1      = y_lines_test
    elif noise == "DIGITS_T2":
        # Training --------------------------------
        x_train_total = x_train
        y_train_total = y_train
        x_val_total   = x_val
        y_val_total   = y_val
        # Testing ---------------------------------
        x_test        = x_test
        y_test        = y_test     
        perm = np.random.permutation(x_test.shape[0])
        x_test_1      = x_test[perm]
        y_test_1      = y_test[perm]
    elif noise == "DIGITS_T1":
        # Training --------------------------------
        x_train_total = x_train
        y_train_total = y_train
        x_val_total   = x_val
        y_val_total   = y_val
        # Testing ---------------------------------
        x_test        = x_test
        y_test        = y_test     
        x_test_1      = x_test
        y_test_1      = y_test
    else:
        raise ValueError(f"Unknown NOISE mode: {noise}")


    # ---------------- MIX ----------------
    x_test_mix = (x_test + x_test_1) / 2.0

    return {
        "x_train": x_train_total,
        "y_train": y_train_total,
        "x_val": x_val_total,
        "y_val": y_val_total,
        "x_test": x_test,
        "y_test": y_test,
        "x_test_1": x_test_1,
        "y_test_1": y_test_1,
        "x_test_mix": x_test_mix,
        "y_test_expanded": y_test_exp,
    }


