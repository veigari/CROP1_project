# =============================================================================
# UTILS
# =============================================================================

import numpy as np
import tensorflow as tf
import random
import os
import pickle
import matplotlib.pyplot as plt


# =============================================================================
# Reproducibility setup
# =============================================================================

# =============================================================================
# SEED
# =============================================================================

def set_seed(seed=3333):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


# =============================================================================
# SAVE / LOAD STATE
# =============================================================================

def save_state(variables, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'wb') as f:
        pickle.dump(variables, f)


def load_state(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)


# =============================================================================
# OUTCOMES
# =============================================================================

def outcomes(
    x_decoded_1,
    x_decoded_2,
    x_mix_filtered_1,
    x_mix_filtered_2,
    x_mix_orig,
    x,
    x_1,
    y,
    y_1,
    predictor   # 
):

    # ---------------- Predictions ----------------
    pred1 = predictor.predict(x_mix_filtered_1, verbose=0)
    pred2 = predictor.predict(x_mix_filtered_2, verbose=0)

    y_predicted_1_f = np.argmax(pred1, axis=1)
    y_predicted_2_f = np.argmax(pred2, axis=1)

    # ---------------- True labels ----------------
    y_reduced = np.argmax(y, axis=1)
    y_1_reduced = np.argmax(y_1, axis=1)

    # ---------------- Selection logic ----------------
    select_1   = (y_reduced == y_predicted_1_f).astype(int)
    select_1_1 = (y_1_reduced == y_predicted_1_f).astype(int)

    select_2   = (y_reduced == y_predicted_2_f).astype(int)
    select_2_1 = (y_1_reduced == y_predicted_2_f).astype(int)

    select_1_AND = select_1 * select_1_1
    select_1_OR  = select_1 + select_1_1 - select_1_AND

    select_2_AND = select_2 * select_2_1
    select_2_OR  = select_2 + select_2_1 - select_2_AND

    s_best_AND = select_1_OR * select_2_OR
    s_best_OR  = select_1_OR + select_2_OR - s_best_AND

    # ---------------- Metrics ----------------
    m_OR = np.mean(s_best_OR)

    select_reduced = (y_reduced != y_1_reduced).astype(int)
    select_12_f = (y_predicted_1_f == y_predicted_2_f).astype(int)

    s_reduced_12_f_AND = select_reduced * select_12_f
    s_best_AND_AND = (s_best_AND - s_reduced_12_f_AND) * select_1_OR

    m_AND_AND = np.mean(s_best_AND_AND)

    # Digit recovery
    digit_recovered = (
        (y_predicted_1_f == y_reduced) |
        (y_predicted_2_f == y_reduced)
    ).astype(int)

    m_digit_recall = np.mean(digit_recovered)

    # ---------------- Output ----------------
    x_best_predicted_1 = (x_mix_filtered_1 + x_mix_filtered_2) / 2

    return (
        x_best_predicted_1,
        y_predicted_1_f,
        y_predicted_2_f,
        m_OR,
        m_AND_AND,
        m_digit_recall
    )


# =============================================================================
# Evaluate Predictor
# =============================================================================

def evaluate_predictor(predictor, x_train, y_train, x_val, y_val, x_test, y_test):

    # Predictions
    y_pred_train = np.argmax(predictor.predict(x_train, verbose=0), axis=1)
    y_pred_val   = np.argmax(predictor.predict(x_val,   verbose=0), axis=1)
    y_pred_test  = np.argmax(predictor.predict(x_test,  verbose=0), axis=1)

    # Ground truth
    y_train_true = np.argmax(y_train, axis=1)
    y_val_true   = np.argmax(y_val,   axis=1)
    y_test_true  = np.argmax(y_test,  axis=1)

    # Accuracy
    acc_train = np.mean(y_pred_train == y_train_true)
    acc_val   = np.mean(y_pred_val   == y_val_true)
    acc_test  = np.mean(y_pred_test  == y_test_true)

    print(f"Train Accuracy: {acc_train:.4f}")
    print(f"Val   Accuracy: {acc_val:.4f}")
    print(f"Test  Accuracy: {acc_test:.4f}")

    return acc_train, acc_val, acc_test

# =============================================================================
# GRAPHICS
# =============================================================================

def foto_mnist(x, size):
    return (np.reshape(x, (size, size)) * 255).astype(np.uint8)


def photo_group(
    num_row, num_col,
    figsize_x, figsize_y,
    num_pixels,
    num_functions,
    num_row_group,
    num_col_group,
    img_group,
    e_img,
    labels_group,
    labels_index
):

    fig, axes = plt.subplots(
        num_row * num_row_group,
        num_col * num_col_group,
        figsize=(figsize_x, figsize_y)
    )

    for i_group in range(num_row_group):
        ii = i_group * num_row

        for i in range(num_row):
            for j_group in range(num_col_group):
                jj = j_group * num_col

                for j in range(num_col):

                    if num_row_group < num_col_group:
                        k = j_group + i_group*num_row_group
                        axes[ii + i][jj + j].imshow(foto_mnist(img_group[k,(j)+(num_col * i),:],num_pixels),\
                                        interpolation='nearest', cmap='gray', vmin=0, vmax=255)
                        axes[0][jj].xaxis.set_label_position('top')
                        axes[0][jj].set_xlabel(e_img[j_group].numpy().decode('utf-8'), fontsize=11, color='black', loc='left')
                        axes[i][jj + j].tick_params(labelbottom=False, labelleft=False)
                        axes[i][jj + j].tick_params(which='both', length=0)
                    else:
                        k = i_group + j_group*num_col_group
                        axes[ii + i][jj + j].imshow(foto_mnist(img_group[k,(i)+(num_row * j),:],num_pixels),\
                                        interpolation='nearest', cmap='gray', vmin=0, vmax=255)
                        axes[0][jj].xaxis.set_label_position('top')
                        axes[ii][0].set_ylabel(e_img[i_group], fontsize=11, color='black', loc='top')
                        axes[ii + i][j].tick_params(labelbottom=False, labelleft=False)
                        axes[ii + i][j].tick_params(which='both', length=0)
                        if i in labels_index:
                            axes[i][jj + j].set_title((int(np.argmax(labels_group[i,0,j,:])), int(np.argmax(labels_group[i,1,j,:]))))


    plt.tight_layout()



# =============================================================================
# QUALITY METRICS
# =============================================================================

# -----------------------------------------------------------------------------
# PSNR definition 
# -----------------------------------------------------------------------------

def psnr_grayscale(target, preds):

    target = tf.convert_to_tensor(target, dtype=tf.float32)
    preds  = tf.convert_to_tensor(preds, dtype=tf.float32)

    # Assure shape
    if len(target.shape) == 1:
        target = tf.expand_dims(target, axis=0)
    if len(preds.shape) == 1:
        preds = tf.expand_dims(preds, axis=0)

    # Reshape 
    target = tf.reshape(target, (-1, 28, 28, 1))
    preds  = tf.reshape(preds,  (-1, 28, 28, 1))

    psnr = tf.image.psnr(target, preds, max_val=1.0)

    return psnr

def batched_psnr(gt1, gt2, gen1, gen2):

    # Calculate PSNR for pairs (gt1, gen1) and (gt2, gen2)
    batched_psnr_12 = (
        0.5 * psnr_grayscale(gt1, gen1) +
        0.5 * psnr_grayscale(gt2, gen2)
    )

    # Calculate PSNR for pairs (gt1, gen2) and (gt2, gen1)
    batched_psnr_21 = (
        0.5 * psnr_grayscale(gt1, gen2) +
        0.5 * psnr_grayscale(gt2, gen1)
    )

    # Compute the maximum PSNR between the two pairs
    bpsnr_max = tf.math.maximum(batched_psnr_12, batched_psnr_21)

    # Compute the mean of the maximum PSNR values
    bpsnr_mean = tf.reduce_mean(bpsnr_max, axis=None, keepdims=False)

    # Compute the standard deviation of the maximum PSNR values
    bpsnr_std = tf.math.reduce_std(bpsnr_max, axis=None, keepdims=False)

    return bpsnr_mean, bpsnr_std



# -----------------------------------------------------------------------------
# SSIM definition  - (Structural Similarity Metric)
# -----------------------------------------------------------------------------

def ssim_grayscale(target, preds):

    target = tf.convert_to_tensor(target, dtype=tf.float32)
    preds  = tf.convert_to_tensor(preds, dtype=tf.float32)

    if len(target.shape) == 1:
        target = tf.expand_dims(target, axis=0)
    if len(preds.shape) == 1:
        preds = tf.expand_dims(preds, axis=0)

    target = tf.reshape(target, (-1, 28, 28, 1))
    preds  = tf.reshape(preds,  (-1, 28, 28, 1))

    ssim = tf.image.ssim(
        target, preds,
        max_val=1.0,
        filter_size=11,
        filter_sigma=1.5,
        k1=0.01,
        k2=0.03
    )

    return ssim


def batched_ssim(gt1, gt2, gen1, gen2):

    # Calculate SSIM for pairs (gt1, gen1) and (gt2, gen2)
    batched_ssim_12 = (
        0.5 * ssim_grayscale(gt1, gen1) +
        0.5 * ssim_grayscale(gt2, gen2)
    )

    # Calculate SSIM for pairs (gt1, gen2) and (gt2, gen1)
    batched_ssim_21 = (
        0.5 * ssim_grayscale(gt1, gen2) +
        0.5 * ssim_grayscale(gt2, gen1)
    )

    # Compute the maximum SSIM between the two pairs
    bssim_max = tf.math.maximum(batched_ssim_12, batched_ssim_21)

    # Compute the mean of the maximum SSIM values
    bssim_mean = tf.reduce_mean(bssim_max, axis=None, keepdims=False)

    # Compute the standard deviation of the maximum SSIM values
    bssim_std = tf.math.reduce_std(bssim_max, axis=None, keepdims=False)

    return bssim_mean, bssim_std
