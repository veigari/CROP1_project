# =============================================================================
# MAIN
# =============================================================================

from config import CONFIG, PATHS, SEED
from data import build_dataset
from models import build_predictor, build_cvae, best_digit_var_sigmoid
from inference import run_inference
from utils import outcomes, batched_psnr, batched_ssim, photo_group, save_state, set_seed, evaluate_predictor
import os
import tensorflow as tf
import numpy as np


def main():

    set_seed(SEED)
    cfg = CONFIG

    # ---------------- DATA ----------------

    data = build_dataset(cfg)

    x_train = data["x_train"]
    y_train = data["y_train"]
    x_val   = data["x_val"]
    y_val   = data["y_val"]

    x_test = data["x_test"]
    y_test = data["y_test"]

    x_test_mix = data["x_test_mix"]

    x_test_1 = data["x_test_1"]
    y_test_1 = data["y_test_1"]
    x_test_mix = data["x_test_mix"]
    y_test_expanded = data["y_test_expanded"]

    if cfg["NOISE"] == "LINES":
        N_COND = cfg["N_COND_LINES"]
        BETA = cfg["BETA_LINES"]        
    elif cfg["NOISE"] == "DIGITS_T2":
        N_COND = cfg["N_COND_DIGITS_T2"]
        BETA = cfg["BETA_DIGITS"]
    elif cfg["NOISE"] == "DIGITS_T1":
        N_COND = cfg["N_COND_DIGITS_T1"]
        BETA = cfg["BETA_DIGITS"]
    else:
        raise ValueError(f"Unknown NOISE mode: {noise}")


    # ---------------- MODELS ----------------
    predictor = build_predictor(cfg["IMAGE_SIZE"], N_COND)
    
    vae, encoder, decoder = build_cvae(
        input_dim=cfg["INPUT_DIM"],
        cond_dim=N_COND,
        latent_dim=cfg["LATENT_DIM"],
        beta=BETA
    )

    # ---------------- MODE SWITCH ----------------
    if cfg["MODE"] == "TRAIN":

        print(">>>>>>>> TRAINING MODE")

        os.makedirs(PATHS["CHECKPOINT"], exist_ok=True)

        #---------------------------------------------------
        # PREDICTOR
        #---------------------------------------------------

        # -------- Callbacks Predictor --------

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        )

        cp_callback_predictor = tf.keras.callbacks.ModelCheckpoint(
            filepath=PATHS["PREDICTOR_WEIGHTS"],
            save_weights_only=True,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        )

        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )

        # -------- Train predictor --------
        history = predictor.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=cfg["EPOCHS_PREDICTOR"],
            batch_size=cfg["BATCH_SIZE"],
            callbacks=[
                cp_callback_predictor,
                early_stopping,
                reduce_lr,
            ],
            verbose=1
        )

        # assure best model
        predictor.load_weights(PATHS["PREDICTOR_WEIGHTS"])

        print(f"Predictor trained and loaded from {PATHS['PREDICTOR_WEIGHTS']}")


        #---------------------------------------------------
        # CVAE
        #---------------------------------------------------

        # -------- Callbacks CVAE --------

        early_stopping_cvae = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=30,
            min_delta=1e-4,
            start_from_epoch=20,
            restore_best_weights=True
        )

        cp_callback_cvae = tf.keras.callbacks.ModelCheckpoint(
            filepath=PATHS["CVAE_WEIGHTS"],
            save_weights_only=True,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        )

        reduce_lr_cvae = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=10,
            min_lr=1e-6,
            verbose=1
        )

        # -------- Train CVAE --------
        c_train = y_train
        c_val   = y_val

        vae.fit(
            [x_train, c_train],
            None,  
            validation_data=([x_val, c_val], None),
            epochs=cfg["EPOCHS_CVAE"],
            batch_size=cfg["BATCH_SIZE"],
            callbacks=[
                cp_callback_cvae,
                early_stopping_cvae,
                reduce_lr_cvae,
            ],
            verbose=1
        )

        # assure best model
        vae.load_weights(PATHS["CVAE_WEIGHTS"])
        print("CVAE trained")


    else:
        print(">>>>>>>> INFERENCE MODE")

        # -------- Load weights --------
        predictor.load_weights(PATHS["PREDICTOR_WEIGHTS"])
        vae.load_weights(PATHS["CVAE_WEIGHTS"])


    ## Preditor TEST -------------------------------------
    # -------------------- EVALUATION --------------------
    evaluate_predictor(
        predictor,
        x_train, y_train,
        x_val, y_val,
        x_test, y_test
    )

    print("\n--- LATENT ANALYSIS ---")

    z_mean, z_log_var, _ = encoder.predict([x_val, y_val], verbose=0)

    kl = -0.5 * np.sum(
        1 + z_log_var - np.square(z_mean) - np.exp(z_log_var),
        axis=1
    )

    x_recon = decoder.predict([z_mean, y_val], verbose=0)

    recon = np.sum((x_val - x_recon) ** 2, axis=1)

    print("Recon mean:", np.mean(recon))
    print("KL mean:", np.mean(kl))


    # ---------------- INFERENCE ----------------
    run_inference(
        x_test_mix=x_test_mix,
        x_test_orig=x_test,
        y_test_orig=y_test,
        x_test_1_orig=x_test_1,
        y_test_1_orig=y_test_1,
        y_test_expanded=y_test_expanded,
        NOISE=cfg["NOISE"],
        predictor=predictor,
        encoder=encoder,
        decoder=decoder,
        best_digit_var_sigmoid=best_digit_var_sigmoid,
        outcomes=outcomes,
        batched_psnr=batched_psnr,
        batched_ssim=batched_ssim,
        photo_group=photo_group,
        save_state=save_state,
        state_checkpoint_path=PATHS["CHECKPOINT"],
        state_file=PATHS["STATE_FILE"],
        state_max_checkpoint_path=PATHS["CHECKPOINT_MAX"],
        state_max_file=PATHS["STATE_MAX_FILE"],
        Iterations=cfg["ITERATIONS"],
        bias=cfg["BIAS"],
        slope=cfg["SLOPE"],
    )
    

if __name__ == "__main__":
    main()