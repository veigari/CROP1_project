# =============================================================================
# CONFIG
# =============================================================================


# =============================================================================
# Reproducibility
# =============================================================================

SEED = 3333


# =============================================================================
# Experiment configuration
# =============================================================================

CONFIG = {

    # ---------------- Experiment ----------------
    "MIX": "AVERAGE",            # "AVERAGE"
    "NOISE": "DIGITS_T2",        # "DIGITS_T2", "DIGITS_T1", "LINES"
    "LINES": "COARSE",           # "COARSE", "THIN"

    # ---------------- Training ----------------
    "MODE": "TRAIN",             # "TRAIN" | "INFERENCE"
    "EPOCHS_PREDICTOR": 100,
    "EPOCHS_CVAE": 50,
    "BATCH_SIZE": 128,

    # ---------------- Model ----------------
    "LATENT_DIM": 256,
    "INTERMEDIATE_DIM": 512,
    "BETA_DIGITS": 0.6,
    "BETA_LINES": 0.2,

    # ---------------- Data ----------------
    "IMAGE_SIZE": 28,
    "N_COND_LINES": 11,
    "N_COND_DIGITS_T2": 10,
    "N_COND_DIGITS_T1": 10,

    # ---------------- Derived ----------------
    "INPUT_DIM": 28 * 28,

    # ---------------- Inference ----------------
    "ITERATIONS": 10,
    "BIAS": 0.20,
    "SLOPE": 22.0,
}


# =============================================================================
# Paths
# =============================================================================

PATHS = {
    "CHECKPOINT": "./checkpoints/",
    "CHECKPOINT_MAX": "./checkpoints_max/",
    
    "PREDICTOR_WEIGHTS": "./checkpoints/predictor.weights.h5",
    "CVAE_WEIGHTS": "./checkpoints/cvae.weights.h5",

    "STATE_FILE": "state.pkl",
    "STATE_MAX_FILE": "state_max.pkl",
}


