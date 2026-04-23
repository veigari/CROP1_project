# =============================================================================
# MODELS
# =============================================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization


# =============================================================================
# VAE LOSS LAYER
# =============================================================================

class VAELossLayer(layers.Layer):
    def __init__(self, beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.beta = beta

    def call(self, inputs):
        x, x_out, z_mean, z_log_var = inputs

        # Reconstruction loss (per sample)
        recon = tf.reduce_sum(tf.square(x - x_out), axis=1)

        # KL divergence (per sample)
        kl = -0.5 * tf.reduce_sum(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var),
            axis=1
        )

        # Total loss
        loss = tf.reduce_mean(recon + self.beta * kl)

        self.add_loss(loss)

        return x_out


# =============================================================================
# PREDICTOR CNN
# =============================================================================

def build_predictor(image_size, n_cond):
    original_dim = image_size * image_size

    inputs = Input(shape=(original_dim,), name="predictor_input")

    x = layers.Reshape((image_size, image_size, 1))(inputs)

    x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(x)
    x = BatchNormalization()(x)

    x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x = BatchNormalization()(x)

    x = layers.Flatten()(x)
    x = Dropout(0.5)(x)

    outputs = Dense(n_cond, activation="softmax")(x)

    model = Model(inputs, outputs, name="predictor_C")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy"
    )

    return model


# =============================================================================
# CVAE
# =============================================================================

def build_cvae(input_dim=784, cond_dim=10, latent_dim=256, beta=1.0):

    # ---------------- Encoder ----------------
    x_in = Input(shape=(input_dim,), name="x_input")
    c_in = Input(shape=(cond_dim,), name="c_input")

    x = layers.Concatenate()([x_in, c_in])
    x = Dense(512, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    z_mean = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        eps = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps

    z = layers.Lambda(sampling, name="z")([z_mean, z_log_var])

    encoder = Model([x_in, c_in], [z_mean, z_log_var, z], name="encoder")

    # ---------------- Decoder ----------------
    z_in  = Input(shape=(latent_dim,), name="z_input")
    c_dec = Input(shape=(cond_dim,), name="c_dec")

    x = layers.Concatenate()([z_in, c_dec])
    x = Dense(512, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)

    out = Dense(input_dim, activation="sigmoid")(x)

    decoder = Model([z_in, c_dec], out, name="decoder")

    # ---------------- VAE ----------------
    z_mean, z_log_var, z = encoder([x_in, c_in])
    x_out = decoder([z, c_in])

    outputs = VAELossLayer(beta=beta)(
        [x_in, x_out, z_mean, z_log_var]
    )

    vae = Model([x_in, c_in], outputs, name="cvae")
    vae.compile(optimizer=tf.keras.optimizers.Adam())

    return vae, encoder, decoder


# =============================================================================
# BEST DIGIT VAR SIGMOID
# =============================================================================

def best_digit_var_sigmoid(
    x_mix_filtered_2,
    x_mix_orig,
    alpha,
    bias,
    slope,
    predictor,
    encoder,
    decoder
):

    # Step 1: symmetry
    x_mix_filtered_1 = 2 * x_mix_orig - x_mix_filtered_2
    x_mix_filtered_1 = np.clip(x_mix_filtered_1, 0, 1)

    # Step 2: condition (predictor)
    condition = predictor.predict(x_mix_filtered_1, verbose=0)

    # Step 3: encode
    z_mean, z_log_var, _ = encoder.predict(
        [x_mix_filtered_1, condition],
        verbose=0
    )

    # Step 4: variance control
    z_log_var_mod = z_log_var + alpha

    # Step 5: sampling
    epsilon = np.random.normal(size=z_mean.shape)
    z = z_mean + np.exp(0.5 * z_log_var_mod) * epsilon

    # Step 6: decode
    x_decoded = decoder.predict([z, condition], verbose=0)

    # Step 7: sigmoid sharpening
    x_decoded = (x_decoded - bias) * slope
    x_decoded = tf.sigmoid(x_decoded).numpy()

    # Step 8: filtering
    x_filtered = 2 * x_mix_orig * x_decoded
    x_filtered = np.clip(x_filtered, 0, 1)

    return x_filtered, x_decoded