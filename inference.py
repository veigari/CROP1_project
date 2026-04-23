# =============================================================================
# INFERENCE
# =============================================================================

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
plt.ion()

def run_inference(
    x_test_mix,
    x_test_orig,
    y_test_orig,
    x_test_1_orig,
    y_test_1_orig,
    y_test_expanded,
    NOISE,
    predictor,
    encoder,
    decoder,
    best_digit_var_sigmoid,
    outcomes,
    batched_psnr,
    batched_ssim,
    photo_group,
    save_state,
    state_checkpoint_path,
    state_file,
    state_max_checkpoint_path,
    state_max_file,
    Iterations=100,
    bias=0.20,
    slope=22.0
):

    # -------------------- Initialization --------------------
    x_test_mix_orig       = x_test_mix.copy()
    x_test_mix_filtered_1 = x_test_mix.copy()
    x_test_mix_filtered_2 = x_test_mix.copy()

    # -------------------- Data selection --------------------
    if NOISE == "LINES":
        y_test = y_test_expanded
        x_test = x_test_orig
        x_test_1 = x_test_1_orig
        y_test_1 = y_test_1_orig

    elif NOISE == "DIGITS_T2":
        y_test = y_test_orig
        x_test = x_test_orig
        x_test_1 = x_test_1_orig
        y_test_1 = y_test_1_orig

    elif NOISE == "DIGITS_T1":
        y_test = y_test_orig
        y_test_1 = y_test_orig
        x_test = x_test_orig
        x_test_1 = x_test_orig

        x_test_mix_orig       = x_test_orig
        x_test_mix_filtered_1 = x_test_orig
        x_test_mix_filtered_2 = x_test_orig

    else:
        raise ValueError(f"Unknown NOISE mode: {NOISE}")

    x__x = np.zeros_like(x_test_mix)

    # -------------------- Latent control --------------------
    beta = 1.0
    alpha_1 = -21.0 #-17. #-21.0
    alpha_2 = -1.0 #-2. #-1.0
    alpha_1_0 = -20.0 #-10. #-20.0
    alpha_2_0 = -20.0 #-19. #-20.0
    gamma = 0.0

    m_AND_AND_max = 0.0

    List =   [0, 1, 2, 3, 4, 5, 6, 7, 10, 100, 200, 500, 800, 999]    #list(range(0, Iterations, 100))

    # -------------------- Main loop --------------------
    for j in range(Iterations):

        # Step 1
        x_test_mix_filtered_1, x_test_decoded_1 = best_digit_var_sigmoid(
            x_test_mix_filtered_2,
            x_test_mix_orig,
            alpha_2,
            bias,
            slope,
            predictor,
            encoder,
            decoder
        )

        alpha_2 += alpha_2_0 * (-1.0)**j
        alpha_2 = np.clip(alpha_2, -50, 50)

        # Step 2
        x_test_mix_filtered_2, x_test_decoded_2 = best_digit_var_sigmoid(
            x_test_mix_filtered_1,
            x_test_mix_orig,
            alpha_1,
            bias,
            slope,
            predictor,
            encoder,
            decoder
        )

        alpha_1 += alpha_1_0 * (-1.0)**(j + 1)
        alpha_1 = np.clip(alpha_1, -50, 50)

        print("ITERATION:", j)

        (
            x_test_best_predicted_1,
            y_test_predicted_1_f,
            y_test_predicted_2_f,
            m_OR,
            m_AND_AND,
            m_digit_recall
        ) = outcomes(
            x_test_decoded_1,
            x_test_decoded_2,
            x_test_mix_filtered_1,
            x_test_mix_filtered_2,
            x_test_mix_orig,
            x_test,
            x_test_1,
            y_test,
            y_test_1,
            predictor
        )

        print("Accuracy(At least one): ", m_OR)
        print("Accuracy(Both images): ", m_AND_AND)
        print("Digit Recovery Accuracy:", m_digit_recall)


        # -------------------- Visualization --------------------
        if j in List:
            num_row = 1
            num_col = 10
            num_pixels = 28
            num_functions = 8
            num_row_group = 8
            num_col_group = 1

            figsize_x = num_col
            figsize_y = num_row * num_row_group

            img_group = tf.stack([
                x_test_mix_orig, x_test, x_test_1,
                x_test_mix_filtered_1, x_test_mix_filtered_2,
                x_test_decoded_1, x_test_decoded_2,
                x_test_best_predicted_1
            ])

            e_img = [
                "x_mix", "x_test", "x_test_1",
                "x_filt_1", "x_filt_2",
                "x_deco_1", "x_deco_2",
                "x_best_pred"
            ]

            labels_group = np.array([[y_test, y_test_1]])
            labels_index = [0]

            photo_group(
                num_row, num_col, figsize_x, figsize_y, num_pixels,
                num_functions, num_row_group, num_col_group,
                img_group, e_img, labels_group, labels_index
            )

            #plt.clf()
            #plt.show()
            #plt.pause(0.001)
            plt.draw()
            plt.pause(0.1)


        # -------------------- Save checkpoint --------------------
        if j % 10 == 0:
            variables_to_save = {
                'x_test_mix_orig': x_test_mix_orig,
                'x_test': x_test,
                'x_test_1': x_test_1,
                'x_test_mix_filtered_1': x_test_mix_filtered_1,
                'x_test_mix_filtered_2': x_test_mix_filtered_2,
                'x_test_decoded_1': x_test_decoded_1,
                'x_test_decoded_2': x_test_decoded_2,
                'x__x': x__x,
                'x_test_best_predicted_1': x_test_best_predicted_1,
                'y_test': y_test,
                'y_test_1': y_test_1,
                'm_OR': m_OR,
                'm_AND_AND': m_AND_AND,
                'm_digit_recall': m_digit_recall,
                'beta': beta,
                'alpha_1': alpha_1,
                'alpha_2': alpha_2,
                'bias': bias,
                'slope': slope,
                'gamma': gamma,
                'Iterations': Iterations,
                'j': j
            }

            save_state(variables_to_save, state_checkpoint_path + state_file)


        # -------------------- Save best --------------------
        if m_AND_AND > m_AND_AND_max:
            m_AND_AND_max = m_AND_AND

            variables_to_save = {
                'm_AND_AND_max': m_AND_AND_max,
                'm_OR_max': m_OR,
                'j': j
            }

            save_state(variables_to_save, state_max_checkpoint_path + state_max_file)


    #--------------------------------------------------- 
    # QUALITY METRICS 
    #---------------------------------------------------

    # ---------------- PSNR ----------------

    gt1 = x_test
    gt2 = x_test_1
    gen1 = x_test_mix_filtered_1
    gen2 = x_test_mix_filtered_2

    # Calculate batched PSNR mean and standard deviation
    bpsnr_mean, bpsnr_std = batched_psnr(gt1, gt2, gen1, gen2)

    # Print the results
    print("Batched PSNR Mean:", bpsnr_mean.numpy())
    print("Batched PSNR Standard Deviation:", bpsnr_std.numpy())

   
    # ---------------- SSIM ----------------

    gt1 = x_test
    gt2 = x_test_1
    gen1 = x_test_mix_filtered_1
    gen2 = x_test_mix_filtered_2

    # Calculate batched PSNR mean and standard deviation
    bssim_mean, bssim_std = batched_ssim(gt1, gt2, gen1, gen2)

    # Print the results
    print("Batched SSIM Mean:", bssim_mean.numpy())
    print("Batched SSIM Standard Deviation:", bssim_std.numpy())



    return m_AND_AND_max