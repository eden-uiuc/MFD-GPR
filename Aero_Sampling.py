import numpy as np

def sample_generator(high_fidelity,
                     low_fidelity,
                     error_model,
                     x_unlabelled,
                     prev_sample,
                     low_fidelity_bias,
                     disagreement_threshold,
                     verbose=False):

    fidelity_run = "Low Fidelity"

    mu_l, s_l = low_fidelity.predict(x_unlabelled, return_std=True)
    mu_e, s_e = error_model.predict(x_unlabelled, return_std=True)
    mu_h, s_h = high_fidelity.predict(x_unlabelled, return_std=True)

    mu_c = mu_l + mu_e
    s_c = np.sqrt(s_l ** 2 + s_e ** 2)

    scale_factor = np.mean(s_h)/np.mean(s_l)

    def kl_div(m1, s1, m2, s2):
        return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 1 / 2

    disagreement = kl_div(mu_c, s_c, mu_h, s_h)
    if verbose:
        print(f'Total Disagreement: {np.sum(disagreement)}')

    #Maximum Disagreement based Sample
    max_disagreement_sample = np.argmax(disagreement)

    #Maximum Improvement based Samples
    max_improvement_sample_hi = np.argmin(-mu_h)
    max_improvement_sample_loc = np.argmin(mu_c)
    max_improvement_sample_lo = np.argmin(mu_l)

    # Least Confident based Samples
    least_confident_hi = np.argmax(s_h)
    least_confident_loc = np.argmax(s_c)
    least_confident_lo = np.argmax(s_l)

    # print(f'Low Fidelity Uncertainty: {s_l[max_disagreement_sample]}')
    # print(f'High Fidelity Uncertainty: {s_h[max_disagreement_sample]}')

    if low_fidelity_bias * (s_l[max_disagreement_sample] * 1.0) < s_h[max_disagreement_sample]:
        fidelity_run = "High Fidelity"

    # Greedy Sampler Check
    # if np.abs(max_improvement_sample_hi-prev_sample) in {1,0} or np.abs(max_disagreement_sample-prev_sample) in {1, 0}:
    #     if verbose:
    #         print(f"Greedy Sampling Detected. Shifting to an Uncertain Sample at Index {least_confident_hi} with value {x_unlabelled[least_confident_hi]}.")
    #     return least_confident_hi, "High Fidelity"

    if low_fidelity_bias == 100:
        fidelity_run = "Low Fidelity"

    if low_fidelity_bias == 0:
        fidelity_run = "High Fidelity"

    if np.sum(disagreement) > disagreement_threshold:
        if verbose:
            print('Sampling for Disagreement')
        return max_disagreement_sample, fidelity_run
    else:
        if verbose:
            print('Sampling for Least Confident')
        return least_confident_hi, "Both"

    # return least_confident_hi, "High Fidelity"