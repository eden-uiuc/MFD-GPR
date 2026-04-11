from itertools import product

import numpy as np
from matplotlib import pyplot as plt, rcParams
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from Aero_Sampling import *
from Helpers import *
import warnings

"""
The Main Program, which runs 3 Gaussian Process Regressors for each Fidelity – High, Low and Error. It calls the 
Aerodynamics Sampling (Aero_Sampling) every iteration, and runs a fidelity based on the total disagreement based on the 
KL Divergence or Least Confidence of the Sampling. Based on the updated knowledge the GPR then refits and this updated 
knowledge is then used to collect a new uncertain/max_disagreement sample from the Sampling Generator. 
This runs iteratively until converged or the budget is exhausted. 
"""

if __name__ == '__main__':

    # Warning Statements Ignored
    warnings.simplefilter("ignore")

    # Knobs
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=[1]*4, length_scale_bounds=(1e-2, 1e2))    # Kernel Declaration for GPRs
    oned_kernel = RBF(length_scale=[1], length_scale_bounds=(1e-2, 1e2))

    # Test Knobs (To be Deleted Later)
    low_bias_range = np.linspace(0, 100, 11)
    d_threshold_range = np.linspace(2e5, 5e9, 25)
    budget_range = np.linspace(500, 5000, 10)

    # low_bias = 10        # Low-Fidelity Bias
    # d_threshold = 4e6    # Disagreement Threshold (Decides the Fidelity Run)
    # budget = 5000        # Budget allotted to the function for use in Regressions

    n_samples = 1000         # Number of Training Samples
    np.random.seed(42)     # Random Seed for Reproducibility of Results
    plotting = True        # Boolean for whether a Plot should be output or Not
    verbose = True        # Boolean Statement which outputs additional information during Iteration Runs
    tol = 1e-3             # Tolerance Parameter for Terminating a Run
    low_cost = 1           # Cost for running a Low Fidelity
    high_cost = 30         # Cost for running a High Fidelity

    # Variables
    AoA = np.linspace(0, 10, 11)
    m_c = np.linspace(0.01, 0.09, 9)
    p_c = np.linspace(0.1, 0.9, 9)
    t   = np.linspace(0.02, 0.40, 20)

    # Declaring the State Dictionary. This is where the Results and Running "State" of the Program is Stored.
    # 'low' for Low Fidelity, 'high' for High Fidelity
    for budget, d_threshold, low_bias in product(budget_range, d_threshold_range, low_bias_range):
        state = {
            'low': {
                'n_evaluations': 0,
                'X_OBS': np.empty((0, 4)),
                'Y_OBS': np.empty((0, 1)),
                'GPR': GPR(kernel=kernel, alpha=1e-6, normalize_y=True),
                'mean': np.empty((0, 1)),
                'std': np.empty((0, 1)),
                'best': 0,
            },
            'high': {
                'n_evaluations': 0,
                'X_OBS': np.empty((0, 4)),
                'Y_OBS': np.empty((0, 1)),
                'GPR': GPR(kernel=kernel, alpha=1e-6, normalize_y=True),
                'mean': np.empty((0, 1)),
                'std': np.empty((0, 1)),
                'best': 0,
            },
            'error_model': GPR(kernel=kernel, alpha=1e-6, normalize_y=True),
            'total_cost': 0,            # Total Expense to Acquire the Optimized Result
            'best_result': 0,           # Final, Optimized Result
            'best_x': 0,                # Parameters at which the Best Result was obtained
        }

        # Debug Statement 1 – Parameter Check
        # print(f"AoA: {AoA}")
        # print(f"m_c: {m_c}")
        # print(f"p_c: {p_c}")
        # print(f"t: {t}")

        # Initialise the bigger Design Space as a combination of all Parameters stored in a 4D Array
        A, M, P, T = np.meshgrid(AoA, m_c, p_c, t, indexing='ij')
        sample_space = np.stack([A.ravel(), M.ravel(), P.ravel(), T.ravel()], axis=-1)
        available_space = sample_space          # Initialise Available Space as the Space over which the Program iterates

        # Debug Statement 2 – Design Space Check
        # print(f"Available Space: {sample_space}")

        sample_indices = np.random.choice(available_space.shape[0], n_samples, replace=False)
        X_Training = available_space[sample_indices]

        for x in X_Training:
            x = np.array(x)

            # Calculate the Cl/Cd values for both Fidelities
            y_low = analyze_sample(x, 'Low Fidelity')

            if y_low is None:
                X_Training = setdiff(X_Training, x)
                continue

            y_high = analyze_sample(x, 'High Fidelity')

            if y_high is None:
                X_Training = setdiff(X_Training, x)
                continue

            # Optional Print Statement for Parameters and Corresponding Cl/Cd Output
            # print(f"X: {x}")
            # print(f"\n AOA: {x[0]}, M: {x[1]}, P: {x[2]}, T: {x[3]}")
            # print(f"Y_low: {y_low}, y_high: {y_high}")

            # Append the Parameters and Results to the Corresponding State Dictionaries
            state['low']['X_OBS'] = np.vstack([state['low']['X_OBS'], x])
            state['low']['Y_OBS'] = np.append(state['low']['Y_OBS'], y_low)

            # Debug Statement 3A – Shape and Value Check for Low Fidelity
            # print(f"Low Vals: \n X \t Y \n{state['low']['X_OBS']} \t {state['low']['Y_OBS']}")
            # print(state['low']['X_OBS'].shape, state['low']['Y_OBS'].shape)

            # Append the Parameters and Results to the Corresponding State Dictionaries
            state['high']['X_OBS'] = np.vstack([state['high']['X_OBS'], x])
            state['high']['Y_OBS'] = np.append(state['high']['Y_OBS'], y_high)

            # Debug Statement 3B – Shape and Value Check for High Fidelity
            # print(state['high']['X_OBS'].shape, state['high']['Y_OBS'].shape)
            # print(f"High Vals: \n X \t Y \n{state['high']['X_OBS']} \t  {state['high']['Y_OBS']}")

        # Fit Gaussian Process models
        state['low']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(state['low']['X_OBS'], state['low']['Y_OBS'])
        state['high']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(state['high']['X_OBS'], state['high']['Y_OBS'])

        # Identify the minimum among the observed high-fidelity values
        state['best_result'] = np.max(state['high']['Y_OBS'])
        best_index = np.argmax(state['high']['Y_OBS'])
        state['best_x'] = state['high']['X_OBS'][best_index]

        # Train error model
        Y_Error_Training = state['high']['Y_OBS'] - state['low']['Y_OBS']
        state['error_model'].fit(state['high']['X_OBS'].reshape(-1, 4), Y_Error_Training)

        # Generate Predictions for the Design Space
        l_mean, l_std = state['low']['GPR'].predict(available_space[:, np.newaxis].reshape(-1,4), return_std=True)
        h_mean, h_std = state['high']['GPR'].predict(available_space[:, np.newaxis].reshape(-1,4), return_std=True)
        e_mean, e_std = state['error_model'].predict(available_space.reshape(-1, 4), return_std=True)

        prev_sample = np.inf
        iteration = 1

        while budget > state['total_cost'] and state['best_result'] > tol:

            # deploy functions to generate uncertain samples
            sample, fidelity_run = sample_generator(state['high']['GPR'],
                                                    state['low']['GPR'],
                                                    state['error_model'],
                                                    available_space.reshape(-1, 4),
                                                    prev_sample,
                                                    low_fidelity_bias=low_bias,
                                                    disagreement_threshold=d_threshold,
                                                    verbose=verbose
                                                    )

            x_new = available_space[sample]  # extrapolate value from available space using index

            if verbose:
                print(f'\nIteration No: {iteration}. Low Samples: {state['low']['n_evaluations']}. High Samples: {state['high']['n_evaluations']}, Current Best: {state["best_result"]}. Total Cost: {state["total_cost"]}.')
                print(f"Selected Index: {sample}, X: {x_new}")
                print(f"Fidelity Run: {fidelity_run}")

            if fidelity_run == "Low Fidelity":

                if np.any(np.all(state['low']['X_OBS'] == x_new, axis=1)):
                    if verbose:
                        print("This has already been sampled, shifting to High Fidelity")
                    if state['total_cost'] + high_cost > budget:
                        print("Skipping High Fidelity Run - Not Enough Budget")
                        break
                    else:
                        y_hi_new = analyze_sample(x_new, 'High Fidelity')

                        if y_hi_new is None:
                            available_space = setdiff(available_space, x_new)
                            continue

                        if y_hi_new > state['best_result']:
                            state['best_result'] = y_hi_new
                            state['best_x'] = x_new

                        state['high']['X_OBS'] = np.vstack([state['high']['X_OBS'], x_new])
                        state['high']['Y_OBS'] = np.append(state['high']['Y_OBS'], np.array([[y_hi_new]]))

                        state['high']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                            state['high']['X_OBS'].reshape(-1, 4), state['high']['Y_OBS'].reshape(-1, 1))

                        common_X, Y_ERROR = common_differences(state)
                        state['error_model'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(common_X.reshape(-1, 4),
                                                                                                    Y_ERROR.reshape(-1, 1))
                        iteration += 1
                        state['high']['n_evaluations'] += 1
                        available_space = setdiff(available_space, common_X)
                        continue

                y_low_new = analyze_sample(x_new, 'Low Fidelity')

                if y_low_new is None:
                    available_space = setdiff(available_space, x_new)
                    continue

                y_error_new = state['error_model'].predict(x_new.reshape(-1, 4))

                # The Program will terminate if executing another Run exceeds the Budget
                if state['total_cost'] + low_cost > budget:
                    if verbose:
                        print("Skipping Low Fidelity Run - Not Enough Budget")
                    break

                if y_low_new > state['low']['best']:
                    state['low']['best'] = y_low_new
                    if verbose:
                        print(f'\tNew Best Result: {y_low_new}')

                if verbose:
                    print(f'\tLow Fidelity Result: {y_low_new}')
                state['total_cost'] += low_cost
                state['low']['n_evaluations'] += 1

                # Append to the Dataset
                state['low']['X_OBS'] = np.vstack([state['low']['X_OBS'], x_new])
                state['low']['Y_OBS'] = np.append(state['low']['Y_OBS'], y_low_new)

                # Retrain the GPR
                state['low']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                    state['low']['X_OBS'].reshape(-1, 4), state['low']['Y_OBS'].reshape(-1, 1))

            if fidelity_run == "High Fidelity":

            # Checking whether the New Sample has been tried in Low Fidelity Already. If yes, Run High Fidelity Instead
                if np.any(np.all(state['high']['X_OBS'] == x_new, axis=1)):
                    if verbose:
                        print("This has already been sampled, shifting to Low Fidelity")
                    if state['total_cost'] + low_cost > budget:
                        print("Skipping High Fidelity Run - Not Enough Budget")
                        break
                    else:
                        y_lo_new = analyze_sample(x_new, 'Low Fidelity')

                        if y_lo_new is None:
                            available_space = setdiff(available_space, x_new)
                            continue

                        state['low']['X_OBS'] = np.vstack([state['low']['X_OBS'], x_new])
                        state['low']['Y_OBS'] = np.append(state['low']['Y_OBS'], y_lo_new)
                        state['low']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                            state['low']['X_OBS'].reshape(-1, 4), state['low']['Y_OBS'].reshape(-1, 1))

                        common_X, Y_ERROR = common_differences(state)
                        state['error_model'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(common_X.reshape(-1, 4),
                                                                                                    Y_ERROR.reshape(-1, 1))
                        iteration += 1
                        state['low']['n_evaluations'] += 1
                        available_space = setdiff(available_space, common_X)
                        continue

                # The Program will terminate if executing another Run exceeds the Budget
                if state['total_cost'] + high_cost > budget:
                    if verbose:
                        print("Skipping High Fidelity Run - Not Enough Budget")
                    break

                y_hi_new = analyze_sample(x_new, 'High Fidelity')

                if y_hi_new is None:
                    available_space = setdiff(available_space, x_new)
                    continue
                if verbose:
                    print(f'\tHigh Fidelity Result: {y_hi_new}')

                if y_hi_new > state['best_result']:
                    state['best_result'] = y_hi_new
                    state['best_x'] = x_new
                    state['high']['best'] = y_hi_new
                    if verbose:
                        print(f'\tNew Best Result: {y_hi_new}')
                state['total_cost'] += high_cost
                state['high']['n_evaluations'] += 1

                # Append to the dataset
                state['high']['X_OBS'] = np.vstack([state['high']['X_OBS'], x_new])
                state['high']['Y_OBS'] = np.append(state['high']['Y_OBS'], np.array([[y_hi_new]]))

                # Retrain the GPR
                state['high']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                    state['high']['X_OBS'].reshape(-1, 4), state['high']['Y_OBS'].reshape(-1, 1))

            if fidelity_run == "Both":

                state['low']['n_evaluations'] += 1
                state['high']['n_evaluations'] += 1

                # The Program will terminate if executing another Run exceeds the Budget
                if state['total_cost'] + (high_cost + low_cost) > budget:
                    if verbose:
                        print("Skipping High Fidelity Run - Not Enough Budget")
                    break
                else:
                    y_lo_new, y_hi_new = analyze_sample(x_new, 'Both')
                    if y_hi_new is None or y_lo_new is None:
                        available_space = setdiff(available_space, x_new)
                        continue

                    state['low']['X_OBS'] = np.vstack([state['low']['X_OBS'], x_new])
                    state['low']['Y_OBS'] = np.append(state['low']['Y_OBS'], y_lo_new)
                    state['high']['X_OBS'] = np.vstack([state['high']['X_OBS'], x_new])
                    state['high']['Y_OBS'] = np.append(state['high']['Y_OBS'], y_hi_new)

                    state['low']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                        state['low']['X_OBS'].reshape(-1, 4),state['low']['Y_OBS'].reshape(-1, 1))
                    state['high']['GPR'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(
                        state['high']['X_OBS'].reshape(-1, 4), state['high']['Y_OBS'].reshape(-1, 1))

                    state['total_cost'] += (high_cost + low_cost)

            # compute l_mean and h_mean using the new Design Space
            l_mean, l_std = state['low']['GPR'].predict(available_space.reshape(-1, 4), return_std=True)
            h_mean, h_std = state['high']['GPR'].predict(available_space.reshape(-1, 4), return_std=True)

            # Compute the Error between L/D outputs where both Fidelities have been run and then Retrain the GPR
            common_X, Y_ERROR = common_differences(state)
            state['error_model'] = GPR(kernel=kernel, alpha=1e-6, normalize_y=True).fit(common_X.reshape(-1, 4),
                                                                                        Y_ERROR.reshape(-1, 1))
            e_mean, e_std = state['error_model'].predict(available_space.reshape(-1, 4), return_std=True)

            # Remove Common Samples from Available space
            available_space = setdiff(available_space, common_X)

            # Increment Iteration
            iteration += 1

        print(f"Cl/Cd Value: {state['best_result']} with Airfoil = {sample_to_code(state['best_x'])}, Budget Used: {state['total_cost']}, L_Bias: {low_bias}, D_Threshold: {d_threshold}")

        file_path = 'results.txt'
        text_to_append = f"\n Value: {state['best_result']} at X = {state['best_x']}, Budget Used: {state['total_cost']}, L_Bias: {low_bias}, D_Threshold: {d_threshold}"

        with open(file_path, 'a') as file:
            file.write(text_to_append)

        # plot_AoA = AoA
        # plot_m_c = m_c
        # plot_p_c = p_c
        # plot_t = t

        # Debug Statements
        # print(f'\n Common Samples: \n {common_X}')
        # print(f'\n Y: {Y_ERROR}')

        # Plotting of the Final Regression
        plt.figure(figsize=(10, 6))

        # Plot the low-fidelity surrogate, high-fidelity surrogate, and error model against AoA
        plt.title(f'Disagreement Threshold: {d_threshold:.4e}, Low Bias: {low_bias}, Budget: {budget}, Total Iterations: {iteration}', fontsize=10)
        plt.plot(AoA, l_mean[:len(AoA)], label='Low-Fidelity Surrogate', color='blue', linestyle='--')
        plt.plot(AoA, h_mean[:len(AoA)], label='High-Fidelity Surrogate', color='red')
        plt.plot(AoA, e_mean[:len(AoA)], label='Error Model', color='purple', linestyle=':')

        # Confidence interval(s)
        plt.fill_between(AoA, h_mean[:len(AoA)] - 2 * h_std[:len(AoA)], h_mean[:len(AoA)] + 2 * h_std[:len(AoA)],
                         color='red', alpha=0.2, label='High-Fidelity 95% CI')

        # Plot observed samples
        plt.plot(state['low']['X_OBS'], state['low']['Y_OBS'], 'o', label='Low-Fidelity Samples',
                 color='blue', markersize=6)
        plt.plot(state['high']['X_OBS'], state['high']['Y_OBS'], '^', label='High-Fidelity Samples',
                 color='black', markersize=6)
        #
        # Axis labels and grid
        plt.xlabel('Angle of Attack (AoA)', fontsize=12)
        plt.ylabel('Function Value (Y)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.5)

        # Best Result Inset Box
        best_text = f'Best Result:\nX = {sample_to_code(state["best_x"])}\nL/D = {state["best_result"]}\nAOA: {state['best_x'][0]}'
        plt.gca().text(1.02, 0.95, best_text,
                       transform=plt.gca().transAxes,
                       fontsize=10,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))

        # Fidelity Counts
        lf_count = state['low']['n_evaluations']
        hf_count = state['high']['n_evaluations']
        eval_text = f'Evaluations:\nLow Fidelity = {lf_count}\nHigh Fidelity = {hf_count}'
        plt.gca().text(1.02, 0.72, eval_text,
                       transform=plt.gca().transAxes,
                       fontsize=10,
                       verticalalignment='top',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))

        # Legend
        plt.legend(loc='best', bbox_to_anchor=(1, 0.5), fontsize=10)

        plt.tight_layout(rect=[0, 0, 0.85, 1])

        # plt.savefig(f"L{low_bias}D{d_threshold}B{budget}A{sample_to_code(state['best_x'])}.png", dpi=600, bbox_inches='tight')
        plt.show()