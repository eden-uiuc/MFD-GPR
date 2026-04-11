from NACA_Analysis import wing_setup
import numpy as np
from NACA_Analysis import airfoil_analysis, lifting_line_analysis

def common_differences(state):
    """
    Collects the Low and High Fidelity State Dictionaries, computes elements common to both states and computes the
    error between them. This Data is then used to train the Error Regression Model.

    :param state: Dictionary of state
    :return: An Array of Common Elements between the two States High and Low and the Error between the two States
    """
    X_low = state['low']['X_OBS']
    y_low = state['low']['Y_OBS']
    X_high = state['high']['X_OBS']
    y_high = state['high']['Y_OBS']

    # Convert to tuples for fast matching
    set_high = {tuple(x): i for i, x in enumerate(X_high)}
    set_low = {tuple(x): i for i, x in enumerate(X_low)}

    common_keys = set(set_high.keys()) & set(set_low.keys())

    common_X = []
    y_error = []

    for key in common_keys:
        idx_high = set_high[key]
        idx_low = set_low[key]
        err = y_high[idx_high] - y_low[idx_low]
        common_X.append(np.array(key))
        y_error.append(err)

    return np.array(common_X), np.array(y_error)

def show_common_differences(state):
    x_high = np.array(state['high']['X_OBS']).flatten()
    x_low = np.array(state['low']['X_OBS']).flatten()

    y_high = state['high']['Y_OBS'].flatten()
    y_low = state['low']['Y_OBS'].flatten()

    common_X = np.intersect1d(x_high, x_low)
    # print(f"Common Values: {len(common_X)}")

    difference = []
    print("Index High \t \t High \t \t Index Low \t \t Low \t \t Difference \t \t \n")
    for x in common_X:
        idx_high = np.where(x_high == x)[0][0]
        idx_low = np.where(x_low == x)[0][0]
        y_diff = y_high[idx_high] - y_low[idx_low]
        difference.append(y_diff)
        print(
            f"{idx_high} \t \t {np.round(y_high[idx_high], 4)} \t \t {idx_low} \t \t {np.round(y_low[idx_low], 4)} \t \t {np.round(y_diff, 4)} \n")
    return common_X, np.array(difference)

def sample_to_code(sample: np.ndarray) -> str:
    """
    Collects a 4D array containing AoA, Max Camber, Position of Max Camber, Thickness and then converts it to a string
    of 4-digit NACA Airfoil.

    :param sample: an array input containing the AoA, Maximum Camber, Position of Maximum Camber, Thickness of the Airfoil
    :return: A 4-Digit NACA Airfoil Code corresponding to the sample
    """
    m = int(sample[1] * 100)   # max camber
    p = int(sample[2] * 10)    # position of camber
    t = int(sample[3] * 100)   # thickness

    code = f"{m:01d}{p:01d}{t:02d}"  # always 4 digits
    # print(f"\n m: {m}, p: {p}, t: {t}, code: {code}")
    return code

def setdiff(a, b):
    """
    Collects 2 different arrays, checks for common elements present in both arrays, and returns the first declared
    array without the elements of the 2nd one. Essentially is a make-shift sample deleting function.
    :param a: Set A
    :param b: Set B
    :return: Set A without the elements in Set B
    """

    if np.isscalar(a):
        a = np.array(a)

    if np.isscalar(b):
        b = np.array(b)

    s = np.maximum(a.max(0) + 1, b.max(0) + 1)
    return a[~np.isin(a.dot(s), b.dot(s))]

def analyze_sample(sample: np.ndarray, fidelity_run: str) -> np.ndarray:
    """
    Collects the uncertain sample from the Main Program and then converts the X params into a 4-Digit NACA Airfoil Code.
    Then, computes the L/D using either 2D or 3D LLT and returns the result.

    :param sample: The sample to analyze as obtained from Sample Generator
    :param fidelity_run: The fidelity the sample will be run at, High or Low
    :return: L/D from the corresponding Fidelity
    """
    wing = wing_setup(sample_to_code(sample))

    foil_clcd = None
    wing_clcd = None

    if fidelity_run == 'Low Fidelity':
        try:
            foil_results = airfoil_analysis(wing.airfoil, np.atleast_2d(np.deg2rad(sample[0])), np.atleast_2d(1e6))
            # print(f"Calculated Lift for 2D: {foil_results['cl_invisc']}")
            # print(f"Calculated Drag for 2D: {foil_results['cd_visc']}")
            # print(f"Calculated Cl/Cd for 2D: {foil_results['cl_invisc'] / foil_results['cd_visc']}")
            foil_clcd = foil_results['cl_invisc'] / foil_results['cd_visc']

            if foil_clcd > 400:
                print("LF Output > 400")
                return None

            return foil_clcd

        except Exception as e:

            print(f"Sample {sample} caused an error: {e}")
        return None

    elif fidelity_run == 'High Fidelity':
        try:
            wing_results = lifting_line_analysis(wing, np.deg2rad(sample[0]), 1e6)
            wing_clcd = wing_results[0]
            return wing_clcd
        except Exception as e:
            print(f"Sample {sample} caused an error: {e}")
        return None

    elif fidelity_run == 'Both':
        try:
            foil_results = airfoil_analysis(wing.airfoil, np.atleast_2d(np.deg2rad(sample[0])), np.atleast_2d(1e6))
            foil_clcd = foil_results['cl_invisc'] / foil_results['cd_visc']
            wing_results = lifting_line_analysis(wing, np.deg2rad(sample[0]), 1e6)
            wing_clcd = wing_results[0]
            return foil_clcd, wing_clcd
        except Exception as e:
            print(f"Sample {sample} caused an error: {e}")
        return None, None

def update_dict(dict, param, LD):
    """
    Updates an array of declared parameter values with L/D Values obtained from analyzing in HF or LF.
    If an array for a parameter doesn't exist, it will be created.

    :param dict: Dictionary of AOA values
    :param param: Parameter being updated
    :param LD: Lift/Drag for a particular AOA
    :return: Array with AoA values and corresponding Lift/Drag values
    """
    if param in dict:
        dict[param].append(LD)
    else:
        dict[param] = [LD]


def arr4gpr(d):

    """
    Converts a dict of Parameters: [list of L/D arrays] into two numpy arrays:
    :param X: Parameter values of shape (n_samples, 1)
    :param y: corresponding averaged L/D values of shape (n_samples,)

    Skips Parameters with empty lists.
    """

    X = []
    y = []
    for param, ld_list in d.items():
        if ld_list:
            ld_values = [arr.item() for arr in ld_list]
            avg_ld = np.mean(ld_values)
            X.append([param])
            y.append(avg_ld)

    return np.array(X).reshape(-1, 1), np.array(y).reshape(-1, 1)

# def density_sampling(model, x_unlabelled, k=5):
#
#     x = model.predict(x_unlabelled)
#     x = np.atleast_2d(x).reshape(-1, 1)
#     uncertainty = 1 - np.max(x, axis=1)  # Compute uncertainty
#
#     # fit NearestNeighbors model
#     neighbors = NearestNeighbors(n_neighbors=k).fit(x)
#
#     # density estimation
#     distances, _ = neighbors.kneighbors(x_unlabelled.reshape(-1, 1))
#     densities = 1 / distances
#     score = uncertainty * densities.mean(axis=1)
#
#     # get index of the most uncertain sample
#     best_index = np.argmax(score)
#     return best_index