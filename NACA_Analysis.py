from RCAIDE.Library.Methods.Aerodynamics.Airfoil_Panel_Method import airfoil_analysis

import numpy as np

from pprint import pprint
from dataclasses import dataclass, field



@dataclass
class Spans:
    projected: float = 0.0


@dataclass
class Areas:
    reference: float = 0.0


@dataclass
class Chords:
    mean_aerodynamic: float = 0.0
    root: float = 0.0
    tip: float = 0.0


@dataclass
class Twists:
    root: float = 0.0
    tip: float = 0.0


@dataclass
class Sweeps:
    quarter_chord: float = 0.0


@dataclass
class Airfoil:

    max_thickness: float            = 0.0
    thickness_to_chord: float       = 0.0

    x_coordinates: np.array         = field(default_factory=lambda : np.zeros(0))
    y_coordinates: np.array         = field(default_factory=lambda : np.zeros(0))

    x_upper_surface: np.array       = field(default_factory=lambda : np.zeros(0))
    x_lower_surface: np.array       = field(default_factory=lambda : np.zeros(0))
    x_camber: np.array              = field(default_factory=lambda : np.zeros(0))

    y_upper_surface: np.array       = field(default_factory=lambda : np.zeros(0))
    y_lower_surface: np.array       = field(default_factory=lambda : np.zeros(0))
    y_camber: np.array              = field(default_factory=lambda : np.zeros(0))


def compute_NACA_4_series(
    airfoil_code: str = '2412',
    npoints: int = 100
):
    foil = Airfoil()

    half_npoints = npoints / 2  # number of points per side
    edge_res = 1.5

    airfoil_digits = [float(x) for x in airfoil_code]
    m           = airfoil_digits[0] / 100  # maximum camber as a fraction of chord
    p           = airfoil_digits[1] / 10  # maximum camber location as a fraction of chord
    t           = airfoil_digits[2] / 10 + airfoil_digits[3] / 100  # maximum thickness as a fraction of chord

    x_us = np.linspace(0, 1, int(np.ceil(half_npoints)) + (npoints % 2 == 0))
    x_ls = np.linspace(0, 1, int(np.ceil(half_npoints)))

    x_us = 1 - (edge_res + 1) * x_us * (1 - x_us) ** edge_res - (1 - x_us) ** (edge_res + 1)  # bunched points, x, 0 to 1
    x_ls = 1 - (edge_res + 1) * x_ls * (1 - x_ls) ** edge_res - (1 - x_ls) ** (edge_res + 1)  # bunched points, x, 0 to 1

    # normalized thickness, gap at trailing edge
    t_us = .2969 * np.sqrt(x_us) - 0.126 * x_us - 0.3516 * (x_us ** 2) + 0.2843 * (x_us ** 3) - 0.1015 * (x_us ** 4)
    t_ls = .2969 * np.sqrt(x_ls) - 0.126 * x_ls - 0.3516 * (x_ls ** 2) + 0.2843 * (x_ls ** 3) - 0.1015 * (x_ls ** 4)
    t_us = t_us * t / .2
    t_ls = t_ls * t / .2

    x_cl = np.linspace(0, 1, int(np.ceil(half_npoints)))
    y_cl = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x_cl - x_cl ** 2)

    c_us = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x_us - x_us ** 2)
    c_ls = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x_ls - x_ls ** 2)

    if m == 0.00 and p == 0.00:
        pass
    else:
        I_us = np.where(x_us < p)[0]
        I_ls = np.where(x_ls < p)[0]
        I_c  = np.where(x_cl < p)[0]

        y_cl[I_c]   = m / p ** 2 * (2 * p * x_cl[I_c]  - x_cl[I_c] ** 2)
        c_us[I_us]  = m / p ** 2 * (2 * p * x_us[I_us]  - x_us[I_us] ** 2)
        c_ls[I_ls]  = m / p ** 2 * (2 * p * x_ls[I_ls]  - x_ls[I_ls] ** 2)

    x_up_surf = x_us[1:]
    x_lo_surf = np.flip(x_ls)
    y_up_surf = (c_us + t_us)[1:]
    y_lo_surf = np.flip(c_ls - t_ls)

    # concatenate upper and lower surfaces
    x_data = np.hstack((x_lo_surf, x_up_surf))
    y_data = np.hstack((y_lo_surf, y_up_surf))

    max_c = max(x_data) - min(x_data)
    t_c = t / max_c

    foil.max_thickness = t
    foil.thickness_to_chord = t_c

    foil.x_coordinates = x_data
    foil.y_coordinates = y_data

    foil.x_upper_surface = x_us
    foil.x_lower_surface = x_ls
    foil.x_camber = x_cl

    foil.y_upper_surface = np.append(0, y_up_surf)
    foil.y_lower_surface = y_lo_surf[::-1]
    foil.y_camber = y_cl

    return foil


@dataclass
class Wing:

    spans: Spans    = field(default_factory=Spans)
    areas: Areas    = field(default_factory=Areas)
    chords: Chords  = field(default_factory=Chords)
    twists: Twists  = field(default_factory=Twists)
    sweeps: Sweeps  = field(default_factory=Sweeps)

    aspect_ratio: float             = 0.0
    taper: float                    = 0.0
    dihedral: float                 = 0.0
    dynamic_pressure_ratio: float   = 0.0

    airfoil:  Airfoil               = field(default_factory=compute_NACA_4_series)


def wing_setup(airfoil_code: str, npoints: int = 100):

    wing = Wing()
    wing.tag = 'main_wing'

    wing.sweeps.quarter_chord       = np.deg2rad(26.7)
    wing.taper                      = 0.56
    wing.span_efficiency            = 0.9
    wing.dihedral                   = 0.0
    wing.aspect_ratio               = 3.8

    wing.spans.projected            = 1.1963

    wing.chords.root                = .8059
    wing.chords.tip                 = wing.chords.root * wing.taper
    wing.chords.mean_aerodynamic    = 0.64607

    wing.areas.reference            = (2. * wing.spans.projected) ** 2. / wing.aspect_ratio

    wing.twists.root                = np.deg2rad(3.5) # NON-STANDARD DIMENSION
    wing.twists.tip                 = 0.0

    wing.percent_span_location  = 0.
    wing.vertical               = False
    wing.symmetric              = False

    wing.dynamic_pressure_ratio = 1.0

    wing.airfoil = compute_NACA_4_series(airfoil_code, npoints)

    return wing


def lifting_line_analysis(
    wing:                               Wing    = None,
    angle_of_attack:                    float   = 0.0,
    Re_L:                               float   = 0.0
):

    r = 10  # Number of analysis stations

    b = wing.spans.projected
    AR = wing.aspect_ratio
    MAC = wing.chords.mean_aerodynamic
    taper = wing.taper
    tip_twist = wing.twists.tip
    root_twist = wing.twists.root
    root_chord = wing.chords.root

    # Set input dimensions
    alpha   = np.atleast_2d(angle_of_attack)

    repeats = np.size(alpha)

    # Start doing calculations
    N = r - 1  # number of spanwise divisions
    n = np.linspace(1, N, N)  # vectorize
    thetan = n * np.pi / r  # angular stations
    yn = -b * np.cos(thetan) / 2.  # y locations based on the angular spacing
    etan = np.abs(2. * yn / b)  # normalized coordinates
    etam = np.pi * np.sin(thetan) / (2 * r)  # Useful mulitplier

    # Project the spanwise y locations into the chords

    c = root_chord + root_chord * (taper - 1.) * etan
    ageo = (tip_twist-root_twist) * etan + root_twist

    aero = airfoil_analysis(wing.airfoil, alpha + ageo, np.atleast_2d(Re_L * np.ones_like(ageo)))
    cl = aero.cl_invisc
    cd = aero.cd_visc

    cl_p = airfoil_analysis(wing.airfoil, alpha + ageo + 1e-4, np.atleast_2d(Re_L * np.ones_like(ageo))).cl_invisc
    cl_m = airfoil_analysis(wing.airfoil, alpha + ageo - 1e-4, np.atleast_2d(Re_L * np.ones_like(ageo))).cl_invisc
    cla = (cl_p - cl_m) / (2e-4)

    k = c * cla / (4. * b)  # Grouped term

    n_trans = np.atleast_2d(n).T

    # Right hand side matrix
    RHS = (np.sin(n_trans * thetan) * (np.sin(thetan) + n_trans * k))

    # Expand out for all the angles of attack
    RHS2 = np.tile(RHS.T, (repeats, 1, 1))

    # Left hand side vector
    LHS = k * np.sin(thetan) * (alpha + ageo)

    # The Fourier Coefficients
    A = np.linalg.solve(RHS2, LHS)

    # # The 3-D Coefficient of lift
    CL = A[:, 0] * np.pi * AR

    # Find the sectional coefficients of lift
    Cl = b * np.cumsum(4 * A * np.sin(n * thetan), axis=1) / c

    # induced alpha
    alpha_i = np.cumsum(n * A * np.sin(n * A) / np.sin(thetan), axis=1)

    # Sectional vortex drag
    Cdv = Cl * alpha_i

    # Total vortex drag
    CDv = np.sum(Cdv * AR * etam, axis=1)

    # Find the profile drag
    CDp = np.sum(cd * c * etam) / MAC

    CD = CDv + CDp

    return CL/CD, cl/cd, CL, CD, cl, cd


if __name__ == '__main__':
    wng = wing_setup('9605')
    Re = 1e6
    wng_results = lifting_line_analysis(wng, angle_of_attack=np.deg2rad(5.0), Re_L=Re)
    foil_results = airfoil_analysis(wng.airfoil, np.atleast_2d(np.deg2rad(5.0)), np.atleast_2d(Re))
    print(wng_results, foil_results)
