import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams


def naca4_airfoil(code, n_points=200):
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0

    x = (1 - np.cos(np.linspace(0, np.pi, n_points))) / 2  # Cosine spacing
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x -
                  0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)

    # Initialize camber line
    if m == 0 or p == 0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        yc = np.where(
            x < p,
            m / p**2 * (2 * p * x - x**2),
            m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2)
        )

        dyc_dx = np.where(
            x < p,
            2 * m / p**2 * (p - x),
            2 * m / (1 - p)**2 * (p - x)
        )

    theta = np.arctan(dyc_dx)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Force TE & LE closure
    xu[-1], yu[-1] = x[-1], yc[-1]
    xl[-1], yl[-1] = x[-1], yc[-1]
    xu[0], yu[0] = x[0], yc[0]
    xl[0], yl[0] = x[0], yc[0]

    return xu, yu, xl, yl


def plot_airfoil_subplot(ax, xu, yu, xl, yl, code):
    rcParams['font.family'] = 'Georgia'
    ax.plot(xu, yu, 'k-', lw=1.8)
    ax.plot(xl, yl, 'k-', lw=1.8)
    ax.fill(np.concatenate([xu, xl[::-1]]),
            np.concatenate([yu, yl[::-1]]),
            color='steelblue', alpha=0.8)

    ax.set_title(f'CODE {code}', fontsize=13, weight='bold')
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.2, 0.2)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([-0.2, 0.0, 0.2])
    ax.tick_params(labelsize=10)

    x_all = np.concatenate([xu, xl])
    y_all = np.concatenate([yu, yl])

    x_margin = 0.07 * (x_all.max() - x_all.min())
    y_margin = 0.1 * (y_all.max() - y_all.min())

    ax.set_xlim(x_all.min() - x_margin, x_all.max() + x_margin)
    ax.set_ylim(y_all.min() - y_margin, y_all.max() + y_margin)


def plot_airfoil_collage(naca_codes):
    fig, axs = plt.subplots(2, 2, figsize=(12, 6))
    axs = axs.flatten()

    for ax, code in zip(axs, naca_codes):
        xu, yu, xl, yl = naca4_airfoil(code)
        plot_airfoil_subplot(ax, xu, yu, xl, yl, code)

    plt.suptitle('Disagreement Sampling Generated Airfoil Collage', fontsize=18, weight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("naca_airfoil_collage.png", dpi=300)
    plt.show()

import csv

def export_airfoil_to_csv(code, filename=None):
    xu, yu, xl, yl = naca4_airfoil(code)

    # Combine upper and lower surfaces: upper surface in reverse (from trailing to leading), then lower
    x_coords = np.concatenate([xu[::-1], xl[1:]])  # Avoid duplicating the leading edge point
    y_coords = np.concatenate([yu[::-1], yl[1:]])

    if filename is None:
        filename = f"NACA_{code}_coordinates.csv"

    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['x', 'y'])
        for x_val, y_val in zip(x_coords, y_coords):
            writer.writerow([x_val, y_val])

    print(f"Coordinates exported to {filename}")


if __name__ == "__main__":
    codes = ["8913", "9905", "9940", "1827"]  # Replace with your own list
    plot_airfoil_collage(codes)
    export_airfoil_to_csv("8913")
