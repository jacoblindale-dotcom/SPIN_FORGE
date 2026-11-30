############################ RogueSpin Solids Python ORCA Extension ############################ 

# Base input
from joblib import Parallel, delayed
import numpy as np
import scipy as sp
from math import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15}) #Changes text size
from joblib import Parallel, delayed
import time
from numba import jit
from IPython.display import clear_output, display
import random
import re
from scipy.spatial.transform import Rotation as R
from itertools import combinations
from typing import List


# Handy gyromagnetic ratios and constants
gamma_H=42.57747892
gamma_N=-4.316
gamma_C=10.7084
hPlanck=6.62607015*(10**-34)

def writeNote(filename, text):
    with open(filename, 'a') as file:  # Open in append mode
        file.write(text + '\n')  # Add a newline after the text

def orca_csa(filename, select_nuclei):
    
    index_map = {val: i+1 for i, val in enumerate(select_nuclei)}
    reference_map = {'H': 31.898, 'C': 183.701, 'N': 130}
    
    with open(filename, 'r') as f:
        lines = f.readlines()

    data = []
    prog = 0
    i = 0
    while i < len(lines):
        if re.match(r"\s*-+\s*", lines[i]) and re.match(r"\s*Nucleus\s+\d+", lines[i+1]):
            nucleus_line = lines[i+1]
            nucleus = nucleus_line.strip().split()[1].strip(':')
            nucleus_type = nucleus[len(str(prog)):]
            nucleus = eval(nucleus[:len(str(prog))])+1

            prog += 1
            
            i += 2

            # Search for Diagonalized sT*s matrix
            while i < len(lines) and not lines[i].strip().startswith("Diagonalized sT*s matrix"):
                i += 1

            # Search for "Total" row after that
            total_line = None
            while i < len(lines):
                if lines[i].strip().startswith("Total"):
                    total_line = lines[i]
                    break
                i += 1

            if not total_line:
                print(f"Warning: No Total shielding tensor found for nucleus {nucleus}")
                continue

            total_row = total_line.split()
            try:
                sigma_xx, sigma_yy, sigma_zz = map(float, total_row[1:4])
            except ValueError:
                print(f"Warning: Couldn't parse tensor values for nucleus {nucleus}")
                continue

            # Search for Orientation block
            while i < len(lines) and not lines[i].strip().startswith("Orientation"):
                i += 1
            i += 1

            R_matrix = []
            for _ in range(3):
                if i >= len(lines):
                    break
                parts = lines[i].split()
                if len(parts) < 4:
                    break
                R_matrix.append(list(map(float, parts[1:])))
                i += 1

            if len(R_matrix) != 3:
                print(f"Warning: Incomplete orientation matrix for nucleus {nucleus}")
                continue

            R_matrix = np.array(R_matrix).T

            if np.linalg.det(R_matrix) < 0:
                R_matrix[:, 2] *= -1

            # Convert to Euler angles
            rot = R.from_matrix(R_matrix)
            euler_deg = rot.as_euler('zyz', degrees=True)

            

            data.append({
                "nucleus": nucleus,
                "nucleus_type": nucleus_type,
                "shielding_tensor": np.array([sigma_xx, sigma_yy, sigma_zz]),
                "shielding_isotropic": 0.0,
                "shielding_anisotropic": 0.0,
                "shielding_asymmetry": 0.0,
                "shielding_orientation": tuple(euler_deg)
            })

        else:
            i += 1

    output = []

    for n in range(len(select_nuclei)):

        element = data[select_nuclei[n]-1]
        element['nucleus'] = index_map[element['nucleus']]
        sigma = element['shielding_tensor']
        sigma = reference_map[element['nucleus_type']] - sigma
        
        sigma_iso = np.mean(sigma)
        arr = np.array([np.abs(sigma - sigma_iso), np.array(sigma)]).T
        sigma_yy, sigma_xx, sigma_zz = arr[arr[:, 0].argsort()].T[1]

        aniso = sigma_zz - sigma_iso
        asym = (sigma_yy - sigma_xx)/aniso

        element['shielding_isotropic'] = sigma_iso
        element['shielding_anisotropic'] = aniso
        element['shielding_asymmetry'] = asym

        output.append(element)

    return output

GYRO = {
    "H": 42.57747892,
    "C": 10.7084,
    "N": -4.316,
    "O": -5.722
    # Add more as needed
}

def read_xyz(filename):
    atoms = []

    with open(filename, "r") as f:
        lines = f.readlines()

    # Skip atom count and comment line
    for line in lines[2:]:
        parts = line.split()

        if len(parts) < 4:
            continue

        symbol = parts[0]
        coords = np.array(
            [float(parts[1]), float(parts[2]), float(parts[3])],
            dtype=float
        )

        atoms.append((symbol, coords))

    return atoms

def calc_dipolar_coupling_with_orientation(atom1, pos1, atom2, pos2):
    gamma1 = GYRO.get(atom1)
    gamma2 = GYRO.get(atom2)
    if gamma1 is None or gamma2 is None:
        raise ValueError(f"Missing gyromagnetic ratio for {atom1} or {atom2}")

    r_vec = pos2 - pos1
    r = np.linalg.norm(r_vec)

    # Normalize the vector
    r_hat = r_vec / r

    # Calculate Euler angles for internuclear vector (as z-axis of tensor)
    # ZYZ convention, intrinsic: alpha = 0
    beta = np.arccos(r_hat[2])  # angle with z-axis
    gamma = np.arctan2(r_hat[1], r_hat[0])  # azimuthal angle in xy-plane
    alpha = 0.0

    # Convert to degrees
    euler_angles_deg = (
        np.degrees(alpha),
        np.degrees(beta),
        np.degrees(gamma),
    )

    # Dipolar coupling (you can adjust prefactor as needed)
    D_kHz = -(gamma1*10**6)*(gamma2*10**6)*(hPlanck)/(((r/(10**10))**3)*(10**7)) # in Hz

    return D_kHz, r, euler_angles_deg


def orca_dipolar(xyz_file: str, selected_indices: List[int]):
    atoms = read_xyz(xyz_file)
    index_map = {val: i+1 for i, val in enumerate(selected_indices)}
    selected_indices = [i - 1 for i in selected_indices]  # convert to 0-based indexing

    results = []
    for i, j in combinations(selected_indices, 2):
        atom1, pos1 = atoms[i]
        atom2, pos2 = atoms[j]
        try:
            D_kHz, r, euler_angles = calc_dipolar_coupling_with_orientation(atom1, pos1, atom2, pos2)
            results.append({
                "pair": [index_map[i+1], index_map[j+1]],
                "atoms": (atom1, atom2),
                "distance_A": r,
                "D_Hz": D_kHz,
                "eulers": euler_angles
            })
        except ValueError as e:
            print(f"Skipping pair {i+1}-{j+1}: {e}")
    
    return results

def orca2input(csa_file, dd_file, nuclei, name):

    selected = nuclei
    results_csa = orca_csa(csa_file, selected)
    results_dd = orca_dipolar(dd_file, selected)

    for n in range(len(results_csa)):
        line = f"{results_csa[n]['nucleus']} {results_csa[n]['shielding_isotropic']:.2f} {results_csa[n]['shielding_anisotropic']:.2f} {results_csa[n]['shielding_asymmetry']:.2f} {results_csa[n]['shielding_orientation'][0]:.2f} {results_csa[n]['shielding_orientation'][1]:.2f} {results_csa[n]['shielding_orientation'][2]:.2f}"
        writeNote(name+"_csa.txt", line)

    for n in range(len(results_dd)):
        line = f"{results_dd[n]['pair'][0]} {results_dd[n]['pair'][1]} {results_dd[n]['D_Hz']:.2f} {results_dd[n]['eulers'][0]:.2f} {results_dd[n]['eulers'][1]:.2f} {results_dd[n]['eulers'][2]:.2f}"
        writeNote(name+"_dd.txt", line)

    pass

def orca_dipolar_with_field(xyz_file: str, selected_indices: List[int], M: int):
    """
    Calculate dipolar couplings separated into system and field interactions.
    
    Args:
        xyz_file: Path to xyz file
        selected_indices: List of atom indices to couple (must be <= M)
        M: Number of system atoms (first M atoms). Atoms M+1 onward are the proton field.
    
    Returns:
        Tuple of (system_couplings, field_couplings)
    """
    atoms, pos = read_xyz(xyz_file)
    total_atoms = len(atoms)
    
    # Validate selected_indices are within system
    assert all(idx <= M for idx in selected_indices), "selected_indices must all be <= M"
    
    # Create index map for selected atoms
    index_map = {val: i+1 for i, val in enumerate(selected_indices)}
    selected_indices_0based = [i - 1 for i in selected_indices]
    
    system_results = []
    field_results = []
    
    # System couplings: between selected atoms only
    for i, j in combinations(selected_indices_0based, 2):
        atom1, pos1 = atoms[i], pos[i]
        atom2, pos2 = atoms[j], pos[j]
        try:
            D_kHz, r, euler_angles = calc_dipolar_coupling_with_orientation(atom1, pos1, atom2, pos2)
            system_results.append({
                "pair": [index_map[i+1], index_map[j+1]],
                "atoms": (atom1, atom2),
                "distance_A": r,
                "D_Hz": D_kHz,
                "eulers": euler_angles
            })
        except ValueError as e:
            print(f"Skipping pair {i+1}-{j+1}: {e}")
    
    # Field couplings: between selected atoms and proton field (M+1 onward)
    for i in selected_indices_0based:
        atom_sys, pos_sys = atoms[i], pos[i]
        for j in range(M, total_atoms):  # Loop through proton field atoms
            atom_field, pos_field = atoms[j], pos[j]
            try:
                D_kHz, r, euler_angles = calc_dipolar_coupling_with_orientation(atom_sys, pos_sys, atom_field, pos_field)
                field_results.append({
                    "sys_idx": index_map[i+1],
                    "field_idx": j - M + 1,  # Relative index in proton field (1-based)
                    "sys_atom": atom_sys,
                    "field_atom": atom_field,
                    "distance_A": r,
                    "D_Hz": D_kHz,
                    "eulers": euler_angles
                })
            except ValueError as e:
                print(f"Skipping pair {i+1}-{j+1}: {e}")
    
    field_results.sort(key=lambda x: (x['field_idx'], x['sys_idx']))

    return system_results, field_results


def orca2input_with_field(csa_file, dd_file, nuclei, M, name):
    """Modified version that handles both system and field couplings."""
    
    selected = nuclei
    results_csa = orca_csa(csa_file, selected)
    system_dd, field_dd = orca_dipolar_with_field(dd_file, selected, M)
    
    # CSA output (unchanged)
    for n in range(len(results_csa)):
        line = f"{results_csa[n]['nucleus']} {results_csa[n]['shielding_isotropic']:.2f} {results_csa[n]['shielding_anisotropic']:.2f} {results_csa[n]['shielding_asymmetry']:.2f} {results_csa[n]['shielding_orientation'][0]:.2f} {results_csa[n]['shielding_orientation'][1]:.2f} {results_csa[n]['shielding_orientation'][2]:.2f}"
        writeNote(name+"_csa.txt", line)
    
    # System dipolar couplings
    for n in range(len(system_dd)):
        line = f"{system_dd[n]['pair'][0]} {system_dd[n]['pair'][1]} {system_dd[n]['D_Hz']:.2f} {system_dd[n]['eulers'][0]:.2f} {system_dd[n]['eulers'][1]:.2f} {system_dd[n]['eulers'][2]:.2f}"
        writeNote(name+"_dd.txt", line)
    
    # Field dipolar couplings (NEW FILE)
    for n in range(len(field_dd)):
        line = f"{field_dd[n]['sys_idx']} {field_dd[n]['field_idx']} {field_dd[n]['D_Hz']:.2f} {field_dd[n]['eulers'][0]:.2f} {field_dd[n]['eulers'][1]:.2f} {field_dd[n]['eulers'][2]:.2f}"
        writeNote(name+"_dd_field.txt", line)

# ============================================================
# XYZ utilities
# ============================================================

def read_xyz_pf(filename):
    with open(filename) as f:
        lines = f.readlines()

    n = int(lines[0])
    symbols, coords = [], []

    for line in lines[2:2 + n]:
        s, x, y, z = line.split()
        symbols.append(s)
        coords.append([float(x), float(y), float(z)])

    return symbols, np.array(coords, dtype=float)


def write_xyz(filename, symbols, coords, comment=""):
    with open(filename, "w") as f:
        f.write(f"{len(coords)}\n")
        f.write(comment + "\n")
        for s, c in zip(symbols, coords):
            f.write(f"{s:2s} {c[0]:12.6f} {c[1]:12.6f} {c[2]:12.6f}\n")


# ============================================================
# Box construction
# ============================================================

def bounding_box(coords, padding):
    padding = np.asarray(padding, dtype=float)
    if padding.size == 1:
        padding = np.repeat(padding, 3)

    lo = coords.min(axis=0) - padding
    hi = coords.max(axis=0) + padding
    return lo, hi


# ============================================================
# Distance-aware initialization
# ============================================================

def random_points_in_box_min_dist(
    M,
    lo,
    hi,
    min_dist=2.5,
    fixed=None,
    max_tries=100,
):
    coords = []

    for i in range(M):
        placed = False

        for _ in range(max_tries):
            candidate = lo + np.random.rand(3) * (hi - lo)

            # Check against existing movable atoms
            if coords:
                d = np.linalg.norm(np.array(coords) - candidate, axis=1)
                if np.any(d < min_dist):
                    continue

            # Check against fixed atoms (molecule)
            if fixed is not None:
                d_fixed = np.linalg.norm(fixed - candidate, axis=1)
                if np.any(d_fixed < min_dist):
                    continue

            coords.append(candidate)
            placed = True
            break

        if not placed:
            print(
                f"WARNING: Could not place atom {i+1}/{M} "
                f"after {max_tries} tries. Stopping early."
            )
            break

    return np.array(coords)


# ============================================================
# Lennard-Jones physics
# ============================================================

def lj_pair_energy(r, epsilon, sigma):
    sr6 = (sigma / r)**6
    return 4 * epsilon * (sr6**2 - sr6)


def lj_force_vector(rvec, epsilon, sigma, eps=1e-6):
    r = np.linalg.norm(rvec) + eps
    sr6 = (sigma / r)**6
    mag = 24 * epsilon / r * (2 * sr6**2 - sr6)
    return mag * (rvec / r)


def morse_pair_energy(r, D_e, a, r_e):
    """Morse potential: V(r) = D_e * (1 - exp(-a*(r - r_e)))^2"""
    exp_term = np.exp(-a * (r - r_e))
    return D_e * (1 - exp_term)**2


def morse_force_vector(rvec, D_e, a, r_e, eps=1e-6):
    """Force from Morse potential: F(r) = -2*D_e*a*(1 - exp(-a*(r-r_e)))*exp(-a*(r-r_e))"""
    r = np.linalg.norm(rvec) + eps
    exp_term = np.exp(-a * (r - r_e))
    mag = 2 * D_e * a * (1 - exp_term) * exp_term / r
    return mag * (rvec / r)


def lj_total_energy(positions, fixed=None, epsilon=1.0, sigma=2.23, eps=1e-6):
    E = 0.0
    M = len(positions)

    for i in range(M):
        for j in range(i + 1, M):
            r = np.linalg.norm(positions[i] - positions[j]) + eps
            E += lj_pair_energy(r, epsilon, sigma)

    if fixed is not None:
        for i in range(M):
            r = np.linalg.norm(fixed - positions[i], axis=1) + eps
            E += np.sum(lj_pair_energy(r, epsilon, sigma))

    return E


def morse_total_energy(positions, fixed=None, D_e=1.0, a=2.0, r_e=2.5, eps=1e-6):
    """Calculate total Morse potential energy"""
    E = 0.0
    M = len(positions)

    for i in range(M):
        for j in range(i + 1, M):
            r = np.linalg.norm(positions[i] - positions[j]) + eps
            E += morse_pair_energy(r, D_e, a, r_e)

    if fixed is not None:
        for i in range(M):
            r = np.linalg.norm(fixed - positions[i], axis=1) + eps
            E += np.sum(morse_pair_energy(r, D_e, a, r_e))

    return E


def distance_constraint_energy(positions, fixed, dmin, k_constraint):
    E = 0.0
    for pos in positions:
        r = np.linalg.norm(fixed - pos, axis=1)
        mask = r < dmin
        if np.any(mask):
            E += k_constraint * np.sum((dmin - r[mask])**2)
    return E


def lj_forces(
    positions,
    fixed=None,
    epsilon=1.0,
    sigma=2.23,
    dmin=2.0,
    k_constraint=1000.0,
):
    M = len(positions)
    F = np.zeros_like(positions)

    for i in range(M):
        for j in range(i + 1, M):
            rvec = positions[i] - positions[j]
            fvec = lj_force_vector(rvec, epsilon, sigma)
            F[i] += fvec
            F[j] -= fvec

    if fixed is not None:
        for i in range(M):
            rvecs = positions[i] - fixed
            r = np.linalg.norm(rvecs, axis=1)

            for rv in rvecs:
                F[i] += lj_force_vector(rv, epsilon, sigma)

            mask = r < dmin
            if np.any(mask):
                dirvec = rvecs[mask] / r[mask][:, None]
                F[i] += np.sum(
                    2 * k_constraint * (dmin - r[mask])[:, None] * dirvec,
                    axis=0,
                )

    return F


def morse_forces(
    positions,
    fixed=None,
    D_e=1.0,
    a=2.0,
    r_e=2.5,
    dmin=2.0,
    k_constraint=1000.0,
):
    """Calculate forces using Morse potential"""
    M = len(positions)
    F = np.zeros_like(positions)

    for i in range(M):
        for j in range(i + 1, M):
            rvec = positions[i] - positions[j]
            fvec = morse_force_vector(rvec, D_e, a, r_e)
            F[i] += fvec
            F[j] -= fvec

    if fixed is not None:
        for i in range(M):
            rvecs = positions[i] - fixed
            r = np.linalg.norm(rvecs, axis=1)

            for rv in rvecs:
                F[i] += morse_force_vector(rv, D_e, a, r_e)

            mask = r < dmin
            if np.any(mask):
                dirvec = rvecs[mask] / r[mask][:, None]
                F[i] += np.sum(
                    2 * k_constraint * (dmin - r[mask])[:, None] * dirvec,
                    axis=0,
                )

    return F


# ============================================================
# Optimizer with energy reporting
# ============================================================

def optimize_lj(
    positions,
    fixed=None,
    box=None,
    epsilon=1.0,
    sigma=2.23,
    dmin=2.0,
    k_constraint=1000.0,
    step_size=0.001,
    n_steps=2000,
    print_every=10,
):
    pos = positions.copy()

    for step in range(n_steps):
        F = lj_forces(
            pos,
            fixed=fixed,
            epsilon=epsilon,
            sigma=sigma,
            dmin=dmin,
            k_constraint=k_constraint,
        )

        pos += step_size * F

        if box is not None:
            lo, hi = box
            pos = np.clip(pos, lo, hi)

        if step % print_every == 0:
            E_lj = lj_total_energy(pos, fixed, epsilon, sigma)
            E_c  = distance_constraint_energy(pos, fixed, dmin, k_constraint)
            E_tot = E_lj + E_c
            print(
                f"step {step:5d} | "
                f"E_tot = {E_tot:12.6f} | "
                f"E_LJ = {E_lj:12.6f} | "
                f"E_constraint = {E_c:10.6f}"
            )

    return pos


def optimize_morse(
    positions,
    fixed=None,
    box=None,
    D_e=1.0,
    a=2.0,
    r_e=2.5,
    dmin=2.0,
    k_constraint=1000.0,
    step_size=0.001,
    n_steps=2000,
    print_every=10,
):
    """Optimizer using Morse potential"""
    pos = positions.copy()

    for step in range(n_steps):
        F = morse_forces(
            pos,
            fixed=fixed,
            D_e=D_e,
            a=a,
            r_e=r_e,
            dmin=dmin,
            k_constraint=k_constraint,
        )

        pos += step_size * F

        if box is not None:
            lo, hi = box
            pos = np.clip(pos, lo, hi)

        if step % print_every == 0:
            E_morse = morse_total_energy(pos, fixed, D_e, a, r_e)
            E_c  = distance_constraint_energy(pos, fixed, dmin, k_constraint)
            E_tot = E_morse + E_c
            print(
                f"step {step:5d} | "
                f"E_tot = {E_tot:12.6f} | "
                f"E_Morse = {E_morse:12.6f} | "
                f"E_constraint = {E_c:10.6f}"
            )

    return pos


# ============================================================
# High-level driver
# ============================================================

def calc_proton_field(
    xyz_file,
    M=30,
    padding=(5.0, 5.0, 5.0),
    min_init_dist=None,
    rmin_target=2.5,
    epsilon=1.0,
    dmin=2.0,
    max_init_tries=100,
    steps=2000,
    potential="morse",
):
    """
    Calculate proton field positions using specified potential.
    
    Args:
        potential: "morse" or "lj" - which potential to use for optimization
        min_init_dist: Initial minimum distance (defaults to dmin if not specified)
    """
    # If min_init_dist not specified, set it to match dmin so atoms start properly separated
    if min_init_dist is None:
        min_init_dist = dmin
    
    mol_symbols, mol_coords = read_xyz(xyz_file)
    lo, hi = bounding_box(mol_coords, padding)

    rep_coords = random_points_in_box_min_dist(
        M,
        lo,
        hi,
        min_dist=min_init_dist,
        fixed=mol_coords,
        max_tries=max_init_tries,
    )

    print(f"Initialized {len(rep_coords)} / {M} atoms")

    rep_symbols = ["H"] * len(rep_coords)

    if potential.lower() == "morse":
        # Morse potential: r_e is the equilibrium distance (set to dmin)
        # D_e is well depth, a controls steepness
        rep_coords = optimize_morse(
            rep_coords,
            fixed=mol_coords,
            box=(lo, hi),
            D_e=2.0,  # Well depth
            a=2.5,  # Steepness parameter
            r_e=dmin,  # Equilibrium distance
            dmin=dmin,
            k_constraint=500.0,  # Can be lower with Morse
            step_size=0.002,
            n_steps=steps,
        )
    else:
        # Lennard-Jones potential
        sigma = rmin_target / (2 ** (1 / 6))
        rep_coords = optimize_lj(
            rep_coords,
            fixed=mol_coords,
            box=(lo, hi),
            epsilon=epsilon,
            sigma=sigma,
            dmin=dmin,
            k_constraint=1000.0,
            step_size=0.001,
            n_steps=steps,
        )

    symbols = mol_symbols + rep_symbols
    coords = np.vstack((mol_coords, rep_coords))
    return symbols, coords