############################ RogueSpin Solids Python Core ############################ 

# Base input
from joblib import Parallel, delayed, parallel_config
import numpy as np
import scipy as sp
from math import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15}) #Changes text size
from joblib import Parallel, delayed
import time
from numba import jit, njit
from IPython.display import clear_output, display
import random
import re
from scipy.spatial.transform import Rotation as R
from itertools import combinations
from typing import List

#Turns off pesky warnings
import warnings
from joblib.externals.loky import process_executor
warnings.filterwarnings("ignore", category=UserWarning, module="joblib.externals.loky.process_executor")


#The magic angle
βm=np.arccos(1/np.sqrt(3))

@jit(nopython=True)
def ConjugateTranspose(m):
	return m.conj().T

@jit(nopython=True)
def Commute(A, B):
    return np.dot(A,B)-np.dot(B,A)

@jit(nopython=True)
def FrobeniusNorm(A):
    return np.sqrt(np.abs(np.sum(A * A.conj())))
 
@jit(nopython=True)
def ExpectationValue(r, A):
	return np.sum(r * A.conj().T)

# ------------------------------------------------------------------
# JIT kernel (heavy lifting only)
# ------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def sga_propagate_kernel(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt
):
    dt_lie = 2.0 * dt
    comm_pref = 2.0j * np.pi / 12.0

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]

    phi = np.zeros(n_states, dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)
    H_M = np.empty((dim, dim), dtype=np.complex128)
    H_R = np.empty((dim, dim), dtype=np.complex128)
    H_lie = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    for cry_m in range(1, len(cry_weights)):

        vector_val = vectorLv[cry_m - 1]

        # copy rho_t into working buffer
        rho_term = rho_t.copy()

        # reset propagator
        for i in range(dim):
            for j in range(dim):
                V_a[i, j] = 0.0
            V_a[i, i] = 1.0

        Hpulse_L = Hpulse_all[0]
        rotor_L = rotor_exp[0]

        # ----------------------------------------------------------
        # time loop
        # ----------------------------------------------------------
        for m in range(0, len(t) - 2, 2):

            idxM = m + 1
            idxR = m + 2

            Hpulse_M = Hpulse_all[idxM]
            Hpulse_R = Hpulse_all[idxR]

            rotor_M = rotor_exp[idxM]
            rotor_R = rotor_exp[idxR]

            # --- build Hamiltonians (in-place) ---
            H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
            H_L += Hpulse_L

            H_M[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_M)
            H_M += Hpulse_M

            H_R[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_R)
            H_R += Hpulse_R

            # --- Lie combination ---
            H_lie[:, :] = (H_L + 4.0 * H_M + H_R) / 6.0
            H_lie += comm_pref * Commute(H_L, H_R) * dt_lie

            # --- propagator ---
            U_m[:, :] = mExp(H_lie * dt_lie)

            # V_a = U_m @ V_a
            V_a[:, :] = U_m @ V_a

            Hpulse_L = Hpulse_R
            rotor_L = rotor_R

        # ----------------------------------------------------------
        # propagate rho
        # ----------------------------------------------------------
        Udag = V_a.conj().T

        for l in range(n_states):
            rho_term[l] = V_a @ rho_term[l] @ Udag

        # ----------------------------------------------------------
        # expectation values
        # ----------------------------------------------------------
        weight = cry_weights[cry_m]

        for l in range(n_states):
            val = ExpectationValue(rho_term[l], op_target[l])
            phi[l] += np.real(val) * weight

    return phi

@njit(cache=True, fastmath=True)
def sga_propagate_kernel_trajectory(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt,
    eVal_exponent
):
    dt_lie = 2.0 * dt
    comm_pref = 2.0j * np.pi / 12.0

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]
    M_tpoints = len(t)//2+1
    phi = np.zeros((n_states, M_tpoints), dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)
    H_M = np.empty((dim, dim), dtype=np.complex128)
    H_R = np.empty((dim, dim), dtype=np.complex128)
    H_lie = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    for cry_m in range(1, len(cry_weights)):

        vector_val = vectorLv[cry_m - 1]
        weight = cry_weights[cry_m]

        # copy rho_t into working buffer
        rho_term = rho_t.copy()

        Hpulse_L = Hpulse_all[0]
        rotor_L = rotor_exp[0]

        for l in range(n_states):
            val = ExpectationValue(rho_term[l], op_target[l])
            phi[l, 0] += (np.real(val)**eVal_exponent[l]) * weight

        # ----------------------------------------------------------
        # time loop
        # ----------------------------------------------------------
        for m in range(0, len(t) - 2, 2):

            idxM = m + 1
            idxR = m + 2

            Hpulse_M = Hpulse_all[idxM]
            Hpulse_R = Hpulse_all[idxR]

            rotor_M = rotor_exp[idxM]
            rotor_R = rotor_exp[idxR]

            # --- build Hamiltonians (in-place) ---
            H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
            H_L += Hpulse_L

            H_M[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_M)
            H_M += Hpulse_M

            H_R[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_R)
            H_R += Hpulse_R

            # --- Lie combination ---
            H_lie[:, :] = (H_L + 4.0 * H_M + H_R) / 6.0
            H_lie += comm_pref * Commute(H_L, H_R) * dt_lie

            # --- propagator ---
            U_m[:, :] = mExp(H_lie * dt_lie)
            Udag = U_m.conj().T

            for l in range(n_states):
                rho_term[l] = U_m @ rho_term[l] @ Udag
                val = ExpectationValue(rho_term[l], op_target[l])
                phi[l, m//2+1] += (np.real(val)**eVal_exponent[l]) * weight

            Hpulse_L = Hpulse_R
            rotor_L = rotor_R

    return phi


@njit(cache=True, fastmath=True)
def sga_propagate_kernel_trajectory_nocry(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt,
    eVal_exponent
):
    dt_lie = 2.0 * dt
    comm_pref = 2.0j * np.pi / 12.0

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]
    M_tpoints = len(t)//2+1
    phi = np.zeros((len(cry_weights)-1, n_states, M_tpoints), dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)
    H_M = np.empty((dim, dim), dtype=np.complex128)
    H_R = np.empty((dim, dim), dtype=np.complex128)
    H_lie = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    for cry_m in range(1, len(cry_weights)):

        vector_val = vectorLv[cry_m - 1]
        weight = cry_weights[cry_m]

        # copy rho_t into working buffer
        rho_term = rho_t.copy()

        Hpulse_L = Hpulse_all[0]
        rotor_L = rotor_exp[0]

        for l in range(n_states):
            val = ExpectationValue(rho_term[l], op_target[l])
            phi[l, 0] += (np.real(val)**eVal_exponent[l]) * weight

        # ----------------------------------------------------------
        # time loop
        # ----------------------------------------------------------
        for m in range(0, len(t) - 2, 2):

            idxM = m + 1
            idxR = m + 2

            Hpulse_M = Hpulse_all[idxM]
            Hpulse_R = Hpulse_all[idxR]

            rotor_M = rotor_exp[idxM]
            rotor_R = rotor_exp[idxR]

            # --- build Hamiltonians (in-place) ---
            H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
            H_L += Hpulse_L

            H_M[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_M)
            H_M += Hpulse_M

            H_R[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_R)
            H_R += Hpulse_R

            # --- Lie combination ---
            H_lie[:, :] = (H_L + 4.0 * H_M + H_R) / 6.0
            H_lie += comm_pref * Commute(H_L, H_R) * dt_lie

            # --- propagator ---
            U_m[:, :] = mExp(H_lie * dt_lie)
            Udag = U_m.conj().T

            for l in range(n_states):
                rho_term[l] = U_m @ rho_term[l] @ Udag
                val = ExpectationValue(rho_term[l], op_target[l])
                phi[cry_m - 1, l, m//2+1] += (np.real(val)**eVal_exponent[l])

            Hpulse_L = Hpulse_R
            rotor_L = rotor_R

    return phi

@njit(cache=True, fastmath=True)
def sga_propagate_kernel_single(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt,
    cry_m
):
    dt_lie = 2.0 * dt
    comm_pref = 2.0j * np.pi / 12.0

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]

    phi = np.zeros(n_states, dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)
    H_M = np.empty((dim, dim), dtype=np.complex128)
    H_R = np.empty((dim, dim), dtype=np.complex128)
    H_lie = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    vector_val = vectorLv[cry_m - 1]

    # copy rho_t into working buffer
    rho_term = rho_t.copy()

    # reset propagator
    for i in range(dim):
        for j in range(dim):
            V_a[i, j] = 0.0
        V_a[i, i] = 1.0

    Hpulse_L = Hpulse_all[0]
    rotor_L = rotor_exp[0]

    # ----------------------------------------------------------
    # time loop
    # ----------------------------------------------------------
    for m in range(0, len(t) - 2, 2):

        idxM = m + 1
        idxR = m + 2

        Hpulse_M = Hpulse_all[idxM]
        Hpulse_R = Hpulse_all[idxR]

        rotor_M = rotor_exp[idxM]
        rotor_R = rotor_exp[idxR]

        # --- build Hamiltonians (in-place) ---
        H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
        H_L += Hpulse_L

        H_M[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_M)
        H_M += Hpulse_M

        H_R[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_R)
        H_R += Hpulse_R

        # --- Lie combination ---
        H_lie[:, :] = (H_L + 4.0 * H_M + H_R) / 6.0
        H_lie += comm_pref * Commute(H_L, H_R) * dt_lie

        # --- propagator ---
        U_m[:, :] = mExp(H_lie * dt_lie)

        # V_a = U_m @ V_a
        V_a[:, :] = U_m @ V_a

        Hpulse_L = Hpulse_R
        rotor_L = rotor_R

    # ----------------------------------------------------------
    # propagate rho
    # ----------------------------------------------------------
    Udag = V_a.conj().T

    for l in range(n_states):
        rho_term[l] = V_a @ rho_term[l] @ Udag

    # ----------------------------------------------------------
    # expectation values
    # ----------------------------------------------------------
    weight = cry_weights[cry_m]

    for l in range(n_states):
        val = ExpectationValue(rho_term[l], op_target[l])
        phi[l] += np.real(val) * weight

    return phi

# ------------------------------------------------------------------
# JIT kernel (heavy lifting only)
# ------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def sga_propagate_kernel_slice(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt
):

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]

    phi = np.zeros(n_states, dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    for cry_m in range(1, len(cry_weights)):

        vector_val = vectorLv[cry_m - 1]

        # copy rho_t into working buffer
        rho_term = rho_t.copy()

        # reset propagator
        for i in range(dim):
            for j in range(dim):
                V_a[i, j] = 0.0
            V_a[i, i] = 1.0

        # ----------------------------------------------------------
        # time loop
        # ----------------------------------------------------------
        for m in range(len(t)):

            Hpulse_L = Hpulse_all[m]
            rotor_L = rotor_exp[m]

            # --- build Hamiltonians (in-place) ---
            H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
            H_L += Hpulse_L

            # --- propagator ---
            U_m[:, :] = mExp(H_L * dt)

            # V_a = U_m @ V_a
            V_a[:, :] = U_m @ V_a

        # ----------------------------------------------------------
        # propagate rho
        # ----------------------------------------------------------
        Udag = V_a.conj().T

        for l in range(n_states):
            rho_term[l] = V_a @ rho_term[l] @ Udag

        # ----------------------------------------------------------
        # expectation values
        # ----------------------------------------------------------
        weight = cry_weights[cry_m]

        for l in range(n_states):
            val = ExpectationValue(rho_term[l], op_target[l])
            phi[l] += np.real(val) * weight

    return phi

# ------------------------------------------------------------------
# JIT kernel (heavy lifting only)
# ------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def sga_propagate_kernel_singleSlice(
    rho_t,
    Hpulse_all,
    rotor_exp,
    matrix_cry,
    vectorLv,
    cry_weights,
    op_target,
    t,
    dt,
    cry_m
):

    n_states = rho_t.shape[0]
    dim = rho_t.shape[1]

    phi = np.zeros(n_states, dtype=np.float64)

    # --- preallocate reusable matrices ---
    H_L = np.empty((dim, dim), dtype=np.complex128)

    V_a = np.empty((dim, dim), dtype=np.complex128)
    U_m = np.empty((dim, dim), dtype=np.complex128)

    vector_val = vectorLv[cry_m - 1]

    # copy rho_t into working buffer
    rho_term = rho_t.copy()

    # reset propagator
    for i in range(dim):
        for j in range(dim):
            V_a[i, j] = 0.0
        V_a[i, i] = 1.0

    # ----------------------------------------------------------
    # time loop
    # ----------------------------------------------------------
    for m in range(len(t)):

        Hpulse_L = Hpulse_all[m]
        rotor_L = rotor_exp[m]

        # --- build Hamiltonians (in-place) ---
        H_L[:, :] = rotorHamiltonian(matrix_cry, vector_val, rotor_L)
        H_L += Hpulse_L

        # --- propagator ---
        U_m[:, :] = mExp(H_L * dt)

        # V_a = U_m @ V_a
        V_a[:, :] = U_m @ V_a

    # ----------------------------------------------------------
    # propagate rho
    # ----------------------------------------------------------
    Udag = V_a.conj().T

    for l in range(n_states):
        rho_term[l] = V_a @ rho_term[l] @ Udag

    # ----------------------------------------------------------
    # expectation values
    # ----------------------------------------------------------
    weight = cry_weights[cry_m]

    for l in range(n_states):
        val = ExpectationValue(rho_term[l], op_target[l])
        phi[l] += np.real(val) * weight

    return phi

@jit(nopython=True)
def TraceNormalize(r):
	return(r/np.trace(r))

# Handy gyromagnetic ratios and constants
gamma_H=42.57747892
gamma_N=-4.316
gamma_C=10.7084
hPlanck=6.62607015*(10**-34)

# Define the spin operators with dtype=np.complex128
Ix = np.array([[0, 1/2], [1/2, 0]], dtype=np.complex128)
Iy = np.array([[0, -1.0j/2], [1.0j/2, 0]], dtype=np.complex128)
Iz = np.array([[1/2, 0], [0, -1/2]], dtype=np.complex128)
Ip = np.array([[0, 1], [0, 0]], dtype=np.complex128)
Im = np.array([[0, 0], [1, 0]], dtype=np.complex128)
E = np.array([[1, 0], [0, 1]], dtype=np.complex128)

@jit(nopython=True)
def OperatorJIT(nSpins, specs):
    # Build empty spin list as a 3D numpy array (nSpins x 2 x 2)
    spinList = np.empty((nSpins, 2, 2), dtype=np.complex128)

    # Initialize the spin list with identity matrices (E)
    for n in range(nSpins):
        spinList[n] = E

    # Build spinList based on specs
    for n in range(len(specs)):
        spinList[specs[n][0] - 1] = specs[n][1]

    # Construct product operator
    op = spinList[0]
    for n in range(1, len(spinList)):
        op = np.kron(op, spinList[n])

    return op

def Operator(nSpins, specs):
    specTuples=[(item[0], item[1]) for item in specs]

    return OperatorJIT(nSpins, specTuples)

@jit(nopython=True)
def dCoupling(gamma_1, gamma_2, r):
	b=-(gamma_1*10**6)*(gamma_2*10**6)*(hPlanck)/(((r/(10**10))**3)*(10**7))
	return b

def dipolarOpStrong(mSpins, specs):
	op = (2*Operator(mSpins,[[specs[0],Iz],[specs[1],Iz]])-0.25*(Operator(mSpins,[[specs[0],Ip],[specs[1],Im]])+Operator(mSpins,[[specs[0],Im],[specs[1],Ip]])))
	return op

def dipolarOpWeak(mSpins, specs):
	op = 2*Operator(mSpins,[[specs[0],Iz],[specs[1],Iz]])
	return op
	
def JCouplingWeak(sp,Jc,Jv):
	
	Hj=0.0
	for n in range(len(Jc)):
		Hj+=Jv[n]*(Operator(len(sp),[[Jc[n][0],Iz],[Jc[n][1],Iz]]))
	
	return(Hj)
	
def JCouplingStrong(sp,Jc,Jv):
	
	Hj=0.0
	for n in range(len(Jc)):
		Hj+=Jv[n]*(Operator(len(sp),[[Jc[n][0],Ix],[Jc[n][1],Ix]]))
		Hj+=Jv[n]*(Operator(len(sp),[[Jc[n][0],Iy],[Jc[n][1],Iy]]))
		Hj+=Jv[n]*(Operator(len(sp),[[Jc[n][0],Iz],[Jc[n][1],Iz]]))
	
	return(Hj)
	
def wigner_d_element(j, m, mp, theta):
	"""Compute a single Wigner small d-matrix element d^j_{m,mp}(theta)."""
	d = 0
	for k in range(max(0, m - mp), min(j + m, j - mp) + 1):
		numerator = (-1)**k * sqrt(factorial(j + m) * factorial(j - m) * factorial(j + mp) * factorial(j - mp))
		denominator = (factorial(j + m - k) * factorial(j - mp - k) * factorial(k) * factorial(mp - m + k))
		term = (numerator / denominator * (cos(theta / 2))**(2 * j + m - mp - 2 * k) * (sin(theta / 2))**(mp - m + 2 * k))
		d += term
	return d

def wigner_D(j, m, mp, alpha, beta, gamma):
	"""Compute the full Wigner D-matrix element D^j_{m,mp}(alpha,beta,gamma)"""
	d=wigner_d_element(j,m,mp,beta)*np.exp(-1.0j*alpha*m)*np.exp(-1.0j*gamma*mp)
	return d
	
def importData(file):
	# Open the file in read mode
	with open(file, 'r') as file:
		# Initialize an empty list to hold the data
		data = []

		# Read each line from the file
		for line in file:
			# Strip any leading/trailing whitespace
			line = line.strip()

			# Split the line into individual numbers (space or comma separated)
			numbers = line.split()  # for space-separated values
			# numbers = line.split(',')  # for comma-separated values

			# Convert each number from string to int (or float if needed)
			numbers = [float(num) for num in numbers]
			
			# Append the list of numbers to the data list
			data.append(numbers)
	return(data)

def staticCSA(molecParams):
    """molecParams = [spin_0, [ω0, δaniso, η, spin1]_1, [Ωpm, Ωmr]_2]"""
    #[A_20]^p T^2_0
    Hpas=Operator(len(molecParams[0]),[[molecParams[1][3],Iz]])

    A_2m_CS=[-molecParams[1][2]/2, 0, np.sqrt(3/2), 0, -molecParams[1][2]/2]
    
    ωCSA_l = []

    for l in range(-2, 2 + 1):

        kSum = 0

        for k in range(-2, 2 + 1):

            for m in range(-2, 2 + 1):

                # Converted angles into degrees to make importing Zdenek's cry3_112 file easy
                kSum += (A_2m_CS[m + 2]
                    * wigner_D(2, m, k, (np.pi / 180) * molecParams[2][0][0], (np.pi / 180) * molecParams[2][0][1], (np.pi / 180) * molecParams[2][0][2])
                    * wigner_D(2, k, l, (np.pi / 180) * molecParams[2][1][0], (np.pi / 180) * molecParams[2][1][1],(np.pi / 180) * molecParams[2][1][2]) 
                    * wigner_D(2, l, 0, 0, βm, 0))

        ωCSA_l.append(kSum)

    return [Hpas, molecParams[1][0]*molecParams[1][1]*np.sqrt(2/3)*np.array(ωCSA_l)]

def staticCSA_operators(molecParams):
    """molecParams = [spin_0, [ω0, δaniso, η, spin1]_1, [Ωpm, Ωmr]_2]"""
    #[A_20]^p T^2_0
    Hpas=molecParams[1][0]*molecParams[1][1]*np.sqrt(2/3)*Operator(len(molecParams[0]),[[molecParams[1][3],Iz]])

    return Hpas

def staticCSA_spatial(molecParams):
    """molecParams = [spin_0, [ω0, δaniso, η, spin1]_1, [Ωpm, Ωmr]_2]"""
    #[A_20]^p T^2_0
    A_2m_CS=[-molecParams[1][2]/2, 0, np.sqrt(3/2), 0, -molecParams[1][2]/2]
    
    ωCSA_l = []

    for l in range(-2, 2 + 1):

        kSum = 0

        for k in range(-2, 2 + 1):

            for m in range(-2, 2 + 1):
                
                kSum += (A_2m_CS[m + 2]
                    * wigner_D(2, m, k, (np.pi / 180) * molecParams[2][0][0], (np.pi / 180) * molecParams[2][0][1], (np.pi / 180) * molecParams[2][0][2])
                    * wigner_D(2, k, l, (np.pi / 180) * molecParams[2][1][0], (np.pi / 180) * molecParams[2][1][1],(np.pi / 180) * molecParams[2][1][2]) 
                    * wigner_D(2, l, 0, 0, βm, 0))

        ωCSA_l.append(kSum)

    return np.array(ωCSA_l)

def staticDipolar(molecParams):
    """molecParams = [spin_0, [spin1, spin2]_1,  r_2, [Ωpm, Ωmr]_3]"""   
    #[A_20]^p T^2_0
    if molecParams[0][molecParams[1][0]-1] == molecParams[0][molecParams[1][1]-1]:
        Hpas = (dipolarOpStrong(len(molecParams[0]), [molecParams[1][0], molecParams[1][1]]))
    else:
        Hpas = (dipolarOpWeak(len(molecParams[0]), [molecParams[1][0], molecParams[1][1]]))

    # Calculating spatial frequencies
    ωD_l = []
    
    for l in range(-2, 2 + 1):
        
        kSum = 0
        
        for k in range(-2, 2 + 1):
            
            kSum += (wigner_D(2, 0, k, (np.pi / 180) * molecParams[3][0][0], 
                              (np.pi / 180) * molecParams[3][0][1], 
                              (np.pi / 180) * molecParams[3][0][2])
                     * wigner_D(2, k, l, (np.pi / 180) * molecParams[3][1][0], 
                                (np.pi / 180) * molecParams[3][1][1], 
                                (np.pi / 180) * molecParams[3][1][2])
                     * wigner_D(2, l, 0, 0, βm, 0))
            
        ωD_l.append(kSum)
        
    return [Hpas, molecParams[2] * np.array(ωD_l)]

def staticDipolar_operators(molecParams):
    """molecParams = [spin_0, [spin1, spin2]_1,  r_2, [Ωpm, Ωmr]_3]"""   
    #[A_20]^p T^2_0
    if molecParams[0][molecParams[1][0]-1] == molecParams[0][molecParams[1][1]-1]:
        Hpas = (molecParams[2]
                * dipolarOpStrong(len(molecParams[0]), [molecParams[1][0], molecParams[1][1]]))
    else:
        Hpas = (molecParams[2]
                * dipolarOpWeak(len(molecParams[0]), [molecParams[1][0], molecParams[1][1]]))

    return Hpas

def staticDipolar_spatial(molecParams):
    """molecParams = [Ωpm, Ωmr]
    Ωpm is the euler angles going from the principle to molecular frame
    Ωmr is the crystallite angles angles going from the molecular to rotor frame"""   

    # Calculating spatial frequencies
    ωD_l = []
    
    for l in range(-2, 2 + 1):
        
        kSum = 0
        
        for k in range(-2, 2 + 1):
            
            # Converted angles into degrees to make importing Zdenek's cry3_112 file easy
            kSum += (wigner_D(2, 0, k, (np.pi / 180) * molecParams[0][0], 
                              (np.pi / 180) * molecParams[0][1], 
                              (np.pi / 180) * molecParams[0][2])
                     * wigner_D(2, k, l, (np.pi / 180) * molecParams[1][0], 
                                (np.pi / 180) * molecParams[1][1], 
                                (np.pi / 180) * molecParams[1][2])
                     * wigner_D(2, l, 0, 0, βm, 0))
            
        ωD_l.append(kSum)
        
    return np.array(ωD_l)

def export_File(data_list, file_name):
    """
    Exports a list of data to a text file.
    
    Parameters:
    data_list (list): The list of data to export.
    file_name (str): The name of the file to save the data to.
    """
    try:
        with open(file_name, 'w') as file:
            for item in data_list:
                file.write(f"{item}\n")
        print(f"Data successfully written to {file_name}")
    except Exception as e:
        print(f"An error occurred: {e}")

def createRotorShape(vτr, vdt, vT):
    #setting up a gaussian distribution of differential rotor periods, in ns
    Δtr=np.arange(-120,120,0.1) #times in nanoseconds
    dist=np.round(100*np.exp(-(Δtr**2)/(2*(40**2))))
    
    #Create the sampling pool
    sampled_dist=[]
    
    for n in range(len(dist)):
        for m in range(int(dist[n])):
            sampled_dist.append(np.round(Δtr[n]))
    sampled_dist=np.array(sampled_dist)
    
    #add variable rotor periods
    rotor_fluctuations=np.random.choice(sampled_dist, size=int(round(1.5*vT/vτr)), replace=False)
    rotorPeriods=np.round(vτr+(10**-9*rotor_fluctuations),decimals=10) #round to nearest 0.1 ns
    
    αr = [0.0]
    m = 0 #pointer
    
    currentPeriod=rotorPeriods[m]
    
    for n in range(int(round(vT/vdt))):
    
        #If the remaining time in the period is greater than dt
        if currentPeriod > vdt:
            
            #append phase of current dt to αr
            αr.append(αr[-1]+2.0*np.pi*vdt/rotorPeriods[m])
            
            #remove dt amount of time from current period
            currentPeriod = currentPeriod-vdt
            
        
        else:
            #Temporary storage of remaining time
            remainingTime = currentPeriod
    
            #append weighted sum of time
            αr.append(αr[-1]\
                      +2.0*np.pi*\
                      (\
                          (remainingTime/rotorPeriods[m]+((vdt-remainingTime)/rotorPeriods[m+1]))\
                      )\
                     )
    
            #step m to next point
            m += 1
            
            currentPeriod = rotorPeriods[m]-(vdt-remainingTime) #reset current period to base period minus time spent in this step
    
    return αr[1:]


@jit(nopython=True)
def rotorHamiltonian(lMatrices, lVectors, rotor):
    HrotorTemp = np.zeros_like(lMatrices[0])
    
    for g in range(0, len(lMatrices)):
        
        HrotorTemp += lMatrices[g]*np.dot(lVectors[g], rotor)

    return HrotorTemp

@jit(nopython=True)
def calculateHlie(A, B, t):
    return 0.5*(A+B)+(1.0j/6)*Commute(A,B)*t

@jit(nopython=True)
def stepProp(Um, Hn, t):
    return np.dot(Um, U(Hn, t))

@jit(nopython=True)
def calculateTransfer(cryW, A, propU, B):
    return cryW*np.real(np.trace(np.dot(A,np.dot(ConjugateTranspose(propU), np.dot(B,propU)))))

def cpConditions(b, r):
    conditions=[[[2,1], r-b], [[2,2], 2*r-b], [[0,1], r+b], [[0,2], 2*r+b], [[0,-1], b-r], [[0,-2],b-2*r]]

    cp=[]
    for n in range(len(conditions)):
        if conditions[n][1]>0:
            cp.append(conditions[n])

    cp=sorted(cp,key=lambda x: x[1])
    return cp

def writeNote(filename, text):
    with open(filename, 'a') as file:  # Open in append mode
        file.write(text + '\n')  # Add a newline after the text

@jit(nopython=True)
def stepDensity(r, H):
    termNorm=np.linalg.norm(r)#np.sqrt(np.abs(np.sum(r*(r.conj())))) #norm of each term of the Taylor expansion
    index=(1.0+0.0j) #Taylor series index
    rt=r.copy()
    rlast=r.copy() #initialize the density matrix
    
    while termNorm>10**-64:
        term = (0.0+1.0j)*Commute(rlast, 2.0*np.pi*H)/index #i[ρ, Hdt]
        termNorm = np.linalg.norm(term) #Frobenius norm of term
        index += (1.0+0.0j) #step up index
        
        rlast = term #update last term
        rt += term #add term to the running density matrix

        if np.abs(index) > 50000:
            print("Had to break the loop.")
            break

    return rt

@njit(cache=True)
def mExp(A):

    pref = (0.0 - 2.0j*np.pi)

    n = A.shape[0]

    rt = np.eye(n, dtype=np.complex128)
    term = np.eye(n, dtype=np.complex128)

    for k in range(1, 200):  # safe cap

        term = pref * (term @ A) / k
        rt += term

        # cheap stopping condition
        maxabs = 0.0
        for i in range(n):
            for j in range(n):
                val = abs(term[i, j])
                if val > maxabs:
                    maxabs = val

        if maxabs < 1e-14:
            break

    return rt

def rotation_matrix_x(theta_temp):
    """Rotation matrix around the x-axis."""
    return np.array([
        [1, 0, 0],
        [0, np.cos(theta_temp), -np.sin(theta_temp)],
        [0, np.sin(theta_temp), np.cos(theta_temp)]
    ])

def rotation_matrix_y(theta_temp):
    """Rotation matrix around the y-axis."""
    return np.array([
        [np.cos(theta_temp), 0, np.sin(theta_temp)],
        [0, 1, 0],
        [-np.sin(theta_temp), 0, np.cos(theta_temp)]
    ])

def rotation_matrix_z(theta_temp):
    """Rotation matrix around the z-axis."""
    return np.array([
        [np.cos(theta_temp), -np.sin(theta_temp), 0],
        [np.sin(theta_temp), np.cos(theta_temp), 0],
        [0, 0, 1]
    ])

def realignVector(v):
    phi=-1.0j*np.log((v[0]+1.0j*v[1])/np.linalg.norm([v[0], v[1]]))
    Rz=rotation_matrix_z(-phi)
    v_1=np.dot(Rz, v)
    
    theta=1.0j*np.log((v_1[0]+1.0j*v_1[2])/np.linalg.norm([v_1[0], v_1[2]]))
    Ry=rotation_matrix_y(-theta+np.pi/2)
    
    v_2=np.real(np.dot(Ry, v_1))
    
    if v_2[2]<0:
        Ry=rotation_matrix_y(-theta+3*np.pi/2)
        v_2=np.real(np.dot(Ry, v_1))
    
    return np.real(np.dot(Ry, Rz))

def realignPropagator(v):
    phi=-1.0j*np.log((v[0]+1.0j*v[1])/np.linalg.norm([v[0], v[1]]))
    Rz=rotation_matrix_z(-phi)
    phiF=np.real(-phi)
    v_1=np.dot(Rz, v)
    
    theta=1.0j*np.log((v_1[0]+1.0j*v_1[2])/np.linalg.norm([v_1[0], v_1[2]]))
    Ry=rotation_matrix_y(-theta+np.pi/2)

    thetaF=np.real(-theta+np.pi/2)
    
    v_2=np.real(np.dot(Ry, v_1))
    
    if v_2[2]<0:
        Ry=rotation_matrix_y(-theta+3*np.pi/2)
        thetaF=np.real(-theta+3*np.pi/2)
        v_2=np.real(np.dot(Ry, v_1))

    Uz = npMatrixExp(1.0j*phiF*Operator(1, [[1,Iz]]))
    Uy = npMatrixExp(1.0j*thetaF*Operator(1, [[1, Iy]]))
    
    return np.dot(Uz, Uy)

def repulsion(N, max_iter=100000, tol=1e-6, step_scale=0.01, use_fibonacci_init=True, max_step_frac=0.2, min_pair_eps=1e-4, adapt=True, verbose=True):
    """
    Vectorized REPULSION algorithm with protective measures and adaptive step scale.

    Parameters
    ----------
    N : int
        Number of orientations (points).
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence threshold for average displacement.
    step_scale : float
        Initial step scale (C). Typical 0.005 - 0.02.
    use_fibonacci_init : bool
        If True use spherical Fibonacci lattice to initialize points.
    max_step_frac : float
        Maximum allowed displacement per iteration as fraction of mean nearest-neighbor distance.
    min_pair_eps : float
        Small epsilon to clip pairwise distances (prevents singularities).
    adapt : bool
        Enable simple adaptive step scaling (reduce when divergence).
    verbose : bool
        Print progress every 10 iterations.
    return_history : bool
        If True, returns list of avg_disp per iteration as third return value.

    Returns
    -------
    alpha, beta, gamma (in radians), (history if requested)
    """

    #Define the fibonacci sphere
    def fibonacci_sphere(N):
        """Return N points on unit sphere using spherical Fibonacci lattice (cartesian coords)."""
        if N == 1:
            return np.array([[0., 0., 1.]])
        i = np.arange(0, N, dtype=float)
        phi = 2.0 * np.pi * i / ((1.0 + 5**0.5) / 2.0)  # golden angle-ish spacing
        z = 1.0 - (2.0 * i) / (N - 1.0)
        r = np.sqrt(np.clip(1.0 - z**2, 0.0, 1.0))
        x = r * np.cos(phi)
        y = r * np.sin(phi)
        return np.vstack((x, y, z)).T
    
    # Init points
    if use_fibonacci_init:
        points = fibonacci_sphere(N)
    else:
        phi = np.random.uniform(0, 2*np.pi, N)
        costheta = np.random.uniform(-1, 1, N)
        sintheta = np.sqrt(np.clip(1 - costheta**2, 0.0, 1.0))
        points = np.column_stack((sintheta*np.cos(phi), sintheta*np.sin(phi), costheta))

    prev_avg_disp = np.inf
    history = []
    s = step_scale
    t0 = time.time()

    for iteration in range(max_iter):
        # pairwise differences (N,N,3)
        diffs = points[:, None, :] - points[None, :, :]       # r_i - r_j
        # chord (Euclidean) distances
        dists = np.linalg.norm(diffs, axis=2)                # shape (N,N)
        # avoid self and clip tiny distances
        np.fill_diagonal(dists, np.inf)
        dists_clip = np.clip(dists, min_pair_eps, None)

        # compute unit vectors for direction from i->j
        unit = diffs / dists_clip[:, :, None]                # safe because clipped

        # choose force law: we use (unit - r_i)/q^2 where q is angular distance.
        # We can use chord distance as proxy; keep stable by dividing by dists_clip**2
        forces = (unit - points[:, None, :]) / (dists_clip[:, :, None]**2)

        # sum forces over j
        disp_vectors = np.sum(forces, axis=1)                # shape (N,3)
        # scale
        disp_vectors *= s

        # clamp maximum step magnitude per point based on mean nearest-neighbor distance
        # estimate mean NND
        nnd = np.min(dists, axis=1)
        mean_nnd = np.mean(nnd[np.isfinite(nnd)])
        max_step = max_step_frac * max(min_pair_eps, mean_nnd)
        magnitudes = np.linalg.norm(disp_vectors, axis=1)
        # where magnitude > max_step, scale down
        too_big = magnitudes > max_step
        if np.any(too_big):
            disp_vectors[too_big] *= (max_step / magnitudes[too_big])[:, None]

        # apply displacements and re-project to sphere
        new_points = points + disp_vectors
        new_points /= np.linalg.norm(new_points, axis=1)[:, None]

        # compute average displacement (in Euclidean chord metric)
        avg_disp = np.mean(np.linalg.norm(new_points - points, axis=1))
        max_disp = np.max(np.linalg.norm(new_points - points, axis=1))
        history.append(avg_disp)

        # adaptive step: if avg_disp increases substantially, decrease s
        if adapt:
            if avg_disp > prev_avg_disp * 1.05:   # got worse by >5%
                s *= 0.5                         # back off aggressively
            else:
                # small safe increase to speed up if things are improving
                s *= 1.02
        prev_avg_disp = avg_disp

        points = new_points

        # verbose printing
        if verbose and (iteration % 10 == 0 or avg_disp < tol):
            elapsed = time.time() - t0
            print(f"iter {iteration:4d}  avg_disp={avg_disp:.3e}  max_disp={max_disp:.3e}  step={s:.3e}  time={elapsed:.1f}s")
        if avg_disp < tol:
            if verbose:
                print("Converged (avg_disp < tol).")
            break

    # convert to Euler angles
    x, y, z = points.T
    
    r = np.array([x, y, z]).T
    w = []
    for m in range(len(r)):
        weight_sum = 0.0
        for n in range(len(r)):
            if m != n:
                # Clip dot product to valid arccos range
                dot_product = np.clip(r[m] @ r[n], -1.0, 1.0)
                weight_sum += np.arccos(dot_product)**-2
        if weight_sum > 0:  # Avoid division by zero
            w.append(weight_sum**-3)
        else:
            w.append(0.0)

    w = np.array(w)
    w_sum = np.sum(w)
    if w_sum > 0:
        w = w / w_sum
    
    beta = (180/np.pi)*np.arccos(np.clip(z, -1.0, 1.0))
    alpha = (180/np.pi)*np.mod(np.arctan2(y, x), 2*np.pi)
    gamma = np.random.uniform(-180, 180, len(alpha))

    beta = beta.tolist()
    alpha = alpha.tolist()

    output = np.array([[N, 0, 0, 0]] + (np.array([alpha, beta, gamma, w]).T).tolist())
    
    return output

colors=['#3498DB', '#14C7DE', '#2FDA77', '#8C54D0', '#FF00D4', '#CF366C', '#FA9D00']
heading="################"
heading2="---------"