from SpinForge import *

magnet=800  # sets the magnet strenght
rotorFreq=100000    # sets the MAS frequency
coil = '0p7u_8p'    # uses a 0p7mm rotor {0p7}, uniformly sampled {u} with 8-points {8p} grid. Other options in SpinForge/Reference
amp_Boundary = [160000, 80000]  # amplitude boundary in Hz
conv_threshold = 1.0    # Optimiation convergence threshold
global_run = 100    # Minimum number of iterations used to calculate convergence, switches to last 1/3 after that is met
local_run = 15      # size of the mini-batch
dt=5*10**-7         # Delta_t for the optimization
base_delta = dt     # sets the interpolation between the shape, no interpolation when base_delta = dt
Ncores = 16         # number of cores for parallelization, check computer specs beforehand
crystallites = 'rep3_25'    # repulsion grid with all 3 Euler angles defined, 25 crystallites. Other options in SpinForge/Reference
targetF = 'x'               # Direct x -> x optimization   
gamma_angles = [0, 120, 240]    # standard set of rotor gamma angles to be sampled 
interpolation_type = 'linear'   # linear interpolation of the shape, doesn't matter for base_delta = dt
vHcs = [2, 2, 2, 15]    # bandwidth of the cs (ppm) to be sampled
vHcs_group = [0, 0, 0, 1]   # sets the chemical shift of each nuclus by group, the first 3 protons are a methyl group with always the same CS

details = f"""
System: Alanine [Hm1, Hm2, Hm3, Cbeta]
Shape type: cartesian, linear
Sensitivity enhanced transfer

Driving from Hm to Cbeta (1,2,3 to 4)

____________________________________________

Simulation parameters:

NMR Freq (MHz): {magnet}
Rotor frequency (kHz): {10**-3*rotorFreq}
Coil: {coil}
Step-size (μs): {10**6*dt}
Window length (μs): {10**6*base_delta}
____________________________________________

Computational parameters:

Global iteration length: {global_run}
MiniBatch length: {local_run}
Convergence threshold (%): {conv_threshold}
Crystal Map: {crystallites[5:]}γ, {len(gamma_angles)}θ
____________________________________________
"""
