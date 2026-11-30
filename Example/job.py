from SpinForge import *

# will create an output directory
os.makedirs('outputs', exist_ok = True)

# the output is saved under this file name
nf = './outputs/hades_test.txt'
sys = SpinSystem('ala4')    # imports the spin system
sga = SGA_Optimization(sys, nf)     # sets up the optimizaiton routine

# Sets the origin spin operator (Mz) and target (Cx) operators, normalizes detection to integrate to 1
sga.op_origin = [Operator(4, [[1, Iz]]) + Operator(4, [[2, Iz]]) + Operator(4, [[3, Iz]])]
sga.op_target = [Operator(4, [[4, Ix]])]
sga.normalize_detectionOps()

print(f'Number of coil elements: {len(sga.coil_weights)}')

# Generate seed on smoother grid
sga.base_delta = 2*10**-6
check = False
for m in range(50):

    # generates a random seed roughly matched to the DQ transition
    sga.shape_generateSeed(T = 120)
    sim_check = sga.lvnSolve(sga.paramOpt)
    if abs(sim_check) > 0.1:
        check = True
        print(f'Starting: {sim_check:.3f}%')
        if sim_check > 0.25:
            break
        else:
            sga.op_target = [-1.0 * Operator(4, [[4, Ix]])]
            sga.normalize_detectionOps()
            break

# Reset seed to the fine grid
sga.paramOpt = np.array([sga.shape_param2shape(sga.paramOpt[k]) for k in range(4)])
sga.base_delta = sga.dt
sga.reset_times(sga.paramOpt)

#Start at a coarse optimization
if check == True:
    sga.hades_opt(0.2)