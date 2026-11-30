from .SF_Solids_Core import *
from .SF_ORCA import *
import importlib.util
from collections import defaultdict
import gc
from importlib.resources import files
import os
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection
from numba import njit

class SpinSystem:

    def __init__(self, systemName, systemPath='./Systems/', referencePath='./Reference/'):
        
        self.shape_type = 'cartesian'

        # Load the Python module dynamically
        spec = importlib.util.spec_from_file_location("config", "init_"+systemName+".py")
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)
        
        self.crystallites = 'rep3_25' #Set the default crystal map to rep3_100

        # Assign attributes dynamically
        for key in dir(config):
            if not key.startswith("__"):  # Avoid built-in attributes
                setattr(self, key, getattr(config, key))
        
        self.systemPath = systemPath
        self.systemName = systemName
        self.spinType = self.readNuclei() #spinType
        self.channels = len(list(set(self.spinType)))
        self.spins = self.spin_Type2Gamma(self.spinType)
        self.cry = importData(self.get_data_path('Reference', f'ref_{self.crystallites}.txt'))
        self.csaParams = np.loadtxt(self.get_data_path('Systems', self.systemName+'_csa.txt'))
        self.ddParams = np.loadtxt(self.get_data_path('Systems', self.systemName+'_dd.txt'))
        
        self.rfParams = np.loadtxt(self.get_data_path('Systems', self.systemName+'_rf.txt'))
        self.matrixLv, self.vectorLv = self.calculate_SpatialOps(self.cry)

        self.origin_spin = self.origin_ops[0][0]
        self.rf_pointer = self.create_pointer_list(self.spinType, 2)
        self.H_k = [0.0 for m in range(np.max(self.rf_pointer)+1)]
        self.set_gp_H_k()
        self.Hcs = self.calculate_Hcs()


    def get_data_path(self, subpackage: str, filename: str):
        """
        Return a path to a data file inside a subpackage, compatible with both
        editable installs and packaged installs.

        Args:
            subpackage (str): Name of the subpackage (e.g. 'Systems', 'Reference')
            filename (str): Name of the file (e.g. 'his2_nuclei.txt')

        Returns:
            Path-like object that can be used with open() or np.loadtxt
        """
        try:
            from importlib.resources import files
            return files(f"SpinForge.{subpackage}").joinpath(filename)
        except (ImportError, TypeError, AttributeError):
            # fallback for editable installs
            return os.path.join(os.path.dirname(__file__), subpackage, filename)

    def set_gp_H_k(self):
        for n in range(len(self.rf_pointer)):
            self.H_k[self.rf_pointer[n][0]] += Operator(len(self.spins), [[n+1, Ix]])
            self.H_k[self.rf_pointer[n][1]] += Operator(len(self.spins), [[n+1, Iy]])
        pass

    def spin_Type2Gamma(self, sp):
        """Converts spin type into list of gyromagnetic ratios"""
        spin_gamma = []
        for m in range(len(sp)):
            spin_gamma.append(eval("gamma_"+sp[m][0]))
        return spin_gamma

    def readNuclei(self):
        """Reads in nuclei from _nuclei file"""
        with open(self.get_data_path('Systems', self.systemName+'_nuclei.txt'), 'r') as file:
            data = []
            for line in file:
                line = line.strip()
                data.append(line[0])
    
        return data
        
    def Hrf(self, p):
        """Sets the radiofrequency Hamiltonian. Compatible with either amplitude/phase modulation ("apm" or "apm_i", depending on version of input file) or "cartesian" for GRAPE-compatible execution"""
        ham = 0.0
        if self.shape_type[:3] == "apm":
            for n in range(len(self.spins)):
                ham += p[self.rf_pointer[n][0]]*Operator(len(self.spins), [[n+1, Ix]])*np.cos(2.0*np.pi*p[self.rf_pointer[n][1]]/360)
                ham += p[self.rf_pointer[n][0]]*Operator(len(self.spins), [[n+1, Iy]])*np.sin(2.0*np.pi*p[self.rf_pointer[n][1]]/360)
                
        elif self.shape_type == "cartesian":
            for n in range(len(self.spins)):
                ham += p[self.rf_pointer[n][0]]*Operator(len(self.spins), [[n+1, Ix]])
                ham += p[self.rf_pointer[n][1]]*Operator(len(self.spins), [[n+1, Iy]])
                
        return ham
    
    def csaParams2Molec(self, csaP, euler):
        """Translates the CSA parameters into readable form for spatial Hamiltonian."""
        p=[self.spins, [(self.spins[int(csaP[0]-1)]/gamma_H)*self.magnet, csaP[2], csaP[3], int(csaP[0])], [csaP[4:], euler]]
        return p
    
    def ddParams2Molec(self, ddP, euler):
        """Translates the CSA parameters into readable form for spatial Hamiltonian."""
        p=[self.spins, [int(ddP[0]), int(ddP[1])], ddP[2], [ddP[3:], euler]]
        return p

    def calculate_SpatialOps(self, cry):
        """Calculates the spatial components of the operators"""
        matrixLv_temp=[]
        vectorLv_temp=[]
    
        for m in range(1, len(cry)):
    
            eulers=[cry[m][n] for n in range(3)]
    
            #Calculate the static components of the CSA and DD terms
            csaTerms = [staticCSA(self.csaParams2Molec(self.csaParams[n], eulers)) for n in range(len(self.csaParams))]
            ddTerms = [staticDipolar(self.ddParams2Molec(self.ddParams[n], eulers)) for n in range(len(self.ddParams))]
    
            #Rearrange into tensor and vector components
            matrixTerms = [csaTerms[l][0] for l in range(len(csaTerms))]+[ddTerms[l][0] for l in range(len(self.ddParams))]
            vectorTerms = [csaTerms[l][1] for l in range(len(csaTerms))]+[ddTerms[l][1] for l in range(len(self.ddParams))]
    
            #Convert to array type appropriate to pass to compiled functions
            matrixL=np.array(matrixTerms, dtype=np.complex128)
            vectorL=np.array(vectorTerms, dtype=np.complex128)
    
            matrixLv_temp.append(matrixL)
            vectorLv_temp.append(vectorL)
            
        return [matrixLv_temp[0], vectorLv_temp]

    def calculate_Hcs(self):
        """Calculates the chemical shift Hamiltonian for vcs"""
        Hcs_temp = 0.0*np.eye(2**len(self.spins), dtype=np.complex128)
    
        for n in range(len(self.csaParams)):
            Hcs_temp+=(self.magnet*(self.spins[n]/gamma_H)*(self.csaParams[n][1]-self.rfParams[n][1]))*Operator(len(self.spins), [[int(self.csaParams[n][0]), Iz]])
            
        return Hcs_temp

    def calculate_vHcs(self, vcs):
    
        Hcs_temp = 0.0*np.eye(2**len(self.spins), dtype=np.complex128)
    
        for n in range(len(self.csaParams)):
            Hcs_temp+=(self.magnet*(self.spins[n]/gamma_H)*(self.csaParams[n][1] - self.rfParams[n][1] - vcs[n]))*Operator(len(self.spins), [[int(self.csaParams[n][0]), Iz]])
            
        return Hcs_temp
    
    def create_pointer_list(self, elements, list_len):
        """Creates the pointer list for shape generation with a fixed element order: H < C < N"""
        element_order = {'H': 0, 'C': 1, 'N': 2}  # Define order priority
        unique_elements = sorted(set(elements), key=lambda x: element_order[x])  # Sort by priority

        mapping = {}
        available_indices = list(range(list_len * self.channels + 1))

        for elem in unique_elements:
            if len(available_indices) < list_len:
                raise ValueError("Not enough indices available in reference list.")
            mapping[elem] = [available_indices.pop(0) for _ in range(list_len)]

        # Create the pointer list
        pointer_list = [mapping[elem] for elem in elements]

        return pointer_list

    def reset_cryMap(self, cryMap):

        self.cry = importData(self.get_data_path('Reference', f'ref_'+cryMap+'.txt'))
        self.matrixLv, self.vectorLv = self.calculate_SpatialOps(self.cry)

        pass


############################################################################################################

class TrigSpline:
    def __init__(self, x, y):
        """Initialize with data points."""
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same length")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("x must be strictly increasing")

    def __call__(self, x_new):
        """Evaluate the spline at new points (vectorized)."""
        x_new = np.asarray(x_new)

        if np.any(x_new < self.x[0]) or np.any(x_new > self.x[-1]):
            raise ValueError("Some x values are out of interpolation range.")

        # Find interval indices
        indices = np.searchsorted(self.x, x_new, side='right') - 1
        indices = np.clip(indices, 0, len(self.x) - 2)  # Keep within valid range

        # Extract x and y values for the found intervals
        x0, x1 = self.x[indices], self.x[indices + 1]
        y0, y1 = self.y[indices], self.y[indices + 1]

        # Linear interpolation formula (vectorized)
        y_new = 0.5*(y1+y0+(y1-y0)*np.sin(np.pi*((x_new-0.5*(x1+x0))/(x1-x0))))
        return y_new

class LinearSpline:
    def __init__(self, x, y):
        """Initialize with data points."""
        self.x = np.asarray(x)
        self.y = np.asarray(y)
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same length")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("x must be strictly increasing")

    def __call__(self, x_new):
        """Evaluate the spline at new points (vectorized)."""
        x_new = np.asarray(x_new)

        if np.any(x_new < self.x[0]) or np.any(x_new > self.x[-1]):
            raise ValueError("Some x values are out of interpolation range.")

        # Find interval indices
        indices = np.searchsorted(self.x, x_new, side='right') - 1
        indices = np.clip(indices, 0, len(self.x) - 2)  # Keep within valid range

        # Extract x and y values for the found intervals
        x0, x1 = self.x[indices], self.x[indices + 1]
        y0, y1 = self.y[indices], self.y[indices + 1]

        # Linear interpolation formula (vectorized)
        y_new = y0 + ((y1-y0)/(x1-x0))*(x_new-x0)
        return y_new



############################################################################################################

class SGA_Optimization:

    def __init__(self, spin_System, outputFile):
        self.spin_System = spin_System
        self.gamma_angles = [0.0]
        self.vHcs = np.array([0.0]*len(self.spin_System.spins))
        self.vHcs_group = np.arange(len(self.vHcs))
        self.shape_type = 'cartesian'
        self.interpolation_type = 'linear'
        self.optimization_sign = 1.0
        self.adaptive = True
        self.window = 50
        self.t_precision = 8
        self.grad_step = 0.01
        self.symmetry_element = [1]
        self.sample_correction = None
        
        # Load the Python module dynamically
        spec = importlib.util.spec_from_file_location("config", "init_"+self.spin_System.systemName+".py")
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)

        # Assign attributes dynamically
        for key in dir(config):
            if not key.startswith("__"):  # Avoid built-in attributes
                setattr(self, key, getattr(config, key))
                
        module_name = f".Reference.ref_{self.coil}_fit"
        coil_profile = importlib.import_module(module_name, package=__package__)
        self.coil_fits = coil_profile.coil_fits
        self.heading="################"
        self.heading2="---------"
        self.nf = outputFile

        self.coil_weights = self.coil_fits[0]
        if self.sample_correction is not None and len(self.sample_correction) > 0:
            l = len(self.coil_weights)//3
            z_coil = np.abs(self.coil_fits[1][:l, 2]) # DC component of 1H coil
            sample_distribution = self.biexponential_distribution(z_coil, *self.sample_correction)
            w = (self.coil_weights[:l]/np.max(self.coil_weights[:l]))
            rescale_weights = sample_distribution / w # scales the weights to match the sample distribution
            self.coil_weights *= np.concatenate((rescale_weights, rescale_weights, rescale_weights))
            self.coil_weights /= np.sum(self.coil_weights)

        #Set initial time parameters
        self.t_points = np.round(self.base_delta*np.arange(0, 50), decimals=self.t_precision)
        self.t = np.round(self.dt*np.arange(0, int(round(self.t_points[-1]/self.dt))+1), decimals = self.t_precision)
        self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t
        
        self.optimization_progress = [0.0]
        self.origin_spin = self.origin_ops[0][0]

        #New way to make it easier to modify starting and target operators
        self.op_target = [Operator(len(self.spin_System.spins), [self.target_ops[m]]) for m in range(len(self.target_ops))]
        self.op_target = [self.op_target[m]/ExpectationValue(self.op_target[m], self.op_target[m]) for m in range(len(self.target_ops))]
        self.op_origin = [Operator(len(self.spin_System.spins), [self.origin_ops[m]]) for m in range(len(self.origin_ops))]

        self.paramOpt = 0.0
        self.batch_size = 10
        self.sga_assign = []
        self.sga_mask = 0.0
        self.sga_stoch = 1.0
        self.H_k = self.spin_System.H_k
        self.vHcs = np.array(self.vHcs)
        self.vHcs_group = np.array(self.vHcs_group)

        #test variable for debugging
        self.test = 0.0

        if self.adaptive == True:
            self.sampling_index = np.arange(max(self.Ncores, len(self.coil_weights)//6))
            self.adaptive_progress = []
            self.adaptive_max = []
            self.gamma_angles = np.random.choice(np.arange(0, 360, 60), 1)
        elif self.adaptive == False:
            self.sampling_index = np.arange(len(self.coil_weights)//3)
            self.gamma_angles = [0, 120, 240]

        self.param_norm = 1.0

        self.eVal_exponents = np.array([1.0] * len(self.op_target))





    ############# Start function definitions #############

    def biexponential_distribution(self, x, l_edge, l_slope, r_edge, r_slope, offset, exp_1_amp, exp_1_exp, exp_2_amp, exp_2_exp, gauss_amp, gauss_mean, gauss_std):
        """Defines the model used for fitting sample distributions"""
        model = 1
        model *= (0.5*(np.tanh((x-l_edge)/l_slope)+1)) #left edge
        model *= (0.5*(1-np.tanh((x-r_edge)/r_slope))) #right edge
        model *= offset + exp_1_amp*np.exp(exp_1_exp*(x-r_edge)) + exp_2_amp*np.exp(exp_2_exp*(x-r_edge))
        model *= 1-gauss_amp*np.exp(-(x-gauss_mean)**2/(2*gauss_std**2))
        return model

    def reset_times(self, params):
        """Resets the time parameters to a new window, window + 1 already there."""
        new_window = len(params[0])
        self.t_points = np.round(self.base_delta*np.arange(0, new_window), decimals=self.t_precision)
        self.t = np.round(self.dt*np.arange(0, int(round(self.t_points[-1]/self.dt))+1), decimals = self.t_precision)
        self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t

        pass

    def normalize_detectionOps(self):
        """Normalizes the self.op_target operator list"""
        self.op_target = [self.op_target[m]/ExpectationValue(self.op_target[m], self.op_target[m]) for m in range(len(self.op_target))]

    
    def write_Heading(self, n):
        """Heading writer"""
        subHeading=self.heading + f" ArcFlow_{n+1} " + self.heading
        border2 = "".join(["#"]*len(subHeading))
        writeNote(self.nf, "")
        writeNote(self.nf, border2)
        writeNote(self.nf, subHeading)
        writeNote(self.nf, border2)
        writeNote(self.nf, "")
        writeNote(self.nf, f"Target pathway: {self.cascade[n][2]} on spins {self.cascade[n][0]}, {self.cascade[n][1]}")
        writeNote(self.nf, "")
        pass

    def write_preamble(self):

        writeNote(self.nf, "")
    
        mainHeading=self.heading + " ArcFlow "+self.spin_System.systemName+" Optimization " + self.heading
        border="".join(["#" for m in range(len(mainHeading))])
         
        writeNote(self.nf, border)
        writeNote(self.nf, mainHeading)
        writeNote(self.nf, border)
    
        writeNote(self.nf, self.details)
    
        pass

    def write_Output(self, opt_progress, pOpt, status):
        """Writes output, either current or final from optimization."""
        if status == "current":
            writeNote(self.nf, "")  
            writeNote(self.nf, self.heading2 + " Incrementing window forward "+self.heading2)
            writeNote(self.nf, f"Current opt: {opt_progress:.3f}")
            writeNote(self.nf, "")
            writeNote(self.nf, str(pOpt).replace("\n","").replace("\t","").replace("array","np.array"))
            writeNote(self.nf, "")
        elif status == "final":
            writeNote(self.nf, "")    
            writeNote(self.nf, self.heading2+" Optimization Result "+self.heading2)
            writeNote(self.nf, f"Maximum Φ: {opt_progress:.3f}")
            writeNote(self.nf,"")
            writeNote(self.nf, str(pOpt).replace("\n","").replace("\t","").replace("array","np.array"))
        pass

    def shape_rotorModulation(self, rotor_shape):
        """Generates the rotor modulation structure for a shape, from coil fits."""
        out = []
        for m in range(1, 5):
            mod = -np.array([self.coil_fits[m][self.sampling_index[n]][0]*np.sin(rotor_shape + self.coil_fits[m][self.sampling_index[n]][1]) + self.coil_fits[m][self.sampling_index[n]][2] for n in range(len(self.sampling_index))])
            out.append(mod)

        return out

    def shape_distort(self, shape):
        """Distort the shape according to the 3D coil profile"""
        HshapeV = []

        if len(shape)==4:
            for i in range(len(self.sampling_index)):
                scale = self.shape_rotorModulation(self.rotorShape)
                Hshape=[[shape[0][l]*scale[0][i][l]-shape[1][l]*scale[1][i][l],\
                        shape[1][l]*scale[0][i][l]+shape[0][l]*scale[1][i][l],\
                        shape[2][l]*scale[2][i][l]-shape[3][l]*scale[3][i][l],\
                        shape[3][l]*scale[2][i][l]+shape[2][l]*scale[3][i][l],\
                        ] for l in range(len(self.t))]
                HshapeV.append([Hshape, self.rotorShape])
        elif len(shape)==2:
            for i in range(len(self.sampling_index)):
                scale = self.shape_rotorModulation(self.rotorShape)
                Hshape=[[shape[0][l]*scale[0][i][l]-shape[1][l]*scale[1][i][l],\
                        shape[1][l]*scale[0][i][l]+shape[0][l]*scale[1][i][l]\
                        ] for l in range(len(self.t))]
                HshapeV.append([Hshape, self.rotorShape])
    
        return HshapeV

    def shape_param2Hv(self, pOpt, tau = 'noPT'):
        """Calculate the shape from the parameter vector, expands into inhomogeneous set of shapes.
        Output is a list of simulation inputs the length of the inhomogeneous variation."""
        shape_temp = []
        for j in range(len(pOpt)//2):
            if self.interpolation_type == "trig":
                shape_p1 = self.shape_param2shape(pOpt[2*j])
                shape_p2 = self.shape_param2shape(pOpt[2*j+1])
                shape_temp.append(shape_p1)
                shape_temp.append(shape_p2)
            else: #Does a straight-up linear interpolation
                spline_p1 = LinearSpline(self.t_points, pOpt[2*j])
                spline_p2 = LinearSpline(self.t_points, pOpt[2*j+1])
                shape_temp.append(spline_p1(self.t))
                shape_temp.append(spline_p2(self.t))

        #Add phase transient if tau is provided
        if tau != 'noPT':
            shp_h = shape_temp[0] + 1.0j*shape_temp[1]
            shp_c = shape_temp[2] + 1.0j*shape_temp[3]

            self.t = self.dt * np.arange(len(shp_h))
            self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t

            shp_h = np.array([0.0]*1000 + shp_h.tolist() + [0.0]*1000)
            shp_c = np.array([0.0]*1000 + shp_c.tolist() + [0.0]*1000)
            t = self.dt*np.arange(len(shp_h))
            kernel = np.exp(-t/(tau*10**-6))
            G = np.fft.fft(kernel)
            G = G/G[0]
            fft_h = np.fft.ifft(np.fft.fft(shp_h)*G)[1000:-1000]
            fft_c = np.fft.ifft(np.fft.fft(shp_c)*G)[1000:-1000]
            shape_temp = [np.real(fft_h), np.imag(fft_h), np.real(fft_c), np.imag(fft_c)]       

        if self.shape_type == 'cartesian':
            Hshape = self.shape_distort(shape_temp)
        elif self.shape_type == 'apm':
            shape_temp_cart = []
            for j in range(len(pOpt)//2):
                shape_temp_cart.append(shape_temp[2*j]*np.cos(shape_temp[2*j+1]))
                shape_temp_cart.append(shape_temp[2*j]*np.sin(shape_temp[2*j+1]))
            Hshape = self.shape_distort(shape_temp_cart)
        return Hshape
    
    def shape_param2shape(self, param_in):
        """Convert parameter to shape"""
        
        if self.base_delta == self.dt:
            out = param_in

        else:
            if self.interpolation_type == "trig":
                spline = TrigSpline(self.t_points, param_in)
                out = spline(self.t)
            elif self.interpolation_type == "linear":
                spline = LinearSpline(self.t_points, param_in)
                out = spline(self.t)
        
        return out

    def shape_generateSeed(self, T = 120, H_max = 120, C_max = 80):

        delta = self.base_delta * 10**6
        M_points = int(T // delta)
        omega_H_max = 1000 * H_max * np.random.uniform(0.25, 1.0)
        omega_H_shape = np.random.uniform(0, 1, (M_points - 1))
        omega_H = np.array([0] + (omega_H_shape * omega_H_max).tolist() + [0])
        ph_H = np.random.uniform(-np.pi, np.pi, len(omega_H))
        
        omega_C_max = 1000 * C_max * np.random.uniform(0.25, 1.0)
        omega_C_shape = np.random.uniform(0, 1, (M_points - 1))
        omega_C = np.array([0] + (omega_C_shape * omega_C_max).tolist() + [0])
        ph_C = np.random.uniform(-np.pi, np.pi, len(omega_H))

        param_new = np.array([omega_H * np.cos(ph_H), omega_H * np.sin(ph_H), omega_C * np.cos(ph_C), omega_C * np.sin(ph_C)])
        self.paramOpt = param_new
        self.reset_times(self.paramOpt)

        #Run the symmeterization routine
        self.paramOpt = self.shape_symmetrizeShape(self.paramOpt)

        pass

    def shape_symmetrizeShape(self, shape_in):

        #Applies symmetry rule only when it matters
        if len(self.symmetry_element) > 1:

            #normalizes symmetry element to the first element
            self.symmetry_element = np.array(self.symmetry_element, dtype = np.complex128)
            self.symmetry_element /= self.symmetry_element[0]

            param_temp = []
            sym_length = int(len(shape_in[0]) / len(self.symmetry_element))
            for k in range(len(shape_in)):

                #create the symmeterized shape bucket for a single channel
                #the first element of the symmetry always must be 
                param_sym = shape_in[k, :sym_length]

                #iterate through the symmetry elements of the first sym_length nonzero parameters
                for l in range(1, len(self.symmetry_element)):

                    #If the element is periodic
                    if np.real(self.symmetry_element[l]) == self.symmetry_element[l]:
                        
                        if np.real(self.symmetry_element[l-1]) == self.symmetry_element[l-1]:
                            param_sym = np.concatenate((param_sym, self.symmetry_element[l] * shape_in[k, :sym_length]))
                        else:
                            #Accounts for the zero encountered at the end of a reflection
                            param_sym = np.concatenate((param_sym, self.symmetry_element[l] * shape_in[k, 1:sym_length]))

                        #Cap the endpoint with zero
                        if l == (len(self.symmetry_element) - 1):
                            param_sym = np.concatenate((param_sym, np.array([0.0])))

                    #If the element is a reflection
                    else:
                        param_sym = np.concatenate((param_sym, np.imag(self.symmetry_element[l]) * shape_in[k, sym_length::-1]))

                param_temp.append(param_sym)

            param_out = np.real(np.array(param_temp))
        
        else:
            param_out = shape_in
            
        return param_out

    def shape_clip(self, param):
        """Clips the maximum power based on total rf amplitude (x and y component)"""
        if self.shape_type == 'cartesian':
            powers = [np.sqrt(param[2*j]**2 + param[2*j+1]**2) for j in range(len(param)//2)]
            scales = []
            for m in range(len(powers)):
                scales_m = []
                for n in range(len(powers[0])):
                    if powers[m][n] < self.amp_Boundary[m]:
                        scales_m.append(1.0)
                    else:
                        scales_m.append(self.amp_Boundary[m]/powers[m][n])
                scales.append(scales_m)
                scales.append(scales_m)
            
        elif self.shape_type == 'apm':
            powers = [param[2*j] for j in range(len(param)//2)]

            scales = []
            for m in range(len(powers)):
                scales_m = []
                for n in range(len(powers[0])):
                    if powers[m][n] < self.amp_Boundary[m]:
                        scales_m.append(1.0)
                    else:
                        scales_m.append(self.amp_Boundary[m]/powers[m][n])
                scales.append(np.array(scales_m))
                scales.append(0.0*np.array(scales_m)+1)
        
        return np.array(scales)






        

    def sga_pMask(self, p_one=0.5):
        """Creates a binary mask for SGA sampling with first & last element of each row as 0."""
        shape = np.array(self.paramOpt).shape
        M, N = shape  # assuming 2D array
    
        # Total number of ones we want
        # Scales to the length of the symmetry element
        num_ones = round((M * N * p_one)/len(self.symmetry_element))
    
        # Start with all zeros
        mask = np.zeros((M, N), dtype=int)
    
        # Collect eligible positions (skip first and last column)
        if len(self.symmetry_element) == 1:
            j_end = (N - 1)
        else:
            j_end = round(N / len(self.symmetry_element)) + 1
        eligible_positions = [(i, j) for i in range(M) for j in range(1, j_end)]
    
        # Make sure we don't request more ones than available positions
        if num_ones > len(eligible_positions):
            raise ValueError("Too many ones requested given the constraints.")
    
        # Randomly select positions for ones
        chosen_positions = np.random.choice(len(eligible_positions), num_ones, replace=False)
        for idx in chosen_positions:
            i, j = eligible_positions[idx]
            mask[i, j] = 1
    
        mask = np.array(mask)
        mask = np.abs(self.shape_symmetrizeShape(mask))

        return mask


    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate
    # ------------------------------------------------------------------
    def sga_propagate(self, Hv):

        # ------------------------------------------------------------
        # Precompute rotor exponentials
        # ------------------------------------------------------------
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # ensure contiguous (important for BLAS)
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # ------------------------------------------------------------
        # Precompute Hrf
        # ------------------------------------------------------------
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[0][i]) + self.spin_System.Hcs for i in range(len(Hv[0]))],
            dtype=np.complex128,
        )

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        # ------------------------------------------------------------
        # stack rho and targets
        # ------------------------------------------------------------
        rho_t = np.ascontiguousarray(np.stack(self.op_origin))
        op_target = np.ascontiguousarray(np.stack(self.op_target))

        # crystallite weights
        cry_weights = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)

        # vector list as array (important!)
        vectorLv = np.ascontiguousarray(np.array(self.spin_System.vectorLv))

        return sga_propagate_kernel(
            rho_t,
            Hpulse_all,
            rotor_exp,
            self.spin_System.matrixLv,
            vectorLv,
            cry_weights,
            op_target,
            rotor_exp,
            self.dt,
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate
    # ------------------------------------------------------------------
    def sga_propagate_avgProp(self, Hv):

        # ------------------------------------------------------------
        # Precompute rotor exponentials
        # ------------------------------------------------------------
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # ensure contiguous (important for BLAS)
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # ------------------------------------------------------------
        # Precompute Hrf
        # ------------------------------------------------------------
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[0][i]) + self.spin_System.Hcs for i in range(len(Hv[0]))],
            dtype=np.complex128,
        )

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        # ------------------------------------------------------------
        # stack rho and targets
        # ------------------------------------------------------------
        rho_t = np.ascontiguousarray(np.stack(self.op_origin))
        op_target = np.ascontiguousarray(np.stack(self.op_target))

        # crystallite weights
        cry_weights = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)

        # vector list as array (important!)
        vectorLv = np.ascontiguousarray(np.array(self.spin_System.vectorLv))

        return sga_propagate_kernel_propagator(
            rho_t,
            Hpulse_all,
            rotor_exp,
            self.spin_System.matrixLv,
            vectorLv,
            cry_weights,
            op_target,
            rotor_exp,
            self.dt,
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate
    # ------------------------------------------------------------------
    def sga_propagate_trajectory(self, Hv):

        # ------------------------------------------------------------
        # Precompute rotor exponentials
        # ------------------------------------------------------------
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # ensure contiguous (important for BLAS)
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # ------------------------------------------------------------
        # Precompute Hrf
        # ------------------------------------------------------------
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[0][i]) + self.spin_System.Hcs for i in range(len(Hv[0]))],
            dtype=np.complex128,
        )

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        # ------------------------------------------------------------
        # stack rho and targets
        # ------------------------------------------------------------
        rho_t = np.ascontiguousarray(np.stack(self.op_origin))
        op_target = np.ascontiguousarray(np.stack(self.op_target))

        # crystallite weights
        cry_weights = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)

        # vector list as array (important!)
        vectorLv = np.ascontiguousarray(np.array(self.spin_System.vectorLv))

        return sga_propagate_kernel_trajectory(
            rho_t,
            Hpulse_all,
            rotor_exp,
            self.spin_System.matrixLv,
            vectorLv,
            cry_weights,
            op_target,
            rotor_exp,
            self.dt,
            self.eVal_exponents
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate
    # ------------------------------------------------------------------
    def sga_propagate_trajectory_nocry(self, Hv):

        # ------------------------------------------------------------
        # Precompute rotor exponentials
        # ------------------------------------------------------------
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # ensure contiguous (important for BLAS)
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # ------------------------------------------------------------
        # Precompute Hrf
        # ------------------------------------------------------------
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[0][i]) + self.spin_System.Hcs for i in range(len(Hv[0]))],
            dtype=np.complex128,
        )

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        # ------------------------------------------------------------
        # stack rho and targets
        # ------------------------------------------------------------
        rho_t = np.ascontiguousarray(np.stack(self.op_origin))
        op_target = np.ascontiguousarray(np.stack(self.op_target))

        # crystallite weights
        cry_weights = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)

        # vector list as array (important!)
        vectorLv = np.ascontiguousarray(np.array(self.spin_System.vectorLv))

        return sga_propagate_kernel_trajectory_nocry(
            rho_t,
            Hpulse_all,
            rotor_exp,
            self.spin_System.matrixLv,
            vectorLv,
            cry_weights,
            op_target,
            rotor_exp,
            self.dt,
            self.eVal_exponents
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate
    # ------------------------------------------------------------------
    def sga_propagate_slice(self, Hv):

        # ------------------------------------------------------------
        # Precompute rotor exponentials
        # ------------------------------------------------------------
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # ensure contiguous (important for BLAS)
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # ------------------------------------------------------------
        # Precompute Hrf
        # ------------------------------------------------------------
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[0][i]) + self.spin_System.Hcs for i in range(len(Hv[0]))],
            dtype=np.complex128,
        )

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        # ------------------------------------------------------------
        # stack rho and targets
        # ------------------------------------------------------------
        rho_t = np.ascontiguousarray(np.stack(self.op_origin))
        op_target = np.ascontiguousarray(np.stack(self.op_target))

        # crystallite weights
        cry_weights = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)

        # vector list as array (important!)
        vectorLv = np.ascontiguousarray(np.array(self.spin_System.vectorLv))

        return sga_propagate_kernel_slice(
            rho_t,
            Hpulse_all,
            rotor_exp,
            self.spin_System.matrixLv,
            vectorLv,
            cry_weights,
            op_target,
            rotor_exp,
            self.dt,
        )

    def shape_param2ptshape(self, params, tau):
        """Take a parameter vector (full) and output the full shape, given a finite value for the risetime."""
        
        shp = np.array([self.shape_param2shape(params[k]) for k in range(len(params))])
        if self.shape_type == 'apm':
            shp = np.array([shp[0]*np.cos(shp[1]), shp[0]*np.sin(shp[1]), shp[2]*np.cos(shp[3]), shp[2]*np.sin(shp[3])])
            
        if tau != 0.0:
            shp_h = shp[0] + 1.0j*shp[1]
            shp_c = shp[2] + 1.0j*shp[3]
            shp_h = np.array([0.0]*1000 + shp_h.tolist() + [0.0]*1000)
            shp_c = np.array([0.0]*1000 + shp_c.tolist() + [0.0]*1000)
            t = self.dt*np.arange(len(shp_h))
            kernel = np.exp(-t/(tau*10**-6))
            G = np.fft.fft(kernel)
            G = G/G[0]
            fft_h = np.fft.ifft(np.fft.fft(shp_h)*G)[1000:-1000]
            fft_c = np.fft.ifft(np.fft.fft(shp_c)*G)[1000:-1000]
            shp = np.array([np.real(fft_h), np.imag(fft_h), np.real(fft_c), np.imag(fft_c)]).T

        return shp

    def shape_distort_single(self, shape, distortion_index):
        """Distort the shape according to the 3D coil profile"""
        HshapeV = []

        if len(shape)==4:
            i = distortion_index
            scale = self.shape_rotorModulation(self.rotorShape)
            out=[[shape[0][l]*scale[0][i][l]-shape[1][l]*scale[1][i][l],\
                    shape[1][l]*scale[0][i][l]+shape[0][l]*scale[1][i][l],\
                    shape[2][l]*scale[2][i][l]-shape[3][l]*scale[3][i][l],\
                    shape[3][l]*scale[2][i][l]+shape[2][l]*scale[3][i][l],\
                    ] for l in range(len(self.t))]
        elif len(shape)==2:
            i = distortion_index
            scale = self.shape_rotorModulation(self.rotorShape)
            out=[[shape[0][l]*scale[0][i][l]-shape[1][l]*scale[1][i][l],\
                    shape[1][l]*scale[0][i][l]+shape[0][l]*scale[1][i][l]\
                    ] for l in range(len(self.t))]

        return np.array(out)


    def sga_derivative(self, params, tau, distortion_index):
        dt_lie = 2 * self.dt
        comm_pref = 2.0j * np.pi / 12

        rho_t = self.op_origin
        phi = 0.0
        grad = 0.0

        # --- Base waveform ---
        Hv = self.shape_param2ptshape(params, tau)
        Hv = self.shape_distort_single(Hv.T, distortion_index)
        rotor = self.rotorShape

        # --- Precompute rotor exponentials ---
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])

        # --- Precompute Hrf ---
        Hpulse_all = np.array(
            [self.spin_System.Hrf(Hv[i]) + self.spin_System.Hcs for i in range(len(Hv))]
        )

        # ------------------------------------------------------------------------
        # Gradient setup (with Hv_shift caching)
        # ------------------------------------------------------------------------
        nzp = np.argwhere(self.sga_mask != 0)
        nzp = nzp[nzp[:, 1].argsort()]

        gradient_slices = []
        Hv_shift_list = []

        for m in range(len(nzp)):
            shift_m = np.zeros_like(params)
            j, k = nzp[m]
            shift_m[j, k] += self.grad_step

            param_shift = params + shift_m
            Hv_shift = self.shape_param2ptshape(param_shift, tau)
            Hv_shift = self.shape_distort_single(Hv_shift.T, distortion_index)

            Hv_shift_list.append(Hv_shift)

            shift_id = np.sum(np.abs(Hv_shift - Hv), axis=1)
            mask = shift_id > (0.001 * np.max(shift_id))
            grad_pos = np.argwhere(mask).flatten()

            gradient_slices.append(grad_pos[[0, -1]])

        gradient_slices = np.array(gradient_slices)
        gradient_slices = gradient_slices[np.argsort(gradient_slices[:, 0])]

        # enforce even
        for m in range(len(gradient_slices)):
            if gradient_slices[m, 0] % 2 != 0:
                gradient_slices[m, 0] -= 1
            if gradient_slices[m, 1] % 2 != 0:
                gradient_slices[m, 1] += 1

        start_flags = gradient_slices[:, 0]
        end_flags = gradient_slices[:, 1] - 2

        # --- Build lookup dicts ---
        start_dict = {}
        for idx, val in enumerate(start_flags):
            start_dict.setdefault(val, []).append(idx)

        end_dict = {}
        for idx, val in enumerate(end_flags):
            end_dict.setdefault(val, []).append(idx)

        # ========================================================================
        # Gradient calculation
        # ========================================================================
        for cry_m in range(1, len(self.spin_System.cry)):

            rho_term = rho_t.copy()
            lambda_terms = [op.copy() for op in self.op_target]
            grad_cry = [np.zeros_like(params) for _ in range(len(self.op_target))]

            ep = len(Hv) - 1

            matrixLv = self.spin_System.matrixLv.copy()
            vectorLv = self.spin_System.vectorLv[cry_m - 1].copy()

            # --------------------------------------------------------------------
            # Backward propagation
            # --------------------------------------------------------------------
            Hpulse_R = Hpulse_all[ep]
            rotor_R = rotor_exp[ep]

            for m in range(0, ep, 2):
                idxM = ep - m - 1
                idxL = ep - m - 2

                Hpulse_M = Hpulse_all[idxM]
                Hpulse_L = Hpulse_all[idxL]

                rotor_M = rotor_exp[idxM]
                rotor_L = rotor_exp[idxL]

                H_L = rotorHamiltonian(matrixLv, vectorLv, rotor_L) + Hpulse_L
                H_M = rotorHamiltonian(matrixLv, vectorLv, rotor_M) + Hpulse_M
                H_R = rotorHamiltonian(matrixLv, vectorLv, rotor_R) + Hpulse_R

                H_lie = (H_L + 4.0 * H_M + H_R) / 6.0 + comm_pref * Commute(H_L, H_R) * dt_lie

                U_m = mExp(H_lie * dt_lie)

                lambda_terms = [
                    U_m.conj().T @ lambda_terms[l] @ U_m
                    for l in range(len(self.op_target))
                ]

                Hpulse_R = Hpulse_L
                rotor_R = rotor_L

            # --------------------------------------------------------------------
            # Forward propagation
            # --------------------------------------------------------------------
            buckets = [None] * len(nzp)

            Hpulse_L = Hpulse_all[0]
            rotor_L = rotor_exp[0]

            for m in range(0, len(self.t) - 1, 2):

                # ----- Gradient start -----
                if m in start_dict:
                    elements = start_dict[m]

                    W_term_start = rho_term.copy()

                    for w in elements:
                        W_term = W_term_start.copy()
                        Hv_shift = Hv_shift_list[w]

                        gs0, gs1 = gradient_slices[w]

                        Hpulse_L_shift = (
                            self.spin_System.Hrf(Hv_shift[gs0]) + self.spin_System.Hcs
                        )
                        rotor_L_shift = rotor_exp[gs0]

                        for m_shift in range(gs0, gs1 - 1, 2):
                            idxM = m_shift + 1
                            idxR = m_shift + 2

                            Hpulse_M_shift = (
                                self.spin_System.Hrf(Hv_shift[idxM]) + self.spin_System.Hcs
                            )
                            Hpulse_R_shift = (
                                self.spin_System.Hrf(Hv_shift[idxR]) + self.spin_System.Hcs
                            )

                            rotor_M_shift = rotor_exp[idxM]
                            rotor_R_shift = rotor_exp[idxR]

                            H_L_shift = (
                                rotorHamiltonian(matrixLv, vectorLv, rotor_L_shift)
                                + Hpulse_L_shift
                            )
                            H_M_shift = (
                                rotorHamiltonian(matrixLv, vectorLv, rotor_M_shift)
                                + Hpulse_M_shift
                            )
                            H_R_shift = (
                                rotorHamiltonian(matrixLv, vectorLv, rotor_R_shift)
                                + Hpulse_R_shift
                            )

                            H_lie_shift = (
                                (H_L_shift + 4.0 * H_M_shift + H_R_shift) / 6.0
                                + comm_pref * Commute(H_L_shift, H_R_shift) * dt_lie
                            )

                            U_m_shift = mExp(H_lie_shift * dt_lie)

                            W_term = [
                                U_m_shift @ W_term[j] @ U_m_shift.conj().T
                                for j in range(len(W_term))
                            ]

                            Hpulse_L_shift = Hpulse_R_shift
                            rotor_L_shift = rotor_R_shift

                        buckets[w] = W_term

                # ----- Main propagation -----
                idxM = m + 1
                idxR = m + 2

                Hpulse_M = Hpulse_all[idxM]
                Hpulse_R = Hpulse_all[idxR]

                rotor_M = rotor_exp[idxM]
                rotor_R = rotor_exp[idxR]

                H_L = rotorHamiltonian(matrixLv, vectorLv, rotor_L) + Hpulse_L
                H_M = rotorHamiltonian(matrixLv, vectorLv, rotor_M) + Hpulse_M
                H_R = rotorHamiltonian(matrixLv, vectorLv, rotor_R) + Hpulse_R

                H_lie = (H_L + 4.0 * H_M + H_R) / 6.0 + comm_pref * Commute(H_L, H_R) * dt_lie
                U_m = mExp(H_lie * dt_lie)

                rho_term = [
                    U_m @ rho_term[j] @ U_m.conj().T for j in range(len(rho_term))
                ]
                lambda_terms = [
                    U_m @ lambda_terms[j] @ U_m.conj().T
                    for j in range(len(lambda_terms))
                ]

                # ----- Gradient end -----
                if m in end_dict:
                    elements = end_dict[m]

                    for w in elements:
                        j_idx, k_idx = nzp[w]

                        for j in range(len(rho_term)):
                            grad_cry[j][j_idx, k_idx] = (
                                1 / self.grad_step
                            ) * np.real(
                                np.trace(
                                    lambda_terms[j]
                                    @ (buckets[w][j] - rho_term[j])
                                )
                            )

                Hpulse_L = Hpulse_R
                rotor_L = rotor_R

            # ---- observables ----
            B_l = np.real(
                np.array(
                    [
                        ExpectationValue(rho_term[l], self.op_target[l])
                        for l in range(len(self.op_target))
                    ]
                )
            )

            weight = self.spin_System.cry[cry_m][3]
            phi += B_l * weight
            grad += np.array(grad_cry) * weight

        return [phi, grad]


    def hades_opt(self, fraction, tau_coil = np.array([0.5, 0.5]), sigma = 250, alpha = 1000, R_target = 0.5, saveTraj = False):

        start_time = time.time()
        current_time = start_time

        # Clear the output file
        with open(self.nf, "w") as f:
            pass

        start_param = self.paramOpt
        self.write_preamble()
        
        self.t=self.dt*np.arange(0, int(round(self.t_points[-1]/self.dt))+1)
        self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t
        rotor_base = self.rotorShape

        self.paramOpt = np.array(self.paramOpt)
        param_max = self.paramOpt
        np.savetxt(self.nf[:-4]+'_startingParam.txt', self.paramOpt)
        maxVals = np.array([[self.amp_Boundary[n//2]]*len(self.t_points) for n in range(len(self.paramOpt))])

        # invariant data for propagation
        self._rho_t_cached = np.ascontiguousarray(np.stack(self.op_origin))
        self._op_target_cached = np.ascontiguousarray(np.stack(self.op_target))
        self._cry_weights_cached = np.array([c[3] for c in self.spin_System.cry], dtype=np.float64)
        self._vectorLv_cached = np.ascontiguousarray(np.array(self.spin_System.vectorLv))
        self._matrixLv_cached = self.spin_System.matrixLv

        # Set up ADAM parameters
        fraction_actual = fraction
        momentum = np.zeros(self.paramOpt.shape)
        adaptive = np.zeros(self.paramOpt.shape)
        beta_1 = (0.1)**(1/self.local_run)
        beta_2 = 0.99
        epsilon = 10**-8
        bias_t = 1

        tau_opt = tau_coil
        tau_opt_0 = tau_opt

        # --- hyperparameters for alpha controller ---
        beta_R = beta_1                         # Timescale for alpha controller hyperparameter
        eta_alpha = 0.10                        # controller gain
        warmup_batches = self.local_run         # don't adapt alpha before this
        R_min = 1e-8                            # ignore nearly-zero noisy values
        alpha = 0.01 * np.linalg.norm(self.paramOpt)
        alpha_min = alpha / 100.0
        alpha_max = alpha * 100
        self.R_ema = 0.0
        max_up = np.log(1.2)                    # at most 1.7x increase per control step
        max_down = np.log(2)                    # at most 2x decrease per control step
    
        convergence_flag = False
        convergence = 100.0

        refinement_level = 0 # This is the number of times the simulation has been refined
        iteration_start = 0 # Indicates the starting iteration of each refinement level

        if saveTraj:
            os.makedirs(self.nf[:-4] + "_paramTraj", exist_ok=True)

        # buckets for progress
        adaptive_progress = []
        adaptive_max = []
        adaptive_alpha = [alpha]
        R_target_start = R_target

        # Write some useful metrics
        writeNote(self.nf, f"Contact time: {10**6 * self.t[-1]:.0f}")
        writeNote(self.nf, f"Sigma: {sigma}")
        writeNote(self.nf, f"Sampling fraction: {100*fraction_actual:.1f}%")
        
        # control the parallelization parameters
        with parallel_config(backend="loky", n_jobs=self.Ncores, inner_max_num_threads=1):
            with Parallel() as parallel:

                for iterations in range(1000000):

                    if iterations > 0:
                        writeNote(self.nf, "············································")

                    ############################# Initialization + MiniBatch #############################
                    if iterations % self.local_run == 0:

                        # Monitor the center point of the cs grid
                        self.spin_System.Hcs = self.spin_System.calculate_vHcs((0*np.array(self.vHcs)))

                        # Only reset sampling if not initially evaluating a single point
                        if len(self.sampling_index) > 1:
                            self.sampling_index = np.arange(len(self.coil_weights)//6) #reset to full sampling temporarily
                        self.gamma_angles = [0, 120, 240]

                        fx_check = self.hades_solve(self.paramOpt, parallel, tau = tau_opt_0, unit = 'raw')

                        if saveTraj:
                            np.savetxt(self.nf[:-4] + f"_paramTraj/traj_{iterations//self.local_run:04d}.txt", self.paramOpt)

                        # If we find a new optimum:
                        if iterations > 0:
                            if fx_check > adaptive_max[-1]:
                                param_max = self.paramOpt
                                np.savetxt(self.nf[:-4]+'_paramOpt.txt', param_max)

                        if iterations == 0:
                            writeNote(self.nf, f"Starting point: {100*fx_check:.1f}%")
                            opt_start = fx_check #works with refinement_level

                        adaptive_progress.append(fx_check)
                        if len(adaptive_max) == 0:
                            adaptive_max.append(fx_check)
                        else:
                            adaptive_max.append(max(adaptive_max[-1], fx_check))

                        writeNote(self.nf, f"Phi_current (%): {100*adaptive_progress[-1]}")
                        writeNote(self.nf, f"Phi_max (%): {100*adaptive_max[-1]}")
                        current_time = time.time()
                        runtime = current_time - start_time
                        writeNote(self.nf, f"Runtime (s): {runtime:.2f} ({runtime//3600} hr {(runtime-3600*(runtime//3600))//60} min)")

                        # Convergence metrics
                        if len(adaptive_max) > self.global_run:
                        
                            window = max(self.global_run, len(adaptive_max)//3)
                            grad_window = (adaptive_max[-1] - adaptive_max[-window])
                            grad_full = (adaptive_max[-1] - opt_start) #switching to opt_start allows for total improvement to be measured with refinement
                            convergence = 100 * (grad_window/grad_full)
                            convergence_flag = (convergence < self.conv_threshold)

                            # Exit conditions
                            if (convergence_flag):
                                self.paramOpt = param_max
                                np.savetxt(self.nf[:-4]+"_paramOpt.txt", param_max)
                                writeNote(self.nf, "············································")
                                current_time = time.time()
                                runtime = current_time - start_time
                                writeNote(self.nf, f"Phi_max (%): {100*adaptive_max[-1]}")
                                writeNote(self.nf, f"Convergence (%): {convergence:.3f}")
                                writeNote(self.nf, f"Final Runtime: {runtime:.0f} s ({runtime//3600} hr {(runtime-3600*(runtime//3600))//60} min)")
                                writeNote(self.nf, "············································")
                                break
                        
                        writeNote(self.nf, f"Convergence (%): {convergence:.3f}")

                        # Set back to the adaptive sampling, only if not in single mode
                        if len(self.sampling_index) > 1:
                            self.sampling_index = np.arange(max((self.Ncores, len(self.coil_weights)//6))) #sample the first half of the outer layer of the coil every time
                        self.gamma_angles = np.random.choice(np.arange(0, 360, 60), 1)
                        
                        perturbation = 0.5 * np.random.randint(-1, 2, len(self.vHcs_group))
                        vcs_p = np.array([perturbation[self.vHcs_group[j]] for j in range(len(self.vHcs_group))]) * self.vHcs
                        self.spin_System.Hcs = self.spin_System.calculate_vHcs(vcs_p)

                        step_delay = 0 # reset the step delay to avoid penalizing the optimization for changing the sampling points

                        # Ignore the time required to do the check
                        current_time = time.time()
                   
                        # Evaluate the starting point for the current minibatch
                        fx = self.hades_solve(self.paramOpt, parallel, tau = tau_opt, unit = 'raw')

                    ############################# Gradient Calculation #############################
                    self.sga_mask = self.sga_pMask(fraction_actual)
                    
                    # Gradient sampling only done once
                    grad_Delta = np.random.normal(loc = 0.0, scale = 1.0, size=self.paramOpt.shape)
                    grad_Delta = self.shape_symmetrizeShape(grad_Delta)
                    grad_Delta *= self.sga_mask
                    grad_Delta /= np.linalg.norm(grad_Delta)

                    param_shift = self.paramOpt + (sigma) * grad_Delta
                    fx_f = self.hades_solve(param_shift, parallel, tau = tau_opt, unit = 'raw')

                    param_shift = self.paramOpt - (sigma) * grad_Delta
                    fx_b = self.hades_solve(param_shift, parallel, tau = tau_opt, unit = 'raw')

                    grad_fx = ((fx_f - fx_b)/(2 * sigma)) * grad_Delta
                    h_d = (fx_f + fx_b - 2*fx)/(sigma**2)

                    ############################# ADAM Calculation #############################
                    
                    #Calculate momentum and adaptive terms of the full target, used for step
                    momentum = beta_1*momentum + (1-beta_1)*grad_fx
                    adaptive = beta_2*adaptive + (1-beta_2)*(grad_fx**2)
                    momentum_hat = momentum/(1-(beta_1**bias_t)) #bias corrections
                    adaptive_hat = adaptive/(1-(beta_2**bias_t))
                    bias_t += 1
                    step_unscaled = momentum_hat/(np.sqrt(adaptive_hat)+epsilon) #ADAM step, unscaled

                    ######################## Adaptive alpha controller logic #####################
                    if iterations % self.local_run != 0:
                        R = (alpha * h_d) / (np.sqrt(np.sum(adaptive_hat * (grad_Delta**2))) + epsilon)

                        if self.R_ema == 0.0:
                            self.R_ema = R
                        else:
                            self.R_ema = beta_R * self.R_ema + (1 - beta_R) * R

                        if (iterations - iteration_start) >= warmup_batches:
                            
                            if self.R_ema < -R_min:
                                error_log = np.log(R_target / abs(self.R_ema))
                                if error_log > 0:
                                    error_log = np.clip(error_log, 0.0, max_up)
                                else:
                                    error_log = np.clip(error_log, -max_down, 0.0)
                                alpha *= np.exp(eta_alpha * error_log)

                            elif self.R_ema > R_min:
                                alpha *= 0.95

                        alpha = np.clip(alpha, alpha_min, alpha_max)
                        adaptive_alpha.append(alpha)
                        writeNote(self.nf, f"alpha (%): {100 * (alpha * np.linalg.norm(step_unscaled)) / np.linalg.norm(self.paramOpt):.3f}")

                    
                    ############################# Step Evaluation #############################
                    param = self.paramOpt + alpha * step_unscaled #converts back to real parameters
                    param = param * self.shape_clip(param)
                    
                    fx_prev = fx
                    fx = self.hades_solve(param, parallel, tau = tau_opt, unit = 'raw')

                    if fx > fx_prev:
                        self.paramOpt = param
                        step_max = 5
                        for continue_stepping in range(step_max):
                            param = self.paramOpt + alpha * step_unscaled #converts back to real parameters
                            param = param * self.shape_clip(param)
                            
                            fx_new = self.hades_solve(param, parallel, tau = tau_opt, unit = 'raw')

                            if fx_new < fx:
                                writeNote(self.nf, f"Total steps: {continue_stepping + 1:.1f}")
                                break
                            else:
                                self.paramOpt = param
                                fx = fx_new

                            if continue_stepping == step_max-1:
                                writeNote(self.nf, f"Total steps: {continue_stepping + 2:.1f}")

                    #Halve the step and go with that
                    elif fx_prev < fx:

                        param = self.paramOpt + (alpha/2) * step_unscaled #converts back to real parameters
                        param = param * self.shape_clip(param)
                        
                        fx = self.hades_solve(param, parallel, tau = tau_opt, unit = 'raw')

                        self.paramOpt = param
                        writeNote(self.nf, f"Total steps: {0.5:.1f}")


                    ############################# Optimization logic #############################
                    
                    last_time = current_time
                    current_time = time.time()
                    iteration_time = current_time - last_time
                    writeNote(self.nf, f"Split (s): {iteration_time:.3f}")
                    

                pass


    def hades_solve(self, params, f_parallel, tau = [0.5, 0.5], simAvg = True, appendPulse = False, unit = 'percent'):
        """Simple direct solver that outputs both beta and pi. Inputs the shape parameter, resets the times to be matched to the shape, 
        and has an option to choose the coil averaging mode."""

        self.reset_times(params)
        rotor_base = self.rotorShape

        if unit == 'percent':
            s = 100.0
        elif unit == 'raw':
            s = 1.0
        
        tau_check = np.sum(tau)
        phi_gamma = 0.0
        for gamma_shift in range(len(self.gamma_angles)):
            
            # In the absence of phase transients, uses time-slicing methods
            if tau_check == 0.0:
                self.rotorShape = rotor_base + self.gamma_angles[gamma_shift]*(np.pi/180)
                shape = self.shape_param2Hv(params)

                # Sends to hades_propagate_slice method if averaging over coil
                if len(shape) > 0:
                    # Parallelizes over the coil volume
                    job = f_parallel(delayed(self.hades_propagate_slice)(shape[i]) for i in range(len(shape)))
                    phi_gamma += (1/len(self.gamma_angles))*np.array(job)
                
                elif len(shape) == 0:
                    # Parallelizes over the crystallites
                    job = f_parallel(delayed(self.hades_propagate_singleSlice)(shape[0], i) for i in range(1, len(self.spin_System.cry)))
                    phi_gamma += (1/len(self.gamma_angles))*np.array(job)
            
            else:
                self.reset_times(params)
                self.rotorShape = rotor_base + self.gamma_angles[gamma_shift]*(np.pi/180)
                
                shp = np.array([self.shape_param2shape(params[k]) for k in range(len(params))])
                
                shp_complex = np.array([shp[2*m] + 1.0j*shp[2*m+1] for m in range(len(self.paramOpt)//2)])

                if appendPulse == True:

                    shp_complex = np.array([appendPulse[m][0] + shp_complex[m].tolist() + appendPulse[m][1] for m in range(len(shp_complex))])
                    
                    self.t = self.dt * np.arange(len(shp_complex[0]))
                    self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t
                
                shp_complex = np.array([[0.0]*1000 + shp_complex[m].tolist() + [0.0]*1000 for m in range(len(shp_complex))])
                t = self.dt*np.arange(len(shp_complex[0]))
                
                shp_pt = []
                for m in range(len(shp_complex)):

                    kernel = np.exp(-t/(tau[m]*10**-6))
                    G = np.fft.fft(kernel)
                    G = G/G[0]
                    fft_out = np.fft.ifft(np.fft.fft(shp_complex[m])*G)[1000:-1000]

                    shp_pt.append(np.real(fft_out))
                    shp_pt.append(np.imag(fft_out))

                shape = self.shape_distort(shp_pt)

                if len(shape) > 0:
                    # Parallelizes over the coil volume
                    job = f_parallel(delayed(self.hades_propagate)(shape[i]) for i in range(len(shape)))
                    phi_gamma += (1/len(self.gamma_angles))*np.array(job)

                elif len(shape) == 0:
                    # Parallelizes over the crystallites
                    job = f_parallel(delayed(self.hades_propagate_single)(shape[0], i) for i in range(1, len(self.spin_System.cry)))
                    phi_gamma += (1/len(self.gamma_angles))*np.array(job)

        if simAvg == True:
            phi = s*np.sum([phi_gamma[j]*self.coil_weights[self.sampling_index[j]] for j in range(len(self.sampling_index))], axis=0)
            phi /= np.sum(self.coil_weights[:int(len(self.coil_weights)//6)]) #leaves the weighting of phi unchanged as the mini-batch changes

            if self.targetF == 'se':
                #out = (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5 - np.abs(np.abs(phi[0])-np.abs(phi[1])))
                phi_temp = np.abs(phi)
                out = 0.5 * (phi_temp[0] + phi_temp[1]) - 0.25 * (np.abs(phi_temp[0] - phi_temp[1]) + phi_temp[2] + phi_temp[3])
            
            elif self.targetF == 'mag':
                out = (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5)
            
            elif self.targetF == 'both':
                out = [(np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5 - np.abs(np.abs(phi[0])-np.abs(phi[1]))), (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5)]

            elif self.targetF == 'x_mag' or self.targetF == 'single':
                out = np.abs(phi[0])
            
            elif self.targetF == 'x':
                out = phi[0]
            
            elif self.targetF == 'xy':
                out = phi
    
        elif simAvg == False:
            out = phi_gamma

        return out

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate_kernel
    # Intended for general use with full coil evaluation
    # ------------------------------------------------------------------
    def hades_propagate(self, Hv):

        # --- rotor exponentials ---
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # --- Hrf (preallocate + fill loop) ---
        Hv0 = Hv[0]
        n = len(Hv0)

        # infer shape from Hcs
        dim0, dim1 = self.spin_System.Hcs.shape

        Hpulse_all = np.empty((n, dim0, dim1), dtype=np.complex128)

        for i in range(n):
            Hpulse_all[i] = self.spin_System.Hrf(Hv0[i]) + self.spin_System.Hcs

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        return sga_propagate_kernel(
            self._rho_t_cached,
            Hpulse_all,
            rotor_exp,
            self._matrixLv_cached,
            self._vectorLv_cached,
            self._cry_weights_cached,
            self._op_target_cached,
            rotor_exp,
            self.dt,
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate_kernel_slice
    # Time-slicing for use when no coil risetime included
    # ------------------------------------------------------------------
    def hades_propagate_slice(self, Hv):

        # --- rotor exponentials ---
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # --- Hrf (preallocate + fill loop) ---
        Hv0 = Hv[0]
        n = len(Hv0)

        # infer shape from Hcs
        dim0, dim1 = self.spin_System.Hcs.shape

        Hpulse_all = np.empty((n, dim0, dim1), dtype=np.complex128)

        for i in range(n):
            Hpulse_all[i] = self.spin_System.Hrf(Hv0[i]) + self.spin_System.Hcs

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        return sga_propagate_kernel_slice(
            self._rho_t_cached,
            Hpulse_all,
            rotor_exp,
            self._matrixLv_cached,
            self._vectorLv_cached,
            self._cry_weights_cached,
            self._op_target_cached,
            self.t,
            self.dt,
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate_kernel_single
    # Parallelized over the cystallites, as only one Hv will be evaluated
    # ------------------------------------------------------------------
    def hades_propagate_single(self, Hv, cry_m):

        # --- rotor exponentials ---
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # --- Hrf (preallocate + fill loop) ---
        Hv0 = Hv[0]
        n = len(Hv0)

        # infer shape from Hcs
        dim0, dim1 = self.spin_System.Hcs.shape

        Hpulse_all = np.empty((n, dim0, dim1), dtype=np.complex128)

        for i in range(n):
            Hpulse_all[i] = self.spin_System.Hrf(Hv0[i]) + self.spin_System.Hcs

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        return sga_propagate_kernel_single(
            self._rho_t_cached,
            Hpulse_all,
            rotor_exp,
            self._matrixLv_cached,
            self._vectorLv_cached,
            self._cry_weights_cached,
            self._op_target_cached,
            self.t,
            self.dt,
            cry_m,
        )

    # ------------------------------------------------------------------
    # Utilizes compiled version of sga_propagate_kernel_single_slice
    # Parallelized over the cystallites, time-slicing variant
    # ------------------------------------------------------------------
    def hades_propagate_singleSlice(self, Hv, cry_m):

        # --- rotor exponentials ---
        rotor = Hv[1]
        a_vals = np.arange(-2, 3)
        rotor_exp = np.exp(1.0j * rotor[:, None] * a_vals[None, :])
        rotor_exp = np.ascontiguousarray(rotor_exp, dtype=np.complex128)

        # --- Hrf (preallocate + fill loop) ---
        Hv0 = Hv[0]
        n = len(Hv0)

        # infer shape from Hcs
        dim0, dim1 = self.spin_System.Hcs.shape

        Hpulse_all = np.empty((n, dim0, dim1), dtype=np.complex128)

        for i in range(n):
            Hpulse_all[i] = self.spin_System.Hrf(Hv0[i]) + self.spin_System.Hcs

        Hpulse_all = np.ascontiguousarray(Hpulse_all)

        return sga_propagate_kernel_singleSlice(
            self._rho_t_cached,
            Hpulse_all,
            rotor_exp,
            self._matrixLv_cached,
            self._vectorLv_cached,
            self._cry_weights_cached,
            self._op_target_cached,
            self.t,
            self.dt,
            cry_m,
        )


    def lvnSolve(self, params, tau = [0.5, 0.5], simAvg = True, appendPulse = False, unit = 'percent', trajectory = False, avgProp = False, cryAvg = True):
    
        """Simple direct solver that outputs both beta and pi. Inputs the shape parameter, resets the times to be matched to the shape, 
        and has an option to choose the coil averaging mode."""

        if avgProp == False:
            if unit == 'percent':
                s = 100.0
            elif unit == 'raw':
                s = 1.0
        elif avgProp == True:
            s = 1.0
        
        single_shape = False
        phi_gamma = 0.0
        for gamma_shift in range(len(self.gamma_angles)):
            
            # Swaps to a rank-3 object to run multiple shapes at once
            if len(params.shape) == 2:
                params = params[None]
                single_shape = True

            shape_bucket = []

            for shape_idx in range(len(params)):

                self.reset_times(params[shape_idx])
                self.rotorShape = self.rotorShape + self.gamma_angles[gamma_shift]*(np.pi/180)

                shp = np.array([self.shape_param2shape(params[shape_idx, k]) for k in range(len(params[shape_idx]))])
                
                shp_complex = np.array([shp[2*m] + 1.0j*shp[2*m+1] for m in range(len(params[shape_idx])//2)])
                
                if appendPulse == True:

                    shp_complex = np.array([appendPulse[m][0] + shp_complex[m].tolist() + appendPulse[m][1] for m in range(len(shp_complex))])
                    
                    self.t = self.dt * np.arange(len(shp_complex[0]))
                    self.rotorShape = 2.0*np.pi*self.spin_System.rotorFreq*self.t
                
                shp_complex = np.array([[0.0]*1000 + shp_complex[m].tolist() + [0.0]*1000 for m in range(len(shp_complex))])
                t = self.dt*np.arange(len(shp_complex[0]))
                
                shp_pt = []
                for m in range(len(shp_complex)):
                    if np.sum(tau) > 0:
                        kernel = np.exp(-t/(tau[m]*10**-6))
                        G = np.fft.fft(kernel)
                        G = G/G[0]
                        fft_out = np.fft.ifft(np.fft.fft(shp_complex[m])*G)[1000:-1000]
                    else:
                        fft_out = np.fft.ifft(np.fft.fft(shp_complex[m]))[1000:-1000]
                    shp_pt.append(np.real(fft_out))
                    shp_pt.append(np.imag(fft_out))

                shape_indv = self.shape_distort(shp_pt)

                # accumulate the shapes
                shape_bucket += shape_indv.copy()
            
            if np.sum(tau) > 0:
                if trajectory == False:
                    if avgProp == False:
                        job=Parallel(n_jobs=self.Ncores)(delayed(self.sga_propagate)(shape_bucket[i]) for i in range(len(shape_bucket)))
                    elif avgProp == True:
                        job=Parallel(n_jobs=self.Ncores)(delayed(self.sga_propagate_avgProp)(shape_bucket[i]) for i in range(len(shape_bucket)))
                elif trajectory == True:
                    if cryAvg == True:
                        if len(shape_bucket) > 1:
                            job=Parallel(n_jobs=self.Ncores)(delayed(self.sga_propagate_trajectory)(shape_bucket[i]) for i in range(len(shape_bucket)))
                        else:
                            job = self.sga_propagate_trajectory(shape_bucket[0])
                    elif cryAvg == False:
                        job=Parallel(n_jobs=self.Ncores)(delayed(self.sga_propagate_trajectory_nocry)(shape_bucket[i]) for i in range(len(shape_bucket)))
            else:
                job=Parallel(n_jobs=self.Ncores)(delayed(self.sga_propagate_slice)(shape_bucket[i]) for i in range(len(shape_bucket)))
            phi_gamma += (1/len(self.gamma_angles))*np.array(job)

        if single_shape:
            phi_gamma = phi_gamma[None]
        c_weights = np.array([self.coil_weights[self.sampling_index[j]] for j in range(len(self.sampling_index))])
        c_weights /= np.sum(c_weights)

        if simAvg  == True:

            phi = s * np.array([np.sum([phi_gamma[k, j]*c_weights[j] for j in range(len(self.sampling_index))], axis=0) for k in range(len(phi_gamma))])
            phi = phi.T #transpose restructures so the first index is the normal one

            if self.targetF == 'se':
                out = (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5 - np.abs(np.abs(phi[0])-np.abs(phi[1])))
            
            elif self.targetF == 'mag':
                out = (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5)
            
            elif self.targetF == 'both':
                out = [(np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5 - np.abs(np.abs(phi[0])-np.abs(phi[1]))), (np.sqrt(2)**-1)*((phi[0]**2 + phi[1]**2)**0.5)]

            elif self.targetF == 'x_mag' or self.targetF == 'single':
                out = np.abs(phi[0])
            
            elif self.targetF == 'x':
                out = phi[0]
            
            elif self.targetF == 'xy':
                out = phi

            out = out.T
    
        if simAvg == False:
            out = s * phi_gamma

        # this outputs then the normal single-shape output
        if single_shape:
            out = out[0]

        return out
    
