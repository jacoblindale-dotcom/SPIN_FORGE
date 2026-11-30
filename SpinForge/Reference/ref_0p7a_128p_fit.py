import numpy as np
import os

try:
    from importlib.resources import files
    base = files('SpinForge.Reference')
    get_path = lambda name: base.joinpath(name)
except (ImportError, TypeError, AttributeError):
    # Fallback for editable installs or older environments
    base_dir = os.path.dirname(__file__)
    get_path = lambda name: os.path.join(base_dir, name)

w_fit  = np.loadtxt(get_path('ref_0p7a_128p_weights.txt'))
hx_fit = np.loadtxt(get_path('ref_0p7a_128p_Hxfit.txt'))
hy_fit = np.loadtxt(get_path('ref_0p7a_128p_Hyfit.txt'))
cx_fit = np.loadtxt(get_path('ref_0p7a_128p_Cxfit.txt'))
cy_fit = np.loadtxt(get_path('ref_0p7a_128p_Cyfit.txt'))

coil_fits = [w_fit, hx_fit, hy_fit, cx_fit, cy_fit]
