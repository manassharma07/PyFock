# Evaluating an exchange-correlation functional at given densities
#
# XC.func_compute(funcid, rho) evaluates the LDA functional with LibXC number funcid with PyFock's own
# implementation and returns the energy per particle and the potential. GGAs and meta-GGAs also take
# sigma = |grad rho|^2 and tau. The comparison with LibXC needs pylibxc (pip install pylibxc).
import numpy as np
import pylibxc

from pyfock import XC

funcid = 1     # LDA_X, Slater exchange
# funcid = 7   # LDA_C_VWN
# funcid = 9   # LDA_C_PZ

rho = np.array([1.0, 2.0, 3.0])

energy_density, potential = XC.func_compute(funcid, rho, use_gpu=False)
print('PyFock: energy per particle', energy_density, ' potential', potential)

libxc = pylibxc.LibXCFunctional(funcid, 'unpolarized').compute({'rho': rho})
print('LibXC:  energy per particle', libxc['zk'].ravel(), ' potential', libxc['vrho'].ravel())
