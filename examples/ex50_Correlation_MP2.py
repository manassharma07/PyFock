# MP2: the binding energy of the water dimer
#
# Second-order Moller-Plesset perturbation theory adds the correlation of the electrons to a Hartree-Fock calculation, at a cost
# that is hardly noticeable for small molecules. The integrals are density-fitted, and the core orbitals are frozen.
from pyfock import Basis, DFT, MP2, Mol

basis_name = 'def2-TZVP'
# basis_name = 'def2-SVP'
# basis_name = 'def2-QZVP'

energies = []
for geometry in ['h2o_dimer.xyz', 'h2o_dimer_water1.xyz', 'h2o_dimer_water2.xyz']:
    mol = Mol(coordfile=geometry)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name=basis_name)})

    hf = DFT(mol, basis, xc='HF', ncores=4)
    hf.scf()

    mp2 = MP2(hf)
    energies.append(mp2.run())
    # Spin-component scaled MP2: hf.Total_energy + mp2.E_scs

print('Binding energy (kcal/mol):', (energies[0] - energies[1] - energies[2]) * 627.5095)
