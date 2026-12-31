# CCSD(T): the hydrogenation energy of ethylene, C2H4 + H2 -> C2H6
#
# Coupled cluster with single and double excitations and perturbative triples is the usual reference for other methods.
# The cost grows with the seventh power of the size of the molecule. Frozen natural orbitals reduce it: virtual orbitals that
# contribute next to nothing are left out, and MP2 accounts for what is missing.
from pyfock import Basis, CCSD, DFT, Mol

ethylene = [['C', 0.0, 0.0, 0.665], ['C', 0.0, 0.0, -0.665], ['H', 0.0, 0.923, 1.238], ['H', 0.0, -0.923, 1.238],
            ['H', 0.0, 0.923, -1.238], ['H', 0.0, -0.923, -1.238]]
hydrogen = [['H', 0.0, 0.0, 0.0], ['H', 0.0, 0.0, 0.743]]
ethane = [['C', 0.0, 0.0, 0.765], ['C', 0.0, 0.0, -0.765],
          ['H', 1.0185, 0.0, 1.163], ['H', -0.50925, 0.88205, 1.163], ['H', -0.50925, -0.88205, 1.163],
          ['H', -1.0185, 0.0, -1.163], ['H', 0.50925, 0.88205, -1.163], ['H', 0.50925, -0.88205, -1.163]]

energies = []
for atoms in [ethylene, hydrogen, ethane]:
    mol = Mol(atoms=atoms)
    basis = Basis(mol, {'all': Basis.load(mol=mol, basis_name='def2-TZVP')})

    hf = DFT(mol, basis, xc='HF', ncores=4)
    hf.scf()

    cc = CCSD(hf, triples=True)       # triples=False: CCSD
    cc.fno_threshold = 1e-5           # comment this line out to keep all virtual orbitals
    energies.append(cc.run())

print('Hydrogenation energy (kcal/mol):', (energies[2] - energies[0] - energies[1]) * 627.5095)
