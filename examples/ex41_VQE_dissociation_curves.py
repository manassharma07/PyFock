# Dissociation curve from VQE with PennyLane, on PyFock's Hartree-Fock integrals: H2 or LiH
#
# At every bond length PyFock computes the Hartree-Fock orbitals and the integrals in their basis
# (pyfock_hf_quantities from ex40), and PennyLane minimizes the UCCSD energy. The optimized parameters of
# one bond length are the starting point of the next. Needs: pip install pennylane matplotlib
import os
from contextlib import redirect_stderr, redirect_stdout

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from ex40_VQE_PennyLane import pyfock_hf_quantities

molecule, symbols, bond_lengths = 'H2', ['H', 'H'], np.linspace(0.3, 3.5, 45)
# molecule, symbols, bond_lengths = 'LiH', ['Li', 'H'], [1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.2, 2.6, 3.0, 4.0]


def vqe_energy(data, params=None, max_iter=200, conv_tol=1e-7, verbose=False):
    print(data["hf_energy"])
    print(data["core_constant"])
    print(data["electrons"])
    print(data["qubits"])
    fermionic_h = qml.qchem.fermionic_observable(
        data["core_constant"], data["one_mo"], data["two_mo"]
    )
    hamiltonian = qml.qchem.qubit_observable(fermionic_h, mapping="jordan_wigner")

    electrons = data["electrons"]
    qubits = data["qubits"]
    hf_state = qml.qchem.hf_state(electrons, qubits)
    singles, doubles = qml.qchem.excitations(electrons, qubits)
    s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)

    dev = qml.device("lightning.qubit", wires=qubits)

    @qml.qnode(dev)
    def circuit(theta):
        qml.UCCSD(
            theta, wires=range(qubits), s_wires=s_wires, d_wires=d_wires, init_state=hf_state
        )
        return qml.expval(hamiltonian)

    if params is None:
        params = pnp.zeros(len(singles) + len(doubles))
    else:
        params = pnp.array(params, requires_grad=True)

    opt = qml.AdagradOptimizer(stepsize=0.1)
    energy = circuit(params)
    for step in range(max_iter):
        params, energy = opt.step_and_cost(circuit, params)
        if verbose:
            print(f"Step {step+1:2d}: Energy = {energy:.12f} Ha")
        if step and abs(energy - prev_energy) < conv_tol:
            break
        prev_energy = energy

    return float(energy), np.array(params, dtype=float)


energies = []
params = None
for r in bond_lengths:
    coordinates = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
    with open(os.devnull, "w", encoding="utf-8") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        data = pyfock_hf_quantities(symbols, coordinates, basis_name="sto-3g")
    energy, params = vqe_energy(data, params=params, verbose=True)
    energies.append(energy)
    print(f"R = {r:5.2f} A   E_VQE = {energy: .10f} Ha")

energies = np.array(energies)
i_min = int(np.argmin(energies))
r_eq = bond_lengths[i_min]
e_eq = energies[i_min]
binding_energy = energies[-1] - e_eq

print(f"\nEquilibrium bond length: {r_eq:.3f} A")
print(f"Minimum VQE energy:      {e_eq:.10f} Ha")
print(f"Binding energy:          {binding_energy:.10f} Ha  (relative to largest R)")
print(f"Binding energy:          {binding_energy * 627.509474:.4f} kcal/mol")

plt.plot(bond_lengths, energies, "o-", label="VQE")
plt.axvline(r_eq, color="black", linestyle="--", linewidth=1)
plt.xlabel(f"{symbols[0]}-{symbols[1]} bond length (A)")
plt.ylabel("Energy (Hartree)")
plt.title(f"{molecule} dissociation curve from PyFock integrals + PennyLane VQE")
plt.legend()
plt.tight_layout()
plt.savefig(f"ex41_VQE_dissociation_curve_{molecule}.png", dpi=200)
plt.show()
