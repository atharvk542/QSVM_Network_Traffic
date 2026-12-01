"""
Generates quantikz source for the paper's circuit diagram (Fig. 1: one
layer of the data-reuploading map).

Matches DataReuploadingMap.encode() in qsvm_kernel.py exactly:
  H (all qubits, once)
  per layer:
    RX, RY, RZ (trainable) on each qubit, in that order
    RZ(x*alpha), RX(x*alpha) (data-encoding) on each qubit, in that order
    CNOT entanglement -- circular by default: linear chain (q, q+1) plus
    a closing wraparound CNOT (n_qubits-1, 0)

Draws n_layers=1 for readability; caption should note "repeated x3".
"""

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

n_qubits, n_layers = 6, 1

# Symbolic parameters -- same symbol reused across qubits/gates is standard
# for architecture diagrams (distinguishes gate *role*, not each of the 18
# distinct trained values, which would be unreadable at this scale).
theta_x = Parameter(r'\theta_X')
theta_y = Parameter(r'\theta_Y')
theta_z = Parameter(r'\theta_Z')
x_alpha = Parameter(r'x\alpha')

qc = QuantumCircuit(n_qubits)
qc.h(range(n_qubits))

for _ in range(n_layers):
    # Trainable rotations
    for q in range(n_qubits):
        qc.rx(theta_x, q)
        qc.ry(theta_y, q)
        qc.rz(theta_z, q)
    # Data-encoding rotations (same angle on both, matching encode())
    for q in range(n_qubits):
        qc.rz(x_alpha, q)
        qc.rx(x_alpha, q)
    # Circular entanglement: linear chain + closing wraparound CNOT
    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    qc.cx(n_qubits - 1, 0)

latex_src = qc.draw(output="latex_source")
print(latex_src)