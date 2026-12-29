"""Optional independent Qiskit or Cirq check of the exported QASM angles.

Local only. Use '--engine qiskit' with qiskit, or '--engine cirq' with cirq-core.
No account is accessed. The standard-library experiments do not require either.
"""

import argparse
import json
from pathlib import Path


def check(q, engine):
    if engine == "qiskit":
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
    else:
        import cirq
    error = 0
    for c in q["circuits"]:
        a, b = c["angles"]
        if engine == "qiskit":
            qc = QuantumCircuit(2)
            qc.h(0)
            qc.cx(0, 1)
            qc.ry(-a, 0)
            qc.ry(-b, 1)
            probabilities = Statevector.from_instruction(qc).probabilities()
        else:
            x, y = cirq.LineQubit.range(2)
            qc = cirq.Circuit(cirq.H(x), cirq.CNOT(x, y), cirq.ry(-a)(x), cirq.ry(-b)(y))
            amplitudes = cirq.final_state_vector(qc, qubit_order=[y, x], dtype=complex)
            probabilities = abs(amplitudes) ** 2
        error = max(
            error, max(abs(float(p) - v) for p, v in zip(probabilities, c["ideal_probabilities"]))
        )
    if error > 1e-10:
        raise ValueError("probability check failed")
    return {"engine": engine, "max_error": error, "settings": len(q["circuits"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--engine", choices=["qiskit", "cirq"], required=True)
    args = parser.parse_args()
    print(check(json.loads(args.plan.read_text()), args.engine))
