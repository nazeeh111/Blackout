"""Optional adapters. Importing Blackout never imports a quantum SDK."""

from __future__ import annotations

from .circuits import Circuit, locals_of


def to_qiskit(circuit, values=None, *, measure=False):
    """Build a Qiskit circuit using only standard executable basis gates."""
    from qiskit import QuantumCircuit

    return QuantumCircuit.from_qasm_str(circuit.qasm(values, measure=measure))


def apply_pennylane(circuit, values=None):
    """Queue unitaries in an existing QNode. Tensor parameters keep their gradient."""
    import pennylane as qml

    if values is None:
        values = ()
    if isinstance(values, dict):
        if set(values) != set(circuit.names):
            raise ValueError("Expected all named parameters")
        values = [values[n] for n in circuit.names]
    if len(values) != len(circuit.names):
        raise ValueError("Wrong number of parameters")
    for g in circuit.gates:
        if g.name == "cx":
            qml.CNOT(wires=g.wires)
        elif g.name == "h":
            qml.Hadamard(wires=g.wires[0])
        elif g.name in ("x", "y", "z"):
            getattr(qml, "Pauli" + g.name.upper())(wires=g.wires[0])
        else:
            angle = g.angle if g.index < 0 else values[g.index]
            qml.PauliRot(angle, "".join(k for _, k in locals_of(g.word)), wires=g.wires)


def _lower(out, name, wires, params):
    if name in ("barrier", "id"):
        return
    if name in ("cx", "cz", "h", "x", "y", "z") and not params:
        getattr(out, name)(*wires)
    elif name in ("rx", "ry", "rz", "rxx", "ryy", "rzz", "rzx") and len(params) == 1:
        letters = name[1:].upper()
        out.rot(" ".join(f"{k}{i}" for k, i in zip(letters, wires, strict=True)), params[0])
    elif name in ("s", "sdg", "t", "tdg") and not params:
        from math import pi

        k = {"s": 0.5, "sdg": -0.5, "t": 0.25, "tdg": -0.25}
        out.rot("Z" + str(wires[0]), k[name] * pi)
    else:
        raise ValueError(f"Unsupported instruction {name!r}. Decompose to Pauli rotations, CX and H.")


def from_qiskit(qc):
    """Read an unmeasured QuantumCircuit. Never silently drop a control or noise operation."""
    from qiskit.circuit import Parameter

    out = Circuit(qc.num_qubits)
    for instruction in qc.data:
        op = instruction.operation
        if instruction.clbits or getattr(op, "condition", None) is not None:
            raise ValueError("Classical controls and measurements are not supported")
        params = []
        for value in op.params:
            if isinstance(value, Parameter):
                params.append(value.name)
            elif getattr(value, "parameters", None):
                raise ValueError("Bind expressions first or use a single named parameter")
            else:
                params.append(float(value))
        _lower(out, op.name, [qc.find_bit(q).index for q in instruction.qubits], params)
    return out


def from_pennylane(tape, *, wires=None, trainable=None):
    """Map (operation index, argument index) to parameter names. Others are frozen."""
    mapping = {} if trainable is None else dict(trainable)
    wire_list = list(tape.wires)
    if not all(type(i) is int and i >= 0 for i in wire_list):
        raise ValueError("Use zero-based integer wires")
    out = Circuit(wires if wires is not None else 1 + max(wire_list, default=0))
    aliases = {
        "CNOT": "cx",
        "Hadamard": "h",
        "IsingXX": "rxx",
        "IsingYY": "ryy",
        "IsingZZ": "rzz",
        "PauliX": "x",
        "PauliY": "y",
        "PauliZ": "z",
        "Identity": "id",
    }
    for i, op in enumerate(tape.operations):
        q = list(op.wires)
        args = []
        for j, v in enumerate(op.parameters):
            if (i, j) in mapping:
                args.append(mapping.pop((i, j)))
            else:
                args.append(float(v))
        if op.name == "PauliRot":
            symbols = op.hyperparameters["pauli_word"]
            out.rot(" ".join(a + str(w) for a, w in zip(symbols, q, strict=True) if a != "I"), args[0])
        else:
            _lower(out, aliases.get(op.name, op.name.lower()), q, args)
    if mapping:
        raise ValueError("Missing operation or argument for a named parameter")
    return out


def torch_loss(objective):
    """Return a first-order PyTorch scalar loss, with an analytic CPU backward pass."""
    import torch
    from torch.autograd.function import once_differentiable

    class _Offline(torch.autograd.Function):
        @staticmethod
        def forward(ctx, theta):
            if not theta.is_floating_point() or theta.ndim != 1:
                raise ValueError("Pass a one-dimensional real parameter tensor")
            value, gradient = objective.value_and_grad(
                theta.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            ctx.save_for_backward(torch.as_tensor(gradient, dtype=theta.dtype, device=theta.device))
            return theta.new_tensor(value)

        @staticmethod
        @once_differentiable
        def backward(ctx, delta):
            (grad,) = ctx.saved_tensors
            return delta * grad

    return _Offline.apply
