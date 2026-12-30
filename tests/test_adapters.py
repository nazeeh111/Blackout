"""Actual optional packages on CPU. The SDK CI lane forbids skips."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import CertificateLoss, Circuit, Lab, Shadows
from blackout.integrations import from_pennylane, from_qiskit


def available(name):
    ok = importlib.util.find_spec(name) is not None
    if not ok and os.environ.get("BLACKOUT_SDK_TESTS") == "required":
        raise RuntimeError(f"Install the {name} extra to run the SDK tests")
    return ok


def template():
    return Circuit(2).h(0).rx(1, "a").cx(0, 1).rot("Z0 X1", "b").rot("Y0 Z1", "a")


@unittest.skipUnless(available("qiskit"), "Qiskit extra")
class TestQiskit(unittest.TestCase):
    def test_round_trip(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.quantum_info import Operator

        a, b = Parameter("a"), Parameter("b")
        qc = QuantumCircuit(3)
        qc.h(1)
        qc.cx(1, 0)
        qc.rzx(a, 1, 0)
        qc.ry(b, 2)
        qc.cz(2, 1)
        qc.rxx(a, 1, 2)
        qc.ryy(b, 0, 2)
        qc.rzz(0.21, 0, 1)
        qc.sdg(0)
        qc.t(2)
        actual = from_qiskit(qc)
        self.assertEqual(actual.names, ("a", "b"))
        for v, w in [(0.7, -0.2), (0.0, 1.0e-9)]:
            self.assertTrue(
                Operator(actual.qiskit([v, w])).equiv(Operator(qc.assign_parameters({a: v, b: w})))
            )
        qc.measure_all()
        with self.assertRaises(ValueError):
            from_qiskit(qc)

    def test_qasm_suffixes(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp, Statevector

        from blackout.circuits import measurement

        c = template()
        m = c.compile(["X0 Y1", "Z1"])
        x = m.moments([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        for t in [[-1.1, 0.1], [0.0, 0.4]]:
            vec = Statevector.from_instruction(c.qiskit(t))
            exact = [vec.expectation_value(SparsePauliOp(p)).real for p in ("YX", "ZI")]
            np.testing.assert_allclose(m.predict(t, x)[0], exact, atol=2.0e-10)
        qc = QuantumCircuit.from_qasm_str(measurement([0, 1]).qasm())
        self.assertEqual(qc.num_clbits, 2)
        bad = QuantumCircuit(2)
        bad.crx(0.7, 0, 1)
        with self.assertRaises(ValueError):
            from_qiskit(bad)


@unittest.skipUnless(available("pennylane"), "PennyLane extra")
class TestPennyLane(unittest.TestCase):
    def test_qnode_and_tape(self):
        import pennylane as qml

        c = template()
        operations = [
            qml.Hadamard(0),
            qml.RX(0.2, 1),
            qml.CNOT([0, 1]),
            qml.PauliRot(0.5, "ZX", [0, 1]),
            qml.PauliRot(0.2, "YZ", [0, 1]),
        ]
        lowered = from_pennylane(
            qml.tape.QuantumScript(operations), trainable={(1, 0): "a", (3, 0): "b", (4, 0): "a"}
        )
        self.assertEqual(lowered.serialize(), c.serialize())
        dev = qml.device("default.qubit", wires=2)

        @qml.qnode(dev)
        def run(a):
            lowered.pennylane(a)
            return qml.expval(qml.PauliX(0) @ qml.PauliY(1)), qml.expval(qml.PauliZ(1))

        model = lowered.compile(["X0 Y1", "Z1"])
        initial = model.moments([[0, 0, 1], [0, 0, 1]])
        u = [-0.23, 0.94]
        np.testing.assert_allclose(run(u), model.predict(u, initial)[0], atol=1.0e-9)
        shadows = qml.ClassicalShadow(np.array([[0, 0], [1, 0]]), np.array([[0, 2], [0, 2]]))
        data = Shadows.from_pennylane(shadows, source="demo", run="r")
        np.testing.assert_allclose(data.moments(["X0", "Z1"]), [0, 1])

    def test_reject_control(self):
        import pennylane as qml

        with self.assertRaises(ValueError):
            from_pennylane(qml.tape.QuantumScript([qml.CRX(0.5, [0, 1])]))


@unittest.skipUnless(available("torch"), "Torch extra")
class TestTorch(unittest.TestCase):
    def test_gradients(self):
        import torch

        model = template().compile(["Y1", "X0 Z1"])
        moments = model.moments([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        loss = model.energy(moments, [0.3, -0.4])
        x = torch.tensor([0.0, 0.3], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(loss.torch(), (x,)))
        lab = Lab(Shadows.from_qiskit([{"0": 85, "1": 15}], [[2]], run="a", source="b"))
        cert = CertificateLoss(lab, Circuit(1).ry(0, "u"), "Z0", [0.1], temperature=0.04)
        y = torch.tensor(cert.pack() + 0.06, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(cert.torch(), (y,)))
        value = loss.torch()(x)
        value.backward()
        np.testing.assert_allclose(x.grad.numpy(), loss.value_and_grad([0.0, 0.3])[1], atol=1.0e-9)

    @unittest.skipUnless(available("pennylane"), "PennyLane extra")
    def test_sdk_gradient_agreement(self):
        import pennylane as qml
        import torch

        x = torch.tensor([0.21, -0.9], dtype=torch.float64, requires_grad=True)
        circuit = template()
        device = qml.device("default.qubit", wires=2)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def qnode(t):
            circuit.pennylane(t)
            return qml.expval(qml.PauliX(0) @ qml.PauliY(1))

        qnode(x).backward()
        compiled = circuit.compile("X0 Y1")
        loss = compiled.energy(compiled.moments([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
        np.testing.assert_allclose(
            x.grad.numpy(), loss.value_and_grad(x.detach().numpy())[1], atol=1.0e-8
        )


@unittest.skipUnless(available("h5py"), "HDF5 extra")
class TestHDF5(unittest.TestCase):
    def test_official_shape(self):
        import h5py

        from blackout.dynamics import load_kolkata

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "shapes.h5"
            with h5py.File(file, "w") as h:
                s = h.create_group("training_states")
                b = h.create_group("shadow_bases")
                q = h.create_group("shadow_meas")
                for i in ("0", "1"):
                    v = np.zeros(65536, dtype=complex)
                    v[int(i)] = 1.0
                    s[i] = v
                    b.create_dataset(i, shape=(280500, 16), dtype="i1", fillvalue=2)
                    q.create_dataset(i, shape=(280500, 16), dtype="i1", fillvalue=int(i))
                h["hamiltonian"] = h5py.ExternalLink("never-open.h5", "ignored")
            probes, logs = load_kolkata(file)
            self.assertEqual(probes.shape, (2, 16, 3))
            self.assertEqual(logs[0].n + logs[1].n, 561000)
            self.assertEqual(logs[1].coverage("Z1").mean, -1.0)
            with h5py.File(file, "a") as h:
                del h["shadow_bases"]
                h["shadow_bases"] = h5py.SoftLink("/shadow_meas")
            with self.assertRaisesRegex(ValueError, "local"):
                load_kolkata(file)
