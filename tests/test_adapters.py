"""Actual optional packages on CPU. The SDK CI lane forbids skips."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from blackout import CertificateLoss, Circuit, Job, Lab, Shadows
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
    def test_reconstruct_channel_from_qasm_mixture(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import PTM, Operator

        from blackout import ProcessLog

        frames = np.array([[0.0, -0.8, 0.1], [0.6, 0.1, 0.0], [0.0, 0.0, 0.75]])
        data = {}
        for col, name in enumerate("XYZ"):
            data[name + "0"] = {}
            for row, basis in enumerate("XYZ"):
                k = round(2000 * (1 + float(frames[row, col])))
                data[name + "0"][basis] = {"0": k, "1": 4000 - k}
        fitted = ProcessLog.from_counts(data, source="synthetic-transfer").fit(robust=False)
        reconstructed = np.zeros((4, 4))
        for j, probability in enumerate(fitted.weights):
            circuit = fitted.circuit(j)
            parsed = QuantumCircuit.from_qasm_str(circuit.qasm(measure=False))
            self.assertTrue(Operator(parsed).equiv(Operator(circuit.qiskit())))
            reconstructed += probability * PTM(Operator(parsed)).data.real
        np.testing.assert_allclose(reconstructed[:, 0], [1, 0, 0, 0], atol=1e-11)
        np.testing.assert_allclose(reconstructed[1:, 1:], fitted.matrix, atol=1e-11)

    def test_joint_and_product_jobs_on_the_same_bell_state(self):
        from qiskit import QuantumCircuit
        from qiskit.primitives import StatevectorSampler

        lab = Lab.empty(
            2, source="hybrid", provenance="simulation", anytime=True, batch=100, budget=100
        )
        c = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
        design = lab.joint(c, gain=0.5, disagreement=1.0, matched=True)
        mix = design.mix(copies=100, gates=50)
        self.assertIsNotNone(mix)
        ticket = lab.start(mix, seed=10)
        self.assertEqual(len(ticket.jobs), 3)

        def acquire(job):
            prep = QuantumCircuit(2, 2)
            prep.h(0)
            prep.cx(0, 1)
            prep.x(1)
            prep.compose(QuantumCircuit.from_qasm_str(job.qasm()), inplace=True)
            result = StatevectorSampler(seed=13 + job.index).run([prep], shots=job.shots).result()[0]
            return job.reply(result.data.c.get_counts(), job=job.token)

        decision = lab.resume(ticket.collect(acquire))
        self.assertTrue(lab.verify(mix)["test_passed"])
        self.assertEqual(lab.verify(decision)["decision"], "better")
        self.assertEqual(lab.costs["measurements"], 100)

    def test_restarted_pairing_on_six_wires_with_both_signs(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator, SparsePauliOp

        # Four incompatible sites, one shared axis and one private site.
        # Construct both joint eigenspaces independently in Qiskit order.
        p, q = "Y0 Z1 X2 Z3 X4 Y5", "Z0 Z1 Y3 Y4 X5"
        x = SparsePauliOp("YXZXZY").to_matrix()
        y = SparsePauliOp("XYYIZZ").to_matrix()
        eye = np.eye(64)
        for direction, expected in ((1, "better"), (-1, "worse")):
            lab = Lab.empty(
                6,
                source="six",
                provenance="simulation",
                anytime=True,
                budget=150,
                batch=126,
                calibration_shots=8,
            )
            change = lab.compare({p: -0.5, q: 0.5}, anchors=())
            design = lab.joint(change, gain=0.5, matched=True, pairs=[(4, 0), (3, 5)])
            mix = design.mix(copies=126, gates=174)
            ticket = lab.start(mix, seed=938)
            lab = Lab.from_dict(lab.dump(), lab.initial, expected=ticket.token)
            rho = (eye - direction * x) @ (eye + direction * y) / 64
            self.assertAlmostEqual(np.trace(rho).real, 1.0)
            gates = 0
            answers = []
            for job in lab.pending.jobs:
                qc = QuantumCircuit.from_qasm_str(job.qasm())
                gates += job.shots * qc.count_ops().get("cx", 0)
                u = Operator(qc.remove_final_measurements(inplace=False)).data
                probs = (u @ rho @ u.conj().T).diagonal().real
                self.assertGreaterEqual(probs.min(), -1e-12)
                v = np.maximum(probs, 0)
                counts = np.random.default_rng(801 + job.index).multinomial(job.shots, v / v.sum())
                hist = {format(i, "06b"): int(k) for i, k in enumerate(counts) if k}
                answers.append(job.reply(hist, job=job.token))
            self.assertEqual(gates, 174)
            result = lab.resume(lab.pending.reply(answers))
            self.assertEqual(lab.verify(result)["decision"], expected)
            self.assertEqual(lab.verify(mix)["charged"], 150)
            for name, weight in ((p, -direction), (q, direction)):
                self.assertEqual(lab.compare({name: weight}, anchors=()).status, "better")
            self.assertEqual(lab.costs["total"], 150)

    def test_return_real_sampler_counts(self):
        from qiskit import QuantumCircuit
        from qiskit.primitives import StatevectorSampler

        order = Job("1" * 64, "prepared", (0, 2), 32, 0)
        circuit = QuantumCircuit(2, 2)
        circuit.h(0)
        circuit.x(1)
        circuit.compose(order.circuit().qiskit(), inplace=True)
        circuit.measure([0, 1], [0, 1])
        outcome = StatevectorSampler(seed=11).run([circuit], shots=order.shots).result()[0]
        answer = order.counts(outcome.data.c.get_counts(), job="reference")
        self.assertEqual(answer["counts"], {"10": 32})

    def test_joint_qasm_decision_on_a_known_bell_eigenstate(self):
        from qiskit import QuantumCircuit
        from qiskit.primitives import StatevectorSampler

        lab = Lab.empty(
            2, source="psi-plus", provenance="simulation", budget=5000, batch=5000, anytime=True
        )
        q = lab.compare({"X0 X1": 0.5, "Z0 Z1": -0.5})
        ticket = lab.start(lab.joint(q, gain=0.2, disagreement=1, sequential=True))
        # Psi+ has XX=+1 and ZZ=-1. Its full Bell output key is 10.
        pair = QuantumCircuit(2, 2)
        pair.h(0)
        pair.cx(0, 1)
        pair.x(1)
        pair.compose(QuantumCircuit.from_qasm_str(ticket.qasm()), inplace=True)
        counts = (
            StatevectorSampler(seed=97).run([pair], shots=ticket.shots).result()[0].data.c.get_counts()
        )
        self.assertEqual(counts, {"10": ticket.shots})
        final = lab.resume(ticket.reply(counts, job="sampler"))
        self.assertEqual(lab.verify(final)["decision"], "better")

    def test_round_trip(self):
        from qiskit import QuantumCircuit
        from qiskit.circuit import Parameter
        from qiskit.quantum_info import Operator

        a, b = Parameter("a"), Parameter("b")
        qc = QuantumCircuit(3)
        qc.h(1)
        qc.x(0)
        qc.y(2)
        qc.z(1)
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
    def test_return_real_sample_matrix(self):
        import pennylane as qml

        order = Job("2" * 64, "prepared", (0, 2), 32, 0)

        @qml.qnode(qml.device("default.qubit", wires=2, shots=order.shots))
        def run():
            qml.Hadamard(0)
            qml.PauliX(1)
            order.circuit().pennylane()
            return qml.sample(wires=[0, 1])

        answer = order.samples(run(), job="reference")
        self.assertEqual(answer["counts"], {"10": 32})

    def test_exact_pauli_round_trip(self):
        import pennylane as qml

        tape = qml.tape.QuantumScript([qml.PauliX(0), qml.PauliY(1), qml.PauliZ(2)])
        c = from_pennylane(tape)
        self.assertEqual(c.serialize(), Circuit(3).x(0).y(1).z(2).serialize())

        @qml.qnode(qml.device("default.qubit", wires=3))
        def model():
            c.pennylane()
            return qml.probs(wires=[0, 1, 2])

        self.assertAlmostEqual(float(model()[6]), 1.0)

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
