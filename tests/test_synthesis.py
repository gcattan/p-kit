"""Check synthesized circuits against the logic they are meant to encode."""

import itertools

import numpy as np
import pytest

from p_kit import psl
from p_kit.psl.gates import ANDGate, FullAdder, ORGate

GATES = {gate: (gate.J.copy(), gate.h.copy()) for gate in (ANDGate, FullAdder, ORGate)}


@pytest.fixture(autouse=True)
def pristine_gates(monkeypatch):
    """Gates share their class arrays, which other tests edit in place."""
    for gate, (J, h) in GATES.items():
        monkeypatch.setattr(gate, "J", J.copy())
        monkeypatch.setattr(gate, "h", h.copy())


def ground_states(J, h):
    """Return the minimum-energy states of (J, h) as a set of 0/1 tuples."""
    J = np.asarray(J, dtype=float)
    h = np.asarray(h, dtype=float).ravel()
    states = np.array(list(itertools.product([-1, 1], repeat=len(h))))
    energy = -(0.5 * np.einsum("si,ij,sj->s", states, J, states) + states @ h)
    lowest = states[np.isclose(energy, energy.min())]
    return {tuple(int(bit) for bit in (s + 1) // 2) for s in lowest}


def test_full_adder_ground_states_are_its_truth_table():
    gate = FullAdder()
    assert np.array_equal(gate.J, gate.J.T)
    assert ground_states(gate.J, gate.h) == {
        (a, b, c, (a + b + c) % 2, (a + b + c) // 2)
        for a, b, c in itertools.product([0, 1], repeat=3)
    }


def build(setup):
    @psl.module
    class Circuit:
        def __init__(self):
            setup(self)

    return Circuit()


def assert_formats_agree(circuit):
    J, h = circuit.synthesize(format="dense")
    J_sparse, h_sparse = circuit.synthesize(format="sparse")
    J_filled, h_filled = np.zeros_like(J), np.zeros_like(h)
    for i, row in J_sparse.items():
        for j, weight in row.items():
            J_filled[i, j] = weight
    for i, bias in h_sparse.items():
        h_filled[i] = bias
    assert np.allclose(J, J_filled)
    assert np.allclose(h, h_filled)


def test_gates_sharing_two_ports_add_their_couplings():
    def setup(self):
        self.and_gate = ANDGate()
        self.or_gate = ORGate()
        self.and_gate.input1.connect(self.or_gate.input1, psl.NoCopyConnection)
        self.and_gate.input2.connect(self.or_gate.input2, psl.NoCopyConnection)

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    assert ground_states(J, h) == {
        (a, b, a & b, a | b) for a, b in itertools.product([0, 1], repeat=2)
    }
    assert_formats_agree(circuit)


@pytest.mark.parametrize("source", ["driver", "loads"])
def test_no_copy_fan_out(source):
    """One output feeds two gates, whichever side calls connect()."""

    def setup(self):
        self.driver = ANDGate()
        self.load1 = ANDGate()
        self.load2 = ORGate()
        for load in (self.load1, self.load2):
            if source == "driver":
                self.driver.output.connect(load.input1, psl.NoCopyConnection)
            else:
                load.input1.connect(self.driver.output, psl.NoCopyConnection)

    circuit = build(setup)
    J, h = circuit.synthesize(format="dense")
    assert J.shape == (7, 7)  # 3 gates x 3 ports, 3 of them being one p-bit
    order = [
        circuit.driver.input1,
        circuit.driver.input2,
        circuit.load1.input2,
        circuit.load2.input2,
        circuit.driver.output,
        circuit.load1.output,
        circuit.load2.output,
    ]
    idx = [port.global_index for port in order]
    assert sorted(idx) == list(range(7))
    assert ground_states(J[np.ix_(idx, idx)], h[idx]) == {
        (a, b, c, d, a & b, a & b & c, (a & b) | d)
        for a, b, c, d in itertools.product([0, 1], repeat=4)
    }
    assert_formats_agree(circuit)


def test_copy_fan_out_keeps_every_connection():
    def setup(self):
        self.driver = ANDGate()
        self.load1 = ANDGate()
        self.load2 = ANDGate()
        self.driver.output.connect(self.load1.input1, psl.VanillaCopyConnection)
        self.driver.output.connect(
            self.load2.input1, psl.WeightedCopyConnection(weight=0.5)
        )

    circuit = build(setup)
    J, _ = circuit.synthesize(format="dense")
    out = circuit.driver.output.global_index
    assert J[out, circuit.load1.input1.global_index] == 1.0
    assert J[out, circuit.load2.input1.global_index] == 0.5
    assert_formats_agree(circuit)


def test_sparse_copy_from_port_without_couplings():
    @psl.module
    class Wrapper:
        result = psl.Port("result")

        def __init__(self):
            self.gate = ANDGate()
            self.result.connect(self.gate.output, psl.VanillaCopyConnection)

    assert_formats_agree(Wrapper())


def test_aliased_gate_is_counted_once():
    def setup(self):
        self.gate = ANDGate()
        self.alias = self.gate

    J, h = build(setup).synthesize(format="dense")
    assert np.array_equal(J, ANDGate.J)
    assert np.array_equal(h, ANDGate.h)
