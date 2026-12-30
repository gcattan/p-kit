"""Check synthesized circuits against the logic they are meant to encode."""

import itertools

import numpy as np

from p_kit.psl.gates import FullAdder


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
