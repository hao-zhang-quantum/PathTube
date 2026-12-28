import numpy as np
import pytest

import pathtube as pt
from pathtube.openqasm import STANDARD_GATES

# From the standard library qelib1.inc: every gate in terms of U and CX. The names end with an underscore here, so that none is known already.
DEFINITIONS = """
gate u3_(theta,phi,lambda) q { U(theta,phi,lambda) q; }
gate u2_(phi,lambda) q { U(pi/2,phi,lambda) q; }
gate u1_(lambda) q { U(0,0,lambda) q; }
gate cx_ c,t { CX c,t; }
gate id_ a { U(0,0,0) a; }
gate u0_(gamma) q { U(0,0,0) q; }
gate u_(theta,phi,lambda) q { U(theta,phi,lambda) q; }
gate p_(phi) q { U(0,0,phi) q; }
gate x_ a { u3_(pi,0,pi) a; }
gate y_ a { u3_(pi,pi/2,pi/2) a; }
gate z_ a { u1_(pi) a; }
gate h_ a { u2_(0,pi) a; }
gate s_ a { u1_(pi/2) a; }
gate sdg_ a { u1_(-pi/2) a; }
gate t_ a { u1_(pi/4) a; }
gate tdg_ a { u1_(-pi/4) a; }
gate rx_(theta) a { u3_(theta, -pi/2,pi/2) a; }
gate ry_(theta) a { u3_(theta,0,0) a; }
gate rz_(phi) a { u1_(phi) a; }
gate sx_ a { sdg_ a; h_ a; sdg_ a; }
gate sxdg_ a { s_ a; h_ a; s_ a; }
gate cz_ a,b { h_ b; cx_ a,b; h_ b; }
gate cy_ a,b { sdg_ b; cx_ a,b; s_ b; }
gate swap_ a,b { cx_ a,b; cx_ b,a; cx_ a,b; }
gate ch_ a,b { h_ b; sdg_ b; cx_ a,b; h_ b; t_ b; cx_ a,b; t_ b; h_ b; s_ b; x_ b; s_ a; }
gate ccx_ a,b,c { h_ c; cx_ b,c; tdg_ c; cx_ a,c; t_ c; cx_ b,c; tdg_ c; cx_ a,c; t_ b; t_ c; h_ c; cx_ a,b; t_ a; tdg_ b; cx_ a,b; }
gate cswap_ a,b,c { cx_ c,b; ccx_ a,b,c; cx_ c,b; }
gate crx_(lambda) a,b { u1_(pi/2) b; cx_ a,b; u3_(-lambda/2,0,0) b; cx_ a,b; u3_(lambda/2,-pi/2,0) b; }
gate cry_(lambda) a,b { ry_(lambda/2) b; cx_ a,b; ry_(-lambda/2) b; cx_ a,b; }
gate crz_(lambda) a,b { rz_(lambda/2) b; cx_ a,b; rz_(-lambda/2) b; cx_ a,b; }
gate cu1_(lambda) a,b { u1_(lambda/2) a; cx_ a,b; u1_(-lambda/2) b; cx_ a,b; u1_(lambda/2) b; }
gate cp_(lambda) a,b { p_(lambda/2) a; cx_ a,b; p_(-lambda/2) b; cx_ a,b; p_(lambda/2) b; }
gate cu3_(theta,phi,lambda) c,t { u1_((lambda+phi)/2) c; u1_((lambda-phi)/2) t; cx_ c,t;
                                  u3_(-theta/2,0,-(phi+lambda)/2) t; cx_ c,t; u3_(theta/2,phi,0) t; }
gate csx_ a,b { h_ b; cu1_(pi/2) a,b; h_ b; }
gate cu_(theta,phi,lambda,gamma) c,t { p_(gamma) c; p_((lambda+phi)/2) c; p_((lambda-phi)/2) t; cx_ c,t;
                                       u_(-theta/2,0,-(phi+lambda)/2) t; cx_ c,t; u_(theta/2,phi,0) t; }
gate rxx_(theta) a,b { u3_(pi/2,theta,0) a; h_ b; cx_ a,b; u1_(-theta) b; cx_ a,b; h_ b; u2_(-pi,pi-theta) a; }
gate rzz_(theta) a,b { cx_ a,b; u1_(theta) b; cx_ a,b; }
"""
ANGLES = "0.3", "-1.1", "2.5", "0.7"


def matrix_of(text, number_of_qubits):
    circuit = pt.Circuit.from_openqasm(DEFINITIONS + f"qreg q[{number_of_qubits}];" + text)
    total = np.eye(2 ** number_of_qubits, dtype=complex)
    for gate in circuit.gates:
        full = np.zeros_like(total)
        for column in range(2 ** number_of_qubits):
            bits = [column >> (number_of_qubits - 1 - qubit) & 1 for qubit in range(number_of_qubits)]
            for row, amplitude in enumerate(gate.matrix[:, int("".join(str(bits[qubit]) for qubit in gate.qubits), 2)]):
                new = list(bits)
                for place, qubit in enumerate(gate.qubits):
                    new[qubit] = row >> (len(gate.qubits) - 1 - place) & 1
                full[int("".join(map(str, new)), 2), column] += amplitude
        total = full @ total
    return total


@pytest.mark.parametrize("name", [line[5:].split("_")[0] for line in DEFINITIONS.splitlines() if line.startswith("gate")])
def test_standard_gates_are_those_of_the_library(name):
    parameters, size = STANDARD_GATES[name][:2] if name in STANDARD_GATES else (0, 3)
    arguments = (f"({','.join(ANGLES[:parameters])}) " if parameters else " ") + ",".join(f"q[{k}]" for k in range(size)) + ";"
    built_in, defined = matrix_of(name + arguments, size), matrix_of(name + "_" + arguments, size)
    assert abs(np.trace(built_in.conj().T @ defined)) == pytest.approx(2 ** size, abs=1e-12)                    # equal up to a phase


def test_the_other_names():
    for text, same in (("cphase(0.3) q[0],q[1];", "cp(0.3) q[0],q[1];"), ("phase(0.3) q[0];", "p(0.3) q[0];"),
                       ("ccz q[0],q[1],q[2];", "ccz q[2],q[0],q[1];"),
                       ("ryy(0.3) q[0],q[1];", "s q[0]; s q[1]; rxx(0.3) q[0],q[1]; sdg q[0]; sdg q[1];"),
                       ("rzx(0.3) q[0],q[1];", "h q[0]; rxx(0.3) q[0],q[1]; h q[0];")):
        assert matrix_of(text, 3) == pytest.approx(matrix_of(same, 3), abs=1e-12)
    for gate, text in ((pt.gates.rotation_xx, "rxx"), (pt.gates.rotation_yy, "ryy"), (pt.gates.rotation_zz, "rzz")):
        assert gate(0, 1, 0.3).matrix == pytest.approx(matrix_of(f"{text}(0.3) q[0],q[1];", 2), abs=1e-12)


def test_gates_with_more_than_two_controls():
    """Up to a phase of the whole matrix. rc3x also changes the phases of some basis states."""
    root = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
    for text, block in (("c3x q[0],q[1],q[2],q[3];", root @ root), ("c3sqrtx q[0],q[1],q[2],q[3];", root),
                        ("c4x q[0],q[1],q[2],q[3],q[4];", root @ root)):
        size = text.count("q[")
        expected, found = np.eye(2 ** size, dtype=complex), matrix_of(text, size)
        expected[-2:, -2:] = block
        assert found / found[0, 0] == pytest.approx(expected, abs=1e-12)
        if text.startswith("c3x"):
            assert np.abs(matrix_of("r" + text, size)) == pytest.approx(np.abs(expected), abs=1e-12)


def test_the_parameter_of_a_gate_is_not_a_whole_number():
    assert matrix_of("gate g(a) x { rx(a/2) x; } g(3) q[0];", 1) == pytest.approx(matrix_of("rx(1.5) q[0];", 1))
    circuit = pt.Circuit.from_openqasm("OPENQASM 3.0; gate g(a) x { rx(a/2) x; } qubit q; g(3) q;")
    assert circuit.gates[0].matrix == pytest.approx(pt.gates.rotation_x(0, 1.5).matrix)


def test_both_versions_of_the_language():
    old = """OPENQASM 2.0; include "qelib1.inc"; // a comment
             gate twice(a) x, y { rzz(a/2) x, y; barrier x; rzz(a/2) x, y; }
             qreg left[2]; qreg right[2]; creg c[2];
             h left; cx left, right; twice(pi^2/8) left[1], right[0]; ry(-sin(0.5)) right;
             barrier left, right; measure right -> c;"""
    new = """OPENQASM 3.0; include "stdgates.inc"; /* a longer
             comment */ gate rzz(a) x, y { cx x, y; rz(a) y; cx x, y; }
             qubit[2] left; qubit[2] right; bit[2] c;
             h left; cx left, right; rzz(π**2/8) left[1], right[0]; gphase(0.3); ry(-sin(0.5)) right;
             c = measure right;"""
    z = pt.Qubits(4).pauli_z
    x = pt.Qubits(4).pauli_x
    values = []
    for text in (old, new):
        circuit = pt.Circuit.from_openqasm(text)
        assert circuit.number_of_qubits == 4
        values.append([pt.expectation(o, pt.Qubits(4).all_zeros(), circuit).compute().value for o in (z[0] * z[2], x[0] * x[2] * z[1], z[1] * x[3])])
    assert values[0] == pytest.approx(values[1], abs=1e-12) and np.abs(values[0]).max() > 0.1


def test_qubits_of_a_processor():
    circuit = pt.Circuit.from_openqasm("OPENQASM 3.0; include \"stdgates.inc\"; h $5; cx $5, $2;")
    assert circuit.number_of_qubits == 6 and [gate.qubits for gate in circuit.gates] == [(5,), (5, 2)]


def test_a_later_definition_does_not_change_earlier_gates():
    before, after = "gate a q { x q; } gate b q { a q; } ", "gate a q { b q; b q; } "
    assert matrix_of(before + "b q[0];", 1) == pytest.approx(matrix_of(before + after + "b q[0];", 1))
    assert matrix_of(before + after + "a q[0];", 1) == pytest.approx(np.eye(2))


@pytest.mark.parametrize("text, line, message", [
    ("qreg q[2];\nif (c==1) x q[0];", 2, "if is not supported"), ("qreg q[2];\nh q[5];", 2, "only 2 qubits"), ("qreg q[2];\nwarp q[0];", 2, "warp"),
    ("qreg q[2];\nmeasure q[0] -> c[0];\nh q[0];", 3, "measurement"), ("qreg q[2];\nreset q[0];", 2, "reset"),
    ("OPENQASM 3;\nqubit[2] q;\nrx(1/2) q[0];", 3, "decimal point"), ("OPENQASM 3;\nqubit q;\nrx(2^2) q;", 3, "expected"),
    ("qreg q[1];\nh q[0]", 2, "ends"), ("h q[0];", 1, "no quantum register"), ("qreg q[2];\n\ngate a x { a x; }", 3, "a is not"),
    ("qreg q[1];\nrx(1/0) q[0];", 2, "no value"), ("qreg q[1];\nrx(sqrt(-1)) q[0];", 2, "no value"), ("qreg q[2];\ncx q[0], q[0];", 2, "twice"),
    ("qreg q[1];\ngate g(a) x { rx(sqrt(a)) x; }\ng(-1) q[0];", 3, "no value"), ("bit c;\nqubit q;\nc = 1;\nh q;", 3, "classical"),
    ("qreg q[2];\nqreg r[3];\ncx q, r;", 3, "different size"), ("qreg q[2];\nrx q[0];", 2, "1 parameters"), ("qreg q[2]\nh q[0];", 2, "expected"),
    ("qreg q[2];\nqreg q[2];", 2, "twice"), ("OPENQASM 4.0;", 1, "version"), ("include \"mine.inc\";", 1, "mine.inc"),
    ("qreg q[1];\nh q[0]; ?", 2, "understood"), ("qreg q[1];\nrx(1e999) q[0];", 2, "no value"), ("qreg q[1];\ninclude", 2, "ends|not known"),
    ("qubit[2] q;\nx q[0];\nx $0;", 3, "registers"), ("h $0;\nqubit[2] q;", 2, "registers"),
    ("qreg q[1];\ngate g(a) x { rx(a*1e200) x; }\ng(1e200) q[0];", 3, "no value")])
def test_what_is_not_supported_is_refused_with_its_line(text, line, message):
    with pytest.raises(ValueError, match=f"line {line}: .*{message}"):
        pt.Circuit.from_openqasm(text)


def test_an_empty_text():
    with pytest.raises(ValueError, match="no qubits"):
        pt.Circuit.from_openqasm("")


@pytest.mark.parametrize("seed", range(6))
def test_circuits_written_by_qiskit(seed):
    pytest.importorskip("qiskit")
    from qiskit import qasm2, qasm3
    from qiskit.circuit.random import random_circuit
    from qiskit.quantum_info import SparsePauliOp, Statevector
    n = 2 + seed % 4
    written = random_circuit(n, 5, max_operands=min(3, n), seed=seed)
    qubits, exact = pt.Qubits(n), Statevector(written)
    for text in (qasm2.dumps(written), qasm3.dumps(written)):
        circuit = pt.Circuit.from_openqasm(text)
        for letters, family in (("X", qubits.pauli_x), ("Y", qubits.pauli_y), ("Z", qubits.pauli_z)):
            value = pt.expectation(family[0] * family[1], qubits.all_zeros(), circuit).compute().value
            assert value == pytest.approx(exact.expectation_value(SparsePauliOp("I" * (n - 2) + 2 * letters)).real, abs=1e-9)
