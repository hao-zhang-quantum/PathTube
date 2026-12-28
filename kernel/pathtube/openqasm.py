"""Circuits written in OpenQASM, version 2 or 3, as other packages export them.

What is read: registers, gates on whole registers or single qubits, the gates of the standard libraries, and gate definitions. A gate on one or two
qubits becomes one matrix, and one on more qubits the gates of its definition. Measurements at the end and barriers are left out, because the
observable is chosen later. Everything else, such as loops, conditions and measurements in the middle, is refused with the number of its line.
"""
import math
import re

import numpy as np

from .evolution import Gate
from .operators import PAULI_MATRICES

TOKEN = re.compile(r'\s+|//[^\n]*|/\*.*?\*/|(?P<number>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(?P<name>[^\W\d]\w*|\$\d+)'
                   r'|(?P<text>"[^"]*")|(?P<sign>->|\*\*|[-+*/^()\[\]{},;=@:<>!&|~%])', re.DOTALL)
FUNCTIONS = {name: getattr(math, name) for name in ("sin", "cos", "tan", "exp", "sqrt")} | {
    "ln": math.log, "log": math.log, "arcsin": math.asin, "arccos": math.acos, "arctan": math.atan, "asin": math.asin, "acos": math.acos,
    "atan": math.atan}
CONSTANTS = {"pi": math.pi, "π": math.pi, "tau": 2 * math.pi, "τ": 2 * math.pi, "euler": math.e, "ℇ": math.e}
LARGER_GATES = """gate ccx a, b, c { h c; cx b, c; tdg c; cx a, c; t c; cx b, c; tdg c; cx a, c; t b; t c; h c; cx a, b; t a; tdg b; cx a, b; }
gate ccz a, b, c { h c; ccx a, b, c; h c; }
gate cswap a, b, c { cx c, b; ccx a, b, c; cx c, b; }
gate c3phase(angle) a, b, c, d { cu1(angle/4) a, d; cx a, b; cu1(-angle/4) b, d; cx a, b; cu1(angle/4) b, d; cx b, c; cu1(-angle/4) c, d;
    cx a, c; cu1(angle/4) c, d; cx b, c; cu1(-angle/4) c, d; cx a, c; cu1(angle/4) c, d; }
gate c3x a, b, c, d { h d; c3phase(pi) a, b, c, d; h d; }
gate c3sqrtx a, b, c, d { h d; c3phase(pi/2) a, b, c, d; h d; }
gate c4x a, b, c, d, e { h e; cu1(pi/2) d, e; c3x a, b, c, d; cu1(-pi/2) d, e; c3x a, b, c, d; c3phase(pi/2) a, b, c, e; h e; }
gate rc3x a, b, c, d { u2(0, pi) d; u1(pi/4) d; cx c, d; u1(-pi/4) d; u2(0, pi) d; cx a, d; u1(pi/4) d; cx b, d; u1(-pi/4) d; cx a, d; u1(pi/4) d;
    cx b, d; u1(-pi/4) d; u2(0, pi) d; u1(pi/4) d; cx c, d; u1(-pi/4) d; u2(0, pi) d; }
gate rccx a, b, c { u2(0, pi) c; u1(pi/4) c; cx b, c; u1(-pi/4) c; cx a, c; u1(pi/4) c; cx b, c; u1(-pi/4) c; u2(0, pi) c; }
"""


def general(theta, phi, lam):
    cosine, sine = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[cosine, -np.exp(1j * lam) * sine], [np.exp(1j * phi) * sine, np.exp(1j * (phi + lam)) * cosine]])


def rotation(letters, angle):
    pauli = np.eye(1)
    for letter in letters:
        pauli = np.kron(pauli, PAULI_MATRICES[letter])
    return math.cos(angle / 2) * np.eye(len(pauli)) - 1j * math.sin(angle / 2) * pauli


def phase(angle):
    return np.diag([1, np.exp(1j * angle)])


def controlled(matrix):
    return np.block([[np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), matrix]])


HADAMARD, ROOT_OF_X = np.array([[1, 1], [1, -1]]) / math.sqrt(2), np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
SWAP = np.eye(4)[[0, 2, 1, 3]]
STANDARD_GATES = {                            # name: (number of parameters, number of qubits, matrix)
    "U": (3, 1, general), "u3": (3, 1, general), "u": (3, 1, general), "u2": (2, 1, lambda phi, lam: general(math.pi / 2, phi, lam)),
    "u1": (1, 1, phase), "p": (1, 1, phase), "phase": (1, 1, phase), "u0": (1, 1, lambda _: np.eye(2)), "id": (0, 1, lambda: np.eye(2)),
    "x": (0, 1, lambda: PAULI_MATRICES["X"]), "y": (0, 1, lambda: PAULI_MATRICES["Y"]), "z": (0, 1, lambda: PAULI_MATRICES["Z"]),
    "h": (0, 1, lambda: HADAMARD), "s": (0, 1, lambda: phase(math.pi / 2)), "sdg": (0, 1, lambda: phase(-math.pi / 2)),
    "t": (0, 1, lambda: phase(math.pi / 4)), "tdg": (0, 1, lambda: phase(-math.pi / 4)), "sx": (0, 1, lambda: ROOT_OF_X),
    "sxdg": (0, 1, lambda: ROOT_OF_X.conj().T), "rx": (1, 1, lambda angle: rotation("X", angle)), "ry": (1, 1, lambda angle: rotation("Y", angle)),
    "rz": (1, 1, lambda angle: rotation("Z", angle)), "CX": (0, 2, lambda: controlled(PAULI_MATRICES["X"])),
    "cx": (0, 2, lambda: controlled(PAULI_MATRICES["X"])), "cy": (0, 2, lambda: controlled(PAULI_MATRICES["Y"])),
    "cz": (0, 2, lambda: controlled(PAULI_MATRICES["Z"])), "ch": (0, 2, lambda: controlled(HADAMARD)), "csx": (0, 2, lambda: controlled(ROOT_OF_X)),
    "swap": (0, 2, lambda: SWAP), "crx": (1, 2, lambda angle: controlled(rotation("X", angle))),
    "cry": (1, 2, lambda angle: controlled(rotation("Y", angle))), "crz": (1, 2, lambda angle: controlled(rotation("Z", angle))),
    "cu1": (1, 2, lambda angle: controlled(phase(angle))), "cp": (1, 2, lambda angle: controlled(phase(angle))),
    "cphase": (1, 2, lambda angle: controlled(phase(angle))), "cu3": (3, 2, lambda *angles: controlled(general(*angles))),
    "cu": (4, 2, lambda theta, phi, lam, gamma: controlled(np.exp(1j * gamma) * general(theta, phi, lam))),
    "rxx": (1, 2, lambda angle: rotation("XX", angle)), "ryy": (1, 2, lambda angle: rotation("YY", angle)),
    "rzz": (1, 2, lambda angle: rotation("ZZ", angle)), "rzx": (1, 2, lambda angle: rotation("ZX", angle))}


class Reader:
    """Reads a text from left to right. `gates` is the circuit, as (matrix, qubits), and `definitions` has for every name of a gate all its
    definitions, as (their number, parameters, qubits, position of the body)."""

    def __init__(self, text):
        self.tokens, self.position, line, start = [], 0, 1 - LARGER_GATES.count("\n"), 0
        text = LARGER_GATES + text
        while start < len(text):
            found = TOKEN.match(text, start)
            if not found:
                raise ValueError(f"OpenQASM, line {line}: {text[start]!r} is not understood")
            if found.lastgroup:
                self.tokens.append((found.lastgroup, found.group(), line))
            line, start = line + found.group().count("\n"), found.end()
        self.registers, self.classical, self.number_of_qubits, self.version = {}, set(), 0, 2
        self.numbered = False                                                    # whether qubits are called $0, $1, ...
        self.definitions, self.number_of_definitions, self.measured, self.gates = {}, 0, set(), []

    # ---- tokens ---------------------------------------------------------------------------------------------------------------------------

    def error(self, message):
        line = self.tokens[min(self.position, len(self.tokens) - 1)][2] if self.tokens else 1
        return ValueError(f"OpenQASM, line {line}: {message}")

    def peek(self, ahead=0):
        return self.tokens[self.position + ahead][1] if self.position + ahead < len(self.tokens) else None

    def take(self, expected=None, kind=None):
        if self.position >= len(self.tokens):
            raise self.error("the text ends in the middle of a statement")
        found_kind, value, _ = self.tokens[self.position]
        if expected and value != expected or kind and found_kind != kind:
            raise self.error(f"{expected or 'a ' + kind} is expected here, not {value}")
        self.position += 1
        return value

    def listed(self, read, end):
        """What `read` finds, separated by commas, up to the sign `end`."""
        found = []
        while self.peek() != end:
            found.append(read())
            if self.peek() != end:
                self.take(",")
        self.take(end)
        return found

    def skip_statement(self):
        while self.take() != ";":
            pass

    # ---- numbers --------------------------------------------------------------------------------------------------------------------------

    def expression(self, known):
        value = self.term(known)
        while self.peek() in ("+", "-"):
            value = value + self.term(known) if self.take() == "+" else value - self.term(known)
        return value

    def term(self, known):
        value = self.factor(known)
        while self.peek() in ("*", "/"):
            sign, other = self.take(), self.factor(known)
            if sign == "/" and self.version == 3 and isinstance(value, int) and isinstance(other, int) and value % (other or 1):
                raise self.error("a quotient of whole numbers is rounded in some programs and not in others; write one of them with a decimal point")
            value = value * other if sign == "*" else value / other
        return value

    def factor(self, known):
        if self.peek() in ("+", "-"):
            return self.factor(known) if self.take() == "+" else -self.factor(known)
        value = self.atom(known)
        if self.peek() == "**" or self.peek() == "^" and self.version == 2:
            self.take()
            value = value ** self.factor(known)
            if isinstance(value, complex):
                raise ArithmeticError("the root of a negative number")
        return value

    def atom(self, known):
        if self.peek() == "(":
            self.take()
            value = self.expression(known)
            self.take(")")
            return value
        kind, name = self.tokens[self.position][0] if self.peek() else None, self.take()
        if kind == "number":
            return int(name) if name.isdigit() else float(name)
        if name in FUNCTIONS and self.peek() == "(":
            value = self.atom(known)
            try:
                return FUNCTIONS[name](value)
            except ValueError as error:
                raise ArithmeticError(f"{name}({value})") from error
        if name in known or name in CONSTANTS:
            return known[name] if name in known else CONSTANTS[name]
        self.position -= 1
        raise self.error(f"{name} is not a number that is known here")

    def whole_number(self):
        value = self.take(kind="number")
        if not value.isdigit():
            raise self.error(f"{value} is not a whole number")
        return int(value)

    # ---- statements -----------------------------------------------------------------------------------------------------------------------

    def read(self):
        while self.peek() is not None:
            self.statement()
        return self

    def statement(self):
        word = self.peek()
        if word == "OPENQASM":
            self.take()
            version = self.take(kind="number")
            if version.split(".")[0] not in ("2", "3"):
                raise self.error(f"version {version} is not supported")
            self.version = int(version.split(".")[0])
            self.take(";")
        elif word in ("barrier", "gphase"):
            self.skip_statement()
        elif word == "include":
            self.take()
            if (self.peek() or "").strip('"') not in ("qelib1.inc", "stdgates.inc"):
                raise self.error(f"the file {self.peek()} is not known; only qelib1.inc and stdgates.inc are")
            self.skip_statement()
        elif word in ("qreg", "creg", "qubit", "bit"):
            self.declaration()
        elif word == "gate":
            self.definition()
        elif word == "measure" or word in self.classical and self.peek(1) in ("=", "["):
            self.measurement()
        elif word in self.definitions or word in STANDARD_GATES:
            self.application()
        elif word == ";":
            self.take()
        else:
            raise self.error(f"{word} is not supported" if self.tokens[self.position][0] == "name" else f"{word} is not expected here")

    def declaration(self):
        word, size, name = self.take(), 1, None
        if word in ("qreg", "creg"):
            name = self.take(kind="name")
        if self.peek() == "[":
            self.take()
            size = self.whole_number()
            self.take("]")
        name = name or self.take(kind="name")
        if name in self.registers or name in self.classical:
            raise self.error(f"{name} is declared twice")
        if word in ("creg", "bit"):
            self.classical.add(name)
            if self.peek() == "=":                                       # bit[2] c = measure q;
                self.position -= 1
                return self.measurement()
        else:
            if self.numbered:
                raise self.error("numbered qubits such as $0 cannot be used together with registers")
            self.registers[name] = range(self.number_of_qubits, self.number_of_qubits + size)
            self.number_of_qubits += size
        self.take(";")

    def definition(self):
        self.take("gate")
        name, parameters = self.take(kind="name"), []
        if self.peek() == "(":
            self.take()
            parameters = self.listed(lambda: self.take(kind="name"), ")")
        qubits, body = self.listed(lambda: self.take(kind="name"), "{"), self.position
        while self.take() != "}":
            pass
        self.definitions.setdefault(name, []).append((self.number_of_definitions, parameters, qubits, body))
        self.number_of_definitions += 1
        end = self.position
        try:                                                             # with some angles, so that a mistake is found where it was made
            self.expand(name, [0.5] * len(parameters), tuple(range(len(qubits))))
        except ArithmeticError:
            self.position = end

    def meaning(self, name, before=math.inf):
        """The latest definition of a gate with a number smaller than `before`; None for a standard gate. What a gate means in the body of a
        definition is not changed by later ones."""
        found = next((definition for definition in reversed(self.definitions.get(name, ())) if definition[0] < before), None)
        if found is None and name not in STANDARD_GATES:
            self.position -= 1
            raise self.error(f"{name} is not a gate that is known here")
        return found

    def operand(self):
        """The qubits of a register, or one of them. $3 is qubit 3 of a processor."""
        name = self.take(kind="name")
        if name.startswith("$"):
            if self.registers:
                raise self.error("numbered qubits such as $0 cannot be used together with registers")
            self.numbered = True
            self.number_of_qubits = max(self.number_of_qubits, int(name[1:]) + 1)
            return range(int(name[1:]), int(name[1:]) + 1), False
        if name not in self.registers:
            self.position -= 1
            raise self.error(f"there is no quantum register {name}")
        if self.peek() != "[":
            return self.registers[name], True
        self.take()
        index = self.whole_number()
        if index >= len(self.registers[name]):
            raise self.error(f"the register {name} has only {len(self.registers[name])} qubits")
        self.take("]")
        return self.registers[name][index:index + 1], False

    def measurement(self):
        while self.peek() != "measure":
            if self.take() == ";":
                self.position -= 1
                raise self.error("classical bits are only supported for the results of measurements")
        self.take()
        self.measured.update(self.operand()[0])
        self.skip_statement()

    def application(self):
        start, name, angles = self.position, self.take(), []
        if self.peek() == "(":
            self.take()
            try:
                angles = self.listed(lambda: self.expression({}), ")")
                if not all(map(math.isfinite, angles)):
                    raise ArithmeticError("it is infinite")
            except ArithmeticError as error:
                raise self.error(f"this angle has no value ({error})") from error
        operands, end = self.listed(self.operand, ";"), self.position
        lengths = {len(qubits) for qubits, whole in operands if whole}
        self.position = start
        if len(lengths) > 1:
            raise self.error("registers of different size cannot be used together")
        for index in range(max(lengths, default=1)):
            qubits = tuple(found[index if whole else 0] for found, whole in operands)
            if len(set(qubits)) < len(qubits):
                raise self.error(f"{name} acts twice on the same qubit")
            if not self.measured.isdisjoint(qubits):
                raise self.error("a gate follows the measurement of its qubit; only measurements at the end are supported")
            try:
                self.gates += self.expand(name, angles, qubits)
            except ArithmeticError as error:
                self.position = start
                raise self.error(f"an angle in the definition of {name} has no value ({error})") from error
        self.position = end

    def expand(self, name, angles, qubits, before=math.inf):
        """[(matrix, qubits)] for a gate; one matrix if it acts on no more than two qubits."""
        meaning = self.meaning(name, before)
        parameters, size = STANDARD_GATES[name][:2] if meaning is None else map(len, meaning[1:3])
        if len(angles) != parameters or len(qubits) != size:
            raise self.error(f"{name} needs {parameters} parameters and {size} qubits")
        if not all(map(math.isfinite, angles)):
            raise ArithmeticError("it is infinite")
        if meaning is None:
            return [(np.asarray(STANDARD_GATES[name][2](*angles), dtype=complex), qubits)]
        (number, names, places, body), back, found = meaning, self.position, []
        known, where, self.position = dict(zip(names, map(float, angles))), dict(zip(places, qubits)), body
        while self.peek() != "}":
            inner = self.take(kind="name")
            if inner in ("barrier", "gphase"):
                self.skip_statement()
                continue
            self.meaning(inner, number)
            inner_angles = []
            if self.peek() == "(":
                self.take()
                inner_angles = self.listed(lambda: self.expression(known), ")")
            inner_places = self.listed(lambda: self.take(kind="name"), ";")
            if any(place not in where for place in inner_places) or len(set(inner_places)) < len(inner_places):
                raise self.error(f"the qubits of {inner} have to be different ones of {', '.join(places)}")
            found += self.expand(inner, inner_angles, tuple(where[place] for place in inner_places), number)
        self.position = back
        return found if size > 2 else [(product(found, qubits), qubits)]


def product(gates, qubits):
    """One matrix for gates that act one after the other on the same one or two qubits."""
    total = np.eye(2 ** len(qubits), dtype=complex)
    for matrix, acted_on in gates:
        if len(acted_on) < len(qubits):
            matrix = np.kron(matrix, np.eye(2)) if acted_on == qubits[:1] else np.kron(np.eye(2), matrix)
        elif acted_on != qubits:
            matrix = SWAP @ matrix @ SWAP
        total = matrix @ total
    return total


def gates_from_openqasm(text):
    """(the gates of a circuit, its number of qubits)"""
    reader = Reader(text).read()
    if not reader.number_of_qubits:
        raise ValueError("OpenQASM: the text declares no qubits")
    return [Gate(matrix, qubits) for matrix, qubits in reader.gates], reader.number_of_qubits
