"""LaTeX to MathML, for the small part of LaTeX that the guide uses. An unknown command stops the build.

`mathml(source)` is for formulas in the text, `mathml(source, display=True)` for formulas on their own line, and `svg_text(source)` for the labels of a
figure, where only letters, indices and symbols occur."""
import html
import re

LETTERS = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "partial": "∂", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ",
           "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ", "psi": "ψ", "omega": "ω", "hbar": "ħ", "Delta": "Δ", "Omega": "Ω", "Gamma": "Γ", "Phi": "Φ", "infty": "∞", "ell": "ℓ"}
OPERATORS = {"times": "×", "cdot": "·", "pm": "±", "mp": "∓", "propto": "∝", "le": "≤", "ge": "≥", "neq": "≠", "approx": "≈", "to": "→", "in": "∈", "otimes": "⊗",
             "langle": "⟨", "rangle": "⟩", "vert": "|", "sum": "∑", "prod": "∏", "int": "∫", "uparrow": "↑", "downarrow": "↓", "dots": "…", "ldots": "…", "cdots": "⋯", "dagger": "†"}
FENCES = {"⟨", "⟩", "|", "(", ")", "[", "]"}
FUNCTIONS = {"exp", "cos", "sin", "log", "max", "min", "tan"}
SPACES = {",": "0.17em", ";": "0.28em", " ": "0.25em", "quad": "1em", "qquad": "2em", "!": "-0.17em"}
TOKEN = re.compile(r"\\([A-Za-z]+|.)|(\d+(?:\.\d+)?)|(\S)|\s+")


class Reader:
    def __init__(self, source):
        source = re.sub(r"\\text(\{[^}]*\})", lambda words: r"\mathrm" + words[1].replace(" ", r"\,"), source)
        self.source = source
        self.tokens = [("command", match[1]) if match[1] else ("number", match[2]) if match[2] else ("sign", match[3])
                       for match in TOKEN.finditer(source) if match[1] or match[2] or match[3]]
        self.place = 0

    def fail(self, what):
        raise ValueError(f"{what} in the formula {self.source!r}")

    def peek(self):
        return self.tokens[self.place] if self.place < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        if token[0] is None:
            self.fail("something is missing")
        self.place += 1
        return token

    def expect(self, *token):
        if self.take() != token:
            self.fail(f"{token[1]} is missing")

    def row(self, *ends):
        """Everything up to one of the tokens `ends`, which is not taken."""
        parts = []
        while self.peek() not in ends:
            if self.peek()[0] is None:
                if ends:
                    self.fail(f"{ends[0][1]} is missing")
                break
            parts.append(self.with_scripts())
        return "".join(parts)

    def group(self):
        """{...}, or a single symbol."""
        if self.peek() != ("sign", "{"):
            return self.atom()
        self.take()
        inside = self.row(("sign", "}"))
        self.take()
        return f"<mrow>{inside}</mrow>"

    def words(self):
        """The text in {...} as it is written."""
        self.expect("sign", "{")
        text = ""
        while self.peek() != ("sign", "}"):
            kind, value = self.take()
            text += {",": "\u00a0", ";": "\u00a0"}.get(value, "") if kind == "command" else value
        self.take()
        return html.escape(text)

    def with_scripts(self):
        base, scripts, big = "", {}, self.peek() in (("command", "sum"), ("command", "prod"))
        base = self.group()
        while self.peek() in (("sign", "^"), ("sign", "_")):
            sign = self.take()[1]
            scripts[sign] = self.group()
        low, high = scripts.get("_"), scripts.get("^")
        if not scripts:
            return base
        kind = "munder" if big else "msub"
        if low and high:
            return f"<{kind}{'over' if big else 'sup'}>{base}{low}{high}</{kind}{'over' if big else 'sup'}>"
        if high:
            return f"<{'mover' if big else 'msup'}>{base}{high}</{'mover' if big else 'msup'}>"
        return f"<{kind}>{base}{low}</{kind}>"

    def atom(self):
        kind, value = self.take()
        if kind == "number":
            return f"<mn>{value}</mn>"
        if kind == "sign":
            if value.isalpha():
                return f"<mi>{value}</mi>"
            before = self.tokens[self.place - 2][1] if self.place > 1 else "="
            if value in "+-" and self.peek() == ("command", "rangle"):
                return f'<mo lspace="0" rspace="0">{"−" if value == "-" else value}</mo>'
            if value in "+-" and before in ("=", "(", "{", "[", ",", "&", "/"):
                return '<mo form="prefix" lspace="0" rspace="0">' + {"-": "−"}.get(value, value) + "</mo>"
            return operator({"-": "−"}.get(value, value))
        if value in LETTERS:
            return f"<mi>{LETTERS[value]}</mi>"
        if value in OPERATORS:
            return operator(OPERATORS[value])
        if value in FUNCTIONS:
            before = self.tokens[self.place - 2][1] if self.place > 1 else "("
            space = '<mspace width="0.17em"/>' if before in ("}", ")") or before.isalnum() and before not in ("left", "sum", "prod") else ""
            return f'{space}<mi>{value}</mi>' + ("" if self.peek()[1] in ("^", "_", "left", "(") else '<mspace width="0.17em"/>')
        if value in SPACES:
            return f'<mspace width="{SPACES[value]}"/>'
        if value == "frac":
            return f"<mfrac>{self.group()}{self.group()}</mfrac>"
        if value == "sqrt":
            return f"<msqrt>{self.group()}</msqrt>"
        if value == "mathrm":
            return f"<mtext>{self.words()}</mtext>"
        if value == "mathbf":                                                 # the browser draws bold letters only by their own code
            return "".join(f"<mi>{chr(0x1D400 + ord(letter) - (65 if letter.isupper() else 71))}</mi>" for letter in self.words())
        if value == "left":
            return self.fenced()
        if value == "begin":
            return self.cases()
        self.fail(f"unknown command \\{value}")

    def fenced(self):
        first = self.delimiter()
        inside = self.row(("command", "right"))
        self.take()
        return f'<mrow><mo stretchy="true">{first}</mo>{inside}<mo stretchy="true">{self.delimiter()}</mo></mrow>'

    def delimiter(self):
        kind, value = self.take()
        return OPERATORS[value] if kind == "command" else value

    def cases(self):
        if self.words() != "cases":
            self.fail("only cases is known after \\begin")
        rows, end = [], (("sign", "&"), ("command", "\\"), ("command", "end"))
        while True:
            cells = [self.row(*end)]
            while self.peek() == ("sign", "&"):
                self.take()
                cells.append(self.row(*end))
            rows.append("<mtr>" + "".join(f"<mtd>{cell}</mtd>" for cell in cells) + "</mtr>")
            if self.take() == ("command", "end"):
                self.words()
                return f'<mrow><mo stretchy="true">{{</mo><mtable class="cases">{"".join(rows)}</mtable></mrow>'


def operator(sign):
    if sign in FENCES:
        return f'<mo stretchy="false" lspace="0" rspace="0">{sign}</mo>'
    if sign in "†/…":
        return f'<mo lspace="0" rspace="0">{sign}</mo>'
    return f"<mo>{html.escape(sign)}</mo>"


def mathml(source, display=False):
    reader = Reader(source)
    inside = reader.row()
    return f'<math{" display=" + chr(34) + "block" + chr(34) if display else ""}><mrow>{inside}</mrow></math>'


def svg_text(text):
    """The inside of an SVG <text>, with the formulas between dollar signs in italics."""
    return "".join(svg_formula(piece) if number % 2 else html.escape(piece) for number, piece in enumerate(text.split("$")))


def svg_formula(source):
    result, shift = "", 0
    tokens, place = Reader(source).tokens, 0

    def symbol(kind, value):
        if kind == "command" and value in FUNCTIONS:
            return value
        if kind == "command":
            value = LETTERS.get(value) or OPERATORS.get(value) or {",": "\u2009"}.get(value)
            if value is None:
                raise ValueError(f"the label {source!r} is too complicated for a figure")
        if value in "=≠≈":
            return f" {value} "
        if value in "+-":
            return f" {'−' if value == '-' else value} "
        return f'<tspan font-style="italic">{value}</tspan>' if value.isalpha() and value not in "π" else html.escape(value)

    while place < len(tokens):
        kind, value = tokens[place]
        place += 1
        if (kind, value) in (("sign", "_"), ("sign", "^")):
            down = 3 if value == "_" else -5
            inside = [tokens[place]]
            if inside == [("sign", "{")]:
                end = tokens.index(("sign", "}"), place)
                inside, place = tokens[place + 1:end], end
            place += 1
            result += f'<tspan font-size="75%" dy="{down - shift}">{"".join(symbol(*token) for token in inside)}</tspan>'
            shift = down
        else:
            text = symbol(kind, value)
            if shift:
                text, shift = f'<tspan dy="{-shift}">{text if not text.startswith("<") else html.escape(value)}</tspan>' if not text.startswith("<") else \
                    text.replace("<tspan ", f'<tspan dy="{-shift}" ', 1), 0
            result += text
    return result
