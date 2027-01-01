"""Reads an example. An example is one Python file that runs as it is:

    # /// script ... # ///     dependencies, and the entries of the guide in [tool.guide] (PEP 723)
    \"\"\"...\"\"\"                 the problem
    # %% Model                 comments, with formulas in LaTeX: $...$ in the text, or a paragraph indented by four spaces
    # %% Observable            comments: what is measured, as a formula and in Pauli operators
    # %% Program               the program
    # %% Check                 comments: why the result is right
    # %% Change: title         comments, followed by whole lines to remove (# - ...) and to insert (# + ...)
    # %% Test                  code that is run together with the program, but not shown

The web page, the Markdown page and llms-full.txt are all made from it."""
import ast
import hashlib
import re
from pathlib import Path

try:
    import tomllib
except ImportError:                                   # before Python 3.11
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"


class Change:
    """A variation of the program: prose, and hunks of (removed lines, inserted lines)."""

    def __init__(self, title, comments):
        self.title, self.hunks, prose = title, [], []
        for line in comments:
            sign, code = line[2:3], line[4:]
            if line.startswith(("# - ", "# + ")) or line in ("# -", "# +"):
                if not self.hunks or (sign == "-" and self.hunks[-1][1]):
                    self.hunks.append(([], []))
                self.hunks[-1][sign == "+"].append(code)
            else:
                prose.append(line)
        self.text = uncomment(prose)

    def apply(self, program):
        """The changed program. Every removed block has to occur exactly once."""
        text = "\n" + program + "\n"
        for removed, inserted in self.hunks:
            old, new = ("\n" + "\n".join(lines) + "\n" for lines in (removed, inserted))
            if not removed or text.count(old) != 1:
                raise ValueError(f"{self.title}: {removed} occurs {text.count(old)} times")
            text = text.replace(old, new)
        return text[1:-1]


class Example:
    def __init__(self, path):
        self.path, self.name, self.source = Path(path), Path(path).stem, Path(path).read_text(encoding="utf-8")
        header, _, body = self.source.partition("# ///\n")
        header = [line[2:] for line in header.splitlines()[1:]]
        self.entries = tomllib.loads("\n".join(header))["tool"]["guide"]
        self.wrapped = re.match(r'"""(.*?)"""', body, re.S)[1]
        self.problem = " ".join(self.wrapped.split())
        parts = re.split(r"^# %% (.*)\n", body, flags=re.M)[1:]
        sections = [(title, text.strip("\n")) for title, text in zip(parts[::2], parts[1::2])]
        by_title = dict(sections)
        unknown = [title for title in by_title if title not in ("Model", "Observable", "Program", "Check", "Test") and not title.startswith("Change: ")]
        if unknown:
            raise ValueError(f"{self.path.name} has a section {unknown[0]!r}")
        self.model, self.observable, self.check = (uncomment(by_title[title].splitlines()) for title in ("Model", "Observable", "Check"))
        self.program, self.test = by_title["Program"], by_title["Test"]
        self.changes = [Change(title[8:], text.splitlines()) for title, text in sections if title.startswith("Change: ")]

    def file(self):
        """What a reader downloads: the problem and the program, with the dependencies for `uv run`."""
        return f'# /// script\n# dependencies = ["pathtube"]\n# ///\n"""{self.wrapped}"""\n{self.program}'

    def tested(self):
        """The program without its output, followed by the test."""
        return self.program.replace('__name__ == "__main__"', "False") + "\n\n" + self.test

    def namespace(self):
        """The functions of the program and of its test. Nothing is printed and nothing is tested."""
        names = {"__name__": self.name}
        exec(compile(self.program, str(self.path), "exec"), names)
        exec(compile(ast.Module(self.definitions_of_the_test(), []), str(self.path), "exec"), names)
        return names

    def definitions_of_the_test(self):
        return [node for node in ast.parse(self.test).body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]


def uncomment(lines):
    """Paragraphs of comments. Lines that are indented by four spaces are formulas and keep their line breaks."""
    blocks = "\n".join(line[2:] for line in lines).strip("\n").split("\n\n")
    return [block if block.startswith("    ") else " ".join(block.split()) for block in blocks if block.strip()]


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def meaning(node):
    """A program without everything that has no influence on its numbers: comments, line breaks, docstrings, and what it prints when it is started.
    The text is the same for all versions of Python."""
    if isinstance(node, list):
        return "[" + ", ".join(meaning(item) for item in node if not has_no_influence(item)) + "]"
    if isinstance(node, ast.AST):
        return type(node).__name__ + "(" + ", ".join(f"{name}={meaning(value)}" for name, value in ast.iter_fields(node) if value not in (None, [])) + ")"
    return repr(node)


def has_no_influence(statement):
    return (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            or isinstance(statement, ast.If) and isinstance(statement.test, ast.Compare) and getattr(statement.test.left, "id", "") == "__name__")


def figure_fingerprint(name):
    """Of everything that the numbers of a figure depend on: its script, the program of the example, and the functions that its test defines."""
    example = Example(EXAMPLES / f"{name}.py")
    scripts = [(HERE / "figures" / f"{script}.py").read_text(encoding="utf-8") for script in (name, "common")]
    return fingerprint("".join(meaning(ast.parse(text)) for text in (*scripts, example.program)) + meaning(example.definitions_of_the_test()))


def package_fingerprint(folder):
    """Of all source files of the package, without the number of its version, so that nothing on a page is older than the package."""
    files = sorted(path for path in Path(folder).iterdir() if path.suffix in (".py", ".cpp", ".h"))
    text = "".join(path.name + "\n" + path.read_text(encoding="utf-8") for path in files)
    return fingerprint(re.sub(r"^__version__ = .*\n", "", text, flags=re.M))


def all_examples():
    return [Example(path) for path in sorted(EXAMPLES.glob("*.py"))]


def code_blocks(markdown):
    """(words after the backticks, code) of all Python blocks. Every one has to say whether it runs or fails."""
    found = re.findall(r"^```(python[^\n]*)\n(.*?)^```", markdown, flags=re.S | re.M)
    for words, code in found:
        if not re.fullmatch(r"python (run|fails \w+)", words):
            raise ValueError(f"mark this block with run or fails: {code}")
    return found
