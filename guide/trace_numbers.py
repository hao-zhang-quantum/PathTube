"""Where the numbers in the output of a program come from.

`python trace_numbers.py program.py` runs the program with marks around everything that an f-string in a print() inserts. `numbers(program, output)`
removes the marks and says for every number which lines of the program compute it: the line that assigns the variable, or the function that is called."""
import ast
import re
import sys
from pathlib import Path

BEGIN, MIDDLE, END = "\x01", "\x02", "\x03"
MARK = re.compile(f"{BEGIN}(\\d+){MIDDLE}([^{END}]*){END}")


class Marks(ast.NodeTransformer):
    def __init__(self, tree):
        self.functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assigned, self.loops, self.lines = {}, {}, []
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.comprehension)):
                for name, values in runs_through(node.target, node.iter):
                    self.loops.setdefault(name, []).append((node.target.lineno, values))
            elif isinstance(node, ast.Assign):
                for name in (name for target in node.targets for name in ast.walk(target) if isinstance(name, ast.Name)):
                    self.assigned.setdefault(name.id, []).append((node.lineno, node.end_lineno))

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            for text in (argument for argument in node.args if isinstance(argument, ast.JoinedStr)):
                text.values = [self.marked(value) if isinstance(value, ast.FormattedValue) else value for value in text.values]
        return node

    def marked(self, value):
        found = self.origin(value.value, value.value.lineno)
        if found is None:
            return value
        self.lines.append(found)
        shown = ast.JoinedStr([ast.Constant(f"{BEGIN}{len(self.lines) - 1}{MIDDLE}"), value, ast.Constant(END)])
        return ast.FormattedValue(shown, -1, None)

    def origin(self, expression, line):
        """(first line, last line), or None for a number that was not computed: a parameter, a time, or the variable of a loop that only counts."""
        names = [node.id for node in ast.walk(expression) if isinstance(node, ast.Name)]
        if isinstance(expression, ast.Attribute) and expression.attr == "times":
            return None
        for name in names:
            if name in self.functions:
                return self.functions[name].lineno, self.functions[name].end_lineno
        for name in names:
            loops = [values for first, values in self.loops.get(name, []) if first <= line]
            before = [lines for lines in self.assigned.get(name, []) if lines[0] <= line]
            found = self.origin(loops[-1], line) if loops else before[-1] if before and not name.isupper() else None
            if found:
                return found
        return None


def runs_through(target, values):
    """(name, expression) for every variable of a loop. In a loop over zip() each variable has its own expression."""
    function = getattr(getattr(values, "func", None), "id", "")
    if isinstance(values, ast.Subscript) and isinstance(values.slice, ast.Slice):
        return runs_through(target, values.value)
    if function in ("list", "sorted", "reversed"):
        return runs_through(target, values.args[0])
    if function == "enumerate" and isinstance(target, ast.Tuple):
        return runs_through(target.elts[1], values.args[0])
    if function == "zip" and isinstance(target, ast.Tuple):
        return [pair for part, value in zip(target.elts, values.args) for pair in runs_through(part, value)]
    return [(name.id, values) for name in ast.walk(target) if isinstance(name, ast.Name)]


def marked(program):
    """The syntax tree with marks, and for every mark the lines that it stands for."""
    tree = ast.parse(program)
    marks = Marks(tree)
    return ast.fix_missing_locations(marks.visit(tree)), marks.lines


def numbers(program, output):
    """The output without marks, and [[line of the output, first column, last column, first line of the program, last line of the program], ...]."""
    plain, found, lines = [], [], marked(program)[1]
    for row, text in enumerate(output.split("\n")):
        shown = ""
        for number, piece in enumerate(MARK.split(text)):
            if number % 3 == 0:
                shown += piece
            elif number % 3 == 1:
                origin = lines[int(piece)]
            else:
                blank = len(piece) - len(piece.lstrip())
                found.append([row, len(shown) + blank, len(shown) + len(piece.rstrip()), *origin])
                shown += piece
        plain.append(shown)
    return "\n".join(plain), found


if __name__ == "__main__":
    exec(compile(marked(Path(sys.argv[1]).read_text(encoding="utf-8"))[0], sys.argv[1], "exec"), {"__name__": "__main__"})
