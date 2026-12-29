"""From the text of an example to HTML and to Markdown."""
import html
import io
import keyword
import re
import tokenize

from mathml import mathml


def inline(text):
    """`code`, $formulas$, **bold** and [links](...)."""
    pieces = re.split(r"(`[^`]+`|\$[^$]+\$)", text)
    for number, piece in enumerate(pieces):
        if number % 2:
            pieces[number] = mathml(piece[1:-1]) if piece[0] == "$" else f"<code>{html.escape(piece[1:-1], quote=False)}</code>"
            continue
        piece = re.sub(r"(?<=\w)'(?=\w)", "’", html.escape(piece, quote=False).replace("\\|", "|"))
        piece = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', piece)
        pieces[number] = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", piece)
    # A sign after a formula stays on the same line
    return re.sub(r"(<math>(?:(?!</math>).)*</math>)([.,;:)]+)", r'<span class="kept">\1\2</span>', "".join(pieces))


def blocks(paragraphs):
    """Paragraphs, and formulas that are indented by four spaces."""
    return "\n".join(f'<div class="formula" tabindex="0">{mathml(text.strip(), display=True)}</div>' if text.startswith("    ") else f"<p>{inline(text)}</p>"
                     for text in paragraphs)


def highlighted(code):
    """The lines of a program with comments, strings, keywords and numbers marked."""
    lines = code.split("\n")
    marks = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code + "\n").readline):
            kind = {tokenize.COMMENT: "c", tokenize.STRING: "s", tokenize.NUMBER: "n"}.get(token.type)
            if token.type == tokenize.NAME and keyword.iskeyword(token.string):
                kind = "k"
            if token.type in (getattr(tokenize, name, None) for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")):
                kind = "s"
            if kind and token.string:
                marks.append((token.start, token.end, kind))
    except (tokenize.TokenError, IndentationError):
        return [html.escape(line, quote=False) for line in lines]
    by_line = {}
    for (first, left), (last, right), kind in marks:
        for row in range(first, last + 1):
            by_line.setdefault(row, []).append((left if row == first else 0, right if row == last else len(lines[row - 1]), kind))
    result = []
    for row, line in enumerate(lines, 1):
        text, position = "", 0
        for left, right, kind in by_line.get(row, []):
            left = max(left, position)
            text += html.escape(line[position:left], quote=False) + f'<i class="{kind}">{html.escape(line[left:right], quote=False)}</i>'
            position = max(right, position)
        result.append(text + html.escape(line[position:], quote=False))
    return result


def line(text, number, mark="", kind="span"):
    """One line of a program, with its number, which is not part of the text."""
    return f'<{kind} id="{mark}L{number}" data-n="{number}">{text}\n</{kind}>'


def listing(program, changed=None, mark=""):
    """A program as HTML. With `changed`, a Change, the inserted lines are marked and the removed ones stay visible above them."""
    if changed is None:
        return "".join(line(text, number, mark) for number, text in enumerate(highlighted(program), 1))
    old, new = highlighted(program), highlighted(changed.apply(program))
    rows, i, j = [], 0, 0
    for start, removed, inserted in places(program, changed):
        while i < start:
            rows.append(line(new[j], j + 1, mark))
            i, j = i + 1, j + 1
        rows += [f"<del>{old[i + k]}\n</del>" for k in range(removed)]
        rows += [line(new[j + k], j + k + 1, mark, "ins") for k in range(inserted)]
        i, j = i + removed, j + inserted
    return "".join(rows + [line(text, number, mark) for number, text in enumerate(new[j:], j + 1)])


def side_by_side(program, changed):
    """The removed and the inserted lines of every hunk next to each other, with the numbers that they have in the two programs."""
    old, new, shift, parts = highlighted(program), highlighted(changed.apply(program)), 0, []
    for start, removed, inserted in places(program, changed):
        sides = [(old[start:start + removed], start + 1, "old", "In the program"), (new[start + shift:start + shift + inserted], start + shift + 1, "new", "With the change")]
        for lines, first, kind, name in sides:
            source = (program if kind == "old" else changed.apply(program)).split("\n")
            indent = lambda number: len(source[number - 1]) - len(source[number - 1].lstrip()) + 2          # for the rest of a long line
            text = "".join(f'<span data-n="{number}" style="--in: {indent(number)}">{one}\n</span>' for number, one in enumerate(lines, first))
            parts.append(f'<pre class="{kind}" aria-label="{name}"><code>{text}</code></pre>')
        shift += inserted - removed
    return f'<div class="hunks"><p>In the program</p><p>With the change</p>{"".join(parts)}</div>'


def places(program, changed):
    """(index of the first changed line, number of removed lines, number of inserted lines) of every hunk, from top to bottom."""
    lines = program.split("\n")
    start = lambda removed: next(i for i in range(len(lines)) if lines[i:i + len(removed)] == removed)
    return sorted((start(removed), len(removed), len(inserted)) for removed, inserted in changed.hunks)


def output(record, mark=""):
    """What a program printed. Every number is a link to the lines that compute it. Only those of the first row are in the tab order, because the
    rows repeat the same links."""
    rows, by_row, seen = record["output"].split("\n"), {}, set()
    for row, left, right, first, last in record["numbers"]:
        by_row.setdefault(row, []).append((left, right, first, last))
    for row, links in by_row.items():
        text, place = "", 0
        for left, right, first, last in links:
            where = f"line {first}" if first == last else f"lines {first} to {last}"
            order = "" if (left, first) not in seen and len(seen) < 8 else ' tabindex="-1"'
            seen.add((left, first))
            text += f'{html.escape(rows[row][place:left], quote=False)}<a href="#{mark}L{first}" data-to="{last}" title="Computed in {where}"{order}>'
            text += f"{html.escape(rows[row][left:right], quote=False)}</a>"
            place = right
        rows[row] = text + html.escape(rows[row][place:], quote=False)
    return "\n".join(html.escape(text, quote=False) if row not in by_row else text for row, text in enumerate(rows))


def markdown_page(text):
    """The small part of Markdown that interface.md uses: headings, paragraphs, lists, tables, code."""
    parts, chunks = [], re.split(r"^```([^\n]*)\n(.*?)^```\n?", text, flags=re.S | re.M)
    for prose, words, code in zip(chunks[::3], chunks[1::3] + [""], chunks[2::3] + [""]):
        for block in re.split(r"\n\s*\n", prose.strip("\n")):
            if block.strip():
                parts.append(markdown_block(block))
        if code:
            kind = ' class="fails"' if "fails" in words else ""
            text = "\n".join(highlighted(code.rstrip()) if words.startswith("python") else [html.escape(code.rstrip(), quote=False)])
            parts.append(f'<pre{kind} data-copy="" tabindex="0"><code>{text}</code></pre>')
    return "\n".join(parts)


def markdown_block(block):
    heading = re.match(r"(#+) (.*)", block)
    if heading:
        level, title = len(heading[1]), heading[2]
        return f'<h{level} id="{anchor(title)}">{inline(title)}</h{level}>'
    if block.startswith("|"):
        rows = [[inline(cell.strip()) for cell in re.split(r"(?<!\\)\|", line)[1:-1]] for line in block.split("\n") if not re.match(r"\|[-|: ]*-[-|: ]*\|$", line)]
        head = "<thead><tr>" + "".join(f'<th scope="col">{cell}</th>' for cell in rows[0]) + "</tr></thead>" if any(rows[0]) else ""
        names = [re.sub(r"<[^>]*>", "", cell) for cell in rows[0][1:]] if len(rows[0]) > 2 else [""]          # for narrow windows, where the head is hidden
        body = "".join(f'<tr><th scope="row">{row[0]}</th>' + "".join(f'<td data-head="{html.escape(name)}">{cell}</td>' if name else f"<td>{cell}</td>" for cell, name in zip(row[1:], names)) + "</tr>" for row in rows[1:])
        return f'<table>{head}<tbody>{body}</tbody></table>'
    if block.startswith("- "):
        items = [" ".join(item.split()) for item in re.split(r"^- ", block, flags=re.M)[1:]]
        return "<ul>" + "".join(f"<li>{inline(item)}</li>" for item in items) + "</ul>"
    return f"<p>{inline(' '.join(block.split()))}</p>"


def anchor(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
