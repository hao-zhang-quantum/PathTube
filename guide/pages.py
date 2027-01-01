"""The web pages: the gallery, the page of an example, and the pages that are written in Markdown."""
import html
import json
import re

from markdown import seconds
from plots import figure, thumbnail
from render import anchor, blocks, inline, listing, markdown_page, output, side_by_side

FILTERS = [("system", "System"), ("lattice", "Lattice"), ("evolution", "Evolution"), ("observable", "Observable")]
SUN = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="3.6"/><path d="M10 1.8v2.4M10 15.8v2.4M1.8 10h2.4M15.8 10h2.4M4.2 4.2l1.7 1.7M14.1 14.1l1.7 1.7M4.2 15.8l1.7-1.7M14.1 5.9l1.7-1.7"/></svg>'


WITHOUT_SCRIPTS = (".search, #menu, #theme, .views, .filters, .control, .choice, #copy-program, [data-copies], [data-show] { display: none; } "
                   "@media (max-width: 860px) { #sidebar { display: block; position: static; } }")


def attribute(text):
    return html.escape(text, quote=True)


def data(name, content):
    return f"(window.FIGURES ||= {{}})[{json.dumps(name)}] = {json.dumps(content, ensure_ascii=False, separators=(',', ':'))};"


def citation(site):
    paper = site["paper"]
    return f'{html.escape(paper["authors"])}, <i>{html.escape(paper["title"])}</i>, <a href="{paper["url"]}">{paper["number"]}</a> (2026)'


def sidebar(site, name, sections):
    """All pages, with the sections of this one, which are shown there if the window is too narrow for the list on the right."""
    def link(page, title):
        here = ' aria-current="page"' if page == name else ""
        inside = f'<ul class="inside">{contents(sections)}</ul>' if here and sections else ""
        return f'<li><a href="{page}.html"{here}>{html.escape(title)}</a>{inside}</li>'

    def listed(title, pages, tag="h2"):
        return (f"<{tag}>{html.escape(title)}</{tag}>" if title else "") + "<ul>" + "".join(link(*page) for page in pages) + "</ul>"

    levels = "".join(f'<h2>{html.escape(level["title"])}</h2>' + "".join(
        listed(title, [(item.name, item.entries["title"]) for item in items], "h3") for title, items in level["groups"]) for level in site["level"])
    return listed("", [("index", "Examples"), ("install", "Install")]) + levels + listed("Reference", [("interface", "Interface")])


def contents(sections):
    return "".join(f'<li class="depth{depth}"><a href="#{place}">{html.escape(title)}</a></li>' for depth, place, title in sections)


def frame(site, name, title, description, body, text, sections=(), scripts=()):
    """A complete page. `text` is what an AI reader gets, shown by the button next to the title."""
    source = "../llms.txt" if name == "index" else f"{name}.md"
    loads = "\n".join(f'<script src="data/{script}.js"></script>' for script in ("search", *scripts))
    toc = f'<nav class="toc" aria-label="On this page"><h2>On this page</h2><ul>{contents(sections)}</ul></nav>' if sections else ""
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{attribute(description)}">
<link rel="alternate" type="text/markdown" href="{source}">
<link rel="stylesheet" href="style.css">
<noscript><style>{WITHOUT_SCRIPTS}</style></noscript>
<script>try {{ document.documentElement.dataset.theme = localStorage.getItem("theme") || "light"; }} catch {{}}</script>
</head>
<body class="{'wide' if not sections else 'page'}">
<a class="skip" href="#main">Skip to the content</a>
<header class="top">
  <button type="button" id="menu" aria-expanded="false" aria-controls="sidebar">Menu</button>
  <a class="name" href="index.html">PathTube</a>
  <div class="search" role="search"><input type="search" id="search" placeholder="Search" aria-label="Search the documentation" role="combobox" aria-expanded="false"
    aria-controls="found" aria-autocomplete="list" autocomplete="off" spellcheck="false"><kbd aria-hidden="true">/</kbd><ul id="found" role="listbox" aria-label="Results" hidden></ul><span id="hits" class="unseen" role="status"></span></div>
  <a class="version" href="{site['source']}/blob/main/CHANGELOG.md" title="What is new in this version">{site['version']}</a>
  <a class="code" href="{site['source']}">GitHub</a>
  <button type="button" id="theme" aria-label="Dark mode" aria-pressed="false">{SUN}</button>
</header>
<div class="columns">
<nav id="sidebar" aria-label="Pages">{sidebar(site, name, sections)}
<p class="elsewhere"><a href="{site['source']}/blob/main/CHANGELOG.md">Version {site['version']}</a> <a href="{site['source']}">GitHub</a></p></nav>
<main id="main" tabindex="-1">
{body}
<section id="text" aria-label="This page as text" hidden><div class="bar"><a href="{source}">{source.split('/')[-1]}</a><button type="button" class="small" data-copies="source">Copy</button></div>
<pre id="source" tabindex="0">{html.escape(text, quote=False)}</pre></section>
<footer>{'' if name == 'index' else f'<p>{citation(site)}</p>'}<p class="links"><a href="../index.html">Project page</a> <a href="../tutorial/index.html">Tutorial</a> <a href="{site['source']}">Source code</a></p></footer>
</main>
{toc}
</div>
{loads}
<script src="site.js"></script>{chr(10) + chr(60) + 'script src="figure.js"></script>' if scripts else ""}
</body>
</html>"""


def head(title, above=""):
    return (f'<div class="head"><div>{above}<h1>{html.escape(title)}</h1></div>'
            '<div class="views" role="group" aria-label="View"><button type="button" data-view="page" aria-pressed="true">Page</button>'
            '<button type="button" data-view="text" aria-pressed="false">Text for AI</button></div></div>')


def facts(item):
    entries = item.entries
    return [("Size", entries["size"]), ("Run time", seconds(item.record["program"]["seconds"])), ("Compared with", entries["reference"])]


def home(site, index):
    items = [item for level in site["level"] for item in level["examples"]]
    selects = "".join(
        f'<label>{label} <select data-key="{key}"><option value="">any</option>'
        + "".join(f"<option>{html.escape(value)}</option>" for value in dict.fromkeys(item.entries[key] for item in items)) + "</select></label>"
        for key, label in FILTERS)
    levels = "\n".join(
        f'<section class="level" id="{level["name"]}"><div class="title"><h2>{html.escape(level["title"])}</h2><p>{html.escape(level["text"])}</p></div>\n'
        + "".join(f'<div class="group">{f"<h3>{html.escape(title)}</h3>" if title else ""}<div class="cards">{"".join(card(item, "h4" if title else "h3") for item in items)}</div></div>'
                  for title, items in level["groups"]) + "</section>" for level in site["level"])
    body = f"""<div id="page">
{head(site["name"])}
<p class="lead">{html.escape(site["about"])}</p>
<div class="start"><pre data-copy="" tabindex="0"><code>pip install pathtube</code></pre><p>{html.escape(site["summary"])}</p></div>
<form class="filters" aria-label="Filter the examples">{selects}<button type="reset" class="small" hidden>Clear</button><output></output></form>
{levels}
{chapters(site)}
<section class="cite" id="citation"><h2>Citation</h2><p>{citation(site)}</p><pre data-copy="" tabindex="0"><code>{html.escape(site["paper"]["bibtex"].strip(), quote=False)}</code></pre></section>
</div>"""
    return frame(site, "index", f"{site['name']} documentation", site["about"], body, index)


def chapters(site):
    """Where the examples belong in textbooks."""
    examples = {item.name: item for level in site["level"] for item in level["examples"]}
    books = "".join(
        f'<table><thead><tr><th colspan="2">{html.escape(book["title"])}</th></tr></thead><tbody>' + "".join(
            f'<tr><td>{html.escape(chapter)}</td><td>' + ", ".join(
                f'<a href="{name}.html">{html.escape(examples[name].entries["title"])}</a>' for name in names if name in examples) + "</td></tr>"
            for chapter, names in book["chapters"]) + "</tbody></table>" for book in site["textbook"])
    return f'<section class="textbooks" id="textbooks"><h2>By textbook chapter</h2>\n<p>The examples were written for this site and are sorted here by the subject of the chapter.</p>\n{books}</section>'


def card(item, tag="h3"):
    entries = item.entries
    tags = " ".join(f'data-{key}="{attribute(entries[key])}"' for key, _ in FILTERS)
    rows = "".join(f"<div><dt>{name}</dt><dd>{html.escape(value)}</dd></div>" for name, value in facts(item))
    return f"""
<article class="card" {tags}><div class="thumb" aria-hidden="true">{thumbnail(item.figure)}</div>
<div><{tag}><a href="{item.name}.html">{html.escape(entries['title'])}</a></{tag}><p>{html.escape(entries['summary'])}</p><dl>{rows}</dl></div></article>"""


def upper(error):
    """The next larger number with one digit, for a sentence that says `at most`."""
    if error == 0:
        return "All estimated errors are 0."
    if error < 1e-6:                                                         # rounding errors of the computer
        return "All estimated errors are smaller than 0.000001."
    power = 0
    while error * 10 ** power < 1:
        power += 1
    return f"The estimated errors are at most {-(-error * 10 ** power // 1) / 10 ** power:.{power}f}."


def figure_section(item):
    panels, content = figure(item.figure)
    kinds = [panel["kind"] for panel in item.figure["panels"]]
    drawn = "".join(f'<div class="panel" data-panel="{number}" data-kind="{kind}" tabindex="0" role="group" aria-label="Panel ({"abc"[number]}). The arrow keys read out its values.">{svg}</div>' for number, (kind, svg) in enumerate(zip(kinds, panels)))
    start, last = content["start"], len(content["labels"]) - 1
    return f"""<figure id="figure" data-figure="{item.name}">
<div class="control"><label for="setting">{html.escape(item.figure['control'])}</label><input type="range" id="setting" min="0" max="{last}" value="{start}" aria-valuetext="{attribute(content['spoken'][start])}">
<output for="setting">{content['labels'][start]}</output><span class="read" role="status"></span></div>
<div class="panels">{drawn}</div>
<figcaption>{inline(item.entries['caption'])} {upper(item.figure['error'])}</figcaption></figure>""", content


def example(site, item, text, before, after):
    """The page of an example, and the content of its data file."""
    entries, record = item.entries, item.record
    drawn, content = figure_section(item)
    paper = f'<p class="paper">Paper: <a href="{entries["paper_url"]}">{html.escape(entries["paper"])}</a></p>' if "paper" in entries else ""
    rows = [*facts(item)[:2], ("Compared with", entries["reference"]), ("Evolution", entries["evolution"]), ("Observable", entries["observable"])]
    versions = [version(item, 0, None, record["program"])] + [version(item, number, change, change.record) for number, change in enumerate(item.changes, 1)]
    options = "".join(f'<option value="{number}">{html.escape(change.title)}</option>' for number, change in enumerate(item.changes, 1))
    changes = "\n".join(
        f'<section class="change"><h3 id="{anchor(change.title)}">{html.escape(change.title)}</h3>\n{blocks(change.text)}\n{side_by_side(item.program, change)}\n'
        f'<div class="bar"><h4>Output</h4><span>{seconds(change.record["seconds"])}</span><button type="button" class="small" data-show="{number}">Show in the program</button></div>'
        f'<pre class="output" tabindex="0">{html.escape(change.record["output"], quote=False)}</pre></section>' for number, change in enumerate(item.changes, 1))
    sections = [(1, "figure", "Figure"), (1, "model", "Model"), (1, "observable", "Observable"), (1, "program", "Program"), (1, "output", "Output"), (1, "check", "Why the result is right"),
                (1, "variations", "Variations")] + [(2, anchor(change.title), change.title) for change in item.changes]
    body = f"""<div id="page">
{head(entries["title"], f'<p class="above">{html.escape(item.level["title"])}</p>')}
<p class="lead">{inline(item.problem)}</p>{paper}
<dl class="facts">{"".join(f"<div><dt>{name}</dt><dd>{html.escape(value)}</dd></div>" for name, value in rows)}</dl>
{drawn}
<section><h2 id="model">Model</h2>
{blocks(item.model)}</section>
<section><h2 id="observable">Observable</h2>
{blocks(item.observable)}</section>
<section class="run"><div class="bar"><h2 id="program">Program</h2><label class="choice">Show <select id="version"><option value="0">as written</option>{options}</select></label>
<a href="{item.name}.py" download data-version="0">Download</a><button type="button" class="small" id="copy-program">Copy</button></div>
{"".join(program for program, _, _ in versions)}
<div class="bar"><h2 id="output">Output</h2>{"".join(note for _, note, _ in versions)}</div>
{"".join(printed for _, _, printed in versions)}</section>
<section><h2 id="check">Why the result is right</h2>
{blocks(item.check)}</section>
<section><h2 id="variations">Variations</h2>
<p>A few changed lines turn the program above into one for a related question. Gray lines are from the program above, and the blue lines replace them.
Every variation was run, and its output is shown.</p>
{changes}</section>
{neighbours(before, after)}
</div>"""
    return frame(site, item.name, f"{entries['title']} | PathTube", entries["summary"], body, text, sections, [item.name]), content


def version(item, number, change, record):
    """The program, a note on its output, and the output. Those of the changes are hidden until one is chosen."""
    mark, hidden = f"c{number}" if number else "", " hidden" if number else ""
    title = f"Program with the change: {change.title}" if change else "Program"
    program = f'<pre class="program" data-version="{number}" tabindex="0" aria-label="{attribute(title)}"{hidden}><code>{listing(item.program, change, mark)}</code></pre>\n'
    note = f'<span data-version="{number}"{hidden}>{seconds(record["seconds"])} on a CPU. Underlined numbers link to the line that computes them.</span>'
    return program, note, f'<pre class="output" data-version="{number}" tabindex="0"{hidden}>{output(record, mark)}</pre>'


def neighbours(before, after):
    link = lambda item, word: f'<a href="{item.name}.html"><span>{word}</span> {html.escape(item.entries["title"])}</a>' if item else "<span></span>"
    return f'<nav class="next" aria-label="Neighbouring examples">{link(before, "Previous")}{link(after, "Next")}</nav>'


def written(site, name, text, description):
    """A page that is written in Markdown."""
    page = markdown_page(text)
    title = re.match(r"# (.*)", text)[1]
    sections = [(1, anchor(heading), heading) for heading in re.findall(r"^## (.*)", text, re.M)]
    body = f'<div id="page">\n{head(title)}\n{page.partition("</h1>")[2]}\n</div>'
    return frame(site, name, f"{title} | PathTube", description, body, text, sections)


def search(site, written_pages):
    """[title, where it is, address, more words] of everything that can be found."""
    found = []
    for level in site["level"]:
        for item in level["examples"]:
            entries, page = item.entries, f"{item.name}.html"
            words = " ".join([entries["summary"], entries["find"], *(entries[key] for key, _ in FILTERS), entries.get("paper", "")])
            found.append([entries["title"], level["title"], page, words])
            found += [[change.title, entries["title"], f"{page}#{anchor(change.title)}", re.sub(r"[$\\]", "", " ".join(change.text))] for change in item.changes]
    for name, title, text in written_pages:
        found.append([title, "", f"{name}.html", ""])
        prose = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
        for heading, words in re.findall(r"^##+ ([^\n]*)\n(.*?)(?=^##|\Z)", prose, flags=re.S | re.M):
            found.append([heading.strip("`"), title, f"{name}.html#{anchor(heading)}", " ".join(re.sub(r"[$\\|*]", " ", words).split())[:600]])
        for place, code in re.findall(r"^### `([^`]+)`\n\n```python\n(.*?)^```", text, flags=re.S | re.M):
            for line in code.replace("\n    ", " ").splitlines():
                found.append([line.partition("(")[0], f"{title}, {place}", f"{name}.html#{anchor(place)}", line])
    return f"window.SEARCH = {json.dumps(found, ensure_ascii=False, separators=(',', ':'))};"
