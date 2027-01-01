"""Makes the guide from examples/, interface.md, install.md, site.toml and results/. It needs Python 3.11 and nothing else, and computes nothing.

    python guide/build.py              writes docs/guide/, docs/llms.txt and docs/llms-full.txt
    python guide/build.py --draft      leaves out the examples that were not run yet

It stops if a program, a change, a test, a figure, a block of the interface page or the package itself is not the one that run.py has run."""
import json
import re
import shutil
import sys

import markdown
import pages
from source import HERE, all_examples, code_blocks, figure_fingerprint, fingerprint, package_fingerprint, tomllib

DOCS = HERE.parent / "docs"
OUT = DOCS / "guide"
PACKAGE = HERE.parent / "kernel" / "pathtube"


def result(name, package):
    """A file that run.py wrote, with the version of the package that site.toml names."""
    path = HERE / "results" / f"{name}.json"
    if not path.exists():
        sys.exit(f"{path.name} is missing. Run guide/run.py.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["package"] != package:
        sys.exit(f"{path.name} was made with another version of the package. Run guide/run.py again.")
    return record


def compare(name, found, text):
    if found != fingerprint(text):
        sys.exit(f"{name} has changed since it was run. Run guide/run.py again.")


def load():
    """The site, with every example, its record and its figure attached to its level."""
    site = tomllib.loads((HERE / "site.toml").read_text(encoding="utf-8"))
    examples = {example.name: example for example in all_examples()}
    for level in site["level"]:
        if "group" in level:
            level["examples"] = [name for group in level["group"] for name in group["examples"]]
    if "--draft" in sys.argv:
        ready = [name for name in examples if all((HERE / "results" / f"{name}{end}.json").exists() for end in ("", ".figure"))]
        print("Left out:", ", ".join(sorted(set(examples) - set(ready))) or "none")
        examples = {name: examples[name] for name in ready}
        for level in site["level"]:
            level["examples"] = [name for name in level["examples"] if name in ready]
    site["version"], package = site["package"]["version"], site["package"]["fingerprint"]
    if package != package_fingerprint(PACKAGE):
        print(f"Note: kernel/pathtube is not the version {site['version']} that computed the results.")
    for example in examples.values():
        example.record, example.figure = result(example.name, package), result(f"{example.name}.figure", package)
        compare(example.name, example.record["program"]["fingerprint"], example.program)
        compare(f"The test of {example.name}", example.record["test"]["fingerprint"], example.tested())
        if len(example.record["changes"]) != len(example.changes):
            sys.exit(f"{example.name} has a change that was not run.")
        for change, record in zip(example.changes, example.record["changes"]):
            change.record = record
            compare(f"{example.name}, {change.title}", record["fingerprint"], change.apply(example.program))
        if example.figure["fingerprint"] != figure_fingerprint(example.name):
            sys.exit(f"The figure of {example.name} is older than its program. Run guide/run.py --figures again.")
    for level in site["level"]:
        level["examples"] = [examples.pop(name) for name in level["examples"]]
        level["groups"] = groups(level)
        for example in level["examples"]:
            example.level = level
            if example.entries["level"] != level["name"]:
                sys.exit(f"{example.name} says that it belongs to {example.entries['level']}.")
    if examples:
        sys.exit(f"Not in site.toml: {', '.join(examples)}")
    return site


def groups(level):
    """[(title, examples)] of a level. A level that is not divided has one group without a title."""
    if "group" not in level:
        return [("", level["examples"])]
    found = {example.name: example for example in level["examples"]}
    return [(group["title"], [found[name] for name in group["examples"] if name in found]) for group in level["group"]]


def folded(line, width=100):
    """A long signature on several lines, broken after commas."""
    lines = [""]
    for part in re.split(r"(?<=, )", line):
        if len(lines[-1] + part.rstrip()) > width:
            lines = [*lines[:-1], lines[-1].rstrip(), "    "]
        lines[-1] += part
    return "\n".join(lines)


def load_interface(package):
    """interface.md with the messages of the mistakes and with the signatures filled in."""
    text = (HERE / "interface.md").read_text(encoding="utf-8")
    record, blocks = result("interface", package), code_blocks(text)
    if len(blocks) != len(record["blocks"]):
        sys.exit("interface.md has changed since it was run. Run guide/run.py --interface again.")
    for (kind, code), block in zip(blocks, record["blocks"]):
        compare("A block of interface.md", block["fingerprint"], code)
        shown = code.rstrip("\n") + (f"\n# {block['message']}" if block["message"] else "")
        text = text.replace(f"```{kind}\n{code}```", f"```python{' fails' if block['message'] else ''}\n{shown}\n```", 1)
    signatures = [f"### `{place}`\n\n```python\n" + "\n".join(map(folded, lines)) + "\n```" for place, lines in record["signatures"].items()]
    return text.replace("{{signatures}}", "\n\n".join(signatures))


def uncovered(site, interface):
    """The public names that neither an example nor the code of the interface page uses."""
    names = re.findall(r'"(\w+)"', re.search(r"__all__ = \[(.*?)\]", (PACKAGE / "__init__.py").read_text(encoding="utf-8"), re.S)[1])
    programs = "\n".join(text for level in site["level"] for example in level["examples"]
                         for text in [example.program] + [change.apply(example.program) for change in example.changes])
    return [name for name in names if not re.search(rf"\bpt\.{name}\b", programs + interface.partition("## Signatures")[0])]


def main():
    site = load()
    interface = load_interface(site["package"]["fingerprint"])
    install = (HERE / "install.md").read_text(encoding="utf-8").replace("{{version}}", site["version"])
    index, examples = markdown.index(site), [example for level in site["level"] for example in level["examples"]]
    files = {"../llms.txt": index, "../llms-full.txt": markdown.everything(site, interface, install), "index.html": pages.home(site, index),
             "data/search.js": pages.search(site, [("install", "Install", install), ("interface", "Interface", interface)])}
    for name, text, description in (("install", install, "Requirements, threads and memory."), ("interface", interface, "Signatures, units, signs and common mistakes.")):
        files |= {f"{name}.html": pages.written(site, name, text, description), f"{name}.md": text}
    for number, example in enumerate(examples):
        text = markdown.example(site, example)
        page, content = pages.example(site, example, text, examples[number - 1] if number else None, examples[number + 1] if number + 1 < len(examples) else None)
        files |= {f"{example.name}.html": page, f"{example.name}.md": text, f"{example.name}.py": example.file(), f"data/{example.name}.js": pages.data(example.name, content)}
    files |= {path.name: path.read_text(encoding="utf-8") for path in (HERE / "theme").iterdir() if path.suffix in (".css", ".js")}

    if missing := [example.name for example in examples if example.program not in files["../llms-full.txt"] or f"{example.name}.md" not in index]:
        raise SystemExit(f"The files for AI readers lack {', '.join(missing)}.")
    if OUT.exists():                                          # only now, when nothing can stop the build any more
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)
    for name, text in files.items():
        (OUT / name).write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    print(f"{len(examples)} examples written to {OUT}")
    if missing := uncovered(site, interface):
        print("Public names that no example uses yet: " + ", ".join(missing))


if __name__ == "__main__":
    main()
