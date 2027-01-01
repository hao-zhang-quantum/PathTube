"""The pages for AI readers: one Markdown file for each example, llms.txt with the list, and llms-full.txt with everything."""
import re

FACTS = [("system", "System"), ("lattice", "Lattice"), ("evolution", "Evolution"), ("observable", "Observable"), ("size", "Size"),
         ("reference", "Compared with")]


def seconds(value):
    return f"{value:.0f} s" if value >= 1 else "less than 1 s"


def prose(paragraphs):
    return "\n\n".join(f"$$\n{text.strip()}\n$$" if text.startswith("    ") else text for text in paragraphs)


def citation(site):
    paper = site["paper"]
    return f"{paper['authors']}, {paper['title']}, [{paper['number']}]({paper['url']}) (2026)"


def example(site, item):
    """The page of one example."""
    entries, record = item.entries, item.record
    facts = "\n".join(f"- {label}: {entries[key]}" for key, label in FACTS)
    if "paper" in entries:
        facts += f"\n- Paper: [{entries['paper']}]({entries['paper_url']})"
    changes = []
    for change in item.changes:
        lines = "\n\n".join("\n".join([f"-{line}" for line in removed] + [f"+{line}" for line in inserted]) for removed, inserted in change.hunks)
        changes.append(f"### {change.title}\n\n{prose(change.text)}\n\n```diff\n{lines}\n```\n\nOutput ({seconds(change.record['seconds'])}):\n\n"
                       f"```text\n{change.record['output']}\n```")
    parts = [
        f"# {entries['title']}\n\n{item.problem}\n\n{facts}",
        f"## Model\n\n{prose(item.model)}",
        f"## Observable\n\n{prose(item.observable)}",
        f"## Program\n\nComplete, for `pip install pathtube` ({site['version']}).\n\n```python\n{item.program}\n```",
        f"## Output\n\nPrinted by this program in {seconds(record['program']['seconds'])} on a CPU.\n\n```text\n{record['program']['output']}\n```",
        f"## Why the result is right\n\n{prose(item.check)}",
        "## Variations\n\nA few changed lines turn the program above into one for a related question. "
        "Every variation was run, and its output is shown.\n\n" + "\n\n".join(changes),
        f"## Citation\n\nThe paper about PathTube: {citation(site)}."]
    return re.sub(r"\]\((\w+)\.html\)", rf"]({site['address']}{site['folder']}/\1.md)", "\n\n".join(parts))


def index(site):
    """llms.txt. See llmstxt.org for the form."""
    address = site["address"] + site["folder"] + "/"
    text = f"""# {site['name']}

> {site['about']}

PathTube is newer than the training data of most language models. Function names guessed from other packages will be wrong, so start from an example.

How to write a program for a new problem:

1. Open the example that is closest to the problem, and copy its program. It is complete and was run as shown.
2. Change the lines that differ. The section "Variations" of every example shows tested changes with their output.
3. Take names, units and signs from [the interface]({address}interface.md). It also lists the mistakes that give a wrong number without an error message.
4. Compare with an independent value before trusting the result, as the examples do, and print `estimated_error` next to `value`.

- [All pages in one file]({site['address']}llms-full.txt)
- [Interface]({address}interface.md): signatures, units, signs, common mistakes, limits
- [Install]({address}install.md): requirements, threads, memory
- To cite PathTube: {citation(site)}
"""
    for level in site["level"]:
        text += f"\n## {level['title']}\n"
        for title, items in level["groups"]:
            text += f"\n### {title}\n\n" if title else "\n"
            for item in items:
                entries = item.entries
                text += (f"- [{entries['title']}]({address}{item.name}.md): {entries['find']}. {entries['summary']} "
                         f"({entries['system']}; {entries['lattice']}; {entries['evolution']}; {entries['observable']}; {entries['size']})\n")
    return text


def everything(site, interface, install):
    install = install.replace("](../", "](")                       # this file lies one folder higher
    pages = [index(site), install, interface] + [example(site, item) for level in site["level"] for item in level["examples"]]
    return "\n\n---\n\n".join(page.strip() for page in pages)
