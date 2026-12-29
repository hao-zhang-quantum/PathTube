# The guide

The web site in `docs/guide/`, together with `docs/llms.txt` and `docs/llms-full.txt`, is made from this folder. An example is written once, as a
program that runs, and both the web page and the text for AI readers come from it.

| | |
|---|---|
| `examples/*.py` | the examples. `source.py` describes the form of the file |
| `figures/*.py` | the numbers in the figures, computed with the programs of the examples. `common.py` describes the form of the result |
| `interface.md`, `install.md` | the written pages. In `interface.md`, blocks marked `run` have to run, and blocks marked `fails` have to fail with the named error |
| `site.toml` | the levels, the order of the examples, and the version of the package that computed the results, with its fingerprint |
| `results/` | what the programs printed, written by `run.py` |
| `trace_numbers.py` | finds the line of the program behind every number of the output |
| `pages.py`, `render.py`, `markdown.py` | the web pages and their Markdown |
| `plots.py`, `colours.py`, `mathml.py` | figures as SVG, colour maps with equal steps, and formulas as MathML |
| `theme/` | the style and the scripts of the pages |

After a change, with PathTube installed:

```bash
python guide/run.py bloch_oscillations             # one example, with its changes and its test
python guide/run.py --figures bloch_oscillations   # the numbers in its figure
python guide/run.py --interface                    # the interface page
python guide/build.py                              # the pages, needs Python 3.11 and no package
python guide/build.py --draft                      # the same without the examples that have no results yet
```

`build.py` stops if a program, a change, a test, a figure or a block of the interface page is not what `run.py` has run, or if it was run with another
version of the package. It also lists the public names of the package that no page uses. It does not read the text: a number in a sentence has to be
compared with the output by hand. `run.py` stops if a program fails, or if it warns that an error is larger than the target.

A new example needs a program in `examples/`, a script of the same name in `figures/`, and a line in `site.toml`.
