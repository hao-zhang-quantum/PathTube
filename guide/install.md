# Install

```bash
pip install pathtube
```

PathTube needs Python 3.9 or later and NumPy, which pip installs as well. Packages with compiled kernels exist for Linux, macOS and Windows and for Python
3.9 to 3.14. On other systems pip compiles the kernels itself, with the C++17 compiler that it finds.

## Check the installation

```bash
python -c "import pathtube; print(pathtube.__version__)"
```

This prints {{version}}, the version that computed all numbers on this site.

## Run an example

Every example page has a link to download the program. It is complete and runs as it is.

```bash
python bloch_oscillations.py
```

## Threads and memory

A calculation uses as many threads as there are cores, at most 8. The environment variable `PATHTUBE_THREADS` sets another number. Memory stays below 4 GB, or
below half of the memory of a machine with less than 8 GB, unless `compute(memory_limit="24GB")` allows more. The program itself needs about 0.6 GB on top.

## With a language model

Every page of this site exists as Markdown as well: the button "Text for AI" shows it. [llms.txt](../llms.txt) lists all pages, and
[llms-full.txt](../llms-full.txt) has all of them in one file. PathTube is newer than the training data of most models, so give a model one of these files
before it writes a program.
