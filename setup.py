"""Builds the C++ kernels. The compiler that Python itself was built with is tried first, then the others that are found on this computer.
A kernel counts as built when Python can load it. If no compiler gets that far, the installation stops and says what to install."""
import glob
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

MACOS, WINDOWS = sys.platform == "darwin", sys.platform == "win32"
KERNELS = [Pybind11Extension(f"pathtube._{name}", [f"kernel/pathtube/{name}.cpp"], depends=sorted(glob.glob("kernel/pathtube/*.h")), cxx_std=17,
                             extra_compile_args=["/O2"] if WINDOWS else ["-O3", "-pthread"], extra_link_args=[] if WINDOWS else ["-pthread"])
           for name in ("compiled_kernel", "state_vector")]
WHAT_TO_INSTALL = """
PathTube needs a C++17 compiler, and none on this computer could build its kernels. Install one, then install PathTube again:

    macOS                  xcode-select --install
    Debian, Ubuntu         sudo apt install g++
    Fedora, Red Hat        sudo dnf install gcc-c++
    Windows                Build Tools for Visual Studio, with "Desktop development with C++"
    any, without admin     conda install -c conda-forge cxx-compiler

If you have one in an unusual place, name it: CXX=/path/to/g++ pip install ...

What was tried:
"""


def other_compilers():
    """Commands of the C++ compilers on this computer, the most promising ones first."""
    if os.environ.get("CXX"):
        yield os.environ["CXX"].split()
    if MACOS:
        sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True).stdout.strip() if shutil.which("xcrun") else ""
        if sdk:                                                      # outdated headers of an earlier version may hide those of the SDK
            yield ["xcrun", "clang++", "-isysroot", sdk, "-nostdinc++", "-isystem", f"{sdk}/usr/include/c++/v1"]
    folders = [os.path.join(sys.prefix, "bin"), *os.environ.get("PATH", "").split(os.pathsep),
               "/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin", "/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin",
               *sorted(glob.glob("/opt/rh/*/root/usr/bin"), reverse=True)]
    for name in ("*-conda*-c++", "g++", "clang++", "c++", "g++-[0-9]*", "clang++-[0-9]*", "clang++-mp-[0-9]*"):
        for folder in folders:
            yield from ([program] for program in sorted(glob.glob(os.path.join(folder, name)), reverse=True))


def build_with(compiler, extension, target):
    """Compile and link in one command, without the settings that Python was built with."""
    include = [pybind11.get_include(), sysconfig.get_path("include"), sysconfig.get_path("platinclude")]
    processor = os.environ.get("ARCHFLAGS", "").split()              # for example "-arch x86_64" on a Mac with an Apple processor
    command = [*compiler, *processor, "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-fvisibility=hidden", "-pthread", *(f"-I{path}" for path in include),
               *extension.sources, *(["-bundle", "-undefined", "dynamic_lookup"] if MACOS else ["-shared"]), "-o", str(target)]
    subprocess.run(command, check=True, capture_output=True, text=True)


def load(name, target):
    """Load the kernel in a new Python, unless it is built for another computer."""
    processors = os.environ.get("ARCHFLAGS", "").replace("-arch", "").split()
    if os.environ.get("_PYTHON_HOST_PLATFORM") or (processors and platform.machine() not in processors):
        return
    code = "import importlib.util, sys; spec = importlib.util.spec_from_file_location(*sys.argv[1:]); " \
           "spec.loader.exec_module(importlib.util.module_from_spec(spec))"
    subprocess.run([sys.executable, "-c", code, name, str(target)], check=True, capture_output=True, text=True)


def reason(error):
    lines = (getattr(error, "stderr", None) or str(error)).strip().splitlines()
    return next((line for line in lines if "error" in line.lower()), lines[-1] if lines else type(error).__name__).strip()


class BuildKernels(build_ext):
    working_compiler = None                                          # the one that built the first kernel, if Python's own could not

    def finalize_options(self):
        super().finalize_options()
        self.force = self.force or bool(os.environ.get("ARCHFLAGS"))   # what is there already may be built for another processor

    def build_extension(self, extension):
        target, tried = Path(self.get_ext_fullpath(extension.name)).resolve(), []
        if self.working_compiler is None:
            try:
                super().build_extension(extension)
                return load(extension.name, target)
            except Exception as error:                               # whatever goes wrong here, another compiler may still work
                tried.append(f"    the compiler of Python: {reason(error)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        for compiler in [self.working_compiler] if self.working_compiler else [] if WINDOWS else other_compilers():
            try:
                build_with(compiler, extension, target)
                load(extension.name, target)
                BuildKernels.working_compiler = compiler
                return print(f"{extension.name}: built with {' '.join(compiler)}")
            except (OSError, subprocess.CalledProcessError) as error:
                tried.append(f"    {' '.join(compiler)}: {reason(error)}")
        target.unlink(missing_ok=True)
        raise SystemExit(WHAT_TO_INSTALL + "\n".join(dict.fromkeys(tried)))


setup(ext_modules=KERNELS, cmdclass={"build_ext": BuildKernels})
