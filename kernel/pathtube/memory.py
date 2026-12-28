"""How much memory a calculation may use."""
import ctypes
import os
import re
import sys
from pathlib import Path

DEFAULT_LIMIT = 4e9
SHARE_OF_A_SMALL_MACHINE = 0.5


def parse_memory(limit):
    """The limit in bytes. Without one it is 4 GB on every machine with 8 GB or more, so that the same script gives the same result, and half of
    the memory of a smaller one."""
    if limit is None:
        return min(DEFAULT_LIMIT, SHARE_OF_A_SMALL_MACHINE * memory_of_the_machine())
    if isinstance(limit, (int, float)):
        return float(limit)
    match = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]?)B?\s*", limit.upper())
    if not match:
        raise ValueError(f'cannot read the memory limit {limit!r}; write it like "24GB"')
    return float(match[1]) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}[match[2]]


def written(limit):
    """The opposite of parse_memory."""
    power, unit = next((power, unit) for power, unit in ((1e12, "TB"), (1e9, "GB"), (1e6, "MB"), (1, "B")) if limit >= power or power == 1)
    return f"{limit / power:.3g}{unit}"


def larger_limit(limit):
    """Four times as much, if half of the machine is more than that, or None if there is not much more to give."""
    larger = min(4 * limit, SHARE_OF_A_SMALL_MACHINE * memory_of_the_machine())
    return written(larger) if larger > 1.5 * limit else None


def memory_of_the_machine():
    """In bytes, or as much of it as a container or a batch job may use; infinite if it is not known."""
    try:
        installed = windows_memory() if sys.platform == "win32" else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        installed = 0
    return min(installed if installed > 0 else float("inf"), limit_of_the_job())


def windows_memory():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(name, ctypes.c_ulonglong) for name in (
            "installed", "free", "page_file", "free_page_file", "virtual", "free_virtual", "free_extended")]

    status = Status(length=ctypes.sizeof(Status))
    return status.installed if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0


def limit_of_the_job(membership="/proc/self/cgroup", groups="/sys/fs/cgroup"):
    """The smallest limit of the Linux control groups that this process belongs to, in both versions of their file system."""
    smallest = float("inf")
    try:
        lines = Path(membership).read_text().splitlines()
    except OSError:
        return smallest
    for controllers, path in (line.split(":", 2)[1:] for line in lines if line.count(":") >= 2):
        if controllers and "memory" not in controllers.split(","):
            continue
        root, name = (Path(groups, "memory"), "memory.limit_in_bytes") if controllers else (Path(groups), "memory.max")
        folder = root.joinpath(*Path(path).parts[1:])
        for place in (folder, *folder.parents):
            try:
                smallest = min(smallest, int((place / name).read_text()))
            except (OSError, ValueError):                       # no such file, or no limit
                pass
            if place == root:
                break
    return smallest
