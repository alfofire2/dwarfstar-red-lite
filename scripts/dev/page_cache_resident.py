#!/usr/bin/env python3
"""How much of each file is in the page cache (mincore over a read-only mapping; macOS or Linux).

    python3 scripts/dev/page_cache_resident.py FILE...

dev87: Qwen4's n-gram table is read one random page per row, so this number decides whether new text is read from
memory or from the disk (docs/REDLITE_DEV87_TABLE.md).
"""
import ctypes
import mmap
import os
import sys


def resident(path: str) -> tuple[int, int]:
    """(resident bytes, file bytes)"""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    page, size = os.sysconf("SC_PAGE_SIZE"), os.path.getsize(path)
    if size == 0:
        return 0, 0
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap {path}: {os.strerror(ctypes.get_errno())}")
        pages = (size + page - 1) // page
        vec = (ctypes.c_char * pages)()
        if libc.mincore(addr, size, vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore {path}: {os.strerror(ctypes.get_errno())}")
        libc.munmap(addr, size)
    finally:
        os.close(fd)
    return min(size, sum(1 for b in vec.raw if b & 1) * page), size


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for name in sys.argv[1:]:
        got, size = resident(name)
        print(f"{os.path.basename(name)}: {got / 2**30:.2f} of {size / 2**30:.2f} GiB resident ({100 * got / size if size else 0:.1f} %)")
