"""Filesystem-only Windows extended paths; never persisted as artifact identity."""

import os
from pathlib import Path


def io_path(path):
    path = Path(path).absolute()
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return path
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def plain_path(path):
    text = str(path)
    if os.name == "nt":
        if text.startswith("\\\\?\\UNC\\"):
            text = "\\\\" + text[8:]
        elif text.startswith("\\\\?\\"):
            text = text[4:]
    return Path(text)


def is_relative_to(path, parent):
    """Match Path.is_relative_to without string-prefix or implicit resolve rules."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def is_reparse_point(path):
    """Reject Windows junctions and other reparse points without following them.

    Python 3.8 has no Path.is_junction. Missing paths are not links; permission
    and I/O failures propagate so callers cannot approve an uninspected path.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return bool(getattr(info, "st_file_attributes", 0) & 0x400)
