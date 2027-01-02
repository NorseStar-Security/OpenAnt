"""#965: the confined walk's two defensive layers are each pinned by a test
that goes red when that layer alone is removed.

``descriptor_matches_confined_path`` (utilities/file_io.py) carries, beyond
the directory-walk ``O_NOFOLLOW`` flag, a leaf open that refuses a symlink
itself and an identity comparison of the opened descriptor with the caller's.
The #919 suite pins the walk; neither of these two layers was pinned: with
the leaf ``O_NOFOLLOW`` removed, the #919 suite reports the same result.
"""
import os
import sys
from pathlib import Path

import pytest

_CORE = Path(__file__).resolve().parents[1]
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

from utilities.file_io import descriptor_matches_confined_path  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW") or os.name != "posix",
                                reason="the walk runs only where os.open takes dir_fd and O_NOFOLLOW")


def _repo(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    return tmp_path


def test_the_leaf_refusal_layer_a_leaf_symlink_is_refused(tmp_path):
    """With the leaf O_NOFOLLOW removed the walk would open the link's TARGET
    and compare that descriptor with the caller's - the same inode - and pass."""
    repo = _repo(tmp_path)
    (repo / "link.txt").symlink_to(repo / "a.py")
    fd = os.open(repo / "a.py", os.O_RDONLY)
    try:
        reason = descriptor_matches_confined_path(fd, repo / "link.txt", repo)
        assert reason is not None and "symlink" in reason, reason
    finally:
        os.close(fd)


def test_the_identity_layer_a_leaf_swapped_for_another_file_is_refused(tmp_path):
    """The caller's descriptor is the file it opened; the path now names a
    different regular file. The leaf open succeeds (no symlink involved) and
    only the descriptor identity tells them apart."""
    repo = _repo(tmp_path)
    fd = os.open(repo / "a.py", os.O_RDONLY)
    try:
        (repo / "a.py").unlink()
        (repo / "a.py").write_text("y = 2\n", encoding="utf-8")  # a new inode under the same name
        reason = descriptor_matches_confined_path(fd, repo / "a.py", repo)
        assert reason is not None and "not the file at the confined path" in reason, reason
    finally:
        os.close(fd)


def test_the_ordinary_case_still_passes(tmp_path):
    repo = _repo(tmp_path)
    fd = os.open(repo / "a.py", os.O_RDONLY)
    try:
        assert descriptor_matches_confined_path(fd, repo / "a.py", repo) is None
    finally:
        os.close(fd)
