# SPDX-License-Identifier: Apache-2.0

"""Cross-process and path-boundary checks for the storage primitives."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import TYPE_CHECKING

import pytest

from atif_platform.locks import lock_exclusive, pid_alive, unlock
from atif_platform.sources import open_source, pread

if TYPE_CHECKING:
    from pathlib import Path


def test_lock_lifetime_and_owner_probe(tmp_path: Path) -> None:
    path = tmp_path / "writer.lock"
    script = """
import sys
from atif_platform.locks import lock_exclusive
with open(sys.argv[1], 'ab') as writer:
    lock_exclusive(writer.fileno())
    print('locked', flush=True)
    sys.stdin.readline()
"""
    with subprocess.Popen(  # noqa: S603 - fixed script, temporary lock path
        [sys.executable, "-c", script, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as owner:
        assert owner.stdout is not None
        assert owner.stdout.readline().strip() == "locked"
        assert pid_alive(owner.pid)
        with path.open("ab") as contender, pytest.raises(BlockingIOError):
            lock_exclusive(contender.fileno(), blocking=False)
        assert owner.poll() is None
        owner.communicate(input="release\n", timeout=10)
    assert not pid_alive(owner.pid)
    with path.open("ab") as writer, path.open("ab") as contender:
        lock_exclusive(writer.fileno(), blocking=False)
        unlock(writer.fileno())
        lock_exclusive(contender.fileno(), blocking=False)


def test_random_reads_leave_the_cursor_untouched(tmp_path: Path) -> None:
    path = tmp_path / "session.jsonl"
    data = bytes(range(256))
    path.write_bytes(data)
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as pool:
        _, fd = open_source(path, stack)
        os.lseek(fd, 11, os.SEEK_SET)
        offsets = [231, 53, 0, 122, 245, 256] * 50

        def read_at(offset: int) -> bytes:
            return pread(fd, 16, offset)

        reads = pool.map(read_at, offsets)
        assert list(reads) == [data[offset : offset + 16] for offset in offsets]
        assert os.lseek(fd, 0, os.SEEK_CUR) == 11


@pytest.mark.parametrize("link_parent", [False, True])
def test_no_follow_at_any_component(tmp_path: Path, *, link_parent: bool) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    source = outside / "source"
    source.write_bytes(b"outside")
    link = tmp_path / "link"
    link.symlink_to(outside if link_parent else source, target_is_directory=link_parent)
    with ExitStack() as stack, pytest.raises(OSError):
        open_source(link / "source" if link_parent else link, stack)


if sys.platform == "win32":

    def test_junctions_and_alternate_streams_are_refused(tmp_path: Path) -> None:
        import _winapi

        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "source").write_bytes(b"outside")
        link = tmp_path / "link"
        _winapi.CreateJunction(str(outside), str(link))
        with ExitStack() as stack, pytest.raises(PermissionError):
            open_source(link / "source", stack)
        with ExitStack() as stack, pytest.raises(PermissionError):
            open_source(outside / "source:alt", stack)
