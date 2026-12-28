"""Readers that ask at the same time whether a writer lives must not see each other."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from kg_mcp.write_lock import hold_open_lock, writer_is_open

PROBE = """
import sys, time
from kg_mcp.write_lock import writer_is_open

print("probing", flush=True)
end = time.monotonic() + 30
while time.monotonic() < end:
    writer_is_open(sys.argv[1])
"""


def test_probing_readers_are_not_taken_for_a_writer(tmp_path: Path):
    graph = tmp_path / "graph.ladybug"
    lock = hold_open_lock(graph)
    assert lock is not None
    assert writer_is_open(graph) is True
    lock.release()
    Path(lock.lock_file).touch()  # a killed writer leaves the file behind

    others = [
        subprocess.Popen([sys.executable, "-c", PROBE, str(graph)], stdout=subprocess.PIPE)
        for _ in range(3)
    ]
    try:
        for other in others:
            assert other.stdout.readline() == b"probing\n"
        end = time.monotonic() + 3
        answers = []
        while time.monotonic() < end:
            answers.append(writer_is_open(graph))
        assert len(answers) > 20
        assert answers.count(True) == 0

        lock = hold_open_lock(graph)
        assert lock is not None
        assert all(writer_is_open(graph) for _ in range(20))
        lock.release()
    finally:
        for other in others:
            other.kill()
            other.communicate()
