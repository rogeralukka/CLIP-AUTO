"""Shared test setup.

The queue keeps its jobs in ./jobs.json - the SAME file the Studio uses. Several tests clear
it (save_jobs({})) or call cancel_all()/clear_finished_jobs(), which used to cancel the user's
running jobs and delete their finished ones whenever the suite ran on their PC. Every test
now gets its own empty jobs file instead.
"""
import os
import tempfile

import pytest

# Before any test imports clipper.queue: importing it runs init_queue(), which marks RUNNING
# jobs as INTERRUPTED. Pointing it at a throwaway file keeps a running Studio untouched.
os.environ.setdefault("CLIP_AUTO_JOBS_FILE", os.path.join(tempfile.mkdtemp(prefix="clipauto_tests_"), "jobs.json"))


@pytest.fixture(autouse=True)
def _isolated_jobs_file(tmp_path, monkeypatch):
    import clipper.queue as q
    monkeypatch.setattr(q, "JOBS_FILE", str(tmp_path / "jobs.json"))
    yield
