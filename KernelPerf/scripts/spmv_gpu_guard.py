"""Reject timings that overlap another CUDA client on a shared worker."""
from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import threading
import time


class GpuInterference(RuntimeError):
    pass


class ExclusiveGpu:
    def __init__(self, uuid: str):
        if not uuid.startswith("GPU-"):
            raise ValueError("a physical GPU UUID is required")
        self.uuid = uuid
        self.process_group = os.getpgrp()
        self.needs_idle_window = True

    def foreign_clients(self) -> set[int]:
        try:
            check = subprocess.run(
                ["nvidia-smi", "-i", self.uuid, "--query-compute-apps=pid",
                 "--format=csv,noheader,nounits"], check=True, text=True,
                capture_output=True, timeout=5,
            )
            pids = set(map(int, check.stdout.split()))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise GpuInterference(f"GPU monitor unavailable: {exc}") from exc
        foreign = set()
        for pid in pids:
            try:
                if os.getpgid(pid) != self.process_group:
                    foreign.add(pid)
            except ProcessLookupError:
                # CUDA bookkeeping can briefly lag process exit; discard ambiguous timings.
                foreign.add(pid)
        return foreign

    def admit(self, stopped):
        started = time.monotonic()
        while not stopped():
            if self.foreign_clients():
                self.needs_idle_window = True
                started = time.monotonic()
            elif not self.needs_idle_window or time.monotonic() - started >= 10:
                self.needs_idle_window = False
                return
            time.sleep(0.5)
        raise GpuInterference("campaign stopped while waiting for an idle GPU")

    @contextmanager
    def measure(self, stopped):
        self.admit(stopped)
        done = threading.Event()
        problems = []

        def sample():
            try:
                foreign = self.foreign_clients()
                if foreign:
                    problems.append(f"foreign CUDA PIDs on {self.uuid}: {sorted(foreign)}")
            except GpuInterference as exc:
                problems.append(str(exc))

        def watch():
            while not done.wait(0.25) and not problems:
                sample()

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            yield
        finally:
            done.set()
            watcher.join()
            if not problems:
                sample()
            if problems:
                self.needs_idle_window = True
                raise GpuInterference(problems[0])
