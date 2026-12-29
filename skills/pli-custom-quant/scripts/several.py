# SPDX-License-Identifier: Apache-2.0
"""A step on several cards: one process a card, each with its share of the texts or of the layers. No threads, so nothing is opened twice at once and no fault stays hidden: the
first process that fails ends the others, and its own words are the last ones printed."""
from __future__ import annotations

import ctypes
import faulthandler
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class Share:
    """Which part of the work is this process's: every item whose number leaves `number` when divided by `of`."""

    number: int = 0
    of: int = 1

    @classmethod
    def mine(cls) -> Share:
        number, _, of = os.environ.get("REQUANT_SHARE", "0/1").partition("/")
        return cls(int(number), int(of))

    def takes(self, item: int) -> bool:
        return item % self.of == self.number

    def meet(self, device: torch.device) -> None:
        """Opens the way over which `add_up` sums. Cards talk to each other directly; processes that share a card, or have none, by way of the processor."""
        if self.of > 1:
            direct = device.type == "cuda" and os.environ["REQUANT_DIRECT"] == "1"
            torch.distributed.init_process_group("nccl" if direct else "gloo", init_method=f"file://{os.environ['REQUANT_MEET']}", rank=self.number, world_size=self.of)

    def add_up(self, *tensors: Tensor) -> None:
        """Every tensor becomes the sum of its likes in all processes. All of them must call this in the same order."""
        if self.of > 1:
            for tensor in tensors:
                torch.distributed.all_reduce(tensor)

    def part(self) -> None:
        """After the last sum. A process that ends with the way still open can be aborted by its own helper threads, its work done."""
        if self.of > 1:
            torch.distributed.destroy_process_group()


def tied() -> None:
    """Called in a process just begun: Linux ends it when the one that began it is gone, however that came. Nothing goes on working unseen."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def ask(workers: list[subprocess.Popen[bytes]]) -> None:
    """Every share writes where it stands."""
    for worker in workers:
        worker.send_signal(signal.SIGUSR1)


def run(devices: list[str]) -> None:
    """This very command once more on every device, each with its share. Returns when all have ended well."""
    with tempfile.TemporaryDirectory() as folder:
        common = os.environ | {"REQUANT_MEET": f"{folder}/meet", "REQUANT_DIRECT": str(int(len(set(devices)) == len(devices)))}
        command = [sys.executable, str(Path(__file__).with_name("requant.py")), *sys.argv[1:], "--device"]
        told = os.environ.pop("REQUANT_TOLD", "")  # each share tells of itself
        workers = [subprocess.Popen([*command, device], env=common | {"REQUANT_SHARE": f"{number}/{len(devices)}"} | ({"REQUANT_TOLD": f"{told}.{number}"} if told else {}),
                                    preexec_fn=tied) for number, device in enumerate(devices)]
        faulthandler.unregister(signal.SIGUSR1)
        signal.signal(signal.SIGUSR1, lambda *_: ask(workers))
        try:
            while None in (codes := [worker.poll() for worker in workers]) and not any(codes):  # all are asked each time: one that lives must not hide one that has failed
                time.sleep(0.2)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.wait()
        # `codes` is from before the others were ended here. A signal comes first: when one share is gone, the rest fail for want of it.
        for device, code in sorted(zip(devices, codes), key=lambda one: one[1] or 0):
            if code:
                raise SystemExit(f"the share on {device} failed with {code}: see its words above" if code > 0 else
                                 f"the share on {device} was ended by {signal.Signals(-code).name}" + (". Too little memory is the usual cause" if code == -signal.SIGKILL else ""))
