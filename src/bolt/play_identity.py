"""Identify the checkpoint and native engine used for a Premier game."""

import hashlib
import os
import subprocess
from pathlib import Path

from .data import ROOT


def load_checkpoint(path):
    import torch

    from .play_net import PlayNet

    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    net = PlayNet(**state["config"])
    net.load_state_dict(state["model"])
    identity = {"file": path.name, "sha256": checksum}
    for key in ("distill_progress", "ppo_progress"):
        if key in state:
            identity[key] = state[key]
    return net.eval(), identity


def engine_revision():
    import bolt_engine as be

    with Path(be.__file__).open("rb") as f:
        binary = hashlib.file_digest(f, "sha256").hexdigest()
    rev = subprocess.run(["git", "rev-parse", "HEAD:engine"], cwd=ROOT, check=True, capture_output=True, text=True)
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "engine", "assets/*_oracle.json"],
        cwd=ROOT,
    ).split(b"\0")
    source = hashlib.sha256()
    for filename in sorted(set(files) - {b""}):
        source.update(filename)
        source.update(b"\0")
        source.update(hashlib.sha256((ROOT / os.fsdecode(filename)).read_bytes()).digest())
    return {
        "base_source_tree": rev.stdout.strip(),
        "source_sha256": source.hexdigest(),
        "binary_sha256": binary,
        "version": be.__version__,
    }
