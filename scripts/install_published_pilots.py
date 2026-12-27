"""Verify and install the public, synthetic-only residual research pilots."""
import hashlib
import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("baseline", "conformer", "proposed")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def install(source=ROOT / "research_checkpoints", results=ROOT / "results"):
    import torch
    manifest = load(source / "manifest.json")
    assert manifest["domain"] == "synthetic-pseudowhisper"
    planned = []
    for mode in MODES:
        folder = source / mode
        checkpoint = folder / "best.pt"
        report = load(folder / "metrics.json")
        incumbent = load(folder / "incumbent-metrics.json")
        entry = manifest["models"][mode]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not (
            state.get("synthetic") is True and state.get("residual") is True
            and state["mode"] == mode and state["epoch"] == report["Epoch"] == entry["epoch"]
            and report["model"] == "residual-" + mode
            and report["Evaluation"] == incumbent["Evaluation"] == "synthetic-held-out-speakers"
            and report["Data domain"] == incumbent["Data domain"] == "synthetic-pseudowhisper"
            and report["Validation selected"] is True
            and report["Utterances"] == incumbent["Utterances"] == 31
            and report["Speakers"] == incumbent["Speakers"] == 13
            and report["Dataset SHA256"] == incumbent["Dataset SHA256"] == state["signature"] == manifest["dataset_sha256"]
            and digest(checkpoint) == report["Checkpoint SHA256"] == entry["sha256"]
            and checkpoint.stat().st_size == entry["bytes"]
            and all(isinstance(report[k], (int, float)) and math.isfinite(report[k]) for k in ("WER", "CER", "Speaker cosine"))
            and 0 <= report["WER"] == entry["test_wer"] < incumbent["WER"]
            and report["CER"] == entry["test_cer"]
        ):
            raise ValueError(f"Invalid public checkpoint provenance: {mode}")
        dst = results / (mode + "-residual-synthetic")
        for name in ("best.pt", "metrics.json", "training-history.json"):
            planned.append((folder / name, dst / name))
        planned.append((folder / "incumbent-metrics.json", results / (mode + "-synthetic") / "metrics.json"))
    # Refuse conflicting files before any write. Existing identical files are left untouched.
    for src, dst in planned:
        if dst.exists() and digest(src) != digest(dst):
            raise FileExistsError(f"Not overwriting different local result: {dst}")
    for src, dst in planned:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as a, dst.open("xb") as b:
                shutil.copyfileobj(a, b)
    print("All three hash-verified synthetic residual pilots installed. Real models remain separate.")


if __name__ == "__main__":
    install()
