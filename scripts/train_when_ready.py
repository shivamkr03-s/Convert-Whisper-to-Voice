"""Private auto-training intake. Explicitly drop consented Dataset Studio JSON exports into dataset/inbox.
Nothing is uploaded; training starts only once CUDA and real speaker-disjoint records are ready.
"""
import argparse, csv, hashlib, json, subprocess, sys, time
from collections import Counter
from pathlib import Path
from scripts.train_all import validate

ROOT = Path(__file__).resolve().parents[1]
INBOX = ROOT / "dataset" / "inbox"
RUNS = ROOT / "dataset" / "private-runs"
MODELS = ROOT / "models"
MODES = ("baseline", "conformer", "proposed")
REQUIRED_COMPONENTS = ("asr", "tts", "wavlm", "ecapa", "hifigan")

def inspect_exports(files):
    """Only inspect the explicitly opted-in exports; never scan Downloads or other user files."""
    counts = Counter()
    keys = set()
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if data.get("format") != "swarai-pairs-v1":
            raise ValueError("Unknown Dataset Studio export format")
        for row in data["pairs"]:
            key = (str(row.get("speaker", "")), str(row.get("sentence_id", "")))
            if row.get("consent") is not True or not all(key) or not row.get("normal") or not row.get("whisper"):
                raise ValueError("A recording is missing an explicit consent flag or pair")
            if key in keys:
                raise ValueError("Duplicate speaker/sentence: use a single complete export or non-overlapping exports")
            keys.add(key)
            counts[key[0]] += 1
    return counts

def ready_for_research(counts, min_pairs):
    return len(counts) >= 3 and min(counts.values(), default=0) >= min_pairs

def cuda_ready():
    log = ROOT / "results" / "cuda-setup.log"
    if not log.is_file() or "CUDA_ENVIRONMENT_VERIFIED" not in log.read_text(errors="replace"):
        return False
    if not all((MODELS / x / ".ready").is_file() for x in REQUIRED_COMPONENTS):
        return False
    return subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available()"], cwd=ROOT).returncode == 0

def dataset_digest(files):
    d = hashlib.sha256()
    for path in files:
        with path.open("rb") as f:
            d.update(hashlib.file_digest(f, "sha256").digest())
    return d.hexdigest()[:16]

def run(files):
    # Do not overwrite previously trained weights or a previous run.
    if any((MODELS / (m + ".pt")).exists() for m in MODES):
        raise ValueError("Direct neural weights already exist; review or explicitly resume that run first")
    out = RUNS / dataset_digest(files)
    if out.exists():
        raise ValueError("A run for this export already exists; review its log before re-running")
    subprocess.run([sys.executable, "-m", "scripts.import_browser_pairs", *map(str, files), "--output", str(out)], cwd=ROOT, check=True)
    validate(out.resolve(), False)
    subprocess.run([sys.executable, "-m", "scripts.train_all", "--data", str(out)], cwd=ROOT, check=True)
    print("All three research training and evaluation commands completed. Review held-out results before deployment.", flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch-hours", type=float, default=8)
    p.add_argument("--min-pairs", type=int, default=20)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not (0 < args.watch_hours <= 24 and args.min_pairs >= 1):
        p.error("watch-hours must be in (0,24] and min-pairs positive")
    if not args.check_only:
        INBOX.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.watch_hours * 3600
    last = None
    previous_snapshot = None
    while True:
        files = sorted(INBOX.glob("SwarAI-private-paired-recordings*.json"))
        snapshot = [(str(x), x.stat().st_size, x.stat().st_mtime_ns) for x in files]
        try:
            counts = inspect_exports(files)
            msg = f"Intake: {sum(counts.values())} recordings pairs / {len(counts)} consenting speakers; need >=3 speakers and >= {args.min_pairs} pairs per speaker."
        except (ValueError, OSError, KeyError, TypeError) as e:
            counts = Counter()
            msg = "Export not ready: " + str(e)
        ready = ready_for_research(counts, args.min_pairs)
        if ready:
            gpu = cuda_ready()
            msg += " GPU/pretrained components ready." if gpu else " Waiting for verified CUDA and pretrained components."
        else:
            gpu = False
        if msg != last:
            print(msg, flush=True)
            last = msg
        if args.check_only:
            return
        if ready and gpu and snapshot == previous_snapshot:
            run(files)
            return
        if time.monotonic() >= deadline:
            print("Auto-training intake ended without starting training; preserve the export and rerun when ready.", flush=True)
            return
        previous_snapshot = snapshot
        time.sleep(30)

if __name__ == "__main__":
    main()
