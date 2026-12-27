"""Local-only directories for consented real voice research.

Synthetic experiments and public pretrained models retain their existing layout.
"""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_PRIVATE_ROOT=Path.home()/'.swarai'/'research'

def require_private_path(path,repo=ROOT):
    p=Path(path).expanduser().resolve()
    # Resolve symlinks before checking; prevent real audio from entering the
    # source checkout or common cloud-synced directories.
    repo=Path(repo).resolve()
    synced=[Path(os.environ[k]).resolve() for k in ('OneDrive','OneDriveConsumer','OneDriveCommercial') if os.environ.get(k)]
    if p.is_relative_to(repo) or any(p.is_relative_to(x) for x in synced) or any(
        part.casefold().startswith(('onedrive','dropbox','icloud')) or part.casefold() in ('google drive','googledrive')
        for part in p.parts):
        raise ValueError('Use a private non-synced directory outside the source project.')
    return p

def private_root():
    return require_private_path(os.getenv('SWAR_PRIVATE_RESEARCH',str(DEFAULT_PRIVATE_ROOT)))

def real_weights_path():
    return require_private_path(os.getenv('SWAR_REAL_WEIGHTS',str(private_root()/'manual'/'weights')))

def real_results_path():
    return require_private_path(os.getenv('SWAR_REAL_RESULTS',str(private_root()/'manual'/'results')))

def isolated_run_env(run):
    run=require_private_path(run)
    return dict(os.environ,SWAR_REAL_WEIGHTS=str(run/'weights'),SWAR_REAL_RESULTS=str(run/'results'))
