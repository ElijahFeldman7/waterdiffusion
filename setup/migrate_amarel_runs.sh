#!/bin/bash
set -euo pipefail
old=/scratch/ef594/waterdiffusion-followup
new=/scratch/ef594/waterdiffusion
archive="$new/runs/2026-12-19"
logs="$new/runs/slurm_logs"
while squeue -u ef594 -h -o '%Z' | grep -Fq "$old/"; do
    sleep 60
done
python3 - "$old" "$new" "$archive" "$logs" <<'PY'
from pathlib import Path
import sys
old, new, archive, logs = map(Path, sys.argv[1:])
source = old / 'runs'
if not source.is_symlink():
    if archive.is_symlink() and archive.resolve() == source:
        archive.unlink()
    if archive.exists():
        raise RuntimeError(f'Archive already exists: {archive}')
    source.rename(archive)
    source.symlink_to(archive, target_is_directory=True)
elif source.resolve() != archive:
    raise RuntimeError(f'Unexpected run link: {source}')
old_logs = old / 'logs'
if not old_logs.is_symlink():
    logs.mkdir(parents=True, exist_ok=True)
    for entry in old_logs.iterdir():
        target = logs / entry.name
        if target.exists():
            raise RuntimeError(f'Log collision: {target}')
        entry.rename(target)
    old_logs.rmdir()
    old_logs.symlink_to(logs, target_is_directory=True)
print(f'Archived runs in {archive} and logs in {logs}')
PY
