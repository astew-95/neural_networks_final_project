"""
Utils for collecting runtime and other metrics on a run. 
Populates metadata.yaml and metrics.jsonl in the output directory. 
"""
import csv
import json
from pathlib import Path
import subprocess
import platform
import torch
import yaml

def collect_metrics(runs_directory, output_path):
    """
    Collect run summaries into a single CSV without loading checkpoints.
    """
    rows = []
    for path in sorted(Path(runs_directory).glob("*/summary.json")):
        summary = json.loads(path.read_text())
        rows.append({"run_id": path.parent.name, **summary})
    columns = sorted({key for row in rows for key in row})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def metadata(project_root, experiment):
    """
    Save some metadata on hardware, etc. 
    """
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=project_root,  capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return dict(python=platform.python_version(), torch=str(torch.__version__), pyyaml=yaml.__version__, platform=platform.platform(), device="cpu",  threads=torch.get_num_threads(), git_revision=revision, git_dirty=dirty, timing_definition="CPU + Adam statistics, excludes data preparation, warmup")
