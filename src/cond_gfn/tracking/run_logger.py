"""

AI generated helper code for logging. This class collects run info including 
the evaluation metric and elapsed seconds and dumps it into metric.jsonl

"""
import json
from pathlib import Path

class RunLogger:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)

    def write(self, name, value):
        return (self.directory / name).write_text(json.dumps(value, indent=2) + "\n")

    def log(self, step, split, metrics, elapsed_seconds):
        with (self.directory / "metrics.jsonl").open("a") as output:
            for metric, value in metrics.items():
                record = dict(step=step, split=split, metric=metric,  value=float(value), elapsed_seconds=elapsed_seconds)  
                output.write(json.dumps(record) + "\n")
