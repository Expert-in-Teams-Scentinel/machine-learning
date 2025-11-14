import json
from pathlib import Path

with Path("models/model_report.json").open() as f:
    report = json.load(f)

print(report["weights"])
print(report["metrics"]["random_forest"])
