#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    # Adjust path if needed
    data_path = Path("readings.json")

    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Flatten JSON into a DataFrame
    df = pd.json_normalize(data, sep="_")

    # Use timestamp as x-axis if available
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"])
        x = df["ts"]
        x_label = "Time"
    else:
        x = df.index
        x_label = "Sample index"

    # ---- 1) Sensor readings vs time ----
    metric_cols = [
        c for c in df.columns
        if c.startswith("metrics_") and c not in ("metrics_action",)
    ]
    numeric_metric_cols = [
        c for c in metric_cols
        if pd.api.types.is_numeric_dtype(df[c])
    ]

    if numeric_metric_cols:
        plt.figure(figsize=(10, 4))
        for c in numeric_metric_cols:
            plt.plot(x, df[c], label=c)
        plt.xlabel(x_label)
        plt.ylabel("Sensor readings")
        plt.title("Sensor metrics over time")
        plt.legend(loc="best")
        plt.tight_layout()
        plt.show()

    # ---- 2) GPIO vs time ----
    gpio_cols = [c for c in df.columns if "gpio" in c.lower()]
    for gc in gpio_cols:
        plt.figure(figsize=(10, 2.5))
        plt.step(x, df[gc], where="post")
        plt.xlabel(x_label)
        plt.ylabel(gc)
        plt.title(f"{gc} over time")
        plt.tight_layout()
        plt.show()

    # ---- 3) Action vs time (categorical) ----
    action_col = "metrics_action" if "metrics_action" in df.columns else None
    if action_col is not None:
        actions = df[action_col].astype("category")
        codes = actions.cat.codes

        plt.figure(figsize=(10, 3))
        plt.scatter(x, codes, s=10)
        plt.yticks(range(len(actions.cat.categories)), actions.cat.categories)
        plt.xlabel(x_label)
        plt.ylabel("Action")
        plt.title("Actions over time")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
