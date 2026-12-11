import argparse
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Accuracy of break-even decisions with 95 % intervals from resampling whole algorithm-image groups.")
parser.add_argument("--input", type=Path, default=project / "results/model_validation/ablation.csv")
parser.add_argument("--output", type=Path, default=project / "results/model_validation/bootstrap.csv")
parser.add_argument("--replicates", type=int, default=10000)
parser.add_argument("--seed", type=int, default=2026)
args = parser.parse_args()

frame = pd.read_csv(args.input)
frame["group"] = frame.image + "/" + frame.algorithm
table = frame.pivot_table(index=["group", "width", "mode"], columns="variant", values="correct", aggfunc="first")
dependent = frame.groupby(["group", "width", "mode"]).content_dependent.first().reindex(table.index)
images = table.index.get_level_values("group").str.split("/").str[0]
rng = np.random.default_rng(args.seed)


def interval(subset, column, other=None):
    data = subset[[column] + ([other] if other else [])].dropna()
    if other:
        values = data[column].astype(float) - data[other].astype(float)
    else:
        values = data[column].astype(float)
    groups = data.index.get_level_values("group")
    sums = values.groupby(groups).sum()
    counts = values.groupby(groups).size()
    names = sums.index.to_numpy()
    picks = rng.integers(0, len(names), size=(args.replicates, len(names)))
    estimates = sums.to_numpy()[picks].sum(axis=1) / counts.to_numpy()[picks].sum(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return dict(cases=len(values), groups=len(names), estimate=values.mean(), low=low, high=high)


subsets = {"all": table, "without canny and region_growing": table[~dependent.to_numpy()]}
subsets |= {name: table[images == name] for name in images.unique()}
single = ["B", "A", "rule: side >= 1024", "rule: cost > 0.3 ns/pixel and side >= 512", "always GPU", "A scaled linearly from 1024",
          "B without GPU fixed overhead", "B without CPU thread overhead", "B without copy cost", "B without memory bound",
          "roofline (compute or memory only)", "A without GPU fixed overhead", "A without copy cost"]
pairs = [("B", "rule: side >= 1024"), ("B", "rule: cost > 0.3 ns/pixel and side >= 512"), ("B", "always GPU"),
         ("A", "A scaled linearly from 1024"), ("A", "B"), ("B", "B without GPU fixed overhead"), ("B", "B without CPU thread overhead"),
         ("B", "B without copy cost"), ("B", "B without memory bound"), ("A", "A without copy cost")]
rows = []
for subset_name, subset in subsets.items():
    for column in single:
        rows.append(dict(subset=subset_name, comparison=column) | interval(subset, column))
    for column, other in pairs:
        rows.append(dict(subset=subset_name, comparison=f"{column} minus {other}") | interval(subset, column, other))
result = pd.DataFrame(rows)
result.to_csv(args.output, index=False)
for subset_name in subsets:
    print(f"== {subset_name}")
    for r in result[result.subset == subset_name].itertuples():
        print(f"  {r.comparison:60s} {r.cases:4d} cases {r.groups:3d} groups  {100 * r.estimate:6.1f} %  [{100 * r.low:6.1f}, {100 * r.high:6.1f}]")
