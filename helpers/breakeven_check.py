import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Compare pre-registered break-even predictions with measurements.")
parser.add_argument("--predictions", type=Path, default=project / "results/model_validation/predictions.csv")
parser.add_argument("--measured", type=Path, default=project / "results/model_validation/measured.csv")
args = parser.parse_args()

recorded = args.predictions.with_suffix(".sha256").read_text().split()[0]
actual = hashlib.sha256(args.predictions.read_bytes()).hexdigest()
print(f"predictions sha256 {'matches' if recorded == actual else 'DOES NOT MATCH'} the value recorded before measuring ({recorded[:12]}…)")

predictions = pd.read_csv(args.predictions)
measured = pd.read_csv(args.measured)
if (measured.different_pixels != 0).any():
    print("WARNING: GPU output differs from CPU in", int((measured.different_pixels != 0).sum()), "rows")
medians = measured.groupby(["algorithm", "width", "mode"]).total_us.median().unstack("mode")
medians["cpu_best"] = medians[["cpu_nt", "cpu_dynamic"]].min(axis=1)
single = measured[measured["mode"] == "cpu_1t"].groupby(["algorithm", "width"]).total_us.median()

rows = []
for p in predictions.itertuples():
    cpu, gpu = medians.loc[(p.algorithm, p.width), "cpu_best"], medians.loc[(p.algorithm, p.width), p.mode]
    per_pixel = single.loc[(p.algorithm, 2048)] / (2048.0 * 2048.0)
    rows.append(dict(algorithm=p.algorithm, width=p.width, mode=p.mode, measured=gpu < cpu, margin=gpu / cpu,
                     model_b=p.model_b_gpu_wins, model_a=getattr(p, "model_a_gpu_wins", np.nan),
                     b_gpu_error=p.model_b_gpu_us / gpu, b_cpu_error=p.model_b_cpu_us / cpu,
                     a_gpu_error=getattr(p, "model_a_gpu_us", np.nan) / gpu, a_cpu_error=getattr(p, "model_a_cpu_us", np.nan) / cpu,
                     size_rule=p.width >= 1024, intensity_rule=per_pixel > 3e-4 and p.width >= 512))
frame = pd.DataFrame(rows)
typical = lambda v: np.exp(np.nanmedian(np.abs(np.log(v.astype(float)))))
print(f"held-out cases: {len(frame)} ({frame.algorithm.nunique()} variants x {frame.width.nunique()} sizes x 3 GPU versions); "
      f"GPU faster in {100 * frame.measured.mean():.0f} %")
for label, column, subset in [("model B (single-thread CPU time only)", "model_b", frame),
                              ("model A (one calibration size, 1024 excluded)", "model_a", frame[frame.width != 1024]),
                              ("rule 'side >= 1024' (best size rule on the original data)", "size_rule", frame),
                              ("rule 'cost > 0.3 ns/pixel and side >= 512'", "intensity_rule", frame)]:
    correct = subset[column].astype(bool) == subset.measured
    print(f"  {label}: {correct.sum()}/{len(subset)} correct ({100 * correct.mean():.0f} %)")
    if column in ("model_b", "model_a"):
        error = "b" if column == "model_b" else "a"
        print(f"      typical time error GPU x{typical(subset[f'{error}_gpu_error']):.2f}, CPU x{typical(subset[f'{error}_cpu_error']):.2f}")
        wrong = subset[~correct]
        for w in wrong.itertuples():
            print(f"      wrong: {w.algorithm} {w.width} {w.mode} (measured GPU/CPU time {w.margin:.2f})")
near = frame[(frame.margin > 0.8) & (frame.margin < 1.25)]
print(f"cases within 20 % of break-even: {len(near)}; model B correct there {100 * (near.model_b.astype(bool) == near.measured).mean():.0f} %, "
      f"far from break-even {100 * (frame[~frame.index.isin(near.index)].model_b.astype(bool) == frame[~frame.index.isin(near.index)].measured).mean():.0f} %")
frame.to_csv(args.measured.with_name(args.measured.stem.replace("measured", "comparison") + ".csv"), index=False)
