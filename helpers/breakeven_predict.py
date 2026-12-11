import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Predict CPU/GPU break-even for new workloads before measuring them.")
parser.add_argument("--calibration", type=Path, default=project / "results/final_comparison_plots/summary.csv")
parser.add_argument("--inputs", type=Path, default=project / "results/model_validation")
parser.add_argument("--image", default="cms")
parser.add_argument("--sizes", default="256,512,1024,2048,4096,8192")
parser.add_argument("--output", type=Path, default=project / "results/model_validation/predictions.csv")
args = parser.parse_args()

modes = ["opencl", "metal", "metal_zero_copy"]
summary = pd.read_csv(args.calibration).set_index(["algorithm", "width", "mode"])
original = sorted(summary.index.get_level_values(0).unique())


def calibration(algorithm, width, mode, field="median_us"):
    return float(summary.loc[(algorithm, width, mode), field])


def output_factor(name):
    if name.startswith("resize_down"):
        return 0.6 * 0.6
    if name.startswith("resize"):
        return 4.0
    return 1.0


def moved_bytes(name, pixels):
    return pixels * (1.0 + output_factor(name))


negative_pixels = {w: float(w) * w for w in (256, 8192)}
thread_overhead = calibration("negative", 256, "cpu_best") - negative_pixels[256] * calibration("negative", 8192, "cpu_best") / negative_pixels[8192]
fixed_overhead = {m: calibration("negative", 256, m) - calibration("negative", 256, m, "kernel_us") for m in modes}
copy_cost = {}
for m in modes:
    over = {w: calibration("negative", w, m) - calibration("negative", w, m, "kernel_us") for w in (256, 8192)}
    copy_cost[m] = 0.0 if m == "metal_zero_copy" else (over[8192] - over[256]) / (2 * negative_pixels[8192] - 2 * negative_pixels[256])
gpu_bandwidth = max(2 * negative_pixels[8192] / calibration(a, 8192, "metal", "kernel_us") for a in ("negative", "threshold", "contrast"))
cpu_bandwidth = 2 * negative_pixels[8192] / calibration("negative", 8192, "cpu_best")
ratio = float(np.median([calibration(a, 2048, "cpu_1t") / calibration(a, 2048, "metal", "kernel_us")
                         for a in original if a != "region_growing"]))
speedup = float(np.median([calibration(a, 2048, "cpu_1t") / calibration(a, 2048, "cpu_best")
                           for a in original if a not in ("negative", "region_growing")]))

single = pd.read_csv(args.inputs / f"inputs_cpu1_2048{'' if args.image == 'cms' else '_' + args.image}.csv")
single["pixels"] = single.width * single.height
single_per_pixel = (single.groupby("algorithm").total_us.median() / single.groupby("algorithm").pixels.first()).to_dict()
model_a_inputs = None
path_a = args.inputs / f"inputs_1024{'' if args.image == 'cms' else '_' + args.image}.csv"
if path_a.exists():
    frame = pd.read_csv(path_a)
    frame["pixels"] = frame.width * frame.height
    model_a_inputs = frame.groupby(["algorithm", "mode"]).agg(total=("total_us", "median"), kernel=("kernel_us", "median"),
                                                              pixels=("pixels", "first"))

rows = []
sizes = [int(s) for s in args.sizes.split(",")]
for name, per_pixel in sorted(single_per_pixel.items()):
    for width in sizes:
        pixels = float(width) * width
        io = moved_bytes(name, pixels)
        cpu_b = thread_overhead + max(per_pixel * pixels / speedup, io / cpu_bandwidth)
        for mode in modes:
            kernel_b = max(per_pixel * pixels / ratio, io / gpu_bandwidth)
            gpu_b = fixed_overhead[mode] + copy_cost[mode] * io + kernel_b
            row = dict(algorithm=name, width=width, mode=mode, model_b_cpu_us=cpu_b, model_b_gpu_us=gpu_b,
                       model_b_gpu_wins=gpu_b < cpu_b)
            if model_a_inputs is not None and width != 1024:
                cpu_cal = min(model_a_inputs.loc[(name, m), "total"] for m in ("cpu_nt", "cpu_dynamic"))
                cal_pixels = model_a_inputs.loc[(name, mode), "pixels"]
                cpu_a = thread_overhead + (cpu_cal - thread_overhead) / cal_pixels * pixels
                kernel_a = model_a_inputs.loc[(name, mode), "kernel"] / cal_pixels * pixels
                fixed_a = (model_a_inputs.loc[(name, mode), "total"] - model_a_inputs.loc[(name, mode), "kernel"]
                           - copy_cost[mode] * moved_bytes(name, cal_pixels))
                gpu_a = fixed_a + copy_cost[mode] * io + kernel_a
                row.update(model_a_cpu_us=cpu_a, model_a_gpu_us=gpu_a, model_a_gpu_wins=gpu_a < cpu_a)
            rows.append(row)

predictions = pd.DataFrame(rows)
predictions.to_csv(args.output, index=False)
digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
print(f"constants: thread overhead {thread_overhead:.0f} us, fixed GPU overhead "
      + ", ".join(f"{m} {fixed_overhead[m]:.0f} us" for m in modes)
      + f", GPU/CPU1 ratio {ratio:.1f}, CPU speedup {speedup:.2f}, GPU {gpu_bandwidth / 1e3:.0f} GB/s, CPU {cpu_bandwidth / 1e3:.0f} GB/s")
print(f"{len(predictions)} predictions written to {args.output.name} at {stamp}, sha256 {digest}")
with open(args.output.with_suffix(".sha256"), "w") as file:
    file.write(f"{digest}  {args.output.name}  {stamp}\n")
