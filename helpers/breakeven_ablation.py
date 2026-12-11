import argparse
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Evaluate break-even model variants without one part each on the held-out measurements.")
parser.add_argument("--calibration", type=Path, default=project / "results/final_comparison_plots/summary.csv")
parser.add_argument("--validation", type=Path, default=project / "results/model_validation")
parser.add_argument("--images", default="cms,collision")
parser.add_argument("--output", type=Path, default=project / "results/model_validation/ablation.csv")
args = parser.parse_args()

modes = ["opencl", "metal", "metal_zero_copy"]
summary = pd.read_csv(args.calibration).set_index(["algorithm", "width", "mode"])
original = sorted(summary.index.get_level_values(0).unique())


def calibration(algorithm, width, mode, field="median_us"):
    return float(summary.loc[(algorithm, width, mode), field])


def moved_bytes(name, pixels):
    if name.startswith("resize_down"):
        return pixels * (1.0 + 0.6 * 0.6)
    if name.startswith("resize"):
        return pixels * 5.0
    return pixels * 2.0


negative_pixels = {w: float(w) * w for w in (256, 8192)}
thread_overhead = calibration("negative", 256, "cpu_best") - negative_pixels[256] * calibration("negative", 8192, "cpu_best") / negative_pixels[8192]
fixed_overhead = {m: calibration("negative", 256, m) - calibration("negative", 256, m, "kernel_us") for m in modes}
copy_cost = {}
for m in modes:
    over = {w: calibration("negative", w, m) - calibration("negative", w, m, "kernel_us") for w in (256, 8192)}
    copy_cost[m] = 0.0 if m == "metal_zero_copy" else (over[8192] - over[256]) / (2 * negative_pixels[8192] - 2 * negative_pixels[256])
gpu_bandwidth = max(2 * negative_pixels[8192] / calibration(a, 8192, "metal", "kernel_us") for a in ("negative", "threshold", "contrast"))
cpu_bandwidth = 2 * negative_pixels[8192] / calibration("negative", 8192, "cpu_best")
ratio = float(np.median([calibration(a, 2048, "cpu_1t") / calibration(a, 2048, "metal", "kernel_us") for a in original if a != "region_growing"]))
speedup = float(np.median([calibration(a, 2048, "cpu_1t") / calibration(a, 2048, "cpu_best") for a in original if a not in ("negative", "region_growing")]))

variants_b = {
    "B": dict(gpu_fixed=True, cpu_fixed=True, copy=True, compute=True, memory=True),
    "B without GPU fixed overhead": dict(gpu_fixed=False, cpu_fixed=True, copy=True, compute=True, memory=True),
    "B without CPU thread overhead": dict(gpu_fixed=True, cpu_fixed=False, copy=True, compute=True, memory=True),
    "B without both fixed overheads": dict(gpu_fixed=False, cpu_fixed=False, copy=True, compute=True, memory=True),
    "B without copy cost": dict(gpu_fixed=True, cpu_fixed=True, copy=False, compute=True, memory=True),
    "B without memory bound": dict(gpu_fixed=True, cpu_fixed=True, copy=True, compute=True, memory=False),
    "roofline (compute or memory only)": dict(gpu_fixed=False, cpu_fixed=False, copy=False, compute=True, memory=True),
}


def bound(compute, memory, flags):
    if flags["compute"] and flags["memory"]:
        return max(compute, memory)
    return compute if flags["compute"] else memory


def model_b(name, per_pixel, width, mode, flags):
    pixels = float(width) * width
    io = moved_bytes(name, pixels)
    cpu = (thread_overhead if flags["cpu_fixed"] else 0.0) + bound(per_pixel * pixels / speedup, io / cpu_bandwidth, flags)
    gpu = ((fixed_overhead[mode] if flags["gpu_fixed"] else 0.0) + (copy_cost[mode] * io if flags["copy"] else 0.0)
           + bound(per_pixel * pixels / ratio, io / gpu_bandwidth, flags))
    return cpu, gpu


def model_a(name, calibrated, width, mode, variant):
    pixels = float(width) * width
    io = moved_bytes(name, pixels)
    cal_pixels = calibrated.loc[(name, mode), "pixels"]
    cpu_cal = min(calibrated.loc[(name, m), "total"] for m in ("cpu_nt", "cpu_dynamic"))
    total, kernel = calibrated.loc[(name, mode), "total"], calibrated.loc[(name, mode), "kernel"]
    if variant == "A scaled linearly from 1024":
        return cpu_cal / cal_pixels * pixels, total / cal_pixels * pixels
    cost = 0.0 if variant == "A without copy cost" else copy_cost[mode]
    fixed = 0.0 if variant == "A without GPU fixed overhead" else total - kernel - cost * moved_bytes(name, cal_pixels)
    cpu = thread_overhead + (cpu_cal - thread_overhead) / cal_pixels * pixels
    return cpu, fixed + cost * io + kernel / cal_pixels * pixels


variants_a = ["A", "A without GPU fixed overhead", "A without copy cost", "A scaled linearly from 1024"]
rows = []
for image in args.images.split(","):
    suffix = "" if image == "cms" else "_" + image
    measured = pd.read_csv(args.validation / f"measured{suffix}.csv")
    medians = measured.groupby(["algorithm", "width", "mode"]).total_us.median().unstack("mode")
    medians["cpu_best"] = medians[["cpu_nt", "cpu_dynamic"]].min(axis=1)
    single_measured = measured[measured["mode"] == "cpu_1t"].groupby(["algorithm", "width"]).total_us.median()
    single = pd.read_csv(args.validation / f"inputs_cpu1_2048{suffix}.csv")
    single["pixels"] = single.width * single.height
    per_pixel = (single.groupby("algorithm").total_us.median() / single.groupby("algorithm").pixels.first()).to_dict()
    calibrated = pd.read_csv(args.validation / f"inputs_1024{suffix}.csv")
    calibrated["pixels"] = calibrated.width * calibrated.height
    calibrated = calibrated.groupby(["algorithm", "mode"]).agg(total=("total_us", "median"), kernel=("kernel_us", "median"), pixels=("pixels", "first"))
    registered = pd.read_csv(args.validation / f"predictions{suffix}.csv").set_index(["algorithm", "width", "mode"])
    for (name, width, mode), p in registered.iterrows():
        cpu, gpu = medians.loc[(name, width), "cpu_best"], medians.loc[(name, width), mode]
        base = dict(image=image, algorithm=name, width=width, mode=mode, cpu_us=cpu, gpu_us=gpu)
        full_cpu, full_gpu = model_b(name, per_pixel[name], width, mode, variants_b["B"])
        if not (np.isclose(full_cpu, p.model_b_cpu_us, rtol=1e-9) and np.isclose(full_gpu, p.model_b_gpu_us, rtol=1e-9)):
            raise SystemExit(f"model B does not reproduce the registered prediction for {image} {name} {width} {mode}")
        for label, flags in variants_b.items():
            c, g = model_b(name, per_pixel[name], width, mode, flags)
            rows.append(base | dict(variant=label, gpu_chosen=g < c))
        if width != 1024:
            c, g = model_a(name, calibrated, width, mode, "A")
            if not (np.isclose(c, p.model_a_cpu_us, rtol=1e-9) and np.isclose(g, p.model_a_gpu_us, rtol=1e-9)):
                raise SystemExit(f"model A does not reproduce the registered prediction for {image} {name} {width} {mode}")
            for label in variants_a:
                c, g = model_a(name, calibrated, width, mode, label)
                rows.append(base | dict(variant=label, gpu_chosen=g < c))
        cost = single_measured.loc[(name, 2048)] / (2048.0 * 2048.0)
        for label, choice in (("rule: side >= 1024", width >= 1024), ("rule: cost > 0.3 ns/pixel and side >= 512", cost > 3e-4 and width >= 512),
                              ("always GPU", True), ("always CPU", False)):
            rows.append(base | dict(variant=label, gpu_chosen=choice))

frame = pd.DataFrame(rows)
frame["gpu_faster"] = frame.gpu_us < frame.cpu_us
frame["correct"] = frame.gpu_chosen == frame.gpu_faster
frame["loss"] = np.where(frame.gpu_chosen, frame.gpu_us, frame.cpu_us) / np.minimum(frame.gpu_us, frame.cpu_us) - 1.0
frame["content_dependent"] = frame.algorithm.isin(["canny", "region_growing"])
frame.to_csv(args.output, index=False)
print("all variants of model B and A reproduce the registered predictions")
print(f"{'variant':45s} {'cases':>5s} {'correct':>8s} {'w/o canny,rg':>12s} {'mean loss':>10s} {'median loss if wrong':>21s} {'worst':>9s}")
for label in list(variants_b) + variants_a + ["rule: side >= 1024", "rule: cost > 0.3 ns/pixel and side >= 512", "always GPU", "always CPU"]:
    v = frame[frame.variant == label]
    wrong = v[~v.correct]
    print(f"{label:45s} {len(v):5d} {100 * v.correct.mean():7.0f}% {100 * v[~v.content_dependent].correct.mean():11.0f}% "
          f"{100 * v.loss.mean():9.1f}% {100 * wrong.loss.median() if len(wrong) else 0:20.0f}% {1 + v.loss.max():8.1f}x")
same_cases = frame[frame.width != 1024]
print(f"on the {len(same_cases[same_cases.variant == 'B'])} cases without 1024 (where model A is evaluated):")
for label in ["B", "A"]:
    v = same_cases[same_cases.variant == label]
    print(f"  {label}: {100 * v.correct.mean():.0f}% correct, mean loss {100 * v.loss.mean():.1f}%")
