import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Break-even model applied to library kernels: OpenCV on the CPU against MPS on the GPU.")
parser.add_argument("command", choices=["predict", "check"])
parser.add_argument("--calibration", type=Path, default=project / "results/final_comparison_plots/summary.csv")
parser.add_argument("--validation", type=Path, default=project / "results/model_validation")
parser.add_argument("--directory", type=Path, default=project / "results/library_validation")
parser.add_argument("--sizes", default="256,512,1024,2048,4096,8192")
parser.add_argument("--replicates", type=int, default=10000)
args = parser.parse_args()

modes = ["opencl", "metal", "metal_zero_copy"]
measured_before = {"threshold", "sharpen", "box_3", "median_3", "median_5", "median_7"}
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


def model_b(name, per_pixel, width, mode):
    pixels = float(width) * width
    io = moved_bytes(name, pixels)
    cpu = thread_overhead + max(per_pixel * pixels / speedup, io / cpu_bandwidth)
    gpu = fixed_overhead[mode] + copy_cost[mode] * io + max(per_pixel * pixels / ratio, io / gpu_bandwidth)
    return cpu, gpu


def model_a(name, cpu_cal, total, kernel, cal_pixels, width, mode):
    pixels = float(width) * width
    cpu = thread_overhead + (cpu_cal - thread_overhead) / cal_pixels * pixels
    fixed = total - kernel - copy_cost[mode] * moved_bytes(name, cal_pixels)
    return cpu, fixed + copy_cost[mode] * moved_bytes(name, pixels) + kernel / cal_pixels * pixels


def same_model_as_registered():
    registered = pd.read_csv(args.validation / "predictions.csv")
    single = pd.read_csv(args.validation / "inputs_cpu1_2048.csv")
    single["pixels"] = single.width * single.height
    per_pixel = (single.groupby("algorithm").total_us.median() / single.groupby("algorithm").pixels.first()).to_dict()
    cal = pd.read_csv(args.validation / "inputs_1024.csv")
    cal["pixels"] = cal.width * cal.height
    cal = cal.groupby(["algorithm", "mode"]).agg(total=("total_us", "median"), kernel=("kernel_us", "median"), pixels=("pixels", "first"))
    for p in registered.itertuples():
        cpu, gpu = model_b(p.algorithm, per_pixel[p.algorithm], p.width, p.mode)
        if not (np.isclose(cpu, p.model_b_cpu_us, rtol=1e-9) and np.isclose(gpu, p.model_b_gpu_us, rtol=1e-9)):
            raise SystemExit(f"model B differs from the registered one at {p.algorithm} {p.width} {p.mode}")
        if p.width != 1024:
            cpu_cal = min(cal.loc[(p.algorithm, m), "total"] for m in ("cpu_nt", "cpu_dynamic"))
            c = cal.loc[(p.algorithm, p.mode)]
            cpu, gpu = model_a(p.algorithm, cpu_cal, c.total, c.kernel, c.pixels, p.width, p.mode)
            if not (np.isclose(cpu, p.model_a_cpu_us, rtol=1e-9) and np.isclose(gpu, p.model_a_gpu_us, rtol=1e-9)):
                raise SystemExit(f"model A differs from the registered one at {p.algorithm} {p.width} {p.mode}")
    print(f"model code reproduces all {len(registered)} registered predictions of the first test")


def predict():
    same_model_as_registered()
    single = pd.read_csv(args.directory / "inputs_cpu1_2048.csv")
    single["pixels"] = single.width * single.height
    per_pixel = (single.groupby("algorithm").total_us.median() / single.groupby("algorithm").pixels.first()).to_dict()
    cpu_cal = pd.read_csv(args.directory / "inputs_1024_cpu.csv").groupby("algorithm").total_us.median().to_dict()
    gpu_cal = pd.read_csv(args.directory / "inputs_1024_mps.csv").groupby("algorithm")[["total_us", "kernel_us"]].median()
    rows = []
    for name in sorted(per_pixel):
        for width in [int(s) for s in args.sizes.split(",")]:
            cpu_b, gpu_b = model_b(name, per_pixel[name], width, "metal")
            row = dict(algorithm=name, width=width, mode="metal", model_b_cpu_us=cpu_b, model_b_gpu_us=gpu_b, model_b_gpu_wins=gpu_b < cpu_b)
            if width != 1024:
                cpu_a, gpu_a = model_a(name, cpu_cal[name], gpu_cal.loc[name, "total_us"], gpu_cal.loc[name, "kernel_us"], 1024.0 * 1024,
                                       width, "metal")
                row.update(model_a_cpu_us=cpu_a, model_a_gpu_us=gpu_a, model_a_gpu_wins=gpu_a < cpu_a)
            rows.append(row)
    output = args.directory / "predictions.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}  {stamp}\n")
    print(f"{len(rows)} predictions for {len(per_pixel)} library kernels written at {stamp}, sha256 {digest}")


def grouped_interval(frame, column, rng):
    correct = (frame[column].astype(bool) == frame.measured).astype(float)
    sums = correct.groupby(frame.algorithm).sum().to_numpy()
    counts = correct.groupby(frame.algorithm).size().to_numpy()
    picks = rng.integers(0, len(sums), size=(args.replicates, len(sums)))
    estimates = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return correct.mean(), *np.percentile(estimates, [2.5, 97.5])


def check():
    output = args.directory / "predictions.csv"
    recorded = output.with_suffix(".sha256").read_text().split()[0]
    actual = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"predictions sha256 {'matches' if recorded == actual else 'DOES NOT MATCH'} the value recorded before measuring ({recorded[:12]}…)")
    predictions = pd.read_csv(output)
    cpu = pd.read_csv(args.directory / "cpu.csv").groupby(["algorithm", "width"]).total_us.median()
    mps = pd.read_csv(args.directory / "mps.csv").groupby(["algorithm", "width"]).total_us.median()
    rounds = pd.read_csv(args.directory / "mps.csv")["round"].nunique()
    single = pd.read_csv(args.directory / "inputs_cpu1_2048.csv")
    per_pixel = (single.groupby("algorithm").total_us.median() / (2048.0 * 2048.0)).to_dict()
    frame = predictions.copy()
    frame["cpu_us"] = [cpu.loc[(a, w)] for a, w in zip(frame.algorithm, frame.width)]
    frame["gpu_us"] = [mps.loc[(a, w)] for a, w in zip(frame.algorithm, frame.width)]
    frame["margin"] = frame.gpu_us / frame.cpu_us
    frame["measured"] = frame.gpu_us < frame.cpu_us
    frame["size_rule"] = frame.width >= 1024
    frame["intensity_rule"] = [per_pixel[a] > 3e-4 and w >= 512 for a, w in zip(frame.algorithm, frame.width)]
    frame["always_gpu"] = True
    frame["always_cpu"] = False
    frame["measured_before"] = frame.algorithm.isin(measured_before)
    for label, column in (("b", "model_b_gpu_wins"), ("a", "model_a_gpu_wins"), ("size", "size_rule"), ("intensity", "intensity_rule"), ("gpu", "always_gpu"), ("cpu", "always_cpu")):
        chosen = frame[column].fillna(False).astype(bool)
        frame[f"loss_{label}"] = np.where(chosen, frame.gpu_us, frame.cpu_us) / np.minimum(frame.gpu_us, frame.cpu_us) - 1.0
    frame.to_csv(args.directory / "comparison.csv", index=False)
    rng = np.random.default_rng(2026)
    print(f"library cases: {len(frame)} ({frame.algorithm.nunique()} kernels x {frame.width.nunique()} sizes, MPS vs OpenCV on all cores, "
          f"{rounds} rounds); GPU faster in {100 * frame.measured.mean():.0f} %")
    for subset_label, subset in (("all kernels", frame), ("kernels never measured before", frame[~frame.measured_before]),
                                 ("kernels measured before at 512/2048/8192", frame[frame.measured_before])):
        print(f"== {subset_label}")
        for label, column, loss in (("model B", "model_b_gpu_wins", "loss_b"), ("model A", "model_a_gpu_wins", "loss_a"),
                                    ("rule: side >= 1024", "size_rule", "loss_size"), ("rule: cost > 0.3 ns/pixel and side >= 512", "intensity_rule", "loss_intensity"),
                                    ("always GPU", "always_gpu", "loss_gpu"), ("always CPU", "always_cpu", "loss_cpu")):
            part = subset[subset.width != 1024] if column == "model_a_gpu_wins" else subset
            estimate, low, high = grouped_interval(part, column, rng)
            print(f"  {label:45s} {len(part):3d} cases  {100 * estimate:5.1f} % [{100 * low:5.1f}, {100 * high:5.1f}]  "
                  f"mean loss {100 * part[loss].mean():7.1f} %  worst x{1 + part[loss].max():.1f}")
    for label, column in (("B", "model_b_gpu_wins"), ("A", "model_a_gpu_wins")):
        part = frame[frame.width != 1024] if label == "A" else frame
        wrong = part[part[column].astype(bool) != part.measured]
        print(f"model {label} wrong: " + "; ".join(f"{w.algorithm} {w.width} ({w.margin:.2f})" for w in wrong.itertuples()))
    negative = frame[(frame.model_a_cpu_us <= 0) | (frame.model_a_gpu_us <= 0)]
    print(f"model A predicts a negative time in {len(negative)} cases: " + "; ".join(f"{w.algorithm} {w.width}" for w in negative.itertuples()))
    print("GPU faster in: " + "; ".join(f"{w.algorithm} {w.width} ({w.margin:.2f})" for w in frame[frame.measured].itertuples()))
    typical = lambda v: float(np.exp(np.median(np.abs(np.log(v[v > 0])))))
    print(f"typical time error model B: GPU x{typical(frame.model_b_gpu_us / frame.gpu_us):.2f}, CPU x{typical(frame.model_b_cpu_us / frame.cpu_us):.2f}; "
          f"model A (without 1024): GPU x{typical(frame[frame.width != 1024].model_a_gpu_us / frame[frame.width != 1024].gpu_us):.2f}, "
          f"CPU x{typical(frame[frame.width != 1024].model_a_cpu_us / frame[frame.width != 1024].cpu_us):.2f}")
    for label, column, part in (("model A", "model_a_gpu_wins", frame[frame.width != 1024]), ("model B", "model_b_gpu_wins", frame)):
        difference = (part[column].astype(bool) == part.measured).astype(float) - (~part.measured).astype(float)
        sums = difference.groupby(part.algorithm).sum().to_numpy()
        counts = difference.groupby(part.algorithm).size().to_numpy()
        picks = rng.integers(0, len(sums), size=(args.replicates, len(sums)))
        low, high = np.percentile(sums[picks].sum(axis=1) / counts[picks].sum(axis=1), [2.5, 97.5])
        print(f"{label} minus always CPU on the same {len(part)} cases: {100 * difference.mean():.1f} points [{100 * low:.1f}, {100 * high:.1f}], "
              f"always CPU there {100 * (~part.measured).mean():.1f} %, mean loss {100 * part.loss_cpu.mean():.1f} %")


predict() if args.command == "predict" else check()
