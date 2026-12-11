from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
summary = pd.read_csv(project / "results/final_comparison_plots/summary.csv")
sizes = [256, 512, 1024, 2048, 4096, 8192]
modes = ["opencl", "metal", "metal_zero_copy"]
algorithms = sorted(summary.algorithm.unique())
point = summary.set_index(["algorithm", "width", "mode"])


def value(algorithm, width, mode, field="median_us"):
    return float(point.loc[(algorithm, width, mode), field])


def pixels(width):
    return float(width) * width


def moved_bytes(algorithm, width):
    return pixels(width) * (1 + (4 if algorithm == "resize" else 1))


thread_overhead = value("negative", 256, "cpu_best") - pixels(256) * value("negative", 8192, "cpu_best") / pixels(8192)
copy_cost = {}
for mode in modes:
    over = {w: value("negative", w, mode) - value("negative", w, mode, "kernel_us") for w in (256, 8192)}
    copy_cost[mode] = 0.0 if mode == "metal_zero_copy" else (over[8192] - over[256]) / (moved_bytes("negative", 8192) - moved_bytes("negative", 256))
fixed_overhead = {mode: value("negative", 256, mode) - value("negative", 256, mode, "kernel_us") for mode in modes}
memory_bandwidth = max(2 * pixels(8192) / value(a, 8192, "metal", "kernel_us") for a in ("negative", "threshold", "contrast"))
cpu_bandwidth = 2 * pixels(8192) / value("negative", 8192, "cpu_best")


def evaluate(predict, label):
    rows = []
    for algorithm in algorithms:
        for mode in modes:
            for width in sizes:
                cpu, gpu = predict(algorithm, width, mode)
                rows.append(dict(algorithm=algorithm, mode=mode, width=width,
                                 measured_gpu_wins=value(algorithm, width, mode) < value(algorithm, width, "cpu_best"),
                                 predicted_gpu_wins=gpu < cpu,
                                 gpu_error=gpu / value(algorithm, width, mode), cpu_error=cpu / value(algorithm, width, "cpu_best")))
    frame = pd.DataFrame(rows)
    frame["correct"] = frame.measured_gpu_wins == frame.predicted_gpu_wins
    wrong = frame[~frame.correct]
    log_error = lambda v: np.exp(np.median(np.abs(np.log(v))))
    print(f"\n{label}")
    print(f"  decision 'GPU faster than CPU 11 threads' correct in {frame.correct.sum()}/{len(frame)} cases "
          f"({100 * frame.correct.mean():.0f} %); typical time error GPU x{log_error(frame.gpu_error):.2f}, CPU x{log_error(frame.cpu_error):.2f}")
    if len(wrong):
        print("  wrong:", ", ".join(f"{r.algorithm}/{r.mode}/{r.width}" for r in wrong.itertuples()))
    return frame


print(f"constants: CPU thread overhead {thread_overhead:.0f} us; fixed GPU overhead "
      + ", ".join(f"{m} {fixed_overhead[m]:.0f} us" for m in modes)
      + "; copy " + ", ".join(f"{m} {1e3 * copy_cost[m]:.2f} us/kB" for m in modes)
      + f"; GPU kernel bandwidth {memory_bandwidth / 1e3:.0f} GB/s; CPU 11-thread bandwidth {cpu_bandwidth / 1e3:.0f} GB/s")

for calibration in (1024, 2048):
    def model_a(algorithm, width, mode, calibration=calibration):
        cpu_per_pixel = (value(algorithm, calibration, "cpu_best") - thread_overhead) / pixels(calibration)
        kernel_per_pixel = value(algorithm, calibration, mode, "kernel_us") / pixels(calibration)
        fixed = (value(algorithm, calibration, mode) - value(algorithm, calibration, mode, "kernel_us")
                 - copy_cost[mode] * moved_bytes(algorithm, calibration))
        cpu = thread_overhead + cpu_per_pixel * pixels(width)
        gpu = fixed + copy_cost[mode] * moved_bytes(algorithm, width) + kernel_per_pixel * pixels(width)
        return cpu, gpu
    evaluate(model_a, f"MODEL A: every algorithm measured once at {calibration}x{calibration} (CPU 11 threads and GPU kernel), global overhead and copy constants")

speedup = np.median([value(a, 2048, "cpu_1t") / value(a, 2048, "cpu_best") for a in algorithms if a not in ("negative", "region_growing")])
ratios = {a: (value(a, 2048, "cpu_1t") / pixels(2048)) / (value(a, 2048, "metal", "kernel_us") / pixels(2048)) for a in algorithms}
print("\nCPU 1 thread / GPU kernel time ratio at 2048 (how much faster the GPU kernel is than one CPU core):")
print("  " + ", ".join(f"{a} {r:.1f}" for a, r in sorted(ratios.items(), key=lambda item: item[1])))


def model_b(algorithm, width, mode):
    others = [ratios[a] for a in algorithms if a != algorithm and a != "region_growing"]
    ratio = np.median(others)
    single_per_pixel = value(algorithm, 2048, "cpu_1t") / pixels(2048)
    io = moved_bytes(algorithm, width)
    cpu = thread_overhead + max(single_per_pixel * pixels(width) / speedup, io / cpu_bandwidth)
    kernel = max(single_per_pixel * pixels(width) / ratio, io / memory_bandwidth)
    gpu = fixed_overhead[mode] + copy_cost[mode] * io + kernel
    return cpu, gpu


evaluate(model_b, f"MODEL B: only the single-thread CPU time at 2048x2048 per algorithm; GPU/CPU ratio = median of the other algorithms (leave one out), CPU speedup {speedup:.1f}")

truth = pd.DataFrame([dict(algorithm=a, mode=m, width=w, wins=value(a, w, m) < value(a, w, "cpu_best"))
                      for a in algorithms for m in modes for w in sizes])
print(f"\nBASELINES on the same {len(truth)} cases:")
print(f"  always CPU: {100 * (~truth.wins).mean():.0f} %; always GPU: {100 * truth.wins.mean():.0f} %")
best = max(((truth.wins == (truth.width >= threshold)).mean(), threshold) for threshold in sizes + [16384])
print(f"  best single size rule (GPU iff side >= {best[1]}): {100 * best[0]:.0f} %")
per_mode = np.mean([max((g.wins == (g.width >= t)).mean() for t in sizes + [16384]) for _, g in truth.groupby("mode")])
print(f"  best size rule chosen separately for each API: {100 * per_mode:.0f} %")
heavy = {a for a in algorithms if value(a, 2048, "cpu_1t") / pixels(2048) > 3e-4}
rule = truth.apply(lambda r: r.algorithm in heavy and r.width >= 512, axis=1)
print(f"  rule 'single-thread cost > 0.3 ns/pixel and side >= 512': {100 * (truth.wins == rule).mean():.0f} %")
per_algorithm = np.mean([max((g.wins == (g.width >= t)).mean() for t in sizes + [16384]) for _, g in truth.groupby(["algorithm", "mode"])])
print(f"  upper bound of any per-algorithm size threshold: {100 * per_algorithm:.0f} %")
