import argparse
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

project = Path(__file__).resolve().parents[1]
HEADER = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\) \*\*\*")
POWER = {"cpu_mw": re.compile(r"^CPU Power: (\d+) mW"), "gpu_mw": re.compile(r"^GPU Power: (\d+) mW"),
         "combined_mw": re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW")}
MODES = ["opencl", "metal", "metal_zero_copy"]


def samples(path):
    rows, current = [], None
    for line in Path(path).read_text(errors="ignore").splitlines():
        header = HEADER.search(line)
        if header:
            if current:
                rows.append(current)
            stamp = datetime.strptime(header.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp() * 1000.0
            current = dict(stamp_ms=stamp, elapsed_ms=float(header.group(2)))
            continue
        if current is not None:
            for key, pattern in POWER.items():
                match = pattern.search(line.strip())
                if match:
                    current[key] = float(match.group(1))
    if current:
        rows.append(current)
    frame = pd.DataFrame(rows).dropna()
    cumulative = frame.elapsed_ms.cumsum().to_numpy()
    low = np.max(frame.stamp_ms.to_numpy() - cumulative)
    high = np.min(frame.stamp_ms.to_numpy() + 1000.0 - cumulative)
    offset = (low + high) / 2 if high > low else low
    frame["end_ms"] = offset + cumulative
    frame["start_ms"] = frame.end_ms - frame.elapsed_ms
    return frame


def window_power(frame, start, end, trim):
    inside = frame[(frame.start_ms >= start + trim) & (frame.end_ms <= end - trim)]
    if len(inside) < 3:
        return None
    weights = inside.elapsed_ms
    return {key: float(np.average(inside[key], weights=weights)) for key in ("cpu_mw", "gpu_mw", "combined_mw")} | {"samples": len(inside)}


def measure(windows, frame, trim):
    rows = []
    for w in windows.itertuples():
        power = window_power(frame, w.start_ms, w.end_ms, trim)
        if power is None:
            continue
        rows.append(dict(algorithm=w.algorithm, mode=w.mode, width=w.width, median_us=w.median_us,
                         energy_mj=power["combined_mw"] * w.median_us / 1e6, **power))
    result = pd.DataFrame(rows)
    gaps = []
    ordered = windows.sort_values("start_ms").reset_index(drop=True)
    for previous, following in zip(ordered.end_ms[:-1], ordered.start_ms[1:]):
        power = window_power(frame, previous + 500, following - 200, 0)
        if power:
            gaps.append(power["combined_mw"])
    return result, float(np.median(gaps)) if gaps else np.nan


def calibrate(arguments):
    frame = samples(arguments.powermetrics)
    windows = pd.read_csv(arguments.calibration_windows)
    measured, idle = measure(windows, frame, arguments.trim)
    measured["family"] = np.where(measured["mode"].str.startswith("cpu"), "cpu11", measured["mode"])
    power = measured.groupby("family").combined_mw.mean()
    print(f"idle {idle:.0f} mW; calibration power per version [mW]: " + ", ".join(f"{k} {v:.0f}" for k, v in power.items()))
    times = pd.read_csv(arguments.times).set_index(["algorithm", "width", "mode"])
    cases = pd.read_csv(arguments.cases)
    rows = []
    for c in cases.itertuples():
        cpu_time = float(times.loc[(c.algorithm, c.width, "cpu_best"), "median_us"])
        for mode in MODES:
            gpu_time = float(times.loc[(c.algorithm, c.width, mode), "median_us"])
            cpu_energy, gpu_energy = power["cpu11"] * cpu_time / 1e6, power[mode] * gpu_time / 1e6
            rows.append(dict(algorithm=c.algorithm, width=c.width, mode=mode, predicted_cpu_mj=cpu_energy, predicted_gpu_mj=gpu_energy,
                             predicted_gpu_saves_energy=gpu_energy < cpu_energy, faster_gpu=gpu_time < cpu_time))
    predictions = pd.DataFrame(rows)
    predictions.to_csv(arguments.output, index=False)
    digest = hashlib.sha256(Path(arguments.output).read_bytes()).hexdigest()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    Path(arguments.output).with_suffix(".sha256").write_text(f"{digest}  {Path(arguments.output).name}  {stamp}\n")
    print(f"{len(predictions)} energy predictions written at {stamp}, sha256 {digest}")


def check(arguments):
    recorded = Path(arguments.output).with_suffix(".sha256").read_text().split()[0]
    actual = hashlib.sha256(Path(arguments.output).read_bytes()).hexdigest()
    print(f"energy predictions sha256 {'matches' if recorded == actual else 'DOES NOT MATCH'} ({recorded[:12]}…)")
    frame = samples(arguments.powermetrics)
    measured, idle = measure(pd.read_csv(arguments.test_windows), frame, arguments.trim)
    measured.to_csv(Path(arguments.output).with_name("energy_measured.csv"), index=False)
    predictions = pd.read_csv(arguments.output)
    cpu = measured[measured["mode"].str.startswith("cpu")].set_index(["algorithm", "width"])
    rows = []
    for p in predictions.itertuples():
        gpu = measured[(measured.algorithm == p.algorithm) & (measured.width == p.width) & (measured["mode"] == p.mode)]
        if gpu.empty or (p.algorithm, p.width) not in cpu.index:
            continue
        c, g = cpu.loc[(p.algorithm, p.width)], gpu.iloc[0]
        rows.append(dict(algorithm=p.algorithm, width=p.width, mode=p.mode, measured_gpu_saves=g.energy_mj < c.energy_mj,
                         energy_ratio=g.energy_mj / c.energy_mj, predicted=p.predicted_gpu_saves_energy, faster_rule=p.faster_gpu,
                         cpu_power=c.combined_mw, gpu_power=g.combined_mw, cpu_mj=c.energy_mj, gpu_mj=g.energy_mj))
    result = pd.DataFrame(rows)
    result.to_csv(Path(arguments.output).with_name("energy_comparison.csv"), index=False)
    print(f"idle power {idle:.0f} mW; cases {len(result)}; GPU uses less energy in {100 * result.measured_gpu_saves.mean():.0f} %")
    for label, column in (("energy model (mode power x time)", "predicted"), ("rule 'the faster one uses less energy'", "faster_rule")):
        correct = result[column] == result.measured_gpu_saves
        print(f"  {label}: {correct.sum()}/{len(result)} correct ({100 * correct.mean():.0f} %)")
        for w in result[~correct].itertuples():
            print(f"      wrong: {w.algorithm} {w.width} {w.mode} (measured GPU/CPU energy {w.energy_ratio:.2f})")
    print("mean power during runs [mW]:", measured.assign(family=np.where(measured["mode"].str.startswith("cpu"), "cpu11", measured["mode"]))
          .groupby("family").combined_mw.agg(["median", "min", "max"]).round(0).to_dict("index"))


def cpu_mode(algorithm):
    return "cpu_nt" if algorithm == "bernsen" else "cpu_dynamic"


def schedule(arguments):
    cases = pd.read_csv(arguments.cases)
    items = [f"{c.algorithm}:{mode}:{c.width}" for c in cases.itertuples() for mode in [cpu_mode(c.algorithm)] + MODES]
    order = np.random.default_rng(arguments.round).permutation(len(items))
    chunks = np.array_split(order, arguments.parts)
    print(";".join(items[i] for i in chunks[arguments.part - 1]))


def spread(values):
    values = np.asarray(values, dtype=float)
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def rounds(arguments):
    recorded = Path(arguments.output).with_suffix(".sha256").read_text().split()[0]
    actual = hashlib.sha256(Path(arguments.output).read_bytes()).hexdigest()
    print(f"energy predictions sha256 {'matches' if recorded == actual else 'DOES NOT MATCH'} ({recorded[:12]}…)")
    frame = samples(arguments.powermetrics)
    directory = Path(arguments.rounds_dir)
    parts, idles = [], []
    for path in sorted(directory.glob("windows_round*.csv")):
        measured, idle = measure(pd.read_csv(path), frame, arguments.trim)
        measured["round"] = int(path.stem.removeprefix("windows_round"))
        parts.append(measured)
        idles.append(idle)
    measured = pd.concat(parts, ignore_index=True)
    measured.to_csv(directory / "energy_rounds_measured.csv", index=False)
    cpu = measured[measured["mode"].str.startswith("cpu")].set_index(["algorithm", "width", "round"])
    pairs = []
    for g in measured[measured["mode"].isin(MODES)].itertuples():
        key = (g.algorithm, g.width, g.round)
        if key in cpu.index:
            c = cpu.loc[key]
            pairs.append(dict(algorithm=g.algorithm, width=g.width, mode=g.mode, round=g.round, ratio=g.energy_mj / c.energy_mj,
                              time_ratio=g.median_us / c.median_us, cpu_power=c.combined_mw, gpu_power=g.combined_mw,
                              cpu_mj=c.energy_mj, gpu_mj=g.energy_mj))
    pairs = pd.DataFrame(pairs)
    predictions = pd.read_csv(arguments.output).set_index(["algorithm", "width", "mode"])
    rows = []
    for (algorithm, width, mode), group in pairs.groupby(["algorithm", "width", "mode"]):
        p = predictions.loc[(algorithm, width, mode)]
        ratio = float(np.median(group.ratio))
        rows.append(dict(algorithm=algorithm, width=width, mode=mode, rounds=len(group), energy_ratio=ratio,
                         energy_ratio_spread=spread(group.ratio), time_ratio=float(np.median(group.time_ratio)),
                         cpu_power=float(np.median(group.cpu_power)), gpu_power=float(np.median(group.gpu_power)),
                         cpu_mj=float(np.median(group.cpu_mj)), gpu_mj=float(np.median(group.gpu_mj)),
                         measured_gpu_saves=ratio < 1.0, predicted=bool(p.predicted_gpu_saves_energy), faster_rule=bool(p.faster_gpu)))
    result = pd.DataFrame(rows)
    result["undecided"] = (result.energy_ratio - result.energy_ratio_spread < 1.0) & (result.energy_ratio + result.energy_ratio_spread > 1.0)
    result.to_csv(directory / "energy_rounds_comparison.csv", index=False)
    print(f"rounds {measured['round'].nunique()}, windows {len(measured)}, idle power {np.nanmedian(idles):.0f} mW")
    print(f"cases {len(result)} (rounds per case {result.rounds.min()}-{result.rounds.max()}); GPU uses less energy in "
          f"{result.measured_gpu_saves.sum()} ({100 * result.measured_gpu_saves.mean():.0f} %); undecided within spread {result.undecided.sum()}")
    print("median energy ratio GPU/CPU: all {:.2f}; ".format(result.energy_ratio.median())
          + ", ".join(f"{m} {result[result['mode'] == m].energy_ratio.median():.2f}" for m in MODES))
    slower = result[(result.time_ratio > 1.0) & result.measured_gpu_saves]
    print(f"GPU slower but uses less energy: {len(slower)}")
    for label, column in (("energy model (mode power x time)", "predicted"), ("rule 'the faster one uses less energy'", "faster_rule")):
        correct = result[column] == result.measured_gpu_saves
        print(f"  {label}: {correct.sum()}/{len(result)} correct ({100 * correct.mean():.0f} %)")
        for w in result[~correct].itertuples():
            print(f"      wrong: {w.algorithm} {w.width} {w.mode} (GPU/CPU energy {w.energy_ratio:.2f} ± {w.energy_ratio_spread:.2f})")
    for w in result[result.undecided].itertuples():
        print(f"  undecided: {w.algorithm} {w.width} {w.mode} ({w.energy_ratio:.2f} ± {w.energy_ratio_spread:.2f})")
    print("power during runs [mW]:", measured.assign(family=np.where(measured["mode"].str.startswith("cpu"), "cpu11", measured["mode"]))
          .groupby("family").combined_mw.agg(["median", "min", "max"]).round(0).to_dict("index"))


parser = argparse.ArgumentParser(description="Energy per image from powermetrics samples and run windows.")
parser.add_argument("command", choices=["calibrate", "check", "schedule", "rounds"])
parser.add_argument("--powermetrics")
parser.add_argument("--calibration-windows", default=str(project / "results/energy/calibration_windows.csv"))
parser.add_argument("--test-windows", default=str(project / "results/energy/test_windows.csv"))
parser.add_argument("--cases", default=str(project / "results/energy/test_cases.csv"))
parser.add_argument("--times", default=str(project / "results/final_comparison_plots/summary.csv"))
parser.add_argument("--output", default=str(project / "results/energy/energy_predictions.csv"))
parser.add_argument("--trim", type=float, default=1000.0)
parser.add_argument("--round", type=int, default=1)
parser.add_argument("--part", type=int, default=1)
parser.add_argument("--parts", type=int, default=2)
parser.add_argument("--rounds-dir", default=str(project / "results/energy/rounds"))
arguments = parser.parse_args()
{"calibrate": calibrate, "check": check, "schedule": schedule, "rounds": rounds}[arguments.command](arguments)
