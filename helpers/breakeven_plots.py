import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot predicted against measured break-even and energy against time.")
parser.add_argument("--validation", type=Path, default=project / "results/model_validation")
parser.add_argument("--energy", type=Path, default=project / "results/energy/rounds/energy_rounds_comparison.csv")
parser.add_argument("--output", type=Path, default=project / "results/breakeven_plots")
args = parser.parse_args()

opencl_color, metal_color = "#2a78d6", "#eb6834"
ink, muted, grid, shade = "#0b0b0b", "#52514e", "#e4e3df", "#f1efe9"
versions = [("opencl", "OpenCL", opencl_color, "^", False), ("metal", "Metal", metal_color, "s", False),
            ("metal_zero_copy", "Metal bez kopiowania", metal_color, "s", True)]
names = {"contrast": "kontrast", "threshold": "progowanie", "convolution": "konwolucja"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                     "ytick.color": muted, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
args.output.mkdir(parents=True, exist_ok=True)


def comma(value, _=None):
    if value >= 1:
        return f"{value:,.0f}".replace(",", " ")
    return f"{value:.{max(1, -math.floor(math.log10(value)))}f}".replace(".", ",")


def log_axes(axis, low, high):
    for scale, limits in ((axis.set_xscale, axis.set_xlim), (axis.set_yscale, axis.set_ylim)):
        scale("log")
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])
    for which in (axis.xaxis, axis.yaxis):
        which.set_major_locator(LogLocator(base=10))
        which.set_major_formatter(FuncFormatter(comma))
        which.set_minor_formatter(NullFormatter())
    axis.grid(True, which="major", color=grid, linewidth=0.6)
    axis.set_axisbelow(True)


def handles():
    return [Line2D([], [], linestyle="none", marker=marker, markersize=5, color=color, markerfacecolor="white" if hollow else color,
                   markeredgewidth=1.1, label=label) for _, label, color, marker, hollow in versions]


frames = []
for image in ("cms", "collision"):
    suffix = "" if image == "cms" else "_" + image
    predicted = pd.read_csv(args.validation / f"predictions{suffix}.csv")
    measured = pd.read_csv(args.validation / f"comparison{suffix}.csv")[["algorithm", "width", "mode", "margin", "measured"]]
    frame = predicted.merge(measured, on=["algorithm", "width", "mode"], validate="one_to_one")
    frame["image"] = image
    frames.append(frame)
model = pd.concat(frames, ignore_index=True)
model["predicted_ratio"] = model.model_b_gpu_us / model.model_b_cpu_us
model["content_dependent"] = model.algorithm.isin(["canny", "region_growing"])
model["correct"] = model.model_b_gpu_wins == model.measured

low, high = (0.2, 0.02), (5, 3000)
figure, axes = plt.subplots(1, 2, figsize=(5.9, 3.1), sharex=True, sharey=True)
for axis, dependent in zip(axes, (False, True)):
    part = model[model.content_dependent == dependent]
    log_axes(axis, low, high)
    axis.fill_between([low[0], 1], 1, high[1], color=shade, linewidth=0)
    axis.fill_between([1, high[0]], low[1], 1, color=shade, linewidth=0)
    axis.axhline(1, color=muted, linewidth=0.8)
    axis.axvline(1, color=muted, linewidth=0.8)
    axis.plot([low[0], high[0]], [low[0], high[0]], color=muted, linewidth=0.8, linestyle=(0, (2, 2)))
    for mode, _, color, marker, hollow in versions:
        points = part[part["mode"] == mode]
        axis.plot(points.predicted_ratio, points.margin, linestyle="none", marker=marker, markersize=3.6, color=color,
                  markerfacecolor="white" if hollow else color, markeredgewidth=0.9, alpha=0.8)
    title = "Canny i rozrost obszaru" if dependent else "Pozostałe algorytmy"
    axis.set_title(f"{title}\n{len(part)} przypadków, {100 * part.correct.mean():.0f}\u202f% trafnych", fontsize=8.5, color=ink)
    axis.text(0.04, 0.97, "zły wybór:\nGPU wolniejsze", transform=axis.transAxes, fontsize=7, color=muted, va="top")
    axis.text(0.96, 0.03, "zły wybór:\nCPU wolniejsze", transform=axis.transAxes, fontsize=7, color=muted, ha="right")
    axis.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
axes[0].set_ylabel("zmierzony czas GPU / czas CPU")
figure.supxlabel("przewidywany czas GPU / czas CPU (model B)", fontsize=9, color=ink)
figure.legend(handles=handles() + [Line2D([], [], color=muted, linewidth=0.8, linestyle=(0, (2, 2)), label="przewidywanie = pomiar")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8, handlelength=2.2)
figure.tight_layout()
figure.savefig(args.output / "breakeven_predicted_measured.png")
figure.savefig(args.output / "breakeven_predicted_measured.pdf")
print(model.groupby("content_dependent").correct.agg(["size", "mean"]).round(3).to_string())

energy = pd.read_csv(args.energy)
low, high = (0.05, 0.02), (15, 8)
figure, axes = plt.subplots(1, 2, figsize=(5.9, 3.1), sharex=True, sharey=True)
for axis, width in zip(axes, (512, 4096)):
    part = energy[energy.width == width]
    log_axes(axis, low, high)
    axis.fill_between([1, high[0]], low[1], 1, color=shade, linewidth=0)
    axis.axhline(1, color=muted, linewidth=0.8)
    axis.axvline(1, color=muted, linewidth=0.8)
    axis.plot([low[0], high[0]], [low[0], high[0]], color=muted, linewidth=0.8, linestyle=(0, (2, 2)))
    for mode, _, color, marker, hollow in versions:
        points = part[part["mode"] == mode]
        axis.errorbar(points.time_ratio, points.energy_ratio, yerr=points.energy_ratio_spread, linestyle="none", marker=marker,
                      markersize=4, color=color, markerfacecolor="white" if hollow else color, markeredgewidth=1,
                      elinewidth=0.8, alpha=0.9)
    for row in part[part.energy_ratio > 1].itertuples():
        right = width == 512 and row.algorithm != "contrast"
        shift = {"threshold": 3, "convolution": -3}.get(row.algorithm, 0) if width == 512 else 0
        axis.annotate(names.get(row.algorithm, row.algorithm), (row.time_ratio, row.energy_ratio), xytext=(5 if right else -5, shift),
                      textcoords="offset points", fontsize=6.5, color=muted, ha="left" if right else "right", va="center")
    saves = part[(part.time_ratio > 1) & (part.energy_ratio < 1)]
    axis.text(0.97, 0.03, f"GPU wolniejsze,\nale zużywa mniej\nenergii: {len(saves)}", transform=axis.transAxes, fontsize=7,
              color=muted, ha="right")
    axis.set_title(f"Obraz {width}\u00d7{width}", fontsize=8.5, color=ink)
    axis.set_xlabel("czas GPU / czas CPU")
axes[0].set_ylabel("energia GPU / energia CPU")
figure.legend(handles=handles() + [Line2D([], [], color=muted, linewidth=0.8, linestyle=(0, (2, 2)), label="równa moc GPU i CPU")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8, handlelength=2.2)
figure.tight_layout()
figure.savefig(args.output / "energy_time.png")
figure.savefig(args.output / "energy_time.pdf")
print("GPU slower but saves energy:", int(((energy.time_ratio > 1) & (energy.energy_ratio < 1)).sum()),
      "range of energy ratio", energy.energy_ratio.min().round(3), energy.energy_ratio.max().round(2),
      "time ratio", energy.time_ratio.min().round(3), energy.time_ratio.max().round(2))
print("predicted ratio range", model.predicted_ratio.min().round(3), model.predicted_ratio.max().round(2),
      "measured", model.margin.min().round(4), model.margin.max().round(0))
