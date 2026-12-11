import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot CPU speedup against the number of threads for all algorithms.")
parser.add_argument("--input", type=Path, default=project / "results/thread_scaling_final.csv")
parser.add_argument("--output", type=Path, default=project / "results/thread_scaling_final_plots")
parser.add_argument("--performance-cores", type=int, default=5)
parser.add_argument("--cores", type=int, default=11)
parser.add_argument("--final-summary", type=Path, default=project / "results/final_comparison_plots/summary.csv")
args = parser.parse_args()

names = {"negative": "Negacja obrazu", "contrast": "Zmiana kontrastu", "threshold": "Progowanie", "convolution": "Filtr konwolucyjny 3×3",
         "distortion": "Korekcja dystorsji", "resize": "Zmiana rozmiaru ×2", "gabor": "Filtr Gabora 25×25",
         "median": "Filtr medianowy 3×3", "bernsen": "Bernsen (r = 7)", "niblack": "Niblack (r = 7)",
         "sauvola": "Sauvola (r = 7)", "otsu": "Otsu", "multi_otsu": "Multi-Otsu (3 klasy)",
         "peaks_valleys": "Doliny histogramu", "canny": "Detektor Canny'ego", "region_growing": "Rozrost obszaru"}
order = ["negative", "contrast", "threshold", "convolution", "distortion", "resize", "gabor", "median", "bernsen",
         "niblack", "sauvola", "otsu", "multi_otsu", "peaks_valleys", "canny", "region_growing"]
equal_color, dynamic_color = "#6250d6", "#1baf7a"
ink, muted, grid, shade = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
dashed = (0, (4, 2))

plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                     "ytick.color": muted, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
args.output.mkdir(parents=True, exist_ok=True)


def spread(values):
    return 1.4826 * (values - values.median()).abs().median()


raw = pd.read_csv(args.input)
if (raw["different_pixels"] != 0).any():
    print("Pixels differ from the CPU reference:")
    print(raw[raw["different_pixels"] != 0][["algorithm", "mode", "threads", "round"]].to_string(index=False))
runs = raw[raw["algorithm"] != "empty_threads"]
summary = runs.groupby(["algorithm", "mode", "threads"]).agg(median_us=("total_us", "median"), sd_us=("total_us", spread),
                                                            rounds=("total_us", "size")).reset_index()
single = summary[summary["mode"] == "cpu_1t"].set_index("algorithm")
summary = summary[summary["mode"] != "cpu_1t"].copy()
summary["single_us"] = summary["algorithm"].map(single["median_us"])
summary["single_sd_us"] = summary["algorithm"].map(single["sd_us"])
summary["speedup"] = summary["single_us"] / summary["median_us"]
summary["speedup_sd"] = summary["speedup"] * ((summary["single_sd_us"] / summary["single_us"]) ** 2 +
                                              (summary["sd_us"] / summary["median_us"]) ** 2) ** 0.5
summary.sort_values(["algorithm", "mode", "threads"]).to_csv(args.output / "summary.csv", index=False)
overhead = raw[raw["algorithm"] == "empty_threads"].groupby("threads")["total_us"].agg(median_us="median", sd_us=spread)
overhead.to_csv(args.output / "overhead.csv")

threads = sorted(summary["threads"].unique())
figure, axes = plt.subplots(4, 4, figsize=(5.7, 7.6), sharex=True, sharey=True, layout="constrained")
figure.get_layout_engine().set(h_pad=0.02, w_pad=0.04, hspace=0.02, wspace=0.06)
for axis, algorithm in zip(axes.flat, order):
    axis.axvspan(0.5, args.performance_cores + 0.5, color=shade, zorder=0)
    axis.plot(threads, [min(count, args.cores) for count in threads], color=muted, linewidth=1, linestyle=":", zorder=1)
    for mode, color, marker, style, hollow in [("cpu_nt", equal_color, "o", dashed, True),
                                               ("cpu_dynamic", dynamic_color, "s", "-", False)]:
        frame = summary[(summary["algorithm"] == algorithm) & (summary["mode"] == mode)].sort_values("threads")
        axis.errorbar(frame["threads"], frame["speedup"], yerr=frame["speedup_sd"], color=color, linewidth=1.4,
                      linestyle=style, marker=marker, markersize=3, markerfacecolor="white" if hollow else color,
                      markeredgewidth=1, elinewidth=0.8, capsize=1.5, zorder=3)
    axis.set_xlim(0, max(threads) + 1)
    axis.set_xticks([1, 5, 11, 16, 22])
    axis.set_ylim(0, 7.5)
    axis.set_yticks([0, 2, 4, 6])
    axis.tick_params(labelsize=7.5)
    axis.grid(color=grid, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_title(names[algorithm], fontsize=7.5, color=ink, pad=3)
figure.supxlabel("liczba wątków", fontsize=8.5)
figure.supylabel("przyspieszenie obliczeń", fontsize=8.5)
handles = [Line2D([], [], color=equal_color, linewidth=1.4, linestyle=dashed, marker="o", markersize=3.5,
                  markerfacecolor="white", label="podział równy"),
           Line2D([], [], color=dynamic_color, linewidth=1.4, marker="s", markersize=3.5, label="podział dynamiczny"),
           Line2D([], [], color=muted, linewidth=1, linestyle=":", label="przyspieszenie idealne"),
           Patch(facecolor=shade, edgecolor="none", label=f"do {args.performance_cores} wątków: rdzenie wydajne")]
figure.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=8.5)
figure.savefig(args.output / "thread_scaling.png")
figure.savefig(args.output / "thread_scaling.pdf")
plt.close(figure)


def uncertain(value, deviation):
    if deviation <= 0:
        digits = max(0, 2 - math.floor(math.log10(value)))
    else:
        exponent = math.floor(math.log10(deviation))
        digits = max(0, -exponent + (1 if deviation / 10 ** exponent < 2 else 0))
    digits = min(digits, 2)
    text = f"{value:.{digits}f}".replace(".", "{,}")
    if deviation > 0:
        shown = max(round(deviation, digits), 10 ** -digits)
        text += r"\,{\pm}\," + f"{shown:.{digits}f}".replace(".", "{,}")
    return r"\(" + text + r"\)"


shown = [count for count in [2, 5, 8, 11, 16, 22] if count in overhead.index]
lines = [r"\begin{table}[H]", r"\centering",
         r"\caption{Czas utworzenia i zakończenia pustych wątków [\(\mu\mathrm{s}\)]. Mediana median pięciu rund po 30 powtórzeń; \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund.}",
         r"\label{tab:thread-overhead-final}", r"\begingroup", r"\footnotesize",
         r"\begin{tabular}{@{}l" + "r" * len(shown) + r"@{}}", r"\toprule",
         r"\textbf{Liczba wątków} & " + " & ".join(rf"\textbf{{{count}}}" for count in shown) + r" \\", r"\midrule",
         "Narzut & " + " & ".join(uncertain(overhead.loc[count, "median_us"], overhead.loc[count, "sd_us"]) for count in shown) + r" \\",
         r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}", ""]
final = pd.read_csv(args.final_summary).set_index(["algorithm", "width", "mode"])
rows = []
for width in [256, 1024, 4096]:
    single_time = final.loc[("threshold", width, "cpu_1t")]
    many = final.loc[("threshold", width, "cpu_nt")]
    rows.append(rf"\({width}^2\) & " + uncertain(single_time["median_us"], single_time["sd_us"]) + " & "
                + uncertain(many["median_us"], many["sd_us"]) + r" \\")
eleven = overhead.loc[args.cores]
lines += [r"\begin{table}[H]", r"\centering",
          r"\caption{Czas progowania na jednym wątku i na " + str(args.cores) + r" wątkach z podziałem równym [\(\mu\mathrm{s}\)]. "
          r"Narzut utworzenia i zakończenia " + str(args.cores) + " pustych wątków wynosi "
          + uncertain(eleven["median_us"], eleven["sd_us"]) + r"\,\(\mu\mathrm{s}\) (tab.~\ref{tab:thread-overhead-final}). "
          r"Mediana median rund; \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund.}",
          r"\label{tab:thread_overhead}", r"\begingroup", r"\footnotesize", r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
          r"\textbf{Obraz} & \textbf{CPU 1 wątek} & \textbf{CPU " + str(args.cores) + r" wątków} \\", r"\midrule", *rows,
          r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}", ""]
(args.output / "overhead_table.tex").write_text("\n".join(lines))
print(f"Saved to {args.output}")
