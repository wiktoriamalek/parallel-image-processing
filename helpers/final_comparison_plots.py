import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator
import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot the final comparison of CPU, OpenCL and Metal.")
parser.add_argument("--input", type=Path, default=project / "results/final_comparison.csv")
parser.add_argument("--output", type=Path, default=project / "results/final_comparison_plots")
parser.add_argument("--table-size", type=int, default=2048)
args = parser.parse_args()

names = {"negative": "Negacja obrazu", "contrast": "Zmiana kontrastu", "threshold": "Progowanie", "convolution": "Filtr konwolucyjny 3×3",
         "distortion": "Korekcja dystorsji", "resize": "Zmiana rozmiaru ×2", "gabor": "Filtr Gabora 25×25",
         "median": "Filtr medianowy 3×3", "bernsen": "Bernsen (r = 7)", "niblack": "Niblack (r = 7)",
         "sauvola": "Sauvola (r = 7)", "otsu": "Otsu", "multi_otsu": "Multi-Otsu (3 klasy)",
         "peaks_valleys": "Doliny histogramu", "canny": "Detektor Canny'ego", "region_growing": "Rozrost obszaru"}
groups = [("low", "Algorytmy o małej liczbie obliczeń na piksel",
           ["negative", "contrast", "threshold", "convolution", "distortion", "resize"]),
          ("high", "Algorytmy o dużej liczbie obliczeń na piksel", ["gabor", "median", "bernsen", "niblack", "sauvola"]),
          ("dependencies", "Algorytmy z zależnościami między pikselami",
           ["otsu", "multi_otsu", "peaks_valleys", "canny", "region_growing"])]
cpu_color, opencl_color, metal_color = "#1baf7a", "#2a78d6", "#eb6834"
total_color, kernel_color = "#6250d6", "#1baf7a"
ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
dashed = (0, (4, 2))
series = [("cpu_1t", "CPU, 1 wątek", cpu_color, "o", dashed, True),
          ("cpu_best", "CPU, 11 wątków", cpu_color, "o", "-", False),
          ("opencl", "OpenCL", opencl_color, "^", "-", False),
          ("metal", "Metal", metal_color, "s", "-", False),
          ("metal_zero_copy", "Metal bez kopiowania", metal_color, "s", dashed, True)]
opencl_zero_copy = ("opencl_zero_copy", "OpenCL bez kopiowania", opencl_color, "^", dashed, True)
sizes = [256, 512, 1024, 2048, 4096, 8192]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                     "ytick.color": muted, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
args.output.mkdir(parents=True, exist_ok=True)


def comma(value):
    if value >= 1:
        text = f"{value:,.0f}".replace(",", " ")
    else:
        text = f"{value:.{max(1, -math.floor(math.log10(value)))}f}"
    return text.replace(".", ",")


raw = pd.read_csv(args.input)
different = raw[raw["different_pixels"] != 0]
if not different.empty:
    print("Pixels differ from the CPU reference:")
    print(different[["algorithm", "width", "mode", "round", "different_pixels"]].to_string(index=False))
def spread(values):
    return 1.4826 * (values - values.median()).abs().median()


summary = raw.groupby(["algorithm", "width", "mode"]).agg(median_us=("total_us", "median"), sd_us=("total_us", spread),
                                                         std_us=("total_us", "std"), rounds=("total_us", "size"),
                                                         repeats=("repeats", "min"), kernel_us=("kernel_us", "median"),
                                                         kernel_sd_us=("kernel_us", spread)).reset_index()
multi = summary[summary["mode"].isin(["cpu_nt", "cpu_dynamic"])]
best = multi.loc[multi.groupby(["algorithm", "width"])["median_us"].idxmin()].copy()
best["split"] = best["mode"].map({"cpu_nt": "równy", "cpu_dynamic": "dynamiczny"})
best["mode"] = "cpu_best"
summary = pd.concat([summary, best], ignore_index=True)
summary.sort_values(["algorithm", "width", "mode"]).to_csv(args.output / "summary.csv", index=False)
data = summary.set_index(["algorithm", "width", "mode"])


def point(algorithm, width, mode):
    return data.loc[(algorithm, width, mode)]


def size_axis(axis):
    axis.set_xscale("log", base=2)
    axis.xaxis.set_major_locator(FixedLocator(sizes[1::2]))
    axis.xaxis.set_minor_locator(FixedLocator(sizes[::2]))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.grid(axis="x", which="both", color=grid, linewidth=0.6)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)}"))
    axis.set_xlim(sizes[0] / 1.25, sizes[-1] * 1.25)


def series_handles(shown):
    return [Line2D([], [], color=color, linewidth=1.6, linestyle=style, marker=marker, markersize=4.5,
                   markerfacecolor="white" if hollow else color, markeredgewidth=1.2, label=label)
            for _, label, color, marker, style, hollow in shown]


for key, title, members in groups:
    figure, axes = plt.subplots(2, 3, figsize=(5.9, 4.4))
    zero_copy = summary["algorithm"].isin(members) & (summary["mode"] == opencl_zero_copy[0])
    drawn = series + [opencl_zero_copy] if zero_copy.any() else series
    shown = series[:3] + [opencl_zero_copy] + series[3:] if zero_copy.any() else series
    for axis, algorithm in zip(axes.flat, members):
        for mode, label, color, marker, style, hollow in drawn:
            frame = summary[(summary["algorithm"] == algorithm) & (summary["mode"] == mode)].sort_values("width")
            axis.errorbar(frame["width"], frame["median_us"] / 1000, yerr=frame["sd_us"] / 1000, color=color, linewidth=1.6,
                          linestyle=style, marker=marker, markersize=4.5, markerfacecolor="white" if hollow else color,
                          markeredgewidth=1.2, elinewidth=1, capsize=2, zorder=3)
        size_axis(axis)
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: comma(value)))
        axis.grid(color=grid, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.set_title(names[algorithm], fontsize=9, color=ink, pad=3)
    for axis in axes[-1]:
        axis.set_xlabel("długość boku obrazu [px]")
    for axis in axes[:, 0]:
        axis.set_ylabel("czas [ms]")
    if len(members) < axes.size:
        for axis in axes.flat[len(members):]:
            axis.axis("off")
        axes.flat[-1].legend(handles=series_handles(shown), loc="center", fontsize=8.5, handlelength=2.6)
        figure.tight_layout(h_pad=1.0, w_pad=0.8)
    else:
        figure.tight_layout(h_pad=1.0, w_pad=0.8)
        figure.legend(handles=series_handles(shown), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5,
                      handlelength=2.6)
    figure.savefig(args.output / f"time_{key}.png")
    figure.savefig(args.output / f"time_{key}.pdf")
    plt.close(figure)

order = [algorithm for _, _, members in groups for algorithm in members]
figure, axes = plt.subplots(4, 4, figsize=(5.9, 6.0), sharex=True, sharey=True)
for axis, algorithm in zip(axes.flat, order):
    for field, deviation, color, marker, style in [("median_us", "sd_us", total_color, "o", "-"),
                                                   ("kernel_us", "kernel_sd_us", kernel_color, "D", dashed)]:
        ratios, errors = [], []
        for width in sizes:
            opencl, metal = point(algorithm, width, "opencl"), point(algorithm, width, "metal")
            ratio = opencl[field] / metal[field]
            ratios.append(ratio)
            errors.append(ratio * math.hypot(opencl[deviation] / opencl[field], metal[deviation] / metal[field]))
        axis.errorbar(sizes, ratios, yerr=errors, color=color, linewidth=1.6, linestyle=style, marker=marker,
                      markersize=4, markerfacecolor="white" if marker == "D" else color, markeredgewidth=1.2, elinewidth=1,
                      capsize=2, zorder=3)
    size_axis(axis)
    axis.set_yscale("log")
    ticks = [0.5, 1, 2, 4]
    axis.yaxis.set_major_locator(FixedLocator(ticks))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: comma(value)))
    axis.set_ylim(0.4, 5)
    axis.axhline(1, color=muted, linewidth=1)
    axis.grid(axis="y", color=grid, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_title(names[algorithm], fontsize=7.5, color=ink, pad=3)
figure.supxlabel("długość boku obrazu [px]", fontsize=8)
for axis in axes[:, 0]:
    axis.set_ylabel("OpenCL ÷ Metal", fontsize=7.5)
figure.legend(handles=[Line2D([], [], color=total_color, linewidth=1.6, marker="o", markersize=4, label="cały przebieg"),
                       Line2D([], [], color=kernel_color, linewidth=1.6, marker="D", markersize=4, markerfacecolor="white",
                              linestyle=dashed, label="same kernele")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
figure.tight_layout(h_pad=0.6, w_pad=0.4)
figure.savefig(args.output / "ratio_opencl_metal.png")
figure.savefig(args.output / "ratio_opencl_metal.pdf")
plt.close(figure)


def uncertain(median, deviation):
    if deviation <= 0:
        digits = max(0, 2 - math.floor(math.log10(median)))
    else:
        exponent = math.floor(math.log10(deviation))
        leading = deviation / 10 ** exponent
        digits = max(0, -exponent + (1 if leading < 2 else 0))
    digits = min(digits, 3)
    text = f"{median:.{digits}f}".replace(".", "{,}")
    if deviation > 0:
        shown = max(round(deviation, digits), 10 ** -digits)
        text += r"\,{\pm}\," + f"{shown:.{digits}f}".replace(".", "{,}")
    return r"\(" + text + r"\)"


def table(label, caption, columns, header, body):
    return "\n".join([r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                      r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", header + r" \\", r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}", ""])


size = args.table_size
table_names = dict(names, median=r"\shortstack[l]{Filtr medianowy 3×3\\(sortowanie)}")
body = []
for index, (_, title, members) in enumerate(groups):
    if index:
        body.append(r"\midrule")
    body.append(r"\multicolumn{6}{@{}l}{\textit{" + title + r"}} \\")
    for algorithm in members:
        cells = [table_names[algorithm]]
        for mode, *_ in series:
            entry = point(algorithm, size, mode)
            cell = uncertain(entry["median_us"] / 1000, entry["sd_us"] / 1000)
            if mode == "cpu_best" and entry["split"] == "dynamiczny":
                cell += r"\textsuperscript{*}"
            cells.append(cell)
        body.append(" & ".join(cells) + r" \\")
header = (r"\textbf{Algorytm} & \shortstack{\textbf{CPU}\\\textbf{1 wątek}} & \shortstack{\textbf{CPU}\\\textbf{11 wątków}} & "
          r"\textbf{OpenCL} & \textbf{Metal} & \shortstack{\textbf{Metal bez}\\\textbf{kopiowania}}")
caption = (r"Czas przetwarzania obrazu CMS \(" + str(size) + r"\times" + str(size) + r"\) wraz z przesłaniem danych [ms]. "
           r"Mediana median rund (pięciu, a gdy szacowany czas wywołania przekraczał 0,2~s, trzech); \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund. "
           r"CPU z 11 wątkami: szybszy z podziałów równego i dynamicznego, \textsuperscript{*} oznacza podział dynamiczny.")
tables = [table("tab:final-times", caption, "lrrrrr", header, body)]


def win_sizes(algorithm, mode):
    faster = [point(algorithm, width, mode)["median_us"] < point(algorithm, width, "cpu_best")["median_us"]
              for width in sizes]
    ranges, start = [], None
    for index, value in enumerate(faster + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            ranges.append((start, index - 1))
            start = None
    if not ranges:
        return "---"
    texts = []
    for first, last in ranges:
        if last == len(sizes) - 1:
            texts.append(f"od {sizes[first]}")
        elif first == last:
            texts.append(str(sizes[first]))
        else:
            texts.append(f"{sizes[first]}--{sizes[last]}")
    return ", ".join(texts)


def speedup(algorithm, mode):
    cpu = point(algorithm, sizes[-1], "cpu_best")["median_us"]
    gpu = point(algorithm, sizes[-1], mode)["median_us"]
    return r"\(" + f"{cpu / gpu:.{2 if cpu / gpu < 10 else 1}f}".replace(".", "{,}") + r"\)"


body = []
for index, (_, title, members) in enumerate(groups):
    if index:
        body.append(r"\midrule")
    body.append(r"\multicolumn{7}{@{}l}{\textit{" + title + r"}} \\")
    for algorithm in members:
        cells = [table_names[algorithm]] + [win_sizes(algorithm, mode) for mode in ("opencl", "metal", "metal_zero_copy")]
        cells += [speedup(algorithm, mode) for mode in ("opencl", "metal", "metal_zero_copy")]
        body.append(" & ".join(cells) + r" \\")
header = (r"& \multicolumn{3}{c}{\textbf{GPU szybsze dla boku [px]}} & \multicolumn{3}{c}{\textbf{Przyspieszenie przy \(8192^2\)}} \\"
          "\n" r"\cmidrule(lr){2-4}\cmidrule(l){5-7}" "\n"
          r"\textbf{Algorytm} & \textbf{OpenCL} & \textbf{Metal} & \shortstack{\textbf{Metal bez}\\\textbf{kopiowania}} & "
          r"\textbf{OpenCL} & \textbf{Metal} & \shortstack{\textbf{Metal bez}\\\textbf{kopiowania}}")
caption = (r"Rozmiary obrazu, dla których GPU jest szybsze od CPU z 11 wątkami, oraz przyspieszenie względem CPU "
           r"z 11 wątkami dla obrazu \(8192\times8192\). Czasy wraz z przesłaniem danych, mierzone dla boków od 256 do 8192 px; "
           r"--- oznacza, że CPU było szybsze dla wszystkich rozmiarów.")
tables.append(table("tab:final-crossover", caption, "lrrrrrr", header, body))

largest = sizes[-1]
traffic = 2 * largest * largest
rows = [("CPU, 1 wątek", "cpu_1t", "median_us", "sd_us", True),
        ("CPU, 11 wątków", "cpu_best", "median_us", "sd_us", True),
        ("OpenCL, cały przebieg", "opencl", "median_us", "sd_us", False),
        ("OpenCL, sam kernel", "opencl", "kernel_us", "kernel_sd_us", True),
        ("Metal, cały przebieg", "metal", "median_us", "sd_us", False),
        ("Metal, sam kernel", "metal", "kernel_us", "kernel_sd_us", True),
        ("Metal bez kopiowania, cały przebieg", "metal_zero_copy", "median_us", "sd_us", True),
        ("Metal bez kopiowania, sam kernel", "metal_zero_copy", "kernel_us", "kernel_sd_us", True)]
body = []
for label, mode, field, deviation, rate in rows:
    entry = point("negative", largest, mode)
    cell = uncertain(entry[field] / 1000, entry[deviation] / 1000)
    if mode == "cpu_best" and entry["split"] == "dynamiczny":
        cell += r"\textsuperscript{*}"
    speed = r"\(" + f"{traffic / entry[field] / 1000:.1f}".replace(".", "{,}") + r"\)" if rate else "---"
    body.append(f"{label} & {cell} & {speed}" + r" \\")
header = r"\textbf{Wersja} & \textbf{Czas [ms]} & \shortstack{\textbf{Przepustowość}\\\textbf{[GB/s]}}"
caption = (r"Negatyw obrazu CMS \(" + str(largest) + r"\times" + str(largest) + r"\) [ms]: odczyt i zapis "
           + f"{traffic / 1e6:.1f}".replace(".", "{,}") + r"~MB. Mediana median rund; \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund. "
           r"Przepustowość policzono tylko dla wersji, w których dane nie są kopiowane do bufora GPU.")
tables.append(table("tab:unified-memory", caption, "lrr", header, body))
(args.output / "tables.tex").write_text("\n".join(tables))
print(f"Wrote {args.output}")
