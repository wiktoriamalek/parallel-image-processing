import argparse
import math
from pathlib import Path

import pandas as pd

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Tables comparing the project with MPS and OpenCV from repeated runs.")
parser.add_argument("--input", type=Path, default=project / "results/libraries_final")
parser.add_argument("--size", type=int, default=8192)
parser.add_argument("--small-size", type=int, default=2048)
args = parser.parse_args()

operations = [("threshold", "Progowanie"), ("otsu", "Otsu"), ("convolution_sharpen", r"Wyostrzanie \(3\times3\)"),
              ("convolution_box_blur", r"Rozmycie \(3\times3\)"), ("median_3x3", r"Mediana \(3\times3\)"),
              ("median_5x5", r"Mediana \(5\times5\)"), ("median_7x7", r"Mediana \(7\times7\)"), ("canny", "Canny")]
functions = {"MPSImageThresholdBinary": "ThresholdBinary", "MPSImageConvolution": "Convolution", "MPSImageBox": "Box",
             "MPSImageMedian": "Median"}


def spread(values):
    return 1.4826 * (values - values.median()).abs().median()


def rounds(pattern):
    frames = []
    for path in sorted(args.input.glob(pattern)):
        frame = pd.read_csv(path)
        frame["round"] = int(path.stem.rsplit("round", 1)[1])
        frames.append(frame)
    if not frames:
        raise SystemExit(f"No files {pattern} in {args.input}")
    return pd.concat(frames, ignore_index=True)


mps = []
for _, frame in rounds("mps_round*.csv").groupby("round", sort=True):
    frame = frame.reset_index(drop=True)
    function = [None] * len(frame)
    for index in range(len(frame) - 1, -1, -1):
        name = frame.loc[index, "implementation"]
        function[index] = name.rsplit("_", 1)[0] if name != "project_metal" else function[index + 1]
    frame["function"] = function
    frame["variant"] = frame["implementation"].map(lambda name: "own" if name == "project_metal" else name.rsplit("_", 1)[1])
    mps.append(frame)
mps = pd.concat(mps, ignore_index=True)
mps_summary = mps.groupby(["width", "operation", "function", "variant"]).agg(
    total=("total_us", "median"), total_sd=("total_us", spread), kernel=("kernel_us", "median"),
    kernel_sd=("kernel_us", spread), different=("different_pixels", "max"), rounds=("round", "nunique")).reset_index()
mps_summary[["total", "total_sd", "kernel", "kernel_sd"]] /= 1000

project_runs = rounds("opencv_project_round*.csv")
opencv_runs = rounds("opencv_round*.csv")
cpu = pd.concat([project_runs[["width", "operation", "implementation", "round", "total_us"]],
                 opencv_runs[["width", "operation", "implementation", "round", "total_us"]]], ignore_index=True)
cpu_summary = cpu.groupby(["width", "operation", "implementation"]).agg(total=("total_us", "median"), total_sd=("total_us", spread),
                                                                        rounds=("round", "nunique")).reset_index()
cpu_summary[["total", "total_sd"]] /= 1000
cpu_table = cpu_summary.set_index(["width", "operation", "implementation"])
pixels = opencv_runs[opencv_runs["implementation"] == "opencv_cpu"].groupby(["width", "operation"]).agg(
    different=("different_pixels", "max"), compared=("compared_pixels", "first")).reset_index()


def uncertain(value, deviation):
    if deviation <= 0:
        digits = max(0, 2 - math.floor(math.log10(value)))
    else:
        exponent = math.floor(math.log10(deviation))
        digits = max(0, -exponent + (1 if deviation / 10 ** exponent < 2 else 0))
    digits = min(digits, 3)
    text = f"{value:.{digits}f}".replace(".", "{,}")
    if deviation > 0:
        shown = max(round(deviation, digits), 10 ** -digits)
        text += r"\,{\pm}\," + f"{shown:.{digits}f}".replace(".", "{,}")
    return r"\(" + text + r"\)"


def ratio(value):
    return r"\(" + f"{value:.2f}".replace(".", "{,}") + r"\times\)"


def table(label, caption, columns, header, body):
    return "\n".join([r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                      r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", *header, r"\midrule", *body,
                      r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}", ""])


def cpu_cell(width, operation, implementation):
    entry = cpu_table.loc[(width, operation, implementation)]
    return entry, uncertain(entry["total"], entry["total_sd"])


def own_cpu(width, operation):
    static = cpu_table.loc[(width, operation, "project_cpu_static")]
    dynamic = cpu_table.loc[(width, operation, "project_cpu_dynamic")]
    return (dynamic, True) if dynamic["total"] < static["total"] else (static, False)


def mps_rows(width, operation):
    return mps_summary[(mps_summary["width"] == width) & (mps_summary["operation"] == operation)]


def best_mps(width, operation, function=None, field="kernel"):
    rows = mps_rows(width, operation)
    if function is not None:
        rows = rows[rows["function"] == function]
    library = rows[rows["variant"] != "own"]
    if library.empty:
        return None
    chosen = library.loc[library[field].idxmin()]
    own = rows[(rows["variant"] == "own") & (rows["function"] == chosen["function"])].iloc[0]
    return own, chosen


size = args.size
body = []
for operation, title in operations:
    own, dynamic = own_cpu(size, operation)
    library = cpu_table.loc[(size, operation, "opencv_cpu")]
    cells = [title, uncertain(own["total"], own["total_sd"]) + (r"\textsuperscript{*}" if dynamic else ""),
             uncertain(library["total"], library["total_sd"]), ratio(library["total"] / own["total"])]
    pair = best_mps(size, operation)
    if pair is None:
        cells += ["---", "---", "---"]
    else:
        metal, chosen = pair
        cells += [uncertain(metal["kernel"], metal["kernel_sd"]), uncertain(chosen["kernel"], chosen["kernel_sd"]),
                  ratio(chosen["kernel"] / metal["kernel"])]
    body.append(" & ".join(cells) + r" \\")
header = [r"& \multicolumn{3}{c}{\textbf{CPU, cały przebieg}} & \multicolumn{3}{c}{\textbf{GPU, sam kernel}} \\",
          r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
          r"\textbf{Operacja} & \shortstack{\textbf{własna}\\\textbf{11 wątków}} & \shortstack{\textbf{OpenCV}\\\textbf{wszystkie wątki}} & "
          r"\shortstack{\textbf{OpenCV \(\div\)}\\\textbf{własna}} & \shortstack{\textbf{własna}\\\textbf{Metal}} & \textbf{MPS} & "
          r"\shortstack{\textbf{MPS \(\div\)}\\\textbf{własna}} \\"]
merged = table("tab:libraries",
               rf"Czas przetwarzania obrazu CMS \({size}\times{size}\) [ms]: implementacja własna, biblioteka OpenCV~5.1 na CPU "
               r"(wywoływana z Pythona) i Metal Performance Shaders (MPS) na GPU. Mediana median pięciu rund po 20 powtórzeń; "
               r"\(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund. Iloraz większy od 1 oznacza, że szybsza jest implementacja własna. "
               r"CPU własne: szybszy z podziałów równego i dynamicznego, \textsuperscript{*} oznacza podział dynamiczny. "
               r"Mediana w implementacji własnej używa wspólnej sieci sortującej. "
               r"Dla MPS podano szybszy z wariantów tekstury (zwykła lub utworzona na buforze), a dla rozmycia szybszą z funkcji "
               r"MPSImageConvolution i MPSImageBox. Wyniki obu bibliotek są identyczne z wynikami implementacji własnej "
               r"z wyjątkiem detektora Canny w OpenCV (rozmycie Gaussa \(3\times3\), norma L2, progi 50 i 100).",
               "lrrrrrr", header, body)

body = []
for operation, title in operations:
    for function in sorted(mps_rows(size, operation)["function"].unique(), key=lambda name: name != "MPSImageConvolution"):
        cells = [title, functions[function]]
        for width in [args.small_size, size]:
            metal, chosen = best_mps(width, operation, function)
            cells += [uncertain(metal["kernel"], metal["kernel_sd"]), uncertain(chosen["kernel"], chosen["kernel_sd"])]
        body.append(" & ".join(cells) + r" \\")
header = [rf"& & \multicolumn{{2}}{{c}}{{\textbf{{\({args.small_size}^2\)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{\({size}^2\)}}}} \\",
          r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
          r"\textbf{Operacja} & \textbf{Funkcja MPS} & \textbf{własna} & \textbf{MPS} & \textbf{własna} & \textbf{MPS} \\"]
mps_kernel = table("tab:mps-kernel",
                   r"Czas kernela GPU [ms]: implementacja własna (Metal) i funkcje biblioteki MPS na obrazach CMS. Mediana median "
                   r"pięciu rund po 20 powtórzeń; \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) median rund. Dla MPS podano szybszy "
                   r"z dwóch wariantów: zwykła tekstura lub tekstura utworzona na buforze. "
                   r"Wyniki MPS są identyczne z wynikami CPU we wszystkich pikselach wnętrza obrazu dla boków 512, 2048 i 8192 px.",
                   "llrrrr", header, body)

body = []
for operation, title in operations:
    for function in sorted(mps_rows(size, operation)["function"].unique(), key=lambda name: name != "MPSImageConvolution"):
        rows = mps_rows(size, operation)
        rows = rows[rows["function"] == function].set_index("variant")
        cells = [title, functions[function]] + [uncertain(rows.loc[variant, "total"], rows.loc[variant, "total_sd"])
                                                for variant in ["own", "texture", "linear"]]
        body.append(" & ".join(cells) + r" \\")
header = [r"\textbf{Operacja} & \textbf{Funkcja MPS} & \textbf{Własna} & \shortstack{\textbf{MPS}\\\textbf{zwykła tekstura}} & "
          r"\shortstack{\textbf{MPS}\\\textbf{tekstura na buforze}} \\"]
mps_total = table("tab:mps-total",
                  rf"Całkowity czas przetwarzania obrazu \({size}\times{size}\) z przesłaniem danych [ms]: implementacja własna (Metal) "
                  r"i biblioteka MPS w dwóch wariantach. Mediana median pięciu rund po 20 powtórzeń; \(\pm\) oznacza "
                  r"\(1{,}4826\cdot\mathrm{MAD}\) median rund.", "llrrr", header, body)

body = []
for operation, title in operations:
    own, dynamic = own_cpu(size, operation)
    share = pixels[pixels["operation"] == operation]
    percent = 100 * share["different"] / share["compared"]
    if percent.max() == 0:
        difference = r"\(0\)"
    else:
        low, high = percent.min(), percent.max()
        difference = r"\(" + f"{low:.3f}".replace(".", "{,}") + r"\)--\(" + f"{high:.3f}".replace(".", "{,}") + r"\)"
    cells = [title, cpu_cell(size, operation, "project_cpu1")[1], cpu_cell(size, operation, "opencv_cpu1")[1],
             uncertain(own["total"], own["total_sd"]) + (r"\textsuperscript{*}" if dynamic else ""),
             cpu_cell(size, operation, "opencv_cpu")[1], difference]
    body.append(" & ".join(cells) + r" \\")
header = [r"\textbf{Operacja} & \shortstack{\textbf{własna}\\\textbf{1 wątek}} & \shortstack{\textbf{OpenCV}\\\textbf{1 wątek}} & "
          r"\shortstack{\textbf{własna}\\\textbf{11 wątków}} & \shortstack{\textbf{OpenCV}\\\textbf{wszystkie wątki}} & "
          r"\shortstack{\textbf{różne}\\\textbf{piksele [\%]}} \\"]
opencv_cpu = table("tab:opencv-cpu",
                   rf"Czas przetwarzania obrazu \({size}\times{size}\) na CPU [ms]: implementacja własna i biblioteka OpenCV~5.1 "
                   r"(wywoływana z Pythona). Mediana median pięciu rund po 20 powtórzeń; \(\pm\) oznacza \(1{,}4826\cdot\mathrm{MAD}\) "
                   r"median rund. Dla implementacji własnej na 11 wątkach podano szybszy z podziałów pracy, \textsuperscript{*} oznacza "
                   r"podział dynamiczny. Różne piksele: odsetek pikseli wnętrza obrazu różniących się od wyniku implementacji własnej "
                   r"dla boków 512, 2048 i 8192 px.", "lrrrrr", header, body)

body = []
for operation, title in operations:
    own_gpu, own_gpu_text = cpu_cell(size, operation, "project_opencl")
    library_gpu, library_gpu_text = cpu_cell(size, operation, "opencv_opencl")
    own, _ = own_cpu(size, operation)
    library = cpu_table.loc[(size, operation, "opencv_cpu")]
    cells = [title, own_gpu_text, library_gpu_text, ratio(own["total"] / own_gpu["total"]),
             ratio(library["total"] / own_gpu["total"])]
    body.append(" & ".join(cells) + r" \\")
header = [r"\textbf{Operacja} & \shortstack{\textbf{własna}\\\textbf{OpenCL}} & \shortstack{\textbf{OpenCV}\\\textbf{OpenCL}} & "
          r"\shortstack{\textbf{własne CPU}\\\(\div\) \textbf{GPU}} & \shortstack{\textbf{OpenCV CPU}\\\(\div\) \textbf{GPU}} \\"]
opencv_gpu = table("tab:opencv-gpu",
                   rf"Czas przetwarzania obrazu \({size}\times{size}\) na GPU przez OpenCL wraz z przesłaniem danych [ms]: "
                   r"implementacja własna i biblioteka OpenCV~5.1 (typ UMat), oraz iloraz czasu CPU na wszystkich wątkach i czasu "
                   r"własnej implementacji OpenCL. Mediana median pięciu rund po 20 powtórzeń; \(\pm\) oznacza "
                   r"\(1{,}4826\cdot\mathrm{MAD}\) median rund.", "lrrrr", header, body)

(args.input / "table_libraries.tex").write_text(merged)
(args.input / "tables_appendix.tex").write_text("\n".join([opencv_cpu, opencv_gpu, mps_kernel, mps_total]))
mps_summary.to_csv(args.input / "summary_mps.csv", index=False)
cpu_summary.to_csv(args.input / "summary_opencv.csv", index=False)
print(merged)
