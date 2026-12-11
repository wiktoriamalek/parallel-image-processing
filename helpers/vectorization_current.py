import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

project = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Gain from loop vectorization: the same code built with and without vectorization.")
parser.add_argument("command", choices=["merge", "summary"])
parser.add_argument("--vectorized", nargs="*", default=[], help="per-round CSV files from the build with vectorization")
parser.add_argument("--no-vectorization", nargs="*", default=[], help="per-round CSV files from the build without vectorization")
parser.add_argument("--data", type=Path, default=project / "results/cpu_vectorization_current.csv")
args = parser.parse_args()

if args.command == "merge":
    if len(args.vectorized) != len(args.no_vectorization) or not args.vectorized:
        raise SystemExit("Give the same number of per-round files for both builds")
    writer = None
    with open(args.data, "w", newline="") as output:
        for build, files in (("vectorized", args.vectorized), ("no_vectorization", args.no_vectorization)):
            for round_number, name in enumerate(files, start=1):
                with open(name, newline="") as source:
                    for row in csv.DictReader(source):
                        row["round"] = str(round_number)
                        if writer is None:
                            writer = csv.DictWriter(output, fieldnames=["build"] + list(row.keys()))
                            writer.writeheader()
                        writer.writerow({"build": build, **row})
    print(f"saved {args.data}")
    raise SystemExit(0)

times = defaultdict(list)
different = 0
with open(args.data, newline="") as source:
    for row in csv.DictReader(source):
        times[(row["build"], row["algorithm"], int(row["width"]), row["mode"])].append(float(row["total_us"]))
        different += int(row["different_pixels"])


def median(key):
    return statistics.median(times[key])


def all_threads(build, algorithm, width):
    return min(median((build, algorithm, width, mode)) for mode in ("cpu_nt", "cpu_dynamic"))


print(f"different pixels in all runs: {different}")
print(f"{'algorithm':16s}{'size':>6s}{'1 thread':>12s}{'11 threads':>12s}")
for algorithm in sorted({key[1] for key in times}):
    for width in sorted({key[2] for key in times if key[1] == algorithm}):
        single = median(("no_vectorization", algorithm, width, "cpu_1t")) / median(("vectorized", algorithm, width, "cpu_1t"))
        multi = all_threads("no_vectorization", algorithm, width) / all_threads("vectorized", algorithm, width)
        print(f"{algorithm:16s}{width:6d}{single:11.2f}x{multi:11.2f}x")
