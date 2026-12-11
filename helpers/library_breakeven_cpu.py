import argparse
import csv
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

project = Path(__file__).resolve().parents[1]
REPLICATE = cv2.BORDER_REPLICATE
SHARPEN = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
SQUARE_3 = np.ones((3, 3), np.uint8)
SQUARE_9 = np.ones((9, 9), np.uint8)
OPERATIONS = {
    "threshold": (1, lambda src, dst: cv2.threshold(src, 127, 255, cv2.THRESH_BINARY, dst=dst)),
    "sharpen": (1, lambda src, dst: cv2.filter2D(src, -1, SHARPEN, dst=dst, borderType=REPLICATE)),
    "box_3": (1, lambda src, dst: cv2.blur(src, (3, 3), dst=dst, borderType=REPLICATE)),
    "median_3": (1, lambda src, dst: cv2.medianBlur(src, 3, dst=dst)),
    "median_5": (1, lambda src, dst: cv2.medianBlur(src, 5, dst=dst)),
    "median_7": (1, lambda src, dst: cv2.medianBlur(src, 7, dst=dst)),
    "gaussian_s2": (1, lambda src, dst: cv2.GaussianBlur(src, (0, 0), 2.0, dst=dst, borderType=REPLICATE)),
    "dilate_3": (1, lambda src, dst: cv2.dilate(src, SQUARE_3, dst=dst, borderType=REPLICATE)),
    "erode_3": (1, lambda src, dst: cv2.erode(src, SQUARE_3, dst=dst, borderType=REPLICATE)),
    "dilate_9": (1, lambda src, dst: cv2.dilate(src, SQUARE_9, dst=dst, borderType=REPLICATE)),
    "laplacian": (1, lambda src, dst: cv2.Laplacian(src, -1, dst=dst, ksize=1, borderType=REPLICATE)),
    "resize_bilinear": (2, lambda src, dst: cv2.resize(src, (2 * src.shape[1], 2 * src.shape[0]), dst=dst, interpolation=cv2.INTER_LINEAR)),
}


def load_gray(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR).astype(np.uint32)
    gray = (bgr[:, :, 2] * 77 + bgr[:, :, 1] * 150 + bgr[:, :, 0] * 29) >> 8
    return np.ascontiguousarray(gray.astype(np.uint8))


def measure(call, repeats):
    for _ in range(5):
        call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        samples.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description="OpenCV CPU times for the library break-even test.")
    parser.add_argument("--sizes", default="256,512,1024,2048,4096,8192")
    parser.add_argument("--modes", default="cpu")
    parser.add_argument("--algorithms", default="all")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--images", type=Path, default=project / "images/cms_resolution_change")
    parser.add_argument("--output", type=Path, default=project / "results/library_validation/cpu.csv")
    parser.add_argument("--save-outputs", type=Path)
    arguments = parser.parse_args()

    names = list(OPERATIONS) if arguments.algorithms == "all" else arguments.algorithms.split(",")
    shift = (arguments.round - 1) % len(names)
    names = names[shift:] + names[:shift]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not arguments.output.exists()
    with open(arguments.output, "a", newline="") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["image", "width", "height", "algorithm", "mode", "round", "repeats", "threads", "total_us", "opencv"])
        for size in arguments.sizes.split(","):
            path = arguments.images / f"cms_{size}.png"
            image = load_gray(path)
            height, width = image.shape
            for name in names:
                scale, operation = OPERATIONS[name]
                output = np.empty((height * scale, width * scale), np.uint8)
                for mode in arguments.modes.split(","):
                    cv2.setNumThreads(1 if mode == "cpu1" else -1)
                    total = measure(lambda: operation(image, output), arguments.repeats)
                    writer.writerow([os.path.relpath(path, project), width, height, name, mode, arguments.round, arguments.repeats,
                                     cv2.getNumThreads(), f"{total:.3f}", cv2.__version__])
                    file.flush()
                    print(f"{name:18}{mode:6}{width:6}{total:12.1f} us")
                if arguments.save_outputs:
                    arguments.save_outputs.mkdir(parents=True, exist_ok=True)
                    cv2.setNumThreads(-1)
                    operation(image, output)
                    cv2.imwrite(str(arguments.save_outputs / f"{name}_{size}.png"), output)
    cv2.setNumThreads(-1)


if __name__ == "__main__":
    main()
