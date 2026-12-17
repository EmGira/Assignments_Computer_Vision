"""
  table     results/tables/test_results.{md,tex}   test metrics, mean ± std over images
  curves    results/figures/lambda_curves.png      validation metrics vs lambda
  examples  results/figures/test_examples.png      best / median / worst test image
  sweep     results/figures/lambda_sweep.png       one validation image, segmented at several lambdas
"""

import argparse
import csv
import json
import os

import kagglehub
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.segmentation import find_boundaries

from main import DATA_DIR, DATASET, METRICS, RESULTS_DIR, load_split
from segmentation import count_regions, segment

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")

METHOD_ORDER = ["kmeans", "gmm", "agglomerative", "meanshift"]

METHOD_NAMES = {"kmeans": "k-means", "gmm": "GMM", "agglomerative": "Agglomerative (Ward)",
                "meanshift": "Mean shift"}


METHOD_STYLE = {"kmeans": ("#257de0", "o"), "gmm": ("#f47230", "s"),
                "agglomerative": ("#00b894", "^"), "meanshift": ("#f2a600", "D")}

METRIC_NAMES = {"miou": "mIoU", "ari": "ARI", "bf": "Boundary F"}

SWEEP_LAMBDAS = [0.0, 0.25, 1.0, 2.0]   # columns of the lambda sweep figure


# ---------------------------------------------------------------- helpers

def read_csv(path):
    """Rows as dicts; numeric fields converted to float."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key, v in r.items():
            if key not in ("method", "image"):
                r[key] = float(v)
    return rows


def read_json(name):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def methods_in(rows):
    present = {r["method"] for r in rows}
    return [m for m in METHOD_ORDER if m in present]


def render(img, labels):
    """Paint every segment with its mean color and draw the segment borders in black."""
    flat = labels.ravel()
    _, idx = np.unique(flat, return_inverse=True)
    counts = np.bincount(idx)
    means = np.stack([np.bincount(idx, weights=img[..., c].ravel()) / counts for c in range(3)], axis=1)
    out = means[idx].reshape(img.shape).astype(np.uint8)
    out[find_boundaries(labels, mode="inner")] = 0
    return out


def show(ax, picture, title=None, xlabel=None):
    ax.imshow(picture)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)


def subset(images, gts, names, wanted):
    pos = {n: i for i, n in enumerate(names)}
    return [(images[pos[n]], gts[pos[n]], n) for n in wanted]


# ---------------------------------------------------------------- outputs

def results_table():
    """Main results table: test metrics (mean ± std over images), runtime, clusters, regions."""
    rows = read_csv(os.path.join(RESULTS_DIR, "test_results.csv"))
    n = int(rows[0]["n_images"])

    header = ["Method", "Features", "λ", "mIoU", "ARI", "BF", "Runtime (s/img)", "Clusters", "Regions"]
    body = []
    for method in methods_in(rows):
        for r in sorted((r for r in rows if r["method"] == method), key=lambda r: r["lambda"]):
            feats = "color" if r["lambda"] == 0 else "color + position"
            body.append([METHOD_NAMES[method], feats, f"{r['lambda']:g}",
                         *[f"{r[m]:.3f} ± {r[m + '_std']:.3f}" for m in METRICS],
                         f"{r['runtime_s']:.2f}", f"{r['clusters']:.1f}", f"{r['regions']:.0f}"])

    os.makedirs(TABLE_DIR, exist_ok=True)

    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(row) + " |" for row in body]
    md.append(f"\nMean ± standard deviation over {n} test images. Each image score is the mean over its annotators.")
    with open(os.path.join(TABLE_DIR, "test_results.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    def tex(cell):
        return cell.replace("±", r"$\pm$").replace("λ", r"$\lambda$")

    lines = [r"\begin{tabular}{lllcccrrr}", r"\toprule",
             " & ".join(tex(h) for h in header) + r" \\", r"\midrule"]
    for i, row in enumerate(body):
        if i > 0 and row[0] != body[i - 1][0]:
            lines.append(r"\midrule")
        lines.append(" & ".join(tex(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(TABLE_DIR, "test_results.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved {TABLE_DIR}/test_results.md and .tex")


def lambda_curves():
    """Validation metrics and region count against lambda, one line per method."""
    rows = read_csv(os.path.join(RESULTS_DIR, "results_avgd_per_lambda.csv"))
    config = read_json("selected_params.json")
    n = int(rows[0]["n_images"])

    lams = sorted({r["lambda"] for r in rows})
    x = np.arange(len(lams))   # evenly spaced positions: the grid is not linear

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    panels = [(m, METRIC_NAMES[m]) for m in METRICS] + [("regions", "Connected regions (log)")]

    for ax, (key, label) in zip(axes, panels):
        for method in methods_in(rows):
            color, marker = METHOD_STYLE[method]
            pts = {r["lambda"]: r[key] for r in rows if r["method"] == method}
            y = [pts.get(l, np.nan) for l in lams]
            ax.plot(x, y, color=color, marker=marker, markersize=5, linewidth=2,
                    label=METHOD_NAMES[method])
            sel = config["selected"].get(method, {}).get("lambda")
            if sel in lams:
                # hollow ring = lambda selected on validation
                ax.plot(lams.index(sel), pts[sel], marker="o", markersize=13,
                        markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.5)
        ax.set_xticks(x, [f"{l:g}" for l in lams])
        ax.set_xlabel("λ (spatial weight)")
        ax.set_title(label, fontsize=10)
        if key == "regions":
            ax.set_yscale("log")
        ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.04, f"Mean over {n} validation images. λ = 0 is color only. "
             f"Ring = λ selected by mean validation "
             f"{METRIC_NAMES.get(config['selection_criterion'].split()[-1], config['selection_criterion'])}.",
             ha="center", fontsize=9)
    fig.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "lambda_curves.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def test_examples(path):
    """Best, median and worst test image (by ARI averaged over all methods and variants).

    Per image two rows: color only (top) and color + selected lambda (bottom).
    First column: input image (top) and the first annotator's segmentation (bottom).
    """
    per_image = read_csv(os.path.join(RESULTS_DIR, "test_results_per_image.csv"))
    config = read_json("test_config.json")
    k, seed, lams = config["k"], config["seed"], config["lambdas"]
    methods = methods_in(per_image)

    names = sorted({r["image"] for r in per_image})
    mean_ari = {n: np.mean([r["ari"] for r in per_image if r["image"] == n]) for n in names}
    ranked = sorted(names, key=mean_ari.get, reverse=True)
    picks = [("best", ranked[0]), ("median", ranked[len(ranked) // 2]), ("worst", ranked[-1])]

    score = {(r["image"], r["method"], r["lambda"]): r["ari"] for r in per_image}

    images, gts, all_names = load_split(path, "test")
    chosen = subset(images, gts, all_names, [n for _, n in picks])

    cols = 1 + len(methods)
    fig, axes = plt.subplots(2 * len(picks), cols, figsize=(2.6 * cols, 1.85 * 2 * len(picks)))

    for i, ((tag, name), (img, gt, _)) in enumerate(zip(picks, chosen)):
        top, bottom = axes[2 * i], axes[2 * i + 1]
        show(top[0], img, xlabel=f"{name} ({tag}, mean ARI {mean_ari[name]:.2f})")
        show(bottom[0], render(img, gt[0]), xlabel=f"annotator 1 of {len(gt)}")
        top[0].set_ylabel("color only", fontsize=9)
        bottom[0].set_ylabel("color + position", fontsize=9)

        for j, method in enumerate(methods, start=1):
            for row, lam in ((top, 0.0), (bottom, lams[method])):
                labels, _ = segment(img, method, k=k, lam=lam, seed=seed)
                show(row[j], render(img, labels),
                     title=METHOD_NAMES[method] if (i == 0 and row is top) else None,
                     xlabel=f"λ={lam:g}  ARI {score[(name, method, lam)]:.2f}")

    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "test_examples.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def lambda_sweep(path, image=None):
    """One validation image segmented by every method at several lambdas.

    Default image: the validation image with the median ARI, averaged over all runs.
    """
    per_image = read_csv(os.path.join(RESULTS_DIR, "results_per_image.csv"))
    config = read_json("selected_params.json")
    k, seed = config["k"], config["seed"]
    methods = methods_in(per_image)

    if image is None:
        names = sorted({r["image"] for r in per_image})
        mean_ari = {n: np.mean([r["ari"] for r in per_image if r["image"] == n]) for n in names}
        ranked = sorted(names, key=mean_ari.get)
        image = ranked[len(ranked) // 2]

    images, gts, all_names = load_split(path, "val")
    if image not in all_names:
        raise SystemExit(f"Validation image {image} not found")
    img, gt, _ = subset(images, gts, all_names, [image])[0]

    cols = 1 + len(SWEEP_LAMBDAS)
    fig, axes = plt.subplots(len(methods), cols, figsize=(2.6 * cols, 1.9 * len(methods)))
    axes = np.atleast_2d(axes)

    for i, method in enumerate(methods):
        if i == 0:
            show(axes[i, 0], img, title=f"input ({image})")
        elif i == 1:
            show(axes[i, 0], render(img, gt[0]), title="annotator 1")
        else:
            axes[i, 0].axis("off")
        for j, lam in enumerate(SWEEP_LAMBDAS, start=1):
            labels, _ = segment(img, method, k=k, lam=lam, seed=seed)
            show(axes[i, j], render(img, labels),
                 title=f"λ = {lam:g}" if i == 0 else None,
                 xlabel=f"{count_regions(labels)} regions")
        axes[i, 1].set_ylabel(METHOD_NAMES[method], fontsize=9)

    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "lambda_sweep.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


OUTPUTS = ["table", "curves", "examples", "sweep"]


def main():
    ap = argparse.ArgumentParser(description="Generate report figures and tables from saved results")
    ap.add_argument("outputs", nargs="*", choices=OUTPUTS, help="what to generate (default: all)")
    ap.add_argument("--sweep-image", default=None,
                    help="validation image id for the lambda sweep (default: median ARI)")
    args = ap.parse_args()
    args.outputs = args.outputs or OUTPUTS

    needs_data = {"examples", "sweep"} & set(args.outputs)
    path = kagglehub.dataset_download(DATASET, output_dir=DATA_DIR) if needs_data else None

    if "table" in args.outputs:
        results_table()
    if "curves" in args.outputs:
        lambda_curves()
    if "examples" in args.outputs:
        test_examples(path)
    if "sweep" in args.outputs:
        lambda_sweep(path, args.sweep_image)


if __name__ == "__main__":
    main()
