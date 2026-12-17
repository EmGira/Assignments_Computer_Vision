import argparse
import csv
import glob
import json
import os
import platform
import random
import time

import cv2
import kagglehub
import numpy as np
import scipy
import sklearn
from scipy.io import loadmat

from evaluation import BOUNDARY_TOL_FRAC, evaluate
from segmentation import METHODS, N_FIT, count_regions, segment

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
DATA_DIR = os.path.join(BASE_DIR, "data", "bsds500")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET = "balraj98/berkeley-segmentation-dataset-500-bsds500"

SIZE = (480, 320)
K = 5          # number of clusters
SEED = 1
LAMBDAS = [0.1, 0.25, 0.5, 1.0, 2.0]   
METRICS = ["miou", "ari", "bf"]

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)

def versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "opencv": cv2.__version__,
    }

def load_split(root, split, size=SIZE):
    img_paths = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
    images, gts, names = [], [], []

    for p in img_paths:
       
        
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        name = os.path.splitext(os.path.basename(p))[0]
        gt_cell = loadmat(os.path.join(root, "ground_truth", split, name + ".mat"))["groundTruth"]

        
        segmentations = [gt_cell[0, k]["Segmentation"][0, 0].astype(np.uint16)
                for k in range(gt_cell.shape[1])]


        is_portrait = img.shape[0] > img.shape[1]

        #rotate portraits
        if is_portrait:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            segmentations = [cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE) for s in segmentations]
          

        #resize all
        if size is not None:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            segmentations = [cv2.resize(s, size, interpolation=cv2.INTER_NEAREST) for s in segmentations]

    
        images.append(img)
        gts.append(np.stack(segmentations))   # shape (n_annotators, H, W)
        names.append(name)


    print(f"Loaded {len(images)} {split} images")
    return images, gts, names


def run_config(images, gts, names, method, lam, k, seed):
    """
    Segment and evaluate every image with the given method and lambda. 
    Returns one row per image.
    """

    rows = []
    for img, gt, name in zip(images, gts, names):\

        labels, runtime = segment(img, method, k=k, lam=lam, seed=seed)

        rows.append({
            "method": method,
            "lambda": lam,
            "image": name,
            **evaluate(labels, gt),
            "runtime_s": runtime,
            "clusters": len(np.unique(labels)),
            "regions": count_regions(labels),
        })
    
    return rows


def average_rows(rows):
    """Average the per-image rows of one configuration."""

    out = {"method": rows[0]["method"], "lambda": rows[0]["lambda"], "n_images": len(rows)}

    for key in METRICS + ["runtime_s", "clusters", "regions"]:
        out[key] = float(np.mean([r[key] for r in rows]))

    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate(path, methods, lambdas, k, seed, n_imgs, criterion):
    """
    Grid search of lambda on the validation split.

    For every method, every lambda in the grid is run on the validation images and
    the one with the highest mean `criterion` is selected. 
    
    lambda = 0 (color only) is considered a separate method, not a candidate.
    """
    images, gts, names = load_split(path, "val")


    if n_imgs is not None and n_imgs < len(images):

        idx = np.sort(np.random.default_rng(seed).choice(len(images), n_imgs, replace=False))
        images, gts, names = [images[i] for i in idx], [gts[i] for i in idx], [names[i] for i in idx]
        print(f"Using a random subset of {n_imgs} validation images (seed {seed})")


    os.makedirs(RESULTS_DIR, exist_ok=True)
    per_image, averages, selected = [], [], {}

    for method in methods:

        for lam in [0.0] + list(lambdas):

            t0 = time.perf_counter()

            rows = run_config(images, gts, names, method, lam, k, seed)
            per_image += rows

            avg = average_rows(rows)
            averages.append(avg)

            print(
                f"{method:14s} lambda={lam:<5} mIoU={avg['miou']:.3f}  ARI={avg['ari']:.3f}  "
                f"BF={avg['bf']:.3f}  clusters={avg['clusters']:5.1f}  regions={avg['regions']:7.1f}  "
                f"{avg['runtime_s']:.2f}s/img  ({time.perf_counter() - t0:.0f}s total)", flush=True
                  )

        #select best candidate among those with lambda > 0 (color + position)
        candidates = [avg for avg in averages if avg["method"] == method and avg["lambda"] > 0]


        best = max(candidates, key=lambda c: c[criterion])
        selected[method] = {
            "lambda": best["lambda"], 
            **{f"val_{m}": best[m] for m in METRICS}}


        print(f"  -> selected lambda = {best['lambda']} for {method} (val {criterion} = {best[criterion]:.3f})")


      

    write_csv(os.path.join(RESULTS_DIR, "results_per_image.csv"), per_image)
    write_csv(os.path.join(RESULTS_DIR, "results_avgd_per_lambda.csv"), averages)

    config = {
        "k": k,
        "seed": seed,
        "image_size": list(SIZE),
        "n_fit": {m: N_FIT[m] for m in methods},
        "boundary_tol_frac_of_diagonal": BOUNDARY_TOL_FRAC,
        "lambda_grid": list(lambdas),
        "selection_criterion": f"mean validation {criterion}",
        "validation_images": names,
        "selected": selected,
        "versions": versions(),
    }

    with open(os.path.join(RESULTS_DIR, "selected_params.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved results to {RESULTS_DIR}")


def test(path, methods):
    """
    Final evaluation on the held-out test split.

    Reads the lambdas selected on validation (selected_params.json) and runs every
    method twice on all test images: color only (lambda = 0) and color + position
    (selected lambda). 
    
    k and seed are taken from the same file, so the test run uses
    exactly the settings chosen on validation. 

    """

    config_path = os.path.join(RESULTS_DIR, "selected_params.json")

    if not os.path.exists(config_path):
        raise SystemExit(f"{config_path} not found: run the validate stage first")

    with open(config_path) as f:
        config = json.load(f)

    missing = [m for m in methods if m not in config["selected"]]

    if missing:
        raise SystemExit(f"No selected lambda for {missing}: run validate for these methods first")


    k, seed = config["k"], config["seed"]
    set_seeds(seed)


    images, gts, names = load_split(path, "test")

    per_image, summary = [], []

    for method in methods:

        selected_lambda = config["selected"][method]["lambda"]

        for lam in [0.0, selected_lambda]:

            t0 = time.perf_counter()

            rows = run_config(images, gts, names, method, lam, k, seed)
            per_image += rows

            avg = average_rows(rows)

            # spread over images, to judge whether differences between methods are meaningful
            for key in METRICS:
                avg[f"{key}_std"] = float(np.std([r[key] for r in rows]))
                
            summary.append(avg)

            print(
                f"{method:14s} lambda={lam:<5} mIoU={avg['miou']:.3f}  ARI={avg['ari']:.3f}  "
                f"BF={avg['bf']:.3f}  clusters={avg['clusters']:5.1f}  regions={avg['regions']:7.1f}  "
                f"{avg['runtime_s']:.2f}s/img  ({time.perf_counter() - t0:.0f}s total)", flush=True
                  )

    write_csv(os.path.join(RESULTS_DIR, "test_results_per_image.csv"), per_image)
    write_csv(os.path.join(RESULTS_DIR, "test_results.csv"), summary)

    test_config = {
        "k": k,
        "seed": seed,
        "image_size": list(SIZE),
        "n_fit": {m: N_FIT[m] for m in methods},
        "boundary_tol_frac_of_diagonal": BOUNDARY_TOL_FRAC,
        "lambdas": {m: config["selected"][m]["lambda"] for m in methods},
        "n_test_images": len(names),
        "versions": versions(),
    }

    with open(os.path.join(RESULTS_DIR, "test_config.json"), "w") as f:
        json.dump(test_config, f, indent=2)

        
    print(f"Saved test results to {RESULTS_DIR}")


def main():
    ap = argparse.ArgumentParser(description="BSDS500 clustering segmentation")

    ap.add_argument("stage", choices=["validate", "test"],
                    help="validate: lambda search on the validation split; "
                         "test: final evaluation with the selected lambdas (k and seed are read "
                         "from selected_params.json, --lambdas/--n-imgs/--criterion are ignored)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--lambdas", nargs="+", type=float, default=LAMBDAS)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-imgs", type=int, default=None,
                    help="use a random subset of validation images (default: all 100)")
    ap.add_argument("--criterion", choices=METRICS, default="ari",
                    help="validation metric used to pick lambda")
    
    args = ap.parse_args()


    set_seeds(args.seed)

    path = kagglehub.dataset_download(DATASET, output_dir=DATA_DIR)

    if args.stage == "validate":
        validate(path, args.methods, args.lambdas, args.k, args.seed, args.n_imgs, args.criterion)

    if args.stage == "test":
        test(path, args.methods)

    return 0


if __name__ == "__main__":
    main()
