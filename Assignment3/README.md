# Assignment 3 – Image Segmentation with Unsupervised Clustering

Pixel-clustering segmentation of BSDS500 images with four methods (k-means, Gaussian
mixture, Ward agglomerative, mean shift), each run on **color only** and on
**color + position** (spatial weight λ). Results are evaluated with mIoU, ARI and
Boundary F-score against all human annotations.

## Environment

| | Version |
|---|---|
| Python | 3.12.3 |
| NumPy | 2.5.5 |
| scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| OpenCV | 5.1.0 |
| scikit-image | 0.26.0 |
| Matplotlib | 3.11.2 |
| kagglehub | 1.0.3 |

Setup:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Dataset

[BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)
(Arbeláez et al., 2011), released by the Berkeley Computer Vision Group for research use.
It is downloaded automatically from the Kaggle mirror
`balraj98/berkeley-segmentation-dataset-500-bsds500` into `data/bsds500` on the first run.

- Official splits, unchanged: 200 train, 100 validation, 200 test.
  Train is not used (nothing is trained), validation only selects λ, test is only used for the final evaluation.
- Every image has 4–9 human annotations; all of them are used.
- Preprocessing: portrait images are rotated 90° clockwise, then all images are resized to
  480×320 (W×H) with `INTER_AREA`; annotations get the same rotation and are resized with `INTER_NEAREST`.

## Reproduce the experiments

Run from the `Assignment3/` folder:

```bash
python src/main.py validate   # λ grid search on the 100 validation images  -> selected_params.json
python src/main.py test       # all methods on the 200 test images, λ = 0 and selected λ
python src/figures.py         # results table and figures
```

Useful options: `--methods kmeans gmm` (subset of methods), `--k 5`, `--seed 1`,
`--lambdas 0.1 0.25 0.5 1 2`, `--criterion ari`.  

The test stage reads k, seed and the
selected λ from `results/selected_params.json`, so it always uses the validation choices.

## Settings and seeds

| Setting | Value |
|---|---|
| seed | 1 (`random`, `np.random`, sklearn `random_state`, pixel sampling) |
| clusters k | 5 (mean shift chooses its own number) |
| λ grid (validation) | 0.1, 0.25, 0.5, 1, 2 (λ = 0 is the color-only baseline) |
| λ selection criterion | mean validation ARI |
| pixels used to fit each model | 10,000 random pixels per image |
| boundary tolerance | 0.0075 × image diagonal (4.3 px) |

All other method parameters are in `src/segmentation.py`.
Remaining variation: runtimes depend on the machine.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `selected_params.json` | selected λ per method, k, seed, validation images, package versions |
| `results_avgd_per_lambda.csv`, `results_per_image.csv` | validation scores for every λ |
| `test_config.json` | settings used for the test run |
| `test_results.csv`, `test_results_per_image.csv` | test scores (mean, std, runtime, clusters, regions) |
| `tables/test_results.{md,tex}` | results table of the report |
| `figures/` | λ curves, λ sweep and test examples |

## Code

| File | Contents |
|---|---|
| `src/main.py` | data loading, preprocessing, validation and test stages |
| `src/segmentation.py` | features and clustering methods |
| `src/evaluation.py` | mIoU, ARI, Boundary F |
| `src/figures.py` | figures and tables |
