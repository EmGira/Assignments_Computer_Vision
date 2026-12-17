# Preprocessing

## Resizing

All images are resized to (480 W × 320 H) so every image has the same number of pixels: runtimes are comparable and the evaluation is uniform.
BSDS500 images can be landscape (481 W × 321 H) or portrait (321 W × 481 H).

To give every image the same shape (480 W × 320 H):
1. Portrait images are rotated 90° clockwise, so all images become landscape (481 × 321).
2. All images are then resized to 480 × 320. This removes just 1 pixel per side, and
   both sides are divisible by 32, as most CNN backbones require.

The ground truth maps go through the same rotation and resize.

Images use `INTER_AREA` interpolation. 
Label maps use `INTER_NEAREST`, so no made-up label values appear at region borders.


## Ground truth

Each ground truth file is a MATLAB cell array of multiple human annotations. 
We keep all of them, since the evaluation compares against every annotator. 
Each image's ground truth is stored as an array of shape `(n_annotators, H, W)`.


# Segmentation


## pixel features

Images are converted in Lab.
In Lab the straight-line distance between two colors matches how different they look.
K-means and the other methods use straight-line distance, so the clusters follow differences a person would actually notice.



# How to run

python src/main.py validate     # apply methods to all 100 validation images, find best lambda
python src/main.py test          # apply selected methods on the 200 images from the test set
python src/figures.py           # plots + results 
