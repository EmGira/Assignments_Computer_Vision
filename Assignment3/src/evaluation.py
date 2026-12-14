"""
Every metric is computed against each annotator separately and then averaged
over the annotators of that image. Image-level scores are then averaged over images.
"""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

# Boundary tolerance as a fraction of the image diagonal (the BSDS benchmark's
# default maxDist). For 480x320 images: 0.0075 * 577 = 4.3 pixels.
BOUNDARY_TOL_FRAC = 0.0075


def _relabel(labels):
    """
    find unique labels and map them to 0..n-1.
    """

    unique, indices = np.unique(labels.ravel(), return_inverse=True)
    return indices, len(unique)


def iou_matrix(pred, gt):
    """IoU between every predicted segment (rows) and every reference segment (columns)."""

    pred, n_pred = _relabel(pred)
    gt, n_gt = _relabel(gt)

    inter = np.bincount(pred * n_gt + gt, minlength=n_pred * n_gt).reshape(n_pred, n_gt)

    area_p = inter.sum(axis=1, keepdims=True)
    area_g = inter.sum(axis=0, keepdims=True)
    
    return inter / (area_p + area_g - inter)


def miou(pred, gt):
    """
    Mean IoU with one-to-one Hungarian matching.

    Predicted and reference segments are paired one-to-one so that the total IoU
    is as large as possible (scipy linear_sum_assignment). 
    Segments left without a partner (when the two maps have a different number of segments) count as
    IoU 0, so the sum of matched IoUs is divided by max(n_pred, n_gt).

    """

    iou = iou_matrix(pred, gt)
    rows, cols = linear_sum_assignment(iou, maximize=True)

    return iou[rows, cols].sum() / max(iou.shape)


def ari(pred, gt):
    """Adjusted Rand Index over all pixels"""

    return adjusted_rand_score(gt.ravel(), pred.ravel())



def boundaries(labels):
    """
    marks a pixel as boundary wherever its label differs 
    from the pixel to its right or the pixel below it.
    """

    b = np.zeros(labels.shape, dtype=bool)
    b[:, :-1] = b[:, :-1] | labels[:, :-1] != labels[:, 1:]
    b[:-1, :] = b[:-1, :] | labels[:-1, :] != labels[1:, :]

    return b


def _dist_to(b):
    """Euclidean distance from every pixel to the nearest True pixel of b."""

    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def boundary_f(pred, gt, tol):
    """Boundary F-score with a distance tolerance of tol pixels.

    precision = share of predicted boundary pixels within tol of a reference boundary

    recall    = share of reference boundary pixels within tol of a predicted boundary

    F = 2PR / (P + R)

    Matching is by distance transform, so several boundary pixels may match the
    same partner (more lenient than the one-to-one matching of the BSDS benchmark code).

    """

    bp, bg = boundaries(pred), boundaries(gt)
    
    if not bp.any() and not bg.any():
        return 1.0
    
    if not bp.any() or not bg.any():
        return 0.0
    
    precision = np.mean(_dist_to(bg)[bp] <= tol)
    recall = np.mean(_dist_to(bp)[bg] <= tol)

    if precision + recall == 0:
        return 0.0
    
    return 2 * precision * recall / (precision + recall)


def evaluate(pred, gt_stack):
    """
    prediction (H, W) scored against all annotations (n_annotators, H, W).
    Returns a dict of metrics, each averaged over all the annotators.
    """

    h, w = pred.shape

    tolerance = BOUNDARY_TOL_FRAC * np.hypot(h, w)

    scores = {"miou": [], "ari": [], "bf": []}

    for gt in gt_stack:
        scores["miou"].append(miou(pred, gt))
        scores["ari"].append(ari(pred, gt))
        scores["bf"].append(boundary_f(pred, gt, tolerance))

    return {method: float(np.mean(values)) for method, values in scores.items()}
