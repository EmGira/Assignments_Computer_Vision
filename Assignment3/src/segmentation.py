"""
Unsupervised pixel-clustering segmentation (color-only and color + position).

Every method follows the same steps:
  1. turn each pixel into a feature vector (pixel_features),
  2. fit the clustering model on a random sample of n_fit pixels,
  3. assign every pixel of the image to one of the k clusters,
  4. use the cluster ID as the pixel's segment label.
A segment may therefore consist of several disconnected pieces with similar features.
"""

import time

import cv2
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, MeanShift, estimate_bandwidth
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier



def pixel_features(img, lam=0.0):
    """Turn an (H, W, 3) uint8 RGB image into an (H*W, d) float32 feature matrix.

    Color: CIELAB divided by 100, so L is in [0, 1] and a, b are roughly in
    [-1, 1]. Euclidean distance in Lab roughly matches perceived color difference.

    Position: (x, y) divided by max(H, W), so the long side spans [0, 1] and
    the aspect ratio is kept (a horizontal step costs the same as a vertical step).

    lam (lambda) is the spatial weight:
      lam == 0 -> color only, d = 3
      lam > 0  -> [L, a, b, lam*x, lam*y], d = 5

    With these scales, crossing the whole image is as costly as a color
    difference of lam * 100 Lab units. Small lam: segments follow color, may be
    scattered. Large lam: segments become compact blobs that ignore color edges.
    """

    #normalized
    img = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    h, w = img.shape[:2]
    color = img.reshape(-1, 3) / 100.0 #turn (320, 480, 3) grid into a (153600, 3) table and normalizes

    if lam == 0:
        return color.astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w] #makes two (320, 480) arrays (rows and columns ids)
    pos = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32) / max(h, w)  #normalized so vertical and horizontal steps count the same
    
    return np.hstack([color, lam * pos]).astype(np.float32)


def _sample(X, n_fit, seed):
    """Random subset of rows used to fit the model (all rows if n_fit is None)."""
    if n_fit is None or n_fit >= len(X):
        return X
    idx = np.random.default_rng(seed).choice(len(X), size=n_fit, replace=False)
    return X[idx]



def cluster_kmeans(X, k, seed, n_fit):

    km = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,          # best of 10 runs by inertia
        max_iter=300,
        tol=1e-4,           # stop when centroids move less than this
        random_state=seed,
    )
    km.fit(_sample(X, n_fit, seed))
    return km.predict(X)    # nearest centroid


def cluster_meanshift(X, k, seed, n_fit, quantile=0.1):
    """Mean shift (extra method, NOT forced to k: the k argument is ignored).

    Every point climbs to the nearest density peak (mode); one cluster per mode.
    The number of clusters is decided by the bandwidth h: larger h -> smoother
    density -> fewer modes. h is set per image by sklearn's estimate_bandwidth
    (the `quantile` of pairwise distances), so it adapts to each image.
    Every pixel is then assigned to its nearest mode.
    """
    Xs = _sample(X, n_fit, seed)
    h = estimate_bandwidth(Xs, quantile=quantile, n_samples=2000, random_state=seed)
    ms = MeanShift(bandwidth=h, bin_seeding=True, n_jobs=-1).fit(Xs)
    return ms.predict(X)    # nearest mode


def cluster_gmm(X, k, seed, n_fit):
    """Gaussian mixture: clusters with their own full covariance (stretched ellipsoids)."""
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        init_params="kmeans",
        n_init=3,           # best of 3 EM runs by log-likelihood
        max_iter=200,
        tol=1e-3,           # stop when the log-likelihood gain is below this
        reg_covar=1e-6,
        random_state=seed,
    )
    gmm.fit(_sample(X, n_fit, seed))
    return gmm.predict(X)   # component with the highest posterior


def cluster_agglomerative(X, k, seed, n_fit):
    """Ward agglomerative: bottom-up merging, minimal within-cluster variance increase.

    Ward needs O(n^2) memory, so it runs on the sample only. Every other pixel
    gets the label of its nearest sampled pixel (1-nearest neighbor).
    """
    Xs = _sample(X, n_fit, seed)
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xs)
    knn = KNeighborsClassifier(n_neighbors=1).fit(Xs, agg.labels_)
    return knn.predict(X)


METHODS = {
    # principal comparison: all produce exactly k clusters
    "kmeans": cluster_kmeans,
    "gmm": cluster_gmm,
    "agglomerative": cluster_agglomerative,
    # extra: picks its own number of clusters
    "meanshift": cluster_meanshift,
}


# Pixels sampled to fit each model (None = all pixels).
N_FIT = {"kmeans": 10000, "gmm": 10000, "agglomerative": 10000, "meanshift": 10000}


def segment(img, method, k, lam=0.0, seed=1, n_fit=None):
    """Segment one image. Returns (labels (H, W) int, runtime in seconds)."""
    if n_fit is None:
        n_fit = N_FIT[method]
    t0 = time.perf_counter()
    X = pixel_features(img, lam)
    labels = METHODS[method](X, k, seed, n_fit)
    runtime = time.perf_counter() - t0
    return labels.reshape(img.shape[:2]).astype(np.int32), runtime


def count_regions(labels):

    total = 0

    for c in np.unique(labels):

        n, _ = cv2.connectedComponents((labels == c).astype(np.uint8), connectivity=8)

        total += n - 1  # component 0 is the background
        
    return total
