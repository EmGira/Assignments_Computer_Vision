| Method | Features | λ | mIoU | ARI | BF | Runtime (s/img) | Clusters | Regions |
|---|---|---|---|---|---|---|---|---|
| k-means | color | 0 | 0.118 ± 0.066 | 0.296 ± 0.173 | 0.432 ± 0.130 | 0.02 | 5.0 | 1777 |
| k-means | color + position | 1 | 0.125 ± 0.064 | 0.306 ± 0.114 | 0.442 ± 0.136 | 0.03 | 5.0 | 318 |
| GMM | color | 0 | 0.131 ± 0.074 | 0.332 ± 0.161 | 0.463 ± 0.132 | 0.21 | 5.0 | 1322 |
| GMM | color + position | 2 | 0.143 ± 0.075 | 0.360 ± 0.140 | 0.483 ± 0.126 | 0.28 | 5.0 | 541 |
| Agglomerative (Ward) | color | 0 | 0.119 ± 0.069 | 0.295 ± 0.175 | 0.436 ± 0.133 | 1.33 | 5.0 | 1858 |
| Agglomerative (Ward) | color + position | 1 | 0.131 ± 0.071 | 0.319 ± 0.127 | 0.476 ± 0.125 | 1.35 | 5.0 | 375 |
| Mean shift | color | 0 | 0.119 ± 0.068 | 0.338 ± 0.197 | 0.460 ± 0.126 | 0.42 | 8.6 | 1532 |
| Mean shift | color + position | 0.1 | 0.123 ± 0.071 | 0.334 ± 0.203 | 0.456 ± 0.138 | 0.56 | 7.3 | 1278 |

Mean ± standard deviation over 200 test images. Each image score is the mean over its annotators.
