# Inductive Bias and Representations on CIFAR10

This repository studies how a model's built in assumptions and the representation it learns affect generalisation on CIFAR10. Models in each comparison have the same number of parameters and the same training budget, so differences in results can be traced to one cause.

The experiments cover:
- why MLPs do poorly, and whether they learn real patterns before memorising noisy labels
- where a CNN's advantage over an MLP comes from
- whether better reconstruction gives a more useful autoencoder representation
- what SVMs and clustering find in a fixed learned representation

## Structure

```
main.py                     runs everything in order
data.py                     data loading and the seeded 45k/5k split
mlp_experiments.py          MLP comparison and memorisation
cnn_vs_mlp.py               CNN vs MLP on clean, shuffled and grayscale images
autoencoders.py             autoencoders, denoising and linear probes
svm_kmeans_clustering.py    SVM sweep, difficult pairs and clustering
split.npz                   saved train/validation indices
results/                    figures, result files and saved models
logs/                       training logs
```

## Setup

```bash
conda create -n ml3 python=3.11 -y
conda activate ml3
pip install -r requirements.txt
```

CIFAR10 downloads into `data/` on the first run. A GPU is recommended.

## Reproduce

```bash
python main.py
```

This runs all scripts in order. To run them one by one, keep this order, since the autoencoder script uses the CNN saved by `cnn_vs_mlp.py`:

```bash
python data.py
python mlp_experiments.py
python cnn_vs_mlp.py
python autoencoders.py
python svm_kmeans_clustering.py
```

## Findings

### MLPs lack a spatial bias, not regularisation
Regularising an MLP removes most of its overfitting but does not improve test accuracy. Giving it locality and weight sharing, by applying a shared MLP to small image patches, improves accuracy clearly at the same parameter count. The MLP is held back by ignoring where pixels are, not by overfitting.

![MLP curves](results/q1a_curves.png)

### MLPs learn before they memorise
When part of the training labels are wrong, the network first learns patterns that generalise, and validation accuracy peaks early. Only later does it start memorising the wrong labels, and that memorisation then lowers validation accuracy.

![Memorisation](results/q1b_memorisation.png)

### CNNs rely on local structure, mostly shape
Shuffling pixel positions keeps every pixel value but breaks neighbourhoods. The MLP is unaffected, while the CNN loses its whole advantage. Removing colour barely affects the CNN, so what it uses is mainly shape and edges.

| Test accuracy (%) | Clean | Shuffled pixels | Grayscale |
|---|---|---|---|
| MLP | 52.1 | 51.5 | 42.1 |
| CNN | 75.3 | 45.6 | 73.0 |

### Better reconstruction does not mean better features
Larger bottlenecks give sharper reconstructions, but the denoising autoencoder, which reconstructs worse, holds the most class information. Denoising also recovers part, but not all, of what a classifier loses on noisy images.

| Representation | Test MSE | Linear probe acc. (%) |
|---|---|---|
| AE-16 | 0.0655 | 33.9 |
| AE-128 | 0.0188 | 40.2 |
| AE-1024 | **0.0060** | 52.4 |
| Denoising AE-1024 | 0.0152 | **56.5** |

| Input to the CNN | Test accuracy (%) |
|---|---|
| Clean images | 75.3 |
| Noisy images | 29.5 |
| Clean AE reconstruction | 50.9 |
| Denoising AE reconstruction | 53.5 |

### SVMs find class information that clustering misses
On the denoising autoencoder codes, an RBF SVM works best. Small values of C underfit and large values overfit. The hardest class pairs lie close together in feature space, and most mistakes between them are borderline cases near the boundary.

![SVM sweep](results/q4a_sweep.png)

Clustering the same codes finds little class structure. Clusters follow appearance, such as background and colour, rather than class.