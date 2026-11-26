from data import train_set, train_loader, val_loader, test_loader, device, SEED, set_seed

import os
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autoencoders import ConvAE, train_ae, get_features
from sklearn.metrics import confusion_matrix
from data import test_dataset


from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix


def load_dae(device, path="results/q3b_DAE-1024.pt"):
    if os.path.exists(path):
        dae = ConvAE(1024)
        dae.load_state_dict(torch.load(path, map_location=device))
    else:
        set_seed(SEED)
        dae = ConvAE(1024)                     # same setup as Q3b
        train_ae(dae, train_loader, val_loader, lr=1e-3, num_epochs=30, device=device, noise_sigma=0.4)
        torch.save(dae.state_dict(), path)
    return dae

def svm_sweep(Xtr, ytr, Xva, yva, kernels, Cs):
    rows, best = [], None
    for kernel in kernels:
        for C in Cs:
            start = time.time()
            clf = SVC(kernel=kernel, C=C, degree=3, gamma="scale", cache_size=2000)
            clf.fit(Xtr, ytr)

            row = {"kernel": kernel, "C": C,
                   "train_acc": clf.score(Xtr, ytr),
                   "val_acc": clf.score(Xva, yva),
                   "sv_fraction": clf.n_support_.sum() / len(Xtr),
                   "time_s": round(time.time() - start, 1)}
            rows.append(row)
            print(row)

            if best is None or row["val_acc"] > best["val_acc"]:     # select on validation only
                best = {**row, "model": clf}
    return rows, best

def plot_sweep(rows, kernels, path):
    fig, ax = plt.subplots(1, len(kernels), figsize=(5 * len(kernels), 4))
    for i, kernel in enumerate(kernels):
        r = [x for x in rows if x["kernel"] == kernel]
        Cs = [x["C"] for x in r]
        ax[i].plot(Cs, [x["val_acc"] for x in r], "o-", label="val acc")
        ax[i].plot(Cs, [x["train_acc"] for x in r], "o--", label="train acc")
        ax[i].set_xscale("log"); ax[i].set_xlabel("C"); ax[i].set_ylabel("accuracy")
        ax[i].set_title(kernel)

        ax2 = ax[i].twinx()                                        # second y-axis for SV fraction
        ax2.plot(Cs, [x["sv_fraction"] for x in r], "s:", color="gray", label="SV fraction")
        ax2.set_ylabel("support vector fraction")

        lines = ax[i].get_lines() + ax2.get_lines()
        ax[i].legend(lines, [l.get_label() for l in lines], fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    
def hardest_pairs(y_true, y_pred, k=3):
    cm = confusion_matrix(y_true, y_pred)
    sym = cm + cm.T                          # confusions in both directions
    np.fill_diagonal(sym, 0)
    pairs = []
    for _ in range(k):
        a, b = np.unravel_index(sym.argmax(), sym.shape)
        pairs.append((int(min(a, b)), int(max(a, b)), int(sym[a, b])))
        sym[a, b] = sym[b, a] = 0
    return pairs, cm

def analyse_pair(a, b, Xtr_s, ytr, Xte_s, yte, y_pred, kernel, C, centroids, n_show=6):
    tr_pos = np.where((ytr == a) | (ytr == b))[0]
    te_pos = np.where((yte == a) | (yte == b))[0]

    clf = SVC(kernel=kernel, C=C, degree=3, gamma="scale")     # same settings as the selected SVM
    clf.fit(Xtr_s[tr_pos], ytr[tr_pos])                          # score > 0 means class b

    # training support vectors closest to the boundary
    sv_pos = tr_pos[clf.support_]
    sv_scores = clf.decision_function(Xtr_s[sv_pos])
    sv_show = np.argsort(np.abs(sv_scores))[:n_show]

    # test images closest to the boundary
    te_scores = clf.decision_function(Xte_s[te_pos])
    te_show = np.argsort(np.abs(te_scores))[:n_show]

    # the selected SVM's errors between a and b, and where they sit relative to the margin
    err = ((yte[te_pos] == a) & (y_pred[te_pos] == b)) | ((yte[te_pos] == b) & (y_pred[te_pos] == a))
    all_dists = [np.linalg.norm(centroids[i] - centroids[j]) for i in range(10) for j in range(i + 1, 10)]

    stats = {
        "pair": [test_dataset.classes[a], test_dataset.classes[b]],
        "test_errors_between_pair": int(err.sum()),
        "n_support_vectors": int(len(sv_pos)),
        "sv_fraction_of_pair_train": float(len(sv_pos) / len(tr_pos)),
        "errors_inside_margin_frac": float((np.abs(te_scores[err]) < 1).mean()) if err.any() else None,
        "mean_abs_score_errors": float(np.abs(te_scores[err]).mean()) if err.any() else None,
        "mean_abs_score_correct": float(np.abs(te_scores[~err]).mean()),
        "centroid_distance": float(np.linalg.norm(centroids[a] - centroids[b])),
        "mean_centroid_distance_all_pairs": float(np.mean(all_dists)),
    }
    shown = {"sv_idx": sv_pos[sv_show], "sv_scores": sv_scores[sv_show],
             "te_idx": te_pos[te_show], "te_scores": te_scores[te_show],
             "te_pred": y_pred[te_pos[te_show]]}
    return stats, shown

def plot_pair(a, b, shown, sub_idx, path):
    cls = test_dataset.classes
    n = len(shown["sv_idx"])
    fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 4.4))
    for i in range(n):
        x, y = train_set[sub_idx[shown["sv_idx"][i]]]           # map subset position -> train_set index
        ax[0, i].imshow((x * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))
        ax[0, i].set_title(f"SV {cls[y]}\nscore {shown['sv_scores'][i]:+.2f}", fontsize=7)

        x, y = test_dataset[shown["te_idx"][i]]
        p = shown["te_pred"][i]
        ax[1, i].imshow((x * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))
        ax[1, i].set_title(f"test {cls[y]} -> {cls[p]}\nscore {shown['te_scores'][i]:+.2f}",
                           fontsize=7, color="green" if p == y else "red")
        ax[0, i].axis("off"); ax[1, i].axis("off")
    fig.suptitle(f"{cls[a]} (score<0) vs {cls[b]} (score>0): top = training SVs, bottom = nearest test images",
                 fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def class_centroids(X, y):
    return np.stack([X[y == c].mean(axis=0) for c in range(10)])

def make_clusterer(method, k):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=SEED)
    return GaussianMixture(n_components=k, covariance_type="diag", max_iter=200, random_state=SEED)

def cluster_selection(Xtr, Xva, yva, methods, ks):
    rows, best = [], None
    for method in methods:
        for k in ks:
            model = make_clusterer(method, k).fit(Xtr)            # fit WITHOUT labels
            val_clusters = model.predict(Xva)
            row = {"method": method, "k": k,
                   "val_nmi": normalized_mutual_info_score(yva, val_clusters),
                   "val_ari": adjusted_rand_score(yva, val_clusters),
                   "val_silhouette": float(silhouette_score(Xva, val_clusters))}
            rows.append(row)
            print(row)
            if best is None or row["val_nmi"] > best["val_nmi"]:
                best = {**row, "model": model}
    return rows, best

def compare_svm_clustering(cm_svm, cont):
    cls = test_dataset.classes
    per_class = {}
    for c in range(10):
        per_class[cls[c]] = {
            "svm_recall": float(cm_svm[c, c] / cm_svm[c].sum()),
            "cluster_concentration": float(cont[c].max() / cont[c].sum()),   # share in its main cluster
            "main_cluster": int(cont[c].argmax()),
        }

    dist = cont / cont.sum(axis=1, keepdims=True)              # each class's spread over clusters
    pairs = []
    for a in range(10):
        for b in range(a + 1, 10):
            pairs.append({
                "pair": [cls[a], cls[b]],
                "svm_confusion_rate": float((cm_svm[a, b] + cm_svm[b, a]) / (cm_svm[a].sum() + cm_svm[b].sum())),
                "cluster_overlap": float(np.minimum(dist[a], dist[b]).sum()),   # 0 = separate, 1 = same clusters
            })
    return per_class, pairs



if __name__ == "__main__":

    print("\n--------------------------- Q4a ------------------------------\n")
    KERNELS = ["linear", "poly", "rbf"]
    CS = [0.01, 0.1, 1, 10, 100]
    N_SUBSET = 10000

    # fixed representation: frozen DAE-1024 encoder from Q3b
    dae = load_dae(device)
    train_eval_loader = DataLoader(train_set, batch_size=256, shuffle=False)   # fixed order
    Xtr_all, ytr_all = get_features(dae, train_eval_loader, device)
    Xva, yva = get_features(dae, val_loader, device)
    Xte, yte = get_features(dae, test_loader, device)

    # fixed stratified subset, chosen BEFORE model selection, used for every SVM
    sub_idx, _ = train_test_split(np.arange(len(ytr_all)), train_size=N_SUBSET,
                                  stratify=ytr_all, random_state=SEED)
    np.save("results/q4_subset_idx.npy", sub_idx)
    Xtr, ytr = Xtr_all[sub_idx], ytr_all[sub_idx]

    # standardise using the training subset only
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

    rows, best = svm_sweep(Xtr_s, ytr, Xva_s, yva, KERNELS, CS)
    svm = best["model"]
    test_acc = svm.score(Xte_s, yte)                               # test used once

    print(f"\n{'kernel':<8}{'C':>8}{'train':>8}{'val':>8}{'SV frac':>9}")
    for r in rows:
        print(f"{r['kernel']:<8}{r['C']:>8}{r['train_acc']:>8.3f}{r['val_acc']:>8.3f}{r['sv_fraction']:>9.3f}")
    print(f"\nSelected: {best['kernel']}, C={best['C']} | val={best['val_acc']:.4f} | TEST={test_acc:.4f}")

    plot_sweep(rows, KERNELS, "results/q4a_sweep.png")
    json.dump({"subset_size": N_SUBSET, "sweep": rows,
               "selected": {"kernel": best["kernel"], "C": best["C"], "val_acc": best["val_acc"]},
               "test_acc": test_acc},
              open("results/q4a_results.json", "w"), indent=2)
   
    print("\n--------------------------- Q4b ------------------------------\n")
    y_pred = svm.predict(Xte_s)
    pairs, cm = hardest_pairs(yte, y_pred, k=3)
    centroids = class_centroids(Xtr_s, ytr)

    results_b = []
    for a, b, n_conf in pairs:
        print(f"\n--- {test_dataset.classes[a]} vs {test_dataset.classes[b]} ({n_conf} test confusions) ---")
        stats, shown = analyse_pair(a, b, Xtr_s, ytr, Xte_s, yte, y_pred,
                                    best["kernel"], best["C"], centroids)
        plot_pair(a, b, shown, sub_idx, f"results/q4b_{test_dataset.classes[a]}_{test_dataset.classes[b]}.png")
        print(stats)
        results_b.append(stats)

    json.dump({"pairs": results_b, "test_confusion_matrix": cm.tolist()},
              open("results/q4b_results.json", "w"), indent=2)

    print("\n--------------------------- Q4c ------------------------------\n")
    rows_c, best_c = cluster_selection(Xtr_s, Xva_s, yva, ["kmeans", "gmm"], [5, 10, 15, 20])
    clusterer = best_c["model"]                                # already fitted on training features only
    print(f"Selected: {best_c['method']}, k={best_c['k']} (val NMI {best_c['val_nmi']:.4f})")

    test_clusters = clusterer.predict(Xte_s)                   # assigned without test labels
    # ---- test labels used only from here on ----
    test_ari = adjusted_rand_score(yte, test_clusters)
    test_nmi = normalized_mutual_info_score(yte, test_clusters)
    cont = contingency_matrix(yte, test_clusters)              # rows = classes, columns = clusters
    print(f"TEST ARI = {test_ari:.4f}   TEST NMI = {test_nmi:.4f}")

    print("\nContingency table (rows = true class, columns = cluster):")
    for c, row in enumerate(cont):
        print(f"{test_dataset.classes[c]:<12}", " ".join(f"{v:4d}" for v in row))

    per_class, pairs = compare_svm_clustering(cm, cont)       # cm = SVM test confusion matrix from Q4b

    print(f"\n{'class':<12}{'SVM recall':>11}{'cluster conc.':>15}")
    for name, r in per_class.items():
        print(f"{name:<12}{r['svm_recall']:>11.3f}{r['cluster_concentration']:>15.3f}")

    # disagreement: pairs that clustering mixes heavily but the SVM rarely confuses
    median_conf = np.median([p["svm_confusion_rate"] for p in pairs])
    easy_for_svm = [p for p in pairs if p["svm_confusion_rate"] <= median_conf]
    disagreement = max(easy_for_svm, key=lambda p: p["cluster_overlap"])
    print(f"\nDisagreement: {disagreement}")

    json.dump({"selection_sweep": rows_c,
               "selected": {"method": best_c["method"], "k": best_c["k"]},
               "test_ari": test_ari, "test_nmi": test_nmi,
               "contingency_table": cont.tolist(),
               "per_class": per_class, "pairs": pairs,
               "disagreement_example": disagreement},
              open("results/q4c_results.json", "w"), indent=2)