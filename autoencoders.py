from data import train_loader, val_loader, test_loader, device, SEED, set_seed

import json
import torch
import torch.nn as nn

from mlp_experiments import count_parameters
from cnn_vs_mlp import SmallCNN

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


class ConvAE(nn.Module):
    def __init__(self, bottleneck=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),      # 32x32 -> 16x16
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),     # 16x16 -> 8x8
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),    # 8x8 -> 4x4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, bottleneck),                       # the bottleneck
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 128 * 4 * 4), nn.ReLU(),
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),   # 4 -> 8
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),    # 8 -> 16
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),                # 16 -> 32
            nn.Tanh(),                                                        # output in [-1, 1]
        )

    def encode(self, x):                   # used in part (c)
        return self.encoder(x)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def corrupt(X, sigma, generator=None):
    noise = torch.randn(X.shape, generator=generator).to(X.device)
    return (X + sigma * noise).clamp(-1, 1)


def eval_ae(model, loader, device, noise_sigma=0.0):
    model.to(device).eval()
    g = torch.Generator().manual_seed(SEED)               # same noise every evaluation
    total, n = 0.0, 0
    with torch.no_grad():
        for X, _ in loader:
            X = X.to(device)
            inp = corrupt(X, noise_sigma, g) if noise_sigma > 0 else X
            total += nn.functional.mse_loss(model(inp), X, reduction="sum").item()
            n += X.numel()
    return total / n                                      # mean squared error per pixel value


def train_ae(model, train_loader, val_loader, lr=1e-3, num_epochs=30, device="cuda", noise_sigma=0.0):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    history = {"train_mse": [], "val_mse": []}

    for epoch in range(num_epochs):
        model.train()
        for X, _ in train_loader:                         # labels never used
            X = X.to(device)
            inp = corrupt(X, noise_sigma) if noise_sigma > 0 else X
            optimizer.zero_grad()
            loss = criterion(model(inp), X)                # target is always the CLEAN image
            loss.backward()
            optimizer.step()

        train_mse = eval_ae(model, train_loader, device, noise_sigma)
        val_mse = eval_ae(model, val_loader, device, noise_sigma)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        print(f"Epoch {epoch+1}: train_mse={train_mse:.5f}  val_mse={val_mse:.5f}")
    return history


def compare_classification(classifier, clean_ae, dae, loader, sigma, device):
    for m in (classifier, clean_ae, dae):
        m.to(device).eval()
    g = torch.Generator().manual_seed(SEED)               # identical noisy images for all conditions
    correct = {"clean": 0, "corrupted": 0, "clean_AE(corrupted)": 0, "denoising_AE(corrupted)": 0}
    n = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            Xn = corrupt(X, sigma, g)
            inputs = {"clean": X,
                      "corrupted": Xn,
                      "clean_AE(corrupted)": clean_ae(Xn),
                      "denoising_AE(corrupted)": dae(Xn)}
            for k, inp in inputs.items():
                correct[k] += (classifier(inp).argmax(1) == y).sum().item()
            n += len(y)
    return {k: v / n for k, v in correct.items()}

def get_features(model, loader, device):
    model.to(device).eval()
    feats, labels = [], []
    with torch.no_grad():                                  # no training: encoder stays frozen
        for X, y in loader:
            feats.append(model.encode(X.to(device)).cpu())
            labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()

def linear_probe(Xtr, ytr, Xva, yva, Xte, yte, Cs=(0.01, 0.1, 1.0)):
    best_C, best_val, best_clf = None, -1, None
    for C in Cs:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        clf.fit(Xtr, ytr)
        val_acc = clf.score(Xva, yva)
        print(f"   C={C}: val acc {val_acc:.4f}")
        if val_acc > best_val:
            best_C, best_val, best_clf = C, val_acc, clf
    return {"best_C": best_C, "val_acc": best_val, "test_acc": best_clf.score(Xte, yte)}


if __name__ == "__main__":

    EPOCHS = 30
    LR = 1e-3

    # ---------------- Q3a ----------------
    print("\n--------------------------- Q3a ------------------------------\n")
    aes = {}            # trained autoencoders, kept in memory
    results_a = {}

    for d in [16, 128, 1024]:
        set_seed(SEED)
        model = ConvAE(bottleneck=d)
        print(f"\n--- AE-{d} | params = {count_parameters(model)} ---")
        history = train_ae(model, train_loader, val_loader, lr=LR, num_epochs=EPOCHS, device=device)
        aes[d] = model
        results_a[d] = {"params": count_parameters(model), "val_mse": history["val_mse"][-1]}

    best_d = min(results_a, key=lambda d: results_a[d]["val_mse"])      # choose on validation
    clean_ae = aes[best_d]
    test_mse = eval_ae(clean_ae, test_loader, device)                   # test used once
    print(results_a)
    print(f"Selected AE-{best_d}, test MSE = {test_mse:.5f}")

    # ---------------- Q3b ----------------
    print("\n--------------------------- Q3b ------------------------------\n")
    SIGMA = 0.4      # Gaussian noise std on the [-1,1] scale (= 0.2 on [0,1] pixels)

    set_seed(SEED)
    dae = ConvAE(best_d)                                                 # same bottleneck as the selected AE
    train_ae(dae, train_loader, val_loader, lr=LR, num_epochs=EPOCHS, device=device, noise_sigma=SIGMA)

    classifier = SmallCNN()                                              # fixed CNN from Q2a
    classifier.load_state_dict(torch.load("results/q2a_CNN.pt", map_location=device))

    acc = compare_classification(classifier, clean_ae, dae, test_loader, SIGMA, device)
    print("Test accuracy:", acc)

    # ---------------- Q3c ----------------
    print("\n--------------------------- Q3c ------------------------------\n")
    representations = {"AE-16": aes[16], "AE-128": aes[128], "AE-1024": aes[1024], f"DAE-{best_d}": dae}

    results_c = {}
    for name, model in representations.items():
        print(f"\n--- {name} ---")
        Xtr, ytr = get_features(model, train_loader, device)
        Xva, yva = get_features(model, val_loader, device)
        Xte, yte = get_features(model, test_loader, device)
        probe = linear_probe(Xtr, ytr, Xva, yva, Xte, yte)
        results_c[name] = {"test_mse": eval_ae(model, test_loader, device),
                           "probe_test_acc": probe["test_acc"]}

    print(f"\n{'representation':<16}{'test MSE':>10}{'probe test acc':>16}")
    for name, r in results_c.items():
        print(f"{name:<16}{r['test_mse']:>10.5f}{r['probe_test_acc']:>16.4f}")

    # save all numbers once, for the report
    json.dump({"Q3a": results_a, "Q3a_selected": best_d, "Q3a_test_mse": test_mse,
               "Q3b_sigma": SIGMA, "Q3b_test_accuracy": acc, "Q3c": results_c},
              open("results/q3_results.json", "w"), indent=2)