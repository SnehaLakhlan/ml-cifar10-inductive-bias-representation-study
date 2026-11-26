import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import json
import numpy as np
from torch.utils.data import Dataset, DataLoader, Subset
from data import train_loader, val_loader, test_loader, device, SEED, set_seed
from data import train_set


class PlainMLP(nn.Module):
    def __init__(self, input_dim=3072, hidden_dim=300, output_dim=10, dropout=0.0):   # FIX: defaults
        super().__init__()
        self.plain_model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.plain_model(x)          # FIX: was self.model


class PatchMLP(nn.Module):
    def __init__(self, head_hidden=245, output_dim=10, patch_dim=64, dropout=0.0, patch_size=4):
        super().__init__()
        self.patch_size = patch_size
        n_patches = (32 // patch_size) ** 2

        self.patch_mlp = nn.Sequential(
            nn.Linear(patch_size * patch_size * 3, patch_dim),
            nn.ReLU(),
            nn.Linear(patch_dim, patch_dim),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_patches * patch_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, output_dim),
        )

    def forward(self, x):
        B = x.shape[0]
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)                    # (B, 3, 8, 8, 4, 4)
        x = x.contiguous().view(B, 3, -1, p, p)                  # (B, 3, 64, 4, 4)
        x = x.permute(0, 2, 1, 3, 4).reshape(B, -1, 3 * p * p)   # (B, 64, 48)
        x = self.patch_mlp(x)                                    # (B, 64, patch_dim)
        x = self.head(x)                                         # (B, 10)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def evaluate(model, dataloader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, n = 0.0, 0, 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)
        with torch.no_grad():
            logits = model(X)
            loss = criterion(logits, y).item()
            total_loss += loss * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, weight_decay=0.0,
                lr=0.001, num_epochs=30, device="cuda"):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        train_loss, train_acc = evaluate(model, train_loader, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
    return history


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in history.items():
        line, = ax[0].plot(h["train_acc"], label=f"{name} train")
        ax[0].plot(h["val_acc"], label=f"{name} val", color=line.get_color(), linestyle="--")
        ax[1].plot(h["train_loss"], label=f"{name} train", color=line.get_color())
        ax[1].plot(h["val_loss"], label=f"{name} val", color=line.get_color(), linestyle="--")
    ax[0].set_title("Accuracy")
    ax[1].set_title("Loss")
    for a in ax:
        a.set_xlabel("Epoch")
        a.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


class NoisyDataset(Dataset):
    def __init__(self, base, noise_frac, seed):
        self.base = base
        self.true_labels = [base[i][1] for i in range(len(base))]
        self.labels = list(self.true_labels)

        rng = np.random.default_rng(seed)
        n_noisy = int(noise_frac * len(base))
        noisy_idx = rng.choice(len(base), n_noisy, replace=False)
        for i in noisy_idx:
            shift = rng.integers(1, 10)                     # 1..9, so the new label is always wrong
            self.labels[i] = (self.true_labels[i] + shift) % 10

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, _ = self.base[i]
        return x, self.labels[i], self.true_labels[i]


def evaluate_noisy(model, loader, device):
    # Returns: clean acc, memorised (noisy fit to wrong label), noisy predicted as true label
    model.eval()
    clean_correct, clean_n = 0, 0
    noisy_mem, noisy_true, noisy_n = 0, 0, 0
    with torch.no_grad():
        for X, y_used, y_true in loader:
            X, y_used, y_true = X.to(device), y_used.to(device), y_true.to(device)
            pred = model(X).argmax(dim=1)
            noisy = y_used != y_true

            clean_correct += (pred[~noisy] == y_true[~noisy]).sum().item()
            clean_n += (~noisy).sum().item()
            noisy_mem += (pred[noisy] == y_used[noisy]).sum().item()
            noisy_true += (pred[noisy] == y_true[noisy]).sum().item()
            noisy_n += noisy.sum().item()
    return clean_correct / clean_n, noisy_mem / noisy_n, noisy_true / noisy_n


def train_noisy(model, noisy_loader, val_loader, lr=1e-3, num_epochs=100, device="cuda"):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    history = {"clean_acc": [], "noisy_mem": [], "noisy_true": [], "val_acc": []}

    for epoch in range(num_epochs):
        model.train()
        for X, y_used, _ in noisy_loader:
            X, y_used = X.to(device), y_used.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X), y_used)
            loss.backward()
            optimizer.step()

        clean_acc, noisy_mem, noisy_true = evaluate_noisy(model, noisy_loader, device)
        _, val_acc = evaluate(model, val_loader, device)          # reused from Q1a
        history["clean_acc"].append(clean_acc)
        history["noisy_mem"].append(noisy_mem)
        history["noisy_true"].append(noisy_true)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch+1}: clean={clean_acc:.3f}  memorised={noisy_mem:.3f}  "
              f"noisy->true={noisy_true:.3f}  val={val_acc:.3f}")
    return history


def plot_memorisation(h, path):
    best_epoch = int(np.argmax(h["val_acc"]))
    plt.figure(figsize=(7, 4))
    plt.plot(h["clean_acc"], label="train clean (true labels)")
    plt.plot(h["noisy_mem"], label="train noisy (fit to WRONG label) = memorisation")
    plt.plot(h["noisy_true"], label="train noisy (predicted TRUE label)")
    plt.plot(h["val_acc"], label="val acc", linestyle="--")
    plt.axvline(best_epoch, color="gray", linestyle=":", label=f"best val (epoch {best_epoch+1})")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":

    
    print("\n--------------------------- Q1a ------------------------------\n")
    EPOCHS = 30
    LR = 1e-3

    histories = {}
    results = {}

    def run(name, model, weight_decay):
        print(f"\n--- {name} | params = {count_parameters(model)} ---")

        history = train_model(model, train_loader, val_loader,              # FIX: keyword arguments
                              weight_decay=weight_decay, lr=LR,
                              num_epochs=EPOCHS, device=device)
        _, test_acc = evaluate(model, test_loader, device)    # test used only once, at the end

        histories[name] = history
        results[name] = {
            "params": count_parameters(model),
            "best_val_acc": max(history["val_acc"]),
            "test_acc": test_acc,
        }

    # FIX: seed set BEFORE each model is built, so weight init is reproducible
    set_seed(SEED); run("plain",     PlainMLP(dropout=0.0), weight_decay=0.0)
    set_seed(SEED); run("plain_reg", PlainMLP(dropout=0.5), weight_decay=0.05)
    set_seed(SEED); run("patch",     PatchMLP(),            weight_decay=0.0)

    plot_history(histories, "results/q1a_curves.png")
    json.dump(results, open("results/q1a_results.json", "w"), indent=2)
    print(results)

    print("\n--------------------------- Q1b ------------------------------\n")

    NOISE = 0.4          # 40% of training labels made wrong
    N_TRAIN = 10000      # smaller train set so memorisation happens within 100 epochs
    EPOCHS_B = 100

    set_seed(SEED)
    small_train = Subset(train_set, range(N_TRAIN))            # train_set is already shuffled by the split
    noisy_train = NoisyDataset(small_train, NOISE, SEED)
    noisy_loader = DataLoader(noisy_train, batch_size=128, shuffle=True)

    set_seed(SEED)
    big_mlp = PlainMLP(hidden_dim=1024, dropout=0.0)            # reused class, just wider
    print(f"Q1b model params = {count_parameters(big_mlp)}")

    hist_b = train_noisy(big_mlp, noisy_loader, val_loader, lr=LR, num_epochs=EPOCHS_B, device=device)

    plot_memorisation(hist_b, "results/q1b_memorisation.png")
    best = int(np.argmax(hist_b["val_acc"]))
    summary_b = {
        "params": count_parameters(big_mlp),
        "noise_frac": NOISE, "n_train": N_TRAIN,
        "best_val_epoch": best + 1,
        "at_best_val": {k: v[best] for k, v in hist_b.items()},
        "at_end": {k: v[-1] for k, v in hist_b.items()},
    }
    json.dump({"history": hist_b, "summary": summary_b}, open("results/q1b_results.json", "w"), indent=2)
    print(summary_b)