import json
import torch
import torch.nn as nn

from data import train_loader, val_loader, test_loader, device, SEED, set_seed
from data import train_set, val_set, test_dataset
from mlp_experiments import PlainMLP, count_parameters, train_model, evaluate, plot_history
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

EPOCHS = 30
LR = 1e-3


class SmallCNN(nn.Module):
    def __init__(self, fc_hidden=354, output_dim=10):    # fc_hidden=354 matches the MLP's parameter count
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 32x32 -> 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 16x16 -> 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 8x8 -> 4x4
        )
        self.head = nn.Sequential(
            nn.Flatten(),                                      # 128*4*4 = 2048
            nn.Linear(128 * 4 * 4, fc_hidden), nn.ReLU(),
            nn.Linear(fc_hidden, output_dim),
        )

    def forward(self, x):
        return self.head(self.features(x))


def run_models(train_loader, val_loader, test_loader, tag):
    """Train the MLP and the CNN on the given loaders. Returns histories and results."""
    histories, results = {}, {}

    for name, build in [("MLP", PlainMLP), ("CNN", SmallCNN)]:
        set_seed(SEED)
        model = build()
        print(f"\n--- {tag} | {name} | params = {count_parameters(model)} ---")

        histories[name] = train_model(model, train_loader, val_loader,
                                      weight_decay=0.0, lr=LR, num_epochs=EPOCHS, device=device)
        _, test_acc = evaluate(model, test_loader, device)    

        results[name] = {
            "params": count_parameters(model),
            "best_val_acc": max(histories[name]["val_acc"]),
            "test_acc": test_acc,
        }
        torch.save(model.state_dict(), f"results/{tag}_{name}.pt")    

    plot_history(histories, f"results/{tag}_curves.png")
    json.dump(results, open(f"results/{tag}_results.json", "w"), indent=2)
    print(results)
    return histories, results

def make_permutation(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(32 * 32, generator=g)      


class PermutedDataset(Dataset):
    def __init__(self, base, perm):
        self.base = base
        self.perm = perm

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]                        
        x = x.reshape(3, -1)[:, self.perm]           
        return x.reshape(3, 32, 32), y

def make_permuted_loaders(perm):
    train_p = DataLoader(PermutedDataset(train_set, perm), batch_size=128, shuffle=True)
    val_p = DataLoader(PermutedDataset(val_set, perm), batch_size=256, shuffle=False)
    test_p = DataLoader(PermutedDataset(test_dataset, perm), batch_size=256, shuffle=False)
    return train_p, val_p, test_p


def show_permuted(perm, path, n=5):
    fig, ax = plt.subplots(2, n, figsize=(2 * n, 4))
    for i in range(n):
        x, _ = test_dataset[i]
        xp = x.reshape(3, -1)[:, perm].reshape(3, 32, 32)
        ax[0, i].imshow((x * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))     
        ax[1, i].imshow((xp * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))
        ax[0, i].axis("off"); ax[1, i].axis("off")
    ax[0, 0].set_title("original", loc="left"); ax[1, 0].set_title("pixels shuffled", loc="left")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def compare(results_clean, results_perm):
    print(f"\n{'model':<6}{'clean test':>12}{'shuffled test':>15}{'change':>10}")
    table = {}
    for name in results_clean:
        a = results_clean[name]["test_acc"]
        b = results_perm[name]["test_acc"]
        print(f"{name:<6}{a:>12.4f}{b:>15.4f}{b - a:>+10.4f}")
        table[name] = {"clean": a, "shuffled": b, "change": b - a}
    json.dump(table, open("results/q2b_comparison.json", "w"), indent=2)

class GrayDataset(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]                                  
        gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]      
        return gray.unsqueeze(0).repeat(3, 1, 1), y      
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]                            
        gray = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]      
        return gray.unsqueeze(0).repeat(3, 1, 1), y    

def make_gray_loaders():
    train_g = DataLoader(GrayDataset(train_set), batch_size=128, shuffle=True)
    val_g = DataLoader(GrayDataset(val_set), batch_size=256, shuffle=False)
    test_g = DataLoader(GrayDataset(test_dataset), batch_size=256, shuffle=False)
    return train_g, val_g, test_g  

def get_predictions(model, loader):
    model.to(device).eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            probs = torch.softmax(model(X.to(device)), dim=1)
            all_probs.append(probs.cpu())
            all_labels.append(y)
    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return probs, probs.argmax(1), labels

def analyse(probs, preds, labels):
    conf = probs.max(1)                                       # confidence = top softmax probability
    correct = preds == labels
    cm = confusion_matrix(labels, preds)
    return {
        "acc": float(correct.mean()),
        "mean_conf_correct": float(conf[correct].mean()),
        "mean_conf_wrong": float(conf[~correct].mean()),
        "per_class_acc": (cm.diagonal() / cm.sum(1)).tolist(),
        "confusion": cm.tolist(),
    } 


def plot_per_class(a_clean, a_gray, title, path):
    classes = test_dataset.classes
    x = np.arange(10)
    plt.figure(figsize=(9, 4))
    plt.bar(x - 0.2, a_clean["per_class_acc"], 0.4, label="clean")
    plt.bar(x + 0.2, a_gray["per_class_acc"], 0.4, label="grayscale")
    plt.xticks(x, classes, rotation=45)
    plt.ylabel("Test accuracy"); plt.title(title); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def load_model(cls, path):
    model = cls()
    model.load_state_dict(torch.load(path, map_location=device))
    return model


if __name__ == "__main__":

    print("Param check:  MLP =", count_parameters(PlainMLP()),
          "  CNN =", count_parameters(SmallCNN()))

    print("\n--------------------------- Q2a ------------------------------\n")
    run_models(train_loader, val_loader, test_loader, tag="q2a")

    print("\n--------------------------- Q2b ------------------------------\n")
    perm = make_permutation(SEED)
    torch.save(perm, "results/q2b_permutation.pt")            
    show_permuted(perm, "results/q2b_examples.png")

    train_p, val_p, test_p = make_permuted_loaders(perm)
    _, results_2b = run_models(train_p, val_p, test_p, tag="q2b")

    results_2a = json.load(open("results/q2a_results.json"))  
    compare(results_2a, results_2b)

    print("\n--------------------------- Q2c ------------------------------\n")
    train_g, val_g, test_g = make_gray_loaders()
    run_models(train_g, val_g, test_g, tag="q2c")             # retrain both models on grayscale

    analysis = {}
    for name, cls in [("MLP", PlainMLP), ("CNN", SmallCNN)]:
        clean_model = load_model(cls, f"results/q2a_{name}.pt")
        gray_model = load_model(cls, f"results/q2c_{name}.pt")

        a_clean = analyse(*get_predictions(clean_model, test_loader))
        a_gray = analyse(*get_predictions(gray_model, test_g))
        analysis[name] = {"clean": a_clean, "gray": a_gray}

        plot_per_class(a_clean, a_gray, f"{name}: per-class accuracy", f"results/q2c_{name}_per_class.png")
        print(f"{name}: clean acc {a_clean['acc']:.3f} -> gray {a_gray['acc']:.3f} | "
              f"conf (correct/wrong) clean {a_clean['mean_conf_correct']:.2f}/{a_clean['mean_conf_wrong']:.2f}, "
              f"gray {a_gray['mean_conf_correct']:.2f}/{a_gray['mean_conf_wrong']:.2f}")

    json.dump(analysis, open("results/q2c_analysis.json", "w"), indent=2)