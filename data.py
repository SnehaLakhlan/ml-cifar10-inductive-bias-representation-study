import torch
import random
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets
from sklearn.model_selection import train_test_split
import os
os.makedirs("results", exist_ok=True)

SEED = 242010  # M24MA2010
VAL_SIZE = 5000


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)


train_idx, val_idx = train_test_split(
    np.arange(len(train_dataset)),
    test_size=VAL_SIZE,
    random_state=SEED,
    stratify=train_dataset.targets,
)
np.savez("split.npz", train_idx=train_idx, val_idx=val_idx)  

train_set = Subset(train_dataset, train_idx)
val_set = Subset(train_dataset, val_idx)

device = "cuda:0" if torch.cuda.is_available() else "cpu"

train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False, num_workers=2)  
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

if __name__ == "__main__":
    print(len(train_set), len(val_set))                               
    print(np.bincount(np.array(train_dataset.targets)[val_idx]))      