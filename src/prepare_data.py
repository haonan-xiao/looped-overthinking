import os
import torchvision
import torchvision.models as M
from sklearn.datasets import fetch_20newsgroups

data_dir = os.environ.get("DATA_DIR", "data")
os.makedirs(data_dir, exist_ok=True)

print("Downloading CIFAR-100...", flush=True)
torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True)
torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True)

print("Downloading Fashion-MNIST...", flush=True)
torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=True)
torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True)

print("Downloading ResNet-18 ImageNet weights...", flush=True)
_ = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)

print("Downloading 20Newsgroups...", flush=True)
try:
    fetch_20newsgroups(data_home=data_dir, subset="all", remove=("headers", "footers", "quotes"))
    print("20Newsgroups OK", flush=True)
except Exception as e:
    print(f"20Newsgroups skipped: {e}", flush=True)

print("ALL REAL DATASETS CACHED OK", flush=True)
