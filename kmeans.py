"""
kmeans.py
Simple K-Means clustering script.

Usage:
  python kmeans.py --dataset iris --k 3 --outdir outputs

Saves CSV with PC1,PC2,PC3 (if --3d), label, true_label.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_blobs, load_wine, load_digits, load_breast_cancer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def load_dataset(name: str, random_state: int = 42):
    if name == "iris":
        data = load_iris()
        X = data.data
        y = data.target
        feature_names = data.feature_names
        return X, y, feature_names
    elif name == "blobs":
        X, y = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=random_state)
        feature_names = [f"f{i}" for i in range(X.shape[1])]
        return X, y, feature_names
    elif name == "wine":
        data = load_wine()
        X = data.data
        y = data.target
        feature_names = data.feature_names
        return X, y, feature_names
    elif name == "digits":
        data = load_digits()
        X = data.data
        y = data.target
        feature_names = [f"pixel_{i}" for i in range(X.shape[1])]
        return X, y, feature_names
    elif name == "breast_cancer":
        data = load_breast_cancer()
        X = data.data
        y = data.target
        feature_names = data.feature_names
        return X, y, feature_names
    else:
        raise ValueError("Unknown dataset: " + name)


def run_kmeans(X, k, random_state=42):
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers, km


def project_nd(X, n_components=2):
    pca = PCA(n_components=n_components)
    X_nd = pca.fit_transform(X)
    return X_nd, pca


def main(argv=None):
    parser = argparse.ArgumentParser(description="K-Means clustering")
    parser.add_argument("--dataset", choices=["iris", "blobs", "wine", "digits", "breast_cancer"], default="iris")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--3d", action="store_true", dest="use_3d", help="Use 3D PCA projection instead of 2D")
    parser.add_argument("--outdir", type=str, default="outputs")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X, y_true, feature_names = load_dataset(args.dataset)
    labels, centers, km = run_kmeans(X, args.k)

    n_components = 3 if args.use_3d else 2
    X_nd, pca = project_nd(X, n_components)

    # Save CSV of reduced coordinates + labels
    pc_cols = [f"PC{i+1}" for i in range(n_components)]
    df = pd.DataFrame(X_nd, columns=pc_cols) 
    df["label"] = labels
    df["true_label"] = y_true
    suffix = "_3d" if args.use_3d else ""
    csv_path = outdir / f"kmeans_{args.dataset}_k{args.k}{suffix}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved data to {csv_path}")


if __name__ == "__main__":
    main()
