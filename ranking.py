"""Full-catalog top-N ranking from positive feedback."""

import hashlib
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
from scipy.linalg import inv

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "data" / "ml-100k.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"


def load_data():
    if not ARCHIVE.exists():
        response = requests.get(URL, timeout=40)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA256:
            raise ValueError("Unexpected MovieLens archive checksum")
        ARCHIVE.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=ARCHIVE.parent, delete=False) as handle:
            handle.write(response.content)
        os.replace(handle.name, ARCHIVE)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Cached archive checksum mismatch")
    with ZipFile(ARCHIVE) as archive:
        ratings = pd.read_csv(archive.open("ml-100k/u.data"), sep="\t",
                              names=["user", "item", "rating", "time"])
        movies = pd.read_csv(archive.open("ml-100k/u.item"), sep="|", encoding="latin1",
                             header=None, usecols=[0, 1], index_col=0)
    ratings["time"] = pd.to_datetime(ratings.time, unit="s", utc=True)
    return ratings, movies[1]


class Catalog:
    def __init__(self, history):
        table = history.pivot(index="user", columns="item", values="rating").sort_index(axis=1)
        self.items = table.columns
        self.ratings = table.fillna(0)
        positive = (self.ratings.to_numpy() >= 4).astype(float)
        self.gram = positive.T @ positive
        self.popularity = np.diag(self.gram).copy()

    def weights(self, method, penalty=0):
        if method == "cosine":
            norms = np.sqrt(self.popularity.clip(min=1))
            weights = self.gram / np.outer(norms, norms)
        elif method == "ease" and penalty > 0:
            precision = inv(self.gram + penalty * np.eye(len(self.items)), check_finite=False)
            weights = -precision / np.diag(precision)
        else:
            raise ValueError("Expected cosine or EASE with a positive penalty.")
        np.fill_diagonal(weights, 0)
        return weights

    def rank(self, profiles, weights=None, k=10):
        likes = (profiles >= 4).astype(float)
        scores = np.broadcast_to(self.popularity, profiles.shape).copy()
        if weights is not None:
            active = likes.sum(axis=1) > 0
            scores[active] = likes[active] @ weights
        scores[profiles > 0] = -np.inf
        if (np.isfinite(scores).sum(axis=1) < k).any():
            raise ValueError("Too few unseen titles")
        return np.argsort(-scores, axis=1, kind="stable")[:, :k]
