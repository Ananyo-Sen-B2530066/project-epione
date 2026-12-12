"""Matched small-MLP benchmark. Patient-level IID vs age-skewed site assignment."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

from .inference import DATA


def main():
    train = sparse.load_npz(DATA / "X_train.npz")
    validation = sparse.load_npz(DATA / "X_validation.npz")
    records = pd.read_csv(DATA / "train_metadata.csv")
    y = records.target.to_numpy()
    targets = pd.read_csv(DATA / "validation_metadata.csv").target.to_numpy()
    patients = records.patient_group.to_numpy()
    age_col = json.loads((DATA / "metadata.json").read_text())["feature_names"].index("num__age_midpoint")
    records["age"] = train[:, age_col].toarray().ravel()
    ages = records.groupby("patient_group").age.mean()
    rng = np.random.default_rng(108)
    shuffled = rng.permutation(ages.index)
    skewed = pd.Series(ages.loc[shuffled]).sort_values(kind="stable").index
    modes = {"Centralized": [np.arange(len(y))]}
    for title, order in [("FedAvg · IID", shuffled), ("FedAvg · age-skewed", skewed)]:
        modes[title] = [np.flatnonzero(np.isin(patients, ids)) for ids in np.array_split(order, 5)]
    output = []
    for title, partitions in modes.items():
        # Initialize once identically, without giving any client a pretraining step.
        model = MLPClassifier(hidden_layer_sizes=(32,), solver="sgd", momentum=0,
                              learning_rate_init=.025, batch_size=128, random_state=108)
        history = []
        sizes = list(map(len, partitions))
        sites = [dict(encounters=len(rows), patients=len(np.unique(patients[rows])),
                      positive_rate=float(y[rows].mean()), weight=len(rows)/len(y)) for rows in partitions]
        for epoch in range(5):
            local = []
            for rows in partitions:
                client = copy.deepcopy(model)
                indices = np.random.default_rng(108 + epoch).permutation(rows)
                client.partial_fit(train[indices], y[indices], classes=[0, 1])
                local.append(client)
            model = copy.deepcopy(local[0])
            for attr in ["coefs_", "intercepts_"]:
                layers = zip(*(getattr(client, attr) for client in local))
                setattr(model, attr, [np.average(layer, axis=0, weights=sizes)
                                      for layer in layers])
            scores = model.predict_proba(validation)[:, 1]
            history.append(dict(round=epoch+1, pr_auc=average_precision_score(targets, scores),
                                roc_auc=roc_auc_score(targets, scores),
                                local_losses=[float(client.loss_) for client in local]))
        output.append(dict(method=title, pr_auc=history[-1]["pr_auc"], roc_auc=history[-1]["roc_auc"],
                           sites=sites, history=history))
    Path(__file__).with_name("benchmark.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
