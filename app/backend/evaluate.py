"""Rebuild aggregate deployment evidence, without fitting on test labels."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .inference import CHECKPOINT, DATA, EVIDENCE, RESULTS, Model


def main():
    model = Model()

    def split(name):
        x = sparse.load_npz(DATA / f"X_{name}.npz")
        y = pd.read_csv(DATA / f"{name}_metadata.csv").target.to_numpy()
        scores = np.concatenate([model.logits(x[i:i+512]) for i in range(0, len(y), 512)])
        return scores.astype(float), y

    val, targets = split("validation")
    calibrator = LogisticRegression(C=1e6).fit(val[:, None], targets)
    a, b = calibrator.coef_.item(), calibrator.intercept_.item()
    logits, y = split("test")
    saved = np.load(RESULTS / "federated_early_stopping_test_probabilities.npy")
    error = float(np.max(np.abs(expit(logits) - saved)))
    if error > 1e-5:
        raise RuntimeError(f"Checkpoint parity failed: {error}")
    prob = expit(a * logits + b)
    # Resample patients, not encounters: repeat visits are correlated.
    groups = pd.read_csv(DATA / "test_metadata.csv").patient_group
    _, membership = np.unique(groups, return_inverse=True)
    group_count = membership.max() + 1
    rng = np.random.default_rng(317)
    samples = []
    for _ in range(300):
        weights = np.bincount(rng.integers(group_count, size=group_count), minlength=group_count)[membership]
        samples.append([average_precision_score(y, prob, sample_weight=weights),
                        roc_auc_score(y, prob, sample_weight=weights)])
    intervals = np.quantile(samples, [.025, .975], axis=0).T
    x = sparse.load_npz(DATA / "X_test.npz")
    names = model.pre.get_feature_names_out().tolist()
    age_index = names.index("num__age_midpoint")
    scaler = model.pre.named_transformers_["num"][-1]
    ages = x[:, age_index].toarray().ravel() * scaler.scale_[age_index] + scaler.mean_[age_index]
    subgroups = []
    for name, mask in [("Under 50", ages < 50), ("50–69", (ages >= 50) & (ages < 70)),
                       ("70 or older", ages >= 70)]:
        subgroups.append(dict(group=name, n=int(mask.sum()), observed=float(y[mask].mean()),
                              mean_prediction=float(prob[mask].mean()),
                              pr_auc=average_precision_score(y[mask], prob[mask])))
    bins = []
    for indices in np.array_split(np.argsort(prob), 10):
        bins.append(dict(mean_prediction=float(prob[indices].mean()),
                         observed=float(y[indices].mean()), n=len(indices)))
    evidence = dict(checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                    preprocessor_sha256=hashlib.sha256((DATA / "preprocessor.joblib").read_bytes()).hexdigest(),
                    calibration=[a, b], validation_tertiles=np.quantile(expit(a*val+b), [1/3, 2/3]).tolist(),
                    validation_pr_auc=average_precision_score(targets, val),
                    validation_roc_auc=roc_auc_score(targets, val),
                    test_n=len(y), prevalence=float(y.mean()), max_parity_error=error,
                    pr_auc=average_precision_score(y, prob), roc_auc=roc_auc_score(y, prob),
                    raw_brier=brier_score_loss(y, saved), calibrated_brier=brier_score_loss(y, prob),
                    reliability=bins, pr_auc_ci=intervals[0].tolist(),
                    roc_auc_ci=intervals[1].tolist(), age_groups=subgroups)
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
