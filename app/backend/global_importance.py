"""Aggregate grouped permutation SHAP on a reproducible validation sample."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .inference import DATA, ResearchModel


if __name__ == "__main__":
    model = ResearchModel()
    validation = sparse.load_npz(DATA / "X_validation.npz")
    indices = np.random.default_rng(194).choice(validation.shape[0], 96, replace=False)
    totals = {key: 0.0 for key in model.keys}
    for row in validation[indices].toarray():
        for f in model.attribution(row)["factors"]:
            totals[f["feature"]] += abs(f["contribution"]) / len(indices)
    path = Path(__file__).with_name("global_importance.json")
    path.write_text(json.dumps(dict(sorted(totals.items(), key=lambda p: -p[1])), indent=2) + "\n")
