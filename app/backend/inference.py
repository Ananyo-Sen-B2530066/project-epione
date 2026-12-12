"""Serve the notebook's early-stopped FedAvg MLP without a training runtime."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "models/artifacts/dnn_data"
RESULTS = ROOT / "federated_learning/results"
EVIDENCE = Path(__file__).with_name("evidence.json")
CHECKPOINT = RESULTS / "best_federated_model.npz"
LIMITS = {
    "age_midpoint": (5, 95, 65), "time_in_hospital": (1, 14, 4),
    "number_inpatient": (0, 21, 1), "num_medications": (1, 81, 12),
    "num_procedures": (0, 6, 1), "number_emergency": (0, 76, 0),
    "num_lab_procedures": (1, 132, 40), "number_diagnoses": (1, 16, 6),
    "number_outpatient": (0, 42, 0),
}
SYNTHETIC = {
    "diabetesMed": "Yes", "metformin": "Steady", "admission_type_id": "Emergency",
    "discharge_disposition_id": "Discharged to home", "admission_source_id": "Emergency Room",
    "payer_code": "Unknown", "medical_specialty": "Unknown", "race": "Unknown",
    "gender": "Unknown", "A1Cresult": "Not measured", "max_glu_serum": "Not measured",
    "diag_1_group": "250", "diag_2_group": "401", "diag_3_group": "Unknown",
}


class Model:
    def __init__(self):
        self.pre = joblib.load(DATA / "preprocessor.joblib")
        names = json.loads((DATA / "metadata.json").read_text())["feature_names"]
        if names != self.pre.get_feature_names_out().tolist():
            raise ValueError("Encoded feature order does not match training metadata")
        with np.load(CHECKPOINT, allow_pickle=False) as weights:
            self.weights = [weights[f"parameter_{i}"] for i in range(23)]
        self.fields = {}
        for key, (low, high, default) in LIMITS.items():
            self.fields[key] = dict(min=low, max=high, default=default)
        _, pipeline, cats = self.pre.transformers_[1]
        for key, choices in zip(cats, pipeline[-1].categories_):
            if not key.endswith("_missing"):
                self.fields[key] = dict(choices=choices.tolist(), default=SYNTHETIC.get(key, "No"))
        self.keys = list(self.fields)
        for indicator in self.pre.feature_names_in_:
            if indicator.endswith("_missing"):
                parent = indicator.removesuffix("_missing")
                field = parent if parent in self.fields else parent + "_group"
                self.fields[field]["indicator"] = indicator
        blocks = {key: [] for key in self.keys}
        ordered = sorted(self.pre.feature_names_in_, key=len, reverse=True)
        for index, name in enumerate(names):
            suffix = name.split("__", 1)[1]
            raw = next(key for key in ordered if suffix == key or suffix.startswith(key + "_"))
            parent = raw.removesuffix("_missing")
            if parent not in blocks:
                parent += "_group"
            blocks[parent].append(index)
        self.blocks = list(blocks.values())
        train = sparse.load_npz(DATA / "X_train.npz")
        self.background = train[np.random.default_rng(42).choice(train.shape[0], 12, replace=False)].toarray().astype("float32")

    def logits(self, encoded):
        x = encoded.astype(np.float32)
        for start in (0, 7, 14):
            w, b, gamma, beta, mean, var = self.weights[start:start + 6]
            x = x @ w.T + b
            x = np.maximum((x - mean) / np.sqrt(var + 1e-5) * gamma + beta, 0)
        return (x @ self.weights[21].T + self.weights[22]).ravel()

    def encode(self, changes):
        if changes.keys() - self.fields.keys():
            raise ValueError("Unexpected encounter field")
        record = {}
        for key, field in self.fields.items():
            v = changes.get(key, field["default"])
            if "choices" in field:
                if v not in field["choices"]:
                    raise ValueError(f"Unknown category for {key}")
            elif type(v) is not int or not field["min"] <= v <= field["max"]:
                raise ValueError(f"{key} must be an integer from {field['min']} to {field['max']}")
            if key == "age_midpoint" and v % 10 != 5:
                raise ValueError("Age must be a training age-band midpoint (5, 15, …, 95)")
            record[key] = v
        for key in self.pre.feature_names_in_:
            if key.endswith("_missing"):
                parent = key.removesuffix("_missing")
                record[key] = record.get(parent, record.get(parent + "_group")) in ("Unknown", "Not measured")
        return self.pre.transform(pd.DataFrame([record], columns=self.pre.feature_names_in_)).toarray()[0]


class ResearchModel(Model):
    def __init__(self):
        self.evidence = json.loads(EVIDENCE.read_text())
        if self.evidence["checkpoint_sha256"] != hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest():
            raise ValueError("Checkpoint differs from validated evidence")
        if self.evidence["preprocessor_sha256"] != hashlib.sha256((DATA / "preprocessor.joblib").read_bytes()).hexdigest():
            raise ValueError("Preprocessor differs from validated evidence")
        super().__init__()
        validation = sparse.load_npz(DATA / "X_validation.npz")
        self.validation_scores = np.sort(np.concatenate([
            self.probability(validation[i:i + 512]) for i in range(0, validation.shape[0], 512)
        ]))

    def probability(self, x):
        a, b = self.evidence["calibration"]
        return expit(a * self.logits(x).astype(float) + b)

    def predict(self, changes):
        x = self.encode(changes)
        prob = float(self.probability(x[None])[0])
        tier = np.searchsorted(self.evidence["validation_tertiles"], prob)
        at_or_below = np.searchsorted(self.validation_scores, prob, side="right")
        return dict(probability=prob, category=["Lower", "Middle", "Upper"][tier],
                    validation_percentile=100 * at_or_below / len(self.validation_scores),
                    validation_count=len(self.validation_scores),
                    raw_score=float(expit(self.logits(x[None])[0])), confidence=None)

    def attribution(self, x):
        # Paired forward/reverse permutation SHAP. Keep each one-hot block
        # together with its missingness flag, including at intermediate steps.
        rng = np.random.default_rng(73)
        contributions = np.zeros(len(self.keys))
        bases = []
        for reference in self.background:
            order = rng.permutation(len(self.keys))
            for sequence in (order, order[::-1]):
                states = np.tile(reference, (len(sequence) + 1, 1))
                for step, group in enumerate(sequence, 1):
                    columns = self.blocks[group]
                    states[step:, columns] = x[columns]
                probs = self.probability(states)
                contributions[sequence] += np.diff(probs)
                bases.append(probs[0])
        factors = sorted(zip(self.keys, contributions / len(bases)), key=lambda pair: -abs(pair[1]))
        return dict(baseline=float(np.mean(bases)),
                    factors=[dict(feature=k, contribution=float(v)) for k, v in factors])
