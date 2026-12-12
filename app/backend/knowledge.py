"""Local semantic index over reviewed evidence cards, plus bounded graph traversal."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .guardrails import screen


SOURCES = {
    "EJ25": ("Emi-Johnson & Nkrumah (2025)", "10.7759/cureus.82437"),
    "N26": ("Nehzati (2026)", "10.1016/j.imu.2026.101772"),
    "M25": ("Mondal et al. (2025)", "10.1007/s43926-025-00244-z"),
}
# Explicit aliases let the small local semantic index map clinical and UI terms
# without downloading an embedding model or transmitting search text.
ALIASES = {
    "Prior inpatient visits": ["number_inpatient", "hospitalizations", "previous admissions", "prior admissions"],
    "Medication count": ["num_medications", "polypharmacy", "number of medications"],
    "Length of stay": ["time_in_hospital", "hospital duration", "days in hospital"],
    "Diabetes medicines": ["insulin", "metformin", "diabetesMed", "hypoglycemic agents"],
    "Comorbidities": ["diag_1_group", "diag_2_group", "diag_3_group", "comorbidity", "coexisting conditions", "diagnoses"],
    "Diabetes encounters": ["diabetes cohort", "diabetic patients", "electronic health records"],
    "Readmission": ["rehospitalization", "30-day readmission", "hospital return"],
    "Federation": ["federated learning", "cross-site training", "FedAvg"],
    "Algorithm comparison": ["XGBoost", "algorithm standardization"],
    "Update integrity": ["robust aggregation", "poisoning", "client trust"],
}


@dataclass(frozen=True)
class Card:
    id: str
    source: str
    page: int
    subject: str
    relation: str
    object: str
    statement: str


CARDS = (
    Card("prior-visits", "EJ25", 3, "Prior inpatient visits", "was influential in a model of", "Readmission",
         "Prior inpatient visits were among the influential features in the published XGBoost readmission analysis."),
    Card("medication-count", "EJ25", 3, "Medication count", "was influential in a model of", "Readmission",
         "Medication count appeared among the important XGBoost features in the diabetes readmission study."),
    Card("stay", "EJ25", 3, "Length of stay", "was influential in a model of", "Readmission",
         "Time in hospital was among the prominent features in the authors’ XGBoost SHAP analysis."),
    Card("medicines", "EJ25", 5, "Diabetes medicines", "were studied in relation to", "Readmission",
         "The authors discussed insulin use among features influencing their readmission model; this does not estimate a treatment effect."),
    Card("comorbidity", "EJ25", 2, "Comorbidities", "were recorded in", "Diabetes encounters",
         "The study describes comorbidities as part of the available encounter data; it does not establish a causal effect of a particular diagnosis."),
    Card("cohort", "EJ25", 2, "Diabetes encounters", "were used to study", "Readmission",
         "The retrospective analysis used historical diabetes inpatient records to study early hospital readmission."),
    Card("comparison", "N26", 1, "Algorithm comparison", "was controlled when evaluating", "Federation",
         "In the seven-site XGBoost comparison, the reported local-to-federated AUROC change was +0.02 and its confidence interval included zero."),
    Card("federation", "N26", 1, "Federation", "was evaluated for", "Readmission",
         "Nehzati compared readmission models across institutions and distinguished federation effects from changes of algorithm."),
    Card("integrity", "M25", 1, "Update integrity", "is a concern in", "Federation",
         "The IoMT study examined update screening and robust aggregation; those defences were not evaluated in FedMed’s prediction experiment."),
)


def terms(node):
    return [node, *ALIASES[node]]


@lru_cache(maxsize=1)
def index():
    # Only reviewed constants can enter the index. Reject instruction-like
    # material before constructing documents or exposing graph relationships.
    cards = [c for c in CARDS if c.source in SOURCES and c.page > 0
             and c.subject in ALIASES and c.object in ALIASES
             and not screen(" ".join((c.statement, c.relation, c.subject, c.object)))]
    documents = [" ".join([c.statement, *terms(c.subject), *terms(c.object)]) for c in cards]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    latent = TruncatedSVD(n_components=6, random_state=42)
    vectors = normalize(latent.fit_transform(matrix))
    return cards, vectorizer, latent, vectors


def graph():
    cards, *_ = index()
    return {"nodes": sorted({node for c in cards for node in (c.subject, c.object)}),
            "edges": [dict(subject=c.subject, relation=c.relation, object=c.object,
                           citation=f"{c.source} p.{c.page}") for c in cards]}


def retrieve(query, *, patient=False):
    cards, vectorizer, latent, vectors = index()
    query = query.casefold().replace("_", " ")
    seeds = {node for node in ALIASES if any(term.casefold().replace("_", " ") in query for term in terms(node))}
    if patient and not seeds:
        return []
    augmented = " ".join([query, *sorted(seeds)])
    lexical = vectorizer.transform([augmented])
    if not lexical.nnz:
        return []
    cosine = (vectors @ normalize(latent.transform(lexical))[0]).clip(0, 1)
    # Follow reviewed directed edges. Preserve the shortest evidence path.
    paths = {node: [node] for node in sorted(seeds)}
    queue = deque(paths)
    while queue:
        node = queue.popleft()
        if len(paths[node]) >= 3:
            continue
        for c in cards:
            if c.subject == node and c.object not in paths:
                paths[c.object] = [*paths[node], c.object]
                queue.append(c.object)
    ranked = []
    for c, semantic in zip(cards, cosine):
        path = paths.get(c.subject, [])
        if patient and c.subject not in seeds:
            continue
        proximity = 1 / len(path) if path else 0
        score = .65 * float(semantic) + .35 * proximity
        if score < .32:
            continue
        author, doi = SOURCES[c.source]
        ranked.append(dict(id=c.id, statement=c.statement, author=author, doi=doi, page=c.page,
                           path=path + [c.object] if path else [], semantic=round(float(semantic), 3),
                           score=round(score, 3)))
    return sorted(ranked, key=lambda r: (-r["score"], r["id"]))[:3]
