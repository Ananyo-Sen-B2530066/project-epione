"""Constrained local generation: each allowed sentence is true for this result."""
import os

import httpx
from .guardrails import count
from .knowledge import retrieve

LABELS = {
    "number_inpatient": "Prior inpatient visits", "time_in_hospital": "Length of stay",
    "num_medications": "Medication count", "age_midpoint": "Age band",
    "admission_source_id": "Admission source", "diag_1_group": "Primary diagnosis group",
    "diag_2_group": "Secondary diagnosis group", "diag_3_group": "Third diagnosis group",
    "discharge_disposition_id": "Discharge destination", "num_lab_procedures": "Lab procedure count",
}


def summarize(factors):
    import json

    choices = {}
    for i, factor in enumerate(factors[:3]):
        label = LABELS.get(factor["feature"], factor["feature"].replace("_", " ").capitalize())
        delta = factor["contribution"]
        direction, comparison = ("raised", "higher") if delta > 0 else ("lowered", "lower")
        choices[f"factor_{i+1}"] = [
            f"{label} {direction} the model estimate relative to the reference encounters.",
            f"The model assigned a {comparison} estimate in part because of {label.lower()}.",
        ] if abs(delta) > 1e-8 else [f"{label} made no measurable difference here."]
    factor_keys = list(choices)
    evidence = retrieve(" ".join(f["feature"] for f in factors[:3]), patient=True)
    if evidence:
        choices["literature"] = [card["statement"] for card in evidence]
    schema = {"type": "object", "properties": {k: {"type": "string", "enum": v} for k,v in choices.items()},
              "required": list(choices), "additionalProperties": False}
    model = os.getenv("FEDMED_LLM_MODEL", "llama3.2:3b")
    body = dict(model=model, stream=False, format=schema, options={"temperature": 0, "num_predict": 360},
                prompt="Compose a concise, varied plain-language research summary using the fact-checked "
                       "sentences in this schema. Return the patient factors separately from published "
                       "context. Never infer causation or recommend treatment.\n" + json.dumps(schema))
    try:
        with httpx.Client(trust_env=False, timeout=45) as client:
            response = client.post("http://127.0.0.1:11434/api/generate", json=body)
            response.raise_for_status()
        generated = json.loads(response.json()["response"])
        if not isinstance(generated, dict) or generated.keys() != choices.keys() or any(generated.get(k) not in v for k,v in choices.items()):
            raise ValueError("Unsupported statement")
        outcome = "verified_generation"
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        outcome = "provider_unavailable" if isinstance(exc, httpx.HTTPError) else "output_rejected"
        generated = {k: v[0] for k, v in choices.items()}
    count(outcome)
    local = outcome == "verified_generation"
    return dict(source="Local LLM" if local else "Verified template", model=model if local else None,
                text=" ".join(generated[k] for k in factor_keys), security=outcome,
                literature=next((c for c in evidence if c["statement"] == generated.get("literature")), None))
