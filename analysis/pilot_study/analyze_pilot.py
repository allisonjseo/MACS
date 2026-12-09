"""Analyze responses from the Meal Estimate Study (website trust-ranking pilot).

Input: a JSON array of participant documents exported from the study page's
database (responses/<participant>), e.g. analysis/pilot_study/responses.json.
Only completed participants (done == true) are analyzed.

Usage: python analyze_pilot.py responses.json
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

ALPHA, POWER, MIN_EFFECT, MEALS, ICC_FLOOR = 0.05, 0.80, 0.60, 10, 0.10
rng = np.random.default_rng(718)

docs = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("responses.json")).read_text())
docs = [d for d in docs if d.get("done") and len(d.get("answers", [])) == MEALS]
if not docs:
    sys.exit("No completed responses yet.")

rows = [(i, a) for i, d in enumerate(docs) for a in d["answers"]]
g = np.array([i for i, _ in rows])
k = len(docs)
model_over_random = np.array([a["rank"]["model"] < a["rank"]["random"] for _, a in rows], float)
model_over_label = np.array([a["rank"]["model"] < a["rank"]["label"] for _, a in rows], float)
label_over_random = np.array([a["rank"]["label"] < a["rank"]["random"] for _, a in rows], float)
model_first = np.array([a["rank"]["model"] == 1 for _, a in rows], float)

def cluster_ci(v, B=10000):
    groups = [v[g == c] for c in range(k)]
    stats = [np.concatenate([groups[c] for c in rng.integers(0, k, k)]).mean() for _ in range(B)]
    return [round(float(x), 3) for x in np.percentile(stats, [2.5, 97.5])]

def icc(v):  # one-way ANOVA estimator with equal cluster sizes
    means = np.array([v[g == c].mean() for c in range(k)])
    msb = MEALS * ((means - v.mean()) ** 2).sum() / max(k - 1, 1)
    msw = sum(((v[g == c] - means[c]) ** 2).sum() for c in range(k)) / (k * (MEALS - 1))
    denom = msb + (MEALS - 1) * msw
    return max(0.0, (msb - msw) / denom) if denom > 0 else 0.0

def n_rankings(p1):
    za, zb = norm.ppf(1 - ALPHA / 2), norm.ppf(POWER)
    return ((za * 0.5 + zb * math.sqrt(p1 * (1 - p1))) / (p1 - 0.5)) ** 2

p_hat, rho = float(model_over_random.mean()), icc(model_over_random)
rho_plan = max(rho, ICC_FLOOR)
deff = 1 + (MEALS - 1) * rho_plan
plan = {}
for name, p1 in (("pilot_estimate", p_hat), ("minimum_effect", MIN_EFFECT)):
    if abs(p1 - 0.5) < 1e-9:
        plan[name] = "effect is zero; not computable"
        continue
    n = n_rankings(p1)
    plan[name] = {"p1": round(p1, 3), "independent_rankings": math.ceil(n),
                  "rankings_after_design_effect": math.ceil(n * deff),
                  "participants": math.ceil(n * deff / MEALS)}

use = [d["would_use"] for d in docs]
summary = {
    "participants": k,
    "rankings": len(rows),
    "primary_model_above_random": round(p_hat, 3), "primary_ci95": cluster_ci(model_over_random),
    "model_above_label": round(float(model_over_label.mean()), 3), "model_above_label_ci95": cluster_ci(model_over_label),
    "label_above_random": round(float(label_over_random.mean()), 3),
    "model_ranked_first": round(float(model_first.mean()), 3),
    "mean_trust_1to7": round(float(np.mean([d["trust"] for d in docs])), 2),
    "would_use": {v: use.count(v) for v in ("yes", "maybe", "no")},
    "median_seconds_per_meal": round(float(np.median([a["ms"] for _, a in rows])) / 1000, 1),
    "icc_observed": round(rho, 3), "icc_planning": round(rho_plan, 3), "design_effect": round(deff, 2),
    "power_plan": plan,
    "comments": [d["comment"] for d in docs if d.get("comment")],
}
out = Path(__file__).with_name("pilot_summary.json")
out.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
