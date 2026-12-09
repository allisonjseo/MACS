"""Run the deployed DINOv3 estimator on the 319 synthetic scenes (inputs for the simulated pilot)."""
import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from webapp.model import MODELS, Estimator, pick_device  # noqa: E402

root = Path(__file__).resolve().parents[2]
data = root / "data/food_scene_eval_v1/food_scene_eval_v1"
manifest = json.loads((data / "manifest.json").read_text())
spec = next(m for m in MODELS if m.key == "dino") if isinstance(MODELS, list) else MODELS["dino"]
est = Estimator(spec, pick_device())
out = Path(__file__).with_name("scene_predictions.csv")
rows = []
for e in manifest["entries"]:
    p = data / e["files"]["synthetic_image"]
    if not p.exists():
        continue
    r = est.predict(p.read_bytes())
    rows.append({"scene_id": e["id"], "label_kcal": round(e["nutrition5k_reference_calories_kcal"], 1),
                 "best_guess_kcal": round(r["best_guess_kcal"], 1), "log_kcal": round(r["log_kcal"], 1)})
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows), "scenes ->", out)
