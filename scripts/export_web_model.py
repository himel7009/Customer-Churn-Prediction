"""
Export the champion model as JSON for the browser demo at
https://himel7009.github.io/demos/churn/

Usage: python scripts/export_web_model.py path/to/demos/churn/model.json
"""
import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BEST_MODEL_PATH, CATEGORIES, TARGET_COL  # noqa: E402
from src.data_loader import load_bank_data  # noqa: E402
from src.features import FeaturePipeline  # noqa: E402


def export(out_path: Path) -> None:
    pipeline = FeaturePipeline().load()
    model = joblib.load(BEST_MODEL_PATH)
    raw = json.loads(model.get_booster().save_raw("json"))["learner"]
    base = float(str(raw["learner_model_param"]["base_score"]).strip("[]"))

    trees = [
        {
            "f": tree["split_indices"],
            "l": tree["left_children"],
            "r": tree["right_children"],
            "v": tree["split_conditions"],  # split value, or the score at a leaf
            "d": tree["default_left"],
        }
        for tree in raw["gradient_booster"]["model"]["trees"]
    ]

    # Real customers with their Python scores, so the page's maths can be tested
    sample = load_bank_data().sample(200, random_state=7).drop(columns=[TARGET_COL])
    sample = sample.drop(columns=["RowNumber", "CustomerId", "Surname"])
    scores = model.predict_proba(pipeline.transform(sample)[0])[:, 1]

    out_path.write_text(json.dumps({
        "features": pipeline.feature_names,
        "categories": CATEGORIES,
        "base": base,
        "trees": trees,
    }, separators=(",", ":")))
    out_path.with_name("parity.json").write_text(json.dumps([
        {**row, "expected": round(float(p), 6)}
        for row, p in zip(sample.to_dict("records"), scores)
    ], separators=(",", ":")))
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB, {len(trees)} trees)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    export(Path(sys.argv[1]))
