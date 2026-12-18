"""Run on the user's PC to verify actual models, configuration and nutrition CSV.

Use --logic-only for model-free checks (configuration files still required).
Use --photo PATH for a real photograph; --food FOOD_KEY optionally overrides
the recognition result for the regression smoke test.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from nutrition_estimator import compare, estimate_nutrition, evaluate_csv, load_database
from portion_estimator import PortionRules, prepare_recognition_image, prepare_regression_image, recognise

ROOT = Path(__file__).resolve().parent


class MockRegression:
    def predict(self, inputs, verbose=0):
        assert set(inputs) == {"food_image", "food_identity"}
        assert inputs["food_image"].shape == (1, 224, 224, 3)
        assert inputs["food_identity"].shape == (1, 16)
        assert inputs["food_image"].dtype == np.float32
        assert inputs["food_identity"][0, 9] == 1
        assert inputs["food_identity"].sum() == 1
        return np.array([[1.0]])


class MockRecognition:
    def predict(self, x, verbose=0):
        assert x.shape == (1, 224, 224, 3)
        assert x.dtype == np.float32
        return np.array([[0.1, 0.7, 0.2]])


def logic_tests(directory):
    r = PortionRules(directory)
    image = Image.new("RGB", (320, 160), (255, 100, 50))
    x = prepare_regression_image(image)
    assert x.shape == (1, 224, 224, 3)
    assert x[0, 0, 0].sum() == 0  # black padding
    assert x.max() == 255  # no second normalisation
    assert prepare_recognition_image(image).max() == 255
    assert recognise(image, MockRecognition(), ["a", "b", "c"])[0][0] == "b"
    assert len(r.mapping) == 16 and not r.supported("bak_kut_teh")
    assert r.version == "v3"
    assert r.references["satay"] == 60.0
    assert r.references["burger"] == 200.0
    assert r.references["roti_canai"] == 100.0
    assert r.references["nasi_lemak"] == 300.0
    try:
        PortionRules(directory, "v2")
    except ValueError:
        pass
    else:
        raise AssertionError("V2 must not be loaded in the final release.")
    for food in r.mapping:
        refs = r.portion_weights(food, 1)
        assert all(r.classify(food, refs[p]) == p for p in ("Small", "Medium", "Large"))
    assert r.classify("Char_Kway_Teow", 299.9) == "Small"
    assert r.classify("Char_Kway_Teow", 300) == "Medium"
    assert r.classify("Char_Kway_Teow", 500) == "Large"
    assert r.portion_weights("bak_kut_teh", 450) == {"Small": 337.5, "Medium": 450.0, "Large": 675.0}
    assert r.predict(image, "nasi_lemak", MockRegression()) == {"weight_g": 300.0, "portion": "Medium"}
    # Fixture from the starter database, not a verified nutritional reference.
    row = {"serving_g": 400, "calories_kcal": 600, "protein_g": 20, "carbs_g": 80, "fat_g": 24}
    factor, n = estimate_nutrition(row, 300)
    assert factor == 0.75 and n == {"calories_kcal": 450, "protein_g": 15, "carbs_g": 60, "fat_g": 18}
    result = compare([100, 200, 0], [90, 220, 10])
    assert np.isclose(result["MAE"], 40 / 3)
    assert np.isclose(result["RMSE"], np.sqrt(600 / 3))
    assert np.isclose(result["MAPE (%)"], 10) and result["MAPE N"] == 2
    assert np.isnan(compare([0], [1])["MAPE (%)"])
    frame = pd.DataFrame({"actual_calories": [100, 0, "unknown"], "estimated_calories": [90, 5, 1]})
    report = evaluate_csv(frame)
    assert report.iloc[0]["N"] == 2 and report.iloc[0]["Excluded rows"] == 1
    print("Logic tests PASSED: preprocessing, one-hot mapping, thresholds, manual fallback, nutrition, MAE/RMSE/MAPE.")
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logic-only", action="store_true")
    parser.add_argument("--config-dir", type=Path, default=None)
    parser.add_argument("--version", choices=["v3"], default="v3")
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--food")
    args = parser.parse_args()
    args.config_dir = args.config_dir or ROOT / "models" / "regression_v3"
    r = logic_tests(args.config_dir)
    if args.logic_only:
        return
    import tensorflow as tf
    db = load_database(ROOT / "nutrition_database.csv")
    labels = (ROOT / "class_names.txt").read_text(encoding="utf-8-sig").splitlines()
    labels = [x.strip() for x in labels if x.strip()]
    assert len(labels) == 17 and set(labels) == set(r.mapping) | {"bak_kut_teh"}
    assert set(labels).issubset(set(db["food_key"]))
    recognition = tf.keras.models.load_model(ROOT / "efficientnetb0_model.keras", compile=False)
    assert recognition.output_shape[-1] == len(labels)
    regression = tf.keras.models.load_model(args.config_dir / "weight_regression_v3.keras", compile=False)
    r.validate_model(regression)
    image = Image.open(args.photo) if args.photo else Image.new("RGB", (320, 240), "gray")
    scores = recognise(image, recognition, labels)
    print("Recognition model loaded; top score:", scores[0])
    food = args.food or (scores[0][0] if args.photo else "nasi_lemak")
    if food not in labels:
        raise ValueError(f"Unknown food: {food}")
    if r.supported(food):
        ai = r.predict(image, food, regression)
        print(f"{args.version.upper()} estimated weight and portion:", ai)
        chosen_weight = r.portion_weights(food, 1)[ai["portion"]]
    else:
        row = db.loc[db["food_key"] == food].iloc[0]
        chosen_weight = float(row["serving_g"])
        print("Manual-only fallback:", food)
    row = db.loc[db["food_key"] == food].iloc[0]
    print("Nutrition calculation:", estimate_nutrition(row, chosen_weight)[1])
    print("Real-model smoke test PASSED. This tests execution, not accuracy.")
    if not args.photo:
        print("The synthetic image is only for checking model shapes; ignore the predicted food and weight.")


if __name__ == "__main__":
    main()
