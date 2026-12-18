"""Inference and portion rules for the MakanLens V3 model."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PORTIONS = ("Small", "Medium", "Large")
MANUAL_FACTORS = dict(zip(PORTIONS, (0.75, 1.0, 1.5)))


def positive(value, description="Weight"):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{description} must be finite and positive.")
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def prepare_regression_image(image, size=224):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR,
                         color=(0, 0, 0), centering=(0.5, 0.5))
    return np.asarray(image, dtype=np.float32)[None, ...]


def prepare_recognition_image(image):
    # Retain student 1's original resize and raw 0–255 pixel convention.
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    return np.asarray(image, dtype=np.float32)[None, ...]


def recognise(image, model, labels):
    probabilities = np.asarray(model.predict(prepare_recognition_image(image), verbose=0))
    if probabilities.shape != (1, len(labels)) or not np.isfinite(probabilities).all():
        raise ValueError("Unexpected recognition output.")
    p = probabilities[0].astype(float)
    if np.any(p < 0) or np.any(p > 1) or not np.isclose(p.sum(), 1, atol=0.03):
        p = np.exp(p - p.max())
    if p.sum() <= 0:
        raise ValueError("Invalid recognition scores.")
    p /= p.sum()
    return [(labels[i], float(p[i])) for i in np.argsort(p)[::-1][:3]]


class PortionRules:
    def __init__(self, directory, version="v3"):
        self.directory = Path(directory)
        if version != "v3":
            raise ValueError("This release supports only Regression V3.")
        self.version = "v3"
        self.config = read_json(self.directory / f"weight_regression_{self.version}_config.json")
        self.mapping = read_json(self.directory / f"regression_{self.version}_food_mapping.json")
        self.thresholds = read_json(self.directory / f"portion_thresholds_{self.version}.json")["thresholds"]
        self.references = self.config["reference_weights_g"]
        self.size = int(self.config["image_size"])
        keys = set(self.mapping)
        if (self.mapping != self.config["food_mapping"]
                or sorted(self.mapping.values()) != list(range(16))
                or len(self.mapping) != 16
                or set(self.references) != keys or set(self.thresholds) != keys
                or list(self.config["food_classes"]) != sorted(self.mapping, key=self.mapping.get)
                or self.config["inputs"] != {"food_image": [224, 224, 3], "food_identity": [16]}
                or self.size != 224
                or self.config.get("output") != "normalised_weight"
                or self.config.get("dataset_source") != "Manual Malaysian dataset only"
                or self.config.get("preprocessing", {}).get("pixel_range") != [0, 255]):
            raise ValueError("Model configuration, food mapping or thresholds do not match.")
        for name in keys:
            positive(self.references[name], "Reference weight")
            t = self.thresholds[name]
            ordered = [positive(t[k]) for k in ("small_reference_g", "small_medium_boundary_g",
                        "medium_reference_g", "medium_large_boundary_g", "large_reference_g")]
            if not all(a < b for a, b in zip(ordered, ordered[1:])):
                raise ValueError(f"Invalid portion thresholds for {name}")

    def supported(self, food):
        return food in self.mapping

    def portion_weights(self, food, standard_g):
        if self.supported(food):
            return {p: float(self.thresholds[food][p.lower() + "_reference_g"]) for p in PORTIONS}
        # Manual-only fallback, not a learned or official serving standard.
        return {p: positive(standard_g) * MANUAL_FACTORS[p] for p in PORTIONS}

    def classify(self, food, weight_g, standard_g=None):
        weight_g = positive(weight_g)
        if self.supported(food):
            t = self.thresholds[food]
            lower, upper = t["small_medium_boundary_g"], t["medium_large_boundary_g"]
        else:
            w = self.portion_weights(food, standard_g)
            lower = (w["Small"] + w["Medium"]) / 2
            upper = (w["Medium"] + w["Large"]) / 2
        return "Small" if weight_g < lower else "Medium" if weight_g < upper else "Large"

    def validate_model(self, model):
        inputs = {t.name.split(":")[0].split("/")[-1]: tuple(t.shape[1:]) for t in model.inputs}
        expected = {k: tuple(v) for k, v in self.config["inputs"].items()}
        if inputs != expected:
            raise ValueError(f"Unexpected regression input names or shapes: {inputs}; expected {expected}")
        shape = tuple(model.output_shape)
        if len(shape) not in (1, 2) or (len(shape) == 2 and shape[-1] != 1):
            raise ValueError(f"Regression output must contain one weight per image, got {shape}")

    def predict(self, image, food, model):
        if not self.supported(food):
            raise ValueError(f"{food} has no trained automatic weight model.")
        batch = prepare_regression_image(image, self.size)
        identity = np.zeros((1, len(self.mapping)), dtype=np.float32)
        identity[0, self.mapping[food]] = 1.0
        raw = np.asarray(model.predict({"food_image": batch, "food_identity": identity}, verbose=0))
        if raw.size != 1:
            raise ValueError("Expected one normalised weight.")
        weight = positive(float(raw.reshape(-1)[0]) * self.references[food], "Predicted weight")
        return {"weight_g": weight, "portion": self.classify(food, weight)}
