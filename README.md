# MakanLens-MH — Module 2: AI Portion & Nutrition Estimation

This final application uses **Regression V3 only** for automatic food weight estimation. The V2 research summaries are retained in the Evaluation tab for comparison; the V2 model is not needed or loaded.

## Module workflow

1. Upload a food photograph or use the camera.
2. Student 1's EfficientNetB0 classifier suggests the dish and shows the top three results. Confirm or correct the dish.
3. Module 2's Regression V3 estimates the weight using the image and confirmed food identity. Dish-specific thresholds convert it into Small, Medium or Large.
4. Review the portion or enter the measured edible weight. The default method uses the reference weight for the confirmed portion category; continuous AI weight is also available.
5. Estimate nutrients using the database: estimated nutrient = reference nutrient × selected weight / reference serving weight.
6. Confirm the meal and export the session log (CSV) or latest meal (JSON) for Modules 3 and 4.

Food recognition covers 17 classes. Automatic V3 estimation supports the 16 foods in its training configuration. Bak Kut Teh has no trained V3 weight estimate; use manual portion or measured weight.

## Required project structure

```text
MakanLens_Module2_Final/
├── app.py
├── portion_estimator.py
├── nutrition_estimator.py
├── integration_example.py
├── test_integration.py
├── nutrition_database.csv
├── class_names.txt
├── efficientnetb0_model.keras
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── regression_v3/
│       ├── weight_regression_v3.keras
│       ├── weight_regression_v3_config.json
│       ├── regression_v3_food_mapping.json
│       ├── regression_v3_food_classes.txt
│       ├── regression_v3_baseline_weights.json
│       └── portion_thresholds_v3.json
└── evaluation/
    ├── weight_regression_v3_test/
    ├── portion_categorisation_v3/
    ├── nutrition_estimation_v3/
    ├── weight_regression_v2_test/
    ├── portion_categorisation_v2/
    └── nutrition_estimation_v2/
```

The evaluation folders are optional for inference. The app displays the available report tables and charts. The supplied .gitignore permits only the aggregate report files used by the dashboard, not raw predictions, source paths or demonstration photographs. The full experiment archive should remain in the original training project. Do not commit private/restricted food images, raw logs or virtual environments. Check redistribution permissions for all models and reports before sharing.

Keep class_names.txt in the recognition model's original class order. Do not replace the V3 model configuration, mapping or thresholds with V2 files. Trained .keras files are required locally; they are not in the source-update ZIP.

## Run on Windows (PowerShell)

Use Python 3.12 (the project laptop used 3.12.10). TensorFlow and Streamlit are pinned to the versions successfully imported on that laptop; other dependencies are resolved by pip. This is not a complete lockfile.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python test_integration.py --logic-only
python test_integration.py
python -m streamlit run app.py
```

If activation is blocked, run the same commands with .\.venv\Scripts\python.exe in place of python.

Open the local address printed by Streamlit. The smoke test loads both trained models and checks the expected inputs and outputs but does not assess accuracy. It uses a synthetic image unless a photo is supplied. Example for a held-out photograph, with the known dish selected:

```powershell
python test_integration.py --photo "C:\path\to\nasi_lemak_R03_450g_02.JPG" --food nasi_lemak
```

The optional --food override tests portion regression conditional on the correct dish, not full image recognition. The selected demo image is a previously evaluated successful image, not an independent accuracy result.

## Integration with Modules 3 and 4

The user can export makanlens_latest_meal.json and makanlens_meal_log.csv from the Meal log & integration tab. Existing fields such as food_key, food_name, portion, serving_g_estimate and calories_kcal are preserved. Additional fields identify the estimation method, original AI estimates, the model version and the provisional nutrition reference status.

Module 2 is a Streamlit application, not a REST API. Teammates can use the Python helpers directly (PortionRules.predict and estimate_nutrition), or read the exported JSON/CSV. The session log is not a permanent database. Review or remove original image filenames before sharing meal logs.

## Evaluation

Training data for the deployed model: 144 images (16 source groups, 16 foods); validation: 9 images (one group); test: 18 images (two groups, six physical portions with three views each). The full manually collected dataset has 171 images. The V2/V3 comparison below uses exactly the same 18 manual test images, assuming the dish label is correct.

| Metric | V2 | V3 |
| --- | ---: | ---: |
| Weight MAE (g) | 117.05 | 98.89 |
| Weight RMSE (g) | 141.20 | 117.24 |
| Weight MAPE (%) | 43.49 | 44.01 |
| Portion accuracy (%) | 50.00 | 61.11 |
| Large recall (%) | 0.00 | 83.33 |
| Small recall (%) | 50.00 | 16.67 |
| Portion-based calorie MAE (kcal) | 149.40 | 124.40 |

Lower MAE, RMSE and MAPE are better. Higher accuracy and recall are better. The final V3 choice is exploratory, not proof of generalisation across all supported classes. The two test foods were Char Kway Teow and Nasi Lemak. V3 improved absolute weight errors and Large detection but performed worse on Small recall and slightly worse on weight MAPE. Do not claim V3 is more accurate on every metric or all foods.

For the Evaluate your CSV option, provide matching actual_calories/estimated_calories columns, or matching actual/estimated pairs for protein, carbs, fat or weight. Invalid values are excluded and counted; zero reference values are excluded from MAPE.

## Model preprocessing

Recognition retains the original RGB 224 × 224 resize with float32 0–255 pixels. Confirm that it matches the recognition model training pipeline. Regression uses EXIF orientation correction, RGB, aspect-ratio-preserving bilinear padding to 224 × 224 with black pixels and float32 0–255 values (no second division by 255). It also takes the confirmed food identity as a 16-element one-hot vector. The normalised output is multiplied by the matching V3 training reference weight.

## Limitations

- Weight and nutrient results are estimates, not direct measurements.
- The training set is small; most dishes have only one restaurant group and lack independent validation/test coverage. Photo angles of the same physical portion are not independent meals.
- Nutrition database values are provisional. Reference-based nutrient error measures the effect of weight/portion prediction, not actual laboratory-measured nutrient accuracy.
- Satay with or without sauce, bones, accompaniments and liquid volume versus edible mass must be verified consistently.
- The user should review every prediction; Small portions are particularly unreliable in the current model.
- For educational prototype use only, not clinical or dietary decision-making.

## GitHub sharing

Include the required application files and final V3 model/configuration. Keep V2 model checkpoints, training datasets, private files and local environments out of the repository. Retain archived V2 report summaries if useful for academic comparison. Use git status to verify what is being committed.
