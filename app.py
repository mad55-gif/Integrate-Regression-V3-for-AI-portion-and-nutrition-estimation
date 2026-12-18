"""MakanLens Module 2 — AI-assisted portion and nutrition estimation."""
import hashlib
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from nutrition_estimator import CORE, estimate_nutrition, evaluate_csv, load_database
from portion_estimator import PORTIONS, PortionRules, recognise

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "regression_v3"
EVAL = ROOT / "evaluation"

st.set_page_config(page_title="MakanLens-MH | Module 2", page_icon="🍽️", layout="wide")
st.title("MakanLens-MH")
st.caption("Module 2 — AI-assisted Malaysian food portion and nutrition estimation")
st.warning("Research prototype. A photo provides an estimate, not a measurement of mass, calories or actual ingredients. Review the food, portion and reference data before saving.")


@st.cache_data
def database():
    return load_database(ROOT / "nutrition_database.csv")


@st.cache_resource
def rules():
    return PortionRules(MODEL_DIR)


@st.cache_resource
def recognition_model():
    import tensorflow as tf
    labels = [x.strip() for x in (ROOT / "class_names.txt").read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    model = tf.keras.models.load_model(ROOT / "efficientnetb0_model.keras", compile=False)
    if len(labels) != 17 or len(set(labels)) != 17 or int(model.output_shape[-1]) != len(labels):
        raise ValueError("The food recognition model and class_names.txt do not match.")
    return model, labels


@st.cache_resource
def regression_model():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_DIR / "weight_regression_v3.keras", compile=False)
    rules().validate_model(model)
    return model


def photo(data):
    with Image.open(io.BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@st.cache_data(show_spinner=False, max_entries=30)
def predict_dish(data):
    model, labels = recognition_model()
    return recognise(photo(data), model, labels)


@st.cache_data(show_spinner=False, max_entries=60)
def predict_portion(data, food):
    return rules().predict(photo(data), food, regression_model())


def show_nutrients(values):
    cols = st.columns(4)
    for col, name, key, unit in zip(cols, ("Calories", "Protein", "Carbohydrates", "Fat"), CORE, ("kcal", "g", "g", "g")):
        col.metric(name, f"{values[key]:.1f} {unit}")
    extra = [(name, values[key], unit) for name, key, unit in
             (("Fibre", "fibre_g", "g"), ("Sugar", "sugar_g", "g"), ("Sodium", "sodium_mg", "mg")) if key in values]
    if extra:
        for col, (name, value, unit) in zip(st.columns(len(extra)), extra):
            col.metric(name, f"{value:.1f} {unit}")


def report_table(folder, filename, title):
    path = EVAL / folder / filename
    if not path.is_file():
        st.caption(f"Report not yet copied: {folder}/{filename}")
        return
    try:
        df = pd.read_csv(path)
        st.markdown("#### " + title)
        st.dataframe(df, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", path.read_bytes(), filename, "text/csv", key=f"report:{folder}/{filename}")
    except Exception as exc:
        st.warning(f"Could not read {filename}: {exc}")


def report_image(folder, filename, caption):
    path = EVAL / folder / filename
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)


if "meal_log" not in st.session_state:
    st.session_state.meal_log = []

try:
    db = database()
    r = rules()
    st.sidebar.subheader("Portion estimation model")
    st.sidebar.caption("Regression V3 — manually collected Malaysian food images. V2 is retained only in archived evaluation reports.")
except Exception as exc:
    st.error(f"Configuration/database error: {exc}")
    st.info("Check nutrition_database.csv and the three configuration JSON files in models/regression_v3/.")
    st.stop()

keys = db["food_key"].tolist()
names = dict(zip(keys, db["food_name"]))
if not set(r.mapping).issubset(keys) or "bak_kut_teh" not in keys:
    st.error("Nutrition database is missing required model food keys.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Recognise & estimate", "Nutrition database", "Evaluation", "Meal log & integration"])

with tab1:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        source = st.radio("Image source", ["Upload photo", "Take a photo"], horizontal=True)
        upload = (st.file_uploader("Food photograph", type=["jpg", "jpeg", "png"], key="food_upload")
                  if source == "Upload photo" else st.camera_input("Take a picture of the food", key="food_camera"))
        data = upload.getvalue() if upload is not None else None
        if data:
            try:
                image = photo(data)
                st.image(image, caption="Selected food photograph", use_container_width=True)
            except Exception as exc:
                st.error(f"Cannot open image: {exc}")
                data = None
        else:
            st.caption("Choose an existing photo or enable your browser's camera.")
    with right:
        if data:
            token = hashlib.sha256(data).hexdigest()
            predictions = []
            try:
                with st.spinner("Recognising the dish..."):
                    predictions = predict_dish(data)
            except Exception as exc:
                st.warning(f"Recognition unavailable. Select the dish manually. ({exc})")
            predicted_key, confidence = predictions[0] if predictions else (None, None)
            if predictions:
                a, b = st.columns(2)
                a.metric("Recognised dish", names.get(predicted_key, predicted_key))
                b.metric("Recognition confidence", f"{confidence * 100:.1f}%")
                threshold = st.slider("Low-confidence warning threshold", 0.0, 1.0, 0.50, 0.05)
                if confidence < threshold:
                    st.warning("Low recognition confidence. Check the dish carefully.")
                with st.expander("Top three predictions"):
                    st.dataframe(pd.DataFrame([{"Food": names.get(k, k), "Score (%)": round(v*100, 2)} for k, v in predictions]), hide_index=True)
            # A new photo gets a new selection state, so an old correction cannot leak into it.
            options = [None] + keys
            selected_key = st.selectbox("Confirm or correct the dish", options,
                index=options.index(predicted_key) if predicted_key in keys else 0,
                format_func=lambda k: names[k] if k is not None else "Select a dish",
                key=f"dish:{token}")
            if selected_key is not None:
                row = db.loc[db["food_key"] == selected_key].iloc[0]
                serving = float(row["serving_g"])
                form_key = f"{token}:{selected_key}:v3"
                refs = r.portion_weights(selected_key, serving)
                ai = None
                if r.supported(selected_key):
                    try:
                        with st.spinner("Estimating portion size..."):
                            ai = predict_portion(data, selected_key)
                    except Exception as exc:
                        st.warning(f"Automatic portion estimation unavailable. Use manual input. ({exc})")
                else:
                    st.info("Bak Kut Teh has no trained automatic weight model. Use a manual portion or enter its measured weight.")
                if ai:
                    a, b = st.columns(2)
                    a.metric("AI estimated mass", f"{ai['weight_g']:.0f} g")
                    b.metric("AI portion", ai["portion"])
                    st.warning("V3 often overestimates Small portions. Review or correct the portion before saving.")
                    st.caption("Experimental estimate conditioned on the dish. The model has no calibrated weight-confidence score.")
                st.dataframe(pd.DataFrame([{"Portion": p, "Reference mass (g)": refs[p]} for p in PORTIONS]), hide_index=True, use_container_width=True)
                st.caption("Dish-specific collection-protocol reference masses." if r.supported(selected_key) else "Manual fallback uses 0.75×, 1× and 1.5× the database serving. Not trained thresholds.")
                methods = (["Portion category (review and confirm)", "AI estimated mass", "Enter weight manually"] if ai else
                           ["Manual portion category", "Enter weight manually"])
                method = st.radio("Nutrition calculation method", methods, key=f"method:{form_key}")
                if method == "AI estimated mass":
                    weight = ai["weight_g"]
                    portion = ai["portion"]
                    method_key = "ai_continuous_weight"
                elif method == "Enter weight manually":
                    weight = st.number_input("Edible food mass in grams (exclude plate/packaging)", min_value=0.1,
                        value=float(round(ai["weight_g"], 1)) if ai and ai["weight_g"] >= 0.1 else refs["Medium"],
                        step=1.0, key=f"weight:{form_key}")
                    portion = r.classify(selected_key, weight, serving)
                    method_key = "manual_weight"
                else:
                    portion = st.radio("Review or change the portion", PORTIONS, horizontal=True,
                        index=PORTIONS.index(ai["portion"]) if ai else 1, key=f"portion:{form_key}")
                    weight = refs[portion]
                    method_key = ("ai_portion_reference" if ai and portion == ai["portion"] else
                                  "manual_portion_reference")
                multiplier, nutrients = estimate_nutrition(row, weight)
                st.subheader("Estimated nutritional intake")
                st.write(f"**{portion}** · **{weight:.1f} g** used for calculation · {multiplier:.2f} × database serving")
                show_nutrients(nutrients)
                st.caption(f"Database reference: {row['serving_description']} ({serving:g} g). Values are provisional and recipe-dependent.")
                if selected_key == "satay":
                    st.warning("Satay database reference includes sauce; your training photos and actual intake may exclude it. Nutrition may not be comparable.")
                if selected_key in ("roti_canai", "ayam_goreng"):
                    st.caption("Use the edible mass and ensure bones, accompaniments and serving definitions match the reference.")
                if selected_key == "teh_tarik":
                    st.caption("Weight is in grams, not millilitres. Volume-to-mass equivalence is not assumed.")
                if not ai:
                    st.caption("This estimate uses manual input; no automatic portion has been predicted.")
                meal_type = st.selectbox("Meal type", ["Breakfast", "Lunch", "Dinner", "Snack"])
                meal_date = st.date_input("Meal date", date.today())
                st.caption("Pressing the button confirms the displayed dish and calculation inputs.")
                if st.button("Confirm & add meal", type="primary", use_container_width=True):
                    record = {"date": meal_date.isoformat(), "meal_type": meal_type,
                        "food_key": selected_key, "food_name": names[selected_key], "portion": portion,
                        "portion_multiplier": float(multiplier), "serving_g_estimate": float(weight),
                        **nutrients, "ai_predicted_food": predicted_key, "ai_confidence": confidence,
                        "image_filename": upload.name, "estimation_method": method_key,
                        "input_source": "camera" if source == "Take a photo" else "upload",
                        "ai_estimated_weight_g": ai["weight_g"] if ai else None,
                        "ai_estimated_portion": ai["portion"] if ai else None,
                        "portion_category": portion, "reference_serving_g": serving,
                        "nutrition_reference_status": "provisional", "portion_model": "weight_regression_v3" if ai else None}
                    st.session_state.meal_log.append(record)
                    st.success("Meal added. Export the record from Meal log & integration.")

with tab2:
    st.subheader("Malaysian food nutrition database")
    st.warning("The supplied nutrition values have not been independently verified. Check sources, recipe descriptions and edible serving units before formal research reporting. Missing optional nutrients are not interpreted as zero.")
    st.dataframe(db, hide_index=True, use_container_width=True)
    st.download_button("Download nutrition database", db.to_csv(index=False).encode("utf-8-sig"),
                       "makanlens_nutrition_database.csv", "text/csv")
    st.subheader("Portion reference masses")
    ref_table = pd.DataFrame([{"Food": names[k], **r.portion_weights(k, float(db.loc[db["food_key"] == k, "serving_g"].iloc[0])),
         "Automatic V3": r.supported(k)} for k in keys])
    st.dataframe(ref_table, hide_index=True, use_container_width=True)
    st.caption("Masses in grams. These are project-specific collection references, not official dietary serving recommendations.")

with tab3:
    st.subheader("Saved research evaluation")
    st.caption("Displays archived V2 and V3 results, not an accuracy estimate for the photo currently uploaded.")
    st.info("The common manual test comprises 18 images of six portions from two held-out restaurant groups (two foods). The archived V2 full test additionally includes 97 external images. Compare V2 and V3 on the common manual subset only; external food proxies and serving definitions may differ.")
    report_version = st.radio("Archived report set", ["V3 vs V2 — common manual test", "V2 — archived full evaluation"], horizontal=True)
    section = st.radio("Evaluation type", ["Weight regression", "Portion categorisation", "Nutrition estimation", "Evaluate your CSV"], horizontal=True)
    if report_version.startswith("V3") and section != "Evaluate your CSV":
        st.info("Exploratory comparison: 18 images, two held-out dishes, six physical portions. Known food labels; not end-to-end accuracy. The final application choice uses this exploratory comparison, so an additional independent test set is required.")
        if section == "Weight regression":
            f = "weight_regression_v3_test"
            report_table(f, "test_model_comparison.csv", "Common manual test — weight errors")
            report_table(f, "test_physical_portion_metrics.csv", "Physical portions — three views averaged")
            report_image(f, "test_mae_comparison.png", "Weight MAE comparison")
            report_image(f, "test_actual_vs_predicted.png", "Actual versus predicted weight")
        elif section == "Portion categorisation":
            f = "portion_categorisation_v3"
            report_table(f, "image_level_comparison.csv", "Individual image classification")
            report_table(f, "physical_portion_level_comparison.csv", "Physical portion classification")
            report_image(f, "image_level_accuracy_comparison.png", "Accuracy comparison")
            report_image(f, "image_level_recall_comparison.png", "Recall by portion")
            report_image(f, "image_level_regression_v3_confusion_matrix.png", "V3 confusion matrix")
        elif section == "Nutrition estimation":
            f = "nutrition_estimation_v3"
            report_table(f, "model_nutrition_comparison.csv", "Nutrition method comparison")
            report_table(f, "nutrition_evaluation_summary.csv", "Nutrition evaluation summary")
            for metric in ("calorie_MAE", "protein_MAE", "carbs_MAE", "fat_MAE", "MAPE_percent"):
                report_image(f, f"image_level_{metric}.png", metric)
            st.warning("V3 portion estimation lowers absolute errors but V2 portion estimation has lower MAPE. Reference nutrition is database-derived, not laboratory measured.")
    elif section == "Weight regression":
        f = "weight_regression_v2_test"
        report_table(f, "test_model_comparison.csv", "Full test: baseline versus V2")
        report_table(f, "new_manual_model_comparison.csv", "New manual Malaysian test")
        report_table(f, "test_subset_summary.csv", "Test subsets")
        report_table(f, "v1_vs_v2_common_test.csv", "V1 vs V2 on the same 97 images")
        report_image(f, "test_actual_vs_predicted.png", "Actual versus predicted weight — full test")
        st.caption("MAE and RMSE are in grams; MAPE is a percentage error. Repeated views are not independent meals.")
    elif section == "Portion categorisation":
        f = "portion_categorisation_v2"
        report_table(f, "portion_evaluation_summary.csv", "Portion accuracy by test subset")
        report_table(f, "manual_test_comparison.csv", "Independent manual-image results")
        report_image(f, "manual_test_regression_v2_confusion_matrix.png", "Manual test confusion matrix")
        st.caption("Manual results are the primary portion comparison. The external set uses weight-derived labels and has no Large target examples.")
    elif section == "Nutrition estimation":
        f = "nutrition_estimation_v2"
        report_table(f, "nutrition_evaluation_summary.csv", "Nutrition evaluation summary")
        report_table(f, "manual_test_metrics.csv", "Manual test nutrient MAE, RMSE and MAPE")
        report_table(f, "manual_portion_level_metrics.csv", "Physical-portion level nutrient errors")
        report_table(f, "full_test_metrics.csv", "Full test nutrient errors")
        report_image(f, "manual_test_calories_kcal_mae.png", "Manual test: calorie MAE")
        st.warning("Reference-derived nutrition is not laboratory-measured nutrition. If both actual and predicted nutrients are computed with the same nutrient density, these metrics measure the effect of portion estimation, not recipe-composition accuracy.")
    else:
        st.write("Provide paired independent reference and estimated values for identical meals. MAPE excludes zero-reference rows; invalid or negative rows are excluded and counted.")
        template = pd.DataFrame(columns=["meal_id", "actual_calories", "estimated_calories",
            "actual_protein", "estimated_protein", "actual_carbs", "estimated_carbs",
            "actual_fat", "estimated_fat", "actual_weight", "estimated_weight"])
        st.download_button("Download empty CSV template", template.to_csv(index=False), "nutrition_evaluation_template.csv", "text/csv")
        upload_eval = st.file_uploader("Reference vs estimated CSV", type=["csv"], key="eval_upload")
        if upload_eval:
            try:
                eval_df = pd.read_csv(upload_eval)
                result = evaluate_csv(eval_df)
                if result.empty:
                    st.warning("No valid matching actual/estimated pairs were found.")
                else:
                    st.dataframe(result.round(3), hide_index=True, use_container_width=True)
                    st.download_button("Download calculated metrics", result.to_csv(index=False), "calculated_metrics.csv", "text/csv")
            except Exception as exc:
                st.error(f"Evaluation CSV error: {exc}")

with tab4:
    st.subheader("Meal log & integration")
    st.caption("Session-only log. Export CSV or the latest JSON for Modules 3 and 4 before closing the app.")
    if st.session_state.meal_log:
        log = pd.DataFrame(st.session_state.meal_log)
        st.dataframe(log, use_container_width=True, hide_index=True)
        show_nutrients({key: float(log[key].sum()) for key in CORE})
        st.download_button("Export meal log CSV", log.to_csv(index=False).encode("utf-8-sig"),
                           "makanlens_meal_log.csv", "text/csv")
        last = json.dumps(st.session_state.meal_log[-1], indent=2, allow_nan=False)
        st.download_button("Export latest meal JSON", last, "makanlens_latest_meal.json", "application/json")
        with st.expander("Latest meal JSON"):
            st.code(last, language="json")
        if st.button("Clear session log"):
            st.session_state.meal_log = []
            st.rerun()
    else:
        st.info("No meals logged. Confirm a food and nutrition estimate first.")
    st.caption("Legacy export fields are retained. New fields describe the calculation method, model version, prediction and input source.")
