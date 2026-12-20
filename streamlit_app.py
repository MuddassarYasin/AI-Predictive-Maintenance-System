
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# 1. APPLICATION SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    return joblib.load(
        BASE / "predictive_maintenance_final_model.pkl"
    )

package = load_model()
model = package["model"]
threshold = float(package["threshold"])

with open(BASE / "feature_schema.json") as f:
    schema = json.load(f)

# --------------------------------------------------
# 2. TITLE
# --------------------------------------------------

st.title("⚙️ AI-Based Predictive Maintenance System")

st.subheader("Intelligent Industrial Machine Health Monitoring")

st.caption(
    "Decision Tree machine-learning prototype | "
    "Normal Operation vs Possible Failure Within 24 Hours"
)

st.divider()

# --------------------------------------------------
# 3. MACHINE INPUTS
# --------------------------------------------------

left, right = st.columns([1.2, 1], gap="large")

with left:

    st.header("Machine Sensor Inputs")

    values = {}

    with st.form("machine_inputs"):

        input_columns = st.columns(2)

        for i, feature in enumerate(schema["feature_order"]):

            info = schema["features"][feature]

            with input_columns[i % 2]:

                if info["kind"] == "number":

                    values[feature] = st.number_input(
                        label=feature,
                        value=float(info["default"]),
                        format="%.3f"
                    )

                else:

                    values[feature] = st.selectbox(
                        label=feature,
                        options=info["choices"],
                        index=info["choices"].index(
                            info["default"]
                        )
                    )

        submitted = st.form_submit_button(
            "Analyze Machine Health",
            use_container_width=True
        )

# --------------------------------------------------
# 4. PREDICTION AND INTERPRETATION
# --------------------------------------------------

with right:

    st.header("Machine Health Assessment")

    if submitted:

        input_df = pd.DataFrame(
            [values],
            columns=schema["feature_order"]
        )

        positive_index = list(model.classes_).index(1)

        score = float(
            model.predict_proba(input_df)[0][positive_index]
        )

        prediction = int(score >= threshold)

        if prediction == 0:

            st.success("✅ NORMAL OPERATION")

            st.write(
                "The model does not flag a possible "
                "failure within the next 24 hours."
            )

        else:

            st.error("⚠️ POSSIBLE FAILURE WITHIN 24 HOURS")

            st.write(
                "The model flags this machine for "
                "further inspection or monitoring."
            )

        st.metric(
            "Model-Estimated Failure Score",
            f"{score:.2%}"
        )

        st.progress(max(0.0, min(score, 1.0)))

        st.caption(
            f"Decision threshold: {threshold:.2f} | "
            f"Predicted class: {prediction}"
        )

        # Show the tree's decision rules
        with st.expander("View Decision Tree Explanation"):

            preprocessor = model.named_steps["preprocessor"]
            classifier = model.named_steps["classifier"]

            transformed = preprocessor.transform(input_df)

            if hasattr(transformed, "toarray"):
                row_values = transformed.toarray().ravel()
            else:
                row_values = np.asarray(transformed).ravel()

            feature_names = preprocessor.get_feature_names_out()

            path_nodes = set(classifier.decision_path(transformed).indices)
            tree = classifier.tree_
            rules = []
            node_id = 0

            while tree.children_left[node_id] != tree.children_right[node_id]:
                feature_index = tree.feature[node_id]
                split_value = tree.threshold[node_id]
                actual_value = float(np.float32(row_values[feature_index]))
                left_child = tree.children_left[node_id]

                if left_child in path_nodes:
                    operator = "<="
                    node_id = left_child
                else:
                    operator = ">"
                    node_id = tree.children_right[node_id]

                name = feature_names[feature_index]
                rules.append(
                    f"{name}: {actual_value!r} {operator} {float(split_value)!r}"
                )

            st.write(
                "Rules followed by the model "
                "for this particular prediction:"
            )

            st.code("\n".join(rules), language=None)

            st.caption(
                "These are model decision rules, "
                "not proven physical causes of failure."
            )

    else:

        st.info(
            "Enter machine information and select "
            "'Analyze Machine Health' to obtain a prediction."
        )

# --------------------------------------------------
# 5. GLOBAL MODEL FEATURE IMPORTANCE
# --------------------------------------------------

st.divider()
st.header("Model Feature Importance")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importances = classifier.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = (
    importance_df
    .sort_values("Importance", ascending=False)
    .head(10)
    .copy()
)

def readable_feature(name):
    name = name.split("__", 1)[-1]

    if name.startswith("machine_type_"):
        return "Machine: " + name[len("machine_type_"):]

    if name.startswith("operating_mode_"):
        return "Mode: " + name[len("operating_mode_"):]

    return name.replace("_", " ").title()

importance_df["Feature Label"] = (
    importance_df["Feature"].map(readable_feature)
)

importance_df["Importance (%)"] = (
    importance_df["Importance"] * 100
).round(2)

st.bar_chart(
    importance_df,
    x="Feature Label",
    y="Importance (%)",
    horizontal=True,
    sort=False,
    height=450
)

with st.expander("View Exact Feature Importance Values"):
    st.dataframe(
        importance_df[
            ["Feature", "Importance (%)"]
        ],
        hide_index=True,
        use_container_width=True
    )

st.caption(
    "Feature importance reflects the trained Decision Tree's "
    "split-based importance, not physical causation."
)

# --------------------------------------------------
# 6. FINAL TEST PERFORMANCE
# --------------------------------------------------

st.divider()
st.header("Final Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "95.27%")
c2.metric("Precision", "64.99%")
c3.metric("Recall", "85.33%")
c4.metric("F1 Score", "73.78%")

st.caption(
    "Results from the previously evaluated held-out "
    "test set of 5,240 records."
)

# --------------------------------------------------
# 7. LIMITATIONS
# --------------------------------------------------

st.divider()

st.warning(
    "Research prototype: trained using synthetic "
    "industrial machine data. Prediction scores "
    "are not calibrated real-world failure "
    "probabilities. Real industrial deployment "
    "requires validation with actual machine data."
)

st.caption(
    "AI-Based Predictive Maintenance and "
    "Intelligent Machine Health Monitoring System"
)
