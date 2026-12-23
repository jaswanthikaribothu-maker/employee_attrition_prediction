
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ----------------------------- PAGE CONFIG ---------------------------------
st.set_page_config(
    page_title="Employee Attrition Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- THEME ---------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b35; }
    [data-testid="stSidebar"] * { color: #eef3ff !important; }
    .hero {
        background: linear-gradient(115deg, #142448 0%, #243f78 60%, #3766a6 100%);
        padding: 26px 30px; border-radius: 18px; color: white;
        margin: 4px 0 22px 0; box-shadow: 0 10px 28px rgba(23,45,86,.14);
    }
    .hero h1 { font-family: 'Manrope', sans-serif; font-size: 29px; margin: 0 0 5px 0; color: white; }
    .hero p { color: #dbe7ff; margin: 0; font-size: 14px; }
    .section-title { font-family: 'Manrope', sans-serif; color: #172744; font-size: 22px; font-weight: 800; margin: 5px 0 2px; }
    .section-sub { color: #71809a; font-size: 13px; margin-bottom: 15px; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e7ecf4; padding: 15px 17px;
        border-radius: 14px; box-shadow: 0 3px 12px rgba(26,46,82,.035);
    }
    div[data-testid="stMetricLabel"] { color: #64748b; }
    div[data-testid="stMetricValue"] { color: #172744; font-weight: 800; }
    .panel {
        background: white; border: 1px solid #e7ecf4; padding: 17px 19px;
        border-radius: 15px; margin-bottom: 12px;
    }
    .risk-low { color:#16845b; font-weight:700; }
    .risk-medium { color:#c27a12; font-weight:700; }
    .risk-high { color:#d14c58; font-weight:700; }
    .small-note { color:#71809a; font-size:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- HELPERS -------------------------------------
TARGET_CANDIDATES = ["Attrition", "attrition", "ATTRITION"]


def find_target(columns):
    for candidate in TARGET_CANDIDATES:
        if candidate in columns:
            return candidate
    return None


def normalize_target(series):
    """Convert common Yes/No attrition labels into 1/0."""
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({
        "yes": 1, "y": 1, "true": 1, "1": 1, "left": 1,
        "no": 0, "n": 0, "false": 0, "0": 0, "stayed": 0,
    })
    if mapped.notna().all():
        return mapped.astype(int)
    # Fall back to factorization for a two-class target.
    codes, uniques = pd.factorize(series.astype(str))
    if len(uniques) != 2:
        raise ValueError("The Attrition column must contain exactly two classes (for example, Yes and No).")
    # Prefer the class named Yes/Left as the positive class where possible.
    positive = [i for i, value in enumerate(uniques) if str(value).strip().lower() in ("yes", "y", "true", "1", "left")]
    positive_code = positive[0] if positive else 1
    return pd.Series((codes == positive_code).astype(int), index=series.index)


def build_model(data, target_col):
    y = normalize_target(data[target_col])
    X = data.drop(columns=[target_col]).copy()

    # Remove columns that are entirely empty and constant columns.
    X = X.dropna(axis=1, how="all")
    X = X.loc[:, X.nunique(dropna=False) > 1]

    # Common IBM HR dataset identifiers are not useful predictors.
    id_columns = [c for c in X.columns if c.strip().lower() in {"employeenumber", "employeeid", "id"}]
    X = X.drop(columns=id_columns, errors="ignore")

    if X.shape[1] == 0:
        raise ValueError("No usable predictor columns were found in the uploaded file.")

    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion": confusion_matrix(y_test, predictions, labels=[0, 1]),
    }

    # Keep the original feature frame aligned with the cleaned model inputs.
    return model, X, y, metrics, X_train, X_test, y_train, y_test


def risk_band(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Medium"
    return "High"


def money_label(value):
    try:
        return f"₹{value:,.0f}"
    except Exception:
        return str(value)


def make_risk_frame(X, y, model):
    probs = model.predict_proba(X)[:, 1]
    result = X.copy()
    result["Actual Attrition"] = y.map({0: "No", 1: "Yes"}).values
    result["Predicted Probability"] = probs
    result["Risk Level"] = [risk_band(p) for p in probs]
    return result


def shap_values_for(model, X_rows):
    """Return SHAP values for the positive (attrition=1) class."""
    import shap

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(X_rows)
    feature_names = preprocessor.get_feature_names_out()
    explainer = shap.TreeExplainer(classifier)
    values = explainer.shap_values(transformed)

    if isinstance(values, list):
        positive_values = values[1] if len(values) > 1 else values[0]
    else:
        values = np.asarray(values)
        if values.ndim == 3:
            # Typical shape: rows x features x classes.
            positive_values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]
        else:
            positive_values = values

    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base_arr = np.asarray(base).reshape(-1)
        base = base_arr[1] if len(base_arr) > 1 else base_arr[0]

    dense = positive_values.toarray() if hasattr(positive_values, "toarray") else np.asarray(positive_values)
    return dense, np.asarray(feature_names), float(np.asarray(base).reshape(-1)[0])


def retention_advice(row, shap_names=None, shap_contributions=None):
    advice = []
    lookup = {str(k).lower(): v for k, v in row.items()}

    def get_value(key):
        for k, v in lookup.items():
            if key in k:
                return v
        return None

    overtime = get_value("overtime")
    if overtime is not None and str(overtime).strip().lower() in {"yes", "true", "1"}:
        advice.append(("Review workload and overtime", "Discuss workload, staffing and recovery time with the employee and manager."))

    satisfaction = get_value("jobsatisfaction")
    if satisfaction is not None:
        try:
            if float(satisfaction) <= 2:
                advice.append(("Explore job satisfaction", "Arrange a confidential check-in to understand concerns about the role, team or work environment."))
        except Exception:
            pass

    years_role = get_value("yearsin current role")
    if years_role is not None:
        try:
            if float(years_role) >= 4:
                advice.append(("Discuss career development", "Review career goals, learning opportunities and possible role progression."))
        except Exception:
            pass

    income = get_value("monthlyincome")
    if income is not None:
        advice.append(("Review compensation fairly", "Check pay equity and market alignment using consistent role and level criteria."))

    distance = get_value("distancefromhome")
    if distance is not None:
        try:
            if float(distance) >= 20:
                advice.append(("Understand commuting challenges", "Ask whether commute arrangements or flexible-work options would improve the employee experience."))
        except Exception:
            pass

    if shap_names is not None and shap_contributions is not None:
        top_indices = np.argsort(np.abs(shap_contributions))[::-1][:3]
        drivers = [str(shap_names[i]).replace("numeric__", "").replace("categorical__", "").replace("_", " ") for i in top_indices]
        if drivers:
            advice.append(("Discuss the strongest model signals", "Review these model-influencing factors with context: " + ", ".join(drivers) + "."))

    if not advice:
        advice.append(("Hold a supportive check-in", "Discuss engagement, career goals and any support the employee may need."))

    # Avoid repeating identical recommendation headings.
    seen, unique = set(), []
    for item in advice:
        if item[0] not in seen:
            seen.add(item[0])
            unique.append(item)
    return unique[:5]


# ----------------------------- HEADER --------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>AI-Powered Employee Attrition Prediction</h1>
      <p>Explainable AI · Random Forest · Smart Retention Recommendations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📊 HR Intelligence")
    st.caption("IBM HR Analytics · Hackathon Prototype")
    uploaded = st.file_uploader("Upload employee dataset (CSV)", type=["csv"])
    st.markdown("---")
    st.markdown("**Project modules**")
    st.markdown("1. Attrition Risk Dashboard")
    st.markdown("2. Explainable AI (SHAP)")
    st.markdown("3. Retention Suggestions")
    st.markdown("---")
    st.caption("Predictions are decision-support estimates, not facts or employment decisions.")

if uploaded is None:
    st.info("Upload your IBM HR Analytics CSV from the left sidebar to train the Random Forest model and open the three dashboard sections.")
    st.markdown(
        """
        **Expected dataset:** a CSV containing an `Attrition` column with `Yes` and `No` values.

        **Typical input columns:** Age, JobRole, MonthlyIncome, OverTime, JobSatisfaction and YearsAtCompany.
        """
    )
    st.stop()

try:
    raw_data = pd.read_csv(uploaded)
    target_col = find_target(raw_data.columns)
    if target_col is None:
        st.error("Could not find the target column `Attrition`. Please upload the IBM HR dataset with an Attrition column.")
        st.stop()
    if raw_data.empty:
        st.error("The uploaded CSV contains no rows.")
        st.stop()

    with st.spinner("Preparing data and training the Random Forest model..."):
        model, X, y, metrics, X_train, X_test, y_train, y_test = build_model(raw_data, target_col)
        risk_data = make_risk_frame(X, y, model)

except Exception as exc:
    st.error(f"Unable to prepare the dataset: {exc}")
    st.stop()

# ----------------------------- NAVIGATION ----------------------------------
page = st.radio(
    "Dashboard section",
    ["1 · Attrition Risk Dashboard", "2 · Explainable AI (SHAP)", "3 · Smart Retention Recommendations"],
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown("---")

# ============================= SECTION 1 ==================================
if page.startswith("1"):
    st.markdown('<div class="section-title">Attrition Risk Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Understand employee attrition patterns and identify records that may need a supportive HR review.</div>', unsafe_allow_html=True)

    total = len(risk_data)
    actual_rate = float(y.mean() * 100)
    high_count = int((risk_data["Risk Level"] == "High").sum())
    avg_risk = float(risk_data["Predicted Probability"].mean() * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Employees", f"{total:,}")
    c2.metric("Historical Attrition", f"{actual_rate:.1f}%")
    c3.metric("High-Risk Records", f"{high_count:,}")
    c4.metric("Average Predicted Risk", f"{avg_risk:.1f}%")

    st.markdown("### Employee risk overview")
    a, b = st.columns([1.1, 1])
    with a:
        risk_counts = risk_data["Risk Level"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
        risk_counts.columns = ["Risk Level", "Employees"]
        fig = px.pie(
            risk_counts, names="Risk Level", values="Employees", hole=0.62,
            color="Risk Level",
            color_discrete_map={"Low": "#20a779", "Medium": "#f0ad4e", "High": "#df5964"},
        )
        fig.update_layout(margin=dict(t=15, b=10, l=5, r=5), legend_title_text="", height=320)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        cm = metrics["confusion"]
        cm_fig = px.imshow(
            cm, text_auto=True, aspect="auto",
            x=["Predicted Stay", "Predicted Leave"],
            y=["Actual Stay", "Actual Leave"],
            color_continuous_scale="Blues",
            labels=dict(x="Model prediction", y="Actual outcome", color="Employees"),
        )
        cm_fig.update_layout(height=320, margin=dict(t=15, b=10, l=5, r=5))
        st.plotly_chart(cm_fig, use_container_width=True)

    st.markdown("### Attrition patterns")
    cat_candidates = [c for c in ["Department", "Gender", "JobRole", "OverTime", "BusinessTravel", "MaritalStatus"] if c in X.columns]
    num_candidates = [c for c in ["Age", "MonthlyIncome", "DistanceFromHome", "YearsAtCompany", "JobSatisfaction"] if c in X.columns]
    chart_left, chart_right = st.columns(2)

    with chart_left:
        if cat_candidates:
            selected_cat = st.selectbox("Compare attrition by", cat_candidates)
            temp = risk_data.groupby(selected_cat, dropna=False).agg(
                Employees=("Actual Attrition", "size"),
                Attrition_Rate=("Actual Attrition", lambda s: (s == "Yes").mean() * 100),
            ).reset_index()
            temp["Group"] = temp[selected_cat].astype(str)
            fig = px.bar(temp, x="Group", y="Attrition_Rate", text=temp["Attrition_Rate"].map(lambda v: f"{v:.1f}%"),
                         color="Attrition_Rate", color_continuous_scale="Blues",
                         hover_data={"Employees": True, "Attrition_Rate": ":.1f", "Group": False})
            fig.update_layout(height=350, xaxis_title="", yaxis_title="Historical attrition (%)", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No common categorical fields such as Department or JobRole were found.")

    with chart_right:
        if num_candidates:
            selected_num = st.selectbox("Explore employee distribution", num_candidates)
            fig = px.histogram(
                risk_data, x=selected_num, color="Actual Attrition", barmode="overlay",
                opacity=0.78, color_discrete_map={"No": "#4779b8", "Yes": "#e36b73"},
            )
            fig.update_layout(height=350, xaxis_title=selected_num, yaxis_title="Employee count", legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No common numeric fields were found for distribution analysis.")

    st.markdown("### Model evaluation")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall", f"{metrics['recall']:.1%}")
    m4.metric("F1-score", f"{metrics['f1']:.1%}")

    st.markdown("### Employee risk table")
    display_cols = [c for c in ["Department", "JobRole", "Age", "MonthlyIncome", "OverTime"] if c in risk_data.columns]
    table = risk_data[display_cols + ["Predicted Probability", "Risk Level"]].copy()
    table["Predicted Probability"] = (table["Predicted Probability"] * 100).round(1).astype(str) + "%"
    st.dataframe(table.sort_values("Risk Level", ascending=False), use_container_width=True, height=300)

# ============================= SECTION 2 ==================================
elif page.startswith("2"):
    st.markdown('<div class="section-title">Explainable AI (SHAP)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">See which employee features influence the Random Forest model estimate. SHAP explains model behaviour; it does not establish cause.</div>', unsafe_allow_html=True)

    try:
        with st.spinner("Calculating SHAP explanations..."):
            # Use a manageable sample for global explanation.
            sample_n = min(250, len(X))
            sample_X = X.sample(sample_n, random_state=42) if len(X) > sample_n else X.copy()
            shap_matrix, shap_names, base_value = shap_values_for(model, sample_X)
            mean_abs = np.abs(shap_matrix).mean(axis=0)
            importance = pd.DataFrame({"Feature": shap_names, "Mean |SHAP value|": mean_abs})
            importance = importance.sort_values("Mean |SHAP value|", ascending=False).head(15)

        st.markdown("### Overall important factors")
        fig = px.bar(
            importance.sort_values("Mean |SHAP value|"),
            x="Mean |SHAP value|", y="Feature", orientation="h",
            color="Mean |SHAP value|", color_continuous_scale="Blues",
        )
        fig.update_layout(height=470, yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Explain an individual employee")
        chosen_index = st.selectbox("Choose employee record", options=list(X.index), format_func=lambda i: f"Employee record {i + 1}")
        chosen_row = X.loc[[chosen_index]]
        local_values, local_names, local_base = shap_values_for(model, chosen_row)
        contributions = local_values[0]
        local_df = pd.DataFrame({"Feature": local_names, "SHAP contribution": contributions})
        local_df["Abs"] = local_df["SHAP contribution"].abs()
        local_df = local_df.sort_values("Abs", ascending=False).head(12).sort_values("SHAP contribution")
        local_df["Direction"] = np.where(local_df["SHAP contribution"] >= 0, "Increases model score", "Decreases model score")
        fig = px.bar(
            local_df, x="SHAP contribution", y="Feature", orientation="h",
            color="Direction",
            color_discrete_map={"Increases model score": "#d95f68", "Decreases model score": "#269b79"},
        )
        fig.update_layout(height=430, yaxis_title="", legend_title="")
        st.plotly_chart(fig, use_container_width=True)

        employee_probability = float(model.predict_proba(chosen_row)[0, 1])
        st.info(f"Model-estimated attrition probability for this record: **{employee_probability:.1%}**. Red features push the model score upward; green features push it downward.")
    except ImportError:
        st.error("SHAP is not installed. Run `pip install shap` or install all packages from requirements.txt, then restart Streamlit.")
    except Exception as exc:
        st.error(f"SHAP explanation could not be generated: {exc}")
        st.caption("Check that SHAP is installed and that the uploaded dataset has valid feature columns.")

# ============================= SECTION 3 ==================================
else:
    st.markdown('<div class="section-title">Smart Retention Recommendations</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Use model signals to guide constructive conversations and support—not to make automatic employment decisions.</div>', unsafe_allow_html=True)

    chosen_index = st.selectbox(
        "Select an employee record",
        options=list(X.index),
        format_func=lambda i: f"Employee record {i + 1}",
        key="recommendation_employee",
    )
    chosen_row = X.loc[chosen_index]
    probability = float(model.predict_proba(X.loc[[chosen_index]])[0, 1])
    level = risk_band(probability)

    left, right = st.columns([1, 1.5])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Predicted attrition risk**")
        st.markdown(f"<h1 style='font-size:42px;margin:0;color:#1c3155'>{probability:.1%}</h1>", unsafe_allow_html=True)
        color_class = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}[level]
        st.markdown(f"<p class='{color_class}'>{level} risk</p>", unsafe_allow_html=True)
        st.markdown('<p class="small-note">Risk bands: Low below 30%; Medium 30–59.9%; High 60% and above. These are prototype guidance thresholds.</p>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Try to include top local SHAP signals in the recommendations.
    local_names, local_contributions = None, None
    try:
        local_values, local_names, _ = shap_values_for(model, X.loc[[chosen_index]])
        local_contributions = local_values[0]
    except Exception:
        pass

    suggestions = retention_advice(chosen_row, local_names, local_contributions)
    with right:
        st.markdown("### Suggested HR follow-up")
        for number, (heading, detail) in enumerate(suggestions, start=1):
            st.markdown(
                f"""
                <div class="panel">
                  <div style="font-size:11px;color:#6c7c98;font-weight:700;letter-spacing:.06em">ACTION {number}</div>
                  <div style="font-size:16px;color:#1c3155;font-weight:800;margin:3px 0 5px">{heading}</div>
                  <div style="font-size:13px;color:#62718a">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("View selected employee attributes"):
        st.dataframe(chosen_row.to_frame("Value"), use_container_width=True)

# ----------------------------- FOOTER --------------------------------------
st.markdown("---")
st.caption(
    "Responsible use: Predictions are estimates based on historical data and may reflect bias. "
    "Protect employee information. Use results only as decision support—not to automatically hire, fire, promote or discipline anyone."
)
