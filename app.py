"""Streamlit app: Employee Attrition Risk Predictor.

Run locally:
    streamlit run app.py
"""
import io

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.features import CAT_COLS, RAW_FIELDS, build_features

MODEL_PATH = "models/attrition_pipeline.pkl"

st.set_page_config(page_title="Employee Attrition Risk Predictor", layout="wide")

LABELS = {
    "Age": "Age", "BusinessTravel": "Business travel", "Department": "Department",
    "DistanceFromHome": "Distance from home (km)", "Education": "Education level (1-5)",
    "EducationField": "Education field", "EnvironmentSatisfaction": "Environment satisfaction (1-4)",
    "Gender": "Gender", "JobInvolvement": "Job involvement (1-4)", "JobLevel": "Job level (1-5)",
    "JobRole": "Job role", "JobSatisfaction": "Job satisfaction (1-4)",
    "MaritalStatus": "Marital status", "MonthlyIncome": "Monthly income",
    "NumCompaniesWorked": "Companies worked at", "OverTime": "Works overtime",
    "PercentSalaryHike": "Last salary hike (%)", "PerformanceRating": "Performance rating (1-4)",
    "RelationshipSatisfaction": "Relationship satisfaction (1-4)",
    "StockOptionLevel": "Stock option level (0-3)", "TotalWorkingYears": "Total working years",
    "TrainingTimesLastYear": "Trainings last year", "WorkLifeBalance": "Work-life balance (1-4)",
    "YearsAtCompany": "Years at company", "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years with current manager",
    # engineered features
    "LogIncome": "Monthly income", "IncomePerYearWorked": "Income relative to experience",
    "YearsPerCompany": "Average years per employer", "SatisfactionScore": "Overall satisfaction",
    "TenureRatio": "Share of career at this company", "PromoGapRatio": "Time since promotion vs tenure",
    "IsNewEmployee": "First year at company", "YoungSingle": "Under 30 and single",
    "OverTimeJuniorLevel": "Overtime at junior level", "NoStockOptions": "No stock options",
}

RANGES = {  # (min, max) for numeric inputs
    "Age": (18, 60), "DistanceFromHome": (1, 30), "Education": (1, 5),
    "EnvironmentSatisfaction": (1, 4), "JobInvolvement": (1, 4), "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4), "MonthlyIncome": (1000, 20000), "NumCompaniesWorked": (0, 9),
    "PercentSalaryHike": (11, 25), "PerformanceRating": (1, 4), "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3), "TotalWorkingYears": (0, 40), "TrainingTimesLastYear": (0, 6),
    "WorkLifeBalance": (1, 4), "YearsAtCompany": (0, 40), "YearsInCurrentRole": (0, 18),
    "YearsSinceLastPromotion": (0, 15), "YearsWithCurrManager": (0, 17),
}

SECTIONS = {
    "Personal": ["Age", "Gender", "MaritalStatus", "DistanceFromHome", "Education", "EducationField"],
    "Job": ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
            "JobInvolvement", "PerformanceRating"],
    "Compensation": ["MonthlyIncome", "PercentSalaryHike", "StockOptionLevel"],
    "Experience": ["TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany", "YearsInCurrentRole",
                   "YearsSinceLastPromotion", "YearsWithCurrManager", "TrainingTimesLastYear"],
    "Satisfaction": ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                     "WorkLifeBalance"],
}


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
pipeline = bundle["pipeline"]
pre, model = pipeline.named_steps["pre"], pipeline.named_steps["model"]
feature_names = [f.split("__", 1)[1] for f in pre.get_feature_names_out()]
coefs = model.coef_[0]


def risk_level(p: float, threshold: float) -> str:
    return "High" if p >= threshold else "Medium" if p >= 0.3 else "Low"


def score(raw: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(build_features(raw))[:, 1]


def explain(raw_row: pd.DataFrame) -> pd.Series:
    """Per-feature contribution to the log-odds (coefficient x standardised value)."""
    x = pre.transform(build_features(raw_row))
    x = x.toarray() if hasattr(x, "toarray") else x
    contrib = pd.Series(x[0] * coefs, index=feature_names)
    # merge one-hot columns back into their parent field
    grouped = {}
    for name, val in contrib.items():
        parent = next((c for c in CAT_COLS if name.startswith(c + "_")), name)
        grouped[parent] = grouped.get(parent, 0.0) + val
    return pd.Series(grouped)


FLAG_TEXT = {  # engineered 0/1 flags -> readable state
    "IsNewEmployee": ("Not in first year", "First year at company"),
    "YoungSingle": ("Not under-30 & single", "Under 30 and single"),
    "OverTimeJuniorLevel": ("No junior-level overtime", "Overtime at junior level"),
    "NoStockOptions": ("Has stock options", "No stock options"),
}
def describe(feature: str, raw_row: pd.Series, feats_row: pd.Series) -> str:
    """Bar label that shows the employee's actual value, e.g. 'Works overtime: Yes'."""
    if feature in FLAG_TEXT:
        return FLAG_TEXT[feature][int(feats_row[feature])]
    if feature in raw_row.index:
        return f"{LABELS[feature].split(' (')[0]}: {raw_row[feature]}"
    if feature == "LogIncome":
        return f"Monthly income: {raw_row['MonthlyIncome']:,}"
    value = feats_row[feature]
    return f"{LABELS.get(feature, feature)}: {value:.2f}" if isinstance(value, float) else LABELS.get(feature, feature)


def gauge(prob: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number={"suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333333"},
               "steps": [{"range": [0, 30], "color": "#c8e6c9"},
                         {"range": [30, threshold * 100], "color": "#fff3b0"},
                         {"range": [threshold * 100, 100], "color": "#ffcdd2"}]}))
    fig.update_layout(height=250, margin=dict(t=20, b=10, l=30, r=30))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
threshold = st.sidebar.slider(
    "Decision threshold", 0.10, 0.90, float(round(bundle["threshold"], 2)), 0.01,
    help="Employees at or above this probability are flagged as likely to leave. "
         "Default is the F1-optimal value; use the Cost Analysis tab to pick one by cost.")
st.sidebar.caption(
    "Model: class-weighted Logistic Regression  \n"
    "Held-out test: ROC-AUC 0.844 · Recall 0.70 · F1 0.61  \n"
    "Data: IBM HR Analytics (1,470 employees)")

st.title("Employee Attrition Risk Predictor")
tab_single, tab_batch, tab_cost = st.tabs(["Single Employee", "Batch Scoring", "Cost Analysis"])

# ---------------------------------------------------------------- single employee
with tab_single:
    defaults, options = bundle["defaults"], bundle["options"]
    with st.form("employee"):
        values = {}
        cols = st.columns(len(SECTIONS))
        for col, (section, fields) in zip(cols, SECTIONS.items()):
            with col:
                st.subheader(section)
                for f in fields:
                    if f in options:
                        opts = options[f]
                        values[f] = st.selectbox(LABELS[f], opts, index=opts.index(defaults[f]))
                    else:
                        lo, hi = RANGES[f]
                        values[f] = st.number_input(LABELS[f], min_value=lo, max_value=hi,
                                                    value=int(np.clip(defaults[f], lo, hi)), step=1)
        submitted = st.form_submit_button("Predict attrition risk", type="primary")

    if submitted:
        raw = pd.DataFrame([values])
        prob = float(score(raw)[0])
        level = risk_level(prob, threshold)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.plotly_chart(gauge(prob, threshold), width="stretch")
            msg = f"**{level} risk** — predicted to **{'leave' if prob >= threshold else 'stay'}**"
            {"High": st.error, "Medium": st.warning, "Low": st.success}[level](msg)
        with c2:
            contrib = explain(raw).sort_values()
            top = pd.concat([contrib.head(5), contrib.tail(5)]).drop_duplicates()
            top = top[top.abs() > 0.01]
            raw_row, feats_row = raw.iloc[0], build_features(raw).iloc[0]
            fig = go.Figure(go.Bar(
                x=top.values, y=[describe(i, raw_row, feats_row) for i in top.index], orientation="h",
                marker_color=["#e8604c" if v > 0 else "#5cb85c" for v in top.values]))
            fig.update_layout(title="What drives this prediction",
                              xaxis_title="Contribution to risk (red raises, green lowers)",
                              height=380, margin=dict(t=40, b=40, l=10, r=10))
            st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- batch scoring
with tab_batch:
    st.write("Upload a CSV with the same columns as the IBM HR dataset "
             "(extra columns are ignored, the `Attrition` column is optional).")
    template = pd.DataFrame([bundle["defaults"]])[RAW_FIELDS]
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "employee_template.csv", "text/csv")

    upload = st.file_uploader("Employee CSV", type="csv")
    if upload is not None:
        data = pd.read_csv(upload, encoding="utf-8-sig")
        missing = [c for c in RAW_FIELDS if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            probs = score(data)
            out = data.copy()
            out.insert(0, "RiskLevel", [risk_level(p, threshold) for p in probs])
            out.insert(0, "AttritionProbability", probs.round(3))
            out = out.sort_values("AttritionProbability", ascending=False)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Employees scored", len(out))
            m2.metric("High risk", int((out["RiskLevel"] == "High").sum()))
            m3.metric("Medium risk", int((out["RiskLevel"] == "Medium").sum()))
            m4.metric("Low risk", int((out["RiskLevel"] == "Low").sum()))

            show = ["AttritionProbability", "RiskLevel", "JobRole", "Department", "OverTime",
                    "MonthlyIncome", "YearsAtCompany"]
            if "EmployeeNumber" in out.columns:
                show.insert(0, "EmployeeNumber")
            st.dataframe(out[show], width="stretch", hide_index=True)

            buf = io.StringIO()
            out.to_csv(buf, index=False)
            st.download_button("Download scored CSV", buf.getvalue(), "attrition_scores.csv", "text/csv")

# ---------------------------------------------------------------- cost analysis
with tab_cost:
    st.write("Choose the threshold that maximises expected savings instead of F1. "
             "Every flagged employee receives a retention intervention; an intervention "
             "prevents a fraction of true leavers from leaving.")
    c1, c2, c3 = st.columns(3)
    cost_leave = c1.number_input("Cost of losing one employee (₹)", 10_000, 10_000_000, 400_000, 10_000,
                                 help="Hiring, onboarding and lost productivity")
    cost_action = c2.number_input("Cost of one retention intervention (₹)", 0, 1_000_000, 25_000, 5_000)
    success = c3.slider("Intervention success rate (%)", 5, 100, 40) / 100

    prob_oof, y_oof = bundle["oof_prob"], bundle["oof_true"]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in grid:
        flagged = prob_oof >= t
        tp = int((flagged & (y_oof == 1)).sum())
        savings = tp * success * cost_leave - flagged.sum() * cost_action
        rows.append({"threshold": t, "savings": savings, "flagged": int(flagged.sum()), "tp": tp})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["savings"].idxmax()]

    fig = go.Figure(go.Scatter(x=curve["threshold"], y=curve["savings"] / 1e5, mode="lines",
                               line=dict(color="#4c9be8", width=3)))
    fig.add_vline(x=best["threshold"], line_dash="dash",
                  annotation_text=f"Best = {best['threshold']:.2f}")
    fig.add_vline(x=threshold, line_dash="dot", line_color="grey",
                  annotation_text="Current", annotation_position="bottom right")
    fig.update_layout(xaxis_title="Decision threshold", yaxis_title="Expected net savings (₹ lakh)",
                      height=380, margin=dict(t=30, b=40))
    st.plotly_chart(fig, width="stretch")

    total_leavers = int(y_oof.sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Cost-optimal threshold", f"{best['threshold']:.2f}")
    k2.metric("Expected net savings", f"₹{best['savings'] / 1e5:,.1f} lakh")
    k3.metric("Employees flagged", f"{int(best['flagged'])} of {len(y_oof)}",
              help=f"Catches {int(best['tp'])} of {total_leavers} actual leavers")
    st.caption("Estimates use out-of-fold predictions on the 1,470 training employees. "
               "Set the sidebar threshold to the cost-optimal value to apply it to predictions.")
