"""E-commerce purchase prediction dashboard."""
from pathlib import Path
import warnings

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "online_shoppers_intention.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"

st.set_page_config(
    page_title="Ecommerce Insights | Purchase Prediction",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A restrained dashboard theme: neutral surfaces, clear hierarchy, one accent.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#17212b; --muted:#687684; --line:#e8edf1; --accent:#176b5b; --soft:#edf6f3; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f6f8f9; color:var(--ink); }
.block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { padding-top:1.6rem; }
.brand { font-family:'Manrope',sans-serif; font-size:1.12rem; font-weight:800; letter-spacing:-.04em; color:#17212b; }
.brand-mark { display:inline-flex; width:32px; height:32px; align-items:center; justify-content:center; margin-right:9px; border-radius:10px; background:#176b5b; color:white; font-weight:800; }
.eyebrow { color:#71808c; text-transform:uppercase; letter-spacing:.12em; font-size:.69rem; font-weight:700; margin-bottom:.45rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; letter-spacing:-.035em !important; color:#17212b !important; }
h1 { font-size:2rem !important; font-weight:800 !important; }
h2 { font-size:1.22rem !important; font-weight:750 !important; }
.page-subtitle { color:#71808c; margin-top:-.55rem; margin-bottom:1.6rem; font-size:.94rem; }
.metric-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:17px 19px; min-height:112px; }
.metric-label { color:#71808c; font-size:.78rem; font-weight:600; }
.metric-value { color:#17212b; font-family:'Manrope',sans-serif; font-size:1.8rem; font-weight:800; margin-top:7px; letter-spacing:-.05em; }
.metric-note { color:#84919b; font-size:.72rem; margin-top:2px; }
.panel { background:#fff; border:1px solid var(--line); border-radius:14px; padding:20px 22px; }
.panel-title { font-family:'Manrope',sans-serif; font-size:1rem; font-weight:750; margin-bottom:3px; }
.panel-caption { color:#82909a; font-size:.8rem; margin-bottom:1rem; }
div[data-testid="stButton"] button[kind="primary"] { background:#176b5b; border:1px solid #176b5b; border-radius:9px; font-weight:700; min-height:44px; }
div[data-testid="stButton"] button[kind="primary"]:hover { background:#105447; border-color:#105447; }
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"] { border-radius:9px; }
div[data-testid="stAlert"] { border-radius:10px; }
hr { border-color:var(--line); }
.footer { color:#98a3ab; font-size:.75rem; padding-top:2rem; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:15px 18px; border-radius:12px; }
[data-testid="stMetricLabel"] { color:#71808c; }
[data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=3600, show_spinner=False)
def get_dataset():
    """Fetch dataset 468 from the UCI ML Repository; use bundled CSV only if offline."""
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=468)
        features = dataset.data.features.copy()
        targets = dataset.data.targets.copy()
        frame = pd.concat([features, targets], axis=1)
        frame = frame.drop_duplicates().reset_index(drop=True)
        if "Revenue" not in frame.columns:
            raise ValueError("UCI response did not include the Revenue target column.")
        frame["Revenue"] = frame["Revenue"].astype(bool)
        return frame, "UCI Machine Learning Repository · Dataset 468", True
    except Exception as api_error:
        if DATA_PATH.exists():
            frame = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
            frame["Revenue"] = frame["Revenue"].astype(bool)
            return frame, f"Bundled CSV fallback (UCI API unavailable: {type(api_error).__name__})", False
        raise RuntimeError(f"Unable to retrieve UCI dataset 468: {api_error}") from api_error

@st.cache_resource(show_spinner="Loading the trained model...")
def get_model():
    return joblib.load(MODEL_PATH)

@st.cache_data(show_spinner="Evaluating model on the held-out test set...")
def get_metrics(dataframe):
    X = dataframe.drop(columns=["Revenue"])
    y = dataframe["Revenue"].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = get_model()
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "auc": roc_auc_score(y_test, prob),
        "actual": y_test,
        "predicted": pred,
        "probability": prob,
    }


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(title, subtitle, eyebrow="ECOMMERCE INSIGHTS"):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def panel_heading(title, caption=""):
    st.markdown(f'<div class="panel-title">{title}</div><div class="panel-caption">{caption}</div>', unsafe_allow_html=True)


def format_pct(value):
    return f"{value * 100:.1f}%"


with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">E</span>commerce insights</div>', unsafe_allow_html=True)
    st.markdown("<div style='color:#8a969f;font-size:.75rem;margin:8px 0 25px 42px'>PURCHASE INTELLIGENCE</div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Predict purchase", "Audience insights", "Model performance"],
        label_visibility="collapsed",
    )
    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>PROJECT</div>", unsafe_allow_html=True)
    st.caption("Online Shoppers Purchasing Intention")
    st.caption("Machine learning · Classification")
    st.markdown("<div class='footer'>Built with Streamlit and scikit-learn</div>", unsafe_allow_html=True)

with st.sidebar:
    if st.button("Refresh UCI dataset", use_container_width=True):
        get_dataset.clear()
        get_metrics.clear()
        st.rerun()

try:
    data, data_source, is_live_source = get_dataset()
except Exception as exc:
    st.error(f"Could not retrieve the UCI dataset: {exc}")
    st.stop()

if is_live_source:
    st.sidebar.success("Connected to UCI dataset 468")
else:
    st.sidebar.warning("Using bundled dataset copy")
st.sidebar.caption(data_source)

purchase_rate = data["Revenue"].mean()
visitor_count = len(data)

if page == "Overview":
    page_header("Overview", "A clear view of shopping sessions and purchase behaviour.")
    st.markdown("<div class='panel-caption'>DATASET SNAPSHOT · ONLINE SHOPPERS INTENTION</div>", unsafe_allow_html=True)
    st.caption(f"Data source: {data_source} · Historical research dataset, not live store traffic.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total sessions", f"{visitor_count:,}", "After removing duplicate rows")
    with c2: metric_card("Purchase sessions", f"{int(data.Revenue.sum()):,}", "Sessions that ended in a purchase")
    with c3: metric_card("Purchase rate", format_pct(purchase_rate), "Share of sessions with revenue")
    with c4: metric_card("Returning visitors", f"{(data.VisitorType == 'Returning_Visitor').mean()*100:.1f}%", "Share of all sessions")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Purchase activity by month", "Number of sessions, split by purchase outcome")
        monthly = data.groupby(["Month", "Revenue"]).size().reset_index(name="Sessions")
        month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly["Month"] = pd.Categorical(monthly["Month"], categories=month_order, ordered=True)
        fig = px.bar(monthly, x="Month", y="Sessions", color="Revenue", barmode="group",
                     color_discrete_map={True: "#176b5b", False: "#d8e1e5"},
                     labels={"Revenue": "Purchase", "Month": "Month"})
        fig.update_layout(height=315, margin=dict(l=0,r=0,t=12,b=0), paper_bgcolor="white", plot_bgcolor="white",
                          font=dict(family="DM Sans", color="#687684"), legend_title_text="", legend=dict(orientation="h", y=1.12, x=0),
                          xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#edf1f3"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Session outcomes", "Overall distribution across the dataset")
        outcome = data["Revenue"].value_counts().rename(index={True:"No purchase", False:"No purchase"})
        outcome_data = pd.DataFrame({"Outcome":["No purchase", "Purchase"], "Sessions":[int((~data.Revenue).sum()), int(data.Revenue.sum())]})
        fig = px.pie(outcome_data, names="Outcome", values="Sessions", hole=.72,
                     color="Outcome", color_discrete_map={"Purchase":"#176b5b", "No purchase":"#e1e8eb"})
        fig.update_traces(textinfo="none", hovertemplate="%{label}<br>%{value:,} sessions<extra></extra>")
        fig.update_layout(height=315, margin=dict(l=0,r=0,t=12,b=0), paper_bgcolor="white", showlegend=True,
                          legend=dict(orientation="h", y=-.05, x=.05), font=dict(family="DM Sans", color="#687684"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    panel_heading("Visitor composition", "How different visitor groups are represented")
    visitor = data.groupby("VisitorType", as_index=False).agg(Sessions=("Revenue", "size"), Purchases=("Revenue", "sum"))
    visitor["Purchase rate"] = visitor["Purchases"] / visitor["Sessions"]
    visitor["VisitorType"] = visitor["VisitorType"].str.replace("_", " ")
    st.dataframe(visitor.rename(columns={"VisitorType":"Visitor type", "Purchase rate":"Purchase rate"}).style.format({"Sessions":"{:,.0f}","Purchases":"{:,.0f}","Purchase rate":"{:.1%}"}), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "Predict purchase":
    page_header("Predict purchase intent", "Enter a browsing session to estimate the likelihood of a purchase.", "PREDICTION WORKSPACE")
    st.info("This model estimates purchase likelihood from session behaviour. It supports analysis and should not be treated as a guarantee of customer action.")
    with st.form("prediction_form"):
        st.markdown('<div class="panel-title">Session details</div><div class="panel-caption">Describe the visitor and their activity on the website.</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            month = st.selectbox("Month", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
            visitor_type = st.selectbox("Visitor type", ["Returning_Visitor", "New_Visitor", "Other"])
            weekend = st.selectbox("Weekend visit", [False, True], format_func=lambda x: "Yes" if x else "No")
            special_day = st.slider("Proximity to special day", 0.0, 1.0, 0.0, 0.1)
        with b:
            administrative = st.number_input("Administrative pages", 0, 100, 2)
            administrative_duration = st.number_input("Administrative time (seconds)", 0.0, 50000.0, 30.0, 10.0)
            informational = st.number_input("Informational pages", 0, 100, 1)
            informational_duration = st.number_input("Informational time (seconds)", 0.0, 50000.0, 20.0, 10.0)
            product_related = st.number_input("Product-related pages", 0, 500, 10)
            product_duration = st.number_input("Product-related time (seconds)", 0.0, 100000.0, 300.0, 30.0)
        with c:
            bounce_rate = st.slider("Bounce rate", 0.0, 1.0, 0.02, 0.01)
            exit_rate = st.slider("Exit rate", 0.0, 1.0, 0.04, 0.01)
            page_values = st.number_input("Page value", 0.0, 5000.0, 0.0, 1.0)
            operating_system = st.selectbox("Operating system code", list(range(1, 9)), index=1)
            browser = st.selectbox("Browser code", list(range(1, 14)), index=0)
            region = st.selectbox("Region code", list(range(1, 10)), index=0)
            traffic_type = st.selectbox("Traffic type code", list(range(1, 21)), index=0)
        submitted = st.form_submit_button("Generate prediction", type="primary", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_duration,
            "BounceRates": bounce_rate,
            "ExitRates": exit_rate,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_system,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend,
        }])
        try:
            model = get_model()
            probability = float(model.predict_proba(row)[0, 1])
            prediction = bool(model.predict(row)[0])
            st.write("")
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            result_col, score_col = st.columns([1, 1])
            with result_col:
                st.markdown("<div class='eyebrow'>MODEL RESULT</div>", unsafe_allow_html=True)
                if prediction:
                    st.success("Purchase likely")
                    st.markdown("The model classifies this session as likely to result in a purchase.")
                else:
                    st.warning("Purchase unlikely")
                    st.markdown("The model classifies this session as unlikely to result in a purchase.")
            with score_col:
                st.markdown("<div class='eyebrow'>PURCHASE PROBABILITY</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='metric-value'>{probability:.1%}</div>", unsafe_allow_html=True)
                st.progress(probability)
                st.caption("Estimated probability from the trained classifier")
            st.markdown('</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.error("The trained model could not make a prediction. Check the scikit-learn version in requirements.txt and reinstall dependencies.")
            st.exception(exc)

elif page == "Audience insights":
    page_header("Audience insights", "Explore how visitor characteristics relate to purchase behaviour.")
    visitor = data.groupby("VisitorType", as_index=False).agg(Sessions=("Revenue", "size"), Purchases=("Revenue", "sum"))
    visitor["Purchase rate"] = visitor.Purchases / visitor.Sessions
    month = data.groupby("Month", as_index=False).agg(Sessions=("Revenue", "size"), Purchases=("Revenue", "sum"))
    month["Purchase rate"] = month.Purchases / month.Sessions
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Purchase rate by visitor type", "Percentage of sessions that resulted in revenue")
        fig = px.bar(visitor, x="VisitorType", y="Purchase rate", text=visitor["Purchase rate"].map(lambda x:f"{x:.1%}"),
                     color_discrete_sequence=["#176b5b"])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=340, margin=dict(l=0,r=8,t=15,b=0), paper_bgcolor="white", plot_bgcolor="white",
                          yaxis=dict(tickformat=".0%", range=[0, max(visitor["Purchase rate"])*1.25], gridcolor="#edf1f3"), xaxis_title="", yaxis_title="Purchase rate")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading("Weekend vs weekday", "Compare the share of sessions with a purchase")
        weekend = data.groupby("Weekend", as_index=False).agg(Sessions=("Revenue", "size"), Purchases=("Revenue", "sum"))
        weekend["Purchase rate"] = weekend.Purchases / weekend.Sessions
        weekend["Day"] = weekend.Weekend.map({True:"Weekend", False:"Weekday"})
        fig = px.bar(weekend, x="Day", y="Purchase rate", text=weekend["Purchase rate"].map(lambda x:f"{x:.1%}"), color_discrete_sequence=["#176b5b"])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=340, margin=dict(l=0,r=8,t=15,b=0), paper_bgcolor="white", plot_bgcolor="white",
                          yaxis=dict(tickformat=".0%", range=[0, max(weekend["Purchase rate"])*1.25], gridcolor="#edf1f3"), xaxis_title="", yaxis_title="Purchase rate")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
        st.markdown('</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    panel_heading("Session depth and purchase outcome", "Distribution of product-related page views")
    fig = px.histogram(data, x="ProductRelated", color="Revenue", nbins=40, barmode="overlay", opacity=.78,
                       color_discrete_map={True:"#176b5b",False:"#cbd6dc"}, labels={"Revenue":"Purchase", "ProductRelated":"Product-related pages"})
    fig.update_layout(height=330, margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="white", plot_bgcolor="white",
                      xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#edf1f3"), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
    st.markdown('</div>', unsafe_allow_html=True)

else:
    page_header("Model performance", "Evaluation results from the project's held-out test split.", "MODEL MONITORING")
    try:
        m = get_metrics(data)
        st.caption("Evaluation uses an 80/20 stratified train-test split with random_state=42, matching the training and evaluation scripts.")
        c1,c2,c3,c4,c5 = st.columns(5)
        with c1: metric_card("Accuracy", format_pct(m["accuracy"]))
        with c2: metric_card("Precision", format_pct(m["precision"]))
        with c3: metric_card("Recall", format_pct(m["recall"]))
        with c4: metric_card("F1 score", format_pct(m["f1"]))
        with c5: metric_card("ROC-AUC", f"{m['auc']:.3f}")
        st.write("")
        cm = pd.crosstab(pd.Series(m["actual"].to_numpy(), name="Actual"), pd.Series(m["predicted"], name="Predicted"))
        cm = cm.reindex(index=[0,1], columns=[0,1], fill_value=0)
        left,right = st.columns(2)
        with left:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            panel_heading("Confusion matrix", "Counts of correct and incorrect classifications")
            fig = px.imshow(cm.values, text_auto=True, color_continuous_scale=[[0,"#f0f5f3"],[1,"#176b5b"]],
                            x=["No purchase", "Purchase"], y=["No purchase", "Purchase"], aspect="auto")
            fig.update_layout(height=340, margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="white", coloraxis_showscale=False,
                              xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            panel_heading("ROC curve", "True positive rate against false positive rate")
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(m["actual"], m["probability"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model · AUC {m['auc']:.3f}", line=dict(color="#176b5b", width=3)))
            fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Baseline", line=dict(color="#cbd6dc", dash="dash")))
            fig.update_layout(height=340, margin=dict(l=0,r=0,t=10,b=0), paper_bgcolor="white", plot_bgcolor="white",
                              xaxis_title="False positive rate", yaxis_title="True positive rate", xaxis=dict(range=[0,1],gridcolor="#edf1f3"),
                              yaxis=dict(range=[0,1],gridcolor="#edf1f3"), legend=dict(orientation="h",y=1.12,x=0))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
            st.markdown('</div>', unsafe_allow_html=True)
    except Exception as exc:
        st.error("The model could not be loaded or evaluated in this environment.")
        st.markdown("Install the exact dependencies listed in `requirements.txt`. The supplied model was serialized with a specific scikit-learn version; loading it with a different version can fail.")
        with st.expander("Technical details"):
            st.code(str(exc))

st.markdown("<div class='footer'>Ecommerce Insights · Online Shoppers Purchasing Intention · For analytical use</div>", unsafe_allow_html=True)
