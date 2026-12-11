"""
AedesAlert MY - Dengue Surge Early Warning Dashboard
BIT34503 Data Science Project (SDG 3: Good Health and Well-being)

Run locally : streamlit run app.py

Files needed in the same folder (or in a "data/" subfolder):
  master_dataset.csv     Phase 4 output (weekly cases + weather)
  predictions.csv        Phase 7-8 output (forecast, surge probability, alert level)
  decision_rules.csv     Phase 8 output (optional)
  model_comparison.csv   Phase 7 output (optional)
  summary.json           Phase 7-8 output (optional)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AedesAlert MY", page_icon="🦟", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.stApp { background: #f4f7f5; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1350px; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e3ebe6; }
h1, h2, h3, h4 { color: #0f2e2b !important; letter-spacing: -0.01em; }
h3 { font-size: 1.15rem !important; font-weight: 700 !important; }

.hero {
    background: linear-gradient(120deg, #0b4f4a 0%, #1f7a5a 55%, #4c9f38 100%);
    border-radius: 22px; padding: 26px 30px; color: #fff; margin-bottom: 16px;
    box-shadow: 0 10px 30px rgba(11, 79, 74, 0.18); position: relative; overflow: hidden;
}
.hero:after {
    content: "🦟"; position: absolute; right: 28px; top: 10px; font-size: 92px; opacity: 0.16;
}
.hero h1 { color: #fff !important; font-size: 2.0rem; font-weight: 800; margin: 0 0 4px 0; padding: 0; }
.hero p { margin: 0; opacity: 0.92; font-size: 0.98rem; }
.chip {
    display: inline-block; background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.3);
    padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; margin: 12px 6px 0 0;
}

.alert {
    border-radius: 16px; padding: 14px 20px; margin-bottom: 16px; display: flex; align-items: center;
    gap: 14px; font-weight: 600; font-size: 1.02rem; box-shadow: 0 4px 14px rgba(15, 46, 43, 0.06);
}
.alert .dot { font-size: 1.6rem; line-height: 1; }
.alert .lvl { font-weight: 800; letter-spacing: 0.04em; }
.alert .sub { font-weight: 500; opacity: 0.85; font-size: 0.92rem; }

.kpi {
    background: #fff; border-radius: 18px; padding: 16px 18px 14px 18px; height: 100%;
    box-shadow: 0 4px 16px rgba(15, 46, 43, 0.06); border: 1px solid #e6eee9;
    border-top: 5px solid var(--accent);
}
.kpi .label { color: #5b6f6a; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi .value { color: #0f2e2b; font-size: 1.95rem; font-weight: 800; margin: 4px 0 2px 0; }
.kpi .sub { color: #6b7d78; font-size: 0.82rem; }

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-radius: 18px !important; border: 1px solid #e6eee9 !important;
    box-shadow: 0 4px 16px rgba(15, 46, 43, 0.05);
}
div[data-testid="stMetric"] {
    background: #fff; border-radius: 16px; padding: 12px 16px; border: 1px solid #e6eee9;
    box-shadow: 0 3px 12px rgba(15, 46, 43, 0.04);
}
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: #fff; border-radius: 12px 12px 0 0; padding: 10px 16px; font-weight: 600;
    border: 1px solid #e6eee9; border-bottom: none;
}
.stTabs [aria-selected="true"] { background: #e8f4ec; color: #0b4f4a !important; }
.action-box {
    border-radius: 16px; padding: 16px 20px; margin-bottom: 12px; border: 1px solid #e6eee9;
    border-left: 8px solid var(--accent); background: #fff;
}
.brand { font-size: 1.35rem; font-weight: 800; color: #0b4f4a; }
.brand-sub { color: #6b7d78; font-size: 0.85rem; margin-top: -4px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
HERE = Path(__file__).parent
SURGE_RATIO = 1.20           # surge = cases >= 1.2 x 4-week baseline (Member 4 definition)
COST_YELLOW, COST_RED = 5, 2  # missed surge cost / false alarm cost (Member 4 assumptions)
DEFAULT_YELLOW, DEFAULT_RED = 0.25, 0.59   # used only if summary.json is missing

COLOURS = {"Green": "#3fa34d", "Yellow": "#f2b705", "Red": "#e0473e"}
SOFT = {"Green": "#e7f5e9", "Yellow": "#fff6d6", "Red": "#fde8e6"}
DOTS = {"Green": "🟢", "Yellow": "🟡", "Red": "🔴"}
INK, BLUE, TEAL, GREY = "#0f2e2b", "#2f6fb0", "#1f9e89", "#a8b5b0"

DEFAULT_ACTIONS = {
    "Green": "Routine surveillance. Keep weekly search-and-destroy of breeding sites and community clean-ups.",
    "Yellow": "Prepare. Intensify breeding-site inspections and larviciding in areas with recent cases. "
              "Push public reminders to clean, cover and discard water containers. Check fogging stock and team rosters.",
    "Red": "Respond. Surge likely next week. Do everything in Yellow, plus targeted fogging around reported cases, "
           "community clean-up campaigns and alerts to clinics and hospitals to prepare for more patients.",
}


def find_file(name):
    for p in (HERE / name, HERE / "data" / name):
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Load files
# ---------------------------------------------------------------------------
@st.cache_data
def load_all():
    files = {n: find_file(n) for n in ("master_dataset.csv", "predictions.csv", "decision_rules.csv",
                                       "model_comparison.csv", "summary.json")}
    missing = [n for n in ("master_dataset.csv", "predictions.csv") if files[n] is None]
    if missing:
        return None, missing

    master = pd.read_csv(files["master_dataset.csv"], parse_dates=["week_start"]).sort_values("week_start")
    master["cases"] = master["dengue_cases_filled"]

    pred = pd.read_csv(files["predictions.csv"], parse_dates=["week_start"]).sort_values("week_start")
    pred = pred.reset_index(drop=True)
    pred["is_missing_record"] = pred["is_missing_record"].astype(str).str.lower().isin(["1", "true"])
    pred["surge_line"] = SURGE_RATIO * pred["case_baseline_4w"]
    pred = pred.merge(master[["week_start", "rainfall_mm", "temperature_c", "humidity_pct"]],
                      on="week_start", how="left")

    rules = pd.read_csv(files["decision_rules.csv"]) if files["decision_rules.csv"] else None
    comparison = pd.read_csv(files["model_comparison.csv"]) if files["model_comparison.csv"] else None
    summary = json.loads(files["summary.json"].read_text()) if files["summary.json"] else {}
    return {"master": master, "pred": pred, "rules": rules, "comparison": comparison,
            "summary": summary}, []


data, missing = load_all()
if data is None:
    st.error("Missing file(s): " + ", ".join(f"`{m}`" for m in missing) +
             ". Put them in the same folder as app.py (or in a `data/` folder).")
    st.stop()

master, pred, rules, comparison, summary = (data[k] for k in
                                            ("master", "pred", "rules", "comparison", "summary"))

T_YELLOW_DEFAULT = float(summary.get("yellow_threshold", DEFAULT_YELLOW))
T_RED_DEFAULT = float(summary.get("red_threshold", DEFAULT_RED))
HIGH_BURDEN = float(summary.get("high_burden_cases", master["cases"].quantile(0.75)))

ACTIONS = dict(DEFAULT_ACTIONS)
if rules is not None and {"Alert level", "Action"} <= set(rules.columns):
    for _, r in rules.iterrows():
        if r["Alert level"] in ACTIONS:
            ACTIONS[r["Alert level"]] = r["Action"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def level_of(p, t_yellow, t_red):
    if pd.isna(p):
        return ""
    return "Red" if p >= t_red else "Yellow" if p >= t_yellow else "Green"


def gauge(prob_pct, t_yellow, t_red):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "font": {"size": 46}, "valueformat": ".0f"},
        title={"text": "Probability of a surge this week", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "ticksuffix": "%"},
            "bar": {"color": INK, "thickness": 0.22},
            "steps": [
                {"range": [0, t_yellow * 100], "color": COLOURS["Green"]},
                {"range": [t_yellow * 100, t_red * 100], "color": COLOURS["Yellow"]},
                {"range": [t_red * 100, 100], "color": COLOURS["Red"]},
            ],
            "threshold": {"line": {"color": INK, "width": 4}, "thickness": 0.85, "value": prob_pct},
        },
    ))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def cost(truth, alert, ratio):
    return ratio * int((truth & ~alert).sum()) + int((~truth & alert).sum())


def roc_points(truth, prob):
    order = np.argsort(-prob)
    t = truth[order]
    tps, fps = np.cumsum(t), np.cumsum(~t)
    tpr = np.r_[0, tps / max(t.sum(), 1)]
    fpr = np.r_[0, fps / max((~t).sum(), 1)]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def fmt_week(ts):
    return f"{ts:%d %b %Y}"


def style_fig(fig):
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif", size=13, color="#3b4f4a"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        title_font=dict(size=15, color="#0f2e2b"),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#d9e4de"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#d9e4de", zeroline=False)
    fig.update_yaxes(gridcolor="#edf2ef", zeroline=False, linecolor="#d9e4de")
    return fig


def kpi(col, label, value, sub, accent):
    col.markdown(f"""<div class="kpi" style="--accent:{accent}"><div class="label">{label}</div>
        <div class="value">{value}</div><div class="sub">{sub}</div></div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.markdown('<div class="brand">🦟 AedesAlert MY</div>'
                    '<div class="brand-sub">Dengue surge early warning · SDG 3</div>', unsafe_allow_html=True)

st.sidebar.subheader("Filters")
week_lookup = {fmt_week(w): w for w in pred["week_start"]}
week_labels = list(week_lookup)
selected_label = st.sidebar.select_slider(
    "Forecast week", options=week_labels, value=week_labels[-1],
    help="The week the forecast is issued for. Forecasts use only data available before the week starts.")
selected_week = week_lookup[selected_label]

min_d, max_d = pred["week_start"].min().date(), pred["week_start"].max().date()
date_range = st.sidebar.slider("Chart time horizon", min_value=min_d, max_value=max_d,
                               value=(pd.Timestamp("2020-01-01").date() if max_d.year >= 2020 else min_d, max_d),
                               format="MMM YYYY")

view_mode = st.sidebar.radio("Weeks to show", ["All forecast weeks", "Holdout only (2020–2022)"],
                             help="Holdout weeks were never used to train or tune the model.")

st.sidebar.subheader("Alert sensitivity")
t_yellow, t_red = st.sidebar.slider(
    "Yellow and Red thresholds (surge probability)", 0.0, 1.0,
    (T_YELLOW_DEFAULT, T_RED_DEFAULT), step=0.01,
    help=f"Default: Yellow ≥ {T_YELLOW_DEFAULT:.2f}, Red ≥ {T_RED_DEFAULT:.2f}, chosen by Member 4 to "
         f"minimise cost ({COST_YELLOW}:1 and {COST_RED}:1 miss-to-false-alarm cost).")
if (t_yellow, t_red) != (T_YELLOW_DEFAULT, T_RED_DEFAULT):
    st.sidebar.caption(f"⚠️ Custom thresholds. Default is {T_YELLOW_DEFAULT:.2f} / {T_RED_DEFAULT:.2f}.")

st.sidebar.divider()
st.sidebar.caption(
    "**Data:** Ministry of Health Malaysia weekly dengue cases (national); "
    "ERA5 weather via Open-Meteo for Kuala Lumpur (proxy).  \n"
    "**Models:** Random Forest forecast and surge classifier (Member 4, Phases 7–8).")

# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------
pred["level"] = [level_of(p, t_yellow, t_red) for p in pred["surge_probability"]]
view = pred[(pred["week_start"].dt.date >= date_range[0]) & (pred["week_start"].dt.date <= date_range[1])]
if view_mode.startswith("Holdout"):
    view = view[view["prediction_type"] == "holdout"]
if view.empty:
    st.warning("No weeks in this selection. Widen the chart time horizon.")
    st.stop()

cur = pred[pred["week_start"] == selected_week].iloc[0]
prob_pct = float(cur["surge_probability"]) * 100
level = cur["level"]

# ---------------------------------------------------------------------------
# Header and alert banner
# ---------------------------------------------------------------------------
week_type = "Holdout (unseen) week" if cur["prediction_type"] == "holdout" else "Cross-validation week"
st.markdown(f"""<div class="hero"><h1>AedesAlert MY</h1>
    <p>Dengue surge early warning for Malaysia · from data to decision</p>
    <span class="chip">🌏 SDG 3 · Good Health</span><span class="chip">📅 Week of {fmt_week(cur['week_start'])}</span>
    <span class="chip">🔬 {week_type}</span></div>""", unsafe_allow_html=True)

headline = {"Green": "Routine surveillance", "Yellow": "Prepare: preventive action",
            "Red": "Respond: surge likely"}[level]
st.markdown(f"""<div class="alert" style="background:{SOFT[level]};border:1px solid {COLOURS[level]};color:#0f2e2b;">
    <span class="dot">{DOTS[level]}</span>
    <div><span class="lvl" style="color:{COLOURS[level] if level != 'Yellow' else '#9a7400'}">{level.upper()} ALERT</span>
    &nbsp;·&nbsp; {prob_pct:.0f}% chance of a surge &nbsp;·&nbsp; {headline}<br>
    <span class="sub">A surge means cases at least {SURGE_RATIO - 1:.0%} above the recent 4-week baseline.</span></div>
    </div>""", unsafe_allow_html=True)
if cur["predicted_cases"] >= HIGH_BURDEN:
    st.info(f"**High-burden flag:** forecast of {cur['predicted_cases']:,.0f} cases is above "
            f"{HIGH_BURDEN:,.0f} (training 75th percentile). Keep treatment capacity and reporting "
            f"staff ready, even without a surge.")

# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
actual_txt = f"{cur['actual_cases']:,.0f}" + (" (estimated)" if cur["is_missing_record"] else "")
kpi(k1, "📍 Active region", "Malaysia", "National cases · KL weather proxy", "#2f6fb0")
kpi(k2, "📈 Forecast cases", f"{cur['predicted_cases']:,.0f}",
    f"80% range {cur['predicted_low_80']:,.0f} – {cur['predicted_high_80']:,.0f}", TEAL)
kpi(k3, "📊 Baseline (4-wk mean)", f"{cur['case_baseline_4w']:,.0f}",
    f"Actual that week: {actual_txt}", "#8a9b96")
kpi(k4, "⚠️ Surge risk", f"{prob_pct:.0f}%", f"{DOTS[level]} {level} alert", COLOURS[level])
st.write("")

# ---------------------------------------------------------------------------
# Fever chart + gauge
# ---------------------------------------------------------------------------
left, right = st.columns([2.3, 1])
with left.container(border=True):
    st.subheader("🌡️ Fever chart: weekly cases vs surge warning line")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["predicted_high_80"], line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["predicted_low_80"], line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(31,158,137,0.16)", name="80% forecast range",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["actual_cases"], name="Actual cases",
                             line=dict(color=INK, width=2)))
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["predicted_cases"], name="Forecast",
                             line=dict(color=TEAL, width=1.6)))
    fig.add_trace(go.Scatter(x=view["week_start"], y=view["surge_line"],
                             name=f"Surge warning line ({SURGE_RATIO:.1f} × baseline)",
                             line=dict(color=COLOURS["Red"], width=1.6, dash="dash")))
    surge = view[view["actual_surge"] == 1]
    fig.add_trace(go.Scatter(x=surge["week_start"], y=surge["actual_cases"], mode="markers",
                             name="Actual surge week",
                             marker=dict(symbol="circle-open", color=COLOURS["Red"], size=9, line=dict(width=2))))
    strip_y = -0.07 * float(view["actual_cases"].max())
    for lvl in ("Green", "Yellow", "Red"):
        m = view[view["level"] == lvl]
        fig.add_trace(go.Scatter(x=m["week_start"], y=[strip_y] * len(m), mode="markers",
                                 name=f"{lvl} alert", marker=dict(symbol="square", size=7, color=COLOURS[lvl]),
                                 hovertemplate="%{x|%d %b %Y}: " + lvl + "<extra></extra>"))
    fig.add_vline(x=selected_week, line=dict(color=GREY, width=1, dash="dot"))
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.18), yaxis_title="Cases per week")
    st.plotly_chart(style_fig(fig), width="stretch")
    st.caption("Squares along the bottom show the weekly alert level. Circles mark weeks when cases "
               "actually surged. The dotted line marks the selected forecast week.")

with right.container(border=True):
    st.subheader("🎯 Early warning gauge")
    st.plotly_chart(style_fig(gauge(prob_pct, t_yellow, t_red)), width="stretch")
    st.caption(f"Green < {t_yellow:.0%} · Yellow {t_yellow:.0%}–{t_red:.0%} · Red ≥ {t_red:.0%}")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_presc, tab_diag, tab_model, tab_data = st.tabs(
    ["🛡️ What should we do?", "🔍 Diagnostic: why cases rise", "📈 Model performance", "🗂️ Data"])

# --- Prescriptive ---------------------------------------------------------------
with tab_presc:
    st.markdown(
        f"""<div class="action-box" style="--accent:{COLOURS[level]};background:{SOFT[level]};">
        <div style="font-size:20px;font-weight:700;color:{COLOURS[level] if level != 'Yellow' else '#9a7a00'};">
        {level} alert · week of {fmt_week(cur['week_start'])}</div>
        <div style="font-size:16px;margin-top:6px;">{ACTIONS[level]}</div></div>""",
        unsafe_allow_html=True)

    st.markdown("#### Decision rules")
    rules_table = pd.DataFrame([
        {"Alert level": "🔴 Red", "Rule": f"P(surge) ≥ {t_red:.2f}", "Action": ACTIONS["Red"]},
        {"Alert level": "🟡 Yellow", "Rule": f"{t_yellow:.2f} ≤ P(surge) < {t_red:.2f}", "Action": ACTIONS["Yellow"]},
        {"Alert level": "🟢 Green", "Rule": f"P(surge) < {t_yellow:.2f}", "Action": ACTIONS["Green"]},
        {"Alert level": "High-burden flag", "Rule": f"Forecast ≥ {HIGH_BURDEN:,.0f} cases",
         "Action": "Keep treatment capacity and reporting staff ready, even without a surge."},
    ])
    st.dataframe(rules_table, hide_index=True, width="stretch")
    st.caption(f"Default thresholds minimise cost on training data, assuming a missed surge costs "
               f"{COST_YELLOW}× a false alarm for Yellow actions and {COST_RED}× for Red actions.")

    st.markdown("#### Do the rules pay off? (holdout 2020–2022, current thresholds)")
    hold = pred[(pred["prediction_type"] == "holdout") & (pred["actual_surge"] >= 0)]
    truth = hold["actual_surge"].to_numpy() == 1
    alert = hold["surge_probability"].to_numpy() >= t_yellow
    caught, n_surge, false_alarms = int((truth & alert).sum()), int(truth.sum()), int((~truth & alert).sum())
    c_rule = cost(truth, alert, COST_YELLOW)
    c_never = cost(truth, np.zeros_like(truth), COST_YELLOW)
    c_always = cost(truth, np.ones_like(truth), COST_YELLOW)
    p1, p2, p3 = st.columns(3)
    p1.metric("Surges caught (Yellow or Red)", f"{caught} of {n_surge}")
    p2.metric("False alarms", f"{false_alarms} of {len(hold)} weeks")
    p3.metric(f"Cost vs best simple policy ({COST_YELLOW}:1)", f"{c_rule}",
              delta=f"{c_rule - min(c_never, c_always):+d} units", delta_color="inverse")
    pol = go.Figure(go.Bar(x=[c_never, c_always, c_rule], y=["Never act", "Act every week", "AedesAlert rules"],
                           orientation="h", marker_color=[GREY, GREY, TEAL],
                           text=[c_never, c_always, c_rule], textposition="outside"))
    pol.update_layout(height=220, margin=dict(l=10, r=40, t=10, b=10), xaxis_title="Total cost units (lower is better)")
    st.plotly_chart(style_fig(pol), width="stretch")

    st.markdown("#### Alert levels in the chart time horizon")
    counts = view["level"].value_counts().reindex(["Green", "Yellow", "Red"], fill_value=0)
    surge_rate = view[view["actual_surge"] >= 0].groupby("level")["actual_surge"].mean()
    a1, a2, a3 = st.columns(3)
    for col, lvl, icon in [(a1, "Green", "🟢"), (a2, "Yellow", "🟡"), (a3, "Red", "🔴")]:
        rate = surge_rate.get(lvl, np.nan)
        col.metric(f"{icon} {lvl} weeks", int(counts[lvl]),
                   help="Share of these weeks that actually surged: " + ("n/a" if pd.isna(rate) else f"{rate:.0%}"))

# --- Diagnostic -------------------------------------------------------------------
with tab_diag:
    st.markdown("**Which weather signals line up with dengue cases, and how many weeks later?** "
                "Correlation between each weather variable and weekly cases, for weather 0 to 8 weeks earlier "
                "(full master dataset, 2011–2022).")
    m = master.copy()
    # Use log growth vs the 4-week mean so the tenfold change in yearly case levels does not dominate
    m["case_growth"] = np.log1p(m["cases"]) - np.log1p(m["cases"].shift(1).rolling(4).mean())
    variables = {"rainfall_mm": "Rainfall", "temperature_c": "Temperature", "humidity_pct": "Humidity"}
    target_choice = st.radio("Compare weather with", ["Weekly cases", "Case growth vs 4-week mean"],
                             horizontal=True)
    target = "cases" if target_choice == "Weekly cases" else "case_growth"
    lags = list(range(0, 9))
    lag_corr = pd.DataFrame({name: [m[target].corr(m[col].shift(l)) for l in lags]
                             for col, name in variables.items()}, index=lags)

    d1, d2 = st.columns(2)
    with d1:
        bar = go.Figure()
        for name, colour in zip(variables.values(), [BLUE, "#d08a2b", TEAL]):
            bar.add_trace(go.Bar(x=[f"{l} wk" for l in lags], y=lag_corr[name], name=name, marker_color=colour))
        bar.update_layout(title="Lagged correlation with " + target_choice.lower(), height=340,
                          barmode="group", yaxis_title="Pearson r", xaxis_title="Weather lag",
                          margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style_fig(bar), width="stretch")

    with d2:
        var_name = st.selectbox("Scatter variable", list(variables.values()))
        var_col = [c for c, n in variables.items() if n == var_name][0]
        lag = st.slider("Lag (weeks)", 0, 8, 3)
        sc = pd.DataFrame({"x": m[var_col].shift(lag), "y": m[target]}).dropna()
        sfig = go.Figure(go.Scatter(x=sc["x"], y=sc["y"], mode="markers",
                                    marker=dict(color=BLUE, opacity=0.45, size=6), name="Weeks"))
        slope, intercept = np.polyfit(sc["x"], sc["y"], 1)
        xs = np.linspace(sc["x"].min(), sc["x"].max(), 50)
        sfig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="OLS trendline",
                                  line=dict(color=COLOURS["Red"], width=2)))
        r = sc["x"].corr(sc["y"])
        sfig.update_layout(title=f"{var_name} {lag} wk before vs {target_choice.lower()} (r = {r:.2f})",
                           height=340, xaxis_title=var_name, yaxis_title=target_choice,
                           margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
        st.plotly_chart(style_fig(sfig), width="stretch")

    heat = pd.DataFrame({
        "Cases": m["cases"], "Case growth": m["case_growth"],
        "Rain": m["rainfall_mm"], "Rain lag 3": m["rainfall_mm"].shift(3), "Rain lag 4": m["rainfall_mm"].shift(4),
        "Temperature": m["temperature_c"], "Humidity": m["humidity_pct"], "Humidity lag 4": m["humidity_pct"].shift(4),
    }).corr()
    hfig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, zmin=-1, zmax=1,
                                colorscale="RdBu_r", text=np.round(heat.values, 2), texttemplate="%{text}"))
    hfig.update_layout(title="Correlation heatmap", height=420, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(style_fig(hfig), width="stretch")
    st.caption("Correlation shows association, not causation. Weather comes from one Kuala Lumpur grid point, "
               "while cases are national, so weather effects are diluted. Member 4 found the most useful "
               "weather inputs for the forecast were humidity 4 weeks before and rainfall 3–4 weeks before.")

# --- Model performance ---------------------------------------------------------------
with tab_model:
    hold = pred[(pred["prediction_type"] == "holdout") & (pred["actual_surge"] >= 0)]
    obs = hold[~hold["is_missing_record"]]
    mae = float((obs["predicted_cases"] - obs["actual_cases"]).abs().mean())
    truth = hold["actual_surge"].to_numpy() == 1
    prob = hold["surge_probability"].to_numpy()
    fpr, tpr, auc = roc_points(truth, prob)
    covered = float(((obs["actual_cases"] >= obs["predicted_low_80"]) &
                     (obs["actual_cases"] <= obs["predicted_high_80"])).mean())

    st.markdown(
        "**Train 2011–2019, test once on 2020–2022 (holdout, includes the COVID-19 period).** "
        f"Forecast model: {summary.get('forecast_model', 'Random Forest')}. "
        f"Surge model: {summary.get('surge_model', 'Random Forest')}. "
        "Earlier weeks show out-of-fold predictions from 5-fold time-series cross-validation.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holdout ROC-AUC (surge)", f"{summary.get('surge_holdout_roc_auc', auc):.2f}")
    m2.metric("Forecast error (MAE)", f"{summary.get('forecast_holdout_mae', mae):,.0f} cases/wk",
              delta=(f"{summary['forecast_holdout_mae'] - summary['naive_holdout_mae']:+,.0f} vs naive"
                     if {"forecast_holdout_mae", "naive_holdout_mae"} <= set(summary) else None),
              delta_color="inverse")
    m3.metric("80% interval coverage", f"{summary.get('interval_80_coverage', covered):.0%}")
    alert = prob >= t_yellow
    tn, fp = int((~truth & ~alert).sum()), int((~truth & alert).sum())
    fn, tp = int((truth & ~alert).sum()), int((truth & alert).sum())
    m4.metric(f"Recall / precision at {t_yellow:.2f}",
              f"{tp / max(tp + fn, 1):.0%} / {tp / max(tp + fp, 1):.0%}")

    g1, g2 = st.columns(2)
    with g1:
        rfig = go.Figure()
        rfig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"Surge model (AUC {auc:.2f})", line=dict(color=BLUE, width=2)))
        rfig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(color=GREY, dash="dot")))
        rfig.update_layout(title="Holdout ROC curve", height=340, xaxis_title="False positive rate",
                           yaxis_title="True positive rate", margin=dict(l=10, r=10, t=50, b=10),
                           legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style_fig(rfig), width="stretch")
    with g2:
        cm = np.array([[tn, fp], [fn, tp]])
        cfig = go.Figure(go.Heatmap(z=cm, x=["Green", "Yellow or Red"], y=["No surge", "Surge"],
                                    colorscale="Blues", text=cm, texttemplate="%{text}", showscale=False,
                                    textfont={"size": 18}))
        cfig.update_layout(title=f"Holdout confusion matrix · alert at P ≥ {t_yellow:.2f}", height=340,
                           yaxis=dict(autorange="reversed", title="Actual"), xaxis_title="Predicted alert",
                           margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(style_fig(cfig), width="stretch")

    if comparison is not None:
        st.markdown("#### All models compared (Member 4, Phase 7)")
        reg_cols = [c for c in ["Model", "Features", "CV MAE", "Holdout MAE", "Holdout RMSE", "Holdout MAPE %"]
                    if c in comparison.columns]
        clf_cols = [c for c in ["Model", "Features", "CV ROC-AUC", "CV ROC-AUC SD", "Holdout ROC-AUC"]
                    if c in comparison.columns]
        if "Task" in comparison.columns:
            c1, c2 = st.columns(2)
            c1.caption("Forecasting weekly cases (lower is better)")
            c1.dataframe(comparison[comparison["Task"] == "Regression"][reg_cols].round(1),
                         hide_index=True, width="stretch")
            c2.caption("Classifying surge weeks (higher is better)")
            c2.dataframe(comparison[comparison["Task"] != "Regression"][clf_cols].round(3),
                         hide_index=True, width="stretch")
        else:
            st.dataframe(comparison, hide_index=True, width="stretch")

    st.caption("Limitations: national cases with Kuala Lumpur weather as a proxy; no district or population "
               "detail. The surge definition and cost ratios are project assumptions.")

# --- Data -------------------------------------------------------------------------
with tab_data:
    st.markdown(f"Showing **{len(view)} weeks** for the current filters.")
    show = view[["week_start", "actual_cases", "predicted_cases", "predicted_low_80", "predicted_high_80",
                 "case_baseline_4w", "surge_probability", "level", "actual_surge", "prediction_type",
                 "rainfall_mm", "temperature_c", "humidity_pct"]].copy()
    show["week_start"] = show["week_start"].dt.date
    show["surge_probability"] = (show["surge_probability"] * 100).round(1)
    show = show.rename(columns={
        "week_start": "Week start", "actual_cases": "Actual", "predicted_cases": "Forecast",
        "predicted_low_80": "Low 80%", "predicted_high_80": "High 80%", "case_baseline_4w": "Baseline 4-wk",
        "surge_probability": "Surge risk (%)", "level": "Alert", "actual_surge": "Actual surge",
        "prediction_type": "Type", "rainfall_mm": "Rain (mm)", "temperature_c": "Temp (°C)",
        "humidity_pct": "Humidity (%)"})
    st.dataframe(show, hide_index=True, width="stretch")
    st.download_button("Download this table (CSV)", show.to_csv(index=False).encode(),
                       file_name="aedesalert_filtered.csv", mime="text/csv")
