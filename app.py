"""
Simple dashboard: predict road speed, and plan deliveries with the savings against planning without this project.

Run:  .venv/bin/python -m streamlit run app.py
Needs the models made by train_models.py (models/ folder).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

HERE = Path(__file__).parent
MAROON, GOLD, GRAY, GREEN, RED = "#9C1548", "#D0951E", "#BDB3B7", "#2E7D32", "#C62828"

st.set_page_config(page_title="Carbon-Efficient Delivery", page_icon="🚚", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, p, li, label, .stMarkdown { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #7A1038 !important; }
.block-container { padding-top: 2rem; max-width: 1150px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #7A1038 0%, #9C1548 65%, #B4245A 100%); }
section[data-testid="stSidebar"] * { color: #FFF4F7 !important; }
.hero { background: radial-gradient(circle at 85% 20%, rgba(242,194,0,.35), transparent 40%), linear-gradient(120deg, #7A1038, #9C1548 55%, #C2306A);
  border-radius: 20px; padding: 28px 32px; color: #fff; margin-bottom: 1.3rem; box-shadow: 0 10px 26px rgba(122,16,56,.22); }
.hero h1 { color: #fff !important; font-size: 2rem; margin: 0 0 .3rem 0; }
.hero p { color: #FCE8EF; margin: 0; font-size: 1.02rem; }
.big { background: #fff; border-radius: 18px; padding: 22px 24px; border: 1px solid #F0E3E8; box-shadow: 0 6px 18px rgba(0,0,0,.05); text-align: center; }
.big .lbl { text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; color: #6B5D62; }
.big .val { font-family: 'Fraunces', serif; font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 6px 0; }
.big .sub { font-size: .9rem; color: #6B5D62; }
.step { font-family: 'Fraunces', serif; font-size: 1.3rem; color: #7A1038; margin: 1.2rem 0 .4rem 0; }
@media (max-width: 760px) { .hero h1 { font-size: 1.4rem; } .big .val { font-size: 2rem; } }
</style>
""", unsafe_allow_html=True)


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def big(col, label, value, sub, color="#7A1038"):
    col.markdown(f'<div class="big"><div class="lbl">{label}</div><div class="val" style="color:{color}">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def hhmm(minutes):
    t = 8 * 60 + int(round(minutes))
    return f"{t // 60:02d}:{t % 60:02d}"


def to_min(text):
    t = str(text).strip()
    if ":" not in t:
        return float(t)
    h, m = t.split(":")[:2]
    return int(h) * 60 + int(m) - 8 * 60


@st.cache_resource
def load_speed_model():
    m = xgb.XGBRegressor()
    m.load_model(str(HERE / "models" / "speed_xgb.json"))
    return m, json.load(open(HERE / "models" / "speed_meta.json"))


if not (HERE / "models" / "speed_xgb.json").exists():
    st.error("Models not found. Run `.venv/bin/python train_models.py` once, then reload.")
    st.stop()

st.sidebar.markdown("## 🚚 Carbon-efficient delivery")
page = st.sidebar.radio("Page", ["Predict road speed", "Plan my deliveries"])
st.sidebar.markdown("---")
st.sidebar.caption("Guide: K. V. Nagaraja  \nMedapati Ram Teja Reddy · BL.SC.P2DSC26032")

# ============================================================================ page 1
if page == "Predict road speed":
    hero("Predict road speed", "Tell the model what you saw this morning; it predicts the speed for any hour of the day.")
    model, meta = load_speed_model()

    c1, c2, c3 = st.columns(3)
    day = c1.radio("Day", ["Weekday", "Weekend"], horizontal=True)
    we = int(day == "Weekend")
    hour = c1.slider("Hour", 8, 20, 9, format="%d:00")
    prof = meta["profile_weekend" if we else "profile_weekday"]
    pm7 = meta["pm7_weekend" if we else "pm7_weekday"]
    typ = prof[str(hour)][0]
    v7 = c2.number_input("Speed at 7:00 am today (km/h)", 3.0, 130.0, round(pm7, 1), 1.0, help=f"normal: {pm7:.0f} km/h")
    yday = c2.number_input("Same hour yesterday (km/h)", 3.0, 130.0, round(typ, 1), 1.0, help=f"normal: {typ:.0f} km/h")
    lweek = c3.number_input("Same hour last week (km/h)", 3.0, 130.0, round(typ, 1), 1.0, help=f"normal: {typ:.0f} km/h")

    def row(h, lag1_off=yday - typ, lag7_off=lweek - typ):
        pm_, ps_ = prof[str(h)]
        dev, dec = v7 - pm7, np.exp(-(h - 7) / 3)
        return [pm_, ps_, pm_ + lag1_off, pm_ + lag7_off, v7, dev, dev * dec, dev, dev * dec, we,
                np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]

    vhat = float(model.predict(pd.DataFrame([row(hour)], columns=meta["features"]))[0])
    lo, hi = vhat / (1 + meta["rel_error_q95"]), vhat / (1 + meta["rel_error_q05"])
    st.write("")
    k = st.columns(3)
    big(k[0], f"Predicted speed at {hour}:00", f"{vhat:.0f} km/h", f"normal for this hour: {typ:.0f} km/h")
    big(k[1], "Likely range (90%)", f"{lo:.0f}–{hi:.0f}", "km/h")
    big(k[2], "10 km would take", f"{10 / vhat * 60:.0f} min", f"up to {10 / lo * 60:.0f} min on a bad day")

    hrs = list(range(8, 21))
    pred = model.predict(pd.DataFrame([row(h) for h in hrs], columns=meta["features"]))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hrs + hrs[::-1], y=list(pred / (1 + meta["rel_error_q05"])) + list(pred / (1 + meta["rel_error_q95"]))[::-1],
                             fill="toself", fillcolor="rgba(156,21,72,.10)", line=dict(width=0), name="likely range"))
    fig.add_trace(go.Scatter(x=hrs, y=[prof[str(h)][0] for h in hrs], line=dict(color=GRAY, dash="dash"), name="normal day"))
    fig.add_trace(go.Scatter(x=hrs, y=pred, line=dict(color=MAROON, width=3), mode="lines+markers", name="today's forecast"))
    fig.update_layout(title="Today's forecast, hour by hour", height=380, plot_bgcolor="white", font=dict(family="Inter"),
                      xaxis=dict(title="hour", dtick=1), yaxis=dict(title="km/h", gridcolor="#eee"), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"XGBoost model (validation error {meta['val_mae_kmh']:.1f} km/h). The range comes from conformal calibration on held-out days.")

# ============================================================================ page 2
else:
    from planner import Instance, Settings, example_customers

    hero("Plan my deliveries", "Enter your customers, press Plan, and see the routes, the vans and how much the project saves.")

    st.markdown('<div class="step">1 · Your customers</div>', unsafe_allow_html=True)
    st.caption("First row is the depot. x and y are kilometres from the depot; slots are clock times. Edit, add rows, or upload a CSV.")
    up = st.file_uploader("Upload CSV (same columns as the table)", type="csv", label_visibility="collapsed")
    if up is not None:
        base = pd.read_csv(up)
    else:
        ex = example_customers()
        base = ex.assign(slot_start=ex["slot_start"].map(hhmm), slot_end=ex["slot_end"].map(hhmm))
    cust = st.data_editor(base, num_rows="dynamic", width="stretch", height=300, key="cust")

    with st.expander("Settings (optional)"):
        a, b, c_ = st.columns(3)
        ff = a.slider("Road speed limit (km/h)", 20, 70, 40)
        cap = b.number_input("Van capacity (kg)", 50, 5000, 1000, 50)
        days = c_.number_input("Working days per year", 100, 365, 300, 5)

    if st.button("🚚  Plan my deliveries", type="primary", width="stretch"):
        try:
            c = cust.dropna(subset=["x_km", "y_km"]).copy()
            c["slot_start"] = c["slot_start"].map(to_min)
            c["slot_end"] = c["slot_end"].map(to_min)
            c[["demand_kg", "service_min"]] = c[["demand_kg", "service_min"]].fillna(0)
            assert len(c) >= 3, "add at least two customers after the depot"
            assert not (c["slot_end"] <= c["slot_start"]).iloc[1:].any(), "every slot must end after it starts"
        except Exception as e:
            st.error(f"Please check the table: {e}")
            st.stop()
        inst = Instance(c, Settings(free_flow_kmh=ff, capacity_kg=cap, rho=1.5, shift_min=float(min(max(c["slot_end"].max() + 90, 480), 720))))
        with st.spinner("Predicting traffic, planning routes and testing on real traffic days…"):
            before, ours = inst.plan_before(), inst.plan(True)
            if before is None or ours is None:
                st.error("No plan possible: the slots are too tight for the distances. Widen the slots or raise the speed.")
                st.stop()
            st.session_state["res"] = (c, before, inst.evaluate(before, 30), ours, inst.evaluate(ours, 30), days)

    if "res" in st.session_state:
        c, before, evb, ours, evo, days = st.session_state["res"]

        # ---- 2 routes
        st.markdown('<div class="step">2 · Your routes</div>', unsafe_allow_html=True)
        colors = [MAROON, GOLD, "#5B6C8F", GREEN, "#7B1FA2", "#00838F", "#EF6C00", "#5D4037", "#455A64", "#C2185B", "#689F38", "#303F9F"]
        left, right = st.columns([3, 2])
        fig = go.Figure()
        vans = []
        for i, r in enumerate(ours["routes"]):
            path = [0] + r["stops"] + [0]
            fig.add_trace(go.Scatter(x=c["x_km"].values[path], y=c["y_km"].values[path], mode="lines+markers",
                                     line=dict(color=colors[i % 12], width=3), marker=dict(size=9), name=f"Van {i + 1}",
                                     text=[c["name"].values[n] for n in path], hovertemplate="%{text}<extra></extra>"))
            vans.append({"Van": f"Van {i + 1}", "Leaves": hhmm(r["start"]), "Customers": len(r["stops"]),
                         "Load kg": int(c["demand_kg"].values[r["stops"]].sum()),
                         "Order": " → ".join(str(c["name"].values[n]).replace("Customer ", "C") for n in r["stops"])})
        fig.add_trace(go.Scatter(x=[c["x_km"].values[0]], y=[c["y_km"].values[0]], mode="markers+text", text=["Depot"],
                                 textposition="top center", marker=dict(size=18, color="black", symbol="square"), showlegend=False))
        fig.update_layout(height=430, plot_bgcolor="white", margin=dict(t=10, l=10, r=10, b=10), font=dict(family="Inter"),
                          xaxis=dict(title="km", gridcolor="#eee", scaleanchor="y"), yaxis=dict(title="km", gridcolor="#eee"),
                          legend=dict(orientation="h", y=-0.15))
        left.plotly_chart(fig, width="stretch")
        right.dataframe(pd.DataFrame(vans), hide_index=True, width="stretch")
        if ours["dropped"]:
            st.warning(f"{len(ours['dropped'])} customer(s) cannot be reached inside their slot and were left out.")

        # ---- 3 savings
        st.markdown('<div class="step">3 · What the project saves</div>', unsafe_allow_html=True)
        st.caption("Compared with planning the same customers the usual way (map speeds, no traffic prediction, no safety margin). "
                   "Both plans are driven through the same 30 real traffic days.")
        mb, mo = evb.mean(), evo.mean()
        co2_saved = mb["co2_kg"] - mo["co2_kg"]
        time_saved_min = (mb["drive_h"] - mo["drive_h"]) * 60 + (mb["late_min_total"] - mo["late_min_total"])
        late_avoided = mb["late"] - mo["late"]

        def sign(x, unit, dec=1):
            if round(abs(x), dec) == 0:
                return f"0 {unit}", "change", GRAY
            word = "saved" if x > 0 else "extra"
            return f"{abs(x):.{dec}f} {unit}", word, (GREEN if x > 0 else RED)

        k = st.columns(3)
        v, w, col = sign(co2_saved, "kg", 2)
        big(k[0], f"CO₂ {w} per day", v, f"{abs(co2_saved) / mb['co2_kg'] * 100:.1f}% · {abs(co2_saved) * days / 1000:.2f} t per year", col)
        v, w, col = sign(time_saved_min, "min", 0)
        big(k[1], f"Time {w} per day", v, f"driving + lateness · {abs(time_saved_min) * days / 60:.0f} h per year", col)
        big(k[2], "Late deliveries avoided", f"{late_avoided:.1f}", f"per day · on time {mb['on_time_%']:.1f}% → {mo['on_time_%']:.1f}%",
            GREEN if late_avoided >= 0 else RED)

        st.write("")
        tab = pd.DataFrame({
            "Per day": ["Customers on time", "Late deliveries", "Minutes late (total)", "Driving time (h)", "CO₂ (kg)", "Diesel (L)", "Vans"],
            "Before (usual planning)": [f"{mb['on_time_%']:.1f}%", f"{mb['late']:.2f}", f"{mb['late_min_total']:.1f}", f"{mb['drive_h']:.2f}",
                                        f"{mb['co2_kg']:.2f}", f"{mb['diesel_L']:.2f}", str(len(before["routes"]))],
            "With this project": [f"{mo['on_time_%']:.1f}%", f"{mo['late']:.2f}", f"{mo['late_min_total']:.1f}", f"{mo['drive_h']:.2f}",
                                  f"{mo['co2_kg']:.2f}", f"{mo['diesel_L']:.2f}", str(len(ours["routes"]))],
        })
        st.dataframe(tab, hide_index=True, width="stretch")
        st.caption("Green = saved, red = extra. A safer plan can cost some CO₂ or driving time; its main gain is deliveries that arrive inside their slot.")
