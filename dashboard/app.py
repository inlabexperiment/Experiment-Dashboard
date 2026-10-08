"""
Aquarium Monitoring Dashboard (Streamlit + Supabase)
Supports Microplastic (Devices 1-4) & Macroplastic (Devices 5-8) experiments.
"""
import hmac
import os
import re
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Aquarium Monitoring", layout="wide")

# ----------------------------------------------------------------------------
# Configuration & Metadata Setup
# ----------------------------------------------------------------------------
def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default

SUPABASE_URL = str(secret("SUPABASE_URL", "")).strip().rstrip("/")
SERVICE_KEY = str(secret("SUPABASE_SERVICE_KEY", "")).strip()
APP_PASSWORD = secret("APP_PASSWORD")
DISPLAY_TZ = str(secret("DISPLAY_TZ", "America/New_York"))

DEFAULT_PARAMS = ["CO2 (ppm)", "DO (mg/L)", "SpC (uS/cm)", "Temperature (C)", "pH", "Turbidity/TDS"]
_params = secret("MANUAL_PARAMS")
MANUAL_PARAMS = [p.strip() for p in str(_params).split(",") if p.strip()] if _params else DEFAULT_PARAMS

DEVICES = list(range(1, 9))
POSITIONS = list("ABCDEFGHIJ")
ALL_IDS = [f"{d}{p}" for d in DEVICES for p in POSITIONS]
CO2_DEVICES = [2, 4, 5, 7]
TEMP_COLS = [f"temp_{d}c" for d in DEVICES]
CO2_COLS = [f"co2_{d}c" for d in CO2_DEVICES]
VALUE_COLS = TEMP_COLS + CO2_COLS

SENSORS = {f"temp_{d}c": f"Temp - Dev {d} ({d}C)" for d in DEVICES}
SENSORS.update({f"co2_{d}c": f"CO2 - Dev {d} ({d}C)" for d in CO2_DEVICES})

# Experiment Treatments & Colors
DEVICE_METADATA = {
    # Microplastics Experiment
    1: {"experiment": "Microplastic", "treatment": "High Temp MP", "color": "#E63946"},
    2: {"experiment": "Microplastic", "treatment": "High Temp MP", "color": "#F4A261"},
    3: {"experiment": "Microplastic", "treatment": "Ambient MP", "color": "#1D3557"},
    4: {"experiment": "Microplastic", "treatment": "Ambient MP", "color": "#457B9D"},
    # Macroplastics Experiment
    5: {"experiment": "Macroplastic", "treatment": "High Temp + CO2 Macro", "color": "#D62728"},
    6: {"experiment": "Macroplastic", "treatment": "High Temp + CO2 Macro", "color": "#E377C2"},
    7: {"experiment": "Macroplastic", "treatment": "Ambient Macro", "color": "#2CA02C"},
    8: {"experiment": "Macroplastic", "treatment": "Ambient Macro", "color": "#9467BD"},
}

# Material Marker Shapes mapped to updated metadata content names
MATERIAL_SHAPES = {
    "PS": "circle",
    "Water": "circle-open",
    "Monitoring": "star",
    "PET": "diamond",
    "Mixed MP": "hexagram",
    "PE": "square",
    "Glass": "triangle-up",
    "PP": "diamond",
    "CA": "triangle-down",
    "Mixed": "hexagram",
    "Wood": "square",
    "Unknown": "x",
}

@st.cache_data(ttl=3600)
def load_aquaria_metadata(csv_path="metadata.csv"):
    """Loads exact aquaria metadata from metadata.csv."""
    meta = {}
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            for _, r in df.iterrows():
                aq_id = str(r["Aquaria ID"]).strip()
                dev_match = re.search(r"\d+", aq_id)
                dev = int(dev_match.group()) if dev_match else 1
                content = str(r["Contents"]).strip()
                meta[aq_id] = {
                    "treatment": r.get("Device Treatment", DEVICE_METADATA.get(dev, {}).get("treatment", "N/A")),
                    "material": content,
                    "device": dev,
                    "experiment": "Microplastic" if dev <= 4 else "Macroplastic",
                }
        except Exception:
            pass

    # Fallback initialization for any missing aquaria IDs
    for aq_id in ALL_IDS:
        if aq_id not in meta:
            dev = int(re.search(r"\d+", aq_id).group())
            pos = aq_id[-1]
            content = "Monitoring" if pos == "C" else ("Water" if pos in "AB" else "Mixed")
            meta[aq_id] = {
                "treatment": DEVICE_METADATA.get(dev, {}).get("treatment", "N/A"),
                "material": content,
                "device": dev,
                "experiment": "Microplastic" if dev <= 4 else "Macroplastic",
            }
            
    return meta

AQUARIA_META = load_aquaria_metadata()

RESOLUTIONS = {
    "Auto": None, "Raw (1 min)": 60, "5 min": 300, "15 min": 900,
    "1 hour": 3600, "6 hours": 21600, "1 day": 86400,
}

if not SUPABASE_URL or not SERVICE_KEY:
    st.error("Missing SUPABASE_URL / SUPABASE_SERVICE_KEY in Streamlit Secrets.")
    st.stop()

if APP_PASSWORD:
    if not st.session_state.get("authed"):
        pw = st.text_input("Password", type="password")
        if pw and hmac.compare_digest(pw.encode(), str(APP_PASSWORD).encode()):
            st.session_state["authed"] = True
            st.rerun()
        elif pw:
            st.error("Incorrect password")
        st.stop()

# ----------------------------------------------------------------------------
# Database Helpers
# ----------------------------------------------------------------------------
def _headers(extra=None):
    h = {"apikey": SERVICE_KEY}
    if SERVICE_KEY.count(".") == 2:
        h["Authorization"] = f"Bearer {SERVICE_KEY}"
    if extra: h.update(extra)
    return h

def _check(r):
    if not r.ok: raise RuntimeError(f"Database error {r.status_code}: {r.text[:300]}")
    return r

def rpc(fn, payload):
    r = requests.post(f"{SUPABASE_URL}/rest/v1/rpc/{fn}", headers=_headers({"Content-Type": "application/json"}), json=payload, timeout=120)
    return _check(r).json()

def select_all(table, params, page=1000):
    base = list(params.items()) if isinstance(params, dict) else list(params)
    rows, offset = [], 0
    while True:
        r = requests.get(f"{SUPABASE_URL}/rest/v1/{table}", headers=_headers(), params=base + [("limit", page), ("offset", offset)], timeout=60)
        chunk = _check(r).json()
        rows += chunk
        if len(chunk) < page: return rows
        offset += page

def insert_row(table, row):
    r = requests.post(f"{SUPABASE_URL}/rest/v1/{table}", headers=_headers({"Content-Type": "application/json", "Prefer": "return=minimal"}), json=row, timeout=60)
    _check(r)

def delete_rows(table, params):
    r = requests.delete(f"{SUPABASE_URL}/rest/v1/{table}", headers=_headers(), params=params, timeout=60)
    _check(r)

# ----------------------------------------------------------------------------
# Time & Plotting Helpers
# ----------------------------------------------------------------------------
def now_local_date():
    return pd.Timestamp.now(tz=DISPLAY_TZ).date()

def local_to_utc(naive_dt):
    return pd.Timestamp(naive_dt).tz_localize(DISPLAY_TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")

def with_gaps(s, thresh):
    s = s.dropna()
    if len(s) < 2: return s
    gap = s.index.to_series().diff() > thresh
    breaks = s.index[gap.values] - pd.Timedelta(seconds=1)
    if len(breaks) == 0: return s
    return pd.concat([s, pd.Series(np.nan, index=breaks)]).sort_index()

def same_quantity(prefix, param):
    return bool(param) and param.lower().startswith("temp" if prefix == "temp" else "co2")

# ----------------------------------------------------------------------------
# Cached Data Loaders
# ----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_continuous(start_iso, end_iso, bucket, tmin, tmax, cmin, cmax):
    rows = rpc("get_continuous_binned", {
        "p_start": start_iso, "p_end": end_iso, "p_bucket_seconds": int(bucket),
        "p_temp_min": tmin, "p_temp_max": tmax, "p_co2_min": cmin, "p_co2_max": cmax,
    })
    df = pd.DataFrame(rows)
    if df.empty: return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
    for c in VALUE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return df.sort_values("ts").reset_index(drop=True)

@st.cache_data(ttl=300, show_spinner=False)
def load_manual(start_d, end_d, parameter=None):
    q = [("select", "sample_date,sample_time,aquarium_id,parameter,value"),
         ("sample_date", f"gte.{start_d}"), ("sample_date", f"lte.{end_d}"),
         ("order", "sample_date.asc,aquarium_id.asc,parameter.asc")]
    if parameter: q.append(("parameter", f"eq.{parameter}"))
    df = pd.DataFrame(select_all("measurements", q))
    if df.empty:
        return pd.DataFrame(columns=["sample_date", "sample_time", "aquarium_id", "parameter", "value", "when", "material", "treatment", "device"])
    
    df["sample_date"] = pd.to_datetime(df["sample_date"]).dt.date
    df["when"] = pd.to_datetime(df["sample_date"].astype(str) + " " + df["sample_time"].fillna("12:00:00"))
    
    df["aquarium_id"] = df["aquarium_id"].astype(str).str.strip().str.upper()
    df["device"] = df["aquarium_id"].str.extract(r"(\d+)").astype(int)
    
    # Exact metadata lookup
    df["material"] = df["aquarium_id"].map(lambda x: AQUARIA_META.get(x, {}).get("material", "Unknown"))
    df["treatment"] = df["aquarium_id"].map(lambda x: AQUARIA_META.get(x, {}).get("treatment", "N/A"))
    
    return df

@st.cache_data(ttl=600, show_spinner=False)
def load_sheet(sample_date_str):
    q = [("select", "aquarium_id,parameter,value,sample_time"), ("sample_date", f"eq.{sample_date_str}")]
    df = pd.DataFrame(select_all("measurements", q))
    return df if not df.empty else pd.DataFrame(columns=["aquarium_id", "parameter", "value", "sample_time"])

def clear_manual_caches():
    load_manual.clear()
    load_sheet.clear()

# ----------------------------------------------------------------------------
# Figure Builder (Averaged Manual Data with Std Dev)
# ----------------------------------------------------------------------------
def build_experiment_figure(df, prefix, devices, x_range, gap, ytitle, exp_title, overlay_param, manual_df):
    fig = go.Figure()
    indexed = df.set_index("ts") if not df.empty else pd.DataFrame()
    
    # 1. Continuous Sensor Traces
    for d in devices:
        col = f"{prefix}_{d}c"
        if indexed.empty or col not in indexed.columns: continue
        s = with_gaps(indexed[col], gap)
        meta = DEVICE_METADATA.get(d, {})
        color = meta.get("color", "#1f77b4")
        treatment = meta.get("treatment", "")

        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode="lines",
            name=f"Dev {d} ({treatment})", 
            legendgroup=f"Dev{d}",
            line=dict(color=color, width=1.8), connectgaps=False,
            hovertemplate=f"<b>Device {d} Continuous</b><br>Treatment: {treatment}<br>Time: %{{x}}<br>{ytitle}: %{{y:.2f}}<extra></extra>"
        ))

    # 2. Manual Data Overlays (Aggregated Mean ± Std Dev per Device + Material per Day)
    same_axis = same_quantity(prefix, overlay_param)
    if overlay_param and manual_df is not None and not manual_df.empty:
        sub_manual = manual_df[manual_df["device"].isin(devices)].copy()
        
        if not sub_manual.empty:
            # Group by Device, Material, and Sample Date to calculate daily mean and std dev
            grouped = sub_manual.groupby(["device", "material", "sample_date"]).agg(
                mean_val=("value", "mean"),
                std_val=("value", "std"),
                count_val=("value", "count"),
                avg_when=("when", "mean"),
                treatment=("treatment", "first")
            ).reset_index()

            # Fill NaN std (single observations) with 0.0
            grouped["std_val"] = grouped["std_val"].fillna(0.0)

            seen_legend_keys = set()

            for _, row in grouped.iterrows():
                dev = int(row["device"])
                mat = row["material"]
                treatment = row["treatment"]
                shape = MATERIAL_SHAPES.get(mat, "circle")
                dev_color = DEVICE_METADATA.get(dev, {}).get("color", "#1f77b4")

                leg_key = (dev, mat)
                show_leg = leg_key not in seen_legend_keys
                if show_leg:
                    seen_legend_keys.add(leg_key)

                count = int(row["count_val"])
                std_text = f" ± {row['std_val']:.2f}" if count > 1 else ""

                fig.add_trace(go.Scatter(
                    x=[row["avg_when"]], 
                    y=[row["mean_val"]], 
                    error_y=dict(
                        type="data",
                        array=[row["std_val"]],
                        visible=True if count > 1 else False,
                        thickness=1.5,
                        width=4,
                        color=dev_color
                    ),
                    mode="markers", 
                    yaxis="y" if same_axis else "y2",
                    name=f"Dev {dev} Manual ({mat})",
                    legendgroup=f"Dev{dev}",
                    showlegend=show_leg,
                    marker=dict(
                        symbol=shape, 
                        size=9, 
                        color=dev_color, 
                        line=dict(color="black", width=1)
                    ),
                    hovertemplate=(
                        f"<b>Device {dev} - {mat} (Daily Avg)</b><br>"
                        f"Treatment: {treatment}<br>"
                        f"Date: {row['sample_date']}<br>"
                        f"{overlay_param}: %{{y:.2f}}{std_text} (n={count})<extra></extra>"
                    )
                ))

    layout = dict(
        title=dict(text=exp_title, font=dict(size=16)),
        height=420, 
        margin=dict(l=10, r=10, t=40, b=10), 
        hovermode="closest",
        yaxis=dict(title=ytitle), 
        xaxis=dict(range=x_range),
        legend=dict(orientation="h", y=-0.2),
    )
    if overlay_param and not same_axis:
        layout["yaxis2"] = dict(title=overlay_param, overlaying="y", side="right", showgrid=False)
        
    fig.update_layout(**layout)
    return fig

# ----------------------------------------------------------------------------
# Dashboard Interface
# ----------------------------------------------------------------------------
st.sidebar.title("Aquarium Monitoring")
start_d = st.sidebar.date_input("Start date", value=now_local_date() - timedelta(days=7))
end_d = st.sidebar.date_input("End date", value=now_local_date())
res_name = st.sidebar.selectbox("Time resolution", list(RESOLUTIONS))

with st.sidebar.expander("Data Cleaning Limits"):
    tmin = st.number_input("Temp Min (C)", value=5.0)
    tmax = st.number_input("Temp Max (C)", value=40.0)
    cmin = st.number_input("CO2 Min (ppm)", value=0.0)
    cmax = st.number_input("CO2 Max (ppm)", value=5000.0)

if st.sidebar.button("Refresh Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

def dashboard_tab():
    s_utc = local_to_utc(datetime.combine(start_d, time(0, 0)))
    e_utc = local_to_utc(datetime.combine(end_d + timedelta(days=1), time(0, 0)))
    span = (e_utc - s_utc).total_seconds()
    bucket = RESOLUTIONS[res_name] or (300 if span <= 86400 else 3600)

    try:
        df = load_continuous(s_utc.isoformat(), e_utc.isoformat(), bucket, tmin, tmax, cmin, cmax)
    except Exception as e:
        st.error(f"Error loading continuous data: {e}")
        return

    x_range = [s_utc.tz_convert(DISPLAY_TZ).tz_localize(None), e_utc.tz_convert(DISPLAY_TZ).tz_localize(None)]
    gap = pd.Timedelta(seconds=max(15 * 60, 5 * bucket))

    st.subheader("Continuous Sensor & Manual Measurement Dashboard")
    c1, c2 = st.columns(2)
    with c1:
        ov_temp = st.selectbox("Overlay manual measurements on Temperature", ["None"] + MANUAL_PARAMS, key="ov_temp")
    with c2:
        ov_co2 = st.selectbox("Overlay manual measurements on CO2", ["None"] + MANUAL_PARAMS, key="ov_co2")

    ov_temp_param = None if ov_temp == "None" else ov_temp
    ov_co2_param = None if ov_co2 == "None" else ov_co2

    manual_temp_df = load_manual(str(start_d), str(end_d), ov_temp_param) if ov_temp_param else None
    manual_co2_df = load_manual(str(start_d), str(end_d), ov_co2_param) if ov_co2_param else None

    # SECTION 1: MACROPLASTICS (Devices 5-8)
    st.markdown("## 1. Macroplastics Experiment (Devices 5–8)")
    fig_macro_temp = build_experiment_figure(
        df, "temp", [5, 6, 7, 8], x_range, gap, "Temperature (C)", 
        "Macroplastics - Temperature (Devices 5–8)", ov_temp_param, manual_temp_df
    )
    st.plotly_chart(fig_macro_temp, use_container_width=True)

    fig_macro_co2 = build_experiment_figure(
        df, "co2", [5, 7], x_range, gap, "CO2 (ppm)", 
        "Macroplastics - CO2 (Devices 5 & 7)", ov_co2_param, manual_co2_df
    )
    st.plotly_chart(fig_macro_co2, use_container_width=True)

    st.markdown("---")

    # SECTION 2: MICROPLASTICS (Devices 1-4)
    st.markdown("## 2. Microplastics Experiment (Devices 1–4)")
    fig_mp_temp = build_experiment_figure(
        df, "temp", [1, 2, 3, 4], x_range, gap, "Temperature (C)", 
        "Microplastics - Temperature (Devices 1–4)", ov_temp_param, manual_temp_df
    )
    st.plotly_chart(fig_mp_temp, use_container_width=True)

    fig_mp_co2 = build_experiment_figure(
        df, "co2", [2, 4], x_range, gap, "CO2 (ppm)", 
        "Microplastics - CO2 (Devices 2 & 4)", ov_co2_param, manual_co2_df
    )
    st.plotly_chart(fig_mp_co2, use_container_width=True)

t1, t2, t3, t4 = st.tabs(["Dashboard", "Enter data", "Manual data", "Sensor exclusions"])
with t1: dashboard_tab()
# ----------------------------------------------------------------------------
# Main Navigation
# ----------------------------------------------------------------------------
t1, t2, t3, t4 = st.tabs(["Dashboard", "Enter data", "Manual data", "Sensor exclusions"])
with t1: dashboard_tab()
with t2: data_entry_tab()
with t3: manual_tab()
with t4: exclusions_tab()
