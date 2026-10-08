"""
Aquarium Monitoring Dashboard (Streamlit + Supabase)
Supports Microplastic (Devices 1-4) & Macroplastic (Devices 5-8) experiments.
"""
import hashlib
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

# Material Marker Shapes
MATERIAL_SHAPES = {
    # Microplastics
    "PS Bead": "circle",
    "PET Fiber": "diamond",
    "PE Fragment": "square",
    "Nonplastic (Glass)": "triangle-up",
    "Mixed MPs": "hexagram",
    # Macroplastics
    "Wood": "square",
    "PP": "diamond",
    "PS": "circle",
    "CA": "triangle-down",
    "Mixed Macro": "hexagram",
    # Shared
    "Water": "circle-open",
    "Monitoring": "star",
    "Unknown": "x",
}

@st.cache_data(ttl=3600)
def load_aquaria_metadata(csv_path="metadata.csv"):
    """Loads and standardizes metadata for all 80 aquaria."""
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    meta = {}
    
    def parse_mat(val, dev):
        s = str(val).strip()
        s_clean = re.sub(r"\s+R[123]$", "", s, flags=re.IGNORECASE)
        sl = s_clean.lower()
        if "monitoring" in sl: return "Monitoring"
        if "water" in sl: return "Water"
        if "glass" in sl or "nonplastic" in sl: return "Nonplastic (Glass)"
        if "pet" in sl: return "PET Fiber"
        if "pe fragment" in sl: return "PE Fragment"
        if "ps bead" in sl: return "PS Bead"
        if "wood" in sl: return "Wood"
        if sl == "pp": return "PP"
        if sl == "ps": return "PS"
        if sl == "ca": return "CA"
        if "mixed" in sl: return "Mixed MPs" if dev <= 4 else "Mixed Macro"
        return s_clean

    for _, r in df.iterrows():
        aq_id = str(r["Aquaria ID"]).strip()
        dev = int(re.search(r"\d+", aq_id).group())
        meta[aq_id] = {
            "treatment": r.get("Device Treatment", DEVICE_METADATA.get(dev, {}).get("treatment", "N/A")),
            "full_content": r.get("Contents", "N/A"),
            "material": parse_mat(r.get("Contents", ""), dev),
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
def data_bounds():
    out = []
    for order in ("ts.asc", "ts.desc"):
        r = requests.get(f"{SUPABASE_URL}/rest/v1/continuous", headers=_headers(), params={"select": "ts", "order": order, "limit": 1}, timeout=30)
        rows = _check(r).json()
        out.append(pd.Timestamp(rows[0]["ts"]) if rows else None)
    return out[0], out[1]

@st.cache_data(ttl=300, show_spinner=False)
def load_manual(start_d, end_d, parameter=None):
    q = [("select", "sample_date,sample_time,aquarium_id,parameter,value"),
         ("sample_date", f"gte.{start_d}"), ("sample_date", f"lte.{end_d}"),
         ("order", "sample_date.asc,aquarium_id.asc,parameter.asc")]
    if parameter: q.append(("parameter", f"eq.{parameter}"))
    df = pd.DataFrame(select_all("measurements", q))
    if df.empty:
        return pd.DataFrame(columns=["sample_date", "sample_time", "aquarium_id", "parameter", "value", "when", "material", "treatment"])
    df["sample_date"] = pd.to_datetime(df["sample_date"])
    df["when"] = df["sample_date"] + pd.to_timedelta(df["sample_time"].fillna("12:00:00"))
    
    # Attach Metadata
    df["device"] = df["aquarium_id"].str.extract(r"(\d+)").astype(int)
    df["material"] = df["aquarium_id"].map(lambda x: AQUARIA_META.get(x, {}).get("material", "Unknown"))
    df["full_content"] = df["aquarium_id"].map(lambda x: AQUARIA_META.get(x, {}).get("full_content", "N/A"))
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
# Figure Builder
# ----------------------------------------------------------------------------
def build_experiment_figure(df, prefix, devices, x_range, gap, ytitle, exp_title, overlay_param, manual_df):
    fig = go.Figure()
    indexed = df.set_index("ts") if not df.empty else pd.DataFrame()
    shown_devices = []
    
    # ------------------------------------------------------------------------
    # 1. Continuous Traces
    # ------------------------------------------------------------------------
    for d in devices:
        col = f"{prefix}_{d}c"
        if indexed.empty or col not in indexed.columns: 
            continue
        shown_devices.append(d)
        s = with_gaps(indexed[col], gap)
        meta = DEVICE_METADATA.get(d, {})
        color = meta.get("color", "#1f77b4")
        treatment = meta.get("treatment", "")

        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode="lines",
            name=f"Dev {d} ({treatment})", 
            legendgroup=f"Dev{d}",
            line=dict(color=color, width=1.8), 
            connectgaps=False,
            hovertemplate=f"<b>Device {d}C Continuous</b><br>Treatment: {treatment}<br>Time: %{{x}}<br>{ytitle}: %{{y:.2f}}<extra></extra>"
        ))

    # ------------------------------------------------------------------------
    # 2. Manual Overlays (All 40 Aquaria)
    # ------------------------------------------------------------------------
    same_axis = same_quantity(prefix, overlay_param)
    if overlay_param and manual_df is not None and not manual_df.empty:
        # Filter manual points for devices active in this figure panel
        sub_manual = manual_df[manual_df["device"].isin(devices)].copy()
        
        if not sub_manual.empty:
            # Track added legend entries so we only display 1 legend item per Material shape
            materials_in_legend = set()

            for _, row in sub_manual.iterrows():
                aq_id = row["aquarium_id"]
                dev = int(row["device"])
                mat = row.get("material", "Unknown")
                full_content = row.get("full_content", "N/A")
                shape = MATERIAL_SHAPES.get(mat, "circle")
                dev_color = DEVICE_METADATA.get(dev, {}).get("color", "#1f77b4")

                # Show legend item once per material category
                show_leg = mat not in materials_in_legend
                if show_leg:
                    materials_in_legend.add(mat)

                fig.add_trace(go.Scatter(
                    x=[row["when"]], 
                    y=[row["value"]], 
                    mode="markers", 
                    yaxis="y" if same_axis else "y2",
                    name=f"Manual: {mat}",
                    legendgroup=f"mat_{mat}",
                    showlegend=show_leg,
                    marker=dict(
                        symbol=shape, 
                        size=9, 
                        color=dev_color, 
                        line=dict(color="black", width=1)
                    ),
                    hovertemplate=(
                        f"<b>Aquarium {aq_id}</b> ({full_content})<br>"
                        f"Time: %{{x}}<br>"
                        f"{overlay_param}: %{{y:.2f}}<extra></extra>"
                    )
                ))

    # ------------------------------------------------------------------------
    # 3. Layout Formatting
    # ------------------------------------------------------------------------
    layout = dict(
        title=dict(text=exp_title, font=dict(size=16)),
        height=450, 
        margin=dict(l=10, r=10, t=40, b=10), 
        hovermode="closest",
        yaxis=dict(title=ytitle), 
        xaxis=dict(range=x_range),
        legend=dict(orientation="h", y=-0.25, font=dict(size=10)),
    )
    if overlay_param and not same_axis:
        layout["yaxis2"] = dict(title=overlay_param, overlaying="y", side="right", showgrid=False)
        
    fig.update_layout(**layout)
    return fig
# ----------------------------------------------------------------------------
# Sidebar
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

# ----------------------------------------------------------------------------
# Tab 1: Dashboard
# ----------------------------------------------------------------------------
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

    st.subheader("Continuous Sensor Data")
    
    for param_name, prefix, ytitle in [("Temperature", "temp", "Temperature (C)"), ("CO2", "co2", "CO2 (ppm)")]:
        st.markdown(f"### {param_name}")
        overlay = st.selectbox(f"Overlay manual measurements on {param_name}", ["None"] + MANUAL_PARAMS, key=f"ov_{prefix}")
        overlay_param = None if overlay == "None" else overlay
        manual_df = load_manual(str(start_d), str(end_d), overlay_param) if overlay_param else None

        col1, col2 = st.columns(2)
        with col1:
            mp_devs = [1, 2, 3, 4] if prefix == "temp" else [2, 4]
            fig_mp = build_experiment_figure(df, prefix, mp_devs, x_range, gap, ytitle, "Microplastics (Devices 1-4)", overlay_param, manual_df)
            st.plotly_chart(fig_mp, use_container_width=True)
        with col2:
            macro_devs = [5, 6, 7, 8] if prefix == "temp" else [5, 7]
            fig_macro = build_experiment_figure(df, prefix, macro_devs, x_range, gap, ytitle, "Macroplastics (Devices 5-8)", overlay_param, manual_df)
            st.plotly_chart(fig_macro, use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 2: Enter Data (Per-Aquarium Sample Time Column Enabled)
# ----------------------------------------------------------------------------
def data_entry_tab():
    st.subheader("Paper Datasheet Entry")
    
    c1, c2, c3 = st.columns(3)
    s_date = c1.date_input("Sample Date", value=now_local_date(), key="entry_date")
    default_time = c2.time_input("Sample Time (Default)", value=time(9, 0), key="entry_time")
    
    entry_mode = c3.selectbox(
        "Entry Scope",
        [
            "Spot Check (C Aquaria Only - 8 total)",
            "Microplastics (Devices 1-4 - 40 total)",
            "Macroplastics (Devices 5-8 - 40 total)",
            "All Aquaria (Devices 1-8 - 80 total)",
        ]
    )

    s_date_str = str(s_date)
    default_time_str = default_time.strftime("%H:%M:%S")

    # Determine target Aquaria IDs
    if "Spot Check" in entry_mode:
        target_ids = [f"{d}C" for d in DEVICES]
    elif "Microplastics" in entry_mode:
        target_ids = [f"{d}{p}" for d in range(1, 5) for p in POSITIONS]
    elif "Macroplastics" in entry_mode:
        target_ids = [f"{d}{p}" for d in range(5, 9) for p in POSITIONS]
    else:
        target_ids = ALL_IDS

    existing_df = load_sheet(s_date_str)
    
    # Construct Grid Matrix with 'Sample Time' as column 1
    grid_cols = ["Sample Time"] + MANUAL_PARAMS
    grid = pd.DataFrame(index=target_ids, columns=grid_cols)
    grid["Sample Time"] = default_time_str

    if not existing_df.empty:
        for _, r in existing_df.iterrows():
            aq_id = r["aquarium_id"]
            if aq_id in grid.index:
                # Set existing sample time if available
                if pd.notna(r.get("sample_time")):
                    grid.loc[aq_id, "Sample Time"] = str(r["sample_time"])
                
                # Set parameter value
                if r["parameter"] in grid.columns:
                    grid.loc[aq_id, r["parameter"]] = r["value"]

    st.write(f"Enter values directly into the table below ({len(target_ids)} aquaria shown):")
    edited_df = st.data_editor(grid, height=450, use_container_width=True)

    if st.button("Save Measurements", type="primary"):
        try:
            # Delete existing records for target scope aquaria on this date
            for aq_id in target_ids:
                delete_rows("measurements", {"sample_date": f"eq.{s_date_str}", "aquarium_id": f"eq.{aq_id}"})
            
            rows_to_insert = []
            for aq_id in edited_df.index:
                row_time = edited_df.loc[aq_id, "Sample Time"]
                
                # Standardize sample time string format
                if pd.isna(row_time) or str(row_time).strip() == "":
                    row_time_str = default_time_str
                else:
                    row_time_str = str(row_time).strip()
                    if len(row_time_str) == 5: # HH:MM format
                        row_time_str += ":00"

                for param_name in MANUAL_PARAMS:
                    val = edited_df.loc[aq_id, param_name]
                    if pd.notna(val) and str(val).strip() != "":
                        rows_to_insert.append({
                            "sample_date": s_date_str,
                            "sample_time": row_time_str,
                            "aquarium_id": aq_id,
                            "parameter": param_name,
                            "value": float(val),
                        })
            
            if rows_to_insert:
                for r in rows_to_insert:
                    insert_row("measurements", r)
                st.success(f"Successfully saved {len(rows_to_insert)} measurements for {s_date_str}!")
            else:
                st.info("No data points entered to save.")
            clear_manual_caches()
        except Exception as e:
            st.error(f"Error saving data: {e}")

# ----------------------------------------------------------------------------
# Tab 3: Manual Data Analysis
# ----------------------------------------------------------------------------
def manual_tab():
    st.subheader("Manual Data Analysis")
    c1, c2, c3 = st.columns(3)
    param = c1.selectbox("Parameter", MANUAL_PARAMS, key="man_p")
    m_start = c2.date_input("From", value=now_local_date() - timedelta(days=90), key="m_s")
    m_end = c3.date_input("To", value=now_local_date(), key="m_e")

    df = load_manual(str(m_start), str(m_end), param)
    if df.empty:
        st.info("No manual records found for this selection.")
        return

    st.markdown("---")
    col1, col2 = st.columns(2)

    def render_manual_exp(df_sub, title, devices):
        fig = go.Figure()
        sub = df_sub[df_sub["device"].isin(devices)]
        for aq in sorted(sub["aquarium_id"].unique()):
            m = sub[sub["aquarium_id"] == aq]
            dev = int(m["device"].iloc[0])
            color = DEVICE_METADATA.get(dev, {}).get("color", "#1f77b4")
            mat = m["material"].iloc[0]
            full_c = m["full_content"].iloc[0]
            shape = MATERIAL_SHAPES.get(mat, "circle")

            fig.add_trace(go.Scatter(
                x=m["when"], y=m["value"], mode="lines+markers",
                name=f"{aq} ({full_c})",
                marker=dict(symbol=shape, size=8, color=color, line=dict(width=1, color="black")),
                line=dict(color=color, width=1.2),
                hovertemplate=f"<b>Aquarium {aq}</b><br>Content: {full_c}<br>Time: %{{x|%Y-%m-%d %H:%M}}<br>{param}: %{{y}}<extra></extra>"
            ))
        fig.update_layout(title=title, height=450, yaxis_title=param, legend=dict(orientation="h", y=-0.3))
        return fig

    with col1:
        st.plotly_chart(render_manual_exp(df, "Microplastic Experiment (Dev 1-4)", [1, 2, 3, 4]), use_container_width=True)
    with col2:
        st.plotly_chart(render_manual_exp(df, "Macroplastic Experiment (Dev 5-8)", [5, 6, 7, 8]), use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 4: Sensor Exclusions
# ----------------------------------------------------------------------------
def exclusions_tab():
    st.subheader("Sensor Data Exclusions")
    st.write("Flag time periods where a sensor was malfunctioning or undergoing maintenance.")
    
    try:
        exclusions = select_all("exclusions", [("order", "id.desc")])
        ex_df = pd.DataFrame(exclusions)
    except Exception as e:
        ex_df = pd.DataFrame()
        st.warning(f"Could not load exclusions table: {e}")

    with st.form("add_exclusion"):
        st.write("### Add New Exclusion Window")
        c1, c2 = st.columns(2)
        col_name = c1.selectbox("Sensor Column", list(SENSORS.keys()), format_func=lambda x: SENSORS[x])
        reason = c2.text_input("Reason", placeholder="Maintenance, probe error, etc.")
        
        col_s1, col_s2 = st.columns(2)
        start_d = col_s1.date_input("Start Date", value=now_local_date())
        start_t = col_s2.time_input("Start Time", value=time(0, 0))

        col_e1, col_e2 = st.columns(2)
        end_d = col_e1.date_input("End Date", value=now_local_date())
        end_t = col_e2.time_input("End Time", value=time(23, 59))
        
        if st.form_submit_button("Add Exclusion"):
            try:
                start_dt = local_to_utc(datetime.combine(start_d, start_t))
                end_dt = local_to_utc(datetime.combine(end_d, end_t))
                
                payload = {
                    "column_name": col_name,
                    "start_ts": start_dt.isoformat(),
                    "end_ts": end_dt.isoformat(),
                    "reason": reason if reason else None,
                }

                insert_row("exclusions", payload)
                st.success("Exclusion rule added!")
                st.rerun()
            except Exception as ex:
                st.error(f"Error saving exclusion: {ex}")

    st.markdown("---")
    st.write("### Active Exclusion Windows")
    if not ex_df.empty:
        st.dataframe(ex_df, use_container_width=True)
    else:
        st.info("No sensor exclusions configured.")

# ----------------------------------------------------------------------------
# Main Navigation
# ----------------------------------------------------------------------------
t1, t2, t3, t4 = st.tabs(["Dashboard", "Enter data", "Manual data", "Sensor exclusions"])
with t1: dashboard_tab()
with t2: data_entry_tab()
with t3: manual_tab()
with t4: exclusions_tab()
