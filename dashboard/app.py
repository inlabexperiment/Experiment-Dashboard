"""
Aquarium monitoring dashboard (Streamlit + Supabase)

Pages (sidebar): Dashboard | Enter data | Manual data | Samples | Observations | Photos | Sensor exclusions

Needs, next to this file (in the repo's dashboard/ folder):
    metadata.csv           columns: Aquaria ID, Device Treatment, Contents, Replicate (Replicate is used by the Samples page);
                           optional: Total ID, Experiment (without an Experiment column it is worked out from the device number)
    sample_analytes.csv    analytes that can be collected, per experiment (Samples page)
    sample_presets.csv     the "what was sampled" choices (Samples page)
    storage_locations.csv  the storage location dropdown (Samples page)
    photo_log.csv          written by photo_tools.py: original -> renamed photo names (Photos page)
Secrets: SUPABASE_URL, SUPABASE_SERVICE_KEY, APP_PASSWORD (viewers), EDITOR_PASSWORD (data entry),
         DISPLAY_TZ, and optionally HIDE_FROM_ENTRY / MANUAL_PARAMS
Photos page (photos live in a Google Drive folder shared with a service account):
         DRIVE_PHOTO_FOLDER_ID, and optionally SERVICE_ACCOUNT_KEY (name of the secrets section holding the
         service-account JSON; default "gcp_service_account"). Needs `google-auth` in requirements.txt.
Observations page: needs the `observations` table + `save_observations` function (supabase_observations.sql).
"""
import hashlib
import hmac
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="Aquarium monitoring", layout="wide")


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


SUPABASE_URL = str(secret("SUPABASE_URL", "")).strip().rstrip("/")
SERVICE_KEY = str(secret("SUPABASE_SERVICE_KEY", "")).strip()
APP_PASSWORD = secret("APP_PASSWORD")        # viewers: Dashboard + Manual data (read-only)
EDITOR_PASSWORD = secret("EDITOR_PASSWORD")  # editors: everything, including data entry
DISPLAY_TZ = str(secret("DISPLAY_TZ", "America/New_York"))

# These must match the "parameter" values stored in the Supabase measurements table exactly.
DEFAULT_PARAMS = ["CO2 (ppm)", "DO (mg/L)", "SpC (pocket pro, uS/cm)",
                  "Salinity (ppt)", "TDS (ppm)", "Temperature (C)", "pH", "Turbidity (NTU)"]
# No longer measured: not offered for data entry or in the plot dropdowns. Old values stay in the database
# (shown on the Manual data page, and on Enter data for dates that already hold them so re-saving never deletes them).
RETIRED_PARAMS = {"SpC (field sensor, uS/cm)"}
# Specific conductance was measured with two instruments over time; the Manual measurements plot can show them as one series.
SPC_PARAMS = ["SpC (field sensor, uS/cm)", "SpC (pocket pro, uS/cm)"]
SPC_COMBINED = "SpC, both instruments combined (uS/cm)"


def split_list(text):
    """Split an optional secret into a list. Parameter names can contain commas (e.g. 'SpC (field sensor,
    uS/cm)'), so use semicolons as separators whenever the text has any; otherwise fall back to commas."""
    text = str(text)
    sep = ";" if ";" in text else ","
    return [p.strip() for p in text.split(sep) if p.strip()]


_params = secret("MANUAL_PARAMS")  # optional override, semicolon-separated (names may contain commas)
MANUAL_PARAMS = split_list(_params) if _params else DEFAULT_PARAMS
# Columns to hide from the data-entry table (they stay available for plots and for dates that already have values)
_hidden = secret("HIDE_FROM_ENTRY")  # optional, semicolon-separated
HIDDEN_ENTRY = set(split_list(_hidden)) if _hidden else set()
# Record-only parameter: entered on the Enter data page and listed on the Manual data page (with its Notes), but NOT offered
# for plotting, because the plot dropdowns use MANUAL_PARAMS. It is stored in the `measurements` table like any other
# parameter, so no extra SQL is needed. One value per aquarium per date (if water is added twice, enter the total).
REPLENISH_PARAM = "Replenishment volume (mL)"
RECORD_ONLY_PARAMS = [REPLENISH_PARAM]
ENTRY_PARAMS = ([p for p in MANUAL_PARAMS if p not in HIDDEN_ENTRY]
                + [p for p in RECORD_ONLY_PARAMS if p not in MANUAL_PARAMS and p not in HIDDEN_ENTRY])
# Short column headers for the data-entry table (the grid can't wrap long headers). The full name is
# shown when you hover the header, and the stored parameter names are unchanged. Edit freely.
ENTRY_LABELS = {
    "CO2 (ppm)": "CO2 ppm", "DO (mg/L)": "DO mg/L", "SpC (field sensor, uS/cm)": "SpC field",
    "SpC (pocket pro, uS/cm)": "SpC pocket", "Salinity (ppt)": "Sal ppt", "TDS (ppm)": "TDS ppm",
    "Temperature (C)": "Temp C", "pH": "pH", "Turbidity (NTU)": "Turbidity NTU",
    REPLENISH_PARAM: "Water added mL",
}

# Observation sheets. The dropdown choices below are plain text in the database, so you can change them
# at any time (no database change needed); values already saved that are no longer listed stay visible.
OBS_OPTIONS = {
    "water_clarity": ["Clear", "Slightly cloudy", "Cloudy", "Opaque"],
    "biofilm_thickness": ["Thin", "Moderate", "Thick"],
    "biofilm_coverage": ["<10%", "10-25%", "25-50%", "50-75%", ">75%"],
    "plant_amount": ["Trace", "Some", "Moderate", "Abundant"],
    "plant_form": ["Diffuse", "Clumped"],
}
OBS_TECHS = []  # optional: names that should always be in the "Tech" dropdown, e.g. ["Alex", "Sam"]
OBS_COLS = ["aquarium_id", "water_clarity", "water_color", "biofilm", "biofilm_thickness", "biofilm_coverage",
            "biofilm_color", "worms", "plants", "plant_type", "plant_size", "plant_amount", "plant_form",
            "other_obs", "notes"]
OBS_BOOL_COLS = ["biofilm", "worms", "plants"]
OBS_TEXT_COLS = [c for c in OBS_COLS[1:] if c not in OBS_BOOL_COLS]
# The entry table shows plant type as two tick boxes (a tank can have vascular plants AND filamentous algae).
# In the database it stays the single text column plant_type: "Vascular", "Filamentous" or "Filamentous+Vascular".
OBS_UI_COLS = [x for c in OBS_COLS for x in (["vascular", "filamentous"] if c == "plant_type" else [c])]
OBS_UI_BOOL_COLS = OBS_BOOL_COLS + ["vascular", "filamentous"]
OBS_LABELS = {
    "aquarium_id": "Aquarium", "water_clarity": "Water clarity", "water_color": "Water color",
    "biofilm": "Biofilm", "biofilm_thickness": "Biofilm thickness", "biofilm_coverage": "Biofilm coverage",
    "biofilm_color": "Biofilm color", "worms": "Worm casings", "plants": "Plants", "plant_type": "Plant type",
    "plant_size": "Plant size", "plant_amount": "Plant amount", "plant_form": "Filamentous form",
    "other_obs": "Other (insects, plastics...)", "notes": "Notes",
}

DEVICES = list(range(1, 9))
POSITIONS = list("ABCDEFGHIJ")
ALL_IDS = [f"{d}{p}" for d in DEVICES for p in POSITIONS]
REPL_ID = "REPL"  # replenishment water: probe readings of the water added to the aquaria (external to the experiment)
CO2_DEVICES = [2, 4, 5, 7]
TEMP_COLS = [f"temp_{d}c" for d in DEVICES]
CO2_COLS = [f"co2_{d}c" for d in CO2_DEVICES]
VALUE_COLS = TEMP_COLS + CO2_COLS
SENSORS = {f"temp_{d}c": f"Temperature - device {d} (aquarium {d}C)" for d in DEVICES}
SENSORS.update({f"co2_{d}c": f"CO2 - device {d} (aquarium {d}C)" for d in CO2_DEVICES})

# Which devices belong to which experiment (treatments and contents come from metadata.csv)
EXPERIMENTS = {"Macroplastics": [5, 6, 7, 8], "Microplastics": [1, 2, 3, 4]}

# Colour = treatment (names must match the "Device Treatment" column of metadata.csv)
# Each experiment has its own pair: a warm colour for the heated treatment, a cool one for Ambient.
# (Treatment names must match the "Device Treatment" column of metadata.csv.)
EXPERIMENT_COLORS = {
    "Microplastics": {"High Temperature": "#E65C00", "Ambient": "#007ACC"},
    "Macroplastics": {"CO2 + High Temperature": "#C98400", "Ambient": "#873BF4"},
}
FALLBACK_COLOR = "#7f7f7f"
OUTLINE_COLOR = "#8A8A8A"  # marker outline: neutral grey so it shows on both white and dark backgrounds
# Marker shape = aquarium contents (names must match the "Contents" column)
MATERIAL_SHAPES = {
    "PS": "circle", "PP": "diamond", "CA": "triangle-down", "Wood": "square", "Mixed": "hexagram",
    "Water": "circle-open", "Monitoring": "star",
    "PS Bead": "circle", "PET Fiber": "triangle-down", "PE Fragment": "diamond", "Glass Bead": "square", "Mixed MP": "hexagram",
}

# --- Planned setpoints and light schedule, by month (used by the optional "Show planned temperature setpoints" and
# "Shade lights-off periods" checkboxes on the Dashboard). EDIT THIS TABLE when the plan changes.
# Key = "YYYY-MM". Values = (lights ON time, lights OFF time, Ambient water temp C, Elevated water temp C).
# The lights come on in the evening ("On") and go off the next morning ("Off"), so the lights-OFF (grey) period is
# from "Off" until "On" later the same day. Times are local clock time (DISPLAY_TZ). A treatment named "Ambient" follows the
# Ambient setpoint; every other treatment (High Temperature, CO2 + High Temperature) follows the Elevated one.
# The plan marks Feb and Mar 2027 Ambient as "3*" (= as low as the chillers can go); it is entered here as 3 and a footnote
# is shown under the temperature plots (see CHILLER_LIMIT_MONTHS).
SETPOINT_PLAN = {
    "2026-08": ("17:30", "07:30", 23, 31), "2026-09": ("18:00", "06:00", 21, 29),
    "2026-10": ("18:30", "05:30", 16, 24), "2026-11": ("19:00", "05:00", 10, 18),
    "2026-12": ("19:30", "04:30", 6, 14),  "2027-01": ("19:30", "04:30", 4, 12),
    "2027-02": ("19:00", "06:00", 3, 11),  "2027-03": ("18:30", "06:30", 3, 11),
    "2027-04": ("17:30", "06:30", 4, 12),  "2027-05": ("17:00", "08:00", 9, 17),
    "2027-06": ("16:30", "07:30", 15, 23), "2027-07": ("17:00", "08:00", 22, 30),
    "2027-08": ("17:30", "07:30", 23, 31), "2027-09": ("18:00", "06:00", 21, 29),
    "2027-10": ("18:30", "05:30", 16, 24),
}
CHILLER_LIMIT_MONTHS = {"2027-02", "2027-03"}   # months whose Ambient setpoint is the chillers' limit (footnote)
SHADE_MAX_DAYS = 92   # grey shading is only drawn for date ranges up to this long (one rectangle per night)

NICE_BUCKETS = [60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400]
RESOLUTIONS = {
    "Auto": None, "Raw (1 min)": 60, "5 min": 300, "15 min": 900,
    "1 hour": 3600, "6 hours": 21600, "1 day": 86400,
}

if not SUPABASE_URL or not SERVICE_KEY:
    st.error("Missing SUPABASE_URL / SUPABASE_SERVICE_KEY in the app's Secrets.")
    st.stop()

def _matches(entered, expected):
    return bool(expected) and hmac.compare_digest(entered.encode(), str(expected).encode())


HAS_LOGIN = bool(APP_PASSWORD or EDITOR_PASSWORD)
if "role" not in st.session_state:
    st.session_state["role"] = None if HAS_LOGIN else "editor"  # no passwords set at all = open access

if st.session_state["role"] is None:
    st.title("Aquarium monitoring")
    pw = st.text_input("Password", type="password")
    if pw:
        if _matches(pw, EDITOR_PASSWORD):
            st.session_state["role"] = "editor"
            st.rerun()
        elif _matches(pw, APP_PASSWORD):
            st.session_state["role"] = "viewer"
            st.rerun()
        else:
            st.error("Incorrect password")
    st.stop()

IS_EDITOR = st.session_state["role"] == "editor"


# ----------------------------------------------------------------------------
# Aquarium metadata (treatment + contents), read from metadata.csv
# ----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
META_FILE = next(
    (p for p in (APP_DIR / "metadata.csv", APP_DIR.parent / "metadata.csv", Path("metadata.csv")) if p.exists()),
    None,
)


@st.cache_data(show_spinner=False)
def read_metadata(path, mtime):  # mtime is only here so the cache refreshes when the file changes
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    need = ["Aquaria ID", "Device Treatment", "Contents"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    keep = need + [c for c in ("Replicate", "Total ID", "Experiment") if c in df.columns]
    df = df[keep].fillna("Unknown").apply(lambda s: s.str.strip())
    df["Aquaria ID"] = df["Aquaria ID"].str.upper()
    return {r["Aquaria ID"]: {"treatment": r["Device Treatment"], "material": r["Contents"],
                              "replicate": r.get("Replicate", ""), "total_id": r.get("Total ID", ""),
                              "experiment": r.get("Experiment", "")}
            for _, r in df.iterrows()}


META, META_PROBLEM = {}, None
if META_FILE is None:
    META_PROBLEM = ("metadata.csv was not found. Add it to the same folder as app.py "
                    "(dashboard/metadata.csv in your repo) and reboot the app.")
else:
    try:
        META = read_metadata(str(META_FILE), META_FILE.stat().st_mtime)
        unmapped = [a for a in ALL_IDS if a not in META]
        if unmapped:
            META_PROBLEM = f"metadata.csv has no row for: {', '.join(unmapped[:12])}" + (" ..." if len(unmapped) > 12 else "")
    except Exception as e:
        META_PROBLEM = f"Could not read {META_FILE.name}: {e}"


def treat_of(aq):
    if aq == REPL_ID:
        return "Replenishment water"
    return META.get(aq, {}).get("treatment", "Unknown")


def mat_of(aq):
    if aq == REPL_ID:
        return "—"
    return META.get(aq, {}).get("material", "Unknown")


def rep_of(aq):
    return "" if aq == REPL_ID else META.get(aq, {}).get("replicate", "")


def exp_of(aq):
    """Experiment: the metadata.csv 'Experiment' column if it has one, otherwise worked out from the device number."""
    if aq == REPL_ID:
        return "External"
    e = META.get(aq, {}).get("experiment", "")
    if e and e != "Unknown":
        return e
    dev = int("".join(ch for ch in str(aq) if ch.isdigit()) or 0)
    return next((name for name, devs in EXPERIMENTS.items() if dev in devs), "Unknown")


def exp_short(aq):
    e = exp_of(aq)
    return "Macro" if "macro" in e.lower() else "Micro" if "micro" in e.lower() else e


def treat_full(aq):
    """'Macro · Ambient': the treatment always shown with its experiment, so Ambient is never ambiguous."""
    return f"{exp_short(aq)} · {treat_of(aq)}"


def aq_full_label(aq):
    """Everything in the metadata on one line, so typing any part of it in a dropdown finds the aquarium."""
    m = META.get(aq, {})
    parts = [aq, exp_short(aq), treat_of(aq), mat_of(aq), rep_of(aq)]
    if m.get("total_id") and m["total_id"] != "Unknown":
        parts.append(m["total_id"])
    return " · ".join(p for p in parts if p)


# ----------------------------------------------------------------------------
# Database helpers (Supabase REST API)
# ----------------------------------------------------------------------------
def _headers(extra=None):
    h = {"apikey": SERVICE_KEY}
    if SERVICE_KEY.count(".") == 2:  # legacy JWT-style key
        h["Authorization"] = f"Bearer {SERVICE_KEY}"
    if extra:
        h.update(extra)
    return h


def _check(r):
    if not r.ok:
        raise RuntimeError(f"Database error {r.status_code}: {r.text[:300]}")
    return r


def rpc(fn, payload):
    r = requests.post(
        f"{SUPABASE_URL}/rest/v1/rpc/{fn}",
        headers=_headers({"Content-Type": "application/json"}), json=payload, timeout=120,
    )
    return _check(r).json()


def select_all(table, params, page=1000):
    """GET every matching row, paging past the API's 1000-row limit."""
    base = list(params.items()) if isinstance(params, dict) else list(params)
    rows, offset = [], 0
    while True:
        r = requests.get(
            f"{SUPABASE_URL}/rest/v1/{table}", headers=_headers(),
            params=base + [("limit", page), ("offset", offset)], timeout=60,
        )
        chunk = _check(r).json()
        rows += chunk
        if len(chunk) < page:
            return rows
        offset += page


def insert_row(table, row):
    r = requests.post(
        f"{SUPABASE_URL}/rest/v1/{table}",
        headers=_headers({"Content-Type": "application/json", "Prefer": "return=minimal"}),
        json=row, timeout=60,
    )
    _check(r)


def delete_rows(table, params):
    r = requests.delete(f"{SUPABASE_URL}/rest/v1/{table}", headers=_headers(), params=params, timeout=60)
    _check(r)


# ----------------------------------------------------------------------------
# Time helpers
# ----------------------------------------------------------------------------
def now_local_date():
    return pd.Timestamp.now(tz=DISPLAY_TZ).date()


def local_to_utc(naive_dt):
    return pd.Timestamp(naive_dt).tz_localize(DISPLAY_TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def fmt_age(td):
    mins = int(td.total_seconds() // 60)
    if mins < 60:
        return f"{mins} min"
    if mins < 2880:
        return f"{mins // 60} h"
    return f"{mins // 1440} days"


def auto_bucket(span_seconds, max_points=3000):
    need = span_seconds / max_points
    return next((b for b in NICE_BUCKETS if b >= need), NICE_BUCKETS[-1])


def bucket_label(sec):
    if sec < 3600:
        return f"{sec // 60}-minute"
    if sec < 86400:
        return f"{sec // 3600}-hour"
    return "1-day"


def id_sort_key(a):
    return (int(a[0]), a[1:]) if a[:1].isdigit() else (99, a)   # anything that is not an aquarium (REPL) sorts last


# ----------------------------------------------------------------------------
# Data loaders (cached)
# ----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def load_continuous(start_iso, end_iso, bucket, tmin, tmax, cmin, cmax):
    rows = rpc("get_continuous_binned", {
        "p_start": start_iso, "p_end": end_iso, "p_bucket_seconds": int(bucket),
        "p_temp_min": tmin, "p_temp_max": tmax, "p_co2_min": cmin, "p_co2_max": cmax,
    })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
    for c in VALUE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    return df.sort_values("ts").reset_index(drop=True)


@st.cache_data(ttl=60, show_spinner=False)
def latest_reading():
    r = requests.get(
        f"{SUPABASE_URL}/rest/v1/continuous", headers=_headers(),
        params={"select": "ts", "order": "ts.desc", "limit": 1}, timeout=30,
    )
    rows = _check(r).json()
    return pd.Timestamp(rows[0]["ts"]) if rows else None


MANUAL_COLS = ["id", "sample_date", "sample_time", "aquarium_id", "parameter", "value", "notes", "when"]


@st.cache_data(ttl=300, show_spinner=False)
def load_manual(start_d, end_d, parameter=None, include_repl=False):
    q = [("select", "id,sample_date,sample_time,aquarium_id,parameter,value,notes"),
         ("sample_date", f"gte.{start_d}"), ("sample_date", f"lte.{end_d}"),
         ("order", "sample_date.asc,aquarium_id.asc,parameter.asc")]
    if parameter:
        q.append(("parameter", f"eq.{parameter}"))
    df = pd.DataFrame(select_all("measurements", q))
    if df.empty:
        return pd.DataFrame(columns=MANUAL_COLS)
    df["aquarium_id"] = df["aquarium_id"].astype(str).str.strip().str.upper()
    if not include_repl:  # replenishment water is recorded with the manual data but never goes on a plot
        df = df[df["aquarium_id"] != REPL_ID]
        if df.empty:
            return pd.DataFrame(columns=MANUAL_COLS)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["sample_date"] = pd.to_datetime(df["sample_date"])
    # when it was measured (noon if no time was written down)
    df["when"] = df["sample_date"] + pd.to_timedelta(df["sample_time"].fillna("12:00:00"))
    return df


def with_meta(df):
    """Attach device / treatment / contents (from metadata.csv) to manual measurements."""
    df = df.copy()
    df["device"] = df["aquarium_id"].astype(str).str.extract(r"(\d+)", expand=False).astype(float).fillna(0).astype(int)
    df["treatment"] = df["aquarium_id"].map(treat_of)
    df["material"] = df["aquarium_id"].map(mat_of)
    df["experiment"] = df["aquarium_id"].map(exp_short)
    return df


@st.cache_data(ttl=600, show_spinner=False)
def load_sheet(sample_date_str):
    q = [("select", "aquarium_id,parameter,value,sample_time,notes"), ("sample_date", f"eq.{sample_date_str}")]
    df = pd.DataFrame(select_all("measurements", q))
    if df.empty:
        return pd.DataFrame(columns=["aquarium_id", "parameter", "value", "sample_time", "notes"])
    if "notes" not in df:
        df["notes"] = None
    return df


def clear_manual_caches():
    load_manual.clear()
    load_sheet.clear()


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def with_gaps(s, thresh):
    """Drop NAs and insert a NaN wherever two readings are > thresh apart, so lines break."""
    s = s.dropna()
    if len(s) < 2:
        return s
    gap = s.index.to_series().diff() > thresh
    breaks = s.index[gap.values] - pd.Timedelta(seconds=1)
    if len(breaks) == 0:
        return s
    return pd.concat([s, pd.Series(np.nan, index=breaks)]).sort_index()


def parse_time(text):
    """'13:45', '1:45 PM', '1345' -> '13:45'. None if blank. Raises ValueError if unreadable."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    t = str(text).strip().upper()
    if not t:
        return None
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%H:%M:%S", "%I %p"):
        try:
            return datetime.strptime(t, fmt).strftime("%H:%M")
        except ValueError:
            pass
    if t.isdigit() and len(t) in (3, 4) and int(t[:-2]) < 24 and int(t[-2:]) < 60:
        return f"{int(t[:-2]):02d}:{t[-2:]}"
    raise ValueError(text)


def same_quantity(prefix, param):
    """True if a manual parameter measures the same thing as the sensor plot (so it shares the main axis)."""
    return bool(param) and param.lower().startswith("temp" if prefix == "temp" else "co2")


EPOCH = pd.Timestamp("1970-01-01")


def palette_for(devices):
    for exp, devs in EXPERIMENTS.items():
        if devices and devices[0] in devs:
            return EXPERIMENT_COLORS.get(exp, {})
    return {}


def _hm(text):
    """'17:30' -> Timedelta since midnight."""
    h, m = text.split(":")
    return pd.Timedelta(hours=int(h), minutes=int(m))


def setpoint_steps(x0, x1, which):
    """Points for a step line of the planned temperature between x0 and x1 (naive local times).
    which = "Ambient" or "elevated". The value changes on the 1st of each month; months with no plan leave a gap."""
    idx = 2 if which == "Ambient" else 3
    xs, ys = [], []
    t, end = pd.Timestamp(x0), pd.Timestamp(x1)
    while t < end:
        nxt = min(t.normalize().replace(day=1) + pd.offsets.MonthBegin(1), end)
        plan = SETPOINT_PLAN.get(f"{t:%Y-%m}")
        if plan:
            xs += [t, nxt]
            ys += [plan[idx], plan[idx]]
        elif xs and xs[-1] is not None:
            xs.append(None)
            ys.append(None)
        t = nxt
    return xs, ys


def lights_off_intervals(x0, x1):
    """(start, end) pairs, in naive local time, when the lights are planned to be off between x0 and x1."""
    out = []
    start, end = pd.Timestamp(x0), pd.Timestamp(x1)
    day = start.normalize()
    while day < end:
        plan = SETPOINT_PLAN.get(f"{day:%Y-%m}")
        if plan:
            a, b = max(day + _hm(plan[1]), start), min(day + _hm(plan[0]), end)   # off in the morning -> on in the evening
            if a < b:
                out.append((a, b))
        day += pd.Timedelta(days=1)
    return out


def build_figure(df, prefix, devices, x_range, gap, ytitle, title, overlay_param, manual_df, avg_mode,
                 manual_only=False, connect=False, show_setpoints=False, show_lights=False):
    fig = go.Figure()
    palette = palette_for(devices)
    sensor_devs = [d for d in devices if prefix == "temp" or d in CO2_DEVICES]

    # --- continuous sensor lines: colour = treatment ---
    if not df.empty and sensor_devs:
        indexed = df.set_index("ts")
        by_treatment = {}
        for d in sensor_devs:
            by_treatment.setdefault(treat_of(f"{d}C"), []).append(d)
        for treat, devs in by_treatment.items():
            color = palette.get(treat, FALLBACK_COLOR)
            if avg_mode:
                s = with_gaps(indexed[[f"{prefix}_{d}c" for d in devs]].mean(axis=1), gap)
                fig.add_trace(go.Scatter(
                    x=s.index, y=s.values, mode="lines", connectgaps=False, legendgroup=treat,
                    name=f"{treat} - sensor mean (dev {'/'.join(map(str, devs))})",
                    line=dict(color=color, width=2),
                ))
            else:
                for i, d in enumerate(devs):
                    s = with_gaps(indexed[f"{prefix}_{d}c"], gap)
                    fig.add_trace(go.Scatter(
                        x=s.index, y=s.values, mode="lines", connectgaps=False, legendgroup=treat,
                        name=f"Dev {d} - {treat}",
                        line=dict(color=color, width=1.8, dash="solid" if i == 0 else "dash"),
                    ))

    # --- manual points: colour = treatment, shape = contents; mean of replicate aquaria per day, bars = SD ---
    same_axis = manual_only or same_quantity(prefix, overlay_param)  # manual-only plots use the main axis
    n_traces = 0
    if overlay_param and manual_df is not None and not manual_df.empty:
        sub = manual_df[manual_df["device"].isin(devices)]
        if not sub.empty:
            sub = sub.assign(secs=(sub["when"] - EPOCH).dt.total_seconds(), day=sub["when"].dt.normalize())
            agg = sub.groupby(["treatment", "material", "day"], as_index=False).agg(
                mean=("value", "mean"), sd=("value", "std"), n=("value", "count"), secs=("secs", "mean"))
            agg["when"] = EPOCH + pd.to_timedelta(agg["secs"], unit="s")
            agg["sd"] = agg["sd"].fillna(0.0)
            for (treat, mat), g in agg.groupby(["treatment", "material"]):
                g = g.sort_values("when")
                color = palette.get(treat, FALLBACK_COLOR)
                shape = MATERIAL_SHAPES.get(mat, "x")
                line = dict(color=color, width=2) if shape.endswith("-open") else dict(color=OUTLINE_COLOR, width=1)
                fig.add_trace(go.Scatter(
                    x=g["when"], y=g["mean"], mode="lines+markers" if connect else "markers",
                    yaxis="y" if same_axis else "y2", line=dict(color=color, width=1, dash="dot"),
                    name=f"{treat} - {mat}", legendgroup=treat,
                    error_y=dict(type="data", array=g["sd"].tolist(), visible=True,
                                 thickness=1.2, width=3, color=color),
                    marker=dict(symbol=shape, size=10, color=color, line=line),
                    text=[f"mean of {n} aquaria" + (f", SD {sd:.3g}" if n > 1 else "") for n, sd in zip(g["n"], g["sd"])],
                    hovertemplate=(f"<b>{treat} - {mat}</b><br>%{{x|%b %d, %H:%M}}<br>"
                                   f"{overlay_param}: %{{y:.3g}}<br>%{{text}}<extra></extra>"),
                ))
                n_traces += 1

    # --- optional planned setpoints (temperature plots only): one dashed step line per treatment ---
    if show_setpoints and prefix == "temp":
        for treat in dict.fromkeys(treat_of(f"{d}C") for d in sensor_devs):
            xs, ys = setpoint_steps(x_range[0], x_range[1], "Ambient" if treat == "Ambient" else "elevated")
            if any(y is not None for y in ys):
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="lines", connectgaps=False, legendgroup=treat,
                    name=f"{treat} - setpoint (plan)",
                    line=dict(color=palette.get(treat, FALLBACK_COLOR), width=1.5, dash="dash"),
                    hovertemplate=f"<b>{treat} setpoint</b><br>%{{x|%b %d}}: %{{y:g}} C<extra></extra>"))

    # --- optional grey background for the planned lights-off periods (drawn behind everything) ---
    shapes = []
    if show_lights:
        shapes = [dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                       fillcolor="rgba(128,128,128,0.18)", line_width=0, layer="below")
                  for a, b in lights_off_intervals(x_range[0], x_range[1])]
        if shapes:  # a dummy point so "Lights off (plan)" shows up in the legend
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Lights off (plan)", hoverinfo="skip",
                                     marker=dict(symbol="square", size=12, color="rgba(128,128,128,0.35)")))

    layout = dict(
        title=dict(text=title, font=dict(size=16)),
        height=460, margin=dict(l=10, r=10, t=40, b=10), hovermode="closest",
        yaxis=dict(title=ytitle), xaxis=dict(range=x_range),
        legend=dict(orientation="h", y=-0.15, groupclick="toggleitem"), shapes=shapes,
    )
    if overlay_param and not same_axis:
        layout["yaxis2"] = dict(title=overlay_param, overlaying="y", side="right", showgrid=False)
    fig.update_layout(**layout)
    return fig, n_traces, sensor_devs


# ----------------------------------------------------------------------------
# Sidebar / navigation
# ----------------------------------------------------------------------------
def set_range(days):
    end = now_local_date()
    st.session_state["start_date"] = end - timedelta(days=days)
    st.session_state["end_date"] = end


def set_devices(devs, pos):
    st.session_state["entry_devices"] = devs
    st.session_state["entry_positions"] = pos


st.sidebar.title("Aquarium monitoring")
if HAS_LOGIN:
    st.sidebar.caption(f"Signed in as {'editor' if IS_EDITOR else 'viewer'}")
    if not IS_EDITOR and not EDITOR_PASSWORD:
        st.sidebar.caption("Editing is off: no EDITOR_PASSWORD is set in the app's Secrets.")
    if st.sidebar.button("Log out", use_container_width=True):
        st.session_state.clear()
        st.rerun()
PAGES = ["Dashboard"] + (["Enter data"] if IS_EDITOR else []) + ["Manual data", "Samples", "Observations", "Photos"] + (["Sensor exclusions"] if IS_EDITOR else [])
page = st.sidebar.radio("Go to", PAGES, key="page")
st.sidebar.markdown("---")
st.session_state.setdefault("start_date", now_local_date() - timedelta(days=29))
st.session_state.setdefault("end_date", now_local_date())
start_d = st.sidebar.date_input("Start date", key="start_date")
end_d = st.sidebar.date_input("End date", key="end_date")
qc = st.sidebar.columns(3)
qc[0].button("7 d", on_click=set_range, args=(6,), use_container_width=True)
qc[1].button("30 d", on_click=set_range, args=(29,), use_container_width=True)
qc[2].button("90 d", on_click=set_range, args=(89,), use_container_width=True)

res_name, tmin, tmax, cmin, cmax = "Auto", 2.0, 40.0, 0.0, 5000.0
if page == "Dashboard":
    res_name = st.sidebar.selectbox("Time resolution", list(RESOLUTIONS), help=(
        "Each plotted point is the median of the readings in that time window. "
        "Auto keeps plots fast; choose Raw to see individual readings."))
    with st.sidebar.expander("Data cleaning limits"):
        st.caption("Readings outside these limits are treated as missing (NA).")
        tmin = st.number_input("Temperature min (C)", value=2.0)
        tmax = st.number_input("Temperature max (C)", value=40.0)
        cmin = st.number_input("CO2 min (ppm)", value=0.0)
        cmax = st.number_input("CO2 max (ppm)", value=5000.0)
if st.sidebar.button("Refresh data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()


# ----------------------------------------------------------------------------
# Page: Dashboard
# ----------------------------------------------------------------------------
def continuous_section():
    if META_PROBLEM:
        st.warning(f"Treatment / contents labels may be wrong: {META_PROBLEM}")
    try:
        last = latest_reading()
    except Exception as e:
        st.error(f"Could not reach the database: {e}")
        return
    if last is not None:
        age = pd.Timestamp.now(tz="UTC") - last
        msg = f"Latest reading in database: {last.tz_convert(DISPLAY_TZ):%b %d, %H:%M} ({fmt_age(age)} ago)"
        (st.warning if age > timedelta(hours=3) else st.caption)(msg)
    if start_d > end_d:
        st.error("Start date is after end date.")
        return

    s_utc = local_to_utc(datetime.combine(start_d, time(0, 0)))
    e_utc = local_to_utc(datetime.combine(end_d + timedelta(days=1), time(0, 0)))
    span = (e_utc - s_utc).total_seconds()
    bucket = RESOLUTIONS[res_name] or auto_bucket(span)
    if span / bucket > 20000:
        bucket = auto_bucket(span, 20000)
        st.info(f"That range is very long for {res_name}; using {bucket_label(bucket)} medians instead.")
    try:
        df = load_continuous(s_utc.isoformat(), e_utc.isoformat(), bucket, tmin, tmax, cmin, cmax)
    except Exception as e:
        st.error(f"Could not load continuous data: {e}")
        return
    if df.empty:
        st.info("No continuous data in this date range.")
    else:
        st.caption(f"Sensor lines: {bucket_label(bucket)} medians of cleaned readings; gaps break the line.")

    c1, c2, c3 = st.columns(3)
    ov_temp = c1.selectbox("Overlay manual data on temperature plots", ["None"] + MANUAL_PARAMS, key="ov_temp")
    ov_co2 = c2.selectbox("Overlay manual data on CO2 plots", ["None"] + MANUAL_PARAMS, key="ov_co2")
    line_mode = c3.radio("Sensor lines", ["Each device", "Treatment average"], horizontal=True)
    avg_mode = line_mode == "Treatment average"
    # Optional extras from SETPOINT_PLAN (off by default).
    o1, o2 = st.columns(2)
    show_sp = o1.checkbox("Show planned temperature setpoints", key="show_sp",
                          help="Dashed lines on the temperature plots: the target water temperature for each treatment, by month.")
    show_lights = o2.checkbox("Shade lights-off periods", key="show_lights",
                              help="Grey background on the sensor plots when the lights are planned to be off.")
    lights_ok = (end_d - start_d).days <= SHADE_MAX_DAYS
    # Footnote needed if setpoints are shown and the date range touches a month where Ambient is the chillers' limit.
    limit_note = show_sp and start_d <= end_d and any(
        str(m) in CHILLER_LIMIT_MONTHS for m in pd.period_range(start_d, end_d, freq="M"))
    if show_lights and not lights_ok:
        st.caption(f"Lights shading is only drawn for date ranges of {SHADE_MAX_DAYS} days or less.")
    if show_sp or show_lights:
        st.caption(f"Plan values cover {min(SETPOINT_PLAN)} to {max(SETPOINT_PLAN)} (SETPOINT_PLAN in app.py); "
                   "nothing is drawn for dates outside that.")

    manual = {}
    try:
        for prefix, param in (("temp", ov_temp), ("co2", ov_co2)):
            manual[prefix] = with_meta(load_manual(str(start_d), str(end_d), param)) if param != "None" else None
    except Exception as e:
        st.error(f"Could not load manual data: {e}")
        return
    present = sorted({m for v in manual.values() if v is not None for m in v["material"].unique()})
    if present:
        shown = st.multiselect("Aquarium contents shown (manual points)", present, default=present)
        for k, v in manual.items():
            if v is not None:
                manual[k] = v[v["material"].isin(shown)]
        st.caption("Manual points: colour = treatment, shape = contents. Each point is the mean of the replicate "
                   "aquaria (same treatment + contents) measured that day; error bars = SD. "
                   "Click legend items to hide/show them.")

    plots = (("temp", "Temperature (C)", "Temperature", ov_temp), ("co2", "CO2 (ppm)", "CO2", ov_co2))
    for exp, devs in EXPERIMENTS.items():
        st.markdown(f"## {exp} (devices {devs[0]}-{devs[-1]})")
        for prefix, ytitle, label, ov in plots:
            sdevs = [d for d in devs if prefix == "temp" or d in CO2_DEVICES]
            title = f"{exp} - {label} (sensors: device {', '.join(map(str, sdevs))})"
            fig, _, _ = build_figure(
                df, prefix, devs, [s_utc.tz_convert(DISPLAY_TZ).tz_localize(None), e_utc.tz_convert(DISPLAY_TZ).tz_localize(None)],
                pd.Timedelta(seconds=max(15 * 60, 5 * bucket)), ytitle, title,
                None if ov == "None" else ov, manual[prefix], avg_mode,
                show_setpoints=show_sp, show_lights=show_lights and lights_ok)
            st.plotly_chart(fig, use_container_width=True)
            if prefix == "temp" and limit_note:
                st.caption("* The Ambient setpoint of 3 C in Feb and Mar 2027 is as low as the chillers can go, "
                           "so ambient tanks may sit above the line.")
            dead = [f"{d}C" for d in sdevs if not df.empty and df[f"{prefix}_{d}c"].notna().sum() == 0]
            if dead:
                st.caption(f"No valid sensor readings in this window for: {', '.join(dead)}")
            if same_quantity(prefix, None if ov == "None" else ov):
                st.caption("Manual values share the main axis (same quantity as the sensor) so you can compare them directly.")


def spot_check_section():
    """Manual measurements on their own plots (no sensor data), using the sidebar date range."""
    st.markdown("---")
    st.markdown("## Manual measurements")
    c1, _, _ = st.columns(3)
    options = list(MANUAL_PARAMS)
    if SPC_COMBINED not in options:
        options.insert(0, SPC_COMBINED)
    options += [p for p in sorted(RETIRED_PARAMS) if p not in options]  # older parameters, for looking back
    param = c1.selectbox("Parameter", options, key="sp_param")
    if start_d > end_d:
        st.error("Start date is after end date.")
        return
    spc_note = None
    try:
        if param == SPC_COMBINED:
            parts = [load_manual(str(start_d), str(end_d), p) for p in SPC_PARAMS]
            raw = pd.concat([x for x in parts if not x.empty], ignore_index=True) if any(not x.empty for x in parts) \
                else pd.DataFrame(columns=MANUAL_COLS)
            if raw.empty:
                df = raw
            else:
                key = ["sample_date", "aquarium_id"]
                n_inst = raw.groupby(key)["parameter"].nunique()
                both_dates = sorted({d.strftime("%Y-%m-%d") for d, _ in n_inst[n_inst > 1].index})
                # one value per aquarium per date: the average of the instruments when both were used
                df = (raw.sort_values(key + ["parameter"]).groupby(key, as_index=False)
                      .agg(id=("id", "first"), sample_time=("sample_time", "first"), when=("when", "first"),
                           value=("value", "mean"), notes=("notes", "first")))
                df["parameter"] = SPC_COMBINED
                if both_dates:
                    spc_note = ("Both instruments were used on " + ", ".join(both_dates) +
                                "; on those dates each aquarium's value is the average of the two readings.")
            df = with_meta(df) if not df.empty else df
        else:
            df = with_meta(load_manual(str(start_d), str(end_d), param))
    except Exception as e:
        st.error(f"Could not load manual data: {e}")
        return
    if df.empty:
        st.info(f"No '{param}' measurements between {start_d} and {end_d} (change the dates in the sidebar).")
        return
    contents = sorted(df["material"].unique())
    c4, c5 = st.columns([3, 1])
    shown = c4.multiselect("Aquarium contents shown", contents, default=contents, key="sp_contents")
    connect = c5.checkbox("Connect points with lines", value=True, key="sp_connect")
    df = df[df["material"].isin(shown)]
    st.caption("Uses the sidebar dates. Colour = treatment, shape = contents; each point is the mean of the "
               "replicate aquaria (same treatment + contents) measured that day, error bars = SD.")
    if spc_note:
        st.caption(spc_note)
    x_range = [pd.Timestamp(start_d), pd.Timestamp(end_d) + pd.Timedelta(days=1)]
    for exp, devs in EXPERIMENTS.items():
        fig, _, _ = build_figure(
            pd.DataFrame(), "temp", devs, x_range, pd.Timedelta(hours=1), param, f"{exp} - {param}",
            param, df, False, manual_only=True, connect=connect)
        st.plotly_chart(fig, use_container_width=True)


# ----------------------------------------------------------------------------
# Download: continuous data with sensor exclusions removed
# ----------------------------------------------------------------------------
CLEAN_RES = {"Raw (every reading, 1 min)": None, "5 min": "5min", "15 min": "15min", "1 hour": "1h",
             "6 hours": "6h", "1 day": "1D"}
MAX_EXPORT_ROWS = 400_000


def fetch_continuous_raw(start_iso, end_iso, on_progress=None):
    """Every raw reading in [start, end), paging past the API's 1000-row limit."""
    url = f"{SUPABASE_URL}/rest/v1/continuous"
    base = [("select", "*"), ("ts", f"gte.{start_iso}"), ("ts", f"lt.{end_iso}")]
    total = None
    try:  # how many rows? (lets us show progress and refuse absurdly large requests)
        r = requests.get(url, headers=_headers({"Prefer": "count=exact", "Range-Unit": "items", "Range": "0-0"}),
                         params=base, timeout=60)
        total = int(r.headers.get("Content-Range", "").split("/")[-1])
    except Exception:
        total = None
    too_big = (f"That date range holds more than {MAX_EXPORT_ROWS:,} readings. Download it in shorter pieces "
               "(change the sidebar dates) or choose a coarser resolution for a shorter range.")
    if total is not None and total > MAX_EXPORT_ROWS:
        raise RuntimeError(too_big)
    rows, offset, page = [], 0, 1000
    while True:
        r = requests.get(url, headers=_headers(),
                         params=base + [("order", "ts.asc"), ("limit", page), ("offset", offset)], timeout=60)
        chunk = _check(r).json()
        rows += chunk
        if on_progress:
            on_progress(len(rows), total)
        if len(chunk) < page:
            return pd.DataFrame(rows)
        offset += page
        if len(rows) > MAX_EXPORT_ROWS:
            raise RuntimeError(too_big)


def fmt_local(ts):
    return pd.Timestamp(ts).tz_convert(DISPLAY_TZ).strftime("%b %d %Y %H:%M")


@st.cache_data(ttl=300, show_spinner=False)
def load_corrections():
    """Corrections applied to the stored continuous data (table data_corrections); [] if there are none."""
    try:
        return select_all("data_corrections", {"select": "*", "order": "start_ts.asc"})
    except Exception:
        return []


def corrections_overlapping(s_utc, e_utc):
    return [c for c in load_corrections()
            if pd.to_datetime(c["start_ts"], utc=True) < pd.Timestamp(e_utc)
            and pd.to_datetime(c["end_ts"], utc=True) >= pd.Timestamp(s_utc)]


def corrections_notice():
    if start_d > end_d:
        return
    s_utc = local_to_utc(datetime.combine(start_d, time(0, 0)))
    e_utc = local_to_utc(datetime.combine(end_d + timedelta(days=1), time(0, 0)))
    for c in corrections_overlapping(s_utc, e_utc):
        cols = ", ".join(x.strip() for x in c["columns"].split(","))
        st.info(f"**Data correction ({c['label']}):** {cols} between {fmt_local(c['start_ts'])} and "
                f"{fmt_local(c['end_ts'])} were recalculated in the database"
                + (f" on {c['applied_on']}." if c.get("applied_on") else "."))
        with st.expander("Details of this correction"):
            st.write(c["description"])


def make_clean_continuous(df, exclusions, limits, rule, corrections=()):
    """Blank (NA) every reading that falls inside a sensor exclusion window; optionally also readings outside the
    cleaning limits; optionally take medians per time window. Returns (table, readings removed per sensor,
    readings removed by limits). Rows are never dropped, so other sensors keep their data at the same timestamps."""
    out = pd.DataFrame({"ts": pd.to_datetime(df["ts"], utc=True)})
    cols = [c for c in VALUE_COLS if c in df.columns]
    for c in cols:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    flags = []
    for c in corrections:  # 1 for readings inside a window where stored values were corrected, else 0
        in_window = (out["ts"] >= pd.to_datetime(c["start_ts"], utc=True)) & (out["ts"] <= pd.to_datetime(c["end_ts"], utc=True))
        out[c["label"]] = in_window.astype(int)
        flags.append(c["label"])
    removed = {}
    for e in exclusions:
        col = e["column_name"]
        if col not in out:
            continue
        mask = (out["ts"] >= pd.to_datetime(e["start_ts"], utc=True)) & out[col].notna()
        if e.get("end_ts"):
            mask &= out["ts"] <= pd.to_datetime(e["end_ts"], utc=True)
        removed[col] = removed.get(col, 0) + int(mask.sum())
        out.loc[mask, col] = np.nan
    n_limits = 0
    if limits:
        t_lo, t_hi, c_lo, c_hi = limits
        for c in cols:
            lo, hi = (t_lo, t_hi) if c in TEMP_COLS else (c_lo, c_hi)
            bad = out[c].notna() & ((out[c] < lo) | (out[c] > hi))
            n_limits += int(bad.sum())
            out.loc[bad, c] = np.nan
    local = out["ts"].dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
    if rule is None:
        res = out.drop(columns="ts")
        res.insert(0, "timestamp_utc", out["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        res.insert(0, "timestamp_local", local.dt.strftime("%Y-%m-%d %H:%M:%S"))
    else:
        rs = out.drop(columns="ts").set_index(local).resample(rule)
        res = rs[cols].median()
        for f in flags:  # a time window is flagged if any reading in it was corrected
            res[f] = rs[f].max()
        res = res.dropna(subset=cols, how="all").rename_axis("timestamp_local").reset_index()
        for f in flags:
            res[f] = res[f].astype(int)
        res["timestamp_local"] = res["timestamp_local"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return res, removed, n_limits


def build_export_notes(start, end, res_label, limits, excl, removed, corrections, s_utc, e_utc):
    """Plain-text description of how the downloaded file was made."""
    L = ["Continuous sensor data export",
         f"Date range (local time, {DISPLAY_TZ}): {start} to {end}",
         f"Resolution: {res_label}" + ("" if res_label.startswith("Raw") else " (median of the readings in each window)"),
         "Timestamps: timestamp_local is local time; timestamp_utc is UTC.",
         "Columns: temp_Nc = water temperature (C) for device N; co2_Nc = CO2 (ppm) for device N.", ""]
    L.append("Sensor exclusions applied (the sensor's readings inside each window are blank; other sensors are unaffected):")
    mine = [e for e in excl if pd.to_datetime(e["start_ts"], utc=True) < pd.Timestamp(e_utc)
            and (not e.get("end_ts") or pd.to_datetime(e["end_ts"], utc=True) >= pd.Timestamp(s_utc))]
    for e in mine:
        end_txt = fmt_local(e["end_ts"]) if e.get("end_ts") else "ongoing"
        L.append(f"- {SENSORS.get(e['column_name'], e['column_name'])}: {fmt_local(e['start_ts'])} to {end_txt}"
                 + (f" - {e['reason']}" if e.get("reason") else ""))
    if not mine:
        L.append("- none in this date range")
    if removed:
        L.append("Raw readings blanked: " + "; ".join(f"{k}: {v:,}" for k, v in removed.items()))
    L.append("")
    if limits:
        L.append(f"Data cleaning limits applied (readings outside are blank): temperature {limits[0]:g} to {limits[1]:g} C, "
                 f"CO2 {limits[2]:g} to {limits[3]:g} ppm.")
    else:
        L.append("Data cleaning limits were NOT applied.")
    L.append("")
    L.append("Corrections already applied to the stored values:")
    for c in corrections:
        L.append(f"- {c['label']}: {c['columns']}, {fmt_local(c['start_ts'])} to {fmt_local(c['end_ts'])}"
                 + (f" (applied {c['applied_on']})" if c.get("applied_on") else ""))
        L.append(f"  {c['description']}")
        L.append(f"  In the CSV, the column '{c['label']}' is 1 for rows inside this window and 0 otherwise.")
    if not corrections:
        L.append("- none affecting this date range")
    return "\n".join(L) + "\n"


def continuous_export_section():
    with st.expander("Download continuous data with sensor exclusions removed"):
        st.caption("Uses the sidebar dates. Readings inside a sensor's exclusion window (see Sensor exclusions) are left "
                   "blank for that sensor only, so every other sensor keeps its data at the same timestamps. The "
                   "database is not changed. Timestamps are given in local time and UTC.")
        c1, c2 = st.columns([1, 2])
        res_label = c1.selectbox("Resolution", list(CLEAN_RES), key="cx_res",
                                 help="Coarser choices give the median of the readings in each time window.")
        apply_limits = c2.checkbox(
            f"Also blank readings outside the Data cleaning limits (temperature {tmin:g}-{tmax:g} C, "
            f"CO2 {cmin:g}-{cmax:g} ppm)", key="cx_limits")
        limits = (tmin, tmax, cmin, cmax) if apply_limits else None
        sig = (str(start_d), str(end_d), res_label, limits)

        if st.button("Prepare file", key="cx_prepare"):
            if start_d > end_d:
                st.error("Start date is after end date.")
            else:
                bar = st.progress(0.0, text="Loading readings...")

                def on_progress(n, total):
                    bar.progress(min(n / total, 1.0) if total else 0.0, text=f"Loaded {n:,} readings...")
                try:
                    s_utc = local_to_utc(datetime.combine(start_d, time(0, 0)))
                    e_utc = local_to_utc(datetime.combine(end_d + timedelta(days=1), time(0, 0)))
                    raw = fetch_continuous_raw(s_utc.isoformat(), e_utc.isoformat(), on_progress)
                    if raw.empty:
                        st.session_state.pop("cx_export", None)
                        st.info("No continuous data in this date range.")
                    else:
                        excl = select_all("exclusions", {"select": "*"})
                        corrs = corrections_overlapping(s_utc, e_utc)
                        table, removed, n_limits = make_clean_continuous(raw, excl, limits, CLEAN_RES[res_label], corrs)
                        st.session_state["cx_export"] = {
                            "sig": sig, "csv": table.to_csv(index=False).encode(), "rows": len(table),
                            "raw_rows": len(raw), "removed": removed, "n_limits": n_limits,
                            "name": f"continuous_clean_{start_d}_to_{end_d}.csv",
                            "notes": build_export_notes(start_d, end_d, res_label, limits, excl, removed, corrs,
                                                        s_utc, e_utc).encode(),
                            "notes_name": f"continuous_clean_{start_d}_to_{end_d}_notes.txt"}
                except Exception as e:
                    st.error(f"Could not prepare the file: {e}")
                bar.empty()

        ex = st.session_state.get("cx_export")
        if ex and ex["sig"] == sig:
            total_removed = sum(ex["removed"].values())
            st.success(f"{ex['rows']:,} rows ready ({ex['raw_rows']:,} raw readings). "
                       f"{total_removed:,} sensor readings blanked by exclusions"
                       + (f", {ex['n_limits']:,} more outside the cleaning limits." if limits else "."))
            if ex["removed"]:
                st.dataframe(pd.DataFrame({"Sensor": [SENSORS.get(k, k) for k in ex["removed"]],
                                           "Raw readings blanked": list(ex["removed"].values())}),
                             hide_index=True, use_container_width=True)
            d1, d2 = st.columns(2)
            d1.download_button("Download CSV", ex["csv"], ex["name"], "text/csv", key="cx_download",
                               use_container_width=True)
            d2.download_button("Download notes (TXT)", ex["notes"], ex["notes_name"], "text/plain", key="cx_notes",
                               use_container_width=True,
                               help="Which exclusions, limits and database corrections the CSV reflects.")
        elif ex:
            st.caption("The dates or settings changed - click 'Prepare file' again.")


def dashboard_tab():
    continuous_section()
    corrections_notice()
    continuous_export_section()
    spot_check_section()


# ----------------------------------------------------------------------------
# Page: Enter data
# ----------------------------------------------------------------------------
def apply_editor_state(base, state):
    """Rebuild what the Enter data table currently shows: the table it was given plus the edits Streamlit records in
    st.session_state[<editor key>] (its documented keys: edited_rows, added_rows, deleted_rows)."""
    df = base.copy().reset_index(drop=True)
    state = state or {}
    for pos, changes in (state.get("edited_rows") or {}).items():
        pos = int(pos)
        if 0 <= pos < len(df):
            for col, val in changes.items():
                if col in df.columns:
                    df.at[pos, col] = val
    gone = [int(i) for i in (state.get("deleted_rows") or []) if 0 <= int(i) < len(df)]
    df = df.drop(index=gone)
    added = state.get("added_rows") or []
    if added:
        df = pd.concat([df, pd.DataFrame(added).reindex(columns=df.columns)], ignore_index=True)
    return df.reset_index(drop=True)


def quick_fill_volume(df, cols, pick, vol, keep_existing):
    """Put `vol` mL in the replenishment column for every row whose aquarium contains one of the `pick` contents
    (from metadata.csv). Rows that already have a volume are left alone if keep_existing. Also refreshes the
    read-only Contents / Treatment columns, so rows added by hand get them too. Returns (new table, rows filled)."""
    cur = df.copy()
    ids = list(cur["aquarium_id"])
    cur["Contents"] = [mat_of(a) if isinstance(a, str) else None for a in ids]
    cur["Treatment"] = [treat_of(a) if isinstance(a, str) else None for a in ids]
    mask = pd.Series([isinstance(a, str) and a != REPL_ID and mat_of(a) in pick for a in ids], index=cur.index)
    cur[cols] = cur[cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    if keep_existing:
        mask &= cur[REPLENISH_PARAM].isna()
    cur.loc[mask, REPLENISH_PARAM] = float(vol)
    return cur, int(mask.sum())


def entry_tab():
    if not IS_EDITOR:
        st.error("Editor access is required.")
        return
    st.subheader("Enter a paper datasheet")
    if HIDDEN_ENTRY:
        st.caption(f"Hidden from this table: {', '.join(sorted(HIDDEN_ENTRY))} "
                   "(still shown for dates that already have values).")
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    c1, c2 = st.columns([1, 4])
    sample_date = c1.date_input("Date sampled", value=now_local_date(), key="entry_date")

    st.markdown("**1. Choose which aquaria were sampled** (you can add or remove individual rows in the table below)")
    b = st.columns([2, 2, 2, 1, 1])
    b[0].button("Monitoring tanks (C)", on_click=set_devices, args=(DEVICES, ["C"]), use_container_width=True)
    b[1].button("Devices 1-4 (A-J)", on_click=set_devices, args=([1, 2, 3, 4], POSITIONS), use_container_width=True)
    b[2].button("Devices 5-8 (A-J)", on_click=set_devices, args=([5, 6, 7, 8], POSITIONS), use_container_width=True)
    b[3].button("Clear", on_click=set_devices, args=([], []), use_container_width=True)
    m1, m2, m3 = st.columns(3)
    devs = m1.multiselect("Devices", DEVICES, key="entry_devices")
    poss = m2.multiselect("Positions", POSITIONS, key="entry_positions")
    extra = m3.multiselect("Extra individual aquaria", ALL_IDS, key="entry_extra")
    repl = st.checkbox("Also enter replenishment water (probe readings of the water added to the aquaria; "
                       "saved with this date, never plotted)", key="entry_repl")

    try:
        existing = load_sheet(str(sample_date))
    except Exception as e:
        st.error(f"Could not load existing data: {e}")
        return

    chosen = {f"{d}{p}" for d in devs for p in poss} | set(extra) | ({REPL_ID} if repl else set())
    existing_ids = set(existing["aquarium_id"])
    ids = sorted(chosen | existing_ids, key=id_sort_key)
    # Hidden columns still appear for dates that already hold values for them, so re-saving never deletes data
    cols = ENTRY_PARAMS + sorted(set(existing["parameter"]) - set(ENTRY_PARAMS))

    base = pd.DataFrame({
        "aquarium_id": pd.Series(ids, dtype="object"),
        # Read-only reference columns from metadata.csv: what is in each aquarium (not saved to the database)
        "Contents": pd.Series([mat_of(a) for a in ids], dtype="object"),
        "Treatment": pd.Series([treat_of(a) for a in ids], dtype="object"),
        "Time": pd.Series([None] * len(ids), dtype="object"),
    })
    times = existing.dropna(subset=["sample_time"]).groupby("aquarium_id")["sample_time"].first()
    for aq, t in times.items():
        base.loc[base["aquarium_id"] == aq, "Time"] = str(t)[:5]
    for p in cols:
        base[p] = np.nan
    for _, r in existing.iterrows():
        base.loc[base["aquarium_id"] == r["aquarium_id"], r["parameter"]] = r["value"]
    base[cols] = base[cols].astype("float64")
    # One free-text note per aquarium (stored on each of that aquarium's rows for the date)
    base["Notes"] = pd.Series([None] * len(ids), dtype="object")
    notes = existing.dropna(subset=["notes"])
    notes = notes[notes["notes"].astype(str).str.strip() != ""].groupby("aquarium_id")["notes"].first()
    for aq, n in notes.items():
        base.loc[base["aquarium_id"] == aq, "Notes"] = str(n)

    st.markdown("**2. Type the values** (Tab / Enter to move; leave blanks empty)")
    st.caption(f"Replenishment water: enter the volume added to each aquarium (mL) in the \"{ENTRY_LABELS[REPLENISH_PARAM]}\" "
               "column and the water source in Notes. It is recorded and listed on the Manual data page but not plotted. "
               "One volume per aquarium per date: if water was added more than once, enter the total and say so in Notes.")
    if existing_ids:
        st.caption(f"{len(existing_ids)} aquaria already saved for {sample_date}. They are shown below; "
                   "saving replaces everything for this date with what is in the table.")
    sig = hashlib.md5(("|".join(ids) + str(sample_date) + "|".join(cols)).encode()).hexdigest()[:10]
    # The editor key changes (fill_n) whenever Quick fill rebuilds the table, which resets the editor to the new values.
    ekey = f"sheet_{sig}_{st.session_state.get('save_n', 0)}_{st.session_state.get('fill_n', 0)}"
    seed = st.session_state.get("entry_seed")
    if seed and seed["sig"] == sig:
        base = seed["df"].copy()   # the table as left by the last Quick fill (it kept everything typed before it)

    # --- Quick fill: same replenishment volume for every aquarium with the chosen contents ---
    if REPLENISH_PARAM in cols:
        with st.container(border=True):
            st.markdown("**Quick fill: replenishment volume** (applies to the aquaria listed in the table below)")
            if st.session_state.get("fill_msg"):
                st.success(st.session_state.pop("fill_msg"))
            present = sorted({mat_of(a) for a in base["aquarium_id"] if isinstance(a, str) and a != REPL_ID})
            if not present:
                st.caption("Choose aquaria in step 1 first.")
            else:
                f1, f2, f3 = st.columns([1, 3, 2])
                vol = f1.number_input("Volume (mL)", min_value=0.0, value=250.0, step=10.0, format="%g", key="fill_vol")
                pick = f2.multiselect(
                    "Add to aquaria containing", present, default=present,
                    key="fill_pick_" + hashlib.md5("|".join(present).encode()).hexdigest()[:8],
                    help="Remove the contents that did NOT get water, e.g. take out Mixed MP.")
                keep = f3.checkbox("Don't overwrite volumes already entered", value=True, key="fill_keep")
                if st.button("Fill volume", disabled=not pick):
                    cur = apply_editor_state(base, st.session_state.get(ekey))   # keep whatever was typed so far
                    cur, n_filled = quick_fill_volume(cur, cols, pick, vol, keep)
                    st.session_state["entry_seed"] = {"sig": sig, "df": cur}
                    st.session_state["fill_n"] = st.session_state.get("fill_n", 0) + 1
                    st.session_state["fill_msg"] = (f"Filled {n_filled} aquarium{'s' if n_filled != 1 else ''} with {vol:g} mL."
                                                    + (" Rows that already had a volume were left as they were." if keep else ""))
                    st.rerun()
    # pinned=True keeps the Aquarium column in view while scrolling sideways (same as the observation sheet;
    # _col drops the option on older Streamlit versions that don't support it).
    cfg = {"aquarium_id": _col(st.column_config.SelectboxColumn, "Aquarium", options=ALL_IDS + [REPL_ID], required=True,
                               width="small", pinned=True, help="REPL = replenishment water. Stays in view while you scroll sideways")}
    cfg["Contents"] = _col(st.column_config.TextColumn, "Contents", disabled=True, width="small", pinned=True,
                           help="What is in this aquarium (from metadata.csv). Read-only; stays in view while you scroll sideways.")
    cfg["Treatment"] = st.column_config.TextColumn("Treatment", disabled=True, width="medium",
                                                   help="Read-only, from metadata.csv.")
    cfg["Time"] = st.column_config.TextColumn(
        "Time", max_chars=8, width="small",
        help="e.g. 13:45 or 1:45 PM. Times typed without AM/PM are read as 24-hour.")
    for p in cols:
        cfg[p] = st.column_config.NumberColumn(ENTRY_LABELS.get(p, p), help=p, format="%g")
    cfg["Notes"] = st.column_config.TextColumn(
        "Notes", max_chars=500, width="large",
        help="Optional comment about this aquarium on this date (e.g. the source of any replenishment water). "
             "Needs at least one value in the row to be saved.")
    edited = st.data_editor(
        base, key=ekey, num_rows="dynamic",
        hide_index=True, use_container_width=True, column_config=cfg,
    )

    allow_empty = False
    if existing_ids:
        allow_empty = st.checkbox("Allow saving an empty sheet (this DELETES everything for this date)")

    if st.button("Save sheet", type="primary"):
        rows, errors, seen = [], [], set()
        for _, r in edited.iterrows():
            aq = r["aquarium_id"]
            if pd.isna(aq):
                continue
            if aq in seen:
                errors.append(f"Aquarium {aq} appears more than once.")
            seen.add(aq)
            try:
                t = parse_time(r["Time"])
            except ValueError:
                errors.append(f"Can't read the time '{r['Time']}' for {aq} (use e.g. 13:45 or 1:45 PM).")
                t = None
            note = r["Notes"]
            note = None if pd.isna(note) or not str(note).strip() else str(note).strip()
            n_before = len(rows)
            for p in cols:
                if pd.notna(r[p]):
                    rows.append({"aquarium_id": aq, "parameter": p, "value": float(r[p]),
                                 "sample_time": t, "notes": note})
            if note and len(rows) == n_before:
                errors.append(f"Aquarium {aq} has a note but no values, so the note can't be saved "
                              "(add a value, or clear the note).")
        if errors:
            st.error(" ".join(sorted(set(errors))))
        elif not rows and not allow_empty:
            st.warning("There are no values to save.")
        else:
            try:
                n = rpc("save_measurements", {"p_date": str(sample_date), "p_rows": rows})
                clear_manual_caches()
                st.session_state["save_n"] = st.session_state.get("save_n", 0) + 1
                st.session_state.pop("entry_seed", None)   # forget any Quick fill table; the saved data is reloaded
                st.session_state["flash"] = f"Saved {n} values for {sample_date}."
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


# ----------------------------------------------------------------------------
# Page: Manual data
# ----------------------------------------------------------------------------
def manual_tab():
    st.title("Manual measurements")
    all_dates = st.checkbox("Show all dates (ignore the sidebar dates)", value=True)
    if all_dates:
        d_lo, d_hi = "1900-01-01", "2999-12-31"
    else:
        if start_d > end_d:
            st.error("Start date is after end date.")
            return
        d_lo, d_hi = str(start_d), str(end_d)
    try:
        df = with_meta(load_manual(d_lo, d_hi, include_repl=True))
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return
    if df.empty:
        st.info("No manual measurements in this date range (set the dates in the sidebar).")
        return
    if (df["aquarium_id"] == REPL_ID).any():
        which = st.radio("Show", ["Everything", "Aquaria only", "Replenishment water only"], horizontal=True,
                         key="manual_which")
        if which == "Aquaria only":
            df = df[df["aquarium_id"] != REPL_ID]
        elif which == "Replenishment water only":
            df = df[df["aquarium_id"] == REPL_ID]
        if df.empty:
            st.info("Nothing to show for that choice in this date range.")
            return
    found = sorted(df["parameter"].unique())
    params = st.multiselect("Parameters", found, default=[p for p in found if p not in RETIRED_PARAMS])
    retired_here = [p for p in found if p in RETIRED_PARAMS]
    if retired_here:
        st.caption(f"No longer measured, so not selected by default: {', '.join(retired_here)}. "
                   "Add it above to see or download those older values.")
    view = df[df["parameter"].isin(params)].copy()
    view["sample_date"] = view["sample_date"].dt.date
    view = view[["id", "sample_date", "sample_time", "aquarium_id", "experiment", "treatment", "material", "parameter", "value", "notes"]]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download table (CSV)", view.to_csv(index=False).encode(), "manual_measurements.csv", "text/csv")

    if IS_EDITOR:
        st.markdown("### Delete a single value")
        st.caption("Use the id column above. (To fix a whole datasheet, use Enter data and re-save that date.)")
        del_id = st.number_input("Record id", min_value=0, step=1, value=0)
        if st.button("Delete record") and del_id > 0:
            try:
                delete_rows("measurements", {"id": f"eq.{int(del_id)}"})
                clear_manual_caches()
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


# ----------------------------------------------------------------------------
# Page: Samples (physical sample tracking)
# ----------------------------------------------------------------------------
# Day 0 of each experiment. Timepoints come from the collection date: T+028d = 28 days after T0, T-014d = 14 days
# before. If an experiment's T0 moves, change its date here BEFORE logging samples for it (IDs include the timepoint).
T0_DATES = {"Macroplastics": date(2026, 10, 6), "Microplastics": date(2026, 10, 30)}  # micro T0 is still planned
EXP_CODES = {"Macroplastics": "MAC", "Microplastics": "MIC"}
# Treatment codes used in sample IDs (devices 1-2 = TEMP, 3-4 = AMBI, 5-6 = TCO2, 7-8 = AMBI)
TREATMENT_CODES = {"Ambient": "AMBI", "High Temperature": "TEMP", "CO2 + High Temperature": "TCO2"}
TYPE_LETTERS = {"Water": "W", "Sediment": "S", "Swatch": "P"}
# Samples that do not come from an aquarium: source -> (sample type, text used in the sample ID)
EXTERNAL_SOURCES = {"Input water": ("Water", "InputWater"), "Input sediment": ("Sediment", "InputSediment"),
                    "Replenishment water": ("Water", "ReplenishWater")}
SAMPLE_COLS = ["id", "sample_id", "collection_date", "timepoint", "experiment", "aquarium_id", "treatment", "contents",
               "sample_part", "replicate", "sample_type", "analyte", "processing", "storage_requirement", "storage_location",
               "storage_detail", "date_processed", "processed_by", "notes"]
EDIT_COLS = ["storage_location", "storage_detail", "date_processed", "processed_by", "notes"]


def find_ref(name):
    return next((p for p in (APP_DIR / name, APP_DIR.parent / name, Path(name)) if p.exists()), None)


@st.cache_data(show_spinner=False)
def read_ref(path, mtime):  # mtime only makes the cache refresh when the file changes
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return df.apply(lambda s: s.str.strip())


def load_sample_refs():
    out = {}
    for key, fname in (("analytes", "sample_analytes.csv"), ("presets", "sample_presets.csv"),
                       ("storage", "storage_locations.csv"), ("splits", "sample_splits.csv")):
        p = find_ref(fname)
        if p is None:
            raise FileNotFoundError(f"{fname} was not found next to app.py")
        out[key] = read_ref(str(p), p.stat().st_mtime)
    return out


@st.cache_data(ttl=120, show_spinner=False)
def load_samples():
    rows = select_all("samples", [("select", "*"), ("order", "collection_date.desc,id.asc")])
    df = pd.DataFrame(rows)
    for c in SAMPLE_COLS:
        if c not in df:
            df[c] = None
    df = df[SAMPLE_COLS].copy()
    for c in ("collection_date", "date_processed"):
        conv = pd.to_datetime(df[c], errors="coerce")
        df[c] = [d.date() if pd.notna(d) else None for d in conv]
    return df


def insert_samples(rows, chunk=500):
    """Insert new samples; ones whose sample_id already exists are skipped. Returns how many were added."""
    added = 0
    for i in range(0, len(rows), chunk):
        r = requests.post(
            f"{SUPABASE_URL}/rest/v1/samples", params={"on_conflict": "sample_id"},
            headers=_headers({"Content-Type": "application/json",
                              "Prefer": "resolution=ignore-duplicates,return=representation"}),
            json=rows[i:i + chunk], timeout=120)
        added += len(_check(r).json())
    return added


def device_of(aq):
    return int("".join(ch for ch in str(aq) if ch.isdigit()) or 0)


def aq_label(aq):
    return f"{aq} · {exp_short(aq)} · {treat_of(aq)} · {mat_of(aq)} · {rep_of(aq)}"


def timepoint_label(collected, t0):
    n = (collected - t0).days
    return f"T{'+' if n >= 0 else '-'}{abs(n):03d}d"


def storage_warning(requirement, location):
    """Soft check: does the chosen location match the analyte's storage requirement? Returns text or None."""
    if not requirement or not location:
        return None
    r, loc = requirement.lower(), location.lower()
    kind = ("-80" if "-80" in loc else "freezer" if "freezer" in loc else "fridge" if "fridge" in loc
            else "room" if "room temp" in loc else None)
    if kind is None:
        return None
    if r.startswith("freeze -80"):
        ok = kind == "-80"
    elif r.startswith("freeze") and "extract" not in r:
        ok = kind in ("-80", "freezer")
    elif r.startswith("refrigerate"):
        ok = kind == "fridge"
    else:
        return None
    return None if ok else f"requires '{requirement}' but is set to '{location}'"


def build_units(mode, chosen, source, n_rep):
    """The things sampled: aquaria (from metadata.csv) or external sources (replicate numbers)."""
    units = []
    if mode == "external":
        ccode = EXTERNAL_SOURCES[source][1]
        for i in range(1, n_rep + 1):
            units.append({"aquarium_id": None, "treatment": None, "contents": source, "replicate": f"R{i}",
                          "tcode": "EXT", "ccode": ccode})
    else:
        for a in chosen:
            t = treat_of(a)
            units.append({"aquarium_id": a, "treatment": t, "contents": mat_of(a), "replicate": rep_of(a),
                          "tcode": TREATMENT_CODES.get(t) or re.sub(r"[^A-Za-z0-9]", "", t).upper()[:6],
                          "ccode": re.sub(r"[^A-Za-z0-9]", "", mat_of(a))})
    return units


def check_units(units):
    """Replicate numbers must identify an aquarium within treatment + contents. Returns a list of problems."""
    problems, seen = [], {}
    for u in units:
        if u["aquarium_id"] is None:
            continue
        if not re.fullmatch(r"R\d+", u["replicate"] or ""):
            problems.append(f"{u['aquarium_id']} has no valid replicate (R#) in metadata.csv.")
            continue
        seen.setdefault((u["treatment"], u["contents"], u["replicate"]), []).append(u["aquarium_id"])
    for (t, c, r), aqs in seen.items():
        if len(aqs) > 1:
            problems.append(f"{' and '.join(aqs)} are both listed as {t} / {c} / {r} in metadata.csv, so their "
                            "sample IDs would be identical. Correct the Replicate column and reboot the app.")
    return problems


def split_rules(df):
    """sample_splits.csv -> {(experiment, contents, sample type): [parts]}. Aquaria with these contents are sampled
    into several separate containers for that sample type (e.g. Macroplastics Mixed swatches: PP, CA, PS)."""
    return {(r["Experiment"], r["Contents"], r["Sample Type"]): [x.strip() for x in r["Parts"].split(";") if x.strip()]
            for _, r in df.iterrows()}


def build_sample_rows(exp, collected, units, analytes, notes, storage, splits=None):
    splits = splits or {}
    tp = timepoint_label(collected, T0_DATES[exp])
    rows = []
    for u in units:
        for _, a in analytes.iterrows():
            stype = a["Sample Type"]
            loc, detail = storage.get((a["Analyte"], stype), (None, None))
            for part in splits.get((exp, u["contents"], stype)) or [None]:
                ctoken = u["ccode"] if part is None else f"{u['ccode']}-{re.sub(r'[^A-Za-z0-9]', '', part)}"
                sid = "_".join([collected.strftime("%y%m%d"), tp, EXP_CODES.get(exp, exp[:3].upper()), u["tcode"],
                                ctoken, u["replicate"], TYPE_LETTERS.get(stype, stype[:1].upper()), a["Code"]])
                rows.append({
                    "sample_id": sid, "collection_date": collected.isoformat(), "timepoint": tp, "experiment": exp,
                    "aquarium_id": u["aquarium_id"], "treatment": u["treatment"], "contents": u["contents"],
                    "sample_part": part, "replicate": u["replicate"], "sample_type": stype, "analyte": a["Analyte"],
                    "processing": a["Sample Treatment"] or None,
                    "storage_requirement": a["Storage Requirement"] or None,
                    "storage_location": loc or None, "storage_detail": detail or None, "notes": notes or None,
                })
    return rows


def set_analytes(labels):
    st.session_state["smp_analytes"] = labels


def log_collection(refs):
    presets, analytes_all = refs["presets"], refs["analytes"]
    storage = refs["storage"]["Location"].tolist()
    splits = split_rules(refs["splits"])
    if META_PROBLEM:
        st.warning(f"metadata.csv: {META_PROBLEM}")

    c1, c2 = st.columns([2, 1])
    preset_name = c1.selectbox("What was sampled?", presets["Preset"].tolist(), key="smp_preset")
    preset = presets[presets["Preset"] == preset_name].iloc[0]
    mode, exp, source, n_rep = preset["Mode"], preset["Experiment"], None, 3
    collected = c2.date_input("Date collected", value=now_local_date(), key="smp_date")

    if mode == "external":
        e1, e2, e3 = st.columns(3)
        exp = e1.selectbox("Experiment", list(EXPERIMENTS), key="smp_ext_exp")
        source = e2.selectbox("Source", list(EXTERNAL_SOURCES), key="smp_ext_src")
        n_rep = int(e3.number_input("Number of replicates", min_value=1, max_value=12, value=3, key="smp_ext_n"))
        chosen = []
    else:
        pool = sorted([a for a in ALL_IDS if device_of(a) in EXPERIMENTS[exp]], key=id_sort_key)
        if mode == "preset":
            wanted = {x.strip() for x in preset["Contents"].split(";") if x.strip()}
            default = [a for a in pool if mat_of(a) in wanted]
            label = "Aquaria (remove any that were not sampled)"
        else:
            default, label = [], "Aquaria sampled (type to search, e.g. 'PS' or '3B')"
        chosen = st.multiselect(label, pool, default=default, format_func=aq_label, key=f"smp_aq_{preset_name}")

    t0 = T0_DATES.get(exp)
    if t0 is None:
        st.error(f"No T0 date is set for {exp} (T0_DATES in app.py).")
        return
    tp = timepoint_label(collected, t0)
    st.caption(f"Timepoint **{tp}** (T0 for {exp} = {t0}).")

    pool_an = analytes_all[analytes_all["Experiment"] == exp]
    if mode == "external":
        pool_an = pool_an[pool_an["Sample Type"] == EXTERNAL_SOURCES[source][0]]
    labels = {f"{r['Analyte']} ({r['Sample Type']})": i for i, r in pool_an.iterrows()}
    st.session_state["smp_analytes"] = [x for x in st.session_state.get("smp_analytes", []) if x in labels]
    types = list(dict.fromkeys(pool_an["Sample Type"]))
    bc = st.columns(len(types) + 1)
    for col, t in zip(bc, types):
        col.button(f"All {t.lower()}", key=f"smp_all_{t}", use_container_width=True, on_click=set_analytes,
                   args=([k for k in labels if k.endswith(f"({t})")],))
    bc[-1].button("Clear", key="smp_clear", use_container_width=True, on_click=set_analytes, args=([],))
    picked = st.multiselect("Analytes collected", list(labels), key="smp_analytes")
    notes = st.text_input("Notes for all of these samples (optional)", key="smp_notes")

    units = build_units(mode, chosen, source, n_rep)
    if not units or not picked:
        st.info("Choose the aquaria (or source) and at least one analyte to see what will be created.")
        return
    problems = check_units(units)
    for msg in problems:
        st.error(msg)
    if problems:
        return
    sel = pool_an.loc[[labels[k] for k in picked]]

    preview = build_sample_rows(exp, collected, units, sel, notes, {}, splits)
    try:
        have = {r["sample_id"] for r in select_all(
            "samples", [("select", "sample_id"), ("collection_date", f"eq.{collected.isoformat()}")])}
    except Exception as e:
        st.error(f"Could not check existing samples: {e}")
        return
    n_new = sum(1 for r in preview if r["sample_id"] not in have)
    unit_word = "aquaria" if mode != "external" else "replicates"
    st.markdown(f"**{len(units)} {unit_word} × {len(sel)} analytes = {len(preview)} samples**"
                + (f" ({len(preview) - n_new} already logged, they will be skipped)" if n_new != len(preview) else ""))
    n_parts = sum(1 for r in preview if r["sample_part"])
    if n_parts:
        st.caption(f"{n_parts} of these are separate part samples (e.g. Mixed swatches are split into PP / CA / PS), "
                   "which is why the total is higher than aquaria × analytes.")
    st.caption("Example ID: " + preview[0]["sample_id"])

    st.markdown("**Where are they stored?** (optional - you can also fill this in later from the Sample list)")
    store_df = pd.DataFrame({
        "Analyte": list(picked),
        "Storage requirement": [r["Storage Requirement"] for _, r in sel.iterrows()],
        "Storage location": pd.Series([None] * len(sel), dtype="object"),
        "Storage detail (shelf / box)": [""] * len(sel),
    })
    key = "smp_store_" + hashlib.md5(("|".join(picked) + preset_name).encode()).hexdigest()[:8]
    edited = st.data_editor(
        store_df, key=key, hide_index=True, use_container_width=True,
        disabled=["Analyte", "Storage requirement"],
        column_config={"Storage location": st.column_config.SelectboxColumn("Storage location", options=storage),
                       "Storage detail (shelf / box)": st.column_config.TextColumn("Storage detail (shelf / box)")})
    store_map = {}
    for (_, a), (_, e) in zip(sel.iterrows(), edited.iterrows()):
        loc = e["Storage location"] if pd.notna(e["Storage location"]) else None
        det = str(e["Storage detail (shelf / box)"]).strip() or None
        store_map[(a["Analyte"], a["Sample Type"])] = (loc, det)
        w = storage_warning(a["Storage Requirement"], loc)
        if w:
            st.warning(f"{a['Analyte']} ({a['Sample Type']}) {w}.")

    if st.button(f"Create {n_new} samples", type="primary", disabled=n_new == 0):
        try:
            added = insert_samples(build_sample_rows(exp, collected, units, sel, notes, store_map, splits))
            load_samples.clear()
            st.session_state["flash_smp"] = f"Created {added} samples for {collected}."
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))


def _norm(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, str):
        return v.strip() or None
    if isinstance(v, pd.Timestamp):
        return v.date()
    return v


def sample_list(refs):
    try:
        df = load_samples()
    except Exception as e:
        st.error(f"Could not load samples: {e}")
        return
    if df.empty:
        st.info("No samples have been logged yet." + (" Use 'Log a collection'." if IS_EDITOR else ""))
        return
    storage = refs["storage"]["Location"].tolist()

    f = st.columns(4)
    exp_sel = f[0].multiselect("Experiment", sorted(df["experiment"].unique()), key="sl_exp")
    date_sel = f[1].multiselect("Collection date", sorted({str(x) for x in df["collection_date"]}, reverse=True),
                                key="sl_date")
    type_sel = f[2].multiselect("Sample type", sorted(df["sample_type"].unique()), key="sl_type")
    an_sel = f[3].multiselect("Analyte", sorted(df["analyte"].unique()), key="sl_analyte")
    g = st.columns([1, 1, 2])
    no_store = g[0].checkbox("No storage location yet", key="sl_nostore")
    no_proc = g[1].checkbox("Not processed yet", key="sl_noproc")
    search = g[2].text_input("Search sample ID or notes", key="sl_search")
    st.caption("Leave a filter blank to include everything. Save any edits before changing the filters.")

    view = df
    if exp_sel:
        view = view[view["experiment"].isin(exp_sel)]
    if date_sel:
        view = view[view["collection_date"].astype(str).isin(date_sel)]
    if type_sel:
        view = view[view["sample_type"].isin(type_sel)]
    if an_sel:
        view = view[view["analyte"].isin(an_sel)]
    if no_store:
        view = view[view["storage_location"].isna() | (view["storage_location"] == "")]
    if no_proc:
        view = view[view["date_processed"].isna()]
    if search.strip():
        q = search.strip().lower()
        view = view[view["sample_id"].str.lower().str.contains(q, regex=False)
                    | view["notes"].fillna("").str.lower().str.contains(q, regex=False)]

    n_nostore = int((view["storage_location"].isna() | (view["storage_location"] == "")).sum())
    n_noproc = int(view["date_processed"].isna().sum())
    st.caption(f"{len(view)} of {len(df)} samples shown. {n_nostore} without a storage location, "
               f"{n_noproc} not yet processed.")
    st.download_button("Download shown samples (CSV)", view.drop(columns=["id"]).to_csv(index=False).encode(),
                       "samples.csv", "text/csv")

    show_cols = [c for c in SAMPLE_COLS if c != "id"]
    if view.empty:
        return
    if not IS_EDITOR or len(view) > 2000:
        if IS_EDITOR:
            st.info("More than 2,000 samples match - narrow the filters above to edit them.")
        st.dataframe(view[show_cols], hide_index=True, use_container_width=True)
        return

    ed_df = view[SAMPLE_COLS].reset_index(drop=True)
    ed_df.insert(0, "Delete?", False)
    opts = sorted(set(storage) | {x for x in view["storage_location"].dropna() if x})
    cfg = {
        "id": None,
        "Delete?": st.column_config.CheckboxColumn("Delete?", help="Tick to remove a sample logged by mistake"),
        "storage_location": st.column_config.SelectboxColumn("Storage location", options=opts),
        "storage_detail": st.column_config.TextColumn("Storage detail (shelf / box)"),
        "date_processed": st.column_config.DateColumn("Date processed", format="YYYY-MM-DD"),
        "processed_by": st.column_config.TextColumn("Tech"),
        "notes": st.column_config.TextColumn("Notes"),
    }
    disabled = [c for c in ed_df.columns if c not in EDIT_COLS + ["Delete?"]]
    key = f"sl_editor_{st.session_state.get('sl_n', 0)}_" + hashlib.md5(
        ",".join(map(str, ed_df["id"])).encode()).hexdigest()[:8]
    edited = st.data_editor(ed_df, key=key, hide_index=True, use_container_width=True,
                            column_config=cfg, disabled=disabled)

    changed, to_delete = [], []
    for i in range(len(ed_df)):
        if bool(edited.at[i, "Delete?"]):
            to_delete.append(int(ed_df.at[i, "id"]))
        elif any(_norm(edited.at[i, c]) != _norm(ed_df.at[i, c]) for c in EDIT_COLS):
            changed.append(i)

    if st.button(f"Save changes ({len(changed)})", type="primary", disabled=not changed):
        payload, warns = [], set()
        for i in changed:
            row = {"id": int(ed_df.at[i, "id"])}
            for c in EDIT_COLS:
                v = _norm(edited.at[i, c])
                row[c] = v.isoformat() if isinstance(v, date) else v
            payload.append(row)
            w = storage_warning(ed_df.at[i, "storage_requirement"], row["storage_location"])
            if w:
                warns.add(f"{ed_df.at[i, 'analyte']} {w}")
        try:
            n = rpc("update_samples", {"p_rows": payload})
            load_samples.clear()
            st.session_state["sl_n"] = st.session_state.get("sl_n", 0) + 1
            st.session_state["flash_smp"] = f"Saved changes to {n} samples."
            if warns:
                st.session_state["flash_smp_warn"] = "Check storage: " + "; ".join(sorted(warns)[:4])
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))

    if to_delete:
        st.warning(f"{len(to_delete)} sample(s) ticked for deletion.")
        sure = st.checkbox("Yes, permanently delete the ticked samples", key="sl_sure")
        if st.button("Delete ticked samples", disabled=not sure):
            try:
                delete_rows("samples", {"id": f"in.({','.join(map(str, to_delete))})"})
                load_samples.clear()
                st.session_state["sl_n"] = st.session_state.get("sl_n", 0) + 1
                st.session_state["flash_smp"] = f"Deleted {len(to_delete)} samples."
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


def samples_tab():
    st.title("Physical samples")
    if st.session_state.get("flash_smp"):
        st.success(st.session_state.pop("flash_smp"))
    if st.session_state.get("flash_smp_warn"):
        st.warning(st.session_state.pop("flash_smp_warn"))
    try:
        refs = load_sample_refs()
    except Exception as e:
        st.error(f"Could not load the sample reference files: {e}")
        return
    if IS_EDITOR:
        t_log, t_list = st.tabs(["Log a collection", "Sample list"])
        with t_log:
            log_collection(refs)
        with t_list:
            sample_list(refs)
    else:
        sample_list(refs)


# ----------------------------------------------------------------------------
# Page: Sensor exclusions
# ----------------------------------------------------------------------------
def exclusions_tab():
    if not IS_EDITOR:
        st.error("Editor access is required.")
        return
    st.subheader("Sensor exclusions")
    st.caption("Readings from a sensor during an exclusion window are treated as missing (NA) on the plots. "
               "Raw data is never changed, so you can delete an exclusion at any time.")
    if st.session_state.get("flash_ex"):
        st.success(st.session_state.pop("flash_ex"))
    today = now_local_date()
    with st.form("add_exclusion", clear_on_submit=True):
        sensor = st.selectbox("Sensor", list(SENSORS), format_func=SENSORS.get)
        a, b = st.columns(2)
        sd = a.date_input("Bad from (date)", value=today)
        stime = b.time_input("Bad from (time)", value=time(0, 0))
        ongoing = st.checkbox("Still bad / no end yet", value=True)
        c, d = st.columns(2)
        ed = c.date_input("Bad until (date) - ignored if 'still bad' is ticked", value=today)
        etime = d.time_input("Bad until (time)", value=time(23, 59))
        reason = st.text_input("Reason (optional)")
        submitted = st.form_submit_button("Add exclusion")
    if submitted:
        start_ts = local_to_utc(datetime.combine(sd, stime))
        end_ts = None if ongoing else local_to_utc(datetime.combine(ed, etime))
        if end_ts is not None and end_ts <= start_ts:
            st.error("The end must be after the start.")
        else:
            try:
                insert_row("exclusions", {
                    "column_name": sensor, "start_ts": start_ts.isoformat(),
                    "end_ts": end_ts.isoformat() if end_ts is not None else None,
                    "reason": reason or None,
                })
                load_continuous.clear()
                st.session_state["flash_ex"] = "Exclusion added."
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))

    try:
        rows = select_all("exclusions", {"select": "*", "order": "start_ts.desc"})
    except Exception as e:
        st.error(f"Could not load exclusions: {e}")
        return
    st.markdown("**Current exclusions**")
    if not rows:
        st.caption("None yet.")
    for r in rows:
        c = st.columns([3, 2, 2, 3, 1])
        c[0].write(SENSORS.get(r["column_name"], r["column_name"]))
        c[1].write(pd.Timestamp(r["start_ts"]).tz_convert(DISPLAY_TZ).strftime("%b %d %Y %H:%M"))
        c[2].write(pd.Timestamp(r["end_ts"]).tz_convert(DISPLAY_TZ).strftime("%b %d %Y %H:%M")
                   if r.get("end_ts") else "ongoing")
        c[3].write(r.get("reason") or "")
        if c[4].button("Delete", key=f"del_ex_{r['id']}"):
            try:
                delete_rows("exclusions", {"id": f"eq.{r['id']}"})
                load_continuous.clear()
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


# ----------------------------------------------------------------------------
# Page: Observations (paper observation sheets: water, biofilm, worm casings, plants, other)
# ----------------------------------------------------------------------------
OBS_ALL_COLS = ["id", "obs_date", "tech"] + OBS_COLS


def _has(v):
    return v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v).strip() != ""


def _flag(v):
    return bool(v) if _has(v) else False


@st.cache_data(ttl=300, show_spinner=False)
def load_observations(start_d, end_d):
    q = [("select", "*"), ("obs_date", f"gte.{start_d}"), ("obs_date", f"lte.{end_d}"),
         ("order", "obs_date.asc,aquarium_id.asc")]
    df = pd.DataFrame(select_all("observations", q))
    for c in OBS_ALL_COLS:
        if c not in df:
            df[c] = None
    df = df[OBS_ALL_COLS].copy()
    df["aquarium_id"] = df["aquarium_id"].astype(str).str.strip().str.upper()
    df["obs_date"] = pd.to_datetime(df["obs_date"])
    df["tech"] = df["tech"].map(lambda t: str(t).strip() if _has(t) else "")
    for c in OBS_BOOL_COLS:
        df[c] = df[c].map(_flag)
    return df


def obs_tech_info():
    """(names of everyone who has saved observations, whether any old sheets have no name)."""
    try:
        allobs = load_observations("1900-01-01", "2999-12-31")
    except Exception:  # noqa: BLE001
        return [], False
    return sorted({t for t in allobs["tech"] if t}, key=str.lower), bool((allobs["tech"] == "").any())


def obs_summary(r):
    """One readable line for an observation row (shown beside photos)."""
    parts = []
    water = [str(r[k]) for k in ("water_clarity", "water_color") if _has(r.get(k))]
    if water:
        parts.append("Water: " + ", ".join(water))
    bio = [str(r[k]) for k in ("biofilm_thickness", "biofilm_coverage", "biofilm_color") if _has(r.get(k))]
    if _flag(r.get("biofilm")) or bio:
        parts.append("Biofilm: " + (", ".join(bio) or "present"))
    if _flag(r.get("worms")):
        parts.append("Worm casings present")
    plant = [str(r[k]).replace("+", " + ") for k in ("plant_type", "plant_size", "plant_amount", "plant_form")
             if _has(r.get(k))]
    if _flag(r.get("plants")) or plant:
        parts.append("Plants: " + (", ".join(plant) or "present"))
    if _has(r.get("other_obs")):
        parts.append(f"Other: {r['other_obs']}")
    if _has(r.get("notes")):
        parts.append(f"Notes: {r['notes']}")
    return " · ".join(parts)


def set_obs_devices(devs, pos):
    st.session_state["obs_devices"] = devs
    st.session_state["obs_positions"] = pos


def _clean(v):
    return str(v).strip() if _has(v) else None


def build_obs_rows(edited):
    """Turn the edited table into rows for save_observations. Returns (rows, errors)."""
    rows, errors, seen = [], [], set()
    for _, r in edited.iterrows():
        aq = r["aquarium_id"]
        if not _has(aq):
            continue
        if aq in seen:
            errors.append(f"Aquarium {aq} appears more than once.")
        seen.add(aq)
        row = {"aquarium_id": aq}
        for c in OBS_TEXT_COLS:
            if c != "plant_type":
                row[c] = _clean(r[c])
        for c in OBS_BOOL_COLS:
            row[c] = _flag(r[c])
        vascular, filamentous = _flag(r["vascular"]), _flag(r["filamentous"])
        if row["plant_form"]:
            filamentous = True                          # diffuse/clumped only exists for filamentous algae
        row["plant_type"] = "+".join(n for n, on in (("Filamentous", filamentous), ("Vascular", vascular)) if on) or None
        # filling in a detail counts as ticking its box
        if any(row[c] for c in ("biofilm_thickness", "biofilm_coverage", "biofilm_color")):
            row["biofilm"] = True
        if any(row[c] for c in ("plant_type", "plant_size", "plant_amount", "plant_form")):
            row["plants"] = True
        rows.append(row)
    return rows, errors


# Short, category-marked headers (the table cuts long headers off); the full wording shows on hover.
OBS_HEADERS = {
    "water_clarity": "💧 Clarity", "water_color": "💧 Color",
    "biofilm": "🦠 Biofilm", "biofilm_thickness": "🦠 Thickness", "biofilm_coverage": "🦠 Coverage",
    "biofilm_color": "🦠 Color", "worms": "🐛 Worms",
    "plants": "🌿 Plants", "vascular": "🌿 Vascular", "filamentous": "🌿 Filamentous",
    "plant_size": "🌿 Size", "plant_amount": "🌿 Amount",
    "plant_form": "🌿 Form", "other_obs": "📝 Other", "notes": "📝 Notes",
}
OBS_HELP = {
    "water_clarity": "Water clarity", "water_color": "Water color (type it in)",
    "biofilm": "Tick if biofilm is present (filling in any biofilm detail ticks this for you)",
    "biofilm_thickness": "Biofilm thickness", "biofilm_coverage": "Biofilm extent: how much surface it covers",
    "biofilm_color": "Biofilm color (type it in)", "worms": "Worm casings seen (the worms themselves are usually not visible)",
    "plants": "Tick if plants/algae are present (filling in any plant detail ticks this for you)",
    "vascular": "Vascular plants present. Also tick Filamentous if both kinds are present",
    "filamentous": "Filamentous algae present. Also tick Vascular if both kinds are present",
    "plant_size": ("Size estimate. If both kinds are present, record each separately, e.g. '2 cm (vasc), golf ball "
                   "(filam)'. Filamentous clumps: marble, golf ball, tennis ball, ..."),
    "plant_amount": "How much is there", "plant_form": "Filamentous algae only: diffuse or clumped",
    "other_obs": "Anything else: midges and other insects, plastics, ...",
    "notes": "Free-text notes (the early open-box sheets go here)",
}


def _col(factory, *args, **kw):
    """Build a column config, dropping `pinned` on older Streamlit versions that don't have it."""
    try:
        return factory(*args, **kw)
    except TypeError:
        kw.pop("pinned", None)
        return factory(*args, **kw)


def obs_entry():
    st.subheader("Enter an observation sheet")
    if st.session_state.get("flash_obs"):
        st.success(st.session_state.pop("flash_obs"))
    c1, _ = st.columns([1, 4])
    obs_date = c1.date_input("Date observed", value=now_local_date(), key="obs_entry_date")

    names, has_unnamed = obs_tech_info()
    known = sorted(set(OBS_TECHS) | set(names), key=str.lower)
    OLD_SHEETS, NEW_TECH = "(old sheets - no name recorded)", "➕ Someone new..."
    t1, t2, _ = st.columns([2, 2, 3])
    pick = t1.selectbox("Tech (who made these observations)",
                        known + ([OLD_SHEETS] if has_unnamed else []) + [NEW_TECH], key="obs_tech_pick")
    tech = ""
    if pick == NEW_TECH:
        typed = t2.text_input("Name", key="obs_tech_new").strip()
        tech = next((k for k in known if k.lower() == typed.lower()), typed)   # reuse an existing spelling
    elif pick != OLD_SHEETS:
        tech = pick
    tech_missing = pick == NEW_TECH and not tech

    st.markdown("**1. Choose the aquaria on this sheet** (you can add or remove rows in the table below)")
    b = st.columns([2, 2, 2, 1, 1])
    b[0].button("Monitoring tanks (C)", on_click=set_obs_devices, args=(DEVICES, ["C"]), use_container_width=True, key="ob_b0")
    b[1].button("Devices 1-4 (A-J)", on_click=set_obs_devices, args=([1, 2, 3, 4], POSITIONS), use_container_width=True, key="ob_b1")
    b[2].button("Devices 5-8 (A-J)", on_click=set_obs_devices, args=([5, 6, 7, 8], POSITIONS), use_container_width=True, key="ob_b2")
    b[3].button("Clear", on_click=set_obs_devices, args=([], []), use_container_width=True, key="ob_b3")
    m1, m2, m3 = st.columns(3)
    devs = m1.multiselect("Devices", DEVICES, key="obs_devices")
    poss = m2.multiselect("Positions", POSITIONS, key="obs_positions")
    extra = m3.multiselect("Extra individual aquaria", ALL_IDS, key="obs_extra")

    try:
        day = load_observations(str(obs_date), str(obs_date))
    except Exception as e:
        st.error(f"Could not load existing observations: {e}")
        return
    existing = day.iloc[0:0] if tech_missing else day[day["tech"] == tech]   # each person has their own sheet
    others = day[day["tech"] != tech] if not tech_missing else day
    if len(others):
        who = ", ".join(f"{t or 'no name recorded'} ({n} aquaria)" for t, n in others.groupby("tech").size().items())
        st.caption(f"Also saved for {obs_date}: {who}. Saving here only changes {tech or 'this person'}'s sheet.")

    ids = sorted({f"{d}{p}" for d in devs for p in poss} | set(extra) | set(existing["aquarium_id"]), key=id_sort_key)
    base = pd.DataFrame({"aquarium_id": pd.Series(ids, dtype="object")})
    for c in OBS_UI_COLS[1:]:
        if c in OBS_UI_BOOL_COLS:
            base[c] = pd.Series([False] * len(ids), dtype=bool)
        else:
            base[c] = pd.Series([None] * len(ids), dtype="object")
    for _, r in existing.iterrows():
        i = base.index[base["aquarium_id"] == r["aquarium_id"]]
        ptype = str(r["plant_type"]).lower() if _has(r["plant_type"]) else ""
        for c in OBS_UI_COLS[1:]:
            if c == "vascular":
                base.loc[i, c] = "vascular" in ptype
            elif c == "filamentous":
                base.loc[i, c] = "filamentous" in ptype
            elif c in OBS_BOOL_COLS:
                base.loc[i, c] = _flag(r[c])
            else:
                base.loc[i, c] = str(r[c]) if _has(r[c]) else None

    st.markdown("**2. Fill in what was seen** (Tab / Enter to move)")
    st.caption("A saved row means the aquarium was looked at on this date, so an unticked box means \"not seen\". "
               "For sheets where only unusual aquaria were noted, include just those aquaria. "
               "Filling in a biofilm or plant detail counts as ticking its box, and diffuse/clumped implies filamentous. "
               "The early open-box sheets: put the text in Notes.")
    st.caption("Columns: 💧 water · 🦠 biofilm · 🐛 worm casings · 🌿 plants · 📝 other and notes. "
               "Hover over a column header for details, or drag its edge to resize it. "
               "An empty cell (shown as None) means nothing was recorded.")
    if len(existing):
        st.caption(f"{len(existing)} aquaria already saved for {obs_date} by {tech or 'no name recorded'}. They are shown "
                   "below; saving replaces that sheet with what is in the table.")

    def opts(col):
        extra_vals = [v for v in base[col].dropna().unique() if v not in OBS_OPTIONS[col]]
        return OBS_OPTIONS[col] + extra_vals

    cfg = {"aquarium_id": _col(st.column_config.SelectboxColumn, "Aquarium", options=ALL_IDS, required=True,
                               width="small", pinned=True, help="Stays in view while you scroll sideways")}
    for c in OBS_UI_COLS[1:]:
        h, tip = OBS_HEADERS[c], OBS_HELP[c]
        if c in OBS_UI_BOOL_COLS:
            cfg[c] = _col(st.column_config.CheckboxColumn, h, default=False, width="medium", help=tip)
        elif c in OBS_OPTIONS:
            cfg[c] = _col(st.column_config.SelectboxColumn, h, options=opts(c), width="medium", help=tip)
        elif c in ("other_obs", "notes"):
            cfg[c] = _col(st.column_config.TextColumn, h, max_chars=500, width="large", help=tip)
        else:
            cfg[c] = _col(st.column_config.TextColumn, h, max_chars=60, width="medium", help=tip)
    sig = hashlib.md5(("|".join(ids) + str(obs_date) + tech).encode()).hexdigest()[:10]
    edited = st.data_editor(base, key=f"obs_sheet_{sig}_{st.session_state.get('obs_save_n', 0)}",
                            num_rows="dynamic", hide_index=True, use_container_width=True, column_config=cfg)

    allow_empty = False
    if len(existing):
        allow_empty = st.checkbox("Allow saving an empty sheet (this DELETES the observations saved by "
                                  f"{tech or 'no name recorded'} for this date)")

    if st.button("Save observations", type="primary"):
        rows, errors = build_obs_rows(edited)
        if tech_missing:
            errors.append("Choose who made these observations (or type a new name) before saving.")
        if errors:
            st.error(" ".join(sorted(set(errors))))
        elif not rows and not allow_empty:
            st.warning("There are no aquaria to save.")
        else:
            try:
                n = rpc("save_observations", {"p_date": str(obs_date), "p_tech": tech, "p_rows": rows})
                load_observations.clear()
                st.session_state["obs_save_n"] = st.session_state.get("obs_save_n", 0) + 1
                st.session_state["flash_obs"] = (f"Saved observations for {n} aquaria on {obs_date}"
                                                 + (f" ({tech})." if tech else "."))
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


def obs_view():
    st.subheader("Saved observations")
    all_dates = st.checkbox("Show all dates (ignore the sidebar dates)", value=True, key="obs_all_dates")
    if all_dates:
        d_lo, d_hi = "1900-01-01", "2999-12-31"
    else:
        if start_d > end_d:
            st.error("Start date is after end date.")
            return
        d_lo, d_hi = str(start_d), str(end_d)
    try:
        df = load_observations(d_lo, d_hi)
    except Exception as e:
        st.error(f"Could not load observations: {e}")
        return
    if df.empty:
        st.info("No observations saved for this date range.")
        return
    df = df.copy()
    df["experiment"] = df["aquarium_id"].map(exp_short)
    df["treatment"] = df["aquarium_id"].map(treat_of)
    df["material"] = df["aquarium_id"].map(mat_of)
    df["treatment_full"] = df["aquarium_id"].map(treat_full)
    f1, f2, f3, f4 = st.columns(4)
    aqs = f1.multiselect("Aquaria", sorted(df["aquarium_id"].unique(), key=id_sort_key), key="obs_f_aq")
    trs = f2.multiselect("Treatment", sorted(df["treatment_full"].unique()), key="obs_f_tr")
    techs = f3.multiselect("Tech", sorted(df["tech"].unique(), key=str.lower),
                           format_func=lambda t: t or "(no name recorded)", key="obs_f_tech")
    has_type = lambda word: (lambda d: d["plant_type"].fillna("").str.contains(word))  # noqa: E731
    feat_tests = {"Biofilm": lambda d: d["biofilm"], "Worm casings": lambda d: d["worms"],
                  "Plants": lambda d: d["plants"], "Vascular plants": has_type("Vascular"),
                  "Filamentous algae": has_type("Filamentous")}
    feats = f4.multiselect("Only rows with", list(feat_tests), key="obs_f_feat")
    if aqs:
        df = df[df["aquarium_id"].isin(aqs)]
    if trs:
        df = df[df["treatment_full"].isin(trs)]
    if techs:
        df = df[df["tech"].isin(techs)]
    for f in feats:
        df = df[feat_tests[f](df)]
    view = df.copy()
    view["obs_date"] = view["obs_date"].dt.date
    view = view[["id", "obs_date", "tech", "aquarium_id", "experiment", "treatment", "material"] + OBS_COLS[1:]]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download table (CSV)", view.to_csv(index=False).encode(), "observations.csv", "text/csv")
    if IS_EDITOR:
        st.markdown("### Delete a single record")
        st.caption("Use the id column above. (To fix a whole sheet, re-save that date under Enter observations.)")
        del_id = st.number_input("Record id", min_value=0, step=1, value=0, key="obs_del_id")
        if st.button("Delete record", key="obs_del_btn") and del_id > 0:
            try:
                delete_rows("observations", {"id": f"eq.{int(del_id)}"})
                load_observations.clear()
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))


def observations_tab():
    st.title("Observations")
    if IS_EDITOR:
        t_enter, t_view = st.tabs(["Enter observations", "View observations"])
        with t_enter:
            obs_entry()
        with t_view:
            obs_view()
    else:
        obs_view()


# ----------------------------------------------------------------------------
# Page: Photos (renamed photos in a Google Drive folder; log in photo_log.csv)
# ----------------------------------------------------------------------------
PHOTO_LOG_FILE = next(
    (p for p in (APP_DIR / "photo_log.csv", APP_DIR.parent / "photo_log.csv", Path("photo_log.csv")) if p.exists()),
    None,
)
DRIVE_FOLDER_ID = str(secret("DRIVE_PHOTO_FOLDER_ID", "") or "").strip()
LOCAL_PHOTO_DIR = Path(str(secret("PHOTO_DIR", APP_DIR / "renamed_small")))
PHOTOS_PER_PAGE = 24
# What each photo tag means (shown on the Photos page). Add a tag here when you add it to photo_tools.
PHOTO_TAG_HELP = {
    "pre": "empty aquaria, before plastics were added",
    "sys": "systematic weekly photos (after plastics were added)",
    "film": "biofilm close-up",
    "plants": "plant or algae close-up",
    "water": "water clarity or color",
    "plastic": "plastics",
    "other": "anything else (e.g. insects)",
}
MAX_CACHED_IMAGES = 300  # ~250 KB each, well within the free hosting memory limit


def photo_import_diagnostics():
    """Shown when an import fails: which packages Streamlit actually installed, and where `google` comes from."""
    import importlib.metadata as md
    import importlib.util
    import sys
    lines = [f"python {sys.version.split()[0]}"]
    pkgs = ["google-auth", "requests"]
    try:  # whatever this google-auth version itself declares as required
        for req in md.requires("google-auth") or []:
            if "extra ==" not in req:
                pkgs.append(re.split(r"[ ;<>=!~\[(]", req.strip())[0])
    except md.PackageNotFoundError:
        pass
    for pkg in dict.fromkeys(pkgs):
        try:
            lines.append(f"{pkg}: {md.version(pkg)}")
        except md.PackageNotFoundError:
            lines.append(f"{pkg}: NOT INSTALLED")
    try:
        spec = importlib.util.find_spec("google")
        where = list(spec.submodule_search_locations or []) if spec else ["not found"]
    except Exception as e:  # noqa: BLE001
        where = [repr(e)]
    lines.append("'google' package location: " + ", ".join(where))
    st.caption("Diagnostics (send this to whoever is helping you):")
    st.code("\n".join(lines))


@st.cache_resource
def drive_session():
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account
    key = str(secret("SERVICE_ACCOUNT_KEY", "gcp_service_account"))
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets[key]), scopes=["https://www.googleapis.com/auth/drive.readonly"])
    return AuthorizedSession(creds)


def list_drive_folder(session, folder_id):
    """({filename: file_id}, [subfolder names]) for what is directly inside the folder (handles >1000 files)."""
    out, folders, token = {}, [], None
    while True:
        params = {"q": f"'{folder_id}' in parents and trashed=false", "fields": "nextPageToken, files(id,name,mimeType)",
                  "pageSize": 1000, "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        if token:
            params["pageToken"] = token
        r = session.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=30)
        r.raise_for_status()
        j = r.json()
        for f in j.get("files", []):
            if f.get("mimeType") == "application/vnd.google-apps.folder":
                folders.append(f["name"])
            else:
                out[f["name"]] = f["id"]
        token = j.get("nextPageToken")
        if not token:
            return out, sorted(folders)


@st.cache_data(ttl=600, show_spinner="Listing photos in Drive...")
def drive_listing(folder_id):
    return list_drive_folder(drive_session(), folder_id)


@st.cache_resource
def image_cache():
    return {}


def _download(session, file_id):
    r = session.get(f"https://www.googleapis.com/drive/v3/files/{file_id}",
                    params={"alt": "media", "supportsAllDrives": "true"}, timeout=60)
    r.raise_for_status()
    return r.content


def get_images(names):
    """name -> image bytes (Drive: fetched in parallel, cached) or a file path (local folder)."""
    if not DRIVE_FOLDER_ID:
        return {n: str(LOCAL_PHOTO_DIR / n) for n in names if (LOCAL_PHOTO_DIR / n).exists()}
    index, cache, session = drive_listing(DRIVE_FOLDER_ID)[0], image_cache(), drive_session()
    todo = [n for n in names if n in index and n not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for n, data in zip(todo, ex.map(lambda n: _download(session, index[n]), todo)):
                cache[n] = data
        while len(cache) > MAX_CACHED_IMAGES:  # evict the oldest
            cache.pop(next(iter(cache)))
    return {n: cache[n] for n in names if n in cache}


@st.cache_data(show_spinner=False)
def read_photo_log(path, mtime):  # mtime only makes the cache refresh when the file changes
    log = pd.read_csv(path, dtype=str).fillna("")
    log = log[log["new_name"] != ""].copy()
    log["date"] = pd.to_datetime(log["date"], errors="coerce")
    log = log.dropna(subset=["date"])
    log["aquaria_id"] = log["aquaria_id"].str.strip().str.upper()
    log["week"] = log["date"].dt.to_period("W-SUN").dt.start_time
    # a photo can have several tags, e.g. "film+plastic"; a blank tag counts as "sys"
    log["tags"] = log["photo_type"].map(lambda t: [x for x in re.split(r"[,;+/&\s]+", t.lower()) if x] or ["sys"])
    log["experiment"] = log["aquaria_id"].map(exp_short)
    log["treatment"] = log["aquaria_id"].map(treat_full)      # e.g. "Macro · Ambient": never just "Ambient"
    log["material"] = log["aquaria_id"].map(mat_of)
    log["replicate"] = log["aquaria_id"].map(rep_of)
    return log


def photos_tab():
    st.title("Aquarium photos")
    if PHOTO_LOG_FILE is None:
        st.info("photo_log.csv was not found. Add it to the same folder as app.py (dashboard/photo_log.csv in "
                "your repo) after running photo_tools.py, then reboot the app.")
        return
    if not DRIVE_FOLDER_ID and not LOCAL_PHOTO_DIR.exists():
        st.warning("No photo source is set. Add DRIVE_PHOTO_FOLDER_ID to the app's Secrets.")
        return
    try:
        log = read_photo_log(str(PHOTO_LOG_FILE), PHOTO_LOG_FILE.stat().st_mtime)
    except Exception as e:
        st.error(f"Could not read {PHOTO_LOG_FILE.name}: {e}")
        return
    if log.empty:
        st.info("No renamed photos in the log yet.")
        return

    from collections import Counter
    tag_counts = Counter(t for ts in log["tags"] for t in ts)
    st.caption(f"Photo log: {PHOTO_LOG_FILE.parent.name}/{PHOTO_LOG_FILE.name} · {len(log)} photos · latest "
               f"{log['date'].max():%Y-%m-%d} · tags: " + ", ".join(f"{t} {n}" for t, n in sorted(tag_counts.items())))
    if DRIVE_FOLDER_ID:
        try:
            on_drive = {n for n in drive_listing(DRIVE_FOLDER_ID)[0] if n.lower().endswith((".jpg", ".jpeg"))}
            unknown = on_drive - set(log["new_name"])
            if unknown:
                st.warning(f"{len(unknown)} photos in the Drive folder are not in the photo log the app is reading "
                           f"({PHOTO_LOG_FILE.parent.name}/{PHOTO_LOG_FILE.name}), so they can't be shown. Commit the "
                           "latest photo_log.csv to GitHub (to the same folder as app.py), then wait for the app to redeploy.")
        except Exception:  # noqa: BLE001 - Drive problems are reported when the photos load
            pass

    top = st.columns([5, 2, 2, 2])
    view = top[0].radio("View", ["One date, all aquaria", "One aquarium over time", "Group over time"], horizontal=True)
    show_notes = top[1].checkbox("Show observation notes", value=False, key="ph_notes")
    newest = top[2].checkbox("Newest first", key="ph_newest")
    if top[3].button("Reload photo list", use_container_width=True):
        drive_listing.clear()
        st.rerun()

    # Observation notes are only loaded when the box is ticked. Each note is placed under the photo of the same
    # aquarium taken closest to it in time (within 1 day); notes with no photo that close go in a list at the bottom.
    all_notes, techs = [], []   # all_notes: (aquarium, tech, date, text)
    if show_notes:
        try:
            obs = load_observations("1900-01-01", "2999-12-31")
            techs = sorted({t for t in obs["tech"] if t}, key=str.lower)
            for _, r in obs.iterrows():
                text = obs_summary(r)
                if text:
                    all_notes.append((r["aquarium_id"], r["tech"], r["obs_date"].normalize(), text))
        except Exception as e:
            st.caption(f"Observations could not be loaded ({e}).")

    # each person's notes get their own colour
    boxes, marks = [st.info, st.success, st.warning], ["🟦", "🟩", "🟨"]

    def show_note(tech, d, text, aq=None):
        body = "📝 " + (f"**{aq}** · " if aq else "") + (f"{tech} · " if tech else "") + f"{d:%b %d}: {text}"
        if tech:
            boxes[techs.index(tech) % 3](body)
        else:
            st.markdown("> " + body)

    if show_notes and all_notes:
        st.caption("Each observation note (📝) sits under the photo of that aquarium taken closest to it (within 1 day)."
                   + (" Colors: " + " · ".join(f"{marks[i % 3]} {t}" for i, t in enumerate(techs)) if techs else ""))
    elif show_notes:
        st.caption("No observation notes found.")

    def tag_rank(tags):  # within a day: "pre" first, then the systematic photos, then close-ups
        return 0 if "pre" in tags else 1 if "sys" in tags else 2

    def match_notes(sub):
        """sub is in display order. Returns ({photo name: [(tech, date, text)]}, [(aq, tech, date, text) with no photo within 1 day])."""
        by_name, loose = {}, []
        if not all_notes or sub.empty:
            return by_name, loose
        days = sub["date"].dt.normalize()
        lo, hi = days.min(), days.max()
        photos = {}
        for pos, (name, aq, dt) in enumerate(zip(sub["new_name"], sub["aquaria_id"], days)):
            photos.setdefault(aq, []).append((dt, pos, name))
        for aq, tech, nd, text in all_notes:
            if aq not in photos:
                continue
            cands = [(abs((dt - nd).days), dt, pos, name) for dt, pos, name in photos[aq] if abs((dt - nd).days) <= 1]
            if cands:  # nearest day wins; a tie goes to the earlier photo, then to the first one shown
                by_name.setdefault(min(cands)[3], []).append((tech, nd, text))
            elif lo <= nd <= hi:
                loose.append((aq, tech, nd, text))
        return by_name, loose

    def show(sub, key, mode, headers=False):
        """Photos as one continuous grid (4 per row). mode 'time' = by date then aquarium; 'aquarium' = by aquarium then date."""
        if sub.empty:
            st.info("No photos match these filters.")
            return
        aq_order = {a: i for i, a in enumerate(sorted(log["aquaria_id"].unique(), key=id_sort_key))}
        sub = sub.assign(_aq=sub["aquaria_id"].map(aq_order), _tag=sub["tags"].map(tag_rank))
        asc = not newest
        if mode == "aquarium":
            order, ascending = ["_aq", "date", "_tag", "new_name"], [True, asc, True, True]
        else:
            order, ascending = ["date", "_aq", "_tag", "new_name"], [asc, True, True, True]
        sub = sub.sort_values(order, ascending=ascending).reset_index(drop=True)
        notes_by, loose = match_notes(sub)

        pages = [sub.iloc[i:i + PHOTOS_PER_PAGE] for i in range(0, len(sub), PHOTOS_PER_PAGE)]
        pg = st.number_input("Page", 1, len(pages), 1, key=key) if len(pages) > 1 else 1
        st.caption(f"{len(sub)} photos" + (f" · page {pg} of {len(pages)}" if len(pages) > 1 else "")
                   + (" · newest first" if newest else " · oldest first"))
        page = pages[pg - 1]
        names = list(page["new_name"])
        try:
            imgs = get_images(names)
        except ImportError as e:
            st.error(f"A package the Photos page needs could not be imported: {e}")
            photo_import_diagnostics()
            return
        except Exception as e:
            st.error(f"Could not load photos from Google Drive: {e}")
            return
        if DRIVE_FOLDER_ID and names and not any(n_ in imgs for n_ in names):
            files, subfolders = drive_listing(DRIVE_FOLDER_ID)
            if subfolders:
                st.warning("None of these photos are directly inside the Drive folder set in DRIVE_PHOTO_FOLDER_ID. "
                           f"That folder holds {len(files)} files and these subfolders: {', '.join(subfolders[:10])}. "
                           "Set DRIVE_PHOTO_FOLDER_ID to the ID of the subfolder that contains the renamed photos "
                           "(e.g. renamed_small): open it in Drive and copy the text after /folders/ in the address bar.")
            else:
                st.warning(f"None of these photos were found in the Drive folder ({len(files)} files there). "
                           "Check the folder ID and that the renamed photos have finished syncing to Drive.")
            return

        def draw(chunk):
            for i0 in range(0, len(chunk), 4):  # a fresh row of columns each time, so photos read left-to-right
                cols = st.columns(4)
                for c, (_, r) in zip(cols, chunk.iloc[i0:i0 + 4].iterrows()):
                    with c:
                        if r["new_name"] in imgs:
                            caption = (f"{r['aquaria_id']} · {r['treatment']} · {r['material']} {r['replicate']} · "
                                       f"{r['date']:%Y-%m-%d} · {' + '.join(r['tags'])}")
                            try:
                                st.image(imgs[r["new_name"]], use_container_width=True, caption=caption)
                            except TypeError:  # older Streamlit (e.g. 1.38) names this option differently
                                st.image(imgs[r["new_name"]], use_column_width=True, caption=caption)
                        else:
                            st.warning(f"Not found: {r['new_name']}")
                        for tech_, d_, text_ in notes_by.get(r["new_name"], []):
                            show_note(tech_, d_, text_)

        if headers:  # one slim heading per aquarium, then its photos
            for _, g in page.groupby("aquaria_id", sort=False):
                first = g.iloc[0]
                st.markdown(f"**{first['aquaria_id']} · {first['treatment']} · {first['material']} {first['replicate']}**")
                draw(g)
        else:
            draw(page)

        if loose:
            with st.expander(f"📝 {len(loose)} observation note{'s' if len(loose) != 1 else ''} with no photo within 1 day"):
                for aq_, tech_, d_, text_ in sorted(loose, key=lambda x: (x[2], id_sort_key(x[0]))):
                    show_note(tech_, d_, text_, aq=aq_)

    st.caption("Photo tags: " + " · ".join(f"**{k}** = {v}" for k, v in PHOTO_TAG_HELP.items()) +
               ". A photo can have more than one tag (e.g. film + plastic).")
    types = sorted({t for ts in log["tags"] for t in ts})

    def tag_label(t):
        return f"{t} – {PHOTO_TAG_HELP[t]}" if t in PHOTO_TAG_HELP else t

    def with_tags(df_, chosen):  # keep a photo if ANY of its tags was selected; nothing selected = all
        if not chosen:
            return df_
        return df_[df_["tags"].map(lambda ts: any(t in chosen for t in ts))]

    if view == "One date, all aquaria":
        d = st.selectbox("Date", sorted(log["date"].dt.date.unique(), reverse=True))
        sub = log[log["date"].dt.date == d]
        t = st.multiselect("Photo tags (empty = all)", types, format_func=tag_label, key="ph_t1")
        tr = st.multiselect("Treatment", sorted(sub["treatment"].unique()), key="ph_tr1")
        sub = with_tags(sub, t)
        if tr:
            sub = sub[sub["treatment"].isin(tr)]
        show(sub, "ph_p1", "aquarium")
    elif view == "One aquarium over time":
        a = st.selectbox("Aquarium (click and type to search by ID, experiment, treatment, contents, replicate...)",
                         sorted(log["aquaria_id"].unique(), key=id_sort_key), format_func=aq_full_label)
        sub = log[log["aquaria_id"] == a]
        st.write(f"**{a}** · {exp_of(a)} · {treat_of(a)} · {mat_of(a)} {rep_of(a)}")
        t = st.multiselect("Photo tags (empty = all)", types, format_func=tag_label, key="ph_t2")
        show(with_tags(sub, t), "ph_p2", "time")
    else:
        c1, c2, c3, c4 = st.columns(4)
        ex = c1.multiselect("Experiment", sorted(log["experiment"].unique()), key="ph_ex3")
        base = log[log["experiment"].isin(ex)] if ex else log
        tr = c2.multiselect("Treatment", sorted(base["treatment"].unique()), key="ph_tr3")
        ct = c3.multiselect("Contents", sorted(base["material"].unique()), key="ph_ct3")
        rp = c4.multiselect("Replicate", sorted(r for r in base["replicate"].unique() if r), key="ph_rp3")
        t = st.multiselect("Photo tags (empty = all)", types, format_func=tag_label, key="ph_t3")
        sub = with_tags(base, t)
        if tr:
            sub = sub[sub["treatment"].isin(tr)]
        if ct:
            sub = sub[sub["material"].isin(ct)]
        if rp:
            sub = sub[sub["replicate"].isin(rp)]
        by = st.radio("Order photos by", ["Date (compare tanks at the same time)", "Aquarium (each tank's own timeline)"],
                      horizontal=True, key="ph_by3b")
        if by.startswith("Date"):
            show(sub, "ph_p3", "time")
        else:
            show(sub, "ph_p3", "aquarium", headers=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
{"Dashboard": dashboard_tab, "Enter data": entry_tab, "Manual data": manual_tab, "Samples": samples_tab,
 "Observations": observations_tab, "Photos": photos_tab, "Sensor exclusions": exclusions_tab}[page]()
