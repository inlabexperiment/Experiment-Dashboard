"""
Aquarium monitoring dashboard (Streamlit + Supabase)

Pages (sidebar): Dashboard | Enter data | Manual data | Samples | Observations | Photos | Sensor exclusions

Needs, next to this file (in the repo's dashboard/ folder):
    metadata.csv           columns: Aquaria ID, Device Treatment, Contents, Replicate (Replicate is used by the Sample inventory page);
                           optional: Total ID, Experiment (without an Experiment column it is worked out from the device number)
    sample_analytes.csv    analytes that can be collected, per experiment (Sample inventory page)
    sample_presets.csv     the "what was sampled" choices (Sample inventory page)
    storage_locations.csv  the storage location dropdown (Sample inventory page)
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
EXTRA_WATER_PARAM = "Extra water removed (mL)"     # spills, or water deliberately taken for processing (not a sample)
SWATCH_LOST_PARAM = "Swatches lost (count)"        # swatches dropped / lost by accident (not a sample)
SWATCH_DISCARD_PARAM = "Swatches discarded (count)"  # swatches thrown away on purpose, e.g. extra wood to match the other aquaria
# Mixed aquaria hold several swatch types, so lost swatches are entered per type there (single-type aquaria can just use
# "Swatches lost (count)").
SWATCH_TYPES = ["CA", "PP", "PS"]
SWATCH_LOST_BY_TYPE = {t: f"Swatches lost: {t} (count)" for t in SWATCH_TYPES}
SEDIMENT_EXTRA_PARAM = "Extra sediment removed (mL)"   # sediment taken out that is not a logged sample
# Sediment amount: how much sediment there was when sediment was taken out. Chosen from a menu on Enter data and stored as a
# number (1 / 2 / 3) in the same `measurements` table. "Low" overrides the estimated sediment left on the Current balances page.
SEDIMENT_AMOUNT_PARAM = "Sediment amount (1 low, 2 normal, 3 high)"
SEDIMENT_LEVELS = {1: "Low / almost none", 2: "Normal", 3: "High / more than expected"}
SEDIMENT_LEVEL_OF = {label: num for num, label in SEDIMENT_LEVELS.items()}
# Saved by the "Probe water was returned" checkbox on Enter data: 1 = returned, 0 = not returned, per aquarium and timepoint.
PROBE_RETURNED_PARAM = "Probe water returned (1 yes, 0 no)"
RECORD_ONLY_PARAMS = ([PROBE_RETURNED_PARAM, REPLENISH_PARAM, EXTRA_WATER_PARAM, SWATCH_LOST_PARAM, SWATCH_DISCARD_PARAM]
                      + list(SWATCH_LOST_BY_TYPE.values()) + [SEDIMENT_EXTRA_PARAM, SEDIMENT_AMOUNT_PARAM])

# Enter data / Manual data have two views of the same table: probe measurements, or swatch / sediment / water info.
# Water added / removed appears in both. Everything is still stored together in `measurements` (no database change).
ENTRY_MODES = ["Probe measurements (and water in/out)", "Swatch / sediment / water info (swatches, sediment, water in/out)"]
WATER_IO_PARAMS = [REPLENISH_PARAM, EXTRA_WATER_PARAM]
INVENTORY_ONLY_PARAMS = ([SWATCH_LOST_PARAM, SWATCH_DISCARD_PARAM] + list(SWATCH_LOST_BY_TYPE.values())
                         + [SEDIMENT_EXTRA_PARAM, SEDIMENT_AMOUNT_PARAM])
INVENTORY_MODE_PARAMS = WATER_IO_PARAMS + INVENTORY_ONLY_PARAMS
ENTRY_PARAMS = ([p for p in MANUAL_PARAMS if p not in HIDDEN_ENTRY]
                + [p for p in WATER_IO_PARAMS if p not in MANUAL_PARAMS and p not in HIDDEN_ENTRY])   # probe view
INVENTORY_ENTRY_PARAMS = [p for p in INVENTORY_MODE_PARAMS if p not in HIDDEN_ENTRY]                   # swatch / sediment / water view
# Normally there is one measurement per aquarium per date; a second same-day one can be added on Enter data.
# The first (or only) one keeps the plain parameter name; the second is stored with NIGHT_TAG added to the name
# (the tag is just an internal marker, it says nothing about the time of day).
FIRST_ROUND = "1st"
SECOND_ROUND = "2nd"
NIGHT_TAG = " [night]"

# Short column headers for the data-entry table (the grid can't wrap long headers). The full name is
# shown when you hover the header, and the stored parameter names are unchanged. Edit freely.
ENTRY_LABELS = {
    "CO2 (ppm)": "CO2 ppm", "DO (mg/L)": "DO mg/L", "SpC (field sensor, uS/cm)": "SpC field",
    "SpC (pocket pro, uS/cm)": "SpC pocket", "Salinity (ppt)": "Sal ppt", "TDS (ppm)": "TDS ppm",
    "Temperature (C)": "Temp C", "pH": "pH", "Turbidity (NTU)": "Turbidity NTU",
    REPLENISH_PARAM: "Water added mL", EXTRA_WATER_PARAM: "Extra out mL", SWATCH_LOST_PARAM: "Swatches lost", SWATCH_DISCARD_PARAM: "Discarded",
    **{p: f"Lost {t}" for t, p in SWATCH_LOST_BY_TYPE.items()},
    SEDIMENT_EXTRA_PARAM: "Sed. out mL", SEDIMENT_AMOUNT_PARAM: "Sediment amount",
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
SENSORS.update({"pressure": "Air pressure", "light": "Room light"})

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
WEEKEND_FILL = "rgba(255, 165, 0, 0.16)"   # amber band for Saturday + Sunday (lights-off shading is grey, so they stay distinct)
WEEKEND_EDGE = "rgba(225, 120, 0, 0.75)"   # dotted line at the start (Sat 00:00) and end (Mon 00:00) of each weekend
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


if "role" not in st.session_state:
    st.session_state["role"] = "viewer"   # everyone can view; editing needs the editor password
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
    keep = need + [c for c in ("Replicate", "Total ID", "Experiment", "Simple Contents") if c in df.columns]
    df = df[keep].fillna("Unknown").apply(lambda s: s.str.strip())
    df["Aquaria ID"] = df["Aquaria ID"].str.upper()
    return {r["Aquaria ID"]: {"treatment": r["Device Treatment"], "material": r["Contents"],
                              "replicate": r.get("Replicate", ""), "total_id": r.get("Total ID", ""),
                              "experiment": r.get("Experiment", ""), "simple": r.get("Simple Contents", "")}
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


def simple_of(aq):
    """Short contents name from the optional 'Simple Contents' column of metadata.csv (e.g. 'PS' for 'PS Bead'); falls back
    to Contents. Used so that presets listing either the short or the long name pick up the right aquaria."""
    v = META.get(aq, {}).get("simple", "")
    return v if v and v != "Unknown" else mat_of(aq)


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


@st.cache_data(ttl=300, show_spinner=False)
def load_general(start_iso, end_iso, bucket):
    """Light (0 = off, 1 = on; mean per bin) and pressure (psi; median per bin) from the continuous table.
    Needs the get_general_binned function in Supabase."""
    rows = rpc("get_general_binned", {"p_start": start_iso, "p_end": end_iso, "p_bucket_seconds": int(bucket)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(DISPLAY_TZ).dt.tz_localize(None)
    for c in ("light", "pressure"):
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


MANUAL_COLS = ["id", "sample_date", "sample_time", "aquarium_id", "parameter", "value", "notes", "when", "timepoint"]


@st.cache_data(ttl=300, show_spinner=False)
def load_manual(start_d, end_d, parameter=None, include_repl=False):
    q = [("select", "id,sample_date,sample_time,aquarium_id,parameter,value,notes"),
         ("sample_date", f"gte.{start_d}"), ("sample_date", f"lte.{end_d}"),
         ("order", "sample_date.asc,aquarium_id.asc,parameter.asc")]
    if parameter:
        q.append(("parameter", f'in.("{parameter}","{parameter}{NIGHT_TAG}")'))
    df = pd.DataFrame(select_all("measurements", q))
    if df.empty:
        return pd.DataFrame(columns=MANUAL_COLS)
    df["aquarium_id"] = df["aquarium_id"].astype(str).str.strip().str.upper()
    if not include_repl:  # replenishment water is recorded with the manual data but never goes on a plot
        df = df[df["aquarium_id"] != REPL_ID]
        if df.empty:
            return pd.DataFrame(columns=MANUAL_COLS)
    night = df["parameter"].str.endswith(NIGHT_TAG)
    df["timepoint"] = np.where(night, SECOND_ROUND, FIRST_ROUND)
    df["parameter"] = df["parameter"].str.removesuffix(NIGHT_TAG)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["sample_date"] = pd.to_datetime(df["sample_date"])
    # when it was measured (if no time was written down: noon for the first round, 17:00 for the second)
    default_time = pd.Series(np.where(df["timepoint"] == SECOND_ROUND, "17:00:00", "12:00:00"), index=df.index)
    df["when"] = df["sample_date"] + pd.to_timedelta(df["sample_time"].fillna(default_time))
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


def weekend_intervals(x0, x1):
    """Each Saturday + Sunday block between x0 and x1 (naive local time) as (start, end, starts_here, ends_here), clipped to the
    range. starts_here / ends_here say whether the real Sat 00:00 / Mon 00:00 edge lies inside the range (so a line is drawn)."""
    out = []
    start, end = pd.Timestamp(x0), pd.Timestamp(x1)
    first = start.normalize()
    day = first
    while day < end:
        wd = day.weekday()   # Monday = 0 ... Saturday = 5, Sunday = 6
        if wd == 5 or (wd == 6 and day == first):   # a range that begins on a Sunday still shows that Sunday
            a, b = day, day + pd.Timedelta(days=2 if wd == 5 else 1)
            ca, cb = max(a, start), min(b, end)
            if ca < cb:
                out.append((ca, cb, wd == 5 and a >= start, b <= end))
        day += pd.Timedelta(days=1)
    return out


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


# ============================================================================
# DASHBOARD OVERLAYS: actual setpoints + alert limits on the continuous plots
# Paste this whole block into app.py, directly BELOW the setpoint_steps() function
# (just above lights_off_intervals). Then make the 4 edits listed in the guide.
# It mirrors the checker's logic (alert-check/index.ts), so the lines you see are
# the limits the checker really uses.
# ============================================================================
@st.cache_data(ttl=120, show_spinner=False)
def load_alert_overlay():
    """(alert groups, setpoint changes, settling hours); empty lists if the alert tables are not set up yet."""
    try:
        rules = [r for r in select_all("alert_rules_current", {"select": "*"}) if r.get("active", True)]
        actions = select_all("setpoint_actions", {"select": "*", "order": "start_ts.asc"})
        cfg = select_all("alert_settings", {"select": "settle_hours"})
        return rules, actions, (float(cfg[0]["settle_hours"]) if cfg else 12.0)
    except Exception:
        return [], [], 12.0


def _build_scheds(actions):
    """{'Ambient': [change, ...], 'Elevated': [...]} with times as epoch seconds, oldest change first."""
    out = {}
    for a in sorted(actions, key=lambda r: pd.Timestamp(r["start_ts"])):
        lst = out.setdefault(a["setpoint_key"], [])
        to = float(a["to_value"])
        known = a.get("from_value") is not None or bool(lst)
        frm = float(a["from_value"]) if a.get("from_value") is not None else (lst[-1]["to"] if lst else to)
        lst.append({"start": pd.Timestamp(a["start_ts"]).timestamp(), "from": frm, "to": to, "from_known": known,
                    "steps": max(1, int(a.get("steps") or 1)), "step_s": float(a.get("step_hours") or 24) * 3600.0})
    return out


def _step_index(cur, t):
    e = t - cur["start"]
    return e, min(cur["steps"], int(e // cur["step_s"]) + 1)


def _setpoint_at(lst, t):
    """The nominal setpoint (the value the latest step has reached) at epoch time t; None if unknown."""
    if not lst:
        return None
    cur = lst[0]
    for s in lst:
        if s["start"] <= t:
            cur = s
    e, k = _step_index(cur, t)
    if e < 0:
        return cur["from"] if cur["from_known"] else None
    return cur["from"] + (cur["to"] - cur["from"]) * k / cur["steps"]


def _band_at(lst, t, settle_s):
    """(low, high) of the range the water is allowed to be in at time t, before the +/- offsets are applied:
    during a change, from the previous step to the current step; narrows to the target after the settling time."""
    if not lst:
        return None
    cur = lst[0]
    for s in lst:
        if s["start"] <= t:
            cur = s
    e, k = _step_index(cur, t)
    if e < 0:
        return (cur["from"], cur["from"])
    val = lambda i: cur["from"] + (cur["to"] - cur["from"]) * i / cur["steps"]
    if k >= cur["steps"] and e >= (cur["steps"] - 1) * cur["step_s"] + settle_s:
        return (cur["to"], cur["to"])
    a, b = val(k - 1), val(k)
    return (min(a, b), max(a, b))


def _breakpoints(lst, settle_s, t0, t1):
    pts = {t0}
    for s in lst or []:
        times = [s["start"] + i * s["step_s"] for i in range(s["steps"])]
        times.append(s["start"] + (s["steps"] - 1) * s["step_s"] + settle_s)
        pts.update(t for t in times if t0 < t < t1)
    return sorted(pts)


def _step_xy(times, f, t1):
    """Step-line points (epoch seconds) of f over [times[0], t1]; None values break the line."""
    xs, ys = [], []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else t1
        v = f(t)
        if v is None:
            if xs and xs[-1] is not None:
                xs.append(None)
                ys.append(None)
            continue
        xs += [t, nxt]
        ys += [v, v]
    return xs, ys


def _t_local(t):
    return None if t is None else pd.Timestamp(t, unit="s", tz="UTC").tz_convert(DISPLAY_TZ).tz_localize(None)


def actual_setpoint_xy(lst, settle_s, t0, t1):
    if not lst:
        return [], []
    xs, ys = _step_xy(_breakpoints(lst, settle_s, t0, t1), lambda t: _setpoint_at(lst, t), t1)
    return [_t_local(x) for x in xs], ys


def limit_series(rule, scheds, settle_s, t0, t1):
    """{'warn': (xs, ys), 'crit': (xs, ys)}; the low and high limit of each kind share one trace (a gap between them)."""
    setpoint_mode = rule.get("mode") == "setpoint"
    lst = scheds.get(rule.get("setpoint_key")) if setpoint_mode else None
    times = _breakpoints(lst, settle_s, t0, t1) if lst else [t0]
    out = {}
    for sev, fields in (("warn", ("warn_low", "warn_high")), ("crit", ("crit_low", "crit_high"))):
        xs, ys = [], []
        for side, fld in enumerate(fields):
            if rule.get(fld) is None:
                continue
            off = float(rule[fld])

            def f(t, off=off, side=side):
                if not setpoint_mode:
                    return off
                b = _band_at(lst, t, settle_s)
                return None if b is None else b[side] + off
            sx, sy = _step_xy(times, f, t1)
            if xs and sx:
                xs.append(None)
                ys.append(None)
            xs += sx
            ys += sy
        out[sev] = ([_t_local(x) for x in xs], ys)
    return out


def warn_band_rects(rule, scheds, settle_s, t0, t1):
    """Rectangles (x0, x1, low, high) in epoch seconds / data units that shade the range INSIDE both warning limits.
    Returns [] unless both warning limits are set (a one-sided limit is drawn as a line instead)."""
    if rule.get("warn_low") is None or rule.get("warn_high") is None:
        return []
    off_lo, off_hi = float(rule["warn_low"]), float(rule["warn_high"])
    if rule.get("mode") != "setpoint":
        return [(t0, t1, off_lo, off_hi)]
    lst = scheds.get(rule.get("setpoint_key"))
    if not lst:
        return []
    times = _breakpoints(lst, settle_s, t0, t1) + [t1]
    out = []
    for a, b in zip(times[:-1], times[1:]):
        band = _band_at(lst, a, settle_s)
        if band is None:
            continue
        lo, hi = band[0] + off_lo, band[1] + off_hi
        if out and out[-1][1] == a and abs(out[-1][2] - lo) < 1e-9 and abs(out[-1][3] - hi) < 1e-9:
            out[-1] = (out[-1][0], b, lo, hi)      # merge neighbours with identical limits
        else:
            out.append((a, b, lo, hi))
    return out


def _rgba(color, alpha):
    c = str(color).strip()
    if c.startswith("#") and len(c) in (4, 7):
        if len(c) == 4:
            c = "#" + "".join(ch * 2 for ch in c[1:])
        return f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},{alpha})"
    return f"rgba(136,136,136,{alpha})"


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


def shading_shapes(fig, x_range, show_lights, show_weekends):
    """Background shapes for the planned lights-off periods and/or weekends (drawn behind everything), plus a dummy
    legend entry for each. Returns the list of shapes for fig.update_layout(shapes=...)."""
    shapes = []
    if show_lights:
        shapes = [dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                       fillcolor="rgba(128,128,128,0.18)", line_width=0, layer="below")
                  for a, b in lights_off_intervals(x_range[0], x_range[1])]
        if shapes:  # a dummy point so "Lights off (plan)" shows up in the legend
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Lights off (plan)", hoverinfo="skip",
                                     marker=dict(symbol="square", size=12, color="rgba(128,128,128,0.35)")))
    if show_weekends:  # amber band + dotted edges (overlays the grey lights-off shading without hiding it)
        weekends = weekend_intervals(x_range[0], x_range[1])
        for a, b, starts_here, ends_here in weekends:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                               fillcolor=WEEKEND_FILL, line_width=0, layer="below"))
            for edge, draw in ((a, starts_here), (b, ends_here)):
                if draw:
                    shapes.append(dict(type="line", xref="x", yref="paper", x0=edge, x1=edge, y0=0, y1=1,
                                       line=dict(color=WEEKEND_EDGE, width=1, dash="dot"), layer="below"))
        if weekends:  # legend entry
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Weekend (Sat-Sun)", hoverinfo="skip",
                                     marker=dict(symbol="square", size=12, color="rgba(255, 165, 0, 0.45)")))
    return shapes


def build_figure(df, prefix, devices, x_range, gap, ytitle, title, overlay_param, manual_df, avg_mode,
                 manual_only=False, connect=False, show_setpoints=False, show_lights=False, show_weekends=False,
                 show_plan=False, show_limits=False, sp_actions=None, limit_rules=None, settle_h=12.0):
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
            agg = sub.groupby(["treatment", "material", "timepoint", "day"], as_index=False).agg(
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

    # --- optional setpoints actually in force (entered on the Alerts page): dashed step line per treatment ---
    if (show_setpoints and prefix == "temp" and sp_actions) or (show_limits and limit_rules):
        t_lo, t_hi = local_to_utc(x_range[0]).timestamp(), local_to_utc(x_range[1]).timestamp()
    if show_setpoints and prefix == "temp" and sp_actions:
        scheds = _build_scheds(sp_actions)
        for treat in dict.fromkeys(treat_of(f"{d}C") for d in sensor_devs):
            xs, ys = actual_setpoint_xy(scheds.get("Ambient" if treat == "Ambient" else "Elevated"), settle_h * 3600, t_lo, t_hi)
            if any(y is not None for y in ys):
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="lines", connectgaps=False, legendgroup=treat, name=f"{treat} - setpoint",
                    line=dict(color=palette.get(treat, FALLBACK_COLOR), width=1.8, dash="dash"),
                    hovertemplate=f"<b>{treat} setpoint</b><br>%{{x|%b %d %H:%M}}: %{{y:g}} C<extra></extra>"))

    # --- optional original monthly plan (SETPOINT_PLAN in app.py), faint dotted for comparison ---
    if show_plan and prefix == "temp":
        for treat in dict.fromkeys(treat_of(f"{d}C") for d in sensor_devs):
            xs, ys = setpoint_steps(x_range[0], x_range[1], "Ambient" if treat == "Ambient" else "elevated")
            if any(y is not None for y in ys):
                fig.add_trace(go.Scatter(
                    x=xs, y=ys, mode="lines", connectgaps=False, legendgroup=treat, opacity=0.55,
                    name=f"{treat} - original plan",
                    line=dict(color=palette.get(treat, FALLBACK_COLOR), width=1.2, dash="dot"),
                    hovertemplate=f"<b>{treat} plan</b><br>%{{x|%b %d}}: %{{y:g}} C<extra></extra>"))

    # --- optional alert limits. Every sensor group on the plot gets its OWN line style (dotted, dash-dotted, ...), used for both
    #     its warning limits (line in the treatment colour) and its critical limits (red), so overlapping groups can be told apart.
    #     The faint shading marks the range inside the warning limits. ---
    band_shapes = []
    if show_limits and limit_rules:
        scheds = _build_scheds(sp_actions or [])
        group_dashes = ["dot", "dashdot", "longdash", "longdashdot"]
        gi = 0
        for rule in limit_rules:
            devs_in = [d for d in sensor_devs if f"{prefix}_{d}c" in (rule.get("sensors") or [])]
            if not devs_in:
                continue
            treats = list(dict.fromkeys(treat_of(f"{d}C") for d in devs_in))
            short = re.sub(r"\s*\(.*?\)", "", rule["group_name"]).strip()
            color, label = (palette.get(treats[0], FALLBACK_COLOR), treats[0]) if len(treats) == 1 else ("#888888", short)
            dash = group_dashes[gi % len(group_dashes)]
            gi += 1
            series = limit_series(rule, scheds, settle_h * 3600, t_lo, t_hi)
            band_shapes += [dict(type="rect", xref="x", yref="y", x0=_t_local(ra), x1=_t_local(rb), y0=lo, y1=hi,
                                 fillcolor=_rgba(color, 0.10), line=dict(width=0), layer="below")
                            for ra, rb, lo, hi in warn_band_rects(rule, scheds, settle_h * 3600, t_lo, t_hi)]
            for sev, nm, line_color, width in (("warn", "Warning limits", color, 1.5), ("crit", "Critical limits", "#D62728", 1.7)):
                xs, ys = series[sev]
                if any(y is not None for y in ys):
                    fig.add_trace(go.Scatter(
                        x=xs, y=ys, mode="lines", connectgaps=False, name=f"{nm} - {label}",
                        line=dict(color=line_color, width=width, dash=dash),
                        hovertemplate=f"<b>{nm} - {label}</b><br>%{{x|%b %d %H:%M}}: %{{y:.1f}}<extra></extra>"))

    # --- optional grey background for the planned lights-off periods (drawn behind everything) ---
    shapes = []
    if show_lights:
        shapes = [dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                       fillcolor="rgba(128,128,128,0.18)", line_width=0, layer="below")
                  for a, b in lights_off_intervals(x_range[0], x_range[1])]
        if shapes:  # a dummy point so "Lights off (plan)" shows up in the legend
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Lights off (plan)", hoverinfo="skip",
                                     marker=dict(symbol="square", size=12, color="rgba(128,128,128,0.35)")))

    # --- optional weekend marking: amber band + dotted edges (overlays the grey lights-off shading without hiding it) ---
    if show_weekends:
        weekends = weekend_intervals(x_range[0], x_range[1])
        for a, b, starts_here, ends_here in weekends:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=a, x1=b, y0=0, y1=1,
                               fillcolor=WEEKEND_FILL, line_width=0, layer="below"))
            for edge, draw in ((a, starts_here), (b, ends_here)):
                if draw:
                    shapes.append(dict(type="line", xref="x", yref="paper", x0=edge, x1=edge, y0=0, y1=1,
                                       line=dict(color=WEEKEND_EDGE, width=1, dash="dot"), layer="below"))
        if weekends:  # legend entry
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Weekend (Sat-Sun)", hoverinfo="skip",
                                     marker=dict(symbol="square", size=12, color="rgba(255, 165, 0, 0.45)")))

    layout = dict(
        title=dict(text=title, font=dict(size=16)),
        height=460, margin=dict(l=10, r=10, t=40, b=10), hovermode="closest",
        yaxis=dict(title=ytitle), xaxis=dict(range=x_range),
        legend=dict(orientation="h", y=-0.15, groupclick="toggleitem"), shapes=shapes + band_shapes,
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

if IS_EDITOR:
    st.sidebar.caption("Signed in as editor")
    if st.sidebar.button("Log out", use_container_width=True):
        st.session_state.clear()
        st.rerun()
else:
    with st.sidebar.expander("Editor login"):
        if not EDITOR_PASSWORD:
            st.caption("Editing is off: no EDITOR_PASSWORD is set in the app's Secrets.")
        else:
            _pw = st.text_input("Editor password", type="password", key="editor_pw")
            if _pw:
                if _matches(_pw, EDITOR_PASSWORD):
                    st.session_state["role"] = "editor"
                    st.rerun()
                else:
                    st.error("Incorrect password")
PAGES = ["Dashboard"] + (["Enter data"] if IS_EDITOR else []) + ["Manual data", "Sample inventory", "Current balances", "Observations", "Photos"] + (["Sensor exclusions", "Alerts"] if IS_EDITOR else [])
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

res_name, tmin, tmax, cmin, cmax = "Auto", 0.0, 70.0, 0.0, 5000.0
if page == "Dashboard":
    res_name = st.sidebar.selectbox("Time resolution", list(RESOLUTIONS), help=(
        "Each plotted point is the median of the readings in that time window. "
        "Auto keeps plots fast; choose Raw to see individual readings."))
    with st.sidebar.expander("Data cleaning limits"):
        st.caption("Readings outside these limits are treated as missing (NA).")
        tmin = st.number_input("Temperature min (C)", value=0.0)
        tmax = st.number_input("Temperature max (C)", value=70.0)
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
    # Optional extras (all off by default).
    o1, o2, o3 = st.columns(3)
    show_sp = o1.checkbox("Show setpoints", key="show_sp",
                          help="Dashed lines on the temperature plots: the setpoints actually in force, as entered on the "
                               "Alerts page, including each daily step of a change.")
    show_limits = o2.checkbox("Show alert limits", key="show_limits",
                              help="Each sensor group gets its own line style (dotted, dash-dotted, ...). Coloured lines = warning limits "
                                   "(devices' colour), red lines = critical limits; faint shading = inside the warning limits. "
                                   "Set on the Alerts page.")
    show_weekends = o3.checkbox("Mark weekends", key="show_weekends",
                                help="Orange band with dotted edges on the sensor plots for every Saturday and Sunday "
                                     "(display time). Can be combined with the lights-off shading.")
    p1, p2, _p3 = st.columns(3)
    show_lights = p1.checkbox("Shade lights-off periods", key="show_lights",
                              help="Grey background on the sensor plots when the lights are planned to be off.")
    show_plan = p2.checkbox("Show original monthly plan", key="show_plan",
                            help="Faint dotted lines: the monthly plan in SETPOINT_PLAN (app.py), for comparison with the "
                                 "setpoints actually used.")
    lights_ok = (end_d - start_d).days <= SHADE_MAX_DAYS
    # Footnote needed if the original plan is shown and the date range touches a month where Ambient is the chillers' limit.
    limit_note = show_plan and start_d <= end_d and any(
        str(m) in CHILLER_LIMIT_MONTHS for m in pd.period_range(start_d, end_d, freq="M"))
    alert_rules, sp_actions, settle_h = load_alert_overlay() if (show_sp or show_limits) else ([], [], 12.0)
    if show_lights and not lights_ok:
        st.caption(f"Lights shading is only drawn for date ranges of {SHADE_MAX_DAYS} days or less.")
    if show_lights or show_plan:
        st.caption(f"Plan values cover {min(SETPOINT_PLAN)} to {max(SETPOINT_PLAN)} (SETPOINT_PLAN in app.py); "
                   "nothing is drawn for dates outside that.")
    if show_sp and not sp_actions:
        st.caption("No setpoint changes have been entered on the Alerts page yet, so no setpoint lines can be drawn.")
    if show_limits:
        st.caption("Alert limits: each sensor group has its own line style (see the legend), with a coloured line for its "
                   "warning limits and a red line of the same style for its critical limits; faint shading = inside the "
                   "warning limits. They use today's limits (Alerts page) on every date, so you can see what they WOULD have "
                   "flagged. Temperature limits follow the setpoint changes entered on the Setpoints tab, including past ones.")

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
                show_setpoints=show_sp, show_lights=show_lights and lights_ok,
                show_weekends=show_weekends, show_plan=show_plan, show_limits=show_limits,
                sp_actions=sp_actions, limit_rules=alert_rules, settle_h=settle_h)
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
                key = ["sample_date", "aquarium_id", "timepoint"]
                n_inst = raw.groupby(key)["parameter"].nunique()
                both_dates = sorted({d.strftime("%Y-%m-%d") for d, *_ in n_inst[n_inst > 1].index})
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
               "replicate aquaria (same treatment + contents) for each measurement that day, error bars = SD.")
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


def general_section():
    """Sensors that are not specific to an experiment: air pressure and the room light."""
    st.markdown("## General")
    if start_d > end_d:
        return
    s_utc = local_to_utc(datetime.combine(start_d, time(0, 0)))
    e_utc = local_to_utc(datetime.combine(end_d + timedelta(days=1), time(0, 0)))
    span = (e_utc - s_utc).total_seconds()
    bucket = RESOLUTIONS[res_name] or auto_bucket(span)
    if span / bucket > 20000:
        bucket = auto_bucket(span, 20000)
    try:
        df = load_general(s_utc.isoformat(), e_utc.isoformat(), bucket)
    except Exception as e:
        hint = (" The database function get_general_binned has not been created yet (run the SQL for it in Supabase)."
                if any(k in str(e) for k in ("PGRST202", "404", "get_general_binned")) else "")
        st.error(f"Could not load light and pressure data: {e}.{hint}")
        return
    if df.empty or df[["light", "pressure"]].notna().sum().sum() == 0:
        st.info("No light or pressure data in this date range (the sensors started logging on 21 Dec 2026).")
        return
    x_range = [s_utc.tz_convert(DISPLAY_TZ).tz_localize(None), e_utc.tz_convert(DISPLAY_TZ).tz_localize(None)]
    gap = pd.Timedelta(seconds=max(15 * 60, 5 * bucket))
    indexed = df.set_index("ts")
    fig = go.Figure()
    lt = with_gaps(indexed["light"], gap)
    fig.add_trace(go.Scatter(
        x=lt.index, y=lt.values, mode="lines", name="Light (0 = off, 1 = on)", yaxis="y2", connectgaps=False,
        line=dict(color="rgba(212,160,23,0.9)", width=1.5, shape="hv"), fill="tozeroy", fillcolor="rgba(240,200,60,0.25)",
        hovertemplate="Light: %{y:.2f}<extra></extra>"))
    pr = with_gaps(indexed["pressure"], gap)
    fig.add_trace(go.Scatter(
        x=pr.index, y=pr.values, mode="lines", name="Pressure (psi)", connectgaps=False,
        line=dict(color="#1f5fa8", width=2), hovertemplate="Pressure: %{y:.1f} psi<extra></extra>"))
    shapes = shading_shapes(fig, x_range, bool(st.session_state.get("show_lights")) and (end_d - start_d).days <= SHADE_MAX_DAYS,
                            bool(st.session_state.get("show_weekends")))
    fig.update_layout(
        title=dict(text="Air pressure and light", font=dict(size=16)),
        height=380, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
        xaxis=dict(range=x_range),
        yaxis=dict(title="Pressure (psi)", rangemode="tozero"),
        yaxis2=dict(title="Light (0 = off, 1 = on)", overlaying="y", side="right", range=[0, 1.05], showgrid=False),
        legend=dict(orientation="h", y=-0.15), shapes=shapes)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{bucket_label(bucket)} bins: pressure is the median reading; light is the average, i.e. the fraction "
               "of the time the lights were on. Grey/amber shading follows the checkboxes above the experiment plots.")


def dashboard_tab():
    try:
        sync_light_schedule(tuple((m, v[0], v[1]) for m, v in SETPOINT_PLAN.items()))
    except Exception as e:
        if IS_EDITOR:
            st.warning(f"The light schedule could not be copied to the alert system: {e}")
    alert_pause_banner()
    continuous_section()
    general_section()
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


def quick_fill_volume(df, cols, pick, vol, keep_existing, col=REPLENISH_PARAM):
    """Put `vol` in column `col` (a record-only column such as replenishment volume) for every row whose aquarium contains one of the `pick` contents
    (from metadata.csv). Rows that already have a volume are left alone if keep_existing. Also refreshes the
    read-only Contents / Treatment columns, so rows added by hand get them too. Returns (new table, rows filled)."""
    cur = df.copy()
    ids = list(cur["aquarium_id"])
    cur["Contents"] = [mat_of(a) if isinstance(a, str) else None for a in ids]
    cur["Treatment"] = [treat_of(a) if isinstance(a, str) else None for a in ids]
    mask = pd.Series([isinstance(a, str) and a != REPL_ID and mat_of(a) in pick for a in ids], index=cur.index)
    cur[cols] = cur[cols].apply(pd.to_numeric, errors="coerce").astype("float64")
    if keep_existing:
        mask &= cur[col].isna()
    cur.loc[mask, col] = float(vol)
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
    entry_mode = c2.radio("What are you entering?", ENTRY_MODES, horizontal=True, key="entry_mode",
                          help="Both views save to the same table. Saving one never deletes what was entered in the other.")
    probe_mode = entry_mode == ENTRY_MODES[0]
    second = st.checkbox("Add a second same-day measurement", key=f"entry_second_{sample_date}",
                         help="Leave unticked for the usual single measurement. Tick to enter, view or edit a second one "
                              "for this date; the first is left as it is. Enter the times so the two plot correctly.")
    timepoint = SECOND_ROUND if second else FIRST_ROUND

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
    repl = probe_mode and st.checkbox("Also enter replenishment water (probe readings of the water added to the aquaria; "
                                      "saved with this date, never plotted)", key="entry_repl")

    try:
        existing_all = load_sheet(str(sample_date))
    except Exception as e:
        st.error(f"Could not load existing data: {e}")
        return
    # Which parameters belong to the chosen view. Saving replaces ONLY these for the date; rows of the other view are sent back
    # unchanged so they are never deleted. Hidden / older columns still appear when the date already holds values for them.
    base_names = existing_all["parameter"].astype(str).str.removesuffix(NIGHT_TAG)
    is_night = existing_all["parameter"].astype(str).str.endswith(NIGHT_TAG)
    in_db = set(base_names)
    if second:
        st.info("You are entering the SECOND measurement for this date.")
    elif is_night.any():
        st.info("This date also has a second measurement. Tick the box above to see or edit it.")
    if probe_mode:
        cols = ENTRY_PARAMS + sorted(in_db - set(ENTRY_PARAMS) - set(INVENTORY_ONLY_PARAMS) - {PROBE_RETURNED_PARAM})
    else:
        cols = INVENTORY_ENTRY_PARAMS + sorted((in_db & set(INVENTORY_MODE_PARAMS)) - set(INVENTORY_ENTRY_PARAMS))
    num_cols = [c for c in cols if c != SEDIMENT_AMOUNT_PARAM]   # the sediment amount column is a menu, not a number
    mine = base_names.isin(cols) & (is_night == (timepoint == SECOND_ROUND))
    existing = existing_all[mine].assign(parameter=base_names[mine])
    other_rows = existing_all[~mine]   # other timepoint / entry type, with their stored names untouched
    # Saved "water returned" answers for this timepoint. The checkbox rewrites them, so they are not passed through.
    flag_rows = (base_names == PROBE_RETURNED_PARAM) & (is_night == (timepoint == SECOND_ROUND))
    saved_flags = dict(zip(existing_all.loc[flag_rows, "aquarium_id"], existing_all.loc[flag_rows, "value"]))
    if probe_mode:
        other_rows = existing_all[~mine & ~flag_rows]

    chosen = {f"{d}{p}" for d in devs for p in poss} | set(extra) | ({REPL_ID} if repl else set())
    existing_ids = set(existing["aquarium_id"])
    ids = sorted(chosen | existing_ids, key=id_sort_key)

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
        base[p] = None if p == SEDIMENT_AMOUNT_PARAM else np.nan
    for _, r in existing.iterrows():
        val = r["value"]
        if r["parameter"] == SEDIMENT_AMOUNT_PARAM:   # stored as 1 / 2 / 3, shown as a menu choice
            val = SEDIMENT_LEVELS.get(int(round(val))) if pd.notna(val) else None
        base.loc[base["aquarium_id"] == r["aquarium_id"], r["parameter"]] = val
    base[num_cols] = base[num_cols].astype("float64")
    if SEDIMENT_AMOUNT_PARAM in cols:
        base[SEDIMENT_AMOUNT_PARAM] = base[SEDIMENT_AMOUNT_PARAM].astype("object")
    # One free-text note per aquarium (stored on each of that aquarium's rows for the date)
    base["Notes"] = pd.Series([None] * len(ids), dtype="object")
    notes = existing.dropna(subset=["notes"])
    notes = notes[notes["notes"].astype(str).str.strip() != ""].groupby("aquarium_id")["notes"].first()
    for aq, n in notes.items():
        base.loc[base["aquarium_id"] == aq, "Notes"] = str(n)

    st.markdown("**2. Type the values** (Tab / Enter to move; leave blanks empty)")
    st.caption(f"Replenishment water: enter the volume added to each aquarium (mL) in the \"{ENTRY_LABELS[REPLENISH_PARAM]}\" "
               "column and the water source in Notes. It is recorded and listed on the Manual data page but not plotted. "
               "One volume per aquarium per measurement: if water was added more than once, enter the total and say so in Notes.")
    if not probe_mode:
        st.caption("Swatches lost / discarded, extra sediment removed and extra water removed are recorded here (not plotted). "
                   "Sediment amount: only needed when there was Low or High sediment (blank is treated as Normal). It sets how "
                   "much sediment the Current balances page assumes was there when sediment was taken out.")
    if existing_ids:
        st.caption(f"{len(existing_ids)} aquaria already saved for {sample_date} ({timepoint} measurement) in this entry type. They are shown below; "
                   "saving replaces this entry type for this date and measurement with what is in the table (everything else is left alone).")
    sig = hashlib.md5(("|".join(ids) + str(sample_date) + timepoint + "|".join(cols)).encode()).hexdigest()[:10]
    # The editor key changes (fill_n) whenever Quick fill rebuilds the table, which resets the editor to the new values.
    ekey = f"sheet_{sig}_{st.session_state.get('save_n', 0)}_{st.session_state.get('fill_n', 0)}"
    seed = st.session_state.get("entry_seed")
    if seed and seed["sig"] == sig:
        base = seed["df"].copy()   # the table as left by the last Quick fill (it kept everything typed before it)

    # --- Quick fill: the same amount in one column (replenishment, extra water out, swatches lost) for every aquarium
    # with the chosen contents ---
    fill_cols = [c for c in RECORD_ONLY_PARAMS if c in cols and c != SEDIMENT_AMOUNT_PARAM]
    if fill_cols:
        with st.container(border=True):
            st.markdown("**Quick fill** (applies to the aquaria listed in the table below)")
            if st.session_state.get("fill_msg"):
                st.success(st.session_state.pop("fill_msg"))
            present = sorted({mat_of(a) for a in base["aquarium_id"] if isinstance(a, str) and a != REPL_ID})
            if not present:
                st.caption("Choose aquaria in step 1 first.")
            else:
                f0, f1, f2, f3 = st.columns([2, 1, 3, 2])
                fcol = f0.selectbox("Column to fill", fill_cols, format_func=lambda c: ENTRY_LABELS.get(c, c), key="fill_col")
                vol = f1.number_input("Amount", min_value=0.0, value=1.0 if "count" in fcol else 250.0, step=1.0 if "count" in fcol else 10.0,
                                      format="%g", key=f"fill_vol_{fcol}")
                pick = f2.multiselect(
                    "Add to aquaria containing", present, default=present,
                    key="fill_pick_" + hashlib.md5("|".join(present).encode()).hexdigest()[:8],
                    help="Remove the contents that did NOT get it, e.g. take out Mixed MP.")
                keep = f3.checkbox("Don't overwrite values already entered", value=True, key="fill_keep")
                if st.button("Fill", disabled=not pick):
                    cur = apply_editor_state(base, st.session_state.get(ekey))   # keep whatever was typed so far
                    cur, n_filled = quick_fill_volume(cur, num_cols, pick, vol, keep, fcol)
                    st.session_state["entry_seed"] = {"sig": sig, "df": cur}
                    st.session_state["fill_n"] = st.session_state.get("fill_n", 0) + 1
                    st.session_state["fill_msg"] = (f"Filled {n_filled} aquarium{'s' if n_filled != 1 else ''} with {vol:g} in "
                                                    f"\"{ENTRY_LABELS.get(fcol, fcol)}\"."
                                                    + (" Rows that already had a value were left as they were." if keep else ""))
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
        if p == SEDIMENT_AMOUNT_PARAM:
            cfg[p] = st.column_config.SelectboxColumn(
                ENTRY_LABELS.get(p, p), options=list(SEDIMENT_LEVELS.values()), width="medium",
                help="How much sediment there was when sediment was taken out. Leave blank for Normal. Used on the Current "
                     "balances page to estimate how much of the sediment (and microplastics) has been removed.")
        else:
            cfg[p] = st.column_config.NumberColumn(ENTRY_LABELS.get(p, p), help=p, format="%g")
    cfg["Notes"] = st.column_config.TextColumn(
        "Notes", max_chars=500, width="large",
        help="Optional comment about this aquarium on this date (e.g. the source of any replenishment water). "
             "Needs at least one value in the row to be saved.")
    edited = st.data_editor(
        base, key=ekey, num_rows="dynamic",
        hide_index=True, use_container_width=True, column_config=cfg,
    )

    returned = False
    if probe_mode:
        returned = st.checkbox(
            f"Probe water was returned to the aquaria ({WB_PROBE_ML:g} mL, so don't deduct it from the water balance)",
            value=bool(saved_flags) and all(v == 1 for v in saved_flags.values()),
            key=f"returned_{sample_date}_{timepoint}_{st.session_state.get('save_n', 0)}",
            help="Applies to every aquarium in this table with probe values, for this date and measurement.")
        if len(set(saved_flags.values())) > 1:
            st.warning("The saved aquaria have different answers for this. Saving applies the checkbox to all of them.")

    allow_empty = False
    if existing_ids:
        allow_empty = st.checkbox("Allow saving an empty sheet (this DELETES everything of this entry type for this date and measurement)")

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
                    v = SEDIMENT_LEVEL_OF.get(r[p]) if p == SEDIMENT_AMOUNT_PARAM else float(r[p])
                    if v is None:
                        continue
                    rows.append({"aquarium_id": aq, "parameter": p + (NIGHT_TAG if timepoint == SECOND_ROUND else ""), "value": float(v),
                                 "sample_time": t, "notes": note})
            # Older entries with no saved answer stay that way unless the box is ticked (they keep the old rule)
            older = aq in existing_ids and aq not in saved_flags
            probed_row = any(x["parameter"].removesuffix(NIGHT_TAG) not in RECORD_ONLY_PARAMS for x in rows[n_before:])
            if probe_mode and aq != REPL_ID and probed_row and (returned or not older):
                rows.append({"aquarium_id": aq, "parameter": PROBE_RETURNED_PARAM + (NIGHT_TAG if timepoint == SECOND_ROUND else ""),
                             "value": float(returned), "sample_time": t, "notes": note})
            if note and len(rows) == n_before:
                errors.append(f"Aquarium {aq} has a note but no values, so the note can't be saved "
                              "(add a value, or clear the note).")
        if errors:
            st.error(" ".join(sorted(set(errors))))
        elif not rows and not allow_empty:
            st.warning("There are no values to save.")
        else:
            try:
                # save_measurements replaces the whole date, so also send back all other rows unchanged
                kept = [{"aquarium_id": r["aquarium_id"], "parameter": r["parameter"],
                         "value": None if pd.isna(r["value"]) else float(r["value"]),
                         "sample_time": None if pd.isna(r["sample_time"]) else str(r["sample_time"]),
                         "notes": None if pd.isna(r["notes"]) or not str(r["notes"]).strip() else str(r["notes"])}
                        for _, r in other_rows.iterrows()]
                rpc("save_measurements", {"p_date": str(sample_date), "p_rows": rows + kept})
                n = sum(not x["parameter"].startswith(PROBE_RETURNED_PARAM) for x in rows)
                clear_manual_caches()
                st.session_state["save_n"] = st.session_state.get("save_n", 0) + 1
                st.session_state.pop("entry_seed", None)   # forget any Quick fill table; the saved data is reloaded
                st.session_state["flash"] = f"Saved {n} values for {sample_date} ({timepoint} measurement)."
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
    kinds = [ENTRY_MODES[0], "Swatch / sediment / water info", "Everything"]
    kind = st.radio("Show", kinds, horizontal=True, key="manual_kind",
                    help="Probe measurements include water added / removed. Swatch / sediment / water info has swatches lost "
                         "or discarded, sediment removed and sediment amount, and water added / removed.")
    if kind == kinds[0]:
        df = df[~df["parameter"].isin(INVENTORY_ONLY_PARAMS)]
    elif kind == kinds[1]:
        df = df[df["parameter"].isin(INVENTORY_MODE_PARAMS)]
    if df.empty:
        st.info("Nothing of that type in this date range.")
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
    view = view[["id", "sample_date", "timepoint", "sample_time", "aquarium_id", "experiment", "treatment", "material", "parameter", "value", "notes"]]
    # Sediment amount is stored as 1 / 2 / 3: add its wording and a flag column (these also go into the download)
    is_sed = view["parameter"] == SEDIMENT_AMOUNT_PARAM
    if is_sed.any():
        view.insert(view.columns.get_loc("value") + 1, "value_label",
                    [SEDIMENT_LEVELS.get(int(round(v)), "") if flag and pd.notna(v) else "" for flag, v in zip(is_sed, view["value"])])
        view["flag"] = ["LOW SEDIMENT" if flag and v == 1 else ("HIGH SEDIMENT" if flag and v == 3 else "")
                        for flag, v in zip(is_sed, view["value"])]
    view = view.rename(columns={"timepoint": "measurement"})
    shown = view
    if "flag" in view.columns:   # red rows = low sediment, amber = high (display only; the CSV has the flag column)
        try:
            shown = view.style.apply(
                lambda r: ["background-color: rgba(255, 0, 0, 0.25)" if r["flag"] == "LOW SEDIMENT"
                           else ("background-color: rgba(255, 165, 0, 0.25)" if r["flag"] else "")] * len(r), axis=1
            ).format({"value": "{:g}"}, na_rep="")
        except Exception:
            shown = view
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button("Download table (CSV)", view.to_csv(index=False).encode(),
                       "manual_" + {kinds[0]: "probe", kinds[1]: "swatch_sediment_water", kinds[2]: "all"}[kind] + ".csv", "text/csv")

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
# Samples that do not come from an aquarium: source name -> (sample type, code used in the sample ID). These are the choices in the
# "Source" menu when a preset with Mode "external" is selected on Log a collection. Blanks (sampler and deposition) are for
# checking contamination of the water microplastics samples; they are not tied to any aquarium, so they never affect the balances.
EXTERNAL_SOURCES = {"Input water": ("Water", "InputWater"), "Input sediment": ("Sediment", "InputSediment"),
                    "Replenishment water": ("Water", "ReplenishWater"),
                    "Sampler blank": ("Water", "SamplerBlank"), "Deposition blank": ("Water", "DepositionBlank")}
SAMPLE_COLS = ["id", "sample_id", "collection_date", "timepoint", "experiment", "aquarium_id", "treatment", "contents",
               "sample_part", "replicate", "sample_type", "analyte", "volume_ml", "quantity", "processing", "storage_requirement", "storage_location",
               "storage_detail", "date_processed", "processed_by", "notes"]
EDIT_COLS = ["storage_location", "storage_detail", "date_processed", "processed_by", "notes", "volume_ml", "quantity"]

# --- Water, sediment and plastic balance (Current balances page). EDIT THESE per experiment. ---
# Everything logged on an experiment's T0 date (samples, probe data, replenishment) is ignored: it happened before the
# plastics went in, at the starting volume. Each aquarium starts at water_ml.
#   sediment_ml   the original / target sediment per aquarium in mL, for reference only (None = sediment is not tracked).
#                 How much sediment is PRESENT is estimated from the Low / Normal / High reports: see SEDIMENT_ML_BY_LEVEL.
#   probe         only used for entries saved without a "Probe water was returned" answer:
#                 "always"        = WB_PROBE_ML is removed on every date the aquarium has data entered (not returned)
#                 "unless_sampled" = the probe water is put back, so it only counts on dates that aquarium also had a
#                                    sample logged
#   microplastics True = also show the estimated share of microplastics removed (assumes they are mixed through the sediment)
#   swatches      starting number of swatches per aquarium, by swatch type / Contents (None = not tracked)
#   swatch_mixes  Contents that hold several swatch types, each starting at the numbers above: a Mixed aquarium has
#                 CA, PP and PS, each tracked separately (swatch samples of a Mixed aquarium need a part: PP / CA / PS)
# Macroplastics started at about 3000 mL and was topped up toward 4000 mL later: enter that top-up as the
# "Replenishment volume (mL)" on the Enter data page (it counts as added water and dilutes the original water).
# Estimated sediment PRESENT (mL) in an aquarium when a sampling takes sediment out, by the reported amount on Enter data:
# (low estimate, best estimate, high estimate). Nothing reported counts as Normal (assumed). Each sampling removes
# (sediment taken + extra sediment) / (sediment present) of the microplastics, assuming they are mixed through the sediment.
# The low / high estimates give the range shown on the Current balances page. Edit these as you learn more.
SEDIMENT_ML_BY_LEVEL = {1: (50.0, 75.0, 100.0),      # Low / almost none: about 100 mL or less
                        2: (200.0, 250.0, 300.0),    # Normal: roughly 200-300 mL
                        3: (300.0, 330.0, 361.0)}    # High / more than expected: close to the original 361 mL
WB_PROBE_ML = 40.0
WB_SETTINGS = {
    "Microplastics": dict(water_ml=4000.0, sediment_ml=361.0, probe="always", microplastics=True,
                          swatches=None, swatch_mixes={}),
    "Macroplastics": dict(water_ml=3000.0, sediment_ml=361.0, probe="unless_sampled", microplastics=False,
                          swatches={"CA": 32, "PP": 28, "PS": 28, "Wood": 28}, swatch_mixes={"Mixed": ["CA", "PP", "PS"]}),
}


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
    for c in ("volume_ml", "quantity"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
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


def analyte_number(a, col):
    """A number from an analyte-list row (e.g. the 'Volume (mL)' or 'Swatches removed' column of sample_analytes.csv),
    or None if the column is missing, blank or not a number."""
    try:
        v = float(str(a.get(col, "")).strip())
    except ValueError:
        return None
    return v if v == v and v >= 0 else None


def analyte_volume(a):
    return analyte_number(a, "Volume (mL)")


def analyte_quantity(a, material=None):
    """Swatches taken for an analyte-list row. CA swatches (cigarette butts) are smaller, so a row can have an extra column
    'Swatches removed (CA)' that is used instead of 'Swatches removed' for that material (any 'Swatches removed (<type>)'
    column works the same way). Blank override = fall back to the general column."""
    if material:
        want = f"swatches removed ({str(material).strip().lower()})"
        for col in a.index:
            if str(col).strip().lower() == want:
                v = analyte_number(a, col)
                if v is not None:
                    return v
    return analyte_number(a, "Swatches removed")


def build_sample_rows(exp, collected, units, analytes, notes, storage, splits=None):
    splits = splits or {}
    has_qty = any(str(c).strip().lower().startswith("swatches removed") for c in analytes.columns)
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
                if "Volume (mL)" in a.index:   # sample_analytes.csv has a volume column: save it with each sample
                    rows[-1]["volume_ml"] = analyte_volume(a)
                if has_qty:   # number of swatches taken (can be a fraction such as 0.5); CA can have its own column
                    rows[-1]["quantity"] = analyte_quantity(a, part if part is not None else u["contents"])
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
            default = [a for a in pool if mat_of(a) in wanted or simple_of(a) in wanted]   # either name style works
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
    if "Volume (mL)" in sel.columns and mode != "external":
        v_w = sum(analyte_volume(r) or 0 for _, r in sel.iterrows() if r["Sample Type"] == "Water")
        v_s = sum(analyte_volume(r) or 0 for _, r in sel.iterrows() if r["Sample Type"] == "Sediment")
        if v_w or v_s:
            st.caption(f"This removes about {v_w:g} mL of water and {v_s:g} mL of sediment from each aquarium "
                       "(from Volume (mL) in sample_analytes.csv).")
    if any(str(c).startswith("Swatches removed") for c in sel.columns) and mode != "external":
        q = sum(analyte_quantity(r) or 0 for _, r in sel.iterrows() if r["Sample Type"] == "Swatch")
        if q:
            st.caption(f"This removes {q:g} swatch(es) from each aquarium (from Swatches removed in sample_analytes.csv; "
                       "types with their own column, such as CA, use that amount instead).")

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

    # Amounts taken: pre-filled from sample_analytes.csv, but editable for THIS collection (e.g. a swatch split in 2 this time
    # instead of 4). Cleared cells fall back to the general amount.
    amt_cols = [c for c in sel.columns if c == "Volume (mL)" or str(c).startswith("Swatches removed")]
    sel_eff = sel
    if amt_cols:
        st.markdown("**How much was taken?** Pre-filled from sample_analytes.csv. Change anything that was different this time "
                    "(for example a swatch split into 2 instead of 4).")
        amt_df = pd.DataFrame({"Analyte": list(picked)})
        for c in amt_cols:
            amt_df[c] = pd.to_numeric(pd.Series([analyte_number(r, c) for _, r in sel.iterrows()], index=amt_df.index),
                                      errors="coerce")
        amt_key = "smp_amt_" + hashlib.md5(("|".join(picked) + preset_name + "|".join(amt_cols)).encode()).hexdigest()[:8]
        amt_ed = st.data_editor(
            amt_df, key=amt_key, hide_index=True, use_container_width=True, disabled=["Analyte"],
            column_config={c: st.column_config.NumberColumn(c, min_value=0, format="%g") for c in amt_cols})
        sel_eff = sel.copy()
        for c in amt_cols:
            sel_eff[c] = ["" if pd.isna(v) else str(v) for v in amt_ed[c]]

    if st.button(f"Create {n_new} samples", type="primary", disabled=n_new == 0):
        try:
            added = insert_samples(build_sample_rows(exp, collected, units, sel_eff, notes, store_map, splits))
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
    g = st.columns([1, 1, 2, 2])
    no_store = g[0].checkbox("No storage location yet", key="sl_nostore")
    no_proc = g[1].checkbox("Not processed yet", key="sl_noproc")
    search = g[2].text_input("Search sample ID or notes", key="sl_search")
    contents_sel = g[3].multiselect("Contents", sorted(df["contents"].dropna().unique()), key="sl_contents")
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
    if contents_sel:
        view = view[view["contents"].isin(contents_sel)]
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
    if IS_EDITOR:
        with st.expander("Set an amount for all the shown samples (fix many at once)"):
            st.caption("Applies to every sample currently shown, so narrow the filters above first (for example one collection "
                       "date + the analytes + the Contents). 'Swatches removed' only changes Swatch samples; 'Volume' only "
                       "changes Water and Sediment samples.")
            b1, b2 = st.columns([2, 1])
            what = b1.selectbox("Amount to set", ["Swatches removed", "Volume (mL)"], key="sl_bulk_what")
            val = b2.number_input("New amount", min_value=0.0, value=0.5, step=0.25, format="%g", key="sl_bulk_val")
            bcol, btypes = ("quantity", ["Swatch"]) if what == "Swatches removed" else ("volume_ml", ["Water", "Sediment"])
            targets = view[view["sample_type"].isin(btypes)]
            if st.button(f"Set {what.lower()} to {val:g} for {len(targets)} samples", disabled=targets.empty, key="sl_bulk_go"):
                try:
                    n = rpc("set_sample_amounts", {"p_rows": [{"id": int(i), bcol: float(val)} for i in targets["id"]]})
                    load_samples.clear()
                    st.session_state["sl_n"] = st.session_state.get("sl_n", 0) + 1
                    st.session_state["flash_smp"] = f"Set {what.lower()} to {val:g} for {n} samples."
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))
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
        "volume_ml": st.column_config.NumberColumn("Volume (mL)", min_value=0, format="%g",
                                                   help="Volume removed for this sample; used by the Water, sediment & plastic tab"),
        "quantity": st.column_config.NumberColumn("Swatches removed", min_value=0, format="%g",
                                                  help="Number of swatches taken (can be a fraction); used by the balance tab"),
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


def water_balance(exp, aquaria, samples, manual, start, as_of):
    """Estimated water / sediment / swatch budget per aquarium for one experiment, from `start` (its T0) to `as_of`.
    Anything logged on `start` itself is ignored. Settings come from WB_SETTINGS.
    Water: each aquarium starts at water_ml. On each date the water removed comes off first (sample volumes, extra water
    removed, and the probe water if it is not returned), taking the same share of the ORIGINAL water with it; then
    replenishment water is added (it counts as no original water).
    Sediment: total sample volume removed. Swatches: starting number - swatches taken in samples - swatches lost.
    Returns (summary table, {aquarium: ledger table}, samples with no volume, swatch samples with no count)."""
    cfg = WB_SETTINGS[exp]
    in_scope = samples["experiment"].eq(exp) & samples["aquarium_id"].notna()
    in_dates = pd.Series([d is not None and start < d <= as_of for d in samples["collection_date"]],
                         index=samples.index, dtype=bool)
    s_all = samples[in_scope & in_dates].copy()
    for c in ("volume_ml", "quantity"):
        s_all[c] = pd.to_numeric(s_all[c], errors="coerce")
    s = s_all[s_all["sample_type"].isin(["Water", "Sediment"])]
    sw = s_all[s_all["sample_type"] == "Swatch"]
    missing_vol = s[s["volume_ml"].isna()]
    missing_qty = sw[sw["quantity"].isna()] if cfg["swatches"] else sw.iloc[0:0]

    m = manual.copy()
    if m.empty:
        m = pd.DataFrame(columns=["aquarium_id", "parameter", "value", "d", "timepoint"])
    else:
        m["d"] = pd.to_datetime(m["sample_date"]).dt.date
        m = m[pd.Series([start < d <= as_of for d in m["d"]], index=m.index, dtype=bool)]

    ev = {}   # (aquarium, date) -> ml removed by samples / probes / extra removal, and ml added

    def slot(aq, d):
        return ev.setdefault((aq, d), {"samp": 0.0, "probe": 0.0, "extra": 0.0, "add": 0.0})
    for _, r in s[s["sample_type"] == "Water"].dropna(subset=["volume_ml"]).iterrows():
        slot(r["aquarium_id"], r["collection_date"])["samp"] += float(r["volume_ml"])
    rec = m["parameter"].isin(RECORD_ONLY_PARAMS)
    probed = set(zip(m.loc[~rec, "aquarium_id"], m.loc[~rec, "d"], m.loc[~rec, "timepoint"]))
    is_flag = m["parameter"] == PROBE_RETURNED_PARAM
    flags = {(aq, d, tp): v for aq, d, tp, v in zip(m.loc[is_flag, "aquarium_id"], m.loc[is_flag, "d"],
                                                   m.loc[is_flag, "timepoint"], m.loc[is_flag, "value"])}
    sampled = set(zip(s_all["aquarium_id"], s_all["collection_date"]))
    older_once = set()
    for aq, d, tp in probed:
        flag = flags.get((aq, d, tp))
        if flag == 1:          # returned: nothing to deduct
            continue
        if flag == 0 or cfg["probe"] == "always":
            slot(aq, d)["probe"] += WB_PROBE_ML
        elif (aq, d) in sampled:   # older Macroplastics entry with no answer: once, only if sampled that date
            older_once.add((aq, d))
    for aq, d in older_once:
        if not slot(aq, d)["probe"]:
            slot(aq, d)["probe"] = WB_PROBE_ML
    lost_by, lost_type, disc_by = {}, {}, {}
    sed_extra = {}                  # total extra sediment taken out, per aquarium
    sed_ev, sed_reports = {}, {}    # sediment taken out by date; sediment-amount reports (date, 1/2/3)
    type_of_param = {p: t for t, p in SWATCH_LOST_BY_TYPE.items()}
    for aq, d, par, v in zip(m["aquarium_id"], m["d"], m["parameter"], m["value"]):
        if pd.isna(v):
            continue
        if par == REPLENISH_PARAM:
            slot(aq, d)["add"] += float(v)
        elif par == EXTRA_WATER_PARAM:
            slot(aq, d)["extra"] += float(v)
        elif par == SWATCH_LOST_PARAM:
            lost_by[aq] = lost_by.get(aq, 0.0) + float(v)
        elif par == SWATCH_DISCARD_PARAM:
            disc_by[aq] = disc_by.get(aq, 0.0) + float(v)
        elif par in type_of_param:
            k = (aq, type_of_param[par])
            lost_type[k] = lost_type.get(k, 0.0) + float(v)
        elif par == SEDIMENT_EXTRA_PARAM:
            sed_extra[aq] = sed_extra.get(aq, 0.0) + float(v)
            sed_ev.setdefault(aq, {})[d] = sed_ev.get(aq, {}).get(d, 0.0) + float(v)
        elif par == SEDIMENT_AMOUNT_PARAM:
            sed_reports.setdefault(aq, []).append((d, int(round(float(v)))))
    by_aq = {}
    for (aq, d), e in ev.items():
        by_aq.setdefault(aq, []).append((d, e))
    for _, r in s[s["sample_type"] == "Sediment"].dropna(subset=["volume_ml"]).iterrows():
        e = sed_ev.setdefault(r["aquarium_id"], {})
        e[r["collection_date"]] = e.get(r["collection_date"], 0.0) + float(r["volume_ml"])
    n_no_vol = missing_vol.groupby("aquarium_id").size()
    n_no_qty = missing_qty.groupby("aquarium_id").size()
    sed_on = cfg["sediment_ml"] is not None

    rows, ledgers = [], {}
    for aq in aquaria:
        vol = orig = cfg["water_ml"]
        t_samp = t_probe = t_extra = t_add = 0.0
        ledger = []
        for d, e in sorted(by_aq.get(aq, []), key=lambda x: x[0]):
            rem = e["samp"] + e["probe"] + e["extra"]
            if rem > 0:
                if rem >= vol:
                    vol = orig = 0.0
                else:
                    orig *= (vol - rem) / vol   # the removed water carries off its share of the original water
                    vol -= rem
            vol += e["add"]
            t_samp += e["samp"]; t_probe += e["probe"]; t_extra += e["extra"]; t_add += e["add"]
            ledger.append({"Date": d, "Samples removed (mL)": e["samp"], "Probe water removed (mL)": e["probe"],
                           "Extra water removed (mL)": e["extra"], "Water added (mL)": e["add"],
                           "Volume after (mL)": vol, "Original water left (mL)": orig,
                           "Original water in tank (%)": 100 * orig / vol if vol > 0 else None})
        ledgers[aq] = pd.DataFrame(ledger)
        # Sediment: each sampling takes a share of the sediment that was PRESENT at that time, estimated from the reported amount
        # (nothing reported = Normal, assumed). The shares multiply (like the water dilution); using the low / best / high
        # estimate of the volume present gives a range. The sediment amount at a sampling date is the latest report on or
        # before that date.
        removals = sorted(sed_ev.get(aq, {}).items())
        reports = sorted(sed_reports.get(aq, []))
        sed_ml = float(sum(ml for _d, ml in removals))   # sample sediment + extra sediment taken out
        left_min = left_best = left_max = 1.0
        over = []   # samplings that took as much sediment as the estimate says was present (something may be off)
        for d_rm, ml in removals:
            lv = 2
            for d_rep, lv_rep in reports:
                if d_rep <= d_rm:
                    lv = lv_rep
            est = SEDIMENT_ML_BY_LEVEL.get(lv, SEDIMENT_ML_BY_LEVEL[2])
            if ml >= est[1]:
                over.append(f"{d_rm:%m/%d}: {ml:g} mL taken vs about {est[1]:g} mL present ({SEDIMENT_LEVELS.get(lv, '?').split(' /')[0]})")
            left_min *= 1 - min(1.0, ml / est[0])
            left_best *= 1 - min(1.0, ml / est[1])
            left_max *= 1 - min(1.0, ml / est[2])
        cur = reports[-1] if reports else None   # latest report
        cur_lv = cur[1] if cur else 2
        est_now = SEDIMENT_ML_BY_LEVEL.get(cur_lv, SEDIMENT_ML_BY_LEVEL[2])
        status = f"{SEDIMENT_LEVELS.get(cur_lv, 'Unknown')} ({cur[0]:%m/%d})" if cur else "Normal (assumed)"
        flag = "LOW" if cur_lv == 1 else ("HIGH" if cur_lv == 3 else "")
        # Swatches: single-type aquaria subtract everything from their one type; Mixed aquaria track each type separately
        # (taken = swatch samples with that part, lost = the per-type "lost" columns). Anything that cannot be tied to a
        # type is reported as "unassigned".
        contents, starts = mat_of(aq), cfg["swatches"] or {}
        mix = (cfg.get("swatch_mixes") or {}).get(contents)
        types = mix if mix else ([contents] if contents in starts else [])
        sw_aq = sw[sw["aquarium_id"] == aq]
        taken = float(sw_aq["quantity"].sum())
        lost = float(lost_by.get(aq, 0.0)) + sum(v for (a2, _t), v in lost_type.items() if a2 == aq)
        disc = float(disc_by.get(aq, 0.0))
        n0 = left = by_type = None
        unassigned = 0.0
        if types:
            n0, left, attributed, parts = float(sum(starts[t] for t in types)), 0.0, 0.0, []
            part_of = sw_aq["sample_part"].fillna("").astype(str).str.strip().str.upper()
            for t in types:
                taken_t = float(sw_aq.loc[part_of == t.upper(), "quantity"].sum()) if mix else taken
                lost_t = lost_type.get((aq, t), 0.0) + (0.0 if mix else lost_by.get(aq, 0.0) + disc)
                left_t = starts[t] - taken_t - lost_t
                left += left_t
                attributed += taken_t + lost_t
                parts.append(f"{t} {left_t:g}")
            by_type = " | ".join(parts)
            unassigned = round(taken + lost + disc - attributed, 6)
        rows.append({
            "Aquarium": aq, "Contents": mat_of(aq), "Treatment": treat_of(aq), "Replicate": rep_of(aq),
            "Est. volume (mL)": vol, "Original water in tank (%)": 100 * orig / vol if vol > 0 else None,
            "Original water left (mL)": orig,
            "Sample water removed (mL)": t_samp, "Probe water removed (mL)": t_probe,
            "Extra water removed (mL)": t_extra, "Water added (mL)": t_add,
            "Sediment removed (mL)": sed_ml, "Extra sediment removed (mL)": float(sed_extra.get(aq, 0.0)),
            "Est. sediment present (mL)": est_now[1], "Sediment present range (mL)": f"{est_now[0]:g}-{est_now[2]:g}",
            "Sediment status": status, "Sediment flag": flag, "Sediment check": "; ".join(over),
            "Est. microplastics left (%)*": 100 * left_best, "Microplastics left range (%)": f"{100 * left_min:.0f}-{100 * left_max:.0f}",
            "Est. microplastics removed (%)*": 100 * (1 - left_best),
            "Microplastics left, low (%)": 100 * left_min, "Microplastics left, high (%)": 100 * left_max,
            "Swatches removed": taken, "Swatches lost": lost, "Swatches discarded": disc, "Swatches left": left,
            "Swatches left (%)": 100 * left / n0 if n0 else None, "Swatches left by type": by_type,
            "Swatches unassigned": unassigned,
            "Samples with no volume": int(n_no_vol.get(aq, 0)), "Samples with no swatch count": int(n_no_qty.get(aq, 0)),
        })
    # "At a glance" columns first, then the details behind them
    order = ["Aquarium", "Contents", "Treatment", "Replicate"]
    if cfg["microplastics"] and sed_on:
        order += ["Est. microplastics left (%)*", "Microplastics left range (%)"]
    if cfg["swatches"]:
        order += ["Swatches left", "Swatches left (%)", "Swatches left by type"]
    order += ["Original water in tank (%)", "Est. volume (mL)"]
    if sed_on:
        order += ["Est. sediment present (mL)", "Sediment present range (mL)", "Sediment status"]
    order += ["Original water left (mL)", "Sample water removed (mL)", "Probe water removed (mL)", "Extra water removed (mL)",
              "Water added (mL)", "Sediment removed (mL)", "Extra sediment removed (mL)"]
    if cfg["microplastics"] and sed_on:
        order += ["Est. microplastics removed (%)*", "Microplastics left, low (%)", "Microplastics left, high (%)"]
    if cfg["swatches"]:
        order += ["Swatches removed", "Swatches lost", "Swatches discarded", "Swatches unassigned"]
    order += ["Samples with no volume"] + (["Samples with no swatch count"] if cfg["swatches"] else [])
    if sed_on:
        order += ["Sediment flag", "Sediment check"]   # LOW / HIGH, so it is also in the CSV download
    return pd.DataFrame(rows)[order], ledgers, missing_vol, missing_qty


def uncounted_samples(exp, samples, start, as_of):
    """Samples of this experiment that are NOT part of the balance numbers, with the reason. Helps spot samples that are
    silently left out (an unexpected sample type, no volume saved, no aquarium, dated outside the range, ...)."""
    s = samples[samples["experiment"].eq(exp)].copy()
    track_swatches = bool(WB_SETTINGS[exp]["swatches"])

    def why(r):
        d = r["collection_date"]
        if d is None or d <= start:
            return "On or before the start date (ignored)"
        if d > as_of:
            return "After the 'Balance as of' date"
        if not isinstance(r["aquarium_id"], str) or not r["aquarium_id"]:
            return "No aquarium (input / external sample)"
        t = r["sample_type"]
        if t in ("Water", "Sediment"):
            return "No volume saved" if pd.isna(r["volume_ml"]) else None
        if t == "Swatch":
            if not track_swatches:
                return "Swatch samples are not tracked for this experiment"
            return "No swatch count saved" if pd.isna(r["quantity"]) else None
        return f"Sample type '{t}' is not Water, Sediment or Swatch, so it is not counted"
    s["Why not counted"] = [why(r) for _, r in s.iterrows()]
    out = s[s["Why not counted"].notna()]
    return out[["sample_id", "collection_date", "aquarium_id", "sample_type", "analyte", "volume_ml", "quantity",
                "Why not counted"]].sort_values(["Why not counted", "collection_date", "sample_id"])


def balance_tab(refs):
    exp = st.radio("Experiment", list(WB_SETTINGS), horizontal=True, key="wb_exp")
    cfg, start = WB_SETTINGS[exp], T0_DATES.get(exp)
    if start is None:
        st.error(f"No T0 date is set for {exp} (T0_DATES in app.py).")
        return
    st.subheader(f"Water, sediment and plastic balance: {exp}")
    probe_txt = (f"{WB_PROBE_ML:g} mL of probe water is removed for each probe measurement, unless "
                 "'Probe water was returned' was ticked on Enter data. Older entries with no answer are "
                 + ("treated as not returned." if cfg["probe"] == "always"
                    else "only counted on dates that aquarium also had a sample logged."))
    st.caption(
        f"Estimates since T0 ({start}); anything logged on {start} is ignored because it happened before the plastics went in. "
        f"Start: {cfg['water_ml']:g} mL water per aquarium"
        + (f" and about {cfg['sediment_ml']:g} mL sediment" if cfg["sediment_ml"] else "")
        + ". Water removed = the Volume (mL) of each water sample + the probe water + any 'Extra water removed' entered on "
          f"Enter data. {probe_txt} Water added (replenishment, entered on Enter data) counts as no original water.")
    try:
        samples, manual = load_samples(), load_manual("1900-01-01", "2999-12-31")
    except Exception as e:
        st.error(f"Could not load the data: {e}")
        return
    as_of = st.date_input("Balance as of", value=max(now_local_date(), start), min_value=start, key="wb_asof")
    pool = sorted([a for a in ALL_IDS if device_of(a) in EXPERIMENTS[exp]], key=id_sort_key)
    summary, ledgers, miss_vol, miss_qty = water_balance(exp, pool, samples, manual, start, as_of)

    if cfg["microplastics"]:
        st.info("*Estimated microplastics left multiplies the share removed at each sampling: the sediment taken (samples + extra) "
                "divided by the sediment estimated to be present at that time. It assumes most microplastics are mixed through "
                "the sediment, which has not been confirmed, and that each sampling takes a representative share. The range uses "
                "the low and high sediment estimates. Treat it as a rough guide.")
    else:
        notes = []
        if not cfg["sediment_ml"]:
            notes.append("The starting sediment volume is not set for this experiment (WB_SETTINGS in app.py), so only the mL "
                         "removed is shown.")
        if cfg["swatches"]:
            notes.append("Swatches left = starting number - swatches taken in samples (Swatches removed in sample_analytes.csv) "
                         "- swatches lost or discarded (entered on Enter data; discarded = thrown away on purpose, such as extra wood). "
                         "Mixed aquaria are tracked per type (CA / PP / PS): their swatch samples need a part, and lost swatches "
                         "go in the per-type 'Lost' columns.")
        if notes:
            st.info(" ".join(notes))
    if cfg["sediment_ml"]:
        lv = SEDIMENT_ML_BY_LEVEL
        st.caption(f"Sediment present is estimated from the Low / Normal / High reports on Enter data: Low about {lv[1][0]:g}-{lv[1][2]:g} mL, "
                   f"Normal about {lv[2][0]:g}-{lv[2][2]:g} mL, High about {lv[3][0]:g}-{lv[3][2]:g} mL. Aquaria with nothing reported "
                   "are assumed Normal. A report applies from its date until a later one. Change the numbers in "
                   "SEDIMENT_ML_BY_LEVEL (app.py).")
    n_miss = len(miss_vol) + len(miss_qty)
    if n_miss:
        st.warning(f"{n_miss} samples have no volume or swatch count saved, so they are not counted. Add Volume (mL) / "
                   "Swatches removed columns to sample_analytes.csv, or enter them in the Sample list.")
        if IS_EDITOR:
            an = refs["analytes"]
            key_of = lambda r: (r["experiment"], r["sample_type"], r["analyte"])
            an_rows = {(r["Experiment"], r["Sample Type"], r["Analyte"]): r for _, r in an.iterrows()}
            todo = {}
            for _, r in miss_vol.iterrows():
                v = analyte_volume(an_rows[key_of(r)]) if key_of(r) in an_rows else None
                if v is not None:
                    todo.setdefault(int(r["id"]), {})["volume_ml"] = v
            for _, r in miss_qty.iterrows():
                material = r["sample_part"] if isinstance(r["sample_part"], str) and r["sample_part"] else r["contents"]
                q = analyte_quantity(an_rows[key_of(r)], material) if key_of(r) in an_rows else None
                if q is not None:
                    todo.setdefault(int(r["id"]), {})["quantity"] = q
            if todo and st.button(f"Fill {len(todo)} samples' missing amounts from sample_analytes.csv"):
                try:
                    n = rpc("set_sample_amounts", {"p_rows": [{"id": i, **d} for i, d in todo.items()]})
                    load_samples.clear()
                    st.session_state["flash_smp"] = f"Filled amounts for {n} samples."
                    st.rerun()
                except RuntimeError as e:
                    st.error(str(e))

    if all(led.empty for led in ledgers.values()):
        st.caption("Nothing has been removed or added since T0 yet, so every aquarium is still at its starting values.")
    cfgcols, numfmt = {}, {}   # numfmt: the same number formats for the highlighted (styled) table, which ignores column_config
    text_cols = {"Swatches left by type", "Sediment present range (mL)", "Microplastics left range (%)", "Sediment status", "Sediment flag", "Sediment check"}
    for c in summary.columns:
        if c in text_cols:
            continue
        if c.endswith("(mL)"):
            cfgcols[c], numfmt[c] = st.column_config.NumberColumn(c, format="%.0f"), "{:.0f}"
        elif "(%)" in c:
            cfgcols[c], numfmt[c] = st.column_config.NumberColumn(c, format="%.1f"), "{:.1f}"
        elif c.startswith("Swatches"):
            cfgcols[c], numfmt[c] = st.column_config.NumberColumn(c, format="%g"), "{:g}"
        elif c.startswith("Samples with"):
            cfgcols[c], numfmt[c] = st.column_config.NumberColumn(c, format="%d"), "{:.0f}"
    if "Sediment check" in summary.columns and summary["Sediment check"].ne("").any():
        bad = summary[summary["Sediment check"].ne("")]
        st.warning("Check these sediment samplings: the amount taken was as large as the sediment estimated to be present, so the "
                   "share removed is capped at 100% and the microplastics left shows as 0 or very low. The sediment amount report "
                   "for that date, the volume recorded, or the estimate for that level (SEDIMENT_ML_BY_LEVEL) may be off. "
                   + " ".join(f"{r['Aquarium']} ({r['Sediment check']})." for _, r in bad.iterrows()))
    shown = summary
    flagged = "Sediment flag" in summary.columns and summary["Sediment flag"].ne("").any()
    if flagged:   # red = sediment reported LOW (estimate overridden), amber = reported HIGH
        hot = {"Aquarium", "Est. sediment present (mL)", "Sediment present range (mL)", "Sediment status", "Sediment flag",
               "Est. microplastics left (%)*", "Microplastics left range (%)", "Est. microplastics removed (%)*"}
        colour = {"LOW": "background-color: rgba(255, 0, 0, 0.28)", "HIGH": "background-color: rgba(255, 165, 0, 0.28)"}
        try:
            shown = summary.style.apply(lambda row: [colour.get(row["Sediment flag"], "") if c in hot else "" for c in row.index],
                                        axis=1).format(numfmt, na_rep="")   # without this, styled numbers show 6 decimals
        except Exception:
            shown = summary
    st.dataframe(shown, hide_index=True, use_container_width=True, column_config=cfgcols)
    if flagged:
        st.caption("Red = sediment reported LOW / almost none. Amber = reported HIGH / more than expected. Aquaria with no report "
                   "are assumed Normal. The status and a LOW / HIGH flag are also in the CSV download.")
    if "Swatches unassigned" in summary.columns and (summary["Swatches unassigned"].abs() > 1e-9).any():
        bad = ", ".join(summary.loc[summary["Swatches unassigned"].abs() > 1e-9, "Aquarium"])
        st.warning(f"Some swatches could not be tied to a type, so they are not subtracted from any: {bad}. For Mixed aquaria, "
                   "log swatch samples with a part (PP / CA / PS) and enter lost swatches in the per-type 'Lost' columns.")
    st.download_button("Download table (CSV)", summary.to_csv(index=False).encode(),
                       f"{exp.lower()}_balance_{as_of}.csv", "text/csv")
    with st.expander("Samples not counted in these numbers (and why)"):
        skipped = uncounted_samples(exp, samples, start, as_of)
        if skipped.empty:
            st.caption("Every sample of this experiment is counted.")
        else:
            st.caption("Check this list if an aquarium's numbers look too low. 'No volume saved' and a sample type other than "
                       "Water / Sediment / Swatch are the usual causes. Fix them in the Sample list.")
            st.dataframe(skipped, hide_index=True, use_container_width=True)
    with st.expander("Step-by-step water ledger for one aquarium"):
        aq = st.selectbox("Aquarium", pool, format_func=aq_label, key="wb_aq")
        led = ledgers[aq]
        if led.empty:
            st.caption("No removals or additions recorded for this aquarium yet.")
        else:
            st.dataframe(led, hide_index=True, use_container_width=True, column_config={
                c: st.column_config.NumberColumn(c, format="%.1f" if "%" in c else "%.0f") for c in led.columns if c != "Date"})
        st.caption("On each date, water removed (samples, probes, extra) comes off first, then water added.")


def samples_tab():
    st.title("Sample inventory")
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
# Page: Current balances (water, sediment and plastic left in each aquarium; visible to viewers too)
# ----------------------------------------------------------------------------
def balances_page():
    st.title("Current balances")
    if st.session_state.get("flash_smp"):
        st.success(st.session_state.pop("flash_smp"))
    with st.expander("About the sediment estimates", expanded=True):
        st.markdown(
            "**About the sediment estimates.** A target 1 cm layer of sediment (about 361 mL) was added across the bottom of each "
            "aquarium at the start of the experiment. During sediment sampling, techs have observed that the amount of sediment "
            "varies between aquaria, from low (about 100 mL or less) to average (roughly 200-300 mL), with a few close to the "
            "original amount. This is suspected to come from differences in grain size (whether sediment stays suspended or "
            "settles into the bottom layer) and in the percentage of organic matter, some of which may have broken down since the "
            "start. Sediment also sits deeper along the edges than in the middle, so it is easy to sample from the corners.")
        st.markdown(
            "**Why this matters for the microplastics estimate.** If the microplastics are mixed through the sediment, a sample of "
            "a given volume removes a bigger share of them from an aquarium with little sediment than from one with a lot. For "
            "that reason, this page does not compare against the original 361 mL. Instead it estimates the share removed at each "
            "sampling from how much sediment was reported at that time (Low / Normal / High, with nothing reported counted as "
            "Normal), multiplies those shares together, and shows a range based on the low and high ends of each level. Because "
            "the amount of sediment is estimated, the real distribution of microplastics has not been confirmed, and the edges "
            "may not represent the whole tank, \"microplastics left\" is a rough guide, not a measurement.")
    try:
        refs = load_sample_refs()
    except Exception as e:
        st.error(f"Could not load the sample reference files: {e}")
        return
    balance_tab(refs)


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

# ============================================================================
# ALERTS PAGE  -  paste this whole block into app.py
#   Where:  ABOVE the last two lines of the file (the  {"Dashboard": dashboard_tab, ...}[page]()  line)
#   Also do the 4 small edits listed in the setup guide (Part F): PAGES list, page dictionary,
#   pause banner on the dashboard, and the optional SLACK_WEBHOOK_URL secret.
# Needs nothing new in requirements.txt.
# ============================================================================
SLACK_WEBHOOK_URL = str(secret("SLACK_WEBHOOK_URL", "") or "").strip()                    # warnings channel (lets the app post pause notices)
SLACK_WEBHOOK_URL_CRITICAL = str(secret("SLACK_WEBHOOK_URL_CRITICAL", "") or "").strip()  # optional: critical channel


def slack_post(text):
    """Post to the warnings channel AND (if set) the critical channel.
    Returns None when everything was sent, otherwise a short reason why not."""
    if not SLACK_WEBHOOK_URL:
        return "SLACK_WEBHOOK_URL is not set in this app's secrets (app settings -> Secrets)"
    targets = [("warnings channel", SLACK_WEBHOOK_URL)]
    if SLACK_WEBHOOK_URL_CRITICAL and SLACK_WEBHOOK_URL_CRITICAL != SLACK_WEBHOOK_URL:
        targets.append(("critical channel", SLACK_WEBHOOK_URL_CRITICAL))
    problems = []
    for name, url in targets:
        try:
            r = requests.post(url, json={"text": text}, timeout=10)
            if not r.ok:
                problems.append(f"{name}: Slack answered {r.status_code}: {r.text[:100]}")
        except Exception as e:
            problems.append(f"{name}: could not reach Slack: {e}")
    return "; ".join(problems) or None


def update_rows(table, params, row):
    r = requests.patch(f"{SUPABASE_URL}/rest/v1/{table}",
                       headers=_headers({"Content-Type": "application/json", "Prefer": "return=minimal"}),
                       params=params, json=row, timeout=60)
    _check(r)


def _utc_now_z(offset_minutes=0):
    return (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=offset_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local_str(ts, fmt="%b %d %H:%M"):
    return pd.Timestamp(ts).tz_convert(DISPLAY_TZ).strftime(fmt)


def _dur(minutes):
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"


# ---- copy the light times to Supabase, where the alert checker can read them --
@st.cache_data(show_spinner=False)
def sync_light_schedule(plan):   # runs again whenever SETPOINT_PLAN is edited
    r = requests.post(f"{SUPABASE_URL}/rest/v1/light_schedule",
                      headers=_headers({"Content-Type": "application/json",
                                        "Prefer": "resolution=merge-duplicates,return=minimal"}),
                      params={"on_conflict": "month"}, timeout=30,
                      json=[{"month": m, "on_time": on, "off_time": off} for m, on, off in plan])
    _check(r)


# ---- pause banner (shown on the Dashboard to everyone) ----------------------
@st.cache_data(ttl=30, show_spinner=False)
def active_pauses():
    return select_all("alert_pauses", {"select": "*", "paused_until": f"gt.{_utc_now_z()}", "order": "paused_until.asc"})


def alert_pause_banner():
    try:
        rows = active_pauses()
    except Exception:
        return
    for r in rows:
        scope = "all sensors" if not r.get("sensors") else ", ".join(SENSORS.get(s, s) for s in r["sensors"])
        why = f" - {r['reason']}" if r.get("reason") else ""
        st.info(f"Alerts are paused until {_local_str(r['paused_until'], '%b %d %H:%M')} ({scope}){why}")


# ---- the page ----------------------------------------------------------------
def alerts_tab():
    if not IS_EDITOR:
        st.error("Editor access is required.")
        return
    st.subheader("Alerts")
    if st.session_state.get("flash_alerts"):
        st.success(st.session_state.pop("flash_alerts"))
    if st.session_state.get("flash_alerts_warn"):
        st.warning(st.session_state.pop("flash_alerts_warn"))
    st.text_input("Your name (saved with changes and shown in pause notices)", key="alert_user")
    t_status, t_pause, t_sp, t_thr, t_set, t_rec = st.tabs(
        ["Status", "Pause", "Setpoints", "Thresholds", "Timing & limits", "Recipients"])
    with t_status:
        _alerts_status()
    with t_pause:
        _alerts_pause()
    with t_sp:
        _alerts_setpoints()
    with t_thr:
        _alerts_thresholds()
    with t_set:
        _alerts_settings()
    with t_rec:
        _alerts_recipients()


def _done(msg, warn=None):
    st.session_state["flash_alerts"] = msg
    if warn:
        st.session_state["flash_alerts_warn"] = warn
    st.rerun()


def _settings_row():
    rows = select_all("alert_settings", {"select": "*"})
    return rows[0] if rows else {}


# -- Status -----------------------------------------------------------------
def _alerts_status():
    try:
        cfg = _settings_row()
        states = select_all("alert_state", {"select": "*", "order": "first_seen.asc"})
    except Exception as e:
        st.error(f"Could not load alert status (did you run alerts_setup.sql?): {e}")
        return
    if not cfg.get("alerts_enabled", True):
        st.warning("Alerts are switched OFF (master switch on the 'Timing & limits' tab).")
    last = cfg.get("last_run")
    if not last:
        st.warning("The checker has not run yet.")
    else:
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(last)
        msg = f"Checker last ran {fmt_age(age)} ago"
        if age > pd.Timedelta(minutes=20):
            st.error(msg + " - it should run every 5 minutes, check cron-job.org.")
        else:
            st.success(msg + ".")

    # Slack notices posted by this app (pause / resume). The checker has its own Slack setting in Supabase.
    if not SLACK_WEBHOOK_URL:
        st.warning("Pause / resume notices will NOT be posted to Slack: SLACK_WEBHOOK_URL is not set in this app's secrets.")
    elif not SLACK_WEBHOOK_URL_CRITICAL:
        st.info("Pause / resume notices go to one Slack channel only. To also post them to the critical channel, add "
                "SLACK_WEBHOOK_URL_CRITICAL to this app's secrets.")
    if st.button("Send a test message to Slack", key="slack_test"):
        err = slack_post("🧪 Test message from the dashboard app. Pause and resume notices will appear in this channel.")
        if err:
            st.error(f"Not sent: {err}")
        else:
            st.success("Sent - check the Slack channel(s).")

    st.markdown("**Room light warnings**")
    plan = SETPOINT_PLAN.get(f"{now_local_date():%Y-%m}")
    if not plan:
        st.warning("SETPOINT_PLAN has no light times for this month, so the room light is not being checked.")
    else:
        wig = int(cfg.get("light_wiggle_minutes", 60))
        w = pd.Timedelta(minutes=wig)
        on, off = _hm(plan[0]), _hm(plan[1])
        clock = lambda t: f"{int(t.total_seconds() // 3600) % 24:02d}:{int(t.total_seconds() // 60) % 60:02d}"
        st.info(f"This month the lights are planned ON at {plan[0]} and OFF at {plan[1]}. A warning is raised if the light is:\n"
                f"- ON between {clock(off + w)} and {clock(on - w)}\n"
                f"- OFF between {clock(on + w)} and {clock(off - w)}\n\n"
                f"A reading of {float(cfg.get('light_on_level', 0.5)):g} or higher counts as ON; anything lower counts as OFF, "
                f"so weaker spikes from room light or an opened enclosure are not treated as the lights being on. "
                f"Change this under Timing & limits.\n\n"
                f"Nothing is checked within {wig} min of a switch time. A wrong state becomes a warning after "
                f"{int(cfg.get('warn_minutes', 15))} min and critical after {int(cfg.get('escalate_minutes', 60))} min.")

    status = cfg.get("status") or {}
    st.markdown("**Setpoints in force right now**")
    sp = status.get("setpoints") or {}
    for key in ("Elevated", "Ambient"):
        s = sp.get(key)
        if not s:
            st.write(f"- {key}: none entered yet (Setpoints tab)")
        elif s.get("moving"):
            st.write(f"- {key}: changing toward **{s['target']:g} C**; the allowed centre band is now {s['lo']:g} to {s['hi']:g} C")
        else:
            st.write(f"- {key}: holding **{s['target']:g} C**")
    groups = status.get("groups") or {}
    if groups:
        st.markdown("**Limits being checked right now**")
        tbl = []
        for name, g in groups.items():
            g = g or {}
            f = lambda v: "off" if v is None else f"{v:g}"
            tbl.append({"Group": name, "Warn below": f(g.get("warn_low")), "Warn above": f(g.get("warn_high")),
                        "Critical below": f(g.get("crit_low")), "Critical above": f(g.get("crit_high")),
                        "Setpoint changing": "yes" if g.get("moving") else ""})
        st.dataframe(pd.DataFrame(tbl), hide_index=True, use_container_width=True)
        st.caption("Refreshed by the checker every 5 minutes, so a change you just saved can take a few minutes to show here.")

    st.markdown("**Open alerts**")
    if not states:
        st.caption("None.")
    for s in states:
        label = "Data uploader" if s["sensor"] == "uploader" else SENSORS.get(s["sensor"], s["sensor"])
        st.write(f"{'🔴' if s['level'] == 'critical' else '🟠'} **{s['level']}** - {s.get('detail') or label} "
                 f"(since {_local_str(s['first_seen'])})")


# -- Pause ------------------------------------------------------------------
def _alerts_pause():
    st.caption("Pausing stops alerts for the chosen sensors until the time you pick, then alerts come back ON by themselves. "
               "Readings taken while paused are ignored afterwards, so putting a probe back in the water won't trigger an alert straight away.")
    with st.form("pause_form"):
        mins = st.selectbox("Pause for", [15, 30, 60, 120, 480, 1440], index=1, format_func=_dur)
        which = st.multiselect("Sensors (leave empty to pause ALL sensors)", list(SENSORS), format_func=SENSORS.get)
        reason = st.text_input("Reason", value="Sampling")
        go = st.form_submit_button("Pause alerts")
    if go:
        try:
            who = st.session_state.get("alert_user") or None
            insert_row("alert_pauses", {"sensors": which or None, "paused_until": _utc_now_z(mins),
                                        "reason": reason or None, "created_by": who})
            active_pauses.clear()
            scope = "all sensors" if not which else ", ".join(SENSORS[s] for s in which)
            err = slack_post(f"⏸️ Alerts paused for {_dur(mins)} ({scope}){': ' + reason if reason else ''}"
                             f"{' - by ' + who if who else ''}.")
            _done(f"Alerts paused for {_dur(mins)}.", warn=f"The pause is active, but the Slack notice was NOT sent: {err}" if err else None)
        except Exception as e:
            st.error(str(e))
    st.markdown("**Active pauses**")
    try:
        rows = select_all("alert_pauses", {"select": "*", "paused_until": f"gt.{_utc_now_z()}", "order": "paused_until.asc"})
    except Exception as e:
        st.error(str(e))
        return
    if not rows:
        st.caption("None - alerts are on.")
    for r in rows:
        c = st.columns([4, 2, 2, 2])
        c[0].write("All sensors" if not r.get("sensors") else ", ".join(SENSORS.get(s, s) for s in r["sensors"]))
        c[1].write(f"until {_local_str(r['paused_until'])}")
        c[2].write(r.get("reason") or "")
        if c[3].button("Resume now", key=f"resume_{r['id']}"):
            try:
                update_rows("alert_pauses", {"id": f"eq.{r['id']}"}, {"paused_until": _utc_now_z(), "end_announced": True})
                active_pauses.clear()
                err = slack_post("▶️ Alert pause ended early. Alerts are active again.")
                _done("Alerts resumed.", warn=f"Alerts are on again, but the Slack notice was NOT sent: {err}" if err else None)
            except Exception as e:
                st.error(str(e))


# -- Setpoints --------------------------------------------------------------
def _plan_value(key, when):
    plan = SETPOINT_PLAN.get(f"{when:%Y-%m}")
    return None if not plan else float(plan[2] if key == "Ambient" else plan[3])


def _alerts_setpoints():
    st.caption("Enter what the system is ACTUALLY being taken to and when it really started, not what app.py's plan says. "
               "Temperature limits are measured from this. While a change is under way the allowed range stretches from the "
               "previous step to the current step (the water lags behind each step), then narrows to the target after the settling time.")
    try:
        status = (_settings_row().get("status") or {}).get("setpoints") or {}
        actions = select_all("setpoint_actions", {"select": "*", "order": "start_ts.desc", "limit": 12})
    except Exception as e:
        st.error(f"Could not load setpoints: {e}")
        return
    st.markdown("**Start a setpoint change**")
    c1, c2 = st.columns(2)
    key = c1.selectbox("Which setpoint", ["Elevated", "Ambient"], key="sp_key")
    held = (status.get(key) or {}).get("target")
    plan_now = _plan_value(key, now_local_date())
    to_val = c2.number_input("New target (C) - the value you can really hold", value=float(plan_now) if plan_now is not None else None,
                             step=0.5, placeholder="e.g. 10", key=f"sp_to_{key}",
                             help="Pre-filled from this month's plan in app.py. If the system can't reach the plan "
                                  "(chiller limit), enter the value it can actually hold.")
    from_val = c1.number_input("Currently holding (C)", value=float(held) if held is not None else None, step=0.5,
                               placeholder="blank = jump straight to the target", key=f"sp_from_{key}_{held}")
    d1, d2 = st.columns(2)
    sd = d1.date_input("Starts (date)", value=now_local_date(), key="sp_date",
                       help="Can be in the past if you started the change earlier and are only entering it now.")
    stime = d2.time_input("Starts (time)", value=pd.Timestamp.now(tz=DISPLAY_TZ).time().replace(second=0, microsecond=0), key="sp_time")
    e1, e2 = st.columns(2)
    steps = int(e1.number_input("Number of steps (4 = 25% of the change each step; 1 = immediate)", 1, 20, 4, key="sp_steps"))
    step_h = float(e2.number_input("Hours between steps", 1.0, 168.0, 24.0, step=1.0, key="sp_hours"))
    note = st.text_input("Note (optional)", key="sp_note", placeholder="e.g. waited until after sampling")
    if to_val is not None:
        start_local = pd.Timestamp(datetime.combine(sd, stime))
        f0 = from_val if from_val is not None else to_val
        prev = [{"Step": i, "Takes effect": (start_local + pd.Timedelta(hours=step_h * (i - 1))).strftime("%a %b %d %H:%M"),
                 "Value (C)": round(f0 + (to_val - f0) * i / steps, 2)} for i in range(1, steps + 1)]
        st.dataframe(pd.DataFrame(prev), hide_index=True, use_container_width=True)
    if st.button("Save setpoint change", key="sp_save"):
        if to_val is None:
            st.error("Enter the new target.")
        else:
            try:
                insert_row("setpoint_actions", {
                    "setpoint_key": key, "start_ts": local_to_utc(datetime.combine(sd, stime)).isoformat(),
                    "from_value": from_val, "to_value": to_val, "steps": steps, "step_hours": step_h,
                    "note": note or None, "created_by": st.session_state.get("alert_user") or None})
                _done("Setpoint change saved. The checker picks it up on its next run (within 5 minutes).")
            except Exception as e:
                st.error(str(e))

    st.markdown("**Recent setpoint changes**")
    if not actions:
        st.caption("None entered yet. Temperature groups can't be range-checked until you enter a setpoint for Elevated and for Ambient.")
    for a in actions:
        c = st.columns([2, 3, 3, 3, 1])
        c[0].write(a["setpoint_key"])
        c[1].write(f"from {_local_str(a['start_ts'], '%b %d %Y %H:%M')}")
        frm = "" if a.get("from_value") is None else f"{float(a['from_value']):g} -> "
        c[2].write(f"{frm}{float(a['to_value']):g} C in {a['steps']} step(s) / {float(a['step_hours']):g} h")
        c[3].write(a.get("note") or "")
        if c[4].button("Delete", key=f"del_sp_{a['id']}"):
            try:
                delete_rows("setpoint_actions", {"id": f"eq.{a['id']}"})
                _done("Deleted.")
            except Exception as e:
                st.error(str(e))


# -- Thresholds -------------------------------------------------------------
def _from_store(v, mode, low):
    if v is None:
        return None
    return abs(float(v)) if mode == "setpoint" else float(v)


def _to_store(x, mode, low):
    if x is None:
        return None
    return (-abs(x) if low else abs(x)) if mode == "setpoint" else float(x)


def _rule_editor(r, new=False):
    rid = r.get("id", "new")
    k = lambda n: f"alr_{rid}_{n}"
    name = st.text_input("Group name", value=r.get("group_name", ""), key=k("name"), disabled=not new)
    sensors = st.multiselect("Sensors in this group", [s for s in SENSORS if s != "light"], format_func=SENSORS.get,
                             default=[s for s in r.get("sensors", []) if s in SENSORS and s != "light"], key=k("sens"))
    stored_mode = r.get("mode", "setpoint")
    mode = st.radio("Limits are given as", ["setpoint", "absolute"], horizontal=True, key=k("mode"),
                    index=0 if stored_mode == "setpoint" else 1,
                    format_func=lambda m: "Distance from the setpoint in force" if m == "setpoint" else "Fixed values")
    sp_key = None
    if mode == "setpoint":
        sp_key = st.selectbox("Follows the setpoint", ["Elevated", "Ambient"], key=k("spkey"),
                              index=0 if r.get("setpoint_key", "Elevated") == "Elevated" else 1)
    co2_only = bool(sensors) and all(s.startswith("co2") for s in sensors)
    step, unit = (10.0, "ppm") if co2_only else (0.5, "C")
    if sensors == ["pressure"]:
        step, unit = 0.5, "psi"

    def num(label, field, low, col):
        v = _from_store(r.get(field), stored_mode, low)
        return col.number_input(label, value=v, step=step, placeholder="not checked", key=k(field))

    c1, c2 = st.columns(2)
    if mode == "setpoint":
        wl = num(f"Warning: below setpoint by ({unit})", "warn_low", True, c1)
        wh = num(f"Warning: above setpoint by ({unit})", "warn_high", False, c2)
        cl = num(f"Critical: below setpoint by ({unit})", "crit_low", True, c1)
        ch = num(f"Critical: above setpoint by ({unit})", "crit_high", False, c2)
    else:
        wl = num(f"Warning: below ({unit})", "warn_low", True, c1)
        wh = num(f"Warning: above ({unit})", "warn_high", False, c2)
        cl = num(f"Critical: below ({unit})", "crit_low", True, c1)
        ch = num(f"Critical: above ({unit})", "crit_high", False, c2)
    st.caption("Leave a box empty to not check that limit. If you switch between the two styles, re-check the numbers.")
    when = None
    if st.checkbox("Start on a later date instead of right away", key=k("sched")):
        d = st.date_input("Start date (midnight, local time)", value=now_local_date(), key=k("start"))
        when = local_to_utc(datetime.combine(d, time(0, 0))).isoformat()
    row = lambda active: {
        "group_name": name.strip(), "sensors": sensors, "mode": mode, "setpoint_key": sp_key,
        "warn_low": _to_store(wl, mode, True), "warn_high": _to_store(wh, mode, False),
        "crit_low": _to_store(cl, mode, True), "crit_high": _to_store(ch, mode, False),
        "active": active, "effective_from": when or _utc_now_z(),
        "created_by": st.session_state.get("alert_user") or None}
    b1, b2 = st.columns([1, 1])
    if b1.button("Add group" if new else "Save", key=k("save")):
        if not name.strip() or not sensors:
            st.error("Give the group a name and at least one sensor.")
        else:
            try:
                insert_row("alert_rules", row(True))
                _done("Saved. The checker uses it from its next run.")
            except Exception as e:
                st.error(str(e))
    if not new and b2.button("Remove group", key=k("del")):
        try:
            insert_row("alert_rules", row(False))
            _done("Group removed (its history is kept).")
        except Exception as e:
            st.error(str(e))


def _alerts_thresholds():
    st.caption("The room light is not listed here: it is checked against the light times in SETPOINT_PLAN.")
    st.caption("Temperature groups: limits are measured from the setpoint in force (set on the Setpoints tab), so they follow "
               "each step of a transition automatically. CO2 groups: fixed values. Each save is kept as history.")
    try:
        rules = select_all("alert_rules_current", {"select": "*", "order": "group_name.asc"})
    except Exception as e:
        st.error(f"Could not load thresholds: {e}")
        return
    for r in [x for x in rules if x.get("active", True)]:
        with st.expander(r["group_name"]):
            _rule_editor(r)
    with st.expander("Add a new sensor group"):
        _rule_editor({}, new=True)


# -- Timing & limits --------------------------------------------------------
def _alerts_settings():
    try:
        cfg = _settings_row()
    except Exception as e:
        st.error(str(e))
        return
    with st.form("alert_settings_form"):
        enabled = st.checkbox("Alerts enabled (master switch)", value=bool(cfg.get("alerts_enabled", True)))
        a, b = st.columns(2)
        warn = a.number_input("Warning after being outside the warning limits for (min)", 1, 720, int(cfg.get("warn_minutes", 15)))
        crit = b.number_input("Critical after being outside the critical limits for (min)", 1, 720, int(cfg.get("crit_minutes", 10)))
        esc = a.number_input("A warning that lasts this long becomes critical (min)", 5, 2880, int(cfg.get("escalate_minutes", 60)))
        nod = b.number_input("Sensor with no readings for (min)", 5, 2880, int(cfg.get("no_data_minutes", 60)))
        upl = a.number_input("Uploader sent nothing at all for (min)", 5, 2880, int(cfg.get("uploader_down_minutes", 60)))
        rem = b.number_input("Repeat unresolved CRITICAL alerts every (hours, 0 = never)", 0, 72, int(cfg.get("reminder_hours", 6)))
        settle = a.number_input("Settling time after the LAST step of a setpoint change (hours)", 0, 96, int(cfg.get("settle_hours", 12)),
                                help="After the final step, the allowed band stays wide for this long while the water catches up.")
        wiggle = b.number_input("Light: ignore this long either side of each switch time (min)", 0, 240,
                                int(cfg.get("light_wiggle_minutes", 60)))
        light_level = a.number_input("Light: a reading at or above this counts as ON", 0.05, 1.0,
                                     float(cfg.get("light_on_level", 0.5)), step=0.05)
        st.markdown("**Implausible readings** (treated as a sensor fault, not as a real temperature / CO2 value)")
        c, d = st.columns(2)
        tmin = c.number_input("Temperature below (C)", value=float(cfg.get("temp_fault_min", 0)), step=1.0)
        tmax = d.number_input("Temperature above (C)", value=float(cfg.get("temp_fault_max", 70)), step=1.0)
        cmin = c.number_input("CO2 below (ppm)", value=float(cfg.get("co2_fault_min", 0)), step=10.0)
        cmax = d.number_input("CO2 above (ppm)", value=float(cfg.get("co2_fault_max", 10000)), step=100.0)
        go = st.form_submit_button("Save")
    if go:
        try:
            update_rows("alert_settings", {"id": "eq.1"}, {
                "alerts_enabled": enabled, "warn_minutes": int(warn), "crit_minutes": int(crit), "escalate_minutes": int(esc),
                "no_data_minutes": int(nod), "uploader_down_minutes": int(upl), "reminder_hours": int(rem),
                "settle_hours": int(settle), "temp_fault_min": tmin, "temp_fault_max": tmax,
                "co2_fault_min": cmin, "co2_fault_max": cmax, "light_wiggle_minutes": int(wiggle), "light_on_level": float(light_level), "updated_at": _utc_now_z()})
            _done("Saved.")
        except Exception as e:
            st.error(str(e))


# -- Recipients -------------------------------------------------------------
def _alerts_recipients():
    st.caption("'Warnings and critical' people get every email alert. 'Critical only' people get only critical ones. "
               "Slack posts everything to the alerts channel regardless.")
    with st.form("add_recipient", clear_on_submit=True):
        a, b, c = st.columns(3)
        nm = a.text_input("Name")
        em = b.text_input("Email")
        rc = c.selectbox("Receives", ["all", "critical"],
                         format_func=lambda x: "Warnings and critical" if x == "all" else "Critical only")
        go = st.form_submit_button("Add recipient")
    if go:
        if not nm.strip() or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", em.strip()):
            st.error("Enter a name and a valid email address.")
        else:
            try:
                insert_row("alert_recipients", {"name": nm.strip(), "email": em.strip().lower(), "receives": rc})
                _done("Recipient added.")
            except Exception as e:
                st.error(str(e))
    try:
        rows = select_all("alert_recipients", {"select": "*", "order": "name.asc"})
    except Exception as e:
        st.error(str(e))
        return
    if not rows:
        st.warning("No recipients yet: nobody will get emails until you add someone.")
    for r in rows:
        c = st.columns([2, 3, 2, 1, 1])
        c[0].write(r["name"])
        c[1].write(r["email"])
        c[2].write("Warnings and critical" if r["receives"] == "all" else "Critical only")
        if c[3].button("Turn off" if r["active"] else "Turn on", key=f"rec_t_{r['id']}"):
            try:
                update_rows("alert_recipients", {"id": f"eq.{r['id']}"}, {"active": not r["active"]})
                _done("Updated.")
            except Exception as e:
                st.error(str(e))
        if c[4].button("Delete", key=f"rec_d_{r['id']}"):
            try:
                delete_rows("alert_recipients", {"id": f"eq.{r['id']}"})
                _done("Deleted.")
            except Exception as e:
                st.error(str(e))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
{"Dashboard": dashboard_tab, "Enter data": entry_tab, "Manual data": manual_tab, "Sample inventory": samples_tab, "Current balances": balances_page,
 "Observations": observations_tab, "Photos": photos_tab, "Sensor exclusions": exclusions_tab, "Alerts": alerts_tab}[page]()
