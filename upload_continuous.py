"""
upload_continuous.py

Reads the LabVIEW CSV (read-only), finds rows newer than what is already in
Supabase, and uploads them. Raw values are stored as-is; cleaning happens later
in the dashboard.

Drive mode (no install on the LabVIEW PC): instead of CSV_PATH, set GDRIVE_FILE_ID and
GOOGLE_SERVICE_ACCOUNT_JSON (see the GitHub Actions workflow, upload.yml).

Install once:  pip install -r requirements.txt   (pandas, requests, google-auth)
Run:           python upload_continuous.py
"""
import json
import logging
import os
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent


def load_env(path):
    """Tiny .env reader so Task Scheduler doesn't need environment variables."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env(HERE / ".env")

SUPABASE_URL = os.environ["SUPABASE_URL"].strip().rstrip("/")
SERVICE_KEY = os.environ["SUPABASE_SERVICE_KEY"].strip()
CSV_PATH = os.environ.get("CSV_PATH")                  # local file mode (LabVIEW PC), OR
GDRIVE_FILE_ID = os.environ.get("GDRIVE_FILE_ID")      # Google Drive mode (no install on LabVIEW PC)
SERVICE_ACCOUNT_JSON = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")  # full contents of the JSON key
LOGGER_TZ = os.environ.get("LOGGER_TZ", "America/New_York")  # timezone of the LabVIEW PC clock

TABLE = "continuous"
BATCH = 2000
OVERLAP = pd.Timedelta(days=1)   # re-send the last day each run; duplicates are ignored
STALE_AFTER = pd.Timedelta(hours=2)

# The CSV has no header, so names are assigned here. Its layout has changed over time, so each row is matched to
# a layout by how many fields it has (LAYOUTS below). Only the columns in VALUE_COLS are uploaded.
# CO2 columns are assumed to be in ascending device order (2, 4, 5, 7).
TEMP_COLS = [f"temp_{i}c" for i in range(1, 9)]
CO2_COLS = [f"co2_{d}c" for d in (2, 4, 5, 7)]
SENSOR_COLS = ["light", "pressure"]                    # new sensors: need matching columns in the Supabase table
# light = calibrated 0 (off) to 1 (on); pressure = calibrated gauge pressure in psi.
VALUE_COLS = TEMP_COLS + CO2_COLS + SENSOR_COLS        # what gets uploaded
COLUMNS = ["date", "time"] + VALUE_COLS

# Raw voltages and spare inputs are in the file but not uploaded. Add a name to VALUE_COLS (and a column to the
# Supabase table) if you ever want one in the database.
VOLT_TEMP_COLS = [f"volt_t{i}" for i in range(1, 9)]
VOLT_CO2_COLS = [f"volt_co2_{d}" for d in (2, 4, 5, 7)]
EXTRA_COLS = [f"extra_{i}" for i in range(1, 5)]
FRONT = ["date", "time"] + TEMP_COLS + CO2_COLS         # always the first 14 fields
VOLTS = VOLT_TEMP_COLS + VOLT_CO2_COLS + EXTRA_COLS     # 16 fields

# Number of fields in the row -> its column names.
# The calibrated light and pressure values sit right after CO2 (like a 5th and 6th CO2 sensor); their raw voltages
# replaced extra_1 and extra_2 at the end of the row.
VOLTS_NEW = VOLT_TEMP_COLS + VOLT_CO2_COLS + ["volt_light", "volt_pressure", "extra_3", "extra_4"]
LAYOUTS = {
    14: FRONT,                                          # until 27 Oct 2026: converted values only
    30: FRONT + VOLTS,                                  # raw voltages + extras added
    31: FRONT + ["light"] + VOLTS,                      # 21 Dec 2026, one test row while wiring in the sensors
    32: FRONT + ["light", "pressure"] + VOLTS_NEW,      # 21 Dec 2026 onward
}
# Light and pressure were being wired in and tested before this time (logger clock); readings before it are not
# calibrated, so they are not uploaded.
SENSORS_CALIBRATED_FROM = pd.Timestamp("2026-12-21 13:32")
MAX_FIELDS = 60

HEADERS = {"apikey": SERVICE_KEY}
if SERVICE_KEY.count(".") == 2:  # legacy JWT-style key (starts with "eyJ"); new sb_secret_ keys aren't JWTs
    HEADERS["Authorization"] = f"Bearer {SERVICE_KEY}"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(HERE / "uploader.log"), logging.StreamHandler()],
)
log = logging.getLogger("uploader")


try:  # google-auth is only installed for Drive mode
    from google.auth.exceptions import TransportError as _GoogleTransportError
except ImportError:
    _GoogleTransportError = OSError

RETRY_STATUS = {429, 500, 502, 503, 504}   # temporary server-side problems worth trying again


def request_with_retry(send, what, tries=4):
    """Run send() (a function that makes one HTTP request and returns the response).
    Network errors and temporary HTTP errors (429/5xx) are retried after 5, 15 and 45 seconds.
    After the last try the final response is returned (so the caller's normal error handling runs)
    or the final network error is raised."""
    for attempt in range(1, tries + 1):
        resp, error = None, None
        try:
            resp = send()
            if resp.status_code not in RETRY_STATUS:
                return resp
            problem = f"HTTP {resp.status_code}"
        except (requests.exceptions.RequestException, _GoogleTransportError, OSError) as e:
            error, problem = e, repr(e)
        if attempt == tries:
            if resp is not None:
                return resp
            raise error
        wait = 5 * 3 ** (attempt - 1)
        log.warning("%s: %s - retrying in %ds (try %d of %d)", what, problem, wait, attempt, tries)
        time.sleep(wait)


def read_text_with_retry(path, tries=3):
    for attempt in range(tries):
        try:
            return Path(path).read_text(errors="replace")
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(5)


def fetch_drive_text():
    """Download the logger CSV from Google Drive using a service account (read-only)."""
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    creds = service_account.Credentials.from_service_account_info(
        json.loads(SERVICE_ACCOUNT_JSON),
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    session = AuthorizedSession(creds)
    base = f"https://www.googleapis.com/drive/v3/files/{GDRIVE_FILE_ID}"
    meta = request_with_retry(lambda: session.get(
        base,
        params={"fields": "name,mimeType,modifiedTime,size", "supportsAllDrives": "true"},
        timeout=60,
    ), "Drive file info")
    meta.raise_for_status()
    meta = meta.json()
    log.info("Drive file '%s' modified %s (%s bytes)", meta["name"], meta["modifiedTime"], meta.get("size"))
    r = request_with_retry(lambda: session.get(
        base, params={"alt": "media", "supportsAllDrives": "true"}, timeout=300), "Drive download")
    r.raise_for_status()
    return r.content.decode("utf-8-sig", errors="replace")


def read_logger_csv(path):
    text = fetch_drive_text() if GDRIVE_FILE_ID else read_text_with_retry(path)
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]  # last line may be mid-write by LabVIEW; next run picks it up
    if not lines:
        return pd.DataFrame(columns=COLUMNS)
    delim = "\t" if "\t" in lines[0] else ","
    raw = pd.read_csv(
        StringIO("".join(lines)),
        header=None,
        names=range(MAX_FIELDS),
        sep=delim,
        on_bad_lines="skip",
        dtype=str,
    )
    # Fields in each row = position of its last non-empty field (rows are padded with blanks to MAX_FIELDS).
    filled = raw.notna().to_numpy()
    width = pd.Series(MAX_FIELDS - filled[:, ::-1].argmax(axis=1), index=raw.index)
    parts = []
    for w, rows in raw.groupby(width):
        names = LAYOUTS.get(w)
        if names is None:
            log.warning("%d rows have %d fields, which matches no known layout: only the first 14 columns "
                        "(temperature and CO2) are used for them - update LAYOUTS", len(rows), w)
            names = FRONT[:w]
        part = rows.iloc[:, :len(names)]
        part.columns = names
        parts.append(part)
    df = pd.concat(parts).sort_index()
    return df.reindex(columns=COLUMNS)


def to_utc(naive):
    """Local logger time -> UTC, handling the repeated hour when clocks fall back."""
    idx = pd.DatetimeIndex(naive)
    utc = idx.tz_localize(LOGGER_TZ, ambiguous="NaT", nonexistent="shift_forward")
    amb = np.asarray(utc.isna())
    if amb.any():
        # Ambiguous times: the first pass through the hour is DST, the pass after
        # the clock jumps backward is standard time. Rows are in file order.
        dst = np.ones(len(idx), dtype=bool)
        past_fold = False
        prev = None
        for i, t in enumerate(idx):
            if amb[i]:
                if prev is not None and t < prev:
                    past_fold = True
                dst[i] = not past_fold
            else:
                past_fold = False
            prev = t
        utc = idx.tz_localize(LOGGER_TZ, ambiguous=dst, nonexistent="shift_forward")
    return utc.tz_convert("UTC")


def prepare(df):
    n_raw = len(df)
    stamp = df["date"].str.strip() + " " + df["time"].str.strip()
    df["naive"] = pd.to_datetime(stamp, format="%m/%d/%Y %I:%M %p", errors="coerce")
    df = df.dropna(subset=["naive"]).copy()
    df.loc[df["naive"] < SENSORS_CALIBRATED_FROM, SENSOR_COLS] = np.nan
    if n_raw and len(df) < 0.99 * n_raw:
        log.warning("%d of %d rows had unreadable timestamps and were skipped", n_raw - len(df), n_raw)

    for c in VALUE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[VALUE_COLS] = df[VALUE_COLS].replace([np.inf, -np.inf], np.nan)

    df["ts"] = to_utc(df["naive"]).to_series(index=df.index)
    df = df.dropna(subset=["ts"])
    df = df.sort_values("ts").drop_duplicates("ts", keep="last")
    return df[["ts"] + VALUE_COLS]


def check(r):
    """Like raise_for_status, but logs Supabase's explanation first."""
    if not r.ok:
        log.error("Supabase said %s: %s", r.status_code, r.text[:500])
    r.raise_for_status()


def latest_ts_in_db():
    r = request_with_retry(lambda: requests.get(
        f"{SUPABASE_URL}/rest/v1/{TABLE}",
        headers=HEADERS,
        params={"select": "ts", "order": "ts.desc", "limit": 1},
        timeout=30,
    ), "Supabase latest timestamp")
    check(r)
    rows = r.json()
    return pd.Timestamp(rows[0]["ts"]) if rows else None


def upload(df):
    out = df.copy()
    out["ts"] = out["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out = out.astype(object).where(df.notna(), None)  # NaN -> null (JSON has no NaN)
    rows = out.to_dict("records")
    headers = {**HEADERS, "Content-Type": "application/json",
               "Prefer": "resolution=ignore-duplicates,return=minimal"}
    for i in range(0, len(rows), BATCH):
        # Safe to retry: rows that already exist are ignored, never duplicated.
        r = request_with_retry(lambda: requests.post(
            f"{SUPABASE_URL}/rest/v1/{TABLE}",
            headers=headers,
            params={"on_conflict": "ts"},
            data=json.dumps(rows[i:i + BATCH]),
            timeout=120,
        ), f"Supabase upload rows {i + 1}-{min(i + BATCH, len(rows))}")
        check(r)
        log.info("uploaded rows %d-%d of %d", i + 1, min(i + BATCH, len(rows)), len(rows))


def main():
    df = prepare(read_logger_csv(CSV_PATH))
    if df.empty:
        log.info("no valid rows in file")
        return
    newest = df["ts"].max()
    if pd.Timestamp.now(tz="UTC") - newest > STALE_AFTER:
        log.warning("newest row in file is %s UTC - is the logger running?", newest)

    latest = latest_ts_in_db()
    if latest is not None:
        df = df[df["ts"] > latest - OVERLAP]
    if df.empty:
        log.info("nothing new to upload")
        return
    log.info("uploading %d rows (%s to %s UTC)", len(df), df["ts"].min(), df["ts"].max())
    upload(df)
    log.info("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("upload failed")
        sys.exit(1)
