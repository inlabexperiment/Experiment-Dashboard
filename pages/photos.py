"""
Streamlit page: aquaria photo browser (Google Drive or local folder).

Put in your app's `pages/` folder. Needs in the repo: photo_log.csv, metadata.csv,
observations.csv (date, aquaria_id, observation).

Secrets (.streamlit/secrets.toml / Community Cloud secrets):
    DRIVE_PHOTO_FOLDER_ID = "<id of the Drive folder holding the renamed photos>"
    SERVICE_ACCOUNT_KEY   = "gcp_service_account"   # name of your existing secrets section (optional)
If DRIVE_PHOTO_FOLDER_ID is not set, photos are read from the local folder PHOTO_DIR instead.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st

def secret(key, default=""):
    """st.secrets.get, but tolerant of there being no secrets file at all (local runs)."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


LOG_CSV = secret("PHOTO_LOG", "photo_log.csv")
META_CSV = secret("METADATA", "metadata.csv")
OBS_CSV = secret("OBSERVATIONS", "observations.csv")
PHOTO_DIR = Path(secret("PHOTO_DIR", "renamed_small"))
FOLDER_ID = secret("DRIVE_PHOTO_FOLDER_ID", "")
PER_PAGE = 24
MAX_CACHED_IMAGES = 300        # ~250 KB each -> well under Community Cloud memory limits

st.title("Aquaria photos")


# ----------------------------------------------------------------- Drive access
@st.cache_resource
def drive_session():
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account
    key = secret("SERVICE_ACCOUNT_KEY", "gcp_service_account")
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets[key]), scopes=["https://www.googleapis.com/auth/drive.readonly"])
    return AuthorizedSession(creds)


def list_drive_folder(session, folder_id):
    """{filename: file_id} for every file in the folder (handles >1000 files)."""
    out, token = {}, None
    while True:
        params = {"q": f"'{folder_id}' in parents and trashed=false",
                  "fields": "nextPageToken, files(id,name)", "pageSize": 1000,
                  "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        if token:
            params["pageToken"] = token
        r = session.get("https://www.googleapis.com/drive/v3/files", params=params, timeout=30)
        r.raise_for_status()
        j = r.json()
        out.update({f["name"]: f["id"] for f in j.get("files", [])})
        token = j.get("nextPageToken")
        if not token:
            return out


@st.cache_data(ttl=600, show_spinner="Listing photos in Drive...")
def drive_index():
    return list_drive_folder(drive_session(), FOLDER_ID)


@st.cache_resource
def image_cache():
    return {}


def _download(session, file_id):
    r = session.get(f"https://www.googleapis.com/drive/v3/files/{file_id}",
                    params={"alt": "media", "supportsAllDrives": "true"}, timeout=60)
    r.raise_for_status()
    return r.content


def get_images(names):
    """name -> bytes (Drive, fetched in parallel and cached) or path (local)."""
    if not FOLDER_ID:
        return {n: str(PHOTO_DIR / n) for n in names if (PHOTO_DIR / n).exists()}
    index, cache, session = drive_index(), image_cache(), drive_session()
    todo = [n for n in names if n in index and n not in cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for n, data in zip(todo, ex.map(lambda n: _download(session, index[n]), todo)):
                cache[n] = data
        while len(cache) > MAX_CACHED_IMAGES:          # evict oldest
            cache.pop(next(iter(cache)))
    return {n: cache[n] for n in names if n in cache}


# ---------------------------------------------------------------------- data
@st.cache_data(ttl=60)
def load():
    meta = pd.read_csv(META_CSV, encoding="utf-8-sig")
    meta["Aquaria ID"] = meta["Aquaria ID"].str.strip().str.upper()
    log = pd.read_csv(LOG_CSV, dtype=str).fillna("")
    log = log[(log["new_name"] != "")].copy()
    log["date"] = pd.to_datetime(log["date"])
    log["week"] = log["date"].dt.to_period("W-SUN").dt.start_time
    df = log.merge(meta, left_on="aquaria_id", right_on="Aquaria ID", how="left")
    obs = pd.DataFrame(columns=["date", "aquaria_id", "observation", "week"])
    if Path(OBS_CSV).exists():
        obs = pd.read_csv(OBS_CSV, dtype=str).fillna("")
        obs["date"] = pd.to_datetime(obs["date"])
        obs["aquaria_id"] = obs["aquaria_id"].str.strip().str.upper()
        obs["week"] = obs["date"].dt.to_period("W-SUN").dt.start_time
    return df, obs


if st.button("Reload photo list"):
    st.cache_data.clear()

df, obs = load()
if df.empty:
    st.info("No renamed photos in the log yet.")
    st.stop()

view = st.radio("View", ["One date, all aquaria", "One aquarium over time", "Group over time"],
                horizontal=True)


def obs_for(aid, week):
    return obs[(obs["aquaria_id"] == aid) & (obs["week"] == week)]["observation"].tolist()


def cap(r):
    return f"{r.aquaria_id} · {r.Contents} {r.Replicate} · {r.date:%Y-%m-%d} · {r.photo_type}"


def show(sub, key):
    """Paginated grid: only the current page's images are fetched."""
    sub = sub.sort_values(["date", "aquaria_id", "new_name"]).reset_index(drop=True)
    pages = max(1, -(-len(sub) // PER_PAGE))
    pg = st.number_input("Page", 1, pages, 1, key=key) if pages > 1 else 1
    st.caption(f"{len(sub)} photos")
    chunk = sub.iloc[(pg - 1) * PER_PAGE: pg * PER_PAGE]
    imgs = get_images(chunk["new_name"].tolist())
    cols = st.columns(4)
    for i, r in chunk.iterrows():
        with cols[i % 4]:
            if r.new_name in imgs:
                st.image(imgs[r.new_name], caption=cap(r), width="stretch")
            else:
                st.warning(f"Not found: {r.new_name}")
            for o in obs_for(r.aquaria_id, r.week):
                st.info(f"📝 {o}")


all_types = sorted(df["photo_type"].unique())

if view == "One date, all aquaria":
    d = st.selectbox("Date", sorted(df["date"].dt.date.unique(), reverse=True))
    sub = df[df["date"].dt.date == d]
    t = st.multiselect("Photo type", all_types, default=all_types)
    tr = st.multiselect("Treatment", sorted(sub["Device Treatment"].dropna().unique()))
    sub = sub[sub["photo_type"].isin(t)]
    if tr:
        sub = sub[sub["Device Treatment"].isin(tr)]
    show(sub, "p1")

elif view == "One aquarium over time":
    a = st.selectbox("Aquarium", sorted(df["aquaria_id"].unique()))
    sub = df[df["aquaria_id"] == a]
    st.write(f"**{sub.iloc[0]['Total ID']}** · {sub.iloc[0]['Device Treatment']}")
    t = st.multiselect("Photo type", all_types, default=all_types)
    show(sub[sub["photo_type"].isin(t)], "p2")

else:
    c1, c2, c3 = st.columns(3)
    tr = c1.multiselect("Treatment", sorted(df["Device Treatment"].dropna().unique()))
    ct = c2.multiselect("Contents", sorted(df["Contents"].dropna().unique()))
    rp = c3.multiselect("Replicate", sorted(df["Replicate"].dropna().unique()))
    sub = df
    if tr: sub = sub[sub["Device Treatment"].isin(tr)]
    if ct: sub = sub[sub["Contents"].isin(ct)]
    if rp: sub = sub[sub["Replicate"].isin(rp)]
    show(sub, "p3")
