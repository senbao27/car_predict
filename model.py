import glob, json, joblib, pandas as pd, numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

INPUT_PATTERN = "./on-street-parking-bay-sensors*.xlsx"
MODEL_PATH = "./parking_timeonly_model.pkl"
META_PATH = "./parking_timeonly_meta.json"
LOCAL_TZ = "Australia/Melbourne"

def read_any_excel(path):
    df = pd.read_excel(path)
    cols = [str(c).strip().lower() for c in df.columns]
    if set(cols) >= {"status_timestamp","zone_number","status_description"}:
        df.columns = cols
        return df[["status_timestamp","zone_number","status_description"]]

    df = df.rename(columns={df.columns[0]:"status_timestamp", df.columns[1]:"zone_number", df.columns[2]:"status_description"})
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df[["status_timestamp","zone_number","status_description"]]

def build_timeonly_features(df):

    ts = pd.to_datetime(df["status_timestamp"], errors="coerce", utc=True).dt.tz_convert(LOCAL_TZ)

    m = ts.isna()
    if m.any():
        ts2 = pd.to_datetime(df.loc[m, "status_timestamp"], errors="coerce")
        ts.loc[m] = ts2.dt.tz_localize(LOCAL_TZ, nonexistent="shift_forward", ambiguous="NaT")
    # minute_of_day
    dt = ts.dt.tz_localize(None)
    minute_of_day = (dt.dt.hour * 60 + dt.dt.minute).astype("Int64")

    df = df.assign(minute_of_day=minute_of_day)
    df = df.dropna(subset=["minute_of_day","zone_number"])
    df["zone_number"] = df["zone_number"].astype(int)

    # label
    ymap = {"Unoccupied":1, "Present":0}
    df["status_description"] = df["status_description"].astype(str).str.strip().str.title()
    df = df[df["status_description"].isin(ymap.keys())].copy()
    df["y"] = df["status_description"].map(ymap)

    # circular encoding
    rad = 2 * np.pi * df["minute_of_day"].astype(int) / 1440.0
    df["sin_time"] = np.sin(rad)
    df["cos_time"] = np.cos(rad)

    return df[["sin_time","cos_time","zone_number","y"]]

def main():
    files = sorted(glob.glob(INPUT_PATTERN))
    if not files:
        raise FileNotFoundError(f"No files matched {INPUT_PATTERN}")
    frames = [read_any_excel(p) for p in files]
    raw = pd.concat(frames, ignore_index=True)

    data = build_timeonly_features(raw)
    X = data[["sin_time","cos_time","zone_number"]]
    y = data["y"].values

    pre = ColumnTransformer([
        ("num", "passthrough", ["sin_time","cos_time"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["zone_number"])
    ])

    clf = LogisticRegression(max_iter=2000)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X, y)

    joblib.dump(pipe, MODEL_PATH)
    with open(META_PATH, "w") as f:
        json.dump({"local_tz": LOCAL_TZ}, f, indent=2)
    print(f"Saved: {MODEL_PATH}, {META_PATH}")
    print("Classes:", dict(zip([0,1], ["Occupied","Unoccupied"])))

if __name__ == "__main__":
    main()
