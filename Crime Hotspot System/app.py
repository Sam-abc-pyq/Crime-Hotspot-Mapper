# app.py

from flask import Flask, render_template, request, redirect, url_for, send_file
import os
import io
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import json
import folium
from folium.plugins import HeatMap
from sklearn.linear_model import LinearRegression

import subprocess
import tempfile
from werkzeug.utils import secure_filename

import threading
import subprocess
import shlex
import time
from flask import jsonify



app = Flask(__name__)

MODEL_FILE = "models/crime_model.pkl"
DEFAULT_DATA_FILE = "data/sample_crime.csv"
CURRENT_UPLOAD_FILE = "data/current_upload.csv"
DB_FILE = "crime.db"


def make_json_safe(obj):
    # recursively convert numpy types -> native Python and arrays -> lists
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # fallback: return as‑is (or str if still not JSON-serializable)
    try:
        import json
        json.dumps(obj)
        return obj
    except Exception:
        return str(obj)


# ----------------- DB helpers -----------------

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def store_in_db(df: pd.DataFrame):
    os.makedirs(os.path.dirname(DB_FILE) or ".", exist_ok=True)
    conn = get_db_connection()
    # Normalize columns a bit
    cols = df.columns.str.lower()
    df.columns = cols

    # Ensure basic columns exist
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        raise ValueError("Dataset must have a 'date' column.")

    # Write whole df to 'crimes' table
    df.to_sql("crimes", conn, if_exists="replace", index=False)
    conn.close()

# ----------------- Model loading -----------------

def load_model():
    if not os.path.exists(MODEL_FILE):
        print("WARNING: Model file not found. Run train_model.py first.")
        return None, None
    obj = joblib.load(MODEL_FILE)
    return obj.get("model"), obj.get("kmeans")

model, kmeans = load_model()

# ----------------- Data loading -----------------

def load_current_data():
    path = CURRENT_UPLOAD_FILE if os.path.exists(CURRENT_UPLOAD_FILE) else DEFAULT_DATA_FILE
    if not os.path.exists(path):
        raise FileNotFoundError("No data file found. Upload a CSV or create data/sample_crime.csv")
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df

# ----------------- Transformation helper -----------------

def transform_dataframe(df: pd.DataFrame):
    """
    Clean and standardize an uploaded crime CSV.
    - Normalizes column names to lowercase
    - Maps alternative names (lat/long, crime head, etc.)
    - Parses dates
    - Drops invalid rows
    Returns: cleaned_df, summary_dict
    """
    summary = {}
    df = df.copy()

    # Track original shape
    summary["original_rows"] = len(df)

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Map common alternative names → standard names
    rename_map = {
        "crime head": "crime_type",
        "crime_head": "crime_type",
        "crimetype": "crime_type",
        "offence": "crime_type",
        "offense": "crime_type",
        "type": "crime_type",

        "lat": "latitude",
        "latitude": "latitude",

        "lon": "longitude",
        "long": "longitude",
        "lng": "longitude",
        "longitude": "longitude",

        "state/ut": "state",
        "state_ut": "state",
        "ut": "state",

        "datetime": "date",
        "timestamp": "date",
        "incident_date": "date"
    }

    # Apply rename map
    for col in list(df.columns):
        if col in rename_map:
            df = df.rename(columns={col: rename_map[col]})

    required = ["date", "latitude", "longitude", "crime_type"]
    warnings = []

    # Check required columns
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after transformation: {missing}")

    # Convert and clean date
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Convert lat/long to numeric
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Drop rows with invalid core fields
    before_clean = len(df)
    df = df.dropna(subset=["date", "latitude", "longitude", "crime_type"])
    after_clean = len(df)

    summary["cleaned_rows"] = after_clean
    summary["dropped_rows"] = before_clean - after_clean

    if summary["dropped_rows"] > 0:
        warnings.append(f"Dropped {summary['dropped_rows']} rows with invalid date/latitude/longitude/crime_type.")

    summary["final_columns"] = list(df.columns)
    summary["warnings"] = warnings

    return df, summary

# ----------------- Forecast helper -----------------

def build_monthly_forecast(df: pd.DataFrame, periods: int = 6):
    """
    Slightly smarter forecast:
      - aggregates monthly counts
      - keeps only the last 24 months (if available)
      - smooths with a 3-month rolling mean
      - fits a linear trend on the smoothed series
    Returns:
      hist_labels, hist_values, forecast_labels, forecast_values
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    monthly = df.resample("M", on="date").size().reset_index(name="count")

    if monthly.empty:
        return [], [], [], []

    # Keep at most last 24 months to avoid ancient data dominating
    monthly = monthly.tail(24)

    # Smooth a bit so the line doesn’t jump like crazy
    monthly["count_smooth"] = (
        monthly["count"]
        .rolling(3, min_periods=1)
        .mean()
    )

    # If we still don’t have enough points, just show history, no forecast
    if len(monthly) < 3:
        hist_labels = monthly["date"].dt.strftime("%Y-%m").tolist()
        hist_values = monthly["count"].tolist()
        return hist_labels, hist_values, [], []

    # Linear regression on smoothed series
    monthly["t"] = np.arange(len(monthly))
    X = monthly[["t"]]
    y = monthly["count_smooth"]

    lr = LinearRegression()
    lr.fit(X, y)

    last_t = monthly["t"].iloc[-1]
    future_t = np.arange(last_t + 1, last_t + 1 + periods)
    future_counts = lr.predict(future_t.reshape(-1, 1))

    last_date = monthly["date"].iloc[-1]
    future_dates = pd.date_range(
        last_date + pd.offsets.MonthEnd(1),
        periods=periods,
        freq="M"
    )

    hist_labels = monthly["date"].dt.strftime("%Y-%m").tolist()
    hist_values = monthly["count"].tolist()
    forecast_labels = future_dates.strftime("%Y-%m").tolist()
    forecast_values = [max(0, round(v)) for v in future_counts]

    return hist_labels, hist_values, forecast_labels, forecast_values



# ----------------- Geo helper: keep only points inside India for MAP (not for data) -----------------

def filter_to_india_for_map(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return only rows whose latitude/longitude fall inside a rough India
    bounding box. Does NOT modify the original df.
    Used ONLY for the map so analytics/ML still see full data.
    """
    df = df.copy()
    if "latitude" not in df.columns or "longitude" not in df.columns:
        return df

    # Very conservative India bounds (no Nepal/Sri Lanka etc)
    lat_min, lat_max = 6.0, 37.5
    lon_min, lon_max = 68.0, 97.5

    mask = (
        df["latitude"].between(lat_min, lat_max)
        & df["longitude"].between(lon_min, lon_max)
    )

    outside = (~mask).sum()
    print(f"[MAP FILTER] Ignoring {outside} points outside India bounds for heatmap.")

    return df[mask]


# ---------- Background training job state ----------
TRAIN_JOB = {
    "running": False,
    "pid": None,
    "start_time": None,
    "end_time": None,
    "returncode": None,
    "output_lines": [],  # keep the last N lines
    "error": None,
}

MAX_LINES_TO_KEEP = 1000

def append_output(line: str):
    """Append a single line to TRAIN_JOB output buffer (keep bounded size)."""
    TRAIN_JOB["output_lines"].append(line)
    if len(TRAIN_JOB["output_lines"]) > MAX_LINES_TO_KEEP:
        TRAIN_JOB["output_lines"] = TRAIN_JOB["output_lines"][-MAX_LINES_TO_KEEP:]

def run_trainer_in_background(command_args: list):
    """
    Runs given command (list) in background, streams stdout/stderr into TRAIN_JOB.
    This function runs in a separate thread.
    """
    try:
        TRAIN_JOB.update({
            "running": True,
            "pid": None,
            "start_time": time.time(),
            "end_time": None,
            "returncode": None,
            "output_lines": [],
            "error": None,
        })

        # Start subprocess
        proc = subprocess.Popen(
            command_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        TRAIN_JOB["pid"] = proc.pid

        # Read lines as they come
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\n")
            append_output(line)

        proc.stdout.close()
        proc.wait()
        TRAIN_JOB["returncode"] = proc.returncode

    except Exception as e:
        TRAIN_JOB["error"] = str(e)
        append_output(f"[ERROR] {e}")
    finally:
        TRAIN_JOB["end_time"] = time.time()
        TRAIN_JOB["running"] = False


# ----------------- Routes -----------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            return "No file uploaded", 400

        os.makedirs("data", exist_ok=True)
        df = pd.read_csv(file)

        if "date" not in df.columns:
            return "CSV must contain a 'date' column.", 400

        # Save CSV for map & training
        df.to_csv(CURRENT_UPLOAD_FILE, index=False)

        # Store into SQLite
        try:
            store_in_db(df)
        except Exception as e:
            return f"Error saving to DB: {e}", 500

        return redirect(url_for("dashboard"))

    return render_template("upload.html")

@app.route("/dashboard")
def dashboard():
    try:
        df_all = load_current_data()
    except FileNotFoundError as e:
        return f"<h3>{e}</h3><p>Go to Upload page and upload a CSV.</p>"

    required_cols = ["latitude", "longitude", "crime_type"]
    for col in required_cols:
        if col not in df_all.columns:
            return f"Dataset missing required column: {col}"

    # Use full df for charts/tables
    df = df_all.copy()

    # ----------- INDIA-ONLY MAP USING CHOROPLETH ----------- #
    # Use full df for stats; just aggregate by state for the map
    df_map = df.copy()

    # Make sure we have a state column
    state_col = None
    for col in ["state", "state/ut", "region"]:
        if col.lower() in df_map.columns.str.lower():
            state_col = [c for c in df_map.columns if c.lower() == col.lower()][0]
            break

    # Fallback: if no state column, just skip the choropleth and show an empty India map
    if state_col is None:
        # Center roughly on India
        m = folium.Map(location=[22.5937, 78.9629], zoom_start=5)
    else:
        # Aggregate crime counts per state
        state_counts = (
            df_map.groupby(state_col)
            .size()
            .reset_index(name="count")
        )

        # Load India GeoJSON
        with open("data/india.json", encoding="utf-8") as f:
            india_geo = json.load(f)

        # Create base map centered on India
        m = folium.Map(location=[22.5937, 78.9629], zoom_start=5)

        # Build choropleth: color intensity = crime count
        folium.Choropleth(
            geo_data=india_geo,
            data=state_counts,
            columns=[state_col, "count"],
            key_on="feature.properties.st_nm",  # adjust if property name different
            fill_color="YlOrRd",
            fill_opacity=0.8,
            line_opacity=0.6,
            nan_fill_color="white",
            legend_name="Crime count",
        ).add_to(m)

        # Optional: add hover labels
        folium.GeoJsonTooltip(
            fields=["st_nm"],
            aliases=["State:"],
        ).add_to(folium.GeoJson(india_geo).add_to(m))

    map_html = m._repr_html_()
    # ----------- END MAP BLOCK ----------- #

    # ----------- Charts / patterns using ALL data ----------- #
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df["hour"] = df["date"].dt.hour
        df["dayofweek"] = df["date"].dt.dayofweek  # 0=Mon

        # Count incidents per (day, hour)
        hourly_df = (
            df.groupby(["dayofweek", "hour"])
            .size()
            .reset_index(name="count")
        )

        # Average over days → smoother “typical day” pattern
        hour_profile = (
            hourly_df.groupby("hour")["count"]
            .mean()
            .reset_index()
            .sort_values("hour")
        )
        
        hour_profile["count"] = (
            hour_profile["count"]
            .rolling(3, center=True, min_periods=1)
            .mean()
        )


        hourly_counts = dict(zip(hour_profile["hour"], hour_profile["count"]))


        monthly_counts_series = df.resample("M", on="date").size()
        monthly_counts = {
            d.strftime("%Y-%m"): int(c) for d, c in monthly_counts_series.items()
        }
    else:
        hourly_counts = {}
        monthly_counts = {}

    type_counts = df["crime_type"].value_counts().to_dict()

    pattern_df = df.groupby("crime_type").size().reset_index(name="count")
    pattern_df = pattern_df.sort_values("count", ascending=False).head(10)
    pattern_rows = pattern_df.to_dict(orient="records")

    region_rows = []
    region_col_name = None
    for col in ["state", "state/ut", "region"]:
        col_lower = col.lower()
        if col_lower in df.columns.str.lower():
            real_col = [c for c in df.columns if c.lower() == col_lower][0]
            region_col_name = "region"
            region_df = df.groupby(real_col).size().reset_index(name="count")
            region_df = region_df.rename(columns={real_col: "region"})
            region_df = region_df.sort_values("count", ascending=False).head(10)
            region_rows = region_df.to_dict(orient="records")
            break

    india_clipped = len(df_all) != len(df_map)

    return render_template(
        "dashboard.html",
        map_html=map_html,
        type_counts=type_counts,
        hourly=hourly_counts,
        monthly=monthly_counts,
        pattern_rows=pattern_rows,
        region_rows=region_rows,
        region_col_name=region_col_name,
        india_clipped=india_clipped,
    )



@app.route("/lookup", methods=["GET", "POST"])
def lookup():
    risk = None
    explanation = None
    error = None
    top_crime = None
    debug = {}

    if request.method == "POST":
        try:
            lat = float(request.form.get("latitude"))
            lon = float(request.form.get("longitude"))
            hour = int(request.form.get("hour", 12))
            dayofweek = int(request.form.get("dayofweek", 2))
            month = int(request.form.get("month", 6))
        except (TypeError, ValueError) as e:
            error = "Please enter valid numeric values."
            return render_template("location_lookup.html", risk=risk, explanation=explanation, error=error, top_crime=top_crime, debug=debug)

        # quick safety: model/kmeans loaded?
        if model is None or kmeans is None:
            error = "Model/KMeans not loaded. Run train_model.py first."
            return render_template("location_lookup.html", risk=risk, explanation=explanation, error=error, top_crime=top_crime, debug=debug)

        try:
            # predict cluster: note kmeans expects [lat, lon] if it was trained on that
            cluster_id = int(kmeans.predict([[lat, lon]])[0])
            debug["cluster_id"] = int(cluster_id)
        except Exception as e:
            error = f"Cluster prediction failed: {e}"
            debug["kmeans_error"] = str(e)
            return render_template("location_lookup.html", risk=risk, explanation=explanation, error=error, top_crime=top_crime, debug=debug)

        # build feature vector exactly like training: cluster, hour, dayofweek, month
        X = pd.DataFrame([[cluster_id, hour, dayofweek, month]], columns=["cluster", "hour", "dayofweek", "month"])

        # safe predict_proba handling
        try:
            proba_vec = model.predict_proba(X)[0]
            classes = list(getattr(model, "classes_", []))
            debug["classes"] = classes
            debug["proba_vec"] = proba_vec.tolist()

            if len(proba_vec) == 1:
                # only one class in training set — handle gracefully
                # If the single class is 1, probability is 1; if 0, probability is 0.
                only_class = classes[0] if classes else None
                if only_class == 1:
                    prob = 1.0
                else:
                    prob = 0.0
                debug["note"] = "Single-class model detected"
            else:
                # find the index corresponding to class==1 (high risk). If not found, use highest prob.
                if 1 in classes:
                    idx1 = classes.index(1)
                    prob = float(proba_vec[idx1])
                else:
                    # fallback: use max probability as "risk"
                    prob = float(max(proba_vec))
                    debug["note"] = "Class '1' not in model.classes_, using max probability"
        except Exception as e:
            error = f"Prediction failed: {e}"
            debug["predict_error"] = str(e)
            prob = 0.0

        risk = round(prob * 100, 2)
        explanation = "Risk estimated from the trained model and historical patterns."

        # (Optional) compute top_crime as you did before — keep that code here
        try:
            df_hist = load_current_data()
            df_hist = df_hist.copy()
            df_hist.columns = [c.strip().lower() for c in df_hist.columns]
            # find crime column robustly
            crime_col = next((c for c in ["crime_type","crime type","crime_head","offence","offense"] if c in df_hist.columns), None)
            if crime_col and {"latitude","longitude"}.issubset(df_hist.columns):
                df_hist = df_hist.dropna(subset=["latitude","longitude", crime_col])
                coords = df_hist[["latitude","longitude"]].to_numpy()
                df_hist["cluster_pred"] = kmeans.predict(coords)
                same_cluster = df_hist[df_hist["cluster_pred"] == cluster_id]
                if "date" in same_cluster.columns:
                    same_cluster["hour"] = pd.to_datetime(same_cluster["date"], errors="coerce").dt.hour
                    # filter ±2h
                    hour_min = (hour - 2) % 24
                    hour_max = (hour + 2) % 24
                    if hour_min <= hour_max:
                        same_cluster = same_cluster[same_cluster["hour"].between(hour_min, hour_max)]
                    else:
                        same_cluster = same_cluster[(same_cluster["hour"] >= hour_min) | (same_cluster["hour"] <= hour_max)]
                if same_cluster.empty:
                    same_cluster = df_hist[df_hist["cluster_pred"] == cluster_id]
                if not same_cluster.empty:
                    top_crime = str(same_cluster[crime_col].value_counts().idxmax())
        except Exception as e:
            debug["top_crime_error"] = str(e)

    debug = make_json_safe(debug)
    
    return render_template("location_lookup.html", risk=risk, explanation=explanation, error=error, top_crime=top_crime, debug=debug)



@app.route("/forecast")
def forecast():
    try:
        df = load_current_data()
    except FileNotFoundError as e:
        return f"<h3>{e}</h3><p>Go to Upload page and upload a CSV.</p>"

    hist_labels, hist_values, f_labels, f_values = build_monthly_forecast(df)

    return render_template(
        "forecast.html",
        hist_labels=hist_labels,
        hist_values=hist_values,
        forecast_labels=f_labels,
        forecast_values=f_values
    )

@app.route("/download_report")
def download_report():
    """
    Summary report using DB if available, else current data.
    """
    try:
        conn = get_db_connection()
        df = pd.read_sql_query("SELECT * FROM crimes", conn)
        conn.close()
    except Exception:
        df = load_current_data()

    if "crime_type" not in df.columns:
        return "No 'crime_type' column in dataset.", 400

    report_df = df.groupby("crime_type").size().reset_index(name="count")
    buf = io.StringIO()
    report_df.to_csv(buf, index=False)
    mem = io.BytesIO()
    mem.write(buf.getvalue().encode("utf-8"))
    mem.seek(0)

    return send_file(
        mem,
        as_attachment=True,
        download_name="crime_report.csv",
        mimetype="text/csv"
    )


@app.route("/transform", methods=["GET", "POST"])
def transform():
    summary = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            error = "No file uploaded."
        else:
            try:
                raw_df = pd.read_csv(file)
                cleaned_df, summary = transform_dataframe(raw_df)

                # Save cleaned CSV for the rest of the app
                os.makedirs("data", exist_ok=True)
                cleaned_df.to_csv(CURRENT_UPLOAD_FILE, index=False)

                # Also push into SQLite DB
                store_in_db(cleaned_df)

            except Exception as e:
                error = f"Error during transformation: {e}"

    return render_template("transform.html", summary=summary, error=error)

@app.route("/retrain", methods=["GET", "POST"])
def retrain():
    """
    Page to retrain model:
    - If file uploaded: save as data/current_upload.csv, store in DB, then train.
    - If no file uploaded and 'train_existing' is True: train on existing data/current_upload.csv.
    Returns trainer stdout/stderr to template.
    """
    message = None
    trainer_output = None
    error = None

    if request.method == "POST":
        file = request.files.get("file")
        use_existing = request.form.get("use_existing") == "on"

        # If user uploaded CSV, save and store in DB
        if file and file.filename != "":
            filename = secure_filename(file.filename)
            os.makedirs("data", exist_ok=True)
            save_path = os.path.join("data", "current_upload.csv")
            file.save(save_path)

            try:
                # reload & save into DB
                df = pd.read_csv(save_path)
                store_in_db(df)
                message = f"Uploaded and saved {filename} -> data/current_upload.csv and DB updated."
            except Exception as e:
                error = f"Saved file but error storing into DB: {e}"
                return render_template("retrain.html", message=message, error=error, trainer_output=trainer_output)

        elif not use_existing:
            error = "No file uploaded. Check 'Train on existing data' if you want to use already uploaded dataset."
            return render_template("retrain.html", message=message, error=error, trainer_output=trainer_output)

        # At this point: either new file saved or user chose to use existing data
        # Run training script. Two ways: import function or call subprocess.
        # We'll call subprocess to minimize refactoring.
        try:
            # ensure models dir exists
            os.makedirs("models", exist_ok=True)

            # Run trainer synchronously and capture output
            proc = subprocess.run(
                ["python", "train_model.py"],
                capture_output=True,
                text=True,
                timeout=1800  # 30 minutes max; adjust as needed
            )
            trainer_output = proc.stdout + "\n\n" + proc.stderr
            if proc.returncode == 0:
                message = (message or "") + " Training completed successfully."
            else:
                error = (error or "") + " Training completed with errors (check output)."

        except subprocess.TimeoutExpired:
            error = "Training timed out. Try running training locally in a terminal."
        except Exception as e:
            error = f"Error running trainer: {e}"

    return render_template("retrain.html", message=message, error=error, trainer_output=trainer_output)

@app.route("/retrain_start", methods=["POST"])
def retrain_start():
    """
    Start a background training job.
    - If a file was uploaded in the form data (file), save it to data/current_upload.csv and update DB.
    - If no file uploaded, use existing data/current_upload.csv.
    - If a job is already running, return 409 and job info.
    """
    # Prevent starting multiple concurrent jobs
    if TRAIN_JOB.get("running"):
        return jsonify({"ok": False, "msg": "Training already running."}), 409

    # Handle optional uploaded CSV
    file = request.files.get("file")
    if file and file.filename != "":
        try:
            save_path = os.path.join("data", "current_upload.csv")
            file.save(save_path)
            df = pd.read_csv(save_path)
            store_in_db(df)  # keep DB in sync
        except Exception as e:
            return jsonify({"ok": False, "msg": f"Failed saving file: {e}"}), 400

    # Build command to run trainer
    # Use same Python executable; if you prefer a function import refactor, swap this.
    cmd = ["python", "train_model.py"]

    # Start background thread
    t = threading.Thread(target=run_trainer_in_background, args=(cmd,), daemon=True)
    t.start()

    return jsonify({"ok": True, "msg": "Training started."})


@app.route("/train_status", methods=["GET"])
def train_status():
    """
    Returns the current TRAIN_JOB status:
    - running (bool)
    - pid, start_time, end_time, returncode
    - last_lines (list of strings)
    - error (optional)
    """
    # return bounded slice (last 200 lines) to keep payload small
    lines = TRAIN_JOB.get("output_lines", [])[-200:]
    status = {
        "running": TRAIN_JOB.get("running", False),
        "pid": TRAIN_JOB.get("pid"),
        "start_time": TRAIN_JOB.get("start_time"),
        "end_time": TRAIN_JOB.get("end_time"),
        "returncode": TRAIN_JOB.get("returncode"),
        "error": TRAIN_JOB.get("error"),
        "last_lines": lines,
    }
    return jsonify(status)



@app.route("/help")
def help_page():
    return render_template("help.html")


if __name__ == "__main__":
    app.run(debug=True)
