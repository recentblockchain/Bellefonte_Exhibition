# %% [markdown]
# # MindScape AI: unified simulation and Behavioral Expressionism
#
# One self-contained program.
#
# * Part A: the semester digital twin (130 participants x 16 weeks,
#   Cognitive Load Index, risk tiers, dashboard, GIF).
# * Part B: the daily campus panel (1,000 students x 365 days, CENI, causal
#   models, micro-randomized trial, ML evaluation).
# * Part C: the three Behavioral Expressionism pieces, following
#   `BehavioralExpressionism_Parameters`:
#
#       data  ->  sound  ->  visuals
#
#   Pollock follows the one-way chain: data -> sound -> visuals.
#
#       stress value 1  ->  pitch      ->  colour
#       stress value 2  ->  amplitude  ->  line strokes
#       stress value 3  ->  rhythm     ->  nodes
#
#   The sound comes from the three composer modules (`feldman.py`, `glass.py`,
#   `cage.py`, on the interface in `base.py`), which are included here in
#   full. The pictures follow the three attached images. The same three
#   variables drive all three pieces (Rothko, Krasner, Pollock). Each piece
#   runs for 5 minutes and is written as 1920x1080 MP4 and WebM videos with
#   synchronized soundtracks, to be played full screen.
#
# Author: Madhusudan Singh.  Requires: numpy, pandas, scipy, scikit-learn,
# statsmodels, matplotlib, seaborn, pillow, imageio, tabulate, and ffmpeg
# (system ffmpeg or `pip install imageio-ffmpeg`).  xgboost is optional.

# %% 0 · Configuration
from __future__ import annotations

import os

SEED = 42
OUTPUT_DIR = "mindscape_outputs"

RUN_TWIN = True       # Part A
RUN_DAILY = True      # Part B
RUN_ART = True        # Part C

# PREVIEW renders 20-second, low-resolution pieces and trims the ML sample so
# the whole program finishes in a few minutes. Set False for the installation.
PREVIEW = os.environ.get("MINDSCAPE_PREVIEW", "0") == "1"

# ---- Part A: semester digital twin -----------------------------------------
N_STUDENTS = 120
N_FACULTY = 10
N_PARTICIPANTS = N_STUDENTS + N_FACULTY
N_WEEKS = 16
EXAM_WEEKS = {4, 8, 12, 16}
DEADLINE_WEEKS = {3, 4, 7, 8, 11, 12, 15, 16}

# ---- Part B: daily campus panel --------------------------------------------
N_DAILY_STUDENTS = 1000
N_DAYS = 365
START_DATE = "2024-01-01"
FE_STUDENTS = 200            # students used in the fixed-effects models
KNN_IMPUTE_ROWS = 5000       # KNN imputation is O(n^2); it is fit on a sample
ML_SAMPLE_ROWS = 20000 if PREVIEW else 60000   # None = all 365,000 rows
K_ANON = 30

# ---- Part C: Behavioral Expressionism --------------------------------------
PIECE_SECONDS = 40 if PREVIEW else 300          # each piece runs 5 minutes
VIDEO_SIZE = (640, 360) if PREVIEW else (1920, 1080)
VIDEO_FPS = 12 if PREVIEW else 24
AUDIO_RATE = 44100

# Which model feeds the pieces: "twin" (Part A, the 16-week semester) or
# "daily" (Part B, the 365-day year). The piece walks through it in order.
SCORE_SOURCE = "twin"
# None = cohort mean of each week. A participant id such as "P017" makes the
# pieces follow that one digital twin instead (twin source only).
SCORE_PARTICIPANT = None

# The three values passed from the data. Each row reads:
#   sound parameter : (visual element, column in the twin, column in the panel)
ART_MAPPING = {
    "pitch":     ("colour",       "stress_score",  "Perceived_Stress"),
    "amplitude": ("line strokes", "cli",           "CENI"),
    "rhythm":    ("nodes",        "burnout_score", "Burnout_Score"),
}
SATURATION_FROM_AMPLITUDE = True     # louder notes are more saturated
CONTROL_WINDOW = 10.0                # seconds of data a new section looks ahead over

# One piece per painter: which composer module supplies the sound and which
# of the three image styles supplies the picture. Any composer can be paired
# with any visual.
#   composers: "feldman", "glass", "cage"
#   visuals:   "heat_mosaic"    (Animated_Geometric_Heatmap_Mosaic.gif)
#              "stained_glass"  (Vibrant_Geometric_Stained_Glass_Lattice.png)
#              "constellation"  (Fiery_Neural_Network_Constellation-1.png)
ARTISTS = {
    "rothko":  dict(title="After Rothko",  composer="feldman", visual="heat_mosaic",    reverb=0.32),
    "krasner": dict(title="After Krasner", composer="glass",   visual="stained_glass", reverb=0.12),
    "pollock": dict(title="After Pollock", composer="cage",    visual="constellation",  reverb=0.28),
}

# If this folder holds feldman.json, glass.json or cage.json (the composer
# engine's own config files), they replace the built-in rule sets of section 4b.
RULES_DIR = "config"

# Palettes measured from the three attached images (k-means on their pixels).
# The two ramps run from the lowest pitch to the highest; the rainbow palette
# is indexed by pitch class.
HEAT_STOPS = [(39, 23, 172), (43, 31, 233), (105, 21, 117), (194, 25, 163),
              (171, 23, 54), (238, 34, 27), (252, 103, 7), (255, 172, 24)]
RAINBOW_COLOURS = [(34, 118, 221), (242, 90, 88), (250, 140, 35), (252, 205, 40),
                   (240, 172, 190), (47, 182, 203), (115, 77, 185), (161, 60, 169)]
RAINBOW_GROUND = (38, 95, 205)
FIRE_STOPS = [(200, 42, 11), (240, 104, 20), (250, 190, 60), (255, 245, 225),
              (220, 80, 160), (60, 110, 235), (120, 190, 255)]
FIRE_GROUND = (3, 5, 16)

# Dashboard colours (Part A)
TEAL, TEAL_DARK, TEAL_LIGHT = "#01696F", "#0C4E54", "#4F98A3"
RED, GOLD, ORANGE, GREEN = "#B33A3A", "#D19900", "#DA7101", "#437A22"
NEUTRAL, GRAY_BG = "#28251D", "#F7F6F2"
RISK_ORDER = ["High Risk", "Moderate Risk", "Low Risk"]
RISK_PALETTE = {"High Risk": RED, "Moderate Risk": GOLD, "Low Risk": GREEN}

# %% 1 · Imports and compatibility shims
import sys
import json
import math
import random
import shutil
import colorsys
import subprocess
import warnings
from collections import deque
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageSequence
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.stats import pearsonr
from tabulate import tabulate
import imageio.v2 as imageio

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

def _apply_statsmodels_shims():
    """Some statsmodels releases import names that the installed SciPy, NumPy
    or pandas no longer provides. These shims (from the original notebooks)
    restore them. They are applied only if the plain import fails."""
    import numpy.linalg as _npl
    sys.modules.setdefault("numpy.linalg.linalg", _npl)
    import scipy._lib._util as _scipy_util
    if not hasattr(_scipy_util, "_lazywhere"):
        def _lazywhere(cond, arrays, f, fillvalue=np.nan, f2=None):
            cond = np.asarray(cond, dtype=bool)
            arrays = [np.asarray(a) for a in arrays]
            out = np.full(np.broadcast(*arrays).shape, fillvalue,
                          dtype=np.result_type(*arrays, float))
            if np.any(cond):
                out[cond] = f(*[a[cond] for a in arrays])
            if f2 is not None and np.any(~cond):
                out[~cond] = f2(*[a[~cond] for a in arrays])
            return out
        _scipy_util._lazywhere = _lazywhere
    try:
        from pandas.util import _decorators as _pd_dec
        _orig = _pd_dec.deprecate_kwarg

        def _deprecate_kwarg(old_arg_name, new_arg_name=None, **kwargs):
            return _orig(old_arg_name, new_arg_name or old_arg_name, **kwargs)
        _pd_dec.deprecate_kwarg = _deprecate_kwarg
    except Exception:
        pass


try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
except Exception:
    for _name in [m for m in sys.modules if m.startswith("statsmodels")]:
        del sys.modules[_name]
    _apply_statsmodels_shims()
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

warnings.filterwarnings("ignore", category=FutureWarning)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def out_path(name):
    return os.path.join(OUTPUT_DIR, name)


def save_fig(fig, name, **kw):
    path = out_path(name)
    fig.savefig(path, dpi=kw.pop("dpi", 150), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"    saved {path}")
    return path


def banner(text):
    print("\n" + "=" * 72 + f"\n  {text}\n" + "=" * 72)


# %% 2 · Part A: semester digital twin (130 participants x 16 weeks)
def simulate_twin():
    """Weekly environmental + behavioural signals and a carry-forward twin state."""
    np.random.seed(SEED)
    roles = ["Student"] * N_STUDENTS + ["Faculty"] * N_FACULTY
    departments = np.random.choice(
        ["Computer Science", "Psychology", "Engineering", "Biology",
         "Mathematics", "Education", "Sociology", "Physics"], N_PARTICIPANTS)
    year_levels = [
        np.random.choice(["Freshman", "Sophomore", "Junior", "Senior", "Graduate"])
        if r == "Student" else "Faculty" for r in roles]
    participant_ids = [f"P{i + 1:03d}" for i in range(N_PARTICIPANTS)]

    # Fixed per-participant traits
    vulnerability = np.random.beta(2, 4, N_PARTICIPANTS)
    social_support = np.clip(np.random.normal(0.6, 0.2, N_PARTICIPANTS), 0, 1)
    financial_stress = np.random.beta(1.5, 4, N_PARTICIPANTS)

    records = []
    for i, pid in enumerate(participant_ids):
        vuln, soc, fin = vulnerability[i], social_support[i], financial_stress[i]
        prev_phq9 = np.random.normal(5, 3)
        prev_burn = np.random.normal(10, 4)
        prev_cli = 0.3

        for week in range(1, N_WEEKS + 1):
            exam = 1 if week in EXAM_WEEKS else 0
            deadline = 1 if week in DEADLINE_WEEKS else 0

            # Environmental sensors
            co2 = np.clip(np.random.normal(750 + 200 * exam + 100 * deadline, 120), 400, 2000)
            noise_db = np.clip(50 + 12 * exam + np.random.normal(0, 8), 25, 90)
            light_lux = np.clip(350 - 60 * deadline + np.random.normal(0, 50), 100, 700)
            temp_c = np.clip(np.random.normal(22 + 1.5 * exam, 2), 15, 30)
            humidity = np.clip(np.random.normal(48, 8), 25, 75)
            voc_index = np.clip(np.random.gamma(2, 8 + 4 * exam), 0, 100)

            # Behavioural signals
            sleep_hrs = np.clip(np.random.normal(7.2 - 1.5 * exam - 0.8 * vuln, 0.8), 3, 10)
            screen_hrs = np.clip(np.random.normal(5.5 + 2.0 * exam + 1.5 * vuln, 1.2), 1, 16)
            mobility = np.clip(np.random.normal(
                0.55 - 0.20 * exam - 0.15 * vuln + 0.10 * soc, 0.15), 0, 1)
            social_int = np.clip(np.random.normal(
                4.5 - 1.5 * exam + 2.0 * soc - 1.5 * vuln, 1.2), 0, 15)
            steps_k = np.clip(np.random.normal(
                6.5 - 2.0 * exam - 1.2 * vuln + 1.8 * soc, 1.5), 0.5, 15)
            hrv_ms = np.clip(np.random.normal(
                45 - 12 * exam - 10 * vuln + 5 * soc, 8), 10, 90)

            # Cognitive Load Index (CLI), 0 to 1
            env_load = (0.30 * np.clip((co2 - 400) / 1600, 0, 1) +
                        0.20 * np.clip(noise_db / 90, 0, 1) +
                        0.15 * np.clip((700 - light_lux) / 600, 0, 1) +
                        0.15 * np.clip(voc_index / 100, 0, 1) +
                        0.10 * np.clip((temp_c - 15) / 15, 0, 1) +
                        0.10 * np.clip((60 - humidity) / 50, 0, 1))
            beh_load = (0.30 * np.clip((10 - sleep_hrs) / 7, 0, 1) +
                        0.20 * np.clip(screen_hrs / 16, 0, 1) +
                        0.20 * (1 - mobility) +
                        0.15 * np.clip((15 - social_int) / 15, 0, 1) +
                        0.15 * np.clip((15 - steps_k) / 14.5, 0, 1))
            cli = np.clip(0.45 * env_load + 0.45 * beh_load + 0.10 * vuln +
                          0.05 * exam + 0.03 * deadline, 0, 1)

            # Digital twin state update
            phq9_delta = (cli - prev_cli) * 8 + np.random.normal(0, 1.2)
            phq9 = np.clip(prev_phq9 + phq9_delta * 0.6 + vuln * 2 - soc * 1.5 + fin * 2, 0, 27)
            burn_delta = (cli - prev_cli) * 15 + np.random.normal(0, 2)
            burnout = np.clip(prev_burn + burn_delta * 0.5 + vuln * 5 - soc * 3 + fin * 3, 0, 52)
            stress = np.clip(14 + cli * 18 + vuln * 8 - soc * 5 + fin * 4 +
                             exam * 4 + np.random.normal(0, 2), 0, 40)

            if phq9 >= 15 or burnout >= 35 or stress >= 30:
                risk_tier = "High Risk"
            elif phq9 >= 10 or burnout >= 22 or stress >= 20:
                risk_tier = "Moderate Risk"
            else:
                risk_tier = "Low Risk"

            records.append({
                "participant_id": pid, "role": roles[i], "department": departments[i],
                "year_level": year_levels[i],
                "vulnerability": round(vuln, 4), "social_support": round(soc, 4),
                "financial_stress": round(fin, 4),
                "week": week, "exam_week": exam, "deadline_week": deadline,
                "co2_ppm": round(co2, 1), "noise_db": round(noise_db, 1),
                "light_lux": round(light_lux, 1), "temp_c": round(temp_c, 1),
                "humidity_pct": round(humidity, 1), "voc_index": round(voc_index, 2),
                "sleep_hrs": round(sleep_hrs, 2), "screen_hrs": round(screen_hrs, 2),
                "mobility_score": round(mobility, 4),
                "social_interactions": round(social_int, 2),
                "steps_k": round(steps_k, 2), "hrv_ms": round(hrv_ms, 2),
                "env_load": round(env_load, 4), "beh_load": round(beh_load, 4),
                "cli": round(cli, 4), "phq9": round(phq9, 2),
                "burnout_score": round(burnout, 2), "stress_score": round(stress, 2),
                "risk_tier": risk_tier,
            })
            prev_phq9, prev_burn, prev_cli = phq9, burnout, cli

    df = pd.DataFrame(records).sort_values(["participant_id", "week"]).reset_index(drop=True)
    for col in ("cli", "phq9"):
        df[f"{col}_3w_avg"] = df.groupby("participant_id")[col].transform(
            lambda x: x.rolling(3, min_periods=1).mean())
    print(f"    {len(df):,} rows ({N_PARTICIPANTS} participants x {N_WEEKS} weeks), "
          f"{len(df.columns)} columns")
    return df


TWIN_FEATURES = [
    "co2_ppm", "noise_db", "light_lux", "temp_c", "humidity_pct", "voc_index",
    "sleep_hrs", "screen_hrs", "mobility_score", "social_interactions",
    "steps_k", "hrv_ms", "env_load", "beh_load", "cli",
    "exam_week", "deadline_week", "vulnerability", "social_support",
    "financial_stress", "cli_3w_avg",
]


def twin_classifier(df):
    """Random Forest risk-tier classifier, evaluated on held-out participants."""
    le = LabelEncoder()
    y = le.fit_transform(df["risk_tier"])
    X = df[TWIN_FEATURES].values
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(split.split(X, y, groups=df["participant_id"]))
    clf = RandomForestClassifier(n_estimators=150, max_depth=12,
                                 random_state=SEED, n_jobs=-1)
    clf.fit(X[train], y[train])
    acc = accuracy_score(y[test], clf.predict(X[test]))
    feat_imp = pd.Series(clf.feature_importances_, index=TWIN_FEATURES).sort_values(ascending=False)
    print(f"    Random Forest accuracy on held-out participants: {acc * 100:.1f}%")
    print(f"    classes: {list(le.classes_)}")
    return acc, feat_imp


def twin_tables(df):
    final = df[df["week"] == N_WEEKS]
    summary = final.groupby("risk_tier").agg(
        Count=("participant_id", "count"), Avg_PHQ9=("phq9", "mean"),
        Avg_Burnout=("burnout_score", "mean"), Avg_Stress=("stress_score", "mean"),
        Avg_CLI=("cli", "mean"), Avg_Sleep_Hrs=("sleep_hrs", "mean"),
        Avg_CO2_ppm=("co2_ppm", "mean"), Avg_Steps_k=("steps_k", "mean"),
        Avg_HRV_ms=("hrv_ms", "mean"),
    ).reset_index().rename(columns={"risk_tier": "Risk Tier"})
    summary = summary.sort_values("Avg_PHQ9", ascending=False).round(2)
    print("\n  Semester-end participant risk summary")
    print(tabulate(summary, headers="keys", tablefmt="fancy_grid", showindex=False, floatfmt=".2f"))

    weekly_risk = df.groupby(["week", "risk_tier"]).size().unstack(fill_value=0)
    weekly_risk = weekly_risk.reindex(columns=RISK_ORDER, fill_value=0)
    weekly_risk.columns.name = None
    print("\n  Weekly risk distribution (participant count)")
    print(tabulate(weekly_risk.reset_index(), headers="keys", tablefmt="fancy_grid", showindex=False))

    dept = final.groupby("department").agg(
        n=("participant_id", "count"),
        High_Risk_Pct=("risk_tier", lambda x: (x == "High Risk").mean() * 100),
        Avg_PHQ9=("phq9", "mean"), Avg_Burnout=("burnout_score", "mean"),
        Avg_CLI=("cli", "mean"),
    ).reset_index().round(2).sort_values("High_Risk_Pct", ascending=False)
    print("\n  End-of-semester risk by department")
    print(tabulate(dept, headers="keys", tablefmt="fancy_grid", showindex=False, floatfmt=".2f"))
    return weekly_risk, dept


def _style(ax, grid_axis="both"):
    ax.set_facecolor(GRAY_BG)
    ax.grid(axis=grid_axis, alpha=0.25, color=NEUTRAL)


def twin_dashboard(df, feat_imp, weekly_risk, dept):
    final = df[df["week"] == N_WEEKS]
    weeks = np.arange(1, N_WEEKS + 1)
    fig = plt.figure(figsize=(22, 26), facecolor=GRAY_BG)
    fig.suptitle("MindScape AI  |  Environmental Cognitive Load Intelligence Dashboard\n"
                 "Depression, Burnout & Cognitive Stress in Higher Education",
                 fontsize=18, fontweight="bold", color=NEUTRAL, y=0.98)
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.48, wspace=0.38,
                           left=0.06, right=0.97, top=0.94, bottom=0.04)
    title = dict(fontsize=12, fontweight="bold", color=NEUTRAL)

    # 1: risk tier pie
    ax = fig.add_subplot(gs[0, 0])
    counts = final["risk_tier"].value_counts()
    _, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct="%1.1f%%", startangle=140, pctdistance=0.75,
        colors=[RISK_PALETTE[t] for t in counts.index],
        wedgeprops=dict(linewidth=1.5, edgecolor="white"))
    for a in autotexts:
        a.set(fontsize=11, color="white", fontweight="bold")
    ax.set_title("Risk Tier Distribution\n(End of Semester)", pad=10, **title)

    # 2: PHQ-9 histogram by tier
    ax = fig.add_subplot(gs[0, 1])
    for tier, color in RISK_PALETTE.items():
        sub = final.loc[final["risk_tier"] == tier, "phq9"]
        if len(sub):
            ax.hist(sub, bins=18, alpha=0.75, color=color, label=tier, edgecolor="white")
    ax.set(xlabel="PHQ-9 Depression Score", ylabel="Participant Count")
    ax.set_title("PHQ-9 Distribution by Risk Tier", **title)
    ax.legend(fontsize=9, framealpha=0.5); _style(ax, "y")

    # 3: CLI vs PHQ-9
    ax = fig.add_subplot(gs[0, 2])
    for tier, color in RISK_PALETTE.items():
        sub = final[final["risk_tier"] == tier]
        ax.scatter(sub["cli"], sub["phq9"], c=color, alpha=0.55, s=35, label=tier,
                   edgecolors="white", linewidths=0.4)
    r, _ = pearsonr(final["cli"], final["phq9"])
    xs = np.linspace(final["cli"].min(), final["cli"].max(), 100)
    ax.plot(xs, np.poly1d(np.polyfit(final["cli"], final["phq9"], 1))(xs),
            color=TEAL_DARK, lw=2, ls="--", label=f"r = {r:.2f}")
    ax.set(xlabel="Cognitive Load Index (CLI)", ylabel="PHQ-9 Score")
    ax.set_title("CLI vs PHQ-9 (Scatter + Trend)", **title)
    ax.legend(fontsize=8, framealpha=0.5); _style(ax)

    # 4: weekly risk tier evolution
    ax = fig.add_subplot(gs[1, :2])
    for tier, marker in zip(RISK_ORDER, "os^"):
        series = weekly_risk[tier].reindex(weeks, fill_value=0)
        ax.fill_between(weeks, series, alpha=0.25, color=RISK_PALETTE[tier])
        ax.plot(weeks, series, color=RISK_PALETTE[tier], lw=2.5, marker=marker, ms=6, label=tier)
    top = ax.get_ylim()[1]
    for ew in sorted(EXAM_WEEKS):
        ax.axvline(ew, color=TEAL_DARK, lw=1.2, ls=":", alpha=0.7)
        ax.text(ew, top * 0.97, "Exam", fontsize=7.5, color=TEAL_DARK,
                ha="center", va="top", rotation=90)
    ax.set(xlabel="Semester Week", ylabel="Participant Count", xticks=weeks)
    ax.set_title("Weekly Risk Tier Evolution Across the Semester",
                 fontsize=13, fontweight="bold", color=NEUTRAL)
    ax.legend(fontsize=10, framealpha=0.6); _style(ax)

    # 5: feature importance
    ax = fig.add_subplot(gs[1, 2])
    top15 = feat_imp.head(15)[::-1]
    ax.barh(top15.index, top15.values, edgecolor="white", height=0.7,
            color=[TEAL_LIGHT] * 10 + [TEAL] * 5)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Top 15 Predictive Features\n(Random Forest)", **title); _style(ax, "x")

    # 6: correlation heatmap
    ax = fig.add_subplot(gs[2, :2])
    cols = ["co2_ppm", "noise_db", "light_lux", "temp_c", "humidity_pct", "voc_index",
            "sleep_hrs", "screen_hrs", "mobility_score", "steps_k", "hrv_ms", "cli",
            "phq9", "burnout_score", "stress_score"]
    corr = df[cols].corr()
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f",
                annot_kws={"size": 7}, center=0, linewidths=0.4, ax=ax,
                cmap=LinearSegmentedColormap.from_list("teal_red", [RED, "white", TEAL]),
                cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation Matrix: Environmental + Behavioral + Outcome Features", **title)
    ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", rotation=0, labelsize=8)

    # 7: department high-risk rate
    ax = fig.add_subplot(gs[2, 2])
    d = dept.sort_values("High_Risk_Pct")
    ax.barh(d["department"], d["High_Risk_Pct"], edgecolor="white", height=0.65,
            color=[RED if v >= 40 else GOLD if v >= 25 else GREEN for v in d["High_Risk_Pct"]])
    ax.axvline(25, color=TEAL, lw=1.5, ls="--", alpha=0.7, label="25% threshold")
    ax.set_xlabel("% High Risk Participants")
    ax.set_title("High-Risk Rate\nby Department", **title)
    ax.legend(fontsize=8, framealpha=0.5); _style(ax, "x")

    # 8: sleep vs burnout by role
    ax = fig.add_subplot(gs[3, 0])
    for role, color, marker in [("Student", TEAL, "o"), ("Faculty", ORANGE, "D")]:
        sub = final[final["role"] == role]
        ax.scatter(sub["sleep_hrs"], sub["burnout_score"], c=color, alpha=0.55, s=40,
                   marker=marker, label=role, edgecolors="white", linewidths=0.4)
    ax.set(xlabel="Sleep Hours (weekly avg)", ylabel="Burnout Score (MBI)")
    ax.set_title("Sleep vs Burnout\nby Role", **title); ax.legend(fontsize=9); _style(ax)

    # 9: CO2 in exam vs non-exam weeks
    ax = fig.add_subplot(gs[3, 1])
    bp = ax.boxplot([df.loc[df["exam_week"] == 0, "co2_ppm"], df.loc[df["exam_week"] == 1, "co2_ppm"]],
                    patch_artist=True, boxprops=dict(facecolor=TEAL_LIGHT, color=TEAL_DARK),
                    medianprops=dict(color=RED, lw=2.5), whiskerprops=dict(color=TEAL_DARK),
                    capprops=dict(color=TEAL_DARK),
                    flierprops=dict(marker="o", color=ORANGE, alpha=0.4, ms=4))
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Non-Exam Weeks", "Exam Weeks"])
    bp["boxes"][1].set_facecolor(RED + "55")
    ax.axhline(1000, color=RED, lw=1.5, ls="--", label="1000 ppm threshold")
    ax.set_ylabel("CO₂ Concentration (ppm)")
    ax.set_title("CO₂ Levels:\nExam vs Non-Exam Weeks", **title); ax.legend(fontsize=8); _style(ax, "y")

    # 10: HRV vs stress
    ax = fig.add_subplot(gs[3, 2])
    for tier, color in RISK_PALETTE.items():
        sub = final[final["risk_tier"] == tier]
        ax.scatter(sub["hrv_ms"], sub["stress_score"], c=color, alpha=0.55, s=40, label=tier,
                   edgecolors="white", linewidths=0.4)
    r2, _ = pearsonr(final["hrv_ms"], final["stress_score"])
    xs = np.linspace(final["hrv_ms"].min(), final["hrv_ms"].max(), 100)
    ax.plot(xs, np.poly1d(np.polyfit(final["hrv_ms"], final["stress_score"], 1))(xs),
            color=NEUTRAL, lw=1.8, ls="--", label=f"r = {r2:.2f}")
    ax.set(xlabel="HRV (ms RMSSD)", ylabel="Perceived Stress Score")
    ax.set_title("HRV vs Perceived Stress\nby Risk Tier", **title); ax.legend(fontsize=8); _style(ax)

    fig.text(0.97, 0.01, "MindScape AI  |  Madhusudan Singh", ha="right", va="bottom",
             fontsize=8, color=NEUTRAL, alpha=0.5)
    return save_fig(fig, "mindscape_dashboard.png", facecolor=GRAY_BG)


def twin_animation(df, weekly_risk):
    """16-frame GIF of the weekly risk surveillance view."""
    dark, panel = "#0F1923", "#141E28"
    frames = []

    def dark_axes(ax):
        ax.set_facecolor(panel); ax.tick_params(colors="white")
        for s in ax.spines.values():
            s.set_edgecolor("#333344")

    for fw in range(1, N_WEEKS + 1):
        wdf = df[df["week"] == fw]
        fig = plt.figure(figsize=(16, 9), facecolor=dark)
        fig.suptitle("MindScape AI  |  Weekly Risk Surveillance Dashboard",
                     fontsize=14, fontweight="bold", color="white", y=0.97)
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38,
                               left=0.07, right=0.96, top=0.90, bottom=0.08)

        ax = fig.add_subplot(gs[0, :2])
        xw = np.arange(1, fw + 1)
        bottom = np.zeros(fw)
        for tier in reversed(RISK_ORDER):
            vals = weekly_risk[tier].reindex(xw, fill_value=0).values
            ax.bar(xw, vals, bottom=bottom, color=RISK_PALETTE[tier], alpha=0.85, label=tier, width=0.7)
            bottom += vals
        for ew in EXAM_WEEKS:
            if ew <= fw:
                ax.axvline(ew, color="white", lw=1, ls=":", alpha=0.5)
        ax.set(xlim=(0.3, N_WEEKS + 0.7), ylim=(0, N_PARTICIPANTS + 15), xticks=range(1, N_WEEKS + 1))
        ax.set_xlabel("Semester Week", color="white"); ax.set_ylabel("Participants", color="white")
        ax.set_title(f"Stacked Risk Tier Distribution  |  Week {fw} of {N_WEEKS}",
                     fontsize=11, fontweight="bold", color="white")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.4, labelcolor="white", facecolor=dark)
        dark_axes(ax)

        ax = fig.add_subplot(gs[0, 2])
        present = [t for t in RISK_ORDER if weekly_risk.loc[fw, t] > 0]
        _, texts, autotexts = ax.pie(
            [weekly_risk.loc[fw, t] for t in present], labels=present,
            colors=[RISK_PALETTE[t] for t in present], autopct="%1.0f%%", startangle=140,
            explode=[0.06 if t == "High Risk" else 0 for t in present], pctdistance=0.72,
            wedgeprops=dict(linewidth=1.5, edgecolor=dark))
        for a in autotexts:
            a.set(fontsize=10, color="white", fontweight="bold")
        for t in texts:
            t.set(fontsize=9, color="white")
        ax.set_title(f"Week {fw} Snapshot", fontsize=11, fontweight="bold", color="white")

        ax = fig.add_subplot(gs[1, 0])
        for tier in RISK_ORDER:
            sub = wdf.loc[wdf["risk_tier"] == tier, "cli"]
            if len(sub):
                ax.hist(sub, bins=16, alpha=0.75, color=RISK_PALETTE[tier], label=tier, edgecolor=dark)
        ax.set_xlabel("Cognitive Load Index", fontsize=9, color="white")
        ax.set_ylabel("Count", fontsize=9, color="white")
        ax.set_title("CLI Distribution", fontsize=10, fontweight="bold", color="white")
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="white", facecolor=dark); dark_axes(ax)

        ax = fig.add_subplot(gs[1, 1])
        pw = max(1, fw - 1)
        ax.scatter(df.loc[df["week"] == pw, "phq9"].values, wdf["phq9"].values,
                   c=TEAL_LIGHT, alpha=0.4, s=20, edgecolors="none")
        ax.plot([0, 27], [0, 27], color="white", lw=1, ls="--", alpha=0.5, label="No change")
        ax.set_xlabel(f"PHQ-9 Week {pw}", fontsize=9, color="white")
        ax.set_ylabel(f"PHQ-9 Week {fw}", fontsize=9, color="white")
        ax.set_title("PHQ-9 Change (week-on-week)", fontsize=10, fontweight="bold", color="white")
        ax.legend(fontsize=7, framealpha=0.3, labelcolor="white", facecolor=dark); dark_axes(ax)

        ax = fig.add_subplot(gs[1, 2]); ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
        exam = fw in EXAM_WEEKS
        kpis = [(t, f"{weekly_risk.loc[fw, t]}", RISK_PALETTE[t]) for t in RISK_ORDER] + [
            ("Avg CLI", f"{wdf['cli'].mean():.3f}", TEAL_LIGHT),
            ("Avg PHQ-9", f"{wdf['phq9'].mean():.1f}", "white"),
            ("Exam Week", "YES" if exam else "no", RED if exam else "white")]
        for k, (label, val, color) in enumerate(kpis):
            y = 0.87 - k * 0.15
            ax.text(0.05, y, label, fontsize=9, color="#AAAAAA", va="center")
            ax.text(0.95, y, val, fontsize=13, color=color, va="center", ha="right", fontweight="bold")
            ax.axhline(y - 0.04, color="#333344", lw=0.8, alpha=0.6)
        ax.set_title("Live KPI Monitor", fontsize=10, fontweight="bold", color="white", pad=8)

        fig.text(0.97, 0.01, f"MindScape AI  |  Semester Progress: {fw}/{N_WEEKS} weeks  |  M. Singh",
                 ha="right", va="bottom", fontsize=7.5, color="#888888")
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

    path = out_path("mindscape_animation.gif")
    imageio.mimsave(path, frames, duration=500, loop=0)
    print(f"    saved {path}")
    return path


def twin_heatmap(df):
    ids = sorted(df["participant_id"].unique())[:40]
    heat = df[df["participant_id"].isin(ids)].pivot(index="participant_id", columns="week", values="phq9")
    fig, ax = plt.subplots(figsize=(20, 10), facecolor=GRAY_BG)
    im = ax.imshow(heat.values, aspect="auto", interpolation="nearest", vmin=0, vmax=27,
                   cmap=LinearSegmentedColormap.from_list("heat", [GREEN, GOLD, RED]))
    plt.colorbar(im, ax=ax, label="PHQ-9 Score", shrink=0.7)
    ax.set_xticks(range(N_WEEKS)); ax.set_xticklabels([f"W{w}" for w in range(1, N_WEEKS + 1)], fontsize=8)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids, fontsize=7)
    ax.set_xlabel("Semester Week", fontsize=12); ax.set_ylabel("Participant ID", fontsize=12)
    ax.set_title("MindScape AI  |  PHQ-9 Depression Score Heatmap (First 40 Participants x 16 Weeks)\n"
                 "Green = Low  |  Yellow = Moderate  |  Red = High",
                 fontsize=13, fontweight="bold", color=NEUTRAL, pad=12)
    for ew in EXAM_WEEKS:
        ax.axvline(ew - 1, color=TEAL_DARK, lw=2, ls="--", alpha=0.7)
    return save_fig(fig, "mindscape_heatmap.png", facecolor=GRAY_BG)


def run_twin():
    banner("PART A  |  Semester digital twin")
    print("[A1] Generating synthetic participant data ...")
    df = simulate_twin()
    print("[A2] Random Forest risk classifier ...")
    acc, feat_imp = twin_classifier(df)
    print("[A3] Summary tables ...")
    weekly_risk, dept = twin_tables(df)
    print("\n[A4] Dashboard, animation, heatmap ...")
    twin_dashboard(df, feat_imp, weekly_risk, dept)
    twin_animation(df, weekly_risk)
    twin_heatmap(df)
    df.to_csv(out_path("mindscape_twin_dataset.csv"), index=False)
    print("\n  Top 5 predictive features:")
    for feat, imp in feat_imp.head(5).items():
        print(f"    {feat:<24}{imp:.4f}")
    return df


# %% 3 · Part B: daily campus panel (1,000 students x 365 days)
def zscore(x):
    return (x - x.mean()) / x.std()


def simulate_daily():
    np.random.seed(SEED)
    rnd = np.random
    students = pd.DataFrame({
        "student_id": np.arange(N_DAILY_STUDENTS),
        "Student_Type": rnd.choice(["Undergraduate", "Graduate", "Professional"],
                                   N_DAILY_STUDENTS, p=[0.7, 0.2, 0.1]),
        "Housing_Type": rnd.choice(["Dormitory", "Apartment", "Off-Campus", "Greek Housing"],
                                   N_DAILY_STUDENTS, p=[0.35, 0.25, 0.30, 0.10]),
        "Academic_Level": rnd.choice(["Freshman", "Sophomore", "Junior", "Senior", "Graduate"],
                                     N_DAILY_STUDENTS),
        "Major_Category": rnd.choice(["Engineering", "Business", "Liberal Arts", "Science",
                                      "Health Sciences"], N_DAILY_STUDENTS),
    })
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="D")
    df = pd.DataFrame({
        "student_id": np.repeat(students["student_id"].values, N_DAYS),
        "Observation_Date": np.tile(dates, N_DAILY_STUDENTS),
    }).merge(students, on="student_id", how="left")
    n = len(df)
    df["month"] = df["Observation_Date"].dt.month
    df["dayofyear"] = df["Observation_Date"].dt.dayofyear
    df["Semester"] = np.select([df["month"] <= 5, df["month"].isin([6, 7])],
                               ["Spring", "Summer"], default="Fall")

    doy = df["dayofyear"]
    df["Exam_Period"] = "No"
    df.loc[doy.between(85, 105) | doy.between(275, 295), "Exam_Period"] = "Midterm"
    df.loc[doy.between(140, 155) | doy.between(335, 350), "Exam_Period"] = "Final"
    df["ExamStress"] = df["Exam_Period"].map({"No": 0.0, "Midterm": 0.7, "Final": 1.2})

    # Zone visited each day depends on housing
    zone_base = {
        "Dormitory": ["Residence Hall", "Dining Facility", "Library", "Academic Building"],
        "Apartment": ["Off-Campus", "Library", "Academic Building", "Dining Facility"],
        "Off-Campus": ["Off-Campus", "Academic Building", "Library"],
        "Greek Housing": ["Residence Hall", "Dining Facility", "Academic Building"],
    }
    zone = np.empty(n, dtype=object)
    for housing, zones in zone_base.items():
        m = (df["Housing_Type"] == housing).values
        zone[m] = rnd.choice(zones, m.sum())
    df["Campus_Zone"] = zone
    df["Intervention_Status"] = rnd.choice(
        ["Control", "Nudge", "QuietSpace", "ScheduleOptimization"], n, p=[0.5, 0.2, 0.2, 0.1])

    # Environmental variables
    noise_shift = {"Residence Hall": 8, "Library": -8, "Academic Building": 4,
                   "Recreation Center": 6, "Dining Facility": 5, "Off-Campus": 2}
    occ_shift = {"Residence Hall": 0.15, "Library": 0.35, "Academic Building": 0.20,
                 "Recreation Center": 0.10, "Dining Facility": 0.25, "Off-Campus": -0.10}
    intr_shift = {"Residence Hall": 1, "Library": 0, "Academic Building": 5,
                  "Recreation Center": 2, "Dining Facility": 2, "Off-Campus": 0}
    ex = df["ExamStress"].values
    df["Leq"] = np.clip(rnd.normal(55, 8, n) + df["Campus_Zone"].map(noise_shift).values + 2.5 * ex, 35, 90)
    df["Spike_Rate"] = np.clip(rnd.gamma(2.2, 6.0, n) + 2 * ex, 0, 50)
    df["Occupancy_Density"] = np.clip(
        rnd.normal(0.6, 0.2, n) + df["Campus_Zone"].map(occ_shift).values + 0.12 * ex, 0.05, 1.50)
    df["Notification_Rate"] = np.clip(rnd.normal(22, 10, n) + 9 * ex, 0, 60)
    df["Context_Switch_Rate"] = np.clip(
        rnd.normal(10, 5, n) + df["Campus_Zone"].map(intr_shift).values + 3 * ex, 0, 30)
    df["Temperature_Deviation"] = np.clip(rnd.normal(3, 2, n), 0, 10)
    df["CO2_Level"] = np.clip(rnd.normal(800, 250, n) + 500 * (df["Occupancy_Density"] - 0.6), 400, 2000)
    df["LoudFraction"] = np.clip((df["Leq"] - 40) / 50 + rnd.normal(0, 0.08, n), 0, 1)

    # Behavioural variables
    noise_z = zscore(df["Leq"])
    interrupt = df["Notification_Rate"] / 60 + df["Context_Switch_Rate"] / 30
    df["Sleep_Hours"] = np.clip(7.2 - 0.8 * noise_z - 0.6 * ex + rnd.normal(0, 0.9, n), 3, 10)
    df["Sleep_Regularity"] = np.clip(0.75 - 0.1 * ex - 0.08 * noise_z + rnd.normal(0, 0.08, n), 0, 1)
    df["Mobility_Entropy"] = np.clip(rnd.normal(2.4, 1.0, n), 0, 5)
    df["Study_Fragmentation"] = np.clip(6 + 4 * interrupt + 2 * ex + rnd.normal(0, 2, n), 0, 20)
    df["Screen_Time"] = np.clip(rnd.normal(6.5, 2.5, n) + 0.8 * ex, 0, 14)
    df["Interaction_Load"] = np.clip(rnd.normal(45, 20, n) + 10 * ex, 0, 100)

    # Campus Environmental Noise Index (CENI), 0 to 100
    A = 0.4 * zscore(df["Leq"]) + 0.3 * zscore(df["Spike_Rate"]) + 0.3 * zscore(df["LoudFraction"])
    D = zscore(df["Occupancy_Density"])
    I = zscore(df["Notification_Rate"]) + zscore(df["Context_Switch_Rate"])
    raw = 0.45 * A + 0.30 * D + 0.25 * I
    df["CENI"] = 100 * (raw - raw.min()) / (raw.max() - raw.min())

    # Mental health outcomes
    df["Burnout_Score"] = np.clip(10 + 0.35 * df["CENI"] + 0.20 * df["Screen_Time"]
                                  - 1.5 * df["Sleep_Hours"] + 6 * ex + rnd.normal(0, 5, n), 0, 100)
    df["PHQ9"] = np.clip(0.15 * df["CENI"] + 0.25 * df["Burnout_Score"]
                         - 4.0 * df["Sleep_Regularity"] + rnd.normal(0, 2, n), 0, 27)
    df["GAD7"] = np.clip(0.18 * df["CENI"] + 0.15 * I + rnd.normal(0, 1.5, n), 0, 21)
    df["Perceived_Stress"] = np.clip(0.25 * df["CENI"] + 0.15 * df["Burnout_Score"]
                                     + rnd.normal(0, 3, n), 0, 40)
    df["Academic_Performance"] = np.clip(3.5 - 0.01 * df["Burnout_Score"] - 0.005 * df["CENI"]
                                         + 0.08 * df["Sleep_Hours"] + rnd.normal(0, 0.2, n), 0, 4)
    print(f"    {n:,} rows ({N_DAILY_STUDENTS} students x {N_DAYS} days)")
    return df


DAILY_ENV_BEH = ["Leq", "Spike_Rate", "Occupancy_Density", "Notification_Rate",
                 "Context_Switch_Rate", "Temperature_Deviation", "CO2_Level",
                 "Sleep_Hours", "Sleep_Regularity", "Mobility_Entropy",
                 "Study_Fragmentation", "Screen_Time", "Interaction_Load"]
DAILY_OUTCOMES = ["CENI", "Burnout_Score", "PHQ9", "GAD7", "Perceived_Stress", "Academic_Performance"]
DAILY_CAT = ["Student_Type", "Housing_Type", "Academic_Level", "Major_Category",
             "Campus_Zone", "Intervention_Status", "Semester", "Exam_Period"]


def make_preprocessor(num_cols, imputer):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", imputer), ("scaler", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), DAILY_CAT)])


def daily_missingness(df):
    """5% missing-completely-at-random in numeric columns; compare three imputers."""
    num_cols = DAILY_ENV_BEH + DAILY_OUTCOMES
    dfm = df.copy()
    mask = np.random.rand(len(dfm), len(num_cols)) < 0.05
    dfm[num_cols] = dfm[num_cols].mask(mask)
    for name, imputer, data in [
            ("mean", SimpleImputer(strategy="mean"), dfm),
            ("median", SimpleImputer(strategy="median"), dfm),
            ("KNN (k=5)", KNNImputer(n_neighbors=5),
             dfm.sample(min(KNN_IMPUTE_ROWS, len(dfm)), random_state=SEED))]:
        shape = make_preprocessor(num_cols, imputer).fit_transform(data).shape
        print(f"    {name:<10} imputation -> matrix {shape}")
    return dfm


def daily_eda(df):
    sns.set_style("whitegrid")
    sample = df.sample(20000, random_state=SEED)

    fig, ax = plt.subplots(figsize=(6, 4)); sns.histplot(df["CENI"], kde=True, bins=60, ax=ax)
    ax.set_title("Distribution of CENI"); save_fig(fig, "daily_ceni_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4)); sns.boxplot(data=sample, x="Housing_Type", y="Burnout_Score", ax=ax)
    ax.set_title("Burnout by Housing Type"); ax.tick_params(axis="x", rotation=20)
    save_fig(fig, "daily_burnout_by_housing.png")

    fig, ax = plt.subplots(figsize=(8, 4)); sns.violinplot(data=sample, x="Campus_Zone", y="PHQ9", ax=ax)
    ax.set_title("PHQ9 by Campus Zone"); ax.tick_params(axis="x", rotation=20)
    save_fig(fig, "daily_phq9_by_zone.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.regplot(data=sample.head(15000), x="CENI", y="Burnout_Score", scatter_kws={"s": 8, "alpha": 0.3}, ax=ax)
    ax.set_title("CENI vs Burnout"); save_fig(fig, "daily_ceni_vs_burnout.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    cols = ["CENI", "Burnout_Score", "PHQ9", "GAD7", "Sleep_Hours", "Academic_Performance"]
    sns.heatmap(df[cols].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix"); save_fig(fig, "daily_correlation_matrix.png")

    monthly = df.groupby(df["Observation_Date"].dt.to_period("M"))["Perceived_Stress"].mean()
    fig, ax = plt.subplots(figsize=(10, 4)); ax.plot(monthly.index.astype(str), monthly.values, marker="o")
    ax.set_title("Monthly Stress Trend"); ax.set_ylabel("Perceived_Stress"); ax.tick_params(axis="x", rotation=60)
    save_fig(fig, "daily_monthly_stress.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    df.groupby("Campus_Zone")["Burnout_Score"].mean().sort_values(ascending=False).plot(kind="bar", ax=ax)
    ax.set_title("Campus Zone Risk Comparison"); ax.set_ylabel("Mean Burnout")
    save_fig(fig, "daily_zone_risk.png")
    sns.reset_orig()


def daily_causal(df):
    """Fixed effects, a two-stage IV-style model, and cross-lagged regressions."""
    fe = df[df["student_id"] < FE_STUDENTS].dropna(subset=["CENI_lag1", "Burnout_lag1"]).copy()

    m = smf.ols("Burnout_Score ~ CENI_lag1 + Sleep_Hours + C(student_id) + C(month_fe)", data=fe).fit()
    print("\n  [Fixed effects approximation]")
    print(m.summary2().tables[1].loc[["CENI_lag1", "Sleep_Hours"]].round(4).to_string())

    s1 = smf.ols("CENI_lag1 ~ Construction_Activity + Sleep_Hours + C(month_fe)", data=fe).fit()
    fe["CENI_hat"] = s1.predict(fe)
    s2 = smf.ols("Burnout_Score ~ CENI_hat + Sleep_Hours + C(month_fe)", data=fe).fit()
    print("\n  [2SLS-style IV approximation]  (second-stage standard errors are not corrected)")
    print(s2.summary2().tables[1].loc[["CENI_hat", "Sleep_Hours"]].round(4).to_string())

    cl1 = smf.ols("Burnout_Score ~ CENI_lag1 + Burnout_lag1 + Sleep_Hours + C(month_fe)", data=fe).fit()
    cl2 = smf.ols("CENI ~ Burnout_lag1 + CENI_lag1 + Sleep_Hours + C(month_fe)", data=fe).fit()
    print(f"\n  [Cross-lag] CENI(t-1) -> Burnout(t): {cl1.params['CENI_lag1']:.4f}")
    print(f"  [Cross-lag] Burnout(t-1) -> CENI(t): {cl2.params['Burnout_lag1']:.4f}")


def daily_mrt(df):
    """Micro-randomized trial analysed with weighted, centred least squares."""
    mrt = df[df["CENI"] >= 60].copy()             # eligible decision points
    p = 0.5
    mrt["A_t"] = np.random.binomial(1, p, len(mrt))
    mrt["A_centered"] = mrt["A_t"] - p
    mrt["Y_t1"] = (-1.8 * mrt["A_t"] + 0.03 * mrt["CENI"] + 0.2 * mrt["ExamStress"]
                   + np.random.normal(0, 1.5, len(mrt)))
    X = sm.add_constant(mrt[["A_centered", "CENI", "Sleep_Hours"]])
    fit = sm.WLS(mrt["Y_t1"], X, weights=np.full(len(mrt), 1.0 / (p * (1 - p)))).fit()
    print(f"\n  [MRT WCLS]  {len(mrt):,} eligible decision points (true effect = -1.8)")
    print(fit.summary2().tables[1].round(4).to_string())


def daily_stress_map(df):
    coords = {"Residence Hall": (40.001, -75.001), "Library": (40.003, -75.004),
              "Academic Building": (40.005, -75.002), "Recreation Center": (40.002, -75.006),
              "Dining Facility": (40.004, -75.005), "Off-Campus": (39.998, -75.008)}
    rm = df.groupby("Campus_Zone").agg(Predicted_Risk=("Burnout_Score", "mean"),
                                       N=("student_id", "count")).reset_index()
    rm["lat"] = rm["Campus_Zone"].map(lambda z: coords[z][0])
    rm["lon"] = rm["Campus_Zone"].map(lambda z: coords[z][1])
    rm["Predicted_Risk_kAnon"] = np.where(rm["N"] >= K_ANON, rm["Predicted_Risk"], np.nan)
    print("\n  [Campus stress map]")
    print(rm.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(rm["lon"], rm["lat"], s=30 + 8 * rm["Predicted_Risk"], c=rm["Predicted_Risk"], cmap="Reds")
    for _, r in rm.iterrows():
        ax.text(r["lon"], r["lat"], r["Campus_Zone"], fontsize=8)
    fig.colorbar(sc, label="Predicted Risk (Burnout mean)")
    ax.set(title="Campus Cognitive Stress Map (Synthetic)", xlabel="Longitude", ylabel="Latitude")
    save_fig(fig, "daily_campus_stress_map.png")


def daily_ml(df, dfm):
    """Predict each risk flag from environmental and behavioural features only."""
    idx = dfm.index if ML_SAMPLE_ROWS is None else dfm.sample(
        min(ML_SAMPLE_ROWS, len(dfm)), random_state=SEED).index
    X = dfm.loc[idx, DAILY_ENV_BEH + DAILY_CAT]
    groups = df.loc[idx, "student_id"]
    burn_cut = 70.0
    if (df["Burnout_Score"] >= burn_cut).mean() < 0.01:
        burn_cut = float(df["Burnout_Score"].quantile(0.90))
        print(f"    Burnout >= 70 occurs in under 1% of rows; using the 90th percentile ({burn_cut:.1f})")
    targets = {"Burnout_Risk": df["Burnout_Score"] >= burn_cut,
               "PHQ9_Risk": df["PHQ9"] >= 10, "GAD7_Risk": df["GAD7"] >= 10}
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                       .split(X, groups=groups))

    models = {"RandomForest": lambda: RandomForestClassifier(
        n_estimators=250, min_samples_leaf=5, random_state=SEED, n_jobs=-1)}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=SEED)
    except ImportError:
        print("    xgboost not installed; reporting Random Forest only")

    for target, flag in targets.items():
        y = flag.loc[idx].astype(int).values
        rows = []
        for name, make in models.items():
            pipe = Pipeline([("prep", make_preprocessor(DAILY_ENV_BEH, SimpleImputer(strategy="mean"))),
                             ("model", make())]).fit(X.iloc[train], y[train])
            prob = pipe.predict_proba(X.iloc[test])[:, 1]
            pred = (prob >= 0.5).astype(int)
            rows.append([name, accuracy_score(y[test], pred),
                         precision_score(y[test], pred, zero_division=0),
                         recall_score(y[test], pred, zero_division=0),
                         f1_score(y[test], pred, zero_division=0), roc_auc_score(y[test], prob)])
        print(f"\n  [ML metrics: {target}]  prevalence {y.mean() * 100:.1f}%, {len(idx):,} rows")
        print(tabulate(rows, headers=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                       floatfmt=".3f"))


def run_daily():
    banner("PART B  |  Daily campus panel")
    print("[B1] Generating daily panel ...")
    df = simulate_daily()
    print("[B2] Missingness and imputation ...")
    dfm = daily_missingness(df)
    print("[B3] Exploratory figures ...")
    daily_eda(df)

    df = df.sort_values(["student_id", "Observation_Date"]).reset_index(drop=True)
    dfm = dfm.loc[df.index] if dfm.index.equals(df.index) else dfm.reset_index(drop=True)
    df["CENI_lag1"] = df.groupby("student_id")["CENI"].shift(1)
    df["Burnout_lag1"] = df.groupby("student_id")["Burnout_Score"].shift(1)
    df["month_fe"] = df["month"]
    df["Construction_Activity"] = np.clip(
        0.2 + 0.6 * (df["Campus_Zone"] == "Academic Building") + np.random.normal(0, 0.2, len(df)), 0, 1)

    print("[B4] Causal models ...")
    daily_causal(df)
    daily_mrt(df)
    daily_stress_map(df)
    print("\n[B5] Machine-learning evaluation ...")
    daily_ml(df, dfm)
    path = out_path("mindscape_synthetic_dataset.csv")
    df.to_csv(path, index=False)
    print(f"\n    saved {path}  shape {df.shape}")
    return df


# %% 4 · Part C: Behavioral Expressionism (data -> sound -> visuals)
# ---- 4a. Music model --------------------------------------------------------
# The composer modules import these names from the engine's `model` module,
# which was not part of the hand-over. This is a minimal stand-in with the
# attributes and helpers the three modules use. Times are in quarter notes.
@dataclass
class Note:
    onset: F
    dur: F
    pitch: float
    vel: int
    params: dict | None = None


def bar_len(meter) -> F:
    """Length of one bar in quarter notes."""
    return F(meter[0] * 4, meter[1])


def meter_from_sixteenths(n16: int) -> tuple:
    if n16 % 4 == 0:
        return (n16 // 4, 4)
    if n16 % 2 == 0:
        return (n16 // 2, 8)
    return (n16, 16)


def meter_str(meter) -> str:
    return f"{meter[0]}/{meter[1]}"


def pc_names(pcs) -> list:
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    return [names[int(p) % 12] for p in pcs]


def lerp(a, b, x):
    return a + (b - a) * x


@dataclass
class Cell:
    cid: str
    meters: list
    notes: list
    grid: F
    grid_name: str

    @property
    def length(self) -> F:
        return sum((bar_len(m) for m in self.meters), F(0))

    def copy(self):
        return Cell(self.cid, list(self.meters), [replace(n) for n in self.notes], self.grid, self.grid_name)

    def signature(self):
        return (tuple(tuple(m) for m in self.meters),
                tuple(sorted((n.onset, n.dur, n.pitch, n.vel) for n in self.notes)))


@dataclass
class Section:
    style: str
    kind: str
    tempo_bpm: float
    length_q: F
    meters: list = field(default_factory=list)
    level_db: float = 0.0
    notes: dict = field(default_factory=dict)
    instruments: dict = field(default_factory=dict)
    pans: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


# ---- 4b. Composer rules -----------------------------------------------------
# The engine reads these from config/<name>.json. Those files were not part of
# the hand-over, so the rule sets below were written to fit the keys the
# modules read. Every "mapping" entry is driven by one of the three inputs
# "pitch", "amplitude" or "rhythm" (see apply_mapping).
_POOL = [
    {"name": "tone",       "instrument": "sine_tone",  "range": [48, 79], "pan": -0.6},
    {"name": "strings",    "instrument": "strings",    "range": [43, 72], "pan": -0.25},
    {"name": "flute",      "instrument": "flute",      "range": [60, 88], "pan": 0.25},
    {"name": "vibraphone", "instrument": "vibraphone", "range": [53, 89], "pan": 0.6},
    {"name": "voice",      "instrument": "voice",      "range": [55, 76], "pan": 0.0},
]

BUILTIN_RULES = {
    "feldman": {
        "tempo_bpm": 63, "level_db": -3.0, "memory_size": 16,
        "silence_prob": 0.15, "recall_prob": 0.30,
        "meters": [[3, 8], [2, 4], [5, 8], [3, 4], [7, 16], [5, 16], [9, 16]],
        "meter_weights": [3, 2, 2, 2, 1, 1, 1],
        "grids": {"sixteenth": {"unit": [1, 4], "weight": 4}, "eighth": {"unit": [1, 2], "weight": 3},
                  "triplet": {"unit": [1, 3], "weight": 2}, "quintuplet": {"unit": [1, 5], "weight": 1}},
        "cell_bars": [1, 3], "events_per_bar": [1, 2], "repeats": [3, 7],
        "min_section_q": 16, "max_section_q": 44,
        "field_size": [3, 5], "field_root_bias": 0.6, "field_gap_prob": 0.4,
        "min_chord_gap": 10, "sustain_curve": 0.6, "velocity": [20, 40],
        "density_scale": 1.0, "register_shift": 0,
        "mutation_prob": 0.6, "accumulate_prob": 0.5, "max_mutations": 2,
        "mutations": {"semitone": 3, "octave": 2, "duration": 3, "displace": 3, "drop": 1, "add": 1, "meter": 2},
        "voices": [
            {"name": "piano", "instrument": "piano", "range": [40, 88], "limits": [21, 108],
             "density": 0.9, "max_notes": 3, "pan": -0.25},
            {"name": "vibraphone", "instrument": "vibraphone", "range": [53, 84], "limits": [41, 96],
             "density": 0.6, "max_notes": 2, "pan": 0.35},
            {"name": "celesta", "instrument": "celesta", "range": [64, 91], "limits": [52, 108],
             "density": 0.45, "max_notes": 2, "pan": 0.6},
            {"name": "flute", "instrument": "flute", "range": [60, 86], "limits": [48, 98],
             "density": 0.4, "max_notes": 1, "pan": -0.6},
        ],
        "log_keys": ["tempo_bpm", "velocity", "level_db", "events_per_bar", "density_scale",
                     "register_shift", "min_chord_gap", "silence_prob"],
        "mapping": {
            "register_shift":   {"input": "pitch", "range": [-12, 12], "round": True},
            "min_chord_gap":    {"input": "stress", "range": [14, 7], "round": True},
            "velocity.0":       {"input": "amplitude", "range": [18, 48], "round": True},
            "velocity.1":       {"input": "amplitude", "range": [26, 74], "round": True},
            "level_db":         {"input": "amplitude", "range": [-5, 0]},
            "tempo_bpm":        {"input": "rhythm", "range": [52, 76]},
            "events_per_bar.1": {"input": "rhythm", "range": [1, 4], "round": True},
            "density_scale":    {"input": "rhythm", "range": [0.6, 1.5]},
            "silence_prob":     {"input": "rhythm", "range": [0.30, 0.04]},
        },
    },
    "glass": {
        "tempo_bpm": 120, "level_db": -2.0, "velocity": 64, "layers": 2,
        "register_shift": 0, "organ_brightness": 0.5,
        "key_follow_prob": 0.35, "figure_len": [5, 9], "shapes": ["up", "updown", "broken", "turn"],
        "stage_repeats": [2, 4], "additive_start": 2,
        "processes": {"additive": 3, "additive_subtractive": 3, "subtractive": 1, "repeat": 2},
        "bass_step_q": 1, "min_section_s": 18, "max_section_s": 40,
        "progressions": [
            {"name": "I-IV", "tension": 0.05, "chords": [[0, "maj"], [5, "maj"]]},
            {"name": "I-vi-IV", "tension": 0.22, "chords": [[0, "maj"], [9, "min"], [5, "maj"]]},
            {"name": "i-VI-III-VII", "tension": 0.38, "chords": [[0, "min"], [8, "maj"], [3, "maj"], [10, "maj"]]},
            {"name": "i-iv-VI-V7", "tension": 0.55, "chords": [[0, "min"], [5, "min"], [8, "maj"], [7, "dom7"]]},
            {"name": "i7-bII-i-V7", "tension": 0.72,
             "chords": [[0, "min7"], [1, "maj7"], [0, "min"], [7, "dom7"]]},
            {"name": "Einstein cadence", "tension": 0.92,
             "chords": [[0, "min"], [8, "maj"], [4, "maj"], [6, "maj"], [11, "maj"]]},
        ],
        "voices": [
            {"name": "organ_rh", "instrument": "organ", "range": [60, 84], "pan": 0.3},
            {"name": "organ_2", "instrument": "organ", "range": [55, 79], "pan": -0.35},
            {"name": "bass", "instrument": "organ", "range": [36, 55], "pan": 0.0},
            {"name": "winds", "instrument": "winds", "range": [67, 91], "pan": -0.1},
        ],
        "log_keys": ["tempo_bpm", "velocity", "level_db", "layers", "register_shift", "organ_brightness"],
        "mapping": {
            "register_shift":   {"input": "pitch", "range": [-5, 7], "round": True},
            "organ_brightness": {"input": "pitch", "range": [0.25, 0.9]},
            "velocity":         {"input": "amplitude", "range": [38, 92], "round": True},
            "level_db":         {"input": "amplitude", "range": [-7, 0]},
            "tempo_bpm":        {"input": "rhythm", "range": [96, 152], "round": True},
            "layers":           {"input": "rhythm", "range": [1, 4], "round": True},
        },
    },
    "cage": {
        "preparation": {"kinds": {"none": 3, "bolt": 3, "plastic": 2, "rubber": 3, "screw": 2}},
        "persist_sections": [1, 1, 2, 2, 3],
        "affinity": {
            "number_piece": {"bias": 0.85, "rhythm": -0.85, "amplitude": -0.15},
            "sonatas":      {"bias": 0.15, "rhythm": 0.70, "pitch": 0.20},
            "changes":      {"bias": -0.25, "rhythm": 0.90, "amplitude": 0.60},
            "ryoanji":      {"bias": 0.45, "pitch": -0.30, "amplitude": 0.20},
            "silence":      {"bias": 0.22, "amplitude": -0.45, "rhythm": -0.25},
        },
        "stroke_response": {"number_piece": 0.3, "sonatas": 0.6, "changes": 0.7, "ryoanji": 0.4, "silence": 0.15},
        "personalities": {
            "number_piece": {
                "lengths": [30, 40, 50], "pool": _POOL, "players": 3, "bracket_s": [8, 10, 12, 15],
                "rest_prob": 0.25, "velocity": [22, 48], "gap_s": [0, 1, 2, 4], "level_db": -2.0,
                "mapping": {"players": {"input": "rhythm", "range": [2, 5], "round": True},
                            "velocity.0": {"input": "amplitude", "range": [16, 40], "round": True},
                            "velocity.1": {"input": "amplitude", "range": [34, 72], "round": True}},
            },
            "sonatas": {
                "tempo_bpm": 84, "proportions": [[4, 1, 3], [2, 2, 3], [3, 3, 2, 2], [1, 2, 1]],
                "max_seconds": 42, "gamut_range": [36, 96], "gamut_size": 14,
                "rhythms": [[0, 4], [0, 3, 6], [0, 2, 4, 6], [0, 1, 2, 4, 6], [0, 2, 3, 5, 6, 7], [0, 1, 2, 3, 4, 6]],
                "velocity": [40, 72], "lh_prob": 0.5, "variation_weights": [5, 2, 2, 1], "level_db": 0.0,
                "mapping": {"tempo_bpm": {"input": "rhythm", "range": [66, 120], "round": True},
                            "gamut_range.0": {"input": "pitch", "range": [30, 54], "round": True},
                            "gamut_range.1": {"input": "pitch", "range": [72, 100], "round": True},
                            "velocity.0": {"input": "amplitude", "range": [24, 56], "round": True},
                            "velocity.1": {"input": "amplitude", "range": [48, 100], "round": True}},
            },
            "changes": {
                "lengths": [24, 32, 40], "layers": 2, "speed": 1.0, "silence_share": 0.25,
                "range": [28, 100], "durations": [0.25, 0.5, 0.75, 1, 1.5, 2, 3],
                "velocity": [25, 85], "level_db": 0.0,
                "mapping": {"layers": {"input": "rhythm", "range": [1, 4], "round": True},
                            "speed": {"input": "rhythm", "range": [0.7, 2.2]},
                            "range.0": {"input": "pitch", "range": [24, 50], "round": True},
                            "range.1": {"input": "pitch", "range": [70, 106], "round": True},
                            "velocity.0": {"input": "amplitude", "range": [15, 45], "round": True},
                            "velocity.1": {"input": "amplitude", "range": [55, 110], "round": True}},
            },
            "ryoanji": {
                "lengths": [30, 40, 50], "glide_voices": 2, "glide_instruments": ["flute", "strings", "voice"],
                "glide_range": [50, 74], "glide_s": [6, 16], "velocity": [28, 55], "gap_s": [1, 2, 3, 5],
                "pulse_s": [0.8, 1.0, 1.25, 1.5, 2.0], "pulse_pitch": 45, "pulse_velocity": [20, 40],
                "level_db": -1.0,
                "mapping": {"glide_voices": {"input": "rhythm", "range": [1, 3], "round": True},
                            "glide_range.0": {"input": "pitch", "range": [43, 60], "round": True},
                            "glide_range.1": {"input": "pitch", "range": [62, 84], "round": True},
                            "velocity.0": {"input": "amplitude", "range": [24, 40], "round": True},
                            "velocity.1": {"input": "amplitude", "range": [42, 76], "round": True}},
            },
            "silence": {
                "lengths": [15, 20, 30], "sounds": [0, 1, 1, 2, 3], "pool": _POOL,
                "velocity": [12, 30], "level_db": -4.0,
                "mapping": {"velocity.1": {"input": "amplitude", "range": [20, 44], "round": True}},
            },
        },
    },
}


def load_rules(name: str, override: Path | None = None) -> dict:
    """Built-in rules, replaced by RULES_DIR/<name>.json when that file exists."""
    rules = json.loads(json.dumps(BUILTIN_RULES[name]))
    path = Path(RULES_DIR) / f"{name}.json"
    if path.exists():
        rules = json.loads(path.read_text())
        print(f"    using {path}")
    if override:
        rules.update(json.loads(Path(override).read_text()))
    return rules


# ---- 4c. Composer modules ---------------------------------------------------
# base.py, feldman.py, glass.py and cage.py, unchanged apart from their import
# lines (everything they import now lives in this file).
def apply_mapping(rules: dict, ctrl: dict) -> dict:
    """Return a copy of `rules` with every entry of rules["mapping"] applied.

    A mapping entry looks like
        "min_chord_gap": {"input": "stress", "range": [14, 7], "round": true}
    i.e. the rule moves linearly from range[0] (input = 0) to range[1] (input = 1).
    "velocity.1" addresses element 1 of the list rules["velocity"].
    """
    R = json.loads(json.dumps({k: v for k, v in rules.items() if k != "mapping"}))
    for key, spec in rules.get("mapping", {}).items():
        x = float(ctrl.get(spec["input"], 0.5))
        if spec.get("invert"):
            x = 1.0 - x
        a, b = spec["range"]
        v = a + (b - a) * x
        if spec.get("round"):
            v = int(round(v))
        if "." in key:
            name, idx = key.split(".")
            R[name][int(idx)] = v
        else:
            R[key] = v
    for name in ("field_size", "repeats", "velocity", "events_per_bar"):  # keep [lo, hi] ordered
        if name in R and isinstance(R[name], list) and R[name][0] > R[name][1]:
            R[name] = [R[name][1], R[name][0]]
    return R


class Style:
    """A composer module.

    next_section(ctrl) is called just before the engine needs more music; ctrl
    is a Controls.snapshot() dict. It must return a Section and should be cheap
    (no audio work happens here).

    react(name, args, ctrl) is called for discrete events (scene change, a
    brush stroke ...). It may return immediate sounds as a list of
    (voice, instrument, pan, Note-in-seconds) tuples, or nothing.
    """
    name = "base"

    def __init__(self, rules: dict, seed: int):
        self.R = rules
        self.rng = random.Random(seed)

    def next_section(self, ctrl: dict) -> Section:
        raise NotImplementedError

    def react(self, name: str, args: tuple, ctrl: dict) -> list:
        return []


# ........ feldman.py ........
# Morton Feldman, late period ("crippled symmetry").
#
# Ported from the original feldman.py and turned into a streaming generator:
# one section at a time, each composed from the control snapshot of that moment.
# Changes in the data are only heard at section boundaries, which matches
# Feldman's habit of placing blocks side by side rather than developing them.
#
# Model
# * Pitch fields: small chromatic clusters (3-5 neighbouring pitch classes),
#   voiced wide so seconds become sevenths and ninths.
# * Cells: 1-3 bar patterns in shifting meters on one rhythmic grid per cell.
# * Crippled symmetry: each repeat of a cell is almost the same; one or two
#   small mutations (semitone, octave, a 16th added to a bar, a nudge ...).
# * Misalignment: each voice loops its own cell length, so voices drift.
# * Recall: earlier sections sometimes return (same field, same cells).
#
# Fixes relative to feldman.py
# * Durations are clamped to whole grid steps (no more 1/16 -> 1/20 on a
#   quintuplet cell); a note with less than one grid step of room is dropped.
# * Mutations that change nothing are not logged, and a repeat whose mutations
#   cancel out (e.g. 3/8 -> 5/16 -> 3/8) logs nothing. A bar's meter is mutated
#   at most once per repeat.
# * The recall memory is capped (rules["memory_size"]) so it can run all day.
def grid_floor(x: F, g: F) -> F:
    """Largest whole number of grid steps that fits in x."""
    return (x // g) * g if x > 0 else F(0)


class FeldmanStyle(Style):
    name = "feldman"

    def __init__(self, rules, seed):
        super().__init__(rules, seed)
        self.memory = deque(maxlen=int(rules.get("memory_size", 16)))
        self.cell_no = 0
        self.pending = []
        self.started = False
        self.force_fresh = False

    # ------------------------------------------------------------------ events
    def react(self, name, args, ctrl):
        if name in ("scene", "artist_change"):
            self.force_fresh = True     # next section: new field, no recall
        return []

    # ------------------------------------------------------------------ form
    def next_section(self, ctrl):
        if self.pending:
            return self.pending.pop(0)
        R = apply_mapping(self.R, ctrl)
        rng = self.rng
        music = self._music_section(R, ctrl)
        if self.started and rng.random() < R["silence_prob"]:
            m = tuple(rng.choice(R["meters"]))
            bars = rng.randint(1, 2)
            self.pending.append(music)
            return Section(style=self.name, kind="silence", tempo_bpm=R["tempo_bpm"],
                           length_q=bar_len(m) * bars, meters=[m] * bars, level_db=R["level_db"])
        self.started = True
        return music

    def _music_section(self, R, ctrl):
        rng = self.rng
        voices = self._voices(R)
        fresh = self.force_fresh
        self.force_fresh = False

        recalled = None
        if self.memory and not fresh and rng.random() < R["recall_prob"]:
            recalled = rng.choice(list(self.memory))
            field, cells = recalled["field"], dict(recalled["cells"])
        else:
            used = [sorted(m["field"]) for m in self.memory]
            field = self._make_field(R, ctrl)
            for attempt in range(30):
                if sorted(field) not in used:
                    break
                field = self._make_field(R, ctrl, biased=attempt < 8)
            cells = {}

        dens = R["density_scale"]
        active = [v for v in voices if rng.random() < min(1.0, v["density"] * dens)] or [rng.choice(voices)]
        lead = rng.choice(active)
        for v in active:
            if v["name"] not in cells:
                self.cell_no += 1
                cells[v["name"]] = self._make_cell(R, v, field, f"c{self.cell_no:03d}")

        reps = rng.randint(*R["repeats"])
        if fresh:
            reps = max(2, reps - 2)
        notes, meters, length, n, log = self._realize(R, lead, cells[lead["name"]], field,
                                                      reps=reps, max_len=F(R["max_section_q"]),
                                                      min_len=F(R["min_section_q"]))
        sec = Section(style=self.name, kind="music", tempo_bpm=R["tempo_bpm"], length_q=length,
                      meters=meters, level_db=R["level_db"])
        info_voices = {lead["name"]: self._cell_info(cells[lead["name"]], n, log)}
        sec.notes[lead["name"]] = notes
        for v in active:
            if v is lead:
                continue
            vn, _, _, n, log = self._realize(R, v, cells[v["name"]], field, target_len=length)
            sec.notes[v["name"]] = vn
            info_voices[v["name"]] = self._cell_info(cells[v["name"]], n, log)
        for v in active:
            sec.instruments[v["name"]] = v["instrument"]
            sec.pans[v["name"]] = v["pan"]

        self.memory.append({"field": field, "cells": {k: c for k, c in cells.items() if k in sec.notes}})
        sec.info = {
            "field": pc_names(field),
            "recalled": recalled is not None,
            "lead": lead["name"],
            "voices": info_voices,
            "effective": {k: R[k] for k in R.get("log_keys", [])},
        }
        return sec

    def _voices(self, R):
        shift = int(R.get("register_shift", 0))
        out = []
        for v in R["voices"]:
            lo, hi = v["range"]
            lo, hi = max(v.get("limits", [21, 108])[0], lo + shift), min(v.get("limits", [21, 108])[1], hi + shift)
            out.append({**v, "range": [lo, hi]})
        return out

    # ------------------------------------------------------------------ building blocks
    def _make_field(self, R, ctrl, biased=True):
        rng = self.rng
        size = rng.randint(*R["field_size"])
        if biased and rng.random() < R["field_root_bias"]:          # colour picks the cluster
            root = (int(round(float(ctrl.get("hue", 0)) * 12)) + rng.choice([-1, 0, 0, 1])) % 12
        else:
            root = rng.randrange(12)
        span = size + (1 if rng.random() < R["field_gap_prob"] else 0)
        pcs = list(range(root, root + span))
        while len(pcs) > size:  # punch a hole inside the cluster
            pcs.pop(rng.randrange(1, len(pcs) - 1))
        return [p % 12 for p in pcs]

    def _voice_chord(self, pcs, lo, hi, min_gap):
        rng = self.rng
        best, best_gap = None, -1
        for _ in range(80):
            pitches = sorted(rng.choice([p for p in range(lo, hi + 1) if p % 12 == pc]) for pc in pcs)
            if len(set(pitches)) < len(pitches):
                continue
            gap = min((b - a for a, b in zip(pitches, pitches[1:])), default=99)
            if gap >= min_gap:
                return pitches
            if gap > best_gap:
                best, best_gap = pitches, gap
        return best or [rng.choice([p for p in range(lo, hi + 1) if p % 12 == pcs[0]])]

    def _random_notes_at(self, R, voice, field, onset, max_len, grid):
        rng = self.rng
        lo, hi = voice["range"]
        n = rng.randint(1, voice["max_notes"])
        pcs = rng.sample(field, min(n, len(field)))
        steps_max = max(1, int(max_len / grid))
        dur = grid * max(1, round(steps_max * rng.random() ** R["sustain_curve"]))
        vel = rng.randint(*R["velocity"])
        return [Note(onset, dur, p, max(1, vel + rng.randint(-3, 3)))
                for p in self._voice_chord(pcs, lo, hi, R["min_chord_gap"])]

    def _make_cell(self, R, voice, field, cid) -> Cell:
        rng = self.rng
        nbars = rng.randint(*R["cell_bars"])
        meters = [tuple(rng.choices(R["meters"], weights=R["meter_weights"])[0]) for _ in range(nbars)]
        gname = rng.choices(list(R["grids"]), weights=[g["weight"] for g in R["grids"].values()])[0]
        grid = F(*R["grids"][gname]["unit"])
        cell = Cell(cid, meters, [], grid, gname)
        total, t = cell.length, F(0)
        for m in meters:
            L = bar_len(m)
            steps = max(1, int(L / grid))
            k = min(rng.randint(*R["events_per_bar"]), steps)
            for s in sorted(rng.sample(range(steps), k)):
                onset = t + s * grid
                cell.notes += self._random_notes_at(R, voice, field, onset, total - onset, grid)
            t += L
        if not cell.notes:
            cell.notes = self._random_notes_at(R, voice, field, F(0), total, grid)
        return cell

    # ------------------------------------------------------------------ crippled symmetry
    def _mutate(self, R, cell: Cell, voice, field, touched: set):
        """Return (new_cell, description or None). One small asymmetry."""
        rng = self.rng
        c = cell.copy()
        lo, hi = voice["range"]
        kinds = R["mutations"]
        kind = rng.choices(list(kinds), weights=list(kinds.values()))[0]
        g = c.grid
        n = rng.choice(c.notes)

        if kind == "semitone":
            new = n.pitch + rng.choice([-1, 1])
            if lo <= new <= hi:
                desc = f"semitone {n.pitch}->{new} @{n.onset}"
                n.pitch = new
                return c, desc
        elif kind == "octave":
            new = n.pitch + rng.choice([-12, 12])
            if lo <= new <= hi:
                desc = f"octave {n.pitch}->{new} @{n.onset}"
                n.pitch = new
                return c, desc
        elif kind == "duration":
            room = grid_floor(c.length - n.onset, g)
            if room >= g:
                new = min(max(g, n.dur + rng.choice([-1, 1]) * g), room)
                if new != n.dur:
                    desc = f"duration {n.dur}->{new} @{n.onset}"
                    n.dur = new
                    return c, desc
        elif kind == "displace":
            new = min(max(F(0), n.onset + rng.choice([-1, 1]) * g), c.length - g)
            if new != n.onset:
                desc = f"displace {n.onset}->{new} pitch {n.pitch}"
                n.onset = new
                n.dur = max(g, min(n.dur, grid_floor(c.length - new, g)))
                return c, desc
        elif kind == "drop" and len(c.notes) > 1:
            c.notes.remove(n)
            return c, f"drop {n.pitch} @{n.onset}"
        elif kind == "add":
            steps = max(1, int(c.length / g))
            onset = rng.randrange(steps) * g
            added = self._random_notes_at(R, voice, field, onset, c.length - onset, g)[:1]
            c.notes += added
            return c, f"add {added[0].pitch} @{onset}"
        elif kind == "meter":
            i = rng.randrange(len(c.meters))
            if ("meter", i) in touched:
                return c, None
            old = c.meters[i]
            n16 = int(bar_len(old) * 4) + rng.choice([-1, 1])
            if n16 >= 2:
                new_m = meter_from_sixteenths(n16)
                delta = bar_len(new_m) - bar_len(old)
                start = sum((bar_len(m) for m in c.meters[:i]), F(0))
                old_end, new_end = start + bar_len(old), start + bar_len(new_m)
                c.meters[i] = new_m
                kept = []
                for note in c.notes:
                    if note.onset >= old_end:
                        note.onset += delta          # later bars slide
                    elif note.onset >= new_end:
                        continue                     # bar shrank under this note
                    room = grid_floor(c.length - note.onset, g)
                    if room < g:
                        continue                     # less than one grid step left
                    note.dur = max(g, min(note.dur, room))
                    kept.append(note)
                if kept:
                    c.notes = kept
                    touched.add(("meter", i))
                    return c, f"meter bar{i + 1} {meter_str(old)}->{meter_str(new_m)}"
        return cell, None  # not applicable; repeat stays exact

    def _realize(self, R, voice, cell, field, reps=None, target_len=None, max_len=None, min_len=F(0)):
        """Loop a cell with crippled-symmetry variants.
        Lead voice: `reps` repeats, extended to reach min_len, cut short at max_len.
        Others: loop until target_len."""
        rng = self.rng
        out, meters, log = [], [], []
        t, prev, i = F(0), cell, 0
        while True:
            if reps is not None:
                if (i >= reps and t >= min_len) or (max_len is not None and i >= 2 and t + prev.length > max_len):
                    break
            elif t >= target_len:
                break
            cur = cell
            if i > 0 and rng.random() < R["mutation_prob"]:
                base = prev if rng.random() < R["accumulate_prob"] else cell
                cur, touched, descs = base, set(), []
                for _ in range(rng.randint(1, R["max_mutations"])):
                    cur, desc = self._mutate(R, cur, voice, field, touched)
                    if desc:
                        descs.append(desc)
                if cur.signature() == base.signature():
                    descs = []                       # the mutations cancelled out
                log += [f"rep {i + 1}: {d}" for d in descs]
            for n in cur.notes:
                onset = t + n.onset
                if target_len is not None and onset >= target_len:
                    continue
                dur = n.dur if target_len is None else min(n.dur, target_len - onset)
                out.append(Note(onset, dur, n.pitch, n.vel))
            meters += cur.meters
            t += cur.length
            prev, i = cur, i + 1
        return out, meters, (t if target_len is None else target_len), i, log

    @staticmethod
    def _cell_info(cell, reps, log):
        return {"cell": cell.cid, "grid": cell.grid_name, "cell_meters": [meter_str(m) for m in cell.meters],
                "cell_length_q": str(cell.length), "repeats": reps, "mutations": log}


# ........ glass.py ........
# Philip Glass, early-to-middle period (Music in Twelve Parts, Einstein on the Beach).
#
# Model
# * Steady eighth-note pulse on electric organs, no dynamics changes, terraced
#   layers instead.
# * Additive process: a figure grows one note at a time (2, 3 ... L notes), each
#   stage repeated a few times, and may shrink back again. Each stage is
#   one bar of k/8, so the meter changes with the process.
# * Cyclic harmony: a short chord progression, one chord per "module", chosen
#   from a vocabulary ordered by tension (calm I-IV ... the Einstein cadence).
# * Two against three: a second organ can loop a figure in triplet eighths
#   against the duple figure.
# * Bass on chord roots, optional sustained winds / voices.
#
# The data steers tempo (motion), harmonic tension (stress), key (hue),
# layering (complexity), organ brightness and register (brightness).
CHORDS = {"maj": [0, 4, 7], "min": [0, 3, 7], "dom7": [0, 4, 7, 10], "min7": [0, 3, 7, 10],
          "maj7": [0, 4, 7, 11], "sus4": [0, 5, 7], "min6": [0, 3, 7, 9]}


class GlassStyle(Style):
    name = "glass"

    def __init__(self, rules, seed):
        super().__init__(rules, seed)
        self.tonic = None

    def react(self, name, args, ctrl):
        if name in ("scene", "artist_change"):
            self.tonic = None
        return []

    # ------------------------------------------------------------------ helpers
    def _chord_tones(self, root_pc, quality, lo, hi):
        pcs = {(root_pc + i) % 12 for i in CHORDS[quality]}
        return [p for p in range(lo, hi + 1) if p % 12 in pcs]

    def _figure(self, tones, length, shape):
        """An arpeggio figure of `length` notes over the chord tones."""
        rng = self.rng
        start = rng.randrange(max(1, len(tones) - length)) if len(tones) > length else 0
        span = tones[start:start + max(3, (length + 1) // 2 + 1)] or tones
        if shape == "up":
            return [span[i % len(span)] for i in range(length)]
        if shape == "updown":
            cyc = span + span[-2:0:-1] if len(span) > 2 else span
            return [cyc[i % len(cyc)] for i in range(length)]
        if shape == "broken":                     # low, high, low, high ...
            half = len(span) // 2 or 1
            lo, hi = span[:half], span[half:] or span
            return [(lo if i % 2 == 0 else hi)[(i // 2) % len(lo if i % 2 == 0 else hi)] for i in range(length)]
        # "turn": neighbour figure around a chord tone
        out, i = [], 0
        while len(out) < length:
            out.append(span[(i * 2) % len(span)])
            if len(out) < length:
                out.append(span[(i * 2 + 1) % len(span)])
            i += 1
        return out

    def _stages(self, R, L):
        rng = self.rng
        kind = rng.choices(list(R["processes"]), weights=list(R["processes"].values()))[0]
        kmin = min(L, R["additive_start"])
        if kind == "additive":
            ks = list(range(kmin, L + 1))
        elif kind == "additive_subtractive":
            ks = list(range(kmin, L + 1)) + list(range(L - 1, kmin - 1, -1))
        elif kind == "subtractive":
            ks = list(range(L, kmin - 1, -1))
        else:  # "repeat"
            ks = [L] * 3
        return kind, ks

    # ------------------------------------------------------------------ form
    def next_section(self, ctrl):
        rng = self.rng
        R = apply_mapping(self.R, ctrl)
        e8 = F(1, 2)                                   # eighth note in quarters
        hue_tonic = int(round(float(ctrl.get("hue", 0)) * 12)) % 12
        if self.tonic is None or rng.random() < R["key_follow_prob"]:
            self.tonic = hue_tonic
        stress = float(ctrl.get("stress", 0.3))
        progs = R["progressions"]
        w = [math.exp(-((p["tension"] - stress) / 0.22) ** 2) + 1e-3 for p in progs]
        prog = rng.choices(progs, weights=w)[0]
        L = rng.randint(*R["figure_len"])
        shape = rng.choice(R["shapes"])
        reps = rng.randint(*R["stage_repeats"])
        layers = int(R["layers"])
        shift = int(R["register_shift"])
        bright = float(R["organ_brightness"])
        vel = int(R["velocity"])

        sec = Section(style=self.name, kind="music", tempo_bpm=R["tempo_bpm"], length_q=F(0),
                      level_db=R["level_db"])
        voices = {v["name"]: v for v in R["voices"]}
        rh_lo, rh_hi = [x + shift for x in voices["organ_rh"]["range"]]
        t, modules = F(0), []
        max_q = F(R["max_section_s"]) * F(R["tempo_bpm"]) / 60
        min_q = F(R["min_section_s"]) * F(R["tempo_bpm"]) / 60
        ci = 0
        while True:
            root, quality = prog["chords"][ci % len(prog["chords"])]
            root_pc = (self.tonic + root) % 12
            tones = self._chord_tones(root_pc, quality, rh_lo, rh_hi)
            fig = self._figure(tones, L, shape)
            kind, ks = self._stages(R, L)
            budget = max_q / max(2, len(prog["chords"]))     # keep one module from eating the section
            m_reps = reps
            while m_reps > 1 and sum(ks) * m_reps * e8 > budget:
                m_reps -= 1
            while len(ks) > 2 and sum(ks) * m_reps * e8 > budget:
                ks = ks[1:] if kind != "subtractive" else ks[:-1]
            m_start = t
            for k in ks:
                for _ in range(m_reps):
                    for j in range(k):
                        sec.notes.setdefault("organ_rh", []).append(
                            Note(t + j * e8, e8 * F(9, 10), fig[j], vel + rng.randint(-3, 3), {"bright": bright}))
                    sec.meters.append((k, 8))
                    t += k * e8
            m_len = t - m_start
            # second organ: triplet-eighth loop against the duple figure
            if layers >= 3:
                lo2, hi2 = [x + shift for x in voices["organ_2"]["range"]]
                fig2 = self._figure(self._chord_tones(root_pc, quality, lo2, hi2), rng.choice([3, 4, 6]), "up")
                e3, s, j = F(1, 3), m_start, 0
                while s < t:
                    sec.notes.setdefault("organ_2", []).append(
                        Note(s, e3 * F(9, 10), fig2[j % len(fig2)], vel - 8, {"bright": bright * 0.8}))
                    s += e3
                    j += 1
            # bass on the root: quarter or half notes
            if layers >= 2:
                blo, bhi = voices["bass"]["range"]
                bp = next(p for p in range(blo, bhi + 1) if p % 12 == root_pc)
                step = F(R["bass_step_q"])
                s = m_start
                while s < t:
                    sec.notes.setdefault("bass", []).append(
                        Note(s, min(step, t - s) * F(9, 10), bp, vel - 4, {"bright": 0.3}))
                    s += step
            # winds: one sustained chord tone per module
            if layers >= 4:
                wlo, whi = [x + shift for x in voices["winds"]["range"]]
                wt = self._chord_tones(root_pc, quality, wlo, whi)
                if wt:
                    sec.notes.setdefault("winds", []).append(
                        Note(m_start, m_len, rng.choice(wt[len(wt) // 2:]), vel - 14))
            modules.append({"chord": f"{pc_names([root_pc])[0]} {quality}", "process": kind,
                            "stages": ks, "repeats": m_reps, "eighths": int(m_len / e8)})
            ci += 1
            done_pass = ci % len(prog["chords"]) == 0
            if t >= max_q or (t >= min_q and done_pass):
                break
        sec.length_q = t
        for name in sec.notes:
            sec.instruments[name] = voices[name]["instrument"]
            sec.pans[name] = voices[name]["pan"]
        sec.info = {"tonic": pc_names([self.tonic])[0], "progression": prog["name"], "figure_len": L,
                    "shape": shape, "layers": layers, "modules": modules,
                    "effective": {k: R[k] for k in R.get("log_keys", [])}}
        return sec


# ........ cage.py ........
# John Cage, as a set of "personalities" chosen by chance and by the data.
#
# Every decision goes through an Oracle: a six-line coin oracle in the manner of
# Cage's I Ching charts. The data never makes a choice directly. It shapes the
# chart (how many of the 64 cells each option gets), and the coins pick from it.
#
# Personalities
#   number_piece  late Number Pieces: single sustained sounds placed in flexible
#                 time brackets (start window / end window), very sparse.
#   sonatas       Sonatas and Interludes: prepared-piano gamut, rhythmic phrases,
#                 micro-macrocosmic form (the whole has the proportions of its parts).
#   changes       Music of Changes: charts of sounds, durations and dynamics, half
#                 of each chart replaced every section ("mobile" / "immobile").
#   ryoanji       Ryoanji: slow glissandi tracing stone outlines over a quiet,
#                 irregular percussion pulse.
#   silence       4'33" spirit: almost nothing is played; the room is the piece.
#
# Which personality plays is chosen at section boundaries: each one's
# affinity is a linear function of the inputs (config/cage.json "affinity"),
# the affinities fill the chart, and the oracle casts.
def fq(x: float) -> F:
    return F(x).limit_denominator(240)


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


class Oracle:
    """Coin oracle. cast() -> hexagram number 1..64 (binary order, not King Wen)."""

    def __init__(self, rng):
        self.rng = rng
        self.casts = 0

    def cast(self) -> int:
        lines = [sum(self.rng.choice((2, 3)) for _ in range(3)) for _ in range(6)]  # 6, 7, 8 or 9
        self.casts += 1
        return 1 + sum((1 if v in (7, 9) else 0) << i for i, v in enumerate(lines))

    @staticmethod
    def chart(options, weights=None) -> list:
        """Spread options over the 64 cells in proportion to their weights."""
        w = [max(0.0, float(x)) for x in (weights or [1] * len(options))]
        tot = sum(w) or 1.0
        raw = [x / tot * 64 for x in w]
        counts = [int(r) for r in raw]
        for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[:64 - sum(counts)]:
            counts[i] += 1
        cells = []
        for opt, c in zip(options, counts):
            cells += [opt] * c
        return cells

    def choose(self, options, weights=None):
        return self.chart(options, weights)[self.cast() - 1]

    def between(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * (self.cast() - 1) / 63

    def integer(self, lo: int, hi: int) -> int:
        return self.choose(list(range(lo, hi + 1)))

    def sample(self, options, k):
        pool, out = list(options), []
        for _ in range(min(k, len(pool))):
            out.append(pool.pop(self.cast() % len(pool)))
        return out


class CageStyle(Style):
    name = "cage"

    def __init__(self, rules, seed):
        super().__init__(rules, seed)
        self.oracle = Oracle(self.rng)
        self.current, self.remaining = None, 0
        self.preparations = self._prepare_piano()
        self.charts = None

    # ------------------------------------------------------------------ preparation table (the gamut)
    def _prepare_piano(self):
        """Fix one preparation per key, once, as on a real prepared piano."""
        o, R = self.oracle, self.R["preparation"]
        kinds, weights = list(R["kinds"]), list(R["kinds"].values())
        table = {}
        for key in range(21, 109):
            kind = o.choose(kinds, weights)
            p = {"kind": kind}
            if kind == "bolt":
                p["ratios"] = [1.0] + sorted(round(o.between(1.25, 7.5), 3) for _ in range(4))
                p["beat_hz"] = round(o.between(0.4, 4.0), 2)
                p["decay"] = round(o.between(0.4, 1.1), 2)
            elif kind == "plastic":
                p["ratios"] = [1.0, round(o.between(2.1, 2.9), 3), round(o.between(3.4, 5.2), 3)]
                p["decay"] = round(o.between(0.25, 1.0), 2)
            elif kind == "rubber":
                p["shift"] = -round(o.between(0, 3), 2)        # semitones flat
                p["decay"] = round(o.between(0.06, 0.35), 3)
            elif kind == "screw":
                p["rattle_hz"] = round(o.between(14, 42), 1)
                p["rattle"] = round(o.between(0.3, 0.9), 2)
            table[key] = p
        return table

    def prep(self, key):
        return {"prep": self.preparations[max(21, min(108, int(round(key))))]}

    # ------------------------------------------------------------------ choosing a personality
    def affinities(self, ctrl):
        out = {}
        for name, coef in self.R["affinity"].items():
            w = coef.get("bias", 0.0) + sum(c * float(ctrl.get(k, 0.5)) for k, c in coef.items() if k != "bias")
            out[name] = round(max(0.02, w), 3)
        return out

    def react(self, name, args, ctrl):
        if name in ("scene", "artist_change", "personality_change"):
            self.remaining = 0
            return []
        if name != "stroke" or not self.current:
            return []
        prob = self.R["stroke_response"].get(self.current, 0.0)
        if self.oracle.between(0, 1) >= prob:
            return []
        x, y, inten = (list(args) + [0.5, 0.5, 0.5])[:3]
        x, y, inten = float(x), float(y), float(inten)
        pan = max(-1.0, min(1.0, x * 2 - 1))
        pitch = int(round(lerp(36, 96, 1 - y)))
        vel = int(lerp(15, 80, inten))
        if self.current == "ryoanji":
            return [("stroke", "wood", pan, Note(F(0), F(1), 45 + self.oracle.integer(-2, 2), vel // 2))]
        if self.current == "number_piece":
            return [("stroke", "sine_tone", pan, Note(F(0), F(6), pitch, vel // 2))]
        if self.current == "silence":
            return [("stroke", "vibraphone", pan, Note(F(0), F(4), pitch, max(8, vel // 3)))]
        inst = "prepared_piano" if self.current == "sonatas" else "piano"
        return [("stroke", inst, pan, Note(F(0), F(3), pitch, vel, self.prep(pitch) if inst == "prepared_piano" else None))]

    def next_section(self, ctrl):
        aff = self.affinities(ctrl)
        forced = ctrl.get("personality", "auto")
        if forced in self.R["personalities"]:
            self.current, self.remaining = forced, 1
        elif self.remaining <= 0 or self.current is None:
            names = list(aff)
            self.current = self.oracle.choose(names, [aff[n] for n in names])
            self.remaining = self.oracle.choose(self.R["persist_sections"])
        self.remaining -= 1
        P = apply_mapping(self.R["personalities"][self.current], ctrl)
        before = self.oracle.casts
        sec = getattr(self, f"_{self.current}")(P, ctrl)
        sec.style = self.name
        sec.level_db = P.get("level_db", 0.0)
        sec.info = {"personality": self.current, "affinities": aff, "oracle_casts": self.oracle.casts - before,
                    **sec.info}
        return sec

    # ------------------------------------------------------------------ helpers
    def _add(self, sec, voice, inst, pan, note):
        sec.notes.setdefault(voice, []).append(note)
        sec.instruments[voice] = inst
        sec.pans[voice] = pan

    @staticmethod
    def _sec(length_s, tempo=60.0, meters=None):
        length = fq(length_s)
        return Section(style="cage", kind="music", tempo_bpm=tempo, length_q=length,
                       meters=meters or [(4, 4)] * max(1, int(length // 4)))

    # ------------------------------------------------------------------ personalities
    def _number_piece(self, P, ctrl):
        o = self.oracle
        length = o.choose(P["lengths"])
        sec = self._sec(length)
        players = o.sample(P["pool"], int(P["players"]))
        brackets = {}
        for v in players:
            t, log = 0.0, []
            while t < length - 4:
                b = o.choose(P["bracket_s"])
                half = b / 2
                if o.between(0, 1) >= P["rest_prob"]:
                    start = o.between(t, t + half * 0.8)
                    end = min(length, o.between(t + half, t + b))
                    if end - start >= 2:
                        pitch = o.integer(*v["range"])
                        vel = o.integer(*P["velocity"])
                        self._add(sec, v["name"], v["instrument"], v["pan"],
                                  Note(fq(start), fq(end - start), pitch, vel))
                        log.append(f"{mmss(t)}<->{mmss(t + half)} / {mmss(t + half)}<->{mmss(t + b)}: "
                                   f"{pitch} {mmss(start)}-{mmss(end)}")
                t += b + o.choose(P["gap_s"])
            brackets[v["name"]] = log
        sec.info = {"brackets": brackets}
        if not sec.notes:
            sec.kind = "silence"
        return sec

    def _sonatas(self, P, ctrl):
        o = self.oracle
        tempo = round(P["tempo_bpm"] * o.between(0.92, 1.08))
        props = o.choose(P["proportions"])
        N = sum(props)
        bar_q = F(2)                                   # 2/4 bars
        max_bars = P["max_seconds"] * tempo / 60 / 2
        scale = min(1.0, max_bars / (N * N))
        keys = o.sample(list(range(P["gamut_range"][0], P["gamut_range"][1] + 1)), int(P["gamut_size"]))
        hi = sorted(k for k in keys if k >= 60) or keys
        lo = sorted(k for k in keys if k < 60) or keys
        stress = float(ctrl.get("stress", 0.5))
        rhythms = P["rhythms"]
        rweights = [(len(r) + 0.5) ** (stress * 2 - 1) for r in rhythms]
        sec_notes, bar, plan = [], 0, []
        for big in props:
            vel = o.integer(*P["velocity"])
            for small in props:
                bars = max(1, round(big * small * scale))
                plan.append(bars)
                motif_r = o.choose(rhythms, rweights)
                motif_k = o.sample(hi, o.integer(1, 3))
                lh_on = o.between(0, 1) < P["lh_prob"]
                lh_k = o.sample(lo, o.integer(1, 2))
                for b in range(bars):
                    act = o.choose(["repeat", "rhythm", "sound", "rest"], P["variation_weights"])
                    if act == "rhythm":
                        motif_r = o.choose(rhythms, rweights)
                    elif act == "sound":
                        motif_k = o.sample(hi, o.integer(1, 3))
                    if act == "rest" or (b == bars - 1 and bars > 2 and o.between(0, 1) < 0.5):
                        bar += 1
                        continue
                    t0 = bar * bar_q
                    for i, pos in enumerate(motif_r):
                        nxt = motif_r[i + 1] if i + 1 < len(motif_r) else 8
                        onset = t0 + F(pos, 4)
                        dur = F(max(1, nxt - pos), 4) * o.choose([1, 1, 2, 4])
                        key = motif_k[i % len(motif_k)]
                        sec_notes.append(("rh", Note(onset, dur, key, max(1, vel + o.integer(-6, 6)), self.prep(key))))
                        if lh_on and i % 2 == 0:
                            lk = lh_k[(i // 2) % len(lh_k)]
                            sec_notes.append(("lh", Note(onset, dur, lk, max(1, vel - 6), self.prep(lk))))
                    bar += 1
        sec = Section(style="cage", kind="music", tempo_bpm=tempo, length_q=bar * bar_q, meters=[(2, 4)] * bar)
        for voice, n in sec_notes:
            self._add(sec, f"prepared_{voice}", "prepared_piano", 0.2 if voice == "rh" else -0.2, n)
        sec.info = {"proportions": props, "phrase_bars": plan, "gamut": sorted(keys),
                    "gamut_preparations": {k: self.preparations[k]["kind"] for k in sorted(keys)}}
        if not sec.notes:
            sec.kind = "silence"
        return sec

    def _changes(self, P, ctrl):
        o = self.oracle
        if self.charts is None:
            self.charts = {k: [self._chart_entry(k, P) for _ in range(64)] for k in ("sounds", "durations", "dynamics")}
        else:                                            # mobile half of every chart is replaced
            for k, chart in self.charts.items():
                for i in o.sample(range(64), 32):
                    chart[i] = self._chart_entry(k, P)
        length = o.choose(P["lengths"])
        sec = self._sec(length)
        layers = int(P["layers"])
        speed = P["speed"]
        for layer in range(layers):
            t = o.between(0, 2)
            voice = f"piano_{layer + 1}"
            pan = lerp(-0.5, 0.5, layer / max(1, layers - 1)) if layers > 1 else 0.0
            while t < length:
                s = self.charts["sounds"][o.cast() - 1]
                d = self.charts["durations"][o.cast() - 1]
                v = self.charts["dynamics"][o.cast() - 1]
                if s:
                    ring = min(length - t, d * o.choose([1, 1, 2, 3]))
                    for p in s:
                        self._add(sec, voice, "piano", pan, Note(fq(t), fq(max(0.1, ring)), p, v))
                t += d / speed
        sec.info = {"layers": layers, "mobile_charts": True}
        return sec

    def _chart_entry(self, kind, P):
        o = self.oracle
        if kind == "sounds":
            r = o.between(0, 1)
            if r < P["silence_share"]:
                return []
            lo, hi = P["range"]
            if r < 0.7:
                return [o.integer(lo, hi)]
            n = o.integer(2, 4)
            return sorted({o.integer(lo, hi) for _ in range(n)})
        if kind == "durations":
            return round(o.choose(P["durations"]) * o.choose([1, 1, 1.5, 0.75]), 3)
        return o.integer(*P["velocity"])

    def _ryoanji(self, P, ctrl):
        o = self.oracle
        length = o.choose(P["lengths"])
        sec = self._sec(length)
        nglide = int(P["glide_voices"])
        speed = 1 + float(ctrl.get("motion", 0.3))
        for g in range(nglide):
            voice = f"glide_{g + 1}"
            inst = P["glide_instruments"][g % len(P["glide_instruments"])]
            pan = lerp(-0.6, 0.6, g / max(1, nglide - 1)) if nglide > 1 else 0.0
            t = o.between(0, 3)
            lo, hi = P["glide_range"]
            while t < length - 2:
                dur = min(length - t, o.between(*P["glide_s"]) / speed)
                start = o.integer(lo, hi)
                end = start + o.choose([-1, 1]) * round(o.between(0.5, 4), 2)
                self._add(sec, voice, inst, pan,
                          Note(fq(t), fq(dur), start, o.integer(*P["velocity"]), {"glide_to": end}))
                t += dur + o.choose(P["gap_s"])
        pattern = [o.choose(P["pulse_s"]) for _ in range(o.integer(5, 9))]
        t, i = o.between(0, 1), 0
        while t < length:
            self._add(sec, "pulse", "wood", 0.1,
                      Note(fq(t), F(1, 2), P["pulse_pitch"] + o.choose([0, 0, 0, -1, 2]), o.integer(*P["pulse_velocity"])))
            t += pattern[i % len(pattern)]
            i += 1
        sec.info = {"glide_voices": nglide, "pulse_pattern_s": pattern}
        return sec

    def _silence(self, P, ctrl):
        o = self.oracle
        length = o.choose(P["lengths"])
        sec = self._sec(length)
        k = o.choose(P["sounds"])
        for _ in range(k):
            v = o.choose(P["pool"])
            self._add(sec, v["name"], v["instrument"], v["pan"],
                      Note(fq(o.between(1, length - 4)), fq(o.between(2, 6)), o.integer(*v["range"]),
                           o.integer(*P["velocity"])))
        sec.info = {"room": True, "sounds": k}
        if not sec.notes:
            sec.kind = "silence"
        return sec


COMPOSERS = {"feldman": FeldmanStyle, "glass": GlassStyle, "cage": CageStyle}


# ---- 4d. Data -> controls -> composed notes ---------------------------------
def build_controls(df, source, seconds):
    """Return ctrl_at(t): the three data values, scaled 0..1, at time t.

    The piece walks through the semester (or year) in order, giving every
    week (or day) the same share of the running time. With the cohort
    mean, each value is scaled between its lowest and highest weekly mean;
    with one participant, between the 2nd and 98th percentile of everyone.
    """
    col_idx = 1 if source == "twin" else 2
    period_col = "week" if source == "twin" else "dayofyear"
    cols = {k: v[col_idx] for k, v in ART_MAPPING.items()}
    track = {}
    for key, col in cols.items():
        if source == "twin" and SCORE_PARTICIPANT:
            one = df[df["participant_id"] == SCORE_PARTICIPANT].sort_values(period_col)
            if one.empty:
                raise ValueError(f"SCORE_PARTICIPANT {SCORE_PARTICIPANT!r} is not in the twin data")
            series = one.set_index(period_col)[col]
            lo, hi = np.percentile(df[col], [2, 98])
        else:
            series = df.groupby(period_col)[col].mean().sort_index()
            lo, hi = series.min(), series.max()
        track[key] = np.clip((series.values - lo) / max(hi - lo, 1e-9), 0, 1)
    periods = series.index.values
    span = seconds / len(periods)            # seconds of music per week (or day)

    def ctrl_at(t):
        # mean of the data over the next CONTROL_WINDOW seconds of the piece
        ts = np.arange(t, t + CONTROL_WINDOW, 0.5)
        idx = np.minimum((ts / span).astype(int), len(periods) - 1)
        p, a, r = (float(track[k][idx].mean()) for k in ("pitch", "amplitude", "rhythm"))
        # The three named inputs, plus the names the modules read directly:
        # hue (key / cluster root), stress (harmonic tension) and brightness
        # belong to pitch; motion and complexity belong to rhythm.
        return {"pitch": p, "amplitude": a, "rhythm": r,
                "stress": p, "hue": p, "brightness": p, "motion": r, "complexity": r,
                "personality": "auto",
                "period": int(periods[min(int(t / span), len(periods) - 1)])}
    return ctrl_at, cols


def compose(composer, ctrl_at, seconds, seed):
    """Ask the composer module for sections until the piece is full.

    Each section is composed from the data values at the moment it starts.
    Returns the notes (in seconds) and a log of the sections."""
    style = COMPOSERS[composer](load_rules(composer), seed)
    style.react("scene", (), ctrl_at(0.0))
    notes, log, t, k = [], [], 0.0, 0
    while t < seconds:
        ctrl = ctrl_at(t)
        sec = style.next_section(ctrl)
        spq = 60.0 / float(sec.tempo_bpm)
        gain = 10 ** (float(sec.level_db) / 20)
        for voice, voice_notes in sec.notes.items():
            for n in voice_notes:
                onset = t + float(n.onset) * spq
                if onset < seconds:
                    notes.append({"onset_s": onset, "dur_s": max(0.05, float(n.dur) * spq),
                                  "pitch": float(n.pitch), "vel": int(n.vel), "gain": gain,
                                  "voice": voice, "instrument": sec.instruments[voice],
                                  "pan": float(sec.pans[voice]), "params": n.params, "section": k})
        length = max(0.5, float(sec.length_q) * spq)
        log.append({"section": k, "start_s": round(t, 2), "length_s": round(length, 2), "kind": sec.kind,
                    "tempo_bpm": round(float(sec.tempo_bpm), 1), "level_db": round(float(sec.level_db), 2),
                    "period": ctrl["period"], "pitch": round(ctrl["pitch"], 3),
                    "amplitude": round(ctrl["amplitude"], 3), "rhythm": round(ctrl["rhythm"], 3),
                    "notes": sum(len(v) for v in sec.notes.values()),
                    "info": json.dumps(sec.info, default=str)})
        t += length
        k += 1
    score = pd.DataFrame(notes).sort_values("onset_s").reset_index(drop=True)
    return score, pd.DataFrame(log)


def add_sound_features(score):
    """What the image is allowed to see: the sound itself, on 0..1 scales.

    s_pitch  pitch height within the piece's range
    s_amp    loudness of the note (velocity x section level)
    s_rate   rhythm: how many notes began in the two seconds before this one
    """
    lo, hi = np.percentile(score["pitch"], [2, 98])
    score["s_pitch"] = np.clip((score["pitch"] - lo) / max(hi - lo, 1e-9), 0, 1)
    loud = (score["vel"] / 127.0) ** 1.2 * score["gain"]
    score["s_amp"] = np.clip(loud / max(np.percentile(loud, 98), 1e-9), 0, 1)
    onsets = score["onset_s"].values
    count = np.arange(len(onsets)) - np.searchsorted(onsets, onsets - 2.0)
    score["s_rate"] = np.clip(count / max(np.percentile(count, 95), 4), 0, 1)
    return score


# ---- 4e. Notes -> audio -----------------------------------------------------
def midi_hz(p):
    return 440.0 * 2 ** ((np.asarray(p, float) - 69) / 12)


SUSTAINED = {   # instrument: (harmonic weights, attack s, release s, vibrato depth)
    "sine_tone": ([1.0], 0.9, 1.2, 0.0),
    "flute":     ([1.0, 0.35, 0.12, 0.05], 0.12, 0.25, 0.002),
    "winds":     ([1.0, 0.5, 0.3, 0.12, 0.06], 0.15, 0.30, 0.002),
    "voice":     ([1.0, 0.6, 0.25, 0.3, 0.1], 0.25, 0.40, 0.004),
    "strings":   ([1.0, 0.6, 0.45, 0.3, 0.2, 0.12], 0.35, 0.50, 0.003),
}


def render_note(inst, pitch, dur, params, rng):
    """One note as a mono signal with peak near 1. Simple additive models."""
    sr, params = AUDIO_RATE, params or {}
    hz = float(midi_hz(pitch))

    def struck(partials, tail):
        """Decaying partials [(ratio, weight, decay s)], damped after the key is released."""
        n = int((dur + tail) * sr)
        t = np.arange(n) / sr
        sig = sum(w * np.sin(2 * np.pi * hz * r * t) * np.exp(-t / tau)
                  for r, w, tau in partials if hz * r < sr / 2.2)
        sig = sig * (1 - np.exp(-t / 0.004))
        sig[t > dur] *= np.exp(-(t[t > dur] - dur) / (tail / 4))
        return sig

    if inst == "prepared_piano" and params.get("prep", {}).get("kind", "none") != "none":
        p = params["prep"]
        if p["kind"] == "bolt":            # inharmonic, bell-like, slowly beating
            parts = []
            for i, r in enumerate(p["ratios"]):
                parts += [(r, 0.8 / (i + 1), p["decay"] * 1.6), (r + p["beat_hz"] / hz, 0.5 / (i + 1), p["decay"] * 1.6)]
            return struck(parts, 0.6)
        if p["kind"] == "plastic":         # dull, woody, a few stretched partials
            return struck([(r, 1.0 / (i + 1), p["decay"]) for i, r in enumerate(p["ratios"])], 0.3)
        if p["kind"] == "rubber":          # flat, muted thud
            hz *= 2 ** (p["shift"] / 12)
            return struck([(1, 1.0, p["decay"]), (2, 0.3, p["decay"] / 2)], 0.1)
        if p["kind"] == "screw":           # piano tone with a rattle
            sig = render_note("piano", pitch, dur, None, rng)
            t = np.arange(len(sig)) / sr
            buzz = 1 - p["rattle"] * 0.5 * (1 + np.sign(np.sin(2 * np.pi * p["rattle_hz"] * t)))
            return sig * buzz + 0.05 * p["rattle"] * rng.normal(0, 1, len(sig)) * np.exp(-t / 0.15)
    if inst in ("piano", "prepared_piano"):
        tau = float(np.clip(2.4 * (220 / hz) ** 0.5, 0.3, 5.0))
        return struck([(k * (1 + 0.0004 * k * k) ** 0.5, 1 / k ** 1.3, tau / (0.6 + 0.4 * k))
                       for k in range(1, 9)], 1.2)
    if inst in ("vibraphone", "celesta"):
        scale = (1.0 if inst == "vibraphone" else 0.45) * float(np.clip((330 / hz) ** 0.3, 0.5, 1.6))
        sig = struck([(1, 1.0, 3.0 * scale), (4, 0.30, 1.0 * scale), (10, 0.08, 0.3 * scale)], 1.6)
        if inst == "vibraphone":
            sig *= 1 + 0.15 * np.sin(2 * np.pi * 4.5 * np.arange(len(sig)) / sr)
        return sig
    if inst == "wood":
        n = int(0.4 * sr)
        t = np.arange(n) / sr
        return ((np.sin(2 * np.pi * hz * t) + 0.5 * np.sin(2 * np.pi * hz * 2.7 * t)) * np.exp(-t / 0.05)
                + 0.5 * rng.normal(0, 1, n) * np.exp(-t / 0.004))
    if inst == "organ":
        b = 1.2 * float(params.get("bright", 0.5))
        weights, attack, release, vib = [1.0, 0.7 * b, 0.5 * b, 0.35 * b, 0.2 * b * b, 0.12 * b * b], 0.006, 0.03, 0.0
    else:
        weights, attack, release, vib = SUSTAINED.get(inst, SUSTAINED["flute"])
    attack, release = min(attack, dur / 3), min(release, max(dur, 0.05))
    n = int((dur + release) * sr)
    t = np.arange(n) / sr
    pitch_curve = np.full(n, float(pitch))
    if "glide_to" in params:               # glissando: straight line in pitch over the note
        pitch_curve = np.interp(t, [0, dur], [float(pitch), float(params["glide_to"])])
    freq = midi_hz(pitch_curve) * (1 + vib * np.sin(2 * np.pi * 5.2 * t))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    sig = sum(w * np.sin(k * phase) for k, w in enumerate(weights, 1) if hz * k < sr / 2.2)
    env = np.minimum(1, t / max(attack, 1e-3)) * np.clip((dur + release - t) / release, 0, 1)
    return sig * env / sum(weights)


INSTRUMENT_LEVEL = {"organ": 0.55, "wood": 0.5, "sine_tone": 0.6, "strings": 0.8, "voice": 0.8}


def synthesize(score, seconds, reverb, path, rng):
    """Render every note and write a stereo WAV with a little room reverb."""
    sr = AUDIO_RATE
    n_total = int((seconds + 4) * sr)
    audio = np.zeros((n_total, 2), np.float32)
    for ev in score.itertuples():
        sig = render_note(ev.instrument, ev.pitch, ev.dur_s, ev.params, rng)
        sig = sig * ((ev.vel / 127.0) ** 1.3 * ev.gain * INSTRUMENT_LEVEL.get(ev.instrument, 1.0))
        start = int(ev.onset_s * sr)
        sig = sig[:max(0, n_total - start)].astype(np.float32)
        angle = (ev.pan + 1) * np.pi / 4
        audio[start:start + len(sig), 0] += sig * np.cos(angle)
        audio[start:start + len(sig), 1] += sig * np.sin(angle)
    if reverb > 0:
        t = np.arange(int(2.4 * sr)) / sr
        wet = np.empty_like(audio)
        for ch in range(2):
            ir = gaussian_filter(rng.normal(0, 1, len(t)), 2) * np.exp(-t / 0.55)
            ir[:int(0.012 * sr)] = 0
            wet[:, ch] = fftconvolve(audio[:, ch], ir / np.sqrt((ir ** 2).sum()))[:n_total]
        audio += reverb * wet
    audio = audio[:int(seconds * sr)]
    fade = int(1.5 * sr)
    audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    audio *= 0.89 / max(float(np.abs(audio).max()), 1e-9)
    wavfile.write(path, sr, (audio * 32767).astype(np.int16))
    return path


# ---- 4f. Sound -> visuals ---------------------------------------------------
# Each renderer reads only the sound features of the notes:
#   colour       <- pitch      (s_pitch, or the pitch class)
#   line strokes <- amplitude  (s_amp)
#   nodes        <- rhythm     (s_rate)
def ramp_colour(stops, x, amp=1.0):
    """Colour along a ramp of stops at position x; saturation follows amplitude."""
    pal = np.asarray(stops, float)
    pos = float(np.clip(x, 0, 1)) * (len(pal) - 1)
    i = min(int(pos), len(pal) - 2)
    rgb = pal[i] + (pal[i + 1] - pal[i]) * (pos - i)
    if SATURATION_FROM_AMPLITUDE:
        h, s, v = colorsys.rgb_to_hsv(*(rgb / 255))
        rgb = np.array(colorsys.hsv_to_rgb(h, s * (0.78 + 0.22 * amp), v)) * 255
    return tuple(int(round(c)) for c in rgb)


def _clip_box(canvas, x0, y0, x1, y1):
    return (int(max(0, np.floor(x0))), int(max(0, np.floor(y0))),
            int(min(canvas.width, np.ceil(x1))), int(min(canvas.height, np.ceil(y1))))


def stamp_disc(canvas, x, y, r, colour, ss=2):
    """Antialiased filled circle."""
    x0, y0, x1, y1 = _clip_box(canvas, x - r - 2, y - r - 2, x + r + 2, y + r + 2)
    if x1 <= x0 or y1 <= y0:
        return
    mask = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
    ImageDraw.Draw(mask).ellipse([(x - r - x0) * ss, (y - r - y0) * ss, (x + r - x0) * ss, (y + r - y0) * ss], fill=255)
    canvas.paste(colour, (x0, y0), mask.reduce(ss))


class HeatMosaicPiece:
    """After Animated_Geometric_Heatmap_Mosaic.gif: soft rectangular colour
    fields under a white grid.

    colour  Each note warms a rectangular field toward the colour of its
            pitch (low = blue, through magenta and red, high = orange).
            High notes sit near the top, long notes make large fields.
    lines   The field's edges are drawn as white grid lines. Louder notes
            draw brighter, thicker lines that run further across the canvas.
    nodes   Faster rhythm subdivides the field into a finer grid, and a node
            is placed at every intersection.
    """
    UX, UY = 32, 18          # the lattice all fields snap to
    LINE_SECONDS = 7         # how long a grid line stays visible
    COOL_HALF_LIFE = 45      # seconds for a field to fade halfway to the ground

    def __init__(self, size, rng):
        self.W, self.H = size
        self.rng = rng
        image_name = "Animated Geometric Heatmap Mosaic.gif"
        image_paths = [
            Path.cwd() / "Image" / image_name,
            Path.cwd().parent / "Image" / image_name,
        ]
        if "__file__" in globals():
            image_paths.insert(0, Path(__file__).resolve().parent.parent / "Image" / image_name)
        reference_path = next((path for path in image_paths if path.is_file()), None)
        if reference_path is None:
            raise FileNotFoundError(f"Could not locate reference image {image_name!r}")
        gif = Image.open(reference_path).convert("RGB")
        self.reference_frames = [
            frame.copy().resize(size, Image.Resampling.LANCZOS)
            for frame in ImageSequence.Iterator(gif)
        ]
        self.fw, self.fh = max(64, self.W // 8), max(36, self.H // 8)
        self.base = np.array(HEAT_STOPS[0], np.float32) * 0.6
        self.field = np.tile(self.base, (self.fh, self.fw, 1))
        self.mottle = 1 + 0.3 * gaussian_filter(rng.normal(0, 1, (self.fh, self.fw, 1)), (1.2, 1.2, 0))
        self.lines = Image.new("L", size, 0)
        step = max(1, int(round(255 / (self.LINE_SECONDS * VIDEO_FPS))))
        self.fade_lut = [max(0, v - step) for v in range(256)]
        self.cool = 1 - 0.5 ** (1 / (self.COOL_HALF_LIFE * VIDEO_FPS))

    def add_event(self, ev):
        rng, ux, uy = self.rng, self.W / self.UX, self.H / self.UY
        wu = int(np.clip(round(4 + 2.4 * ev.dur_s + rng.integers(-1, 4)), 3, 16))
        hu = int(np.clip(round(3 + 1.5 * ev.dur_s + rng.integers(-1, 3)), 2, 10))
        cx = (0.5 + 0.40 * ev.pan) * self.UX + rng.normal(0, 4.5)
        cy = (0.08 + 0.84 * (1 - ev.s_pitch)) * self.UY + rng.normal(0, 3.0)
        x0 = int(np.clip(round(cx - wu / 2), 0, self.UX - wu))
        y0 = int(np.clip(round(cy - hu / 2), 0, self.UY - hu))
        x1, y1 = x0 + wu, y0 + hu

        # colour <- pitch
        colour = np.array(ramp_colour(HEAT_STOPS, ev.s_pitch, ev.s_amp), np.float32)
        block = self.field[y0 * self.fh // self.UY:y1 * self.fh // self.UY,
                           x0 * self.fw // self.UX:x1 * self.fw // self.UX]
        block += (colour - block) * (0.7 + 0.3 * ev.s_amp)

        # line strokes <- amplitude
        d = ImageDraw.Draw(self.lines)
        k = self.H / 1080
        lw = max(1, int(round(k * (1 + 1.6 * ev.s_amp))))
        level = int(110 + 145 * ev.s_amp)
        reach = ev.s_amp ** 1.5 * 0.6 * self.W
        xs, ys = (x0 * ux, x1 * ux), (y0 * uy, y1 * uy)
        for x in xs:
            d.line([(x, ys[0] - reach), (x, ys[1] + reach)], fill=level, width=lw)
        for y in ys:
            d.line([(xs[0] - reach, y), (xs[1] + reach, y)], fill=level, width=lw)

        # nodes <- rhythm
        n = int(round(ev.s_rate * 3))
        gx, gy = np.linspace(xs[0], xs[1], n + 2), np.linspace(ys[0], ys[1], n + 2)
        for x in gx[1:-1]:
            d.line([(x, ys[0]), (x, ys[1])], fill=int(level * 0.55), width=max(1, int(k)))
        for y in gy[1:-1]:
            d.line([(xs[0], y), (xs[1], y)], fill=int(level * 0.55), width=max(1, int(k)))
        r = self.H * (0.0020 + 0.0022 * ev.s_rate)
        for x in gx:
            for y in gy:
                d.ellipse([x - r, y - r, x + r, y + r], fill=min(255, level + 40))

    def frame(self, t):
        self.field += (self.base - self.field) * self.cool
        small = np.clip(gaussian_filter(self.field, (1.0, 1.0, 0)) * self.mottle, 0, 255).astype(np.uint8)
        img = Image.fromarray(small).resize((self.W, self.H), Image.BICUBIC)
        self.lines = self.lines.point(self.fade_lut)
        img.paste((255, 255, 255), (0, 0), self.lines)
        frame_no = int(t * 6) % len(self.reference_frames)
        reference = self.reference_frames[frame_no]
        return Image.blend(reference, img, 0.42)


class StainedGlassPiece:
    """After Vibrant_Geometric_Stained_Glass_Lattice.png: flat bright leaf shapes with
    white outlines, fanning out from white nodes.

    colour  Each note is one leaf; its colour is its pitch class.
    lines   The white outline is drawn thicker for louder notes.
    nodes   Each voice plays around a node. Faster rhythm makes the nodes
            larger and moves the voice to a new node sooner, so there are more.
    Leaf size follows note length and register (long or low = large); the
    direction of a leaf follows its pitch.
    """

    def __init__(self, size, rng):
        self.W, self.H = size
        self.rng = rng
        self.canvas = Image.new("RGB", size, RAINBOW_GROUND)
        self.centres = {}
        image_name = "Vibrant Geometric Stained Glass Lattice.png"
        image_paths = [
            Path.cwd() / "Image" / image_name,
            Path.cwd().parent / "Image" / image_name,
        ]
        if "__file__" in globals():
            image_paths.insert(0, Path(__file__).resolve().parent.parent / "Image" / image_name)
        reference_path = next((path for path in image_paths if path.is_file()), None)
        if reference_path is None:
            raise FileNotFoundError(f"Could not locate reference image {image_name!r}")
        self.reference = Image.open(reference_path).convert("RGB").resize(
            size, Image.Resampling.LANCZOS)

    def _leaf(self, a, b, colour, width, ss=2):
        """Filled lens between points a and b with a white outline."""
        rng = self.rng
        chord = b - a
        L = float(np.hypot(*chord))
        normal = np.array([-chord[1], chord[0]]) / max(L, 1e-6)
        u = np.linspace(0, 1, 26)[:, None]
        bow = 4 * u * (1 - u)
        side1 = a + chord * u + normal * bow * L * rng.uniform(0.16, 0.40)
        side2 = a + chord * u - normal * bow * L * rng.uniform(0.02, 0.26)
        pts = np.vstack([side1, side2[::-1]])
        pad = width + 3
        x0, y0, x1, y1 = _clip_box(self.canvas, pts[:, 0].min() - pad, pts[:, 1].min() - pad,
                                   pts[:, 0].max() + pad, pts[:, 1].max() + pad)
        if x1 <= x0 or y1 <= y0:
            return
        q = [tuple(p) for p in (pts - (x0, y0)) * ss]
        fill = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
        ImageDraw.Draw(fill).polygon(q, fill=255)
        edge = Image.new("L", fill.size, 0)
        ImageDraw.Draw(edge).line(q + q[:2], fill=255, width=max(2, int(round(width * ss))), joint="curve")
        self.canvas.paste(colour, (x0, y0), fill.reduce(ss))
        self.canvas.paste((255, 255, 255), (x0, y0), edge.reduce(ss))

    def add_event(self, ev):
        rng, W, H = self.rng, self.W, self.H
        c = self.centres.get(ev.voice)
        if c is None or ev.onset_s - c["born"] > c["hold"]:
            c = {"pos": rng.uniform([-0.02 * W, -0.02 * H], [1.02 * W, 1.02 * H]), "born": ev.onset_s,
                 "hold": 1.0 + 3.0 * (1 - ev.s_rate), "turn": rng.uniform(0, 2 * np.pi)}
            self.centres[ev.voice] = c
        pc = int(round(ev.pitch)) % 12
        angle = c["turn"] + 2 * np.pi * pc / 12 + 0.4 * (int(round(ev.pitch)) // 12)
        length = H * (0.09 + 0.26 * np.sqrt(min(ev.dur_s, 3.0) / 3.0) + 0.14 * (1 - ev.s_pitch))
        tip = c["pos"] + length * np.array([np.cos(angle), np.sin(angle)])

        colour = np.array(RAINBOW_COLOURS[pc * len(RAINBOW_COLOURS) // 12], float)     # colour <- pitch
        if SATURATION_FROM_AMPLITUDE:
            h, s, v = colorsys.rgb_to_hsv(*(colour / 255))
            colour = np.array(colorsys.hsv_to_rgb(h, s * (0.8 + 0.2 * ev.s_amp), v)) * 255
        width = H * (0.0022 + 0.0075 * ev.s_amp)                                    # lines <- amplitude
        self._leaf(c["pos"], tip, tuple(int(v) for v in colour), width)
        stamp_disc(self.canvas, *tip, H * (0.004 + 0.007 * ev.s_rate), (255, 255, 255))   # nodes <- rhythm
        stamp_disc(self.canvas, *c["pos"], H * (0.007 + 0.013 * ev.s_rate), (255, 255, 255))

    def frame(self, t):
        return Image.blend(self.reference, self.canvas, 0.38)


class ConstellationPiece:
    """After Fiery_Neural_Network_Constellation-1.png: glowing nodes joined by
    fine lines over the reference image.

    colour  A note's pitch sets its colour and its place from left to right
            (low = red on the left, through orange and white, high = blue).
    lines   Louder notes connect to more of their neighbours and throw more,
            longer, brighter rays.
    nodes   Faster rhythm makes larger, brighter nodes and scatters more
            small points around them.
    A node stays lit while its note sounds; everything else fades back to the
    reference image.
    """
    FADE_SECONDS = 10

    def __init__(self, size, rng):
        self.W, self.H = size
        self.rng = rng
        image_name = "Fiery Neural Network Constellation-1.png"
        image_paths = [
            Path.cwd() / "Image" / image_name,
            Path.cwd().parent / "Image" / image_name,
        ]
        if "__file__" in globals():
            image_paths.insert(0, Path(__file__).resolve().parent.parent / "Image" / image_name)
        reference_path = next((path for path in image_paths if path.is_file()), None)
        if reference_path is None:
            raise FileNotFoundError(f"Could not locate reference image {image_name!r}")
        self.reference = Image.open(reference_path).convert("RGB").resize(
            size, Image.Resampling.LANCZOS)
        self.ground = Image.new("RGB", size, FIRE_GROUND)
        self.canvas = self.ground.copy()
        step = max(1, int(round(255 / (self.FADE_SECONDS * VIDEO_FPS))))
        self.fade = Image.new("RGB", size, (step, step, step))
        self.nodes = deque(maxlen=140)
        self.active = []
        self.sprites = {}

    def _add(self, box, patch):
        self.canvas.paste(ImageChops.add(self.canvas.crop(box), patch), box)

    def _glow(self, x, y, r, colour, strength):
        r = max(2, int(r))
        if r not in self.sprites:
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            self.sprites[r] = np.exp(-(np.hypot(xx, yy) / r * 2.2) ** 2) * 255
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = _clip_box(self.canvas, x - r, y - r, x + r + 1, y + r + 1)
        if x1 <= x0 or y1 <= y0:
            return
        sprite = self.sprites[r][y0 - (y - r):y1 - (y - r), x0 - (x - r):x1 - (x - r)] * strength
        patch = (sprite[..., None] * (np.asarray(colour, float) / 255)).clip(0, 255).astype(np.uint8)
        self._add((x0, y0, x1, y1), Image.fromarray(patch))

    def add_event(self, ev, ss=2):
        rng, W, H = self.rng, self.W, self.H
        x = float(np.clip(W * (0.05 + 0.90 * ev.s_pitch) + rng.normal(0, 0.035 * W), 0.02 * W, 0.98 * W))
        y = float(np.clip(H * (0.5 - 0.34 * ev.pan) + rng.normal(0, 0.14 * H), 0.03 * H, 0.97 * H))
        colour = ramp_colour(FIRE_STOPS, ev.s_pitch, ev.s_amp)                      # colour <- pitch

        # line strokes <- amplitude
        ends = []
        if self.nodes:
            near = np.array(self.nodes)
            order = np.argsort(np.hypot(near[:, 0] - x, near[:, 1] - y))
            ends = [tuple(near[i]) for i in order[:1 + int(round(ev.s_amp * 5))]]
        m = int(6 + 44 * ev.s_amp)
        ang = rng.uniform(0, 2 * np.pi, m)
        rad = H * (0.04 + 0.26 * ev.s_amp) * rng.uniform(0.25, 1.0, m)
        rays = np.c_[x + rad * np.cos(ang), y + rad * np.sin(ang)]
        allpts = np.vstack([rays, [(x, y)]] + ([ends] if ends else []))
        x0, y0, x1, y1 = _clip_box(self.canvas, allpts[:, 0].min() - 4, allpts[:, 1].min() - 4,
                                   allpts[:, 0].max() + 4, allpts[:, 1].max() + 4)
        mask = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
        d = ImageDraw.Draw(mask)
        o = np.array([x0, y0])
        here = tuple((np.array([x, y]) - o) * ss)
        for p in rays:
            d.line([here, tuple((p - o) * ss)], fill=int(60 + 90 * ev.s_amp), width=max(1, int(ss * H / 1500)))
        for p in ends:
            d.line([here, tuple((np.array(p) - o) * ss)], fill=int(255 * (0.4 + 0.6 * ev.s_amp)),
                   width=max(1, int(round(ss * H / 1080 * (1 + 2 * ev.s_amp)))))
        # nodes <- rhythm
        dot = H * 0.0026 * ss
        for p in rays[:int(round(ev.s_rate * 16))]:
            px, py = (p - o) * ss
            d.ellipse([px - dot, py - dot, px + dot, py + dot], fill=255)
        mask = mask.reduce(ss)
        self._add((x0, y0, x1, y1), Image.merge("RGB", [mask.point(lambda v, c=c: v * c // 255) for c in colour]))
        glow = H * (0.018 + 0.05 * ev.s_rate)
        self._glow(x, y, glow, colour, 0.9)
        stamp_disc(self.canvas, x, y, H * (0.0035 + 0.008 * ev.s_rate), (255, 250, 240))
        self.nodes.append((x, y))
        self.active.append((ev.onset_s + ev.dur_s, x, y, colour, glow))

    def frame(self, t):
        self.canvas = ImageChops.lighter(ImageChops.subtract(self.canvas, self.fade), self.ground)
        self.active = [a for a in self.active if a[0] > t]
        for _, x, y, colour, glow in self.active:
            self._glow(x, y, glow * 0.8, colour, 0.07)
        small = self.canvas.resize((self.W // 8, self.H // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(2))
        bloom = small.resize((self.W, self.H), Image.BILINEAR).point(lambda v: int(v * 0.6))
        return ImageChops.screen(self.reference, ImageChops.add(self.canvas, bloom))


VISUALS = {"heat_mosaic": HeatMosaicPiece, "stained_glass": StainedGlassPiece,
           "constellation": ConstellationPiece}


# ---- 4g. Render and run -----------------------------------------------------
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render_piece(name, score, wav_path, seconds, rng):
    """Draw the piece frame by frame from the sound events and mux with the WAV."""
    piece = VISUALS[ARTISTS[name]["visual"]](VIDEO_SIZE, rng)
    mp4_path = out_path(f"behavioral_expressionism_{name}.mp4")
    ffmpeg = find_ffmpeg()
    proc = None
    if ffmpeg:
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}",
             "-r", str(VIDEO_FPS), "-i", "-", "-i", wav_path,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", mp4_path],
            stdin=subprocess.PIPE)
    else:
        print("    ffmpeg not found: writing the WAV and still images only "
              "(pip install imageio-ffmpeg to get the video)")

    events = list(score.itertuples())
    n_frames, nxt = int(seconds * VIDEO_FPS), 0
    stills = {int(n_frames * f) - 1: label for f, label in [(0.5, "mid"), (1.0, "end")]}
    for f in range(n_frames):
        t = f / VIDEO_FPS
        while nxt < len(events) and events[nxt].onset_s <= t:
            piece.add_event(events[nxt])
            nxt += 1
        img = piece.frame(t)
        if proc:
            proc.stdin.write(img.tobytes())
        if f in stills:
            img.save(out_path(f"behavioral_expressionism_{name}_{stills[f]}.png"))
        if f and f % (VIDEO_FPS * 60) == 0:
            print(f"      {name}: {t / 60:.0f} of {seconds / 60:.0f} minutes drawn")
    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while writing {mp4_path}")
        webm_path = out_path(f"behavioral_expressionism_{name}.webm")
        print(f"    converting {name} to browser-compatible WebM ...", flush=True)
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", mp4_path,
             "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libvpx",
             "-deadline", "realtime", "-cpu-used", "8", "-threads", "8",
             "-b:v", "4M", "-crf", "18", "-c:a", "libvorbis", "-q:a", "5",
             webm_path],
            check=True,
        )
        return mp4_path
    return None


def run_art(twin_df=None, daily_df=None):
    banner("PART C  |  Behavioral Expressionism: data -> sound -> visuals")
    df = twin_df if SCORE_SOURCE == "twin" else daily_df
    if df is None:
        raise ValueError(f"SCORE_SOURCE = {SCORE_SOURCE!r} needs that part of the program to run first")
    ctrl_at, cols = build_controls(df, SCORE_SOURCE, PIECE_SECONDS)
    who = SCORE_PARTICIPANT if (SCORE_SOURCE == "twin" and SCORE_PARTICIPANT) else "cohort mean"
    print(f"  Source: {SCORE_SOURCE} model ({who})   |   {PIECE_SECONDS} s per piece   |   "
          f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]} at {VIDEO_FPS} fps\n")
    print(tabulate([[cols[sound], sound, v[0]] for sound, v in ART_MAPPING.items()],
                   headers=["Data value", "Sound", "Visual element"], tablefmt="fancy_grid"))

    outputs = []
    for k, (name, cfg) in enumerate(ARTISTS.items()):
        rng = np.random.default_rng(SEED + k)
        score, sections = compose(cfg["composer"], ctrl_at, PIECE_SECONDS, SEED + k)
        score = add_sound_features(score)
        score.drop(columns="params").round(4).to_csv(
            out_path(f"behavioral_expressionism_{name}_score.csv"), index=False)
        sections.to_csv(out_path(f"behavioral_expressionism_{name}_sections.csv"), index=False)
        wav = synthesize(score, PIECE_SECONDS, cfg["reverb"],
                         out_path(f"behavioral_expressionism_{name}.wav"), rng)
        print(f"\n  [{cfg['title']}]  sound: {cfg['composer']}, image: {cfg['visual']}  |  "
              f"{len(sections)} sections, {len(score)} notes")
        mp4 = render_piece(name, score, wav, PIECE_SECONDS, rng)
        print(f"    saved {mp4 or wav}")
        outputs.append(mp4 or wav)
    return outputs


# %% 5 · Run everything
def main():
    banner("MindScape AI  |  Unified simulation" + ("  (PREVIEW mode)" if PREVIEW else ""))
    twin_df = run_twin() if (RUN_TWIN or (RUN_ART and SCORE_SOURCE == "twin")) else None
    daily_df = run_daily() if (RUN_DAILY or (RUN_ART and SCORE_SOURCE == "daily")) else None
    if RUN_ART:
        run_art(twin_df, daily_df)
    banner(f"Complete. All outputs are in ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
