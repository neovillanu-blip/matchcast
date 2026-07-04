"""
Football Predictor — Flask Web App
Two models: Historical (Bayesian Poisson) + Advanced (ELO + Key Player Dependency)
"""

import warnings
warnings.filterwarnings("ignore")

import os, io, base64, pickle, threading
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import scipy.stats as stats
import pymc as pm

from flask import Flask, render_template, jsonify, request

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_URL   = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
GOALS_URL  = "https://raw.githubusercontent.com/martj42/international_results/master/goalscorers.csv"
LOCAL_CSV  = "results.csv"
GOALS_CSV  = "goalscorers.csv"
TRACE_FILE = "mcmc_trace.pkl"
YEAR_FROM  = 2010
N_SIM      = 8_000
MCMC_DRAWS = 1000
MCMC_TUNE  = 500
MCMC_CHAINS = 2
ELO_K      = 32
ELO_BASE   = 1500
ELO_HOME   = 100   # home advantage in ELO points

# MatchCast brand colors
TEAL    = "#00d2c1"
BLUE    = "#00c0f0"
DARK_BG = "#02061a"
CARD_BG = "#0d1a3a"
CARD_2  = "#111f45"
PURPLE  = "#8b5cf6"
CORAL   = "#0a6eff"
AMBER   = "#00d2c1"
NEUTRAL = "#4a6080"
INK2    = "#8fa8d0"

def mc_style(fig, ax_list=None):
    """Apply MatchCast dark theme to a matplotlib figure."""
    fig.patch.set_facecolor(CARD_BG)
    if ax_list is None:
        ax_list = fig.get_axes()
    for ax in ax_list:
        ax.set_facecolor(CARD_2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)
        ax.title.set_color("#e8f0ff")
        for spine in ax.spines.values():
            spine.set_edgecolor(NEUTRAL)
        ax.grid(True, color=NEUTRAL, alpha=0.2, linewidth=0.5)

sns.set_theme(style="dark", palette="muted")
plt.rcParams.update({
    "text.color":       "#e8f0ff",
    "axes.labelcolor":  INK2,
    "xtick.color":      INK2,
    "ytick.color":      INK2,
    "figure.facecolor": CARD_BG,
    "axes.facecolor":   CARD_2,
    "grid.color":       NEUTRAL,
    "grid.alpha":       0.2,
})
app = Flask(__name__)

# ── GLOBAL STATE ──────────────────────────────────────────────────────────────
_state = {
    "ready": False, "loading": False, "error": None,
    # Historical model
    "trace": None, "teams": [], "team_idx": {}, "n_teams": 0,
    # Advanced model
    "elo": {}, "elo_history": None, "dep": {},
    "df": None, "gs": None,
}

# ── DATA LOADING ──────────────────────────────────────────────────────────────
def load_data():
    for url, path in [(DATA_URL, LOCAL_CSV), (GOALS_URL, GOALS_CSV)]:
        if not os.path.exists(path):
            try:
                r = requests.get(url, timeout=15)
                r.raise_for_status()
                with open(path, "wb") as f: f.write(r.content)
            except Exception: pass

    df = pd.read_csv(LOCAL_CSV, parse_dates=["date"])
    df = df.dropna(subset=["home_score","away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df = df.sort_values("date").reset_index(drop=True)

    gs = pd.read_csv(GOALS_CSV, parse_dates=["date"])
    return df, gs

# ── ELO ENGINE ────────────────────────────────────────────────────────────────
def compute_elo(df):
    """Compute ELO ratings for every team across all matches."""
    elo = {}
    records = []

    def get_e(t): return elo.get(t, ELO_BASE)
    def exp_score(ra, rb): return 1 / (1 + 10 ** ((rb - ra) / 400))

    for _, row in df.iterrows():
        h, a = row["home_team"], row["away_team"]
        eh, ea = get_e(h), get_e(a)
        adj = ELO_HOME if not row.get("neutral", False) else 0
        exp_h = exp_score(eh + adj, ea)

        if row["home_score"] > row["away_score"]:    sh = 1.0
        elif row["home_score"] == row["away_score"]: sh = 0.5
        else:                                         sh = 0.0

        records.append({
            "date": row["date"], "home_team": h, "away_team": a,
            "elo_home_pre": eh, "elo_away_pre": ea
        })

        elo[h] = eh + ELO_K * (sh - exp_h)
        elo[a] = ea + ELO_K * ((1 - sh) - (1 - exp_h))

    history = pd.DataFrame(records)
    return elo, history

# ── KEY PLAYER DEPENDENCY ─────────────────────────────────────────────────────
def compute_dependency(gs, since_year=2018):
    """% of goals scored by the top scorer per team since a given year."""
    gs2 = gs[(gs["own_goal"] == False) & (gs["date"].dt.year >= since_year)].copy()
    team_total = gs2.groupby("team").size().rename("total")
    top = gs2.groupby(["team","scorer"]).size().reset_index(name="goals")
    top = top.sort_values("goals", ascending=False).groupby("team").first().reset_index()
    dep_pct = (top.set_index("team")["goals"] / team_total * 100).fillna(0)

    # Also get top scorer name
    top_name = top.set_index("team")["scorer"]

    return dep_pct.to_dict(), top_name.to_dict()

# ── HISTORICAL MODEL (Bayesian Poisson + MCMC) ────────────────────────────────
def train_historical(df_comp):
    teams    = sorted(set(df_comp["home_team"]) | set(df_comp["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams  = len(teams)
    home_idx   = df_comp["home_team"].map(team_idx).values
    away_idx   = df_comp["away_team"].map(team_idx).values
    home_goals = df_comp["home_score"].values
    away_goals = df_comp["away_score"].values

    with pm.Model():
        home_adv   = pm.Normal("home_adv",  mu=0.2, sigma=0.5)
        intercept  = pm.Normal("intercept", mu=0.0, sigma=1.0)
        attack_sd  = pm.HalfNormal("attack_sd",  sigma=1.0)
        defense_sd = pm.HalfNormal("defense_sd", sigma=1.0)
        attack  = pm.Normal("attack",  mu=0, sigma=attack_sd,  shape=n_teams)
        defense = pm.Normal("defense", mu=0, sigma=defense_sd, shape=n_teams)
        log_mu_h = intercept + home_adv + attack[home_idx] - defense[away_idx]
        log_mu_a = intercept            + attack[away_idx] - defense[home_idx]
        pm.Poisson("home_goals", mu=pm.math.exp(log_mu_h), observed=home_goals)
        pm.Poisson("away_goals", mu=pm.math.exp(log_mu_a), observed=away_goals)
        trace = pm.sample(MCMC_DRAWS, tune=MCMC_TUNE, chains=MCMC_CHAINS,
                          cores=1, target_accept=0.85, random_seed=42,
                          progressbar=False, return_inferencedata=True)

    with open(TRACE_FILE, "wb") as f:
        pickle.dump({"trace": trace, "teams": teams,
                     "team_idx": team_idx, "n_teams": n_teams}, f)
    return trace, teams, team_idx, n_teams

def load_trace():
    with open(TRACE_FILE, "rb") as f: d = pickle.load(f)
    return d["trace"], d["teams"], d["team_idx"], d["n_teams"]

# ── INIT ──────────────────────────────────────────────────────────────────────
def init_model():
    _state["loading"] = True
    try:
        df, gs = load_data()
        _state["df"] = df
        _state["gs"] = gs

        # ELO (always recompute — fast)
        elo, elo_history = compute_elo(df)
        dep_pct, dep_name = compute_dependency(gs)
        _state["elo"] = elo
        _state["elo_history"] = elo_history
        _state["dep"] = dep_pct
        _state["dep_name"] = dep_name

        # Historical model
        df_comp = df[df["tournament"] != "Friendly"].copy()
        df_comp = df_comp[df_comp["date"].dt.year >= YEAR_FROM].reset_index(drop=True)

        if os.path.exists(TRACE_FILE):
            trace, teams, team_idx, n_teams = load_trace()
        else:
            trace, teams, team_idx, n_teams = train_historical(df_comp)

        _state.update(trace=trace, teams=teams, team_idx=team_idx,
                      n_teams=n_teams, ready=True, loading=False)
    except Exception as e:
        _state["error"] = str(e)
        _state["loading"] = False

# ── PREDICTION: HISTORICAL MODEL ─────────────────────────────────────────────
def predict_historical(home, away, neutral):
    s = _state
    posterior = s["trace"].posterior
    home_adv  = posterior["home_adv"].values.flatten()
    intercept = posterior["intercept"].values.flatten()
    attack    = posterior["attack"].values.reshape(-1, s["n_teams"])
    defense   = posterior["defense"].values.reshape(-1, s["n_teams"])
    hi = s["team_idx"][home]; ai = s["team_idx"][away]
    idx = np.random.choice(len(home_adv), N_SIM)
    ha  = home_adv[idx] if not neutral else np.zeros(N_SIM)
    ic  = intercept[idx]
    mu_h = np.exp(np.clip(ic + ha + attack[idx,hi] - defense[idx,ai], -3, 3))
    mu_a = np.exp(np.clip(ic      + attack[idx,ai] - defense[idx,hi], -3, 3))
    gh = np.random.poisson(mu_h); ga = np.random.poisson(mu_a)
    return {
        "prob_home": float((gh > ga).mean()),
        "prob_draw": float((gh == ga).mean()),
        "prob_away": float((gh < ga).mean()),
        "exp_home": float(mu_h.mean()), "exp_away": float(mu_a.mean()),
        "goals_h": gh, "goals_a": ga,
    }

# ── PREDICTION: ADVANCED MODEL (ELO + dependency) ────────────────────────────
def predict_advanced(home, away, neutral, home_key_missing=False, away_key_missing=False):
    elo = _state["elo"]
    dep = _state["dep"]

    elo_h = elo.get(home, ELO_BASE)
    elo_a = elo.get(away, ELO_BASE)

    # Home advantage
    adj = ELO_HOME if not neutral else 0

    # ELO win probability
    def exp_score(ra, rb): return 1 / (1 + 10 ** ((rb - ra) / 400))
    p_home_elo = exp_score(elo_h + adj, elo_a)

    # Key player penalty: if key player missing, reduce expected goals
    dep_h = dep.get(home, 15.0) / 100
    dep_a = dep.get(away, 15.0) / 100

    # Base expected goals from ELO difference (log-linear mapping)
    avg_goals = 1.35  # overall average for competitive matches
    elo_diff = (elo_h + adj - elo_a) / 400
    lam_h = avg_goals * (1 + 0.4 * elo_diff)
    lam_a = avg_goals * (1 - 0.4 * elo_diff)
    lam_h = max(0.3, lam_h); lam_a = max(0.3, lam_a)

    # Apply key player penalty
    if home_key_missing: lam_h *= (1 - dep_h * 0.7)
    if away_key_missing: lam_a *= (1 - dep_a * 0.7)

    # Monte Carlo simulation
    np.random.seed(None)
    gh = np.random.poisson(lam_h, N_SIM)
    ga = np.random.poisson(lam_a, N_SIM)

    return {
        "prob_home": float((gh > ga).mean()),
        "prob_draw": float((gh == ga).mean()),
        "prob_away": float((gh < ga).mean()),
        "exp_home": float(lam_h), "exp_away": float(lam_a),
        "goals_h": gh, "goals_a": ga,
        "elo_home": round(elo_h), "elo_away": round(elo_a),
        "dep_home": round(dep_h * 100, 1), "dep_away": round(dep_a * 100, 1),
        "dep_name_home": _state.get("dep_name", {}).get(home, "N/A"),
        "dep_name_away": _state.get("dep_name", {}).get(away, "N/A"),
    }

# ── CHART UTILITIES ───────────────────────────────────────────────────────────
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=128, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    enc = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return enc

def make_heatmap(res, home, away):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    max_g = 7
    matrix = np.zeros((max_g, max_g))
    for g_h, g_a in zip(res["goals_h"][:4000], res["goals_a"][:4000]):
        if g_h < max_g and g_a < max_g:
            matrix[g_h, g_a] += 1
    matrix /= matrix.sum()
    sns.heatmap(matrix, ax=ax, cmap="YlGnBu", annot=True, fmt=".1%",
                linewidths=0.5, linecolor=CARD_BG,
                xticklabels=range(max_g), yticklabels=range(max_g),
                cbar_kws={"shrink": 0.8})
    ax.set_xlabel(f"Goals {away}", fontsize=10, color=INK2)
    ax.set_ylabel(f"Goals {home}", fontsize=10, color=INK2)
    ax.set_title("Score probability matrix", fontsize=12, pad=10, color="#e8f0ff")
    ax.tick_params(colors=INK2)
    mc_style(fig, [ax])
    fig.tight_layout()
    return fig_to_b64(fig)

def make_poisson(res, home, away):
    fig, ax = plt.subplots(figsize=(6.2, 4))
    x = np.arange(0, 9)
    p_h = stats.poisson.pmf(x, res["exp_home"])
    p_a = stats.poisson.pmf(x, res["exp_away"])
    w = 0.36
    ax.bar(x-w/2, p_h*100, w, color=TEAL,  alpha=0.88, edgecolor=CARD_BG,
           label=f"{home}  (λ={res['exp_home']:.2f})")
    ax.bar(x+w/2, p_a*100, w, color=CORAL, alpha=0.88, edgecolor=CARD_BG,
           label=f"{away}  (λ={res['exp_away']:.2f})")
    ax.set_xlabel("Goals"); ax.set_ylabel("Probability (%)")
    ax.set_title("Expected goals distribution (Poisson)", fontsize=12, pad=10)
    leg = ax.legend(framealpha=0.2, facecolor=CARD_2, edgecolor=NEUTRAL, labelcolor="#e8f0ff")
    ax.set_xticks(x)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    mc_style(fig, [ax])
    fig.tight_layout()
    return fig_to_b64(fig)

def make_scatter(home, away):
    s = _state
    posterior = s["trace"].posterior
    att = posterior["attack"].values.reshape(-1, s["n_teams"]).mean(axis=0)
    dfe = posterior["defense"].values.reshape(-1, s["n_teams"]).mean(axis=0)
    hi = s["team_idx"].get(home); ai = s["team_idx"].get(away)
    if hi is None or ai is None: return None

    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.scatter(att, dfe, alpha=0.12, s=14, color=NEUTRAL)
    ax.scatter(att[hi], dfe[hi], s=220, color=TEAL, zorder=5,
               edgecolors=CARD_BG, linewidths=1.8)
    ax.scatter(att[ai], dfe[ai], s=220, color=CORAL, zorder=5,
               edgecolors=CARD_BG, linewidths=1.8)
    ax.annotate(home, (att[hi], dfe[hi]), xytext=(6,6),
                textcoords="offset points", fontsize=8, fontweight="bold", color=TEAL)
    ax.annotate(away, (att[ai], dfe[ai]), xytext=(6,-13),
                textcoords="offset points", fontsize=8, fontweight="bold", color=BLUE)
    ax.axvline(0, color=NEUTRAL, linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axhline(0, color=NEUTRAL, linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_xlabel("Offensive strength"); ax.set_ylabel("Defensive strength")
    ax.set_title("Team position among all teams", fontsize=12, pad=10)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    mc_style(fig, [ax])
    fig.tight_layout()
    return fig_to_b64(fig)

def make_elo_chart(home, away):
    hist = _state["elo_history"]
    fig, ax = plt.subplots(figsize=(10, 4))

    for team, color, ls in [(home, TEAL, '-'), (away, BLUE, '--')]:
        mask = (hist["home_team"] == team) | (hist["away_team"] == team)
        sub  = hist[mask].copy()
        sub["elo"] = sub.apply(
            lambda r: r["elo_home_pre"] if r["home_team"] == team else r["elo_away_pre"], axis=1)
        sub = sub[sub["date"].dt.year >= 2000]
        ax.plot(sub["date"], sub["elo"], color=color, alpha=0.9,
                linewidth=1.8, label=team, linestyle=ls)

    ax.set_xlabel("Year"); ax.set_ylabel("ELO rating")
    ax.set_title("ELO rating history (since 2000)", fontsize=12, pad=10)
    leg = ax.legend(framealpha=0.2, facecolor=CARD_2, edgecolor=NEUTRAL, labelcolor="#e8f0ff")
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    mc_style(fig, [ax])
    fig.tight_layout()
    return fig_to_b64(fig)

def make_dep_chart(home, away):
    dep = _state["dep"]
    dep_name = _state.get("dep_name", {})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.patch.set_facecolor(CARD_BG)

    for ax, team, color in [(axes[0], home, TEAL), (axes[1], away, BLUE)]:
        ax.set_facecolor(CARD_2)
        pct  = dep.get(team, 0)
        rest = 100 - pct
        wedges, _ = ax.pie(
            [pct, rest], colors=[color, CARD_BG],
            startangle=90,
            wedgeprops={"edgecolor": CARD_BG, "linewidth": 3}
        )
        name = dep_name.get(team, "N/A")
        ax.set_title(f"{team}\n{name}: {pct:.1f}% of goals",
                     fontsize=10, pad=12, color="#e8f0ff")

    fig.suptitle("Key player goal dependency (since 2018)",
                 fontsize=12, fontweight="bold", color="#e8f0ff")
    fig.tight_layout()
    return fig_to_b64(fig)

# ── ROUTES ────────────────────────────────────────────────────────────────────
@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/app")
def index():
    return render_template("index.html")

@app.route("/api/status")
def api_status():
    return jsonify(
        ready=_state["ready"], loading=_state["loading"], error=_state["error"],
        n_teams=_state["n_teams"],
        n_matches=len(_state["df"]) if _state["df"] is not None else 0
    )

@app.route("/api/teams")
def api_teams():
    return jsonify(teams=sorted(_state["teams"]))

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    data    = request.json
    home    = data.get("home","").strip()
    away    = data.get("away","").strip()
    neutral = data.get("neutral", False)
    model   = data.get("model", "historical")  # "historical" or "advanced"
    home_missing = data.get("home_key_missing", False)
    away_missing = data.get("away_key_missing", False)

    if home not in _state["team_idx"]: return jsonify(error=f"Team not found: {home}"), 400
    if away not in _state["team_idx"]: return jsonify(error=f"Team not found: {away}"), 400
    if home == away: return jsonify(error="Teams must be different"), 400

    if model == "historical":
        res = predict_historical(home, away, neutral)
        charts = {
            "heatmap": make_heatmap(res, home, away),
            "poisson":  make_poisson(res, home, away),
            "scatter":  make_scatter(home, away),
        }
        extra = {}
    else:
        res = predict_advanced(home, away, neutral, home_missing, away_missing)
        charts = {
            "heatmap":  make_heatmap(res, home, away),
            "poisson":  make_poisson(res, home, away),
            "elo_hist": make_elo_chart(home, away),
            "dep":      make_dep_chart(home, away),
        }
        extra = {
            "elo_home": res["elo_home"], "elo_away": res["elo_away"],
            "dep_home": res["dep_home"], "dep_away": res["dep_away"],
            "dep_name_home": res["dep_name_home"],
            "dep_name_away": res["dep_name_away"],
        }

    return jsonify(
        prob_home=round(res["prob_home"]*100, 1),
        prob_draw=round(res["prob_draw"]*100, 1),
        prob_away=round(res["prob_away"]*100, 1),
        exp_home=round(res["exp_home"], 2),
        exp_away=round(res["exp_away"], 2),
        score_home=int(round(res["exp_home"])),
        score_away=int(round(res["exp_away"])),
        charts=charts,
        **extra
    )

@app.route("/api/rankings")
def api_rankings():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    posterior = _state["trace"].posterior
    n = _state["n_teams"]
    att = posterior["attack"].values.reshape(-1, n).mean(axis=0)
    dfe = posterior["defense"].values.reshape(-1, n).mean(axis=0)
    teams = _state["teams"]
    elo   = _state["elo"]

    df_r = pd.DataFrame({"team": teams, "attack": att, "defense": dfe})
    df_r["overall"] = df_r["attack"] - df_r["defense"]
    df_r["elo"] = df_r["team"].map(elo).fillna(ELO_BASE)

    top_ov  = df_r.sort_values("overall",  ascending=False).head(20)
    top_elo = df_r.sort_values("elo",      ascending=False).head(20)
    top_att = df_r.sort_values("attack",   ascending=False).head(20)
    top_def = df_r.sort_values("defense",  ascending=False).head(20)

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.patch.set_facecolor(CARD_BG)
    fig.suptitle(f"Team Rankings — Bayesian Poisson + ELO ({YEAR_FROM}+)",
                 fontsize=14, fontweight="bold", color="#e8f0ff", y=1.01)

    COLORS = [TEAL, BLUE, "#8b5cf6", "#f59e0b"]
    configs = [
        (axes[0,0], top_ov,  "overall", "Top 20 — Overall (attack − defense)", COLORS[0]),
        (axes[0,1], top_elo, "elo",     "Top 20 — ELO Rating (all history)",   COLORS[1]),
        (axes[1,0], top_att, "attack",  "Top 20 — Offensive Strength",          COLORS[2]),
        (axes[1,1], top_def, "defense", "Top 20 — Defensive Strength",          COLORS[3]),
    ]
    for ax, df_sub, col, title, color in configs:
        df_sub = df_sub.sort_values(col)
        ax.barh(df_sub["team"], df_sub[col], color=color, alpha=0.88, edgecolor=CARD_BG)
        ax.set_title(title, fontsize=12, pad=10, color="#e8f0ff")
        ax.axvline(0 if col != "elo" else ELO_BASE,
                   color=NEUTRAL, linestyle="--", linewidth=0.8)
        ax.tick_params(axis="y", labelsize=8)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)

    mc_style(fig, [ax for row in axes for ax in row])
    fig.tight_layout()
    ranking_b64 = fig_to_b64(fig)

    top20 = df_r.sort_values("overall", ascending=False).head(20)
    top20_list = [
        {"rank": i+1, "team": row["team"],
         "overall": round(row["overall"], 3), "elo": int(row["elo"])}
        for i, (_, row) in enumerate(top20.iterrows())
    ]
    return jsonify(chart=ranking_b64, top20=top20_list)

@app.route("/api/diagnostics")
def api_diagnostics():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    posterior = _state["trace"].posterior
    params = [
        (posterior["home_adv"].values.flatten(),   "Home Advantage",  TEAL),
        (posterior["intercept"].values.flatten(),   "Intercept",       BLUE),
        (posterior["attack_sd"].values.flatten(),   "Attack SD",       "#8b5cf6"),
        (posterior["defense_sd"].values.flatten(),  "Defense SD",      "#f59e0b"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.patch.set_facecolor(CARD_BG)
    fig.suptitle("MCMC Diagnostics — Posterior Distributions",
                 fontsize=14, fontweight="bold", color="#e8f0ff")
    for ax, (vals, label, color) in zip(axes.flat, params):
        ax.hist(vals, bins=60, color=color, alpha=0.82, edgecolor=CARD_BG, density=True)
        ax.axvline(vals.mean(), color="#ffffff", linewidth=1.5, linestyle="--",
                   label=f"Mean: {vals.mean():.3f}")
        lo, hi = np.percentile(vals, [5, 95])
        ax.axvspan(lo, hi, alpha=0.08, color=color,
                   label=f"90% CI: [{lo:.2f}, {hi:.2f}]")
        ax.set_title(label, fontsize=11, color="#e8f0ff")
        leg = ax.legend(fontsize=8, framealpha=0.15, facecolor=CARD_2,
                        edgecolor=NEUTRAL, labelcolor="#e8f0ff")
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    mc_style(fig, list(axes.flat))
    fig.tight_layout(rect=[0,0,1,0.95])
    return jsonify(chart=fig_to_b64(fig))

# ── SQLITE: PREDICTION HISTORY ───────────────────────────────────────────────
import sqlite3, json as _json
from datetime import datetime, date, timedelta
from flask_mail import Mail, Message as MailMessage

DB_FILE = "predictions.db"

# ── MAIL CONFIG ───────────────────────────────────────────────────────────────
# Set these environment variables or edit directly:
#   MAIL_SERVER, MAIL_PORT, MAIL_USERNAME, MAIL_PASSWORD
# For Gmail: server=smtp.gmail.com, port=587, use an App Password
app.config.update(
    MAIL_SERVER   = os.environ.get("MAIL_SERVER",   "smtp.gmail.com"),
    MAIL_PORT     = int(os.environ.get("MAIL_PORT", 587)),
    MAIL_USE_TLS  = True,
    MAIL_USERNAME = os.environ.get("MAIL_USERNAME", ""),
    MAIL_PASSWORD = os.environ.get("MAIL_PASSWORD", ""),
    MAIL_DEFAULT_SENDER = os.environ.get("MAIL_USERNAME", "noreply@matchcast.com"),
)
mail = Mail(app)

def send_email(to, subject, html_body):
    """Send email — silently fails if mail not configured."""
    try:
        if not app.config["MAIL_USERNAME"]:
            return False
        msg = MailMessage(subject=subject, recipients=[to], html=html_body)
        with app.app_context():
            mail.send(msg)
        return True
    except Exception as e:
        print(f"[Mail] Failed to send to {to}: {e}")
        return False

def email_result_html(pred, outcome, actual_home, actual_away):
    color  = "#00d2c1" if outcome == "correct" else "#ef4444"
    emoji  = "✅" if outcome == "correct" else "❌"
    return f"""
    <div style="font-family:sans-serif;max-width:520px;margin:0 auto;background:#02061a;color:#e8f0ff;border-radius:16px;overflow:hidden;">
      <div style="background:linear-gradient(135deg,#00d2c1,#00c0f0);padding:24px;text-align:center;">
        <h1 style="margin:0;color:#02061a;font-size:1.4rem;">MatchCast Result</h1>
      </div>
      <div style="padding:32px;">
        <h2 style="text-align:center;font-size:1.6rem;margin-bottom:8px;">{pred['home']} vs {pred['away']}</h2>
        <div style="text-align:center;font-size:2.4rem;font-family:monospace;color:#00d2c1;margin:16px 0;">
          {actual_home} – {actual_away}
        </div>
        <div style="text-align:center;padding:14px;border-radius:10px;background:{color}22;border:1px solid {color};margin-bottom:24px;">
          <span style="font-size:1.2rem;font-weight:700;color:{color}">{emoji} Your prediction was {outcome.upper()}</span>
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:.88rem;color:#8fa8d0;">
          <tr><td style="padding:6px 0;">Your predicted score</td><td style="text-align:right;font-family:monospace;color:#e8f0ff">{pred['score_home']} – {pred['score_away']}</td></tr>
          <tr><td style="padding:6px 0;">Win probability you gave</td><td style="text-align:right;font-family:monospace;color:#e8f0ff">{pred['home'].split()[0]}: {pred['prob_home']:.1f}%</td></tr>
          <tr><td style="padding:6px 0;">Model used</td><td style="text-align:right;color:#00d2c1">{pred['model']}</td></tr>
        </table>
        APP_URL = os.environ.get("APP_URL", "http://localhost:5000")
        <div style="text-align:center;margin-top:32px;">
          <a href="{APP_URL}/app" style="background:linear-gradient(135deg,#00d2c1,#00c0f0);color:#02061a;padding:12px 28px;border-radius:10px;text-decoration:none;font-weight:700;">Make another prediction →</a>
        </div>
      </div>
      <div style="text-align:center;padding:16px;color:#4a6080;font-size:.75rem;border-top:1px solid #0d1a3a;">
        MatchCast · Predictions. Data. Results. · <a href="#" style="color:#00d2c1;">Unsubscribe</a>
      </div>
    </div>"""

# ── DATABASE ──────────────────────────────────────────────────────────────────
def db_connect():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def db_init():
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                email      TEXT UNIQUE NOT NULL,
                name       TEXT,
                created_at TEXT NOT NULL,
                notify     INTEGER DEFAULT 1
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at  TEXT NOT NULL,
                user_email  TEXT,
                home        TEXT NOT NULL,
                away        TEXT NOT NULL,
                neutral     INTEGER NOT NULL DEFAULT 0,
                match_date  TEXT,
                model       TEXT NOT NULL,
                prob_home   REAL, prob_draw REAL, prob_away REAL,
                exp_home    REAL, exp_away  REAL,
                score_home  INTEGER, score_away INTEGER,
                actual_home INTEGER, actual_away INTEGER,
                outcome     TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS leaderboard (
                email       TEXT PRIMARY KEY,
                name        TEXT,
                total       INTEGER DEFAULT 0,
                correct     INTEGER DEFAULT 0,
                streak      INTEGER DEFAULT 0,
                best_streak INTEGER DEFAULT 0,
                updated_at  TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fixtures (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                match_date   TEXT NOT NULL,
                home         TEXT NOT NULL,
                away         TEXT NOT NULL,
                tournament   TEXT DEFAULT '',
                neutral      INTEGER DEFAULT 0,
                added_at     TEXT NOT NULL,
                -- cached predictions (both models)
                hist_prob_home  REAL, hist_prob_draw  REAL, hist_prob_away  REAL,
                hist_score_home INTEGER, hist_score_away INTEGER,
                hist_exp_home   REAL, hist_exp_away   REAL,
                adv_prob_home   REAL, adv_prob_draw   REAL, adv_prob_away   REAL,
                adv_score_home  INTEGER, adv_score_away  INTEGER,
                adv_exp_home    REAL, adv_exp_away    REAL,
                predicted_at TEXT,
                -- actual result (filled when match is played)
                actual_home  INTEGER, actual_away INTEGER
            )
        """)

def db_save_prediction(data: dict) -> int:
    with db_connect() as conn:
        cur = conn.execute("""
            INSERT INTO predictions
              (created_at, user_email, home, away, neutral, match_date, model,
               prob_home, prob_draw, prob_away, exp_home, exp_away,
               score_home, score_away)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            datetime.utcnow().isoformat(),
            data.get("user_email"),
            data["home"], data["away"], int(data.get("neutral", False)),
            data.get("match_date"), data["model"],
            data["prob_home"], data["prob_draw"], data["prob_away"],
            data["exp_home"],  data["exp_away"],
            data["score_home"], data["score_away"],
        ))
        return cur.lastrowid

def lb_update(email: str, name: str, outcome: str):
    """Update leaderboard stats for a user after a prediction is resolved."""
    with db_connect() as conn:
        row = conn.execute("SELECT * FROM leaderboard WHERE email=?", (email,)).fetchone()
        if row:
            total       = row["total"] + 1
            correct     = row["correct"] + (1 if outcome == "correct" else 0)
            streak      = (row["streak"] + 1) if outcome == "correct" else 0
            best_streak = max(row["best_streak"], streak)
        else:
            total = 1
            correct     = 1 if outcome == "correct" else 0
            streak      = 1 if outcome == "correct" else 0
            best_streak = streak

        conn.execute("""
            INSERT INTO leaderboard (email, name, total, correct, streak, best_streak, updated_at)
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(email) DO UPDATE SET
              name=excluded.name, total=excluded.total, correct=excluded.correct,
              streak=excluded.streak, best_streak=excluded.best_streak, updated_at=excluded.updated_at
        """, (email, name or email.split("@")[0], total, correct, streak, best_streak,
              datetime.utcnow().isoformat()))


def db_resolve(pred_id: int, actual_home: int, actual_away: int):
    """Record actual result, compute outcome, email user, update leaderboard."""
    if actual_home > actual_away:    actual_res = "home"
    elif actual_home == actual_away: actual_res = "draw"
    else:                            actual_res = "away"

    with db_connect() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id=?", (pred_id,)).fetchone()
        if not row: return None

        probs = {"home": row["prob_home"], "draw": row["prob_draw"], "away": row["prob_away"]}
        predicted_res = max(probs, key=probs.get)
        outcome = "correct" if predicted_res == actual_res else "incorrect"

        conn.execute("""
            UPDATE predictions
            SET actual_home=?, actual_away=?, outcome=?
            WHERE id=?
        """, (actual_home, actual_away, outcome, pred_id))

    # Email notification
    email = row["user_email"]
    if email:
        html = email_result_html(dict(row), outcome, actual_home, actual_away)
        threading.Thread(
            target=send_email,
            args=(email, f"MatchCast: {row['home']} vs {row['away']} result", html),
            daemon=True
        ).start()
        # Update leaderboard
        with db_connect() as conn:
            user = conn.execute("SELECT name FROM users WHERE email=?", (email,)).fetchone()
            name = user["name"] if user else None
        lb_update(email, name, outcome)

    return outcome

def lookup_actual_result(home, away, match_date):
    """Try to find the real result in results.csv."""
    df = _state.get("df")
    if df is None: return None
    mask = (
        (df["home_team"] == home) &
        (df["away_team"] == away) &
        (df["date"].dt.strftime("%Y-%m-%d") == match_date)
    )
    row = df[mask]
    if row.empty: return None
    r = row.iloc[0]
    return int(r["home_score"]), int(r["away_score"])

db_init()

@app.route("/api/user/register", methods=["POST"])
def api_register():
    d     = request.json
    email = d.get("email","").strip().lower()
    name  = d.get("name","").strip()
    if not email or "@" not in email:
        return jsonify(error="Invalid email"), 400
    try:
        with db_connect() as conn:
            conn.execute(
                "INSERT INTO users (email, name, created_at) VALUES (?,?,?)"
                " ON CONFLICT(email) DO UPDATE SET name=excluded.name",
                (email, name, datetime.utcnow().isoformat())
            )
        return jsonify(ok=True, email=email, name=name)
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/api/leaderboard")
def api_leaderboard():
    with db_connect() as conn:
        rows = conn.execute("""
            SELECT email, name, total, correct, streak, best_streak,
                   ROUND(CAST(correct AS FLOAT)/NULLIF(total,0)*100, 1) AS accuracy
            FROM leaderboard
            WHERE total >= 3
            ORDER BY accuracy DESC, correct DESC
            LIMIT 20
        """).fetchall()
    return jsonify(leaderboard=[dict(r) for r in rows])

@app.route("/api/user/predictions")
def api_user_predictions():
    email = request.args.get("email","").strip().lower()
    if not email:
        return jsonify(error="Email required"), 400
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE user_email=? ORDER BY created_at DESC LIMIT 30",
            (email,)
        ).fetchall()
        lb = conn.execute(
            "SELECT * FROM leaderboard WHERE email=?", (email,)
        ).fetchone()
    return jsonify(
        predictions=[dict(r) for r in rows],
        stats=dict(lb) if lb else None
    )

@app.route("/api/history")
def api_history():
    with db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
    total    = len(rows)
    resolved = [r for r in rows if r["outcome"]]
    correct  = sum(1 for r in resolved if r["outcome"] == "correct")
    accuracy = round(correct / len(resolved) * 100, 1) if resolved else None
    return jsonify(
        predictions=[dict(r) for r in rows],
        stats={"total": total, "resolved": len(resolved),
               "correct": correct, "accuracy": accuracy}
    )

@app.route("/api/history/save", methods=["POST"])
def api_history_save():
    data = request.json
    pred_id = db_save_prediction(data)

    # Try auto-resolve if match_date is in the past and in our dataset
    md = data.get("match_date")
    if md and md <= date.today().isoformat():
        result = lookup_actual_result(data["home"], data["away"], md)
        if result:
            outcome = db_resolve(pred_id, result[0], result[1])
            return jsonify(id=pred_id, auto_resolved=True,
                           actual=f"{result[0]}-{result[1]}", outcome=outcome)

    return jsonify(id=pred_id, auto_resolved=False)

@app.route("/api/history/resolve", methods=["POST"])
def api_history_resolve():
    data = request.json
    outcome = db_resolve(data["id"], data["actual_home"], data["actual_away"])
    return jsonify(outcome=outcome)

@app.route("/api/history/delete", methods=["POST"])
def api_history_delete():
    pred_id = request.json.get("id")
    with db_connect() as conn:
        conn.execute("DELETE FROM predictions WHERE id=?", (pred_id,))
    return jsonify(ok=True)

# ── COMPARE BOTH MODELS ───────────────────────────────────────────────────────
@app.route("/api/compare", methods=["POST"])
def api_compare():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    data    = request.json
    home    = data.get("home","").strip()
    away    = data.get("away","").strip()
    neutral = data.get("neutral", False)

    if home not in _state["team_idx"]: return jsonify(error=f"Team not found: {home}"), 400
    if away not in _state["team_idx"]: return jsonify(error=f"Team not found: {away}"), 400
    if home == away: return jsonify(error="Teams must be different"), 400

    hist = predict_historical(home, away, neutral)
    adv  = predict_advanced(home, away, neutral)

    # Consensus: weighted average of the two
    w_h, w_a = 0.5, 0.5
    consensus_home = w_h * hist["prob_home"] + w_a * adv["prob_home"]
    consensus_draw = w_h * hist["prob_draw"] + w_a * adv["prob_draw"]
    consensus_away = w_h * hist["prob_away"] + w_a * adv["prob_away"]

    # Agreement level
    diff = abs(hist["prob_home"] - adv["prob_home"])
    if diff < 0.05:   agreement = "strong"
    elif diff < 0.15: agreement = "moderate"
    else:             agreement = "divergent"

    # Build comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.patch.set_facecolor(CARD_BG)
    fig.suptitle(f"{home}  vs  {away} — Model Comparison",
                 fontsize=13, fontweight="bold", color="#e8f0ff")

    labels   = [f"Win\n{home}", "Draw", f"Win\n{away}"]
    cats     = ["Historical\n(Poisson+MCMC)", "Advanced\n(ELO+Players)", "Consensus"]
    datasets = [
        [hist["prob_home"]*100, hist["prob_draw"]*100, hist["prob_away"]*100],
        [adv["prob_home"]*100,  adv["prob_draw"]*100,  adv["prob_away"]*100],
        [consensus_home*100,    consensus_draw*100,     consensus_away*100],
    ]
    colors_bar = [[TEAL, NEUTRAL, BLUE],
                  [TEAL, NEUTRAL, BLUE],
                  ["#f59e0b", NEUTRAL, "#f59e0b"]]

    for ax, cat, vals, cols in zip(axes, cats, datasets, colors_bar):
        bars = ax.bar(labels, vals, color=cols, alpha=0.88, edgecolor=CARD_BG, width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                    f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color="#e8f0ff")
        ax.set_title(cat, fontsize=11, color="#e8f0ff", pad=8)
        ax.set_ylim(0, max(vals) + 12)
        ax.set_ylabel("Probability (%)" if ax == axes[0] else "")
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)

    mc_style(fig, list(axes))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    chart = fig_to_b64(fig)

    return jsonify(
        historical=dict(prob_home=round(hist["prob_home"]*100,1),
                        prob_draw=round(hist["prob_draw"]*100,1),
                        prob_away=round(hist["prob_away"]*100,1),
                        exp_home=round(hist["exp_home"],2),
                        exp_away=round(hist["exp_away"],2),
                        score=f"{int(round(hist['exp_home']))}–{int(round(hist['exp_away']))}"),
        advanced=dict(prob_home=round(adv["prob_home"]*100,1),
                      prob_draw=round(adv["prob_draw"]*100,1),
                      prob_away=round(adv["prob_away"]*100,1),
                      exp_home=round(adv["exp_home"],2),
                      exp_away=round(adv["exp_away"],2),
                      score=f"{int(round(adv['exp_home']))}–{int(round(adv['exp_away']))}",
                      elo_home=adv["elo_home"], elo_away=adv["elo_away"],
                      dep_home=adv["dep_home"], dep_away=adv["dep_away"],
                      dep_name_home=adv["dep_name_home"],
                      dep_name_away=adv["dep_name_away"]),
        consensus=dict(prob_home=round(consensus_home*100,1),
                       prob_draw=round(consensus_draw*100,1),
                       prob_away=round(consensus_away*100,1)),
        agreement=agreement,
        chart=chart,
    )

# ── GROUP STAGE SIMULATOR ─────────────────────────────────────────────────────
import itertools

@app.route("/api/simulate/group", methods=["POST"])
def api_simulate_group():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    data    = request.json
    teams   = data.get("teams", [])
    neutral = data.get("neutral", True)
    n_sim   = data.get("n_sim", 3000)
    model   = data.get("model", "historical")

    if len(teams) != 4:
        return jsonify(error="Exactly 4 teams required"), 400
    for t in teams:
        if t not in _state["team_idx"]:
            return jsonify(error=f"Team not found: {t}"), 400

    matchups = list(itertools.combinations(teams, 2))

    # Track qualification counts
    qualify_count  = {t: 0 for t in teams}
    win_group_count = {t: 0 for t in teams}
    pts_accum      = {t: [] for t in teams}
    gf_accum       = {t: [] for t in teams}
    ga_accum       = {t: [] for t in teams}

    for _ in range(n_sim):
        pts = {t: 0 for t in teams}
        gf  = {t: 0 for t in teams}
        ga  = {t: 0 for t in teams}

        for home, away in matchups:
            if model == "advanced":
                res = predict_advanced(home, away, neutral)
            else:
                res = predict_historical(home, away, neutral)

            # Sample one outcome from posterior
            r = np.random.random()
            if r < res["prob_home"]:
                h_g = int(round(res["exp_home"])); a_g = max(0, h_g - 1)
                pts[home] += 3
            elif r < res["prob_home"] + res["prob_draw"]:
                h_g = int(round((res["exp_home"] + res["exp_away"]) / 2))
                a_g = h_g
                pts[home] += 1; pts[away] += 1
            else:
                a_g = int(round(res["exp_away"])); h_g = max(0, a_g - 1)
                pts[away] += 3

            gf[home] += h_g; ga[home] += a_g
            gf[away] += a_g; ga[away] += h_g

        # Standings for this sim
        standings = sorted(teams,
                           key=lambda t: (pts[t], gf[t]-ga[t], gf[t]),
                           reverse=True)
        qualify_count[standings[0]]  += 1
        qualify_count[standings[1]]  += 1
        win_group_count[standings[0]] += 1

        for t in teams:
            pts_accum[t].append(pts[t])
            gf_accum[t].append(gf[t])
            ga_accum[t].append(ga[t])

    results = []
    for t in teams:
        results.append({
            "team":          t,
            "qualify_pct":   round(qualify_count[t]   / n_sim * 100, 1),
            "win_group_pct": round(win_group_count[t]  / n_sim * 100, 1),
            "avg_pts":       round(np.mean(pts_accum[t]), 2),
            "avg_gf":        round(np.mean(gf_accum[t]), 2),
            "avg_ga":        round(np.mean(ga_accum[t]), 2),
        })
    results.sort(key=lambda x: x["qualify_pct"], reverse=True)

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(CARD_BG)
    fig.suptitle("Group Stage Simulation", fontsize=13,
                 fontweight="bold", color="#e8f0ff")

    team_colors = [TEAL, BLUE, "#8b5cf6", "#f59e0b"]
    team_names  = [r["team"] for r in results]
    qualify_pct = [r["qualify_pct"] for r in results]
    win_pct     = [r["win_group_pct"] for r in results]

    axes[0].barh(team_names[::-1], qualify_pct[::-1],
                 color=team_colors[:len(teams)], alpha=0.88, edgecolor=CARD_BG)
    for i, (v, t) in enumerate(zip(qualify_pct[::-1], team_names[::-1])):
        axes[0].text(v+0.5, i, f"{v}%", va="center", fontsize=9,
                     fontweight="bold", color="#e8f0ff")
    axes[0].set_title("Qualification probability", color="#e8f0ff", fontsize=11)
    axes[0].set_xlim(0, 108)
    for sp in ["top","right"]: axes[0].spines[sp].set_visible(False)

    axes[1].barh(team_names[::-1], win_pct[::-1],
                 color=team_colors[:len(teams)], alpha=0.88, edgecolor=CARD_BG)
    for i, (v, t) in enumerate(zip(win_pct[::-1], team_names[::-1])):
        axes[1].text(v+0.5, i, f"{v}%", va="center", fontsize=9,
                     fontweight="bold", color="#e8f0ff")
    axes[1].set_title("Win group probability", color="#e8f0ff", fontsize=11)
    axes[1].set_xlim(0, 108)
    for sp in ["top","right"]: axes[1].spines[sp].set_visible(False)

    mc_style(fig, list(axes))
    fig.tight_layout(rect=[0,0,1,0.93])

    return jsonify(results=results, matchups=[list(m) for m in matchups],
                   chart=fig_to_b64(fig), n_sim=n_sim)

# ── BRACKET SIMULATOR ─────────────────────────────────────────────────────────
@app.route("/api/simulate/bracket", methods=["POST"])
def api_simulate_bracket():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    data    = request.json
    teams   = data.get("teams", [])   # must be 4 or 8
    neutral = data.get("neutral", True)
    n_sim   = data.get("n_sim", 3000)
    model   = data.get("model", "historical")

    n = len(teams)
    if n not in (4, 8):
        return jsonify(error="Need 4 or 8 teams for bracket"), 400
    for t in teams:
        if t not in _state["team_idx"]:
            return jsonify(error=f"Team not found: {t}"), 400

    def sim_match(home, away):
        if model == "advanced":
            res = predict_advanced(home, away, neutral)
        else:
            res = predict_historical(home, away, neutral)
        r = np.random.random()
        # No draws in knockout — redistribute draw prob equally
        ph = res["prob_home"] + res["prob_draw"] * 0.5
        return home if r < ph else away

    win_count     = {t: 0 for t in teams}
    final_count   = {t: 0 for t in teams}
    sf_count      = {t: 0 for t in teams} if n == 8 else None
    round_results = []   # store one full bracket for display

    sample_bracket = None

    for sim_i in range(n_sim):
        remaining = teams[:]

        bracket_rounds = []

        while len(remaining) > 1:
            next_round = []
            round_matchups = []
            for i in range(0, len(remaining), 2):
                h, a = remaining[i], remaining[i+1]
                w = sim_match(h, a)
                next_round.append(w)
                round_matchups.append({"home": h, "away": a, "winner": w})
                if n == 8 and len(remaining) == 4:
                    sf_count[h] += 1; sf_count[a] += 1

            bracket_rounds.append(round_matchups)
            remaining = next_round

        champion = remaining[0]
        win_count[champion]   += 1
        final_count[remaining[0]] += 1
        # finalists (last round had 2 teams)
        if bracket_rounds:
            last = bracket_rounds[-1]
            if last:
                final_count[last[0]["away"]] += 1 if last[0]["winner"] == last[0]["home"] else 0

        if sim_i == 0:
            sample_bracket = bracket_rounds

    results = sorted([
        {
            "team":        t,
            "champion_pct": round(win_count[t] / n_sim * 100, 1),
            "final_pct":   round(final_count.get(t, 0) / n_sim * 100, 1),
            "sf_pct":      round(sf_count[t] / n_sim * 100, 1) if sf_count else None,
        }
        for t in teams
    ], key=lambda x: x["champion_pct"], reverse=True)

    # Chart
    fig, ax = plt.subplots(figsize=(10, max(5, n * 0.7)))
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_2)

    bar_teams   = [r["team"] for r in results][::-1]
    champ_pcts  = [r["champion_pct"] for r in results][::-1]
    team_colors_list = [TEAL, BLUE, "#8b5cf6", "#f59e0b",
                        "#ef4444", "#10b981", "#f97316", "#a855f7"]

    bars = ax.barh(bar_teams, champ_pcts,
                   color=team_colors_list[:n], alpha=0.88, edgecolor=CARD_BG)
    for bar, v in zip(bars, champ_pcts):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{v}%", va="center", fontsize=9, fontweight="bold", color="#e8f0ff")

    ax.set_xlabel("Champion probability (%)", color=INK2)
    ax.set_title("Knockout Bracket — Champion Probability",
                 fontsize=13, color="#e8f0ff", pad=10)
    ax.set_xlim(0, max(champ_pcts) + 12)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    mc_style(fig, [ax])
    fig.tight_layout()

    return jsonify(
        results=results,
        sample_bracket=sample_bracket,
        n_sim=n_sim,
        chart=fig_to_b64(fig),
    )

# ── FIXTURES / PREDICTIONS OF THE DAY ─────────────────────────────────────────
def fixtures_run_predictions(fixture_id=None):
    """Run both models on all unpredicted fixtures (or a specific one)."""
    if not _state["ready"]: return
    with db_connect() as conn:
        if fixture_id:
            rows = conn.execute("SELECT * FROM fixtures WHERE id=?", (fixture_id,)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM fixtures WHERE predicted_at IS NULL"
            ).fetchall()

    for row in rows:
        home = row["home"]; away = row["away"]
        if home not in _state["team_idx"] or away not in _state["team_idx"]:
            continue
        try:
            h = predict_historical(home, away, bool(row["neutral"]))
            a = predict_advanced(home, away, bool(row["neutral"]))
            with db_connect() as conn:
                conn.execute("""
                    UPDATE fixtures SET
                        hist_prob_home=?,  hist_prob_draw=?,  hist_prob_away=?,
                        hist_score_home=?, hist_score_away=?,
                        hist_exp_home=?,   hist_exp_away=?,
                        adv_prob_home=?,   adv_prob_draw=?,   adv_prob_away=?,
                        adv_score_home=?,  adv_score_away=?,
                        adv_exp_home=?,    adv_exp_away=?,
                        predicted_at=?
                    WHERE id=?
                """, (
                    round(h["prob_home"]*100,1), round(h["prob_draw"]*100,1), round(h["prob_away"]*100,1),
                    int(round(h["exp_home"])), int(round(h["exp_away"])),
                    round(h["exp_home"],2), round(h["exp_away"],2),
                    round(a["prob_home"]*100,1), round(a["prob_draw"]*100,1), round(a["prob_away"]*100,1),
                    int(round(a["exp_home"])), int(round(a["exp_away"])),
                    round(a["exp_home"],2), round(a["exp_away"],2),
                    datetime.utcnow().isoformat(),
                    row["id"]
                ))
        except Exception as e:
            print(f"[Fixtures] Error predicting {home} vs {away}: {e}")


@app.route("/api/fixtures", methods=["GET"])
def api_fixtures_get():
    """Return upcoming fixtures with cached predictions."""
    days_ahead = int(request.args.get("days", 7))
    cutoff = (date.today() + timedelta(days=days_ahead)).isoformat()
    today  = date.today().isoformat()
    with db_connect() as conn:
        rows = conn.execute("""
            SELECT * FROM fixtures
            WHERE match_date >= ?
            AND   match_date <= ?
            ORDER BY match_date ASC
        """, (today, cutoff)).fetchall()
    return jsonify(fixtures=[dict(r) for r in rows])


@app.route("/api/fixtures", methods=["POST"])
def api_fixtures_add():
    """Add a fixture and immediately predict it."""
    d = request.json
    home       = d.get("home","").strip()
    away       = d.get("away","").strip()
    match_date = d.get("match_date","").strip()
    tournament = d.get("tournament","").strip()
    neutral    = bool(d.get("neutral", False))

    if not home or not away or not match_date:
        return jsonify(error="home, away, match_date required"), 400
    if home not in _state.get("team_idx", {}):
        return jsonify(error=f"Team not found: {home}"), 400
    if away not in _state.get("team_idx", {}):
        return jsonify(error=f"Team not found: {away}"), 400

    with db_connect() as conn:
        cur = conn.execute("""
            INSERT INTO fixtures (match_date, home, away, tournament, neutral, added_at)
            VALUES (?,?,?,?,?,?)
        """, (match_date, home, away, tournament, int(neutral),
              datetime.utcnow().isoformat()))
        fid = cur.lastrowid

    # Run predictions in background
    threading.Thread(target=fixtures_run_predictions, args=(fid,), daemon=True).start()
    return jsonify(id=fid, ok=True)


@app.route("/api/fixtures/<int:fid>", methods=["DELETE"])
def api_fixtures_delete(fid):
    with db_connect() as conn:
        conn.execute("DELETE FROM fixtures WHERE id=?", (fid,))
    return jsonify(ok=True)


@app.route("/api/fixtures/<int:fid>/result", methods=["POST"])
def api_fixtures_result(fid):
    """Set the actual result for a fixture."""
    d = request.json
    ah = int(d.get("actual_home", 0))
    aa = int(d.get("actual_away", 0))
    with db_connect() as conn:
        conn.execute(
            "UPDATE fixtures SET actual_home=?, actual_away=? WHERE id=?",
            (ah, aa, fid)
        )
    return jsonify(ok=True)



@app.route("/api/fixtures/predict-all", methods=["POST"])
def api_fixtures_predict_all():
    if not _state["ready"]: return jsonify(error="Model not ready"), 503
    threading.Thread(target=fixtures_run_predictions, daemon=True).start()
    return jsonify(ok=True)


# ── STARTUP ───────────────────────────────────────────────────────────────────
# Start model init in background — works for both gunicorn and direct python
_init_thread = threading.Thread(target=init_model, daemon=True)
_init_thread.start()

if __name__ == "__main__":
    print("\n  MatchCast running at http://127.0.0.1:5000\n")
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
