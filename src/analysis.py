"""Room type or location? Explaining nightly Airbnb prices in New York City.

DSA101 Final Project, Team Project 1.0.
Run from the repository root:

    python src/analysis.py

It reproduces every number, table and figure in the paper:
  results/results.json      all numbers
  results/*.csv             the tables
  figures/fig*.pdf / .png   the figures
  paper/numbers.tex         LaTeX macros the paper reads its numbers from
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "AB_NYC_2019.csv"
MIRROR = "https://raw.githubusercontent.com/ManarOmar/New-York-Airbnb-2019/master/AB_NYC_2019.csv"
RESULTS, FIGURES, PAPER = ROOT / "results", ROOT / "figures", ROOT / "paper"
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Staten Island", "Bronx"]
ROOMS = ["Entire home/apt", "Private room", "Shared room"]
NAVY, BLUE, ORANGE, GREY = "#14213D", "#2F6DB5", "#E2703A", "#8A93A6"

N_PERMUTATIONS = 1000   # permutation test of the borough R²
N_BOOTSTRAP = 1000      # bootstrap of the R² difference
N_IMPORTANCE = 10       # shuffles per input group for permutation importance


# --------------------------------------------------------------------------- helpers
def r_squared(data: pd.DataFrame, group: str, y: str = "log_price") -> float:
    """Share of the variance of y explained by one categorical factor (between / total)."""
    overall = data[y].mean()
    g = data.groupby(group, observed=True)[y].agg(["mean", "count"])
    between = (g["count"] * (g["mean"] - overall) ** 2).sum()
    total = ((data[y] - overall) ** 2).sum()
    return float(between / total)


def setup_style() -> None:
    for path in [
        "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
        "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
    ]:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight", "svg.hashsalt": "42",
    })


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- steps
def load_and_clean(res: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(DATA if DATA.exists() else MIRROR)
    res["rows_raw"], res["cols_raw"] = int(len(raw)), int(raw.shape[1])
    res["duplicate_ids"] = int(raw["id"].duplicated().sum())
    res["missing_reviews_per_month"] = int(raw["reviews_per_month"].isna().sum())
    res["price_max_raw"] = int(raw["price"].max())
    res["price_p995_raw"] = float(raw["price"].quantile(0.995))
    res["skew_raw"] = float(raw["price"].skew())

    step1 = raw[raw["price"] > 0].copy()
    res["removed_zero"], res["rows_after_zero"] = int(len(raw) - len(step1)), int(len(step1))
    clean = step1[step1["price"] <= 1000].copy()
    res["removed_over_1000"], res["rows_clean"] = int(len(step1) - len(clean)), int(len(clean))

    clean["reviews_per_month"] = clean["reviews_per_month"].fillna(0)
    clean["log_price"] = np.log(clean["price"])
    res["median_price"] = float(clean["price"].median())
    res["mean_price"] = float(clean["price"].mean())
    res["skew_clean"] = float(clean["price"].skew())
    res["skew_log"] = float(clean["log_price"].skew())
    return raw, clean


def descriptive(clean: pd.DataFrame, res: dict) -> None:
    med = clean.pivot_table(index="neighbourhood_group", columns="room_type",
                            values="price", aggfunc="median").loc[BOROUGHS, ROOMS]
    med.to_csv(RESULTS / "median_price_borough_room.csv", float_format="%.8f")
    res["median_by_borough"] = clean.groupby("neighbourhood_group")["price"].median().loc[BOROUGHS].to_dict()
    res["median_by_room"] = clean.groupby("room_type")["price"].median().loc[ROOMS].to_dict()
    mix = pd.crosstab(clean["neighbourhood_group"], clean["room_type"], normalize="index").loc[BOROUGHS, ROOMS]
    mix.to_csv(RESULTS / "room_type_mix.csv", float_format="%.8f")
    res["share_entire_manhattan"] = float(mix.loc["Manhattan", "Entire home/apt"])
    res["share_entire_bronx"] = float(mix.loc["Bronx", "Entire home/apt"])
    share = clean["neighbourhood_group"].value_counts(normalize=True)
    res["share_listings_manhattan_brooklyn"] = float(share["Manhattan"] + share["Brooklyn"])
    ratio = med["Entire home/apt"] / med["Private room"]
    res["entire_private_ratio_min"], res["entire_private_ratio_max"] = float(ratio.min()), float(ratio.max())

    # Figure 1: median price by borough and room type
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    x, w = np.arange(len(BOROUGHS)), 0.27
    for i, (room, col) in enumerate(zip(ROOMS, [NAVY, BLUE, GREY])):
        bars = ax.bar(x + (i - 1) * w, med[room], width=w - 0.03, color=col,
                      label=room.replace("/apt", ""))
        ax.bar_label(bars, fmt="%.0f", fontsize=5.5, padding=1)
    ax.set_xticks(x, ["Manhattan", "Brooklyn", "Queens", "Staten Isl.", "Bronx"])
    ax.set_ylabel("Median nightly price (USD)")
    ax.set_ylim(0, 215)
    ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1.0, 1.08), handlelength=1.0)
    save(fig, "fig1_median_price")

    # Figure 2: distribution of price, raw and log
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.45))
    axes[0].hist(clean["price"], bins=60, color=BLUE)
    axes[0].axvline(clean["price"].median(), color=ORANGE, lw=1)
    axes[0].set_xlabel("Nightly price (USD)")
    axes[0].set_ylabel("Listings")
    axes[1].hist(clean["log_price"], bins=60, color=NAVY)
    axes[1].axvline(clean["log_price"].median(), color=ORANGE, lw=1)
    axes[1].set_xlabel("log(price)")
    for ax, t in zip(axes, [f"skewness {clean['price'].skew():.1f}", f"skewness {clean['log_price'].skew():.2f}"]):
        ax.set_title(t, fontsize=7)
    save(fig, "fig0_distribution")

    # descriptive table: listings, share and median price per group
    rows = []
    for col, levels in [("neighbourhood_group", BOROUGHS), ("room_type", ROOMS)]:
        g = clean.groupby(col)["price"].agg(["count", "median"]).loc[levels]
        for lvl, r in g.iterrows():
            rows.append({"group": col, "level": lvl, "listings": int(r["count"]),
                         "share": r["count"] / len(clean), "median_price": r["median"]})
    res["descriptive_table"] = rows
    pd.DataFrame(rows).to_csv(RESULTS / "descriptive.csv", index=False, float_format="%.8f")


def variance_tests(clean: pd.DataFrame, res: dict) -> None:
    rng = np.random.default_rng(SEED)
    res["r2_room"] = r_squared(clean, "room_type")
    res["r2_borough"] = r_squared(clean, "neighbourhood_group")
    res["r2_neighbourhood"] = r_squared(clean, "neighbourhood")
    res["n_neighbourhoods"] = int(clean["neighbourhood"].nunique())

    null = []
    labels = clean["neighbourhood_group"].to_numpy()
    for _ in range(N_PERMUTATIONS):
        null.append(r_squared(clean.assign(neighbourhood_group=rng.permutation(labels)), "neighbourhood_group"))
    res["perm_max_null_r2"] = float(max(null))
    res["perm_p_value_upper"] = float((1 + sum(v >= res["r2_borough"] for v in null)) / (N_PERMUTATIONS + 1))

    diffs = []
    for _ in range(N_BOOTSTRAP):
        s = clean.sample(len(clean), replace=True, random_state=int(rng.integers(1_000_000_000)))
        diffs.append(r_squared(s, "room_type") - r_squared(s, "neighbourhood_group"))
    res["r2_diff"] = res["r2_room"] - res["r2_borough"]
    res["r2_diff_ci_low"], res["r2_diff_ci_high"] = (float(v) for v in np.percentile(diffs, [2.5, 97.5]))

    res["_null"], res["_diffs"] = null, diffs
    within_room = {r: r_squared(s, "neighbourhood_group") for r, s in clean.groupby("room_type")}
    within_borough = {b: r_squared(s, "room_type") for b, s in clean.groupby("neighbourhood_group")}
    res["within_room_borough_r2"] = within_room
    res["within_borough_room_r2"] = within_borough

    # robustness to cleaning choices
    raw_pos = res.pop("_raw_pos")
    versions = {
        "No price cap": raw_pos,
        "Cap at $500": raw_pos[raw_pos["price"] <= 500],
        "Cap at $1,000 (main)": raw_pos[raw_pos["price"] <= 1000],
        "Cap $1,000, available >= 1 day": raw_pos[(raw_pos["price"] <= 1000) & (raw_pos["availability_365"] > 0)],
        "Cap $1,000, min. nights <= 30": raw_pos[(raw_pos["price"] <= 1000) & (raw_pos["minimum_nights"] <= 30)],
    }
    rob = pd.DataFrame({k: {"rows": len(d), "r2_room": r_squared(d, "room_type"),
                            "r2_borough": r_squared(d, "neighbourhood_group")} for k, d in versions.items()}).T
    rob.to_csv(RESULTS / "robustness.csv", float_format="%.8f")
    res["robustness"] = rob.round(4).to_dict(orient="index")


def fig_tests(res: dict) -> None:
    null, diffs = res.pop("_null"), res.pop("_diffs")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.5))
    axes[0].hist(null, bins=30, color=GREY)
    axes[0].axvline(res["r2_borough"], color=ORANGE, lw=1.2)
    axes[0].set_xscale("symlog", linthresh=1e-3)
    axes[0].set_xlim(0, 0.3)
    axes[0].set_xticks([0, 0.001, 0.01, 0.1])
    axes[0].set_xticklabels(["0", ".001", ".01", ".1"])
    axes[0].annotate("observed", xy=(res["r2_borough"], axes[0].get_ylim()[1] * 0.5), xytext=(0.012, axes[0].get_ylim()[1] * 0.75), color="#B84E1A", fontsize=6, arrowprops=dict(arrowstyle="->", color="#B84E1A", lw=0.6))
    axes[0].set_xlabel("Borough $R^2$ (shuffled labels)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"Permutation test ({N_PERMUTATIONS:,})", fontsize=7)
    axes[1].hist(diffs, bins=30, color=BLUE)
    for v in (res["r2_diff_ci_low"], res["r2_diff_ci_high"]):
        axes[1].axvline(v, color=NAVY, lw=0.8, ls="--")
    axes[1].set_xlabel("$R^2_{room} - R^2_{borough}$")
    axes[1].set_title(f"Bootstrap ({N_BOOTSTRAP:,})", fontsize=7)
    save(fig, "fig_tests")


def regression(clean: pd.DataFrame, res: dict) -> None:
    design = pd.get_dummies(clean[["room_type", "neighbourhood_group"]]).astype(float)
    design = design.drop(columns=["room_type_Private room", "neighbourhood_group_Bronx"])
    design.insert(0, "intercept", 1.0)
    A, y = design.to_numpy(), clean["log_price"].to_numpy()
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    sigma2 = resid @ resid / (len(y) - A.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(A.T @ A)))
    out = pd.DataFrame({"coef": coef, "se": se, "pct": np.exp(coef) - 1,
                        "pct_low": np.exp(coef - 1.96 * se) - 1, "pct_high": np.exp(coef + 1.96 * se) - 1},
                       index=design.columns)
    out.to_csv(RESULTS / "regression.csv", float_format="%.8f")
    res["regression"] = out.drop(index="intercept").round(4).to_dict(orient="index")
    res["reg_r2"] = float(1 - resid @ resid / ((y - y.mean()) ** 2).sum())


def models(clean: pd.DataFrame, res: dict) -> None:
    X = clean[["room_type", "neighbourhood_group", "neighbourhood", "latitude", "longitude"]]
    y = clean["log_price"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    res["n_train"], res["n_test"] = int(len(Xtr)), int(len(Xte))

    def err(pred):  # typical error in dollars
        return float(np.median(np.abs(np.exp(pred) - np.exp(yte))))

    def linear(cols):
        m = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cols)]), LinearRegression())
        return m.fit(Xtr, ytr).predict(Xte)

    def forest(cols):
        cats = [c for c in cols if c in ("room_type", "neighbourhood_group")]
        m = make_pipeline(ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats)], remainder="passthrough"),
                          RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=SEED))
        return m.fit(Xtr[cols], ytr), cols

    knn = GridSearchCV(
        make_pipeline(ColumnTransformer([("room", OneHotEncoder(handle_unknown="ignore"), ["room_type"]),
                                         ("geo", StandardScaler(), ["latitude", "longitude"])]),
                      KNeighborsRegressor()),
        {"kneighborsregressor__n_neighbors": [10, 20, 40, 80, 160]}, cv=5, scoring="r2").fit(Xtr, ytr)
    res["knn_k"] = int(knn.best_params_["kneighborsregressor__n_neighbors"])
    res["knn_cv"] = {int(k): float(v) for k, v in zip(knn.cv_results_["param_kneighborsregressor__n_neighbors"],
                                                      knn.cv_results_["mean_test_score"])}

    full_cols = ["room_type", "neighbourhood_group", "latitude", "longitude"]
    rf, _ = forest(full_cols)
    preds = {
        "Baseline (training median)": np.full(len(yte), ytr.median()),
        "Linear: borough": linear(["neighbourhood_group"]),
        "Linear: room type": linear(["room_type"]),
        "Linear: room type + borough": linear(["room_type", "neighbourhood_group"]),
        "Linear: room type + neighbourhood": linear(["room_type", "neighbourhood"]),
        "k-NN: room type + lat/long": knn.predict(Xte),
        "Random forest: all inputs": rf.predict(Xte[full_cols]),
    }
    table = pd.DataFrame({k: {"test_r2": r2_score(yte, p), "typical_error_usd": err(p)} for k, p in preds.items()}).T
    table.to_csv(RESULTS / "models.csv", float_format="%.8f")
    res["models"] = table.round(4).to_dict(orient="index")

    # explainable AI: permutation importance (grouped) and drop-column importance
    rng = np.random.default_rng(SEED)
    base = r2_score(yte, rf.predict(Xte[full_cols]))
    groups = {"Room type": ["room_type"], "All location": ["neighbourhood_group", "latitude", "longitude"],
              "Exact lat/long": ["latitude", "longitude"], "Borough only": ["neighbourhood_group"]}
    perm = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(N_IMPORTANCE):
            shuffled = Xte[full_cols].copy()
            order = rng.permutation(len(shuffled))
            for c in cols:
                shuffled[c] = Xte[c].to_numpy()[order]
            drops.append(base - r2_score(yte, rf.predict(shuffled)))
        perm[name] = {"mean": float(np.mean(drops)), "sd": float(np.std(drops))}
    drop = {}
    for name, cols in {"Room type": ["neighbourhood_group", "latitude", "longitude"],
                       "All location": ["room_type"],
                       "Borough only": ["room_type", "latitude", "longitude"]}.items():
        m, used = forest(cols)
        drop[name] = float(base - r2_score(yte, m.predict(Xte[used])))
    res["perm_importance"], res["drop_importance"] = perm, drop
    pd.DataFrame({"permutation_mean": {k: v["mean"] for k, v in perm.items()},
                  "permutation_sd": {k: v["sd"] for k, v in perm.items()},
                  "drop_column": drop}).to_csv(RESULTS / "importance.csv", float_format="%.8f")

    # Figure 2: model comparison
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    names = list(table.index)[::-1]
    vals = table["test_r2"].to_numpy()[::-1]
    cols = [NAVY if ("forest" in n or "k-NN" in n) else (ORANGE if n == "Linear: borough" else
            (GREY if "Baseline" in n else BLUE)) for n in names]
    ax.barh(names, np.clip(vals, 0, None), color=cols, height=0.62)
    for i, (v, e) in enumerate(zip(vals, table["typical_error_usd"].to_numpy()[::-1])):
        ax.text(max(v, 0) + 0.008, i, f"{v:.2f}  (${e:.0f})", va="center", fontsize=6)
    ax.set_xlim(0, 0.78)
    ax.set_xlabel("Test $R^2$ of log price (typical error in USD)")
    save(fig, "fig2_models")

    # Figure 3: importance
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.55), sharey=True)
    order = ["Room type", "All location", "Borough only"]
    colors = [BLUE, ORANGE, ORANGE]
    for ax, vals, title in [(axes[0], [perm[k]["mean"] for k in order], "Shuffle input (permutation)"),
                            (axes[1], [drop[k] for k in order], "Retrain without (drop-column)")]:
        ax.barh(order[::-1], vals[::-1], color=colors[::-1], height=0.6)
        for i, v in enumerate(vals[::-1]):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=6)
        ax.set_title(title, fontsize=7)
        ax.set_xlim(0, 0.75)
        ax.set_xlabel("Drop in test $R^2$")
    save(fig, "fig3_importance")


def write_macros(res: dict) -> None:
    """LaTeX macros so that every number in the paper comes from this script."""
    r, reg, mod = res, res["regression"], res["models"]
    pct = lambda v: f"{100 * v:.0f}"
    def m(name, value):
        return f"\\newcommand{{\\{name}}}{{{value}}}"
    lines = [
        "% Generated by src/analysis.py. Do not edit by hand.",
        m("RowsRaw", f"{r['rows_raw']:,}"), m("ColsRaw", r["cols_raw"]),
        m("RemovedZero", r["removed_zero"]), m("RowsAfterZero", f"{r['rows_after_zero']:,}"),
        m("RemovedOver", r["removed_over_1000"]), m("RowsClean", f"{r['rows_clean']:,}"),
        m("MissingReviews", f"{r['missing_reviews_per_month']:,}"), m("PriceMax", f"{r['price_max_raw']:,}"),
        m("SkewRaw", f"{r['skew_raw']:.1f}"), m("SkewLog", f"{r['skew_log']:.2f}"),
        m("MedianPrice", f"{r['median_price']:.0f}"), m("MeanPrice", f"{r['mean_price']:.0f}"),
        m("RtwoRoom", f"{r['r2_room']:.2f}"), m("RtwoBorough", f"{r['r2_borough']:.2f}"),
        m("RtwoNeigh", f"{r['r2_neighbourhood']:.2f}"), m("NNeigh", r["n_neighbourhoods"]),
        m("PctRoom", pct(r["r2_room"])), m("PctBorough", pct(r["r2_borough"])),
        m("RtwoDiff", f"{r['r2_diff']:.2f}"), m("RtwoDiffLo", f"{r['r2_diff_ci_low']:.2f}"),
        m("RtwoDiffHi", f"{r['r2_diff_ci_high']:.2f}"), m("PermMax", f"{r['perm_max_null_r2']:.4f}"),
        m("NPerm", f"{N_PERMUTATIONS:,}"), m("NBoot", f"{N_BOOTSTRAP:,}"),
        m("WithinRoomLo", pct(min(r["within_room_borough_r2"].values()))),
        m("WithinRoomHi", pct(max(r["within_room_borough_r2"].values()))),
        m("WithinBoroughLo", pct(min(r["within_borough_room_r2"].values()))),
        m("WithinBoroughHi", pct(max(r["within_borough_room_r2"].values()))),
        m("ShareEntireMan", pct(r["share_entire_manhattan"])), m("ShareEntireBronx", pct(r["share_entire_bronx"])),
        m("ShareManBk", pct(r["share_listings_manhattan_brooklyn"])),
        m("RatioLo", f"{r['entire_private_ratio_min']:.1f}"), m("RatioHi", f"{r['entire_private_ratio_max']:.1f}"),
        m("RegEntire", pct(reg["room_type_Entire home/apt"]["pct"])),
        m("RegEntireLo", pct(reg["room_type_Entire home/apt"]["pct_low"])),
        m("RegEntireHi", pct(reg["room_type_Entire home/apt"]["pct_high"])),
        m("RegShared", pct(reg["room_type_Shared room"]["pct"])),
        m("RegMan", pct(reg["neighbourhood_group_Manhattan"]["pct"])),
        m("RegManLo", pct(reg["neighbourhood_group_Manhattan"]["pct_low"])),
        m("RegManHi", pct(reg["neighbourhood_group_Manhattan"]["pct_high"])),
        m("RegBk", pct(reg["neighbourhood_group_Brooklyn"]["pct"])),
        m("RegRtwo", f"{r['reg_r2']:.2f}"),
        m("NTrain", f"{r['n_train']:,}"), m("NTest", f"{r['n_test']:,}"), m("KnnK", r["knn_k"]),
    ]
    keys = {"Base": "Baseline (training median)", "LinBor": "Linear: borough", "LinRoom": "Linear: room type",
            "LinRB": "Linear: room type + borough", "LinRN": "Linear: room type + neighbourhood",
            "Knn": "k-NN: room type + lat/long", "Rf": "Random forest: all inputs"}
    for short, full in keys.items():
        lines.append(m(f"R{short}", f"{mod[full]['test_r2']:.2f}".replace("-", "$-$")))
        lines.append(m(f"E{short}", f"{mod[full]['typical_error_usd']:.0f}"))
    pi, di = r["perm_importance"], r["drop_importance"]
    lines += [m("PermRoom", f"{pi['Room type']['mean']:.2f}"), m("PermLoc", f"{pi['All location']['mean']:.2f}"),
              m("PermLatLong", f"{pi['Exact lat/long']['mean']:.2f}"), m("PermBor", f"{pi['Borough only']['mean']:.2f}"),
              m("DropRoom", f"{di['Room type']:.2f}"), m("DropLoc", f"{di['All location']:.2f}"),
              m("DropBor", f"{abs(di['Borough only']):.2f}")]
    rob = r["robustness"]
    rr = [v["r2_room"] for v in rob.values()]
    rb = [v["r2_borough"] for v in rob.values()]
    lines += [m("RobRoomLo", pct(min(rr))), m("RobRoomHi", pct(max(rr))),
              m("RobBorLo", pct(min(rb))), m("RobBorHi", pct(max(rb)))]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # tables, also generated, so the paper never holds a hand-typed number
    def num(v, d=2):
        s = f"{v:.{d}f}"
        return s.replace("-", "$-$")
    rows = [f"{name} & {num(v['test_r2'])} & \\${v['typical_error_usd']:.0f} \\\\" for name, v in mod.items()]
    (PAPER / "table_models.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = [f"{name.replace('$', chr(92) + '$').replace('>=', '$\\geq$').replace('<=', '$\\leq$')} & "
            f"{int(v['rows']):,} & {v['r2_room']:.2f} & {v['r2_borough']:.2f} \\\\" for name, v in rob.items()]
    (PAPER / "table_robustness.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    nice = {"room_type_Entire home/apt": "Entire home (vs.\\ private room)",
            "room_type_Shared room": "Shared room (vs.\\ private room)",
            "neighbourhood_group_Manhattan": "Manhattan (vs.\\ Bronx)",
            "neighbourhood_group_Brooklyn": "Brooklyn (vs.\\ Bronx)",
            "neighbourhood_group_Queens": "Queens (vs.\\ Bronx)",
            "neighbourhood_group_Staten Island": "Staten Island (vs.\\ Bronx)"}
    rows = [f"{nice[k]} & {num(100 * reg[k]['pct'], 0)}\\% & [{num(100 * reg[k]['pct_low'], 0)}, "
            f"{num(100 * reg[k]['pct_high'], 0)}] \\\\" for k in nice]
    (PAPER / "table_regression.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rows = []
    for i, d in enumerate(r["descriptive_table"]):
        if i == len(BOROUGHS):
            rows.append("\\midrule")
        name = d["level"].replace("/apt", "")
        rows.append(f"{name} & {d['listings']:,} & {100 * d['share']:.0f}\\% & \\${d['median_price']:.0f} \\\\")
    (PAPER / "table_descriptive.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    wr, wb = r["within_room_borough_r2"], r["within_borough_room_r2"]
    rows = [f"Within {k.replace('/apt', '').lower()}s & Borough & {wr[k]:.2f} \\\\" for k in ROOMS] + ["\\midrule"]
    rows += [f"Within {k} & Room type & {wb[k]:.2f} \\\\" for k in BOROUGHS]
    (PAPER / "table_within.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    for d in (RESULTS, FIGURES, PAPER):
        d.mkdir(exist_ok=True)
    setup_style()
    res: dict = {"seed": SEED}
    raw, clean = load_and_clean(res)
    pos = raw[raw["price"] > 0].copy()
    pos["log_price"] = np.log(pos["price"])
    res["_raw_pos"] = pos
    descriptive(clean, res)
    variance_tests(clean, res)
    fig_tests(res)
    regression(clean, res)
    models(clean, res)
    write_macros(res)
    rounded = json.loads(json.dumps(res, default=float), parse_float=lambda x: round(float(x), 8))
    (RESULTS / "results.json").write_text(json.dumps(rounded, indent=2), encoding="utf-8")
    print(f"Rows: {res['rows_raw']:,} raw -> {res['rows_clean']:,} clean")
    print(f"R2 room type {res['r2_room']:.3f} | R2 borough {res['r2_borough']:.3f} | "
          f"difference {res['r2_diff']:.3f} [{res['r2_diff_ci_low']:.3f}, {res['r2_diff_ci_high']:.3f}]")
    print(pd.DataFrame(res["models"]).T.round(3).to_string())
    print("Done: results/, figures/ and paper/numbers.tex are up to date.")


if __name__ == "__main__":
    main()
