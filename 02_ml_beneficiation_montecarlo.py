"""Module 2 - Chromite gravity-plant yield model (Random Forest) and per-tonne tribute valuation (Monte Carlo).

IMPORTANT: the plant data are a DOMAIN-CALIBRATED PARAMETRIC BENCHMARK, not company records. 300 shift
batches are simulated from a transparent recovery equation whose shape (saturating grade-recovery curve,
slime losses, throughput overload, grade-recovery trade-off) follows the standard behaviour of chromite
gravity circuits (ball mill -> spirals -> shaking tables). Concentrate yield then follows mass balance.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

ROOT = Path(__file__).parent
DATA, FIGS, OUT = ROOT / "data", ROOT / "figures", ROOT / "outputs"
FEATURES = ["rom_cr2o3_pct", "fines_slime_pct", "ball_mill_feed_tph", "target_conc_grade_pct"]
PARCEL_T, N_TRIALS, FEE = 10_000, 5_000, 28.0     # ROM parcel (t), Monte Carlo runs, tribute fee ($/t ROM)
COST_MU, COST_SD, PRICE_MU, PRICE_SD = 34.0, 4.0, 195.0, 22.0  # $/t ROM mining+processing; $/t concentrate
BLUE, ORANGE, VERMILLION, GREY = "#0072B2", "#E69F00", "#D55E00", "#7F7F7F"  # Okabe-Ito
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})


def recovery_model(grade, fines, tph, target):
    """Noise-free Cr2O3 recovery (%): ~58 % at 24 % head grade, ~80 % at 42 % (at 16 % slimes, 20 t/h, 49 % target)."""
    base = 87.0 - 214.0 * np.exp(-grade / 12.0)               # saturating grade-recovery curve
    slime_loss = 0.55 * (fines - 16.0)                         # <75 um slimes report to the settling pond
    overload = 0.04 * np.clip(tph - 20.0, 0, None) ** 2        # spirals/tables overloaded above ~20 t/h
    tradeoff = 1.5 * (target - 49.0)                           # cleaner concentrate spec -> lower recovery
    return base - slime_loss - overload - tradeoff


def make_batches(n=300, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"rom_cr2o3_pct": rng.uniform(22, 44, n), "fines_slime_pct": rng.uniform(8, 28, n),
                       "ball_mill_feed_tph": rng.uniform(12, 28, n), "target_conc_grade_pct": rng.uniform(47, 51, n)})
    df["recovery_pct"] = np.clip(recovery_model(*df[FEATURES].T.values) + rng.normal(0, 2.0, n), 35, 95)
    # Mass balance: t concentrate per t ROM = head grade x recovery / concentrate grade
    df["mass_yield_pct"] = df.rom_cr2o3_pct * (df.recovery_pct / 100.0) / df.target_conc_grade_pct * 100.0
    return df.round(3)


def fit_and_score(df, target):
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[target], test_size=0.2, random_state=42)
    folds = KFold(5, shuffle=True, random_state=42)
    out = {}
    for name, model in [("LinearRegression", LinearRegression()),
                        ("RandomForest", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42))]:
        cv = cross_val_score(model, X_tr, y_tr, cv=folds, scoring="r2")
        pred = model.fit(X_tr, y_tr).predict(X_te)
        out[name] = {"model": model, "pred": pred, "cv_r2_mean": round(cv.mean(), 4), "cv_r2_sd": round(cv.std(), 4),
                     "test_r2": round(r2_score(y_te, pred), 4), "test_rmse": round(root_mean_squared_error(y_te, pred), 4)}
    return out, y_te


def grid(grade, fines, tph=20.0, target=49.0):
    """Feature table for the RF at given head grades and slime fractions (broadcast together)."""
    grade, fines = np.broadcast_arrays(grade, fines)
    return pd.DataFrame({"rom_cr2o3_pct": grade.ravel(), "fines_slime_pct": fines.ravel(),
                         "ball_mill_feed_tph": tph, "target_conc_grade_pct": target})


def main():
    for folder in (DATA, FIGS, OUT):
        folder.mkdir(exist_ok=True)
    df = make_batches()
    df.to_csv(DATA / "chromite_plant_batches.csv", index=False)
    models = {t: fit_and_score(df, t) for t in ["mass_yield_pct", "recovery_pct"]}
    (yield_res, y_te), rf = models["mass_yield_pct"], models["mass_yield_pct"][0]["RandomForest"]["model"]
    importances = dict(zip(FEATURES, np.round(rf.feature_importances_, 4).tolist()))

    # ---------- Monte Carlo: 10,000 t ROM tribute parcel ----------
    rng = np.random.default_rng(2025)
    grade = np.clip(rng.normal(31.5, 3.2, N_TRIALS), 22, 44)   # stay inside the training range (no extrapolation)
    fines = np.clip(rng.normal(16.0, 3.5, N_TRIALS), 8, 28)
    rf_rmse = yield_res["RandomForest"]["test_rmse"]
    yield_pct = rf.predict(grid(grade, fines)) + rng.normal(0, rf_rmse, N_TRIALS)  # add model error as noise
    price, cost = rng.normal(PRICE_MU, PRICE_SD, N_TRIALS), rng.normal(COST_MU, COST_SD, N_TRIALS)
    margin = yield_pct / 100.0 * price - cost - FEE               # $/t ROM
    parcel_k = margin * PARCEL_T / 1000.0                         # $ thousand per parcel
    p5 = np.percentile(parcel_k, 5)

    # Decision grid: expected margin ($/t ROM) vs head grade and tribute fee (slime uncertainty averaged out)
    grades, fees = np.linspace(22, 44, 221), np.linspace(15, 45, 61)
    fines_draws = np.clip(np.random.default_rng(7).normal(16, 3.5, 400), 8, 28)
    X_grid = grid(grades[:, None], fines_draws[None, :])
    truth = lambda X: X.rom_cr2o3_pct * recovery_model(*X[FEATURES].T.values) / X.target_conc_grade_pct
    exp_yield = {name: np.asarray(f(X_grid)).reshape(len(grades), -1).mean(axis=1) for name, f in   # mean over slimes
                 [("RandomForest", rf.predict), ("LinearRegression", yield_res["LinearRegression"]["model"].predict),
                  ("parametric_equation", truth)]}
    exp_margin = exp_yield["RandomForest"][None, :] / 100.0 * PRICE_MU - COST_MU - fees[:, None]

    def breakeven(mean_yield, fee):  # lowest head grade with expected margin >= $0/t ROM
        ok = mean_yield / 100.0 * PRICE_MU - COST_MU - fee >= 0
        return None if not ok.any() else ("<22" if ok[0] else round(float(grades[np.argmax(ok)]), 1))

    results = {
        "dataset": "domain-calibrated parametric benchmark (n=300 simulated shift batches); no company records",
        "models": {t: {m: {k: v for k, v in r.items() if k not in ("model", "pred")} for m, r in res[0].items()}
                   for t, res in models.items()},
        "rf_feature_importance_mass_yield": importances,
        "monte_carlo": {"trials": N_TRIALS, "parcel_t_rom": PARCEL_T, "tribute_fee_usd_per_t": FEE,
                        "mean_margin_usd_per_t_rom": round(float(margin.mean()), 2),
                        "mean_parcel_profit_usd": round(float(parcel_k.mean() * 1000), 0),
                        "median_parcel_profit_usd": round(float(np.median(parcel_k) * 1000), 0),
                        "p5_parcel_profit_usd": round(float(p5 * 1000), 0),
                        "prob_loss": round(float((margin < 0).mean()), 4)},
        "breakeven_cr2o3_pct_by_fee_rf": {f"{f:.0f}": breakeven(exp_yield["RandomForest"], f) for f in range(15, 46, 5)},
        "breakeven_cr2o3_pct_at_28_usd_per_t": {k: breakeven(v, FEE) for k, v in exp_yield.items()},
    }

    # ---------- Figure 3: grade-recovery model + ML diagnostics ----------
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6), constrained_layout=True)
    g_line = np.linspace(22, 44, 200)
    for row, (target, label) in enumerate([("recovery_pct", "Cr$_2$O$_3$ recovery (%)"),
                                           ("mass_yield_pct", "Concentrate mass yield (% of ROM)")]):
        rf_t, a = models[target][0]["RandomForest"]["model"], ax[row, 0]
        mid = df.fines_slime_pct.between(14, 22)
        a.scatter(df.rom_cr2o3_pct[mid], df[target][mid], s=9, color="#CCCCCC", label="Batches, 14-22 % slimes")
        for lo, hi, f_curve, col in [(8, 14, 11, BLUE), (22, 28, 25, ORANGE)]:
            sel = df.fines_slime_pct.between(lo, hi)
            a.scatter(df.rom_cr2o3_pct[sel], df[target][sel], s=12, color=col, alpha=0.6, edgecolor="none",
                      label=f"Batches, {lo}-{hi} % slimes")
            a.plot(g_line, rf_t.predict(grid(g_line, f_curve)), color=col, lw=2, label=f"RF prediction, {f_curve} % slimes")
        a.set(xlabel="ROM head grade (% Cr$_2$O$_3$)", ylabel=label)
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(f"({'ab'[row]}) {'Recovery' if row == 0 else 'Mass yield'} vs head grade "
                    "(curves at 20 t/h, 49 % target)", loc="left")
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="lower right")
    order = np.argsort(rf.feature_importances_)
    names = ["ROM head grade", "Slime fraction <75 µm", "Ball-mill feed rate", "Target conc. grade"]
    bars = ax[0, 1].barh(np.array(names)[order], rf.feature_importances_[order], color=BLUE)
    ax[0, 1].bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax[0, 1].set(xlabel="Mean decrease in impurity (importance)", xlim=(0, rf.feature_importances_.max() * 1.2))
    ax[0, 1].set_title("(c) Random Forest feature importance (mass yield)", loc="left")
    ax[0, 1].spines[["top", "right"]].set_visible(False)
    a = ax[1, 1]
    for m, mk, col in [("LinearRegression", "s", GREY), ("RandomForest", "o", BLUE)]:
        r = yield_res[m]
        a.scatter(y_te, r["pred"], marker=mk, s=22, facecolor="none" if mk == "s" else col, edgecolor=col, alpha=0.8,
                  label=f"{'Linear' if m[0] == 'L' else 'Random Forest'}: R² = {r['test_r2']:.3f}, RMSE = {r['test_rmse']:.2f} %")
    lims = [y_te.min() - 2, y_te.max() + 2]
    a.plot(lims, lims, "k--", lw=0.8, label="1:1 line")
    a.set(xlim=lims, ylim=lims, xlabel="Actual mass yield (%)", ylabel="Predicted mass yield (%)")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    a.set_title(f"(d) Held-out test set (n = {len(y_te)})", loc="left")
    a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Chromite gravity-plant benchmark (n = 300 simulated shifts): grade-recovery behaviour and ML fit",
                 fontsize=11)
    fig.savefig(FIGS / "fig3_ml_grade_recovery_model.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------- Figure 4: Monte Carlo distribution + decision heatmap ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    money = lambda v: f"{'−' if v < 0 else ''}\\${abs(v):,.0f}k"  # escaped $ so matplotlib does not enter math mode
    bins = np.arange(np.floor(parcel_k.min() / 25) * 25, parcel_k.max() + 25, 25)  # $0 falls on a bin edge
    counts, edges, patches = a1.hist(parcel_k, bins=bins, color=BLUE, edgecolor="white", lw=0.3)
    for patch, left in zip(patches, edges[:-1]):
        if left < 0:
            patch.set_facecolor(VERMILLION)
    for x, style, lab in [(parcel_k.mean(), "-", f"Mean = {money(parcel_k.mean())}"),
                          (p5, "--", f"5th percentile = {money(p5)}"), (0, ":", "Break-even (\\$0)")]:
        a1.axvline(x, color="black", ls=style, lw=1.2, label=lab)
    a1.plot([], [], "s", color=VERMILLION, label=f"Loss outcomes: P(profit < 0) = {(margin < 0).mean():.1%}")
    a1.legend(frameon=False, fontsize=8, loc="upper right")
    a1.set(xlabel="Net parcel profit, 10,000 t ROM (US$ thousand)", ylabel="Number of trials (of 5,000)",
           ylim=(0, counts.max() * 1.35))
    a1.set_title(f"(a) {N_TRIALS:,} Monte Carlo trials, \\${FEE:.0f}/t tribute\n"
                 "head grade ~ N(31.5, 3.2) % Cr$_2$O$_3$, slimes ~ N(16, 3.5) %", loc="left")
    a1.spines[["top", "right"]].set_visible(False)
    lim = np.abs(exp_margin).max()
    mesh = a2.pcolormesh(grades, fees, exp_margin, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), shading="auto")
    cs = a2.contour(grades, fees, exp_margin, levels=[-20, -10, 10, 20, 40], colors="black", linewidths=0.4, alpha=0.6)
    a2.clabel(cs, fmt=lambda v: f"{v:+.0f}", fontsize=7)
    a2.contour(grades, fees, exp_margin, levels=[0], colors="black", linewidths=2.4)
    true_margin = exp_yield["parametric_equation"][None, :] / 100.0 * PRICE_MU - COST_MU - fees[:, None]
    a2.contour(grades, fees, true_margin, levels=[0], colors="black", linewidths=1.2, linestyles="--")
    fig.colorbar(mesh, ax=a2, label="Expected net margin (US\\$/t ROM)")
    be = breakeven(exp_yield["RandomForest"], FEE)
    a2.axhline(FEE, color="black", ls=":", lw=1)
    a2.plot(be, FEE, "o", ms=7, mfc="white", mec="black")
    a2.annotate(f"RF break-even at \\${FEE:.0f}/t:\n{be:.1f} % Cr$_2$O$_3$", (be, FEE), xytext=(be + 3.5, FEE + 6),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8),
                bbox=dict(boxstyle="round", fc="white", ec="black", lw=0.6))
    a2.legend(handles=[plt.Line2D([], [], color="black", lw=2.4, label="\\$0/t break-even cut-off (Random Forest)"),
                       plt.Line2D([], [], color="black", lw=1.2, ls="--", label="\\$0/t break-even (noise-free equation)")],
              loc="lower right", fontsize=8, framealpha=0.9)
    a2.set(xlabel="ROM head grade (% Cr$_2$O$_3$)", ylabel="Tribute fee to claim holder (US\\$/t ROM)")
    a2.set_title("(b) Decision map: expected net margin\nvs ROM head grade and tribute fee", loc="left")
    fig.savefig(FIGS / "fig4_monte_carlo_tribute_valuation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary_path = OUT / "results_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["module2_ml_montecarlo"] = results
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
