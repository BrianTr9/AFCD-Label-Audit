"""End-to-end benchmark: models x evaluation protocols, then audit/selective-prediction analyses."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import metrics as M
from . import plots
from .audit import noise_detection, review_queue
from .data import load_dataset, sha256
from .evaluate import (
    SCHEMES,
    cluster_bootstrap_ci,
    evaluate,
    macro_f1_metric,
    paired_bootstrap_diff,
    stack,
    wilson_interval,
)
from .labels import label
from .models import build_model


@dataclass(frozen=True)
class Config:
    name: str
    model: str
    missing: str = "zero"
    kwargs: dict = field(default_factory=dict, hash=False, compare=False)

    def build(self, seed: int):
        return build_model(self.model, self.missing, seed=seed, **self.kwargs)


CONFIGS = [
    Config("majority-class", "majority"),
    Config("kNN (log, scaled)", "knn"),
    Config("Decision tree", "dt"),
    Config("Logistic regression C=0.1", "logreg", kwargs={"logreg_c": 0.1}),
    Config("Logistic regression C=1", "logreg"),
    Config("Logistic regression C=10", "logreg", kwargs={"logreg_c": 10.0}),
    Config("Random forest (zero-fill)", "rf"),
    Config("Random forest (native NaN)", "rf", "native"),
    Config("Random forest (zero-fill + mask)", "rf", "zero_mask"),
    Config("Random forest (balanced)", "rf_bal"),
    Config("Extra trees", "et"),
    Config("Hist. gradient boosting (native NaN)", "hgb", "native"),
    Config("DIAGNOSTIC: RF on missingness mask only", "rf", "mask_only"),
]
NOT_ELIGIBLE = {"majority-class", "DIAGNOSTIC: RF on missingness mask only"}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def cell(v):
        return format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def single_split_baseline(ds, seed: int = 42) -> dict:
    """Reference protocol: one stratified 70/15/15 split, random forest with fixed hyperparameters."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X = ds.X.loc[:, ds.X.std() > 0].fillna(0)
    classes = np.array(sorted(ds.y.unique()))
    y = np.searchsorted(classes, ds.y.to_numpy())
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=seed, stratify=y)
    _, X_te, _, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )
    scaler = StandardScaler().fit(X_tr)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=20, max_features="sqrt", random_state=seed
    )
    rf.fit(scaler.transform(X_tr), y_tr)
    pred = rf.predict(scaler.transform(X_te))
    cm = M.confusion(y_te, pred, len(classes))
    hits = int((pred == y_te).sum())
    lo, hi = wilson_interval(hits, len(y_te))
    return {
        "n_features": int(X.shape[1]),
        "n_test": int(len(y_te)),
        "correct": hits,
        "accuracy": hits / len(y_te),
        "accuracy_wilson95": [lo, hi],
        "weighted_f1": M.weighted_f1(cm),
        "macro_f1": M.macro_f1(cm),
    }


def run_all(
    data_path: str | Path,
    out_dir: str | Path,
    n_repeats: int = 3,
    n_splits: int = 5,
    seed: int = 0,
    n_boot: int = 1000,
    noise_seeds: int = 3,
    configs: list[Config] | None = None,
    log=print,
) -> dict:
    out = Path(out_dir)
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    configs = configs or CONFIGS

    ds = load_dataset(data_path)
    classes = np.array(sorted(ds.y.unique()))
    k = len(classes)
    y = np.searchsorted(classes, ds.y.to_numpy())
    groups = ds.subcategory.to_numpy()
    row_groups = np.arange(len(y))
    class_labels = [label(c) for c in classes]
    f1_fn = macro_f1_metric(k)

    res: dict = {
        "dataset": {
            **ds.summary,
            "sha256": sha256(data_path),
            "n_subcategories": int(len(set(groups))),
        },
        "protocol": {"n_repeats": n_repeats, "n_splits": n_splits, "seed": seed, "n_boot": n_boot},
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    # ---- 1. benchmark -------------------------------------------------------------------------
    rows, probas = [], {}
    for cfg in configs:
        for scheme in SCHEMES:
            log(f"[benchmark] {cfg.name} / {scheme}")
            per_repeat, pr = evaluate(
                cfg.build, ds.X, y, groups, k, scheme, n_repeats, n_splits, seed
            )
            probas[(cfg.name, scheme)] = pr
            boot_groups = groups if scheme == "subcategory" else row_groups
            lo, hi = cluster_bootstrap_ci(y, pr[0], boot_groups, f1_fn, n_boot, seed)
            row = {"config": cfg.name, "scheme": scheme}
            for m in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "weighted_f1",
                "top3_accuracy",
                "nll",
                "ece",
            ):
                row[m] = per_repeat[m].mean()
                row[f"{m}_sd"] = per_repeat[m].std(ddof=0)
            row["ci_lo"], row["ci_hi"] = lo, hi
            rows.append(row)
    bench = pd.DataFrame(rows)
    bench.to_csv(out / "benchmark.csv", index=False)
    res["benchmark"] = bench.to_dict(orient="records")

    eligible = [c for c in configs if c.name not in NOT_ELIGIBLE]
    mean_f1 = {c.name: bench[bench.config == c.name]["macro_f1"].mean() for c in eligible}
    primary = max(eligible, key=lambda c: mean_f1[c.name])
    res["primary_model"] = {
        "name": primary.name,
        "mean_macro_f1_over_schemes": mean_f1[primary.name],
    }
    log(f"[primary] {primary.name}")

    plot_tbl = bench[["config", "scheme", "macro_f1", "ci_lo", "ci_hi"]]
    plots.benchmark_bars(plot_tbl, fig_dir / "benchmark_macro_f1.png")

    paired = []
    for other in ("Random forest (zero-fill)", "Hist. gradient boosting (native NaN)"):
        if other == primary.name or other not in {c.name for c in configs}:
            continue
        for scheme in SCHEMES:
            boot_groups = groups if scheme == "subcategory" else row_groups
            point, lo, hi = paired_bootstrap_diff(
                y,
                probas[(primary.name, scheme)][0],
                probas[(other, scheme)][0],
                boot_groups,
                f1_fn,
                n_boot,
                seed,
            )
            paired.append(
                {
                    "scheme": scheme,
                    "primary": primary.name,
                    "versus": other,
                    "macro_f1_diff": point,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    res["paired_vs_primary"] = paired
    res["single_split_baseline"] = single_split_baseline(ds)

    # ---- 2. primary model: per-class, slices, selective prediction, calibration ----------------
    stacked = {s: stack(y, probas[(primary.name, s)]) for s in SCHEMES}
    pc = pd.DataFrame(
        {
            "label": class_labels,
            "support": np.bincount(y, minlength=k),
            "n_subcategories": ds.subcategory.groupby(y).nunique().to_numpy(),
        }
    )
    cms = {}
    for s, (yy, pp) in stacked.items():
        cms[s] = M.confusion(yy, pp.argmax(axis=1), k) / len(probas[(primary.name, s)])
        pc[f"recall_{s}"] = M.per_class_recall(cms[s])
        pc[f"f1_{s}"] = M.per_class_f1(cms[s])
    pc.to_csv(out / "per_class.csv", index=False)
    res["per_class"] = pc.to_dict(orient="records")
    plots.per_class_bars(pc, fig_dir / "per_class_recall.png")
    plots.confusion_plot(
        cms["subcategory"],
        [c for c in classes],
        fig_dir / "confusion_subcategory.png",
        f"{primary.name}: unseen sub-category protocol",
    )

    deriv = ds.meta["derivation"].to_numpy()
    slice_rows = []
    for s, (yy, pp) in stacked.items():
        d_tiled = np.tile(deriv, len(probas[(primary.name, s)]))
        ok = pp.argmax(axis=1) == yy
        for d in pd.unique(deriv):
            sel = d_tiled == d
            slice_rows.append(
                {
                    "scheme": s,
                    "derivation": d,
                    "n": int((deriv == d).sum()),
                    "accuracy": float(ok[sel].mean()),
                }
            )
    slices = pd.DataFrame(slice_rows)
    slices.to_csv(out / "slices_by_derivation.csv", index=False)
    res["slices_by_derivation"] = slices.to_dict(orient="records")

    sel_rows, curves, bins = [], {}, {}
    for s, (yy, pp) in stacked.items():
        correct, conf = pp.argmax(axis=1) == yy, pp.max(axis=1)
        curves[s] = M.risk_coverage(correct, conf)
        bins[s] = M.reliability_bins(yy, pp)
        sel_rows.append(
            {
                "scheme": s,
                "aurc": M.aurc(correct, conf),
                "coverage_at_90": M.coverage_at_accuracy(correct, conf, 0.90),
                "coverage_at_95": M.coverage_at_accuracy(correct, conf, 0.95),
                "coverage_at_98": M.coverage_at_accuracy(correct, conf, 0.98),
                "threshold_at_95": M.threshold_at_accuracy(correct, conf, 0.95),
            }
        )
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(out / "selective_prediction.csv", index=False)
    res["selective_prediction"] = sel.to_dict(orient="records")
    plots.risk_coverage_plot(
        {s: (c[0], c[1]) for s, c in curves.items()}, fig_dir / "risk_coverage.png"
    )
    plots.reliability_plot(bins, fig_dir / "reliability.png")

    # ---- 3. audit: validate by injecting label noise, then build the review queue -------------
    log("[audit] label-noise injection")
    noise = noise_detection(
        primary.build, ds.X, y, groups, k, seeds=tuple(range(noise_seeds)), n_splits=n_splits
    )
    noise.to_csv(out / "noise_detection_raw.csv", index=False)
    agg = noise.groupby("noise_rate").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["chance_precision"] = agg["chance_precision_mean"]
    plots.noise_plot(agg, fig_dir / "noise_detection.png")
    res["noise_detection"] = agg.reset_index().to_dict(orient="records")

    mean_proba = np.mean(probas[(primary.name, "random")], axis=0)
    queue = review_queue(ds.meta, y, mean_proba, classes)
    queue.to_csv(out / "review_queue.csv", index=False)
    res["review_queue"] = {
        "n_flagged": int(len(queue)),
        "n_total": int(len(y)),
        "flag_rate": float(len(queue) / len(y)),
    }
    base = ds.meta["derivation"].value_counts()
    flagged = queue["derivation"].value_counts().reindex(base.index, fill_value=0)
    res["review_queue"]["flag_rate_by_derivation"] = (flagged / base).round(4).to_dict()
    res["recall_vs_structure_spearman"] = {
        "n_subcategories": float(
            pc["n_subcategories"].corr(pc["recall_subcategory"], method="spearman")
        ),
        "support": float(pc["support"].corr(pc["recall_subcategory"], method="spearman")),
    }

    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2))
    write_results_md(res, bench, pc, sel, agg, slices, queue, out / "RESULTS.md")
    log(f"[done] wrote results to {out}")
    return res


def write_results_md(res, bench, pc, sel, noise, slices, queue, path: Path):
    d, pr = res["dataset"], res["protocol"]
    show = bench.copy()
    show["macro-F1 [95% CI]"] = [
        f"{r.macro_f1:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in show.itertuples()
    ]
    show = show.rename(
        columns={"accuracy": "acc", "balanced_accuracy": "bal. acc", "top3_accuracy": "top-3"}
    )
    cols = ["config", "acc", "bal. acc", "macro-F1 [95% CI]", "top-3", "ece"]
    parts = [
        "# Results (auto-generated by `afcd-audit run`; do not edit by hand)\n",
        f"Data: {d['n_rows']} foods, {d['n_groups']} groups, {d['n_subcategories']} sub-categories; "
        f"{pr['n_repeats']}x repeated {pr['n_splits']}-fold CV, seed {pr['seed']}; "
        f"data sha256 `{d['sha256'][:16]}...`.\n",
        f"Primary model (best mean macro-F1 across both protocols): **{res['primary_model']['name']}**.\n",
        "Model selection uses the same folds that are reported, so primary-model numbers are mildly optimistic.\n",
    ]
    for scheme, title in (
        ("random", "Random split (new food with close relatives in the database)"),
        ("subcategory", "Unseen sub-category (novel food type)"),
    ):
        parts += [f"## Benchmark: {title}\n", md_table(show[show.scheme == scheme][cols]), ""]
    parts += [
        "## Paired comparison: primary model minus alternative (macro-F1, shared resamples)\n",
        md_table(pd.DataFrame(res["paired_vs_primary"])),
        "",
    ]
    cw = res["single_split_baseline"]
    parts += [
        "## Single-split baseline (one stratified 70/15/15 split, random forest)\n",
        f"Test accuracy {cw['accuracy']:.3f} ({cw['correct']}/{cw['n_test']}), Wilson 95% CI "
        f"[{cw['accuracy_wilson95'][0]:.3f}, {cw['accuracy_wilson95'][1]:.3f}]; weighted F1 "
        f"{cw['weighted_f1']:.4f}; macro-F1 {cw['macro_f1']:.3f}; {cw['n_features']} features.\n",
    ]
    parts += ["## Per-class recall of the primary model\n", md_table(pc), ""]
    sp = res["recall_vs_structure_spearman"]
    parts += [
        f"Spearman correlation of unseen-sub-category recall with the number of sub-categories in the "
        f"class: {sp['n_subcategories']:.2f}; with class size: {sp['support']:.2f}.\n"
    ]
    parts += ["## Selective prediction (primary model)\n", md_table(sel), ""]
    parts += [
        "## Accuracy by data provenance (`Derivation`, primary model)\n",
        md_table(slices),
        "",
    ]
    nz = noise.reset_index()[
        [
            "noise_rate",
            "auroc_mean",
            "auroc_std",
            "precision_at_k_mean",
            "precision_at_k_std",
            "chance_precision",
            "flag_rate_mean",
            "flag_precision_mean",
            "flag_recall_mean",
        ]
    ]
    parts += ["## Label-noise injection (validates the audit ranking)\n", md_table(nz), ""]
    parts += [
        f"## Review queue: {len(queue)} of {res['review_queue']['n_total']} entries disagree; top 25\n",
        "Share of entries flagged, by `Derivation`: "
        + ", ".join(
            f"{k} {v:.1%}" for k, v in res["review_queue"]["flag_rate_by_derivation"].items()
        )
        + ".\n",
        md_table(
            queue.head(25)[["food_name", "assigned", "predicted", "p_assigned", "p_predicted"]]
        ),
        "",
    ]
    path.write_text("\n".join(parts))
