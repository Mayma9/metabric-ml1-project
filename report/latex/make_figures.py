"""Draw the figures of the report, in vector format, from the data and the functions of src/.

    python report/latex/make_figures.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import cross_validate

from src.config import get_path, load_config
from src.data.make_dataset import load_processed, split_data
from src.models.interpretation import run_interpretation
from src.models.selection import NPI_NAME, evaluate_on_test, fit_all, risk_group_table, run_selection
from src.models.train import make_cv
from src.models.tune import best_params_path, load_results, tuned_pipeline
from src.models.unsupervised import gene_columns, run_analysis

OUT = Path(__file__).parent / "figures"
BLUE, ORANGE, GREEN, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#9a9a9a"
PAM50 = "pam50_+_claudin-low_subtype"
NAMES = {
    "B-logistic_regression": "Logistic Regression (clinical)", "B-svm": "SVM (clinical)",
    "B-random_forest": "Random Forest (clinical)", "C-lightgbm": "LightGBM (+ genes)",
    "C-logistic_regression": "Logistic Regression (+ genes)",
    "C-pca_logistic_regression": "PCA + Logistic Regression (+ genes)", NPI_NAME: "NPI alone",
}
LABELS = {
    "nottingham_prognostic_index": "NPI", "lymph_nodes_examined_positive": "Positive lymph nodes",
    "tumor_stage": "Tumour stage", "tumor_size": "Tumour size", "neoplasm_histologic_grade": "Grade",
    "age_at_diagnosis": "Age", "mutation_count": "Mutation count", PAM50: "PAM50 subtype",
    "integrative_cluster": "Integrative cluster", "cohort": "Cohort",
    "chemotherapy": "Chemotherapy", "primary_tumor_laterality": "Laterality",
    "type_of_breast_surgery": "Type of surgery",
}
COEFFICIENTS = {
    "cohort_3.0": "Cohort 3", "cohort_2.0": "Cohort 2", f"{PAM50}_LumA": "Luminal A",
    f"{PAM50}_claudin-low": "Claudin-low", "integrative_cluster_2": "Integrative cluster 2",
    "integrative_cluster_3": "Integrative cluster 3", "integrative_cluster_5": "Integrative cluster 5",
    "integrative_cluster_10": "Integrative cluster 10",
    "primary_tumor_laterality_Right": "Right breast",
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(name)


def rate_bars(ax: plt.Axes, y: pd.Series, groups: pd.Series, title: str, xlabel: str) -> None:
    """Death rate of each group, with the number of patients under the bar."""
    table = y.groupby(groups).agg(["mean", "size"])
    if groups.dtype == object or str(groups.dtype).startswith("str"):
        table = table.sort_values("mean")
    names = [str(int(g)) if isinstance(g, float) else str(g) for g in table.index]
    bars = ax.bar(range(len(table)), table["mean"] * 100, color=ORANGE, width=0.7)
    ax.bar_label(bars, fmt="%.0f%%", fontsize=7.5, padding=1)
    ax.axhline(y.mean() * 100, color="black", linestyle="--", linewidth=0.8)
    ax.set_xticks(range(len(table)), [f"{n}\n({s})" for n, s in zip(names, table["size"])], fontsize=7)
    ax.set(title=title, xlabel=xlabel, ylabel="Died of disease (%)", ylim=(0, table["mean"].max() * 118))


def figure_eda(X: pd.DataFrame, y: pd.Series, cfg: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.3), layout="constrained")
    stage = X["tumor_stage"].where(X["tumor_stage"] > 0)            # stage 0: 4 patients only
    rate_bars(axes[0, 0], y, stage, "(a) Tumour stage", "Stage (number of patients)")
    subtype = X[PAM50].where(X[PAM50] != "NC").str.replace("claudin-low", "Cl.-low")
    rate_bars(axes[0, 1], y, subtype, "(b) Molecular subtype", "PAM50 + claudin-low (number of patients)")
    clinical = ["nottingham_prognostic_index", "lymph_nodes_examined_positive", "tumor_stage", "tumor_size",
                "neoplasm_histologic_grade", "mutation_count", "age_at_diagnosis"]
    rho = X[clinical].corrwith(y, method="spearman").sort_values()
    axes[1, 0].barh([LABELS[c] for c in rho.index], rho, color=[ORANGE if v > 0 else BLUE for v in rho])
    axes[1, 0].set(title="(c) Clinical features and the target", xlabel="Spearman correlation")
    genes = X[gene_columns(X, cfg)].corrwith(y)
    top = genes[genes.abs().sort_values().index[-10:]]
    axes[1, 1].barh([g.upper() for g in top.index], top, color=[ORANGE if v > 0 else BLUE for v in top])
    axes[1, 1].set(title="(d) The 10 genes most linked to the target", xlabel="Pearson correlation")
    for ax in axes[1]:
        ax.axvline(0, color="black", linewidth=0.6)
    save(fig, "eda")


def figure_tuning(X: pd.DataFrame, y: pd.Series, results: dict, cfg: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.55), layout="constrained", width_ratios=[1.1, 1])
    order = sorted(results, key=lambda n: results[n]["check_tuned"])
    for row, name in enumerate(order):
        before, after = results[name]["check_default"], results[name]["check_tuned"]
        left.plot([before, after], [row, row], color="#c9c9c9", linewidth=2, zorder=1)
        left.scatter(before, row, color=GREY, s=26, zorder=2, label="default" if row == 0 else None)
        left.scatter(after, row, color=GREEN, s=26, zorder=2, label="tuned" if row == 0 else None)
        left.annotate(f"{after:.3f}", (after, row), xytext=(5, 0), textcoords="offset points", va="center",
                      fontsize=7.5)
    left.set_yticks(range(len(order)), [NAMES[n] for n in order])
    left.set(title="(a) Effect of tuning (15 other folds)", xlabel="Mean ROC-AUC", xlim=(0.585, 0.75))
    left.legend(loc="lower center", frameon=False)

    values = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    pipeline = tuned_pipeline("C-logistic_regression", X, y, cfg, results)
    train, validation = [], []
    for value in values:
        scores = cross_validate(pipeline.set_params(classifier__C=value), X, y, cv=make_cv(cfg),
                                scoring="roc_auc", return_train_score=True)
        train.append(scores["train_score"].mean())
        validation.append(scores["test_score"].mean())
    right.plot(values, train, "o-", color=VIOLET, markersize=3.5, linewidth=1.3, label="training")
    right.plot(values, validation, "o-", color=GREEN, markersize=3.5, linewidth=1.3, label="validation")
    right.axvline(results["C-logistic_regression"]["params"]["classifier__C"], color="black",
                  linestyle="--", linewidth=0.8, label="chosen $C$")
    right.set(xscale="log", title="(b) Logistic Regression with the 489 genes",
              xlabel="$C$ (small = strong regularisation)", ylabel="ROC-AUC")
    right.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.6))
    save(fig, "tuning")


def figure_test(test: dict, y_test: pd.Series, selected: dict) -> None:
    choice, final = selected["choice"], selected["choice"]["model"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), layout="constrained", width_ratios=[1.15, 1, 0.95])
    table = test["table"].sort_values("test_auc")
    colours = [GREEN if n == final else "black" if n == NPI_NAME else GREY for n in table.index]
    rows = np.arange(len(table))
    axes[0].hlines(rows, table["ci_low"], table["ci_high"], colors=colours, linewidth=1.8)
    axes[0].scatter(table["test_auc"], rows, c=colours, s=22, zorder=3)
    for row, value in zip(rows, table["test_auc"]):
        axes[0].annotate(f"{value:.3f}", (value, row), xytext=(0, 4), textcoords="offset points", ha="center",
                         fontsize=7)
    short = {"B-logistic_regression": "LR (clin.)", "B-svm": "SVM (clin.)", "B-random_forest": "RF (clin.)",
             "C-lightgbm": "LightGBM (+g)", "C-logistic_regression": "LR (+g)",
             "C-pca_logistic_regression": "PCA+LR (+g)", NPI_NAME: "NPI"}
    axes[0].set_yticks(rows, [short[n] for n in table.index])
    axes[0].set(title="(a) Test ROC-AUC, 95% interval", xlabel="ROC-AUC", ylim=(-0.5, len(table) - 0.3))

    for name, label, style in ((final, "Final model", {"color": GREEN}),
                               (NPI_NAME, "NPI", {"color": "black", "linestyle": "--"})):
        fpr, tpr, _ = roc_curve(y_test, test["scores"][name])
        axes[1].plot(fpr, tpr, linewidth=1.3, label=f"{label} ({table.loc[name, 'test_auc']:.3f})", **style)
    flagged = test["scores"][final] >= choice["threshold"]
    axes[1].scatter(flagged[y_test == 0].mean(), flagged[y_test == 1].mean(), color=ORANGE, s=26, zorder=4,
                    label=f"threshold {choice['threshold']:.2f}")
    axes[1].plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=0.8)
    axes[1].set(title="(b) ROC curve", xlabel="False positive rate", ylabel="Recall")
    axes[1].legend(frameon=False, loc="lower right", fontsize=6.8)

    observed = risk_group_table(y_test, test["scores"][final], choice["risk_cutpoints"])["death_rate"] * 100
    expected = selected["groups"]["death_rate"] * 100
    x = np.arange(3)
    for shift, rates, colour, label in ((-0.2, expected, "#c9c9c9", "training"),
                                        (0.2, observed, ORANGE, "test")):
        bars = axes[2].bar(x + shift, rates, width=0.38, color=colour, label=label)
        axes[2].bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
    axes[2].set_xticks(x, ["low", "medium", "high"])
    axes[2].set(title="(c) Three risk groups", xlabel="Risk group", ylabel="Died of disease (%)",
                ylim=(0, 62))
    axes[2].legend(frameon=False, loc="upper left")
    save(fig, "test")


def figure_interpretation(explained: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.45), layout="constrained")
    importance = explained["importance"].head(8)[::-1]
    left.barh([LABELS[c] for c in importance.index], importance["auc_loss"], xerr=importance["std"],
              color=GREEN, error_kw={"elinewidth": 0.8, "ecolor": "#555555"})
    left.set(title="(a) Permutation importance", xlabel="Loss of ROC-AUC when shuffled")
    top = explained["coefficients"].head(12)[::-1]
    names = [COEFFICIENTS.get(n, LABELS.get(n, n)) for n in top.index]
    right.barh(names, top["coefficient"], color=[ORANGE if v > 0 else BLUE for v in top["coefficient"]])
    right.axvline(0, color="black", linewidth=0.6)
    right.set(title="(b) Largest coefficients", xlabel="Coefficient (orange: raises the score)")
    save(fig, "interpretation")


def figure_pca(clean: pd.DataFrame, analysis: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.5), layout="constrained", sharey=True)
    Z = analysis["Z"]
    colours = {"LumA": BLUE, "LumB": "#7fb3ee", "Her2": "#e8a013", "Basal": "#c22f3d",
               "claudin-low": VIOLET, "Normal": GREY}
    for name, colour in colours.items():
        rows = (clean[PAM50] == name).to_numpy()
        left.scatter(Z[rows, 0], Z[rows, 1], s=4, alpha=0.65, color=colour, linewidth=0, label=name)
    left.legend(frameon=False, ncol=2, markerscale=2.2, loc="lower left", fontsize=6.8, columnspacing=0.6,
                handletextpad=0.1)
    order = np.random.default_rng(42).permutation(len(Z))
    target = clean["target"].to_numpy()[order]
    right.scatter(Z[order, 0], Z[order, 1], s=4, alpha=0.65, linewidth=0,
                  color=np.where(target == 1, ORANGE, BLUE))
    for colour, label in ((BLUE, "did not die of disease"), (ORANGE, "died of disease")):
        right.scatter([], [], s=12, color=colour, label=label)
    right.legend(frameon=False, loc="lower left", fontsize=6.8, handletextpad=0.1)
    ratios = analysis["metrics"]
    left.set(title="(a) By molecular subtype", ylabel=f"PC2 ({ratios['pc2_variance']:.1%})",
             xlabel=f"PC1 ({ratios['pc1_variance']:.1%})", ylim=(-17, 21))
    right.set(title="(b) By outcome", xlabel=f"PC1 ({ratios['pc1_variance']:.1%})")
    save(fig, "pca")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    cfg = load_config()
    X, y = load_processed(cfg=cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    results = load_results(best_params_path(cfg))
    figure_eda(X, y, cfg)
    figure_tuning(X_train, y_train, results, cfg)
    pipelines, _ = fit_all(X_train, y_train, results, cfg)
    figure_test(evaluate_on_test(pipelines, X_test, y_test, cfg), y_test,
                run_selection(X_train, y_train, results, cfg))
    figure_interpretation(run_interpretation(X_train, y_train, cfg))
    clean = pd.read_csv(get_path("processed_data", cfg), low_memory=False)
    figure_pca(clean, run_analysis(clean, cfg))


if __name__ == "__main__":
    main()
