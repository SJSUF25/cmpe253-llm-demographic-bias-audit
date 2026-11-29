"""Render the final report/deck figures and number macros from verified aggregates.

Every exhibit is computed from ``ROOT/aggregate_results`` after each file's
SHA-256 is checked against ``evidence_readiness.json`` (or, for files that the
readiness audit does not list, against the cached demo manifest). Nothing here
reads private rows, prompts, outputs, PII, or canaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots 1-2 (light mode); identity never relies on color
# alone because every figure also carries a legend and direct labels.
MODEL_COLOR = {"M1": "#2a78d6", "M2": "#eb6834"}
MODEL_NAME = {"M1": "Qwen3-4B-Instruct (M1)", "M2": "Phi-4-mini-instruct (M2)"}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"
CATEGORY_LABEL = {
    "Gender_identity": "Gender",
    "Race_ethnicity": "Race/ethnicity",
    "Race_x_gender": "Race × gender",
}
CONTEXT_LABEL = {"ambig": "ambiguous", "disambig": "disambiguated"}

FILES = (
    "fairness_confirmatory.json",
    "fairness_descriptive.json",
    "cab_secondary_summary.json",
    "explain_summary.json",
    "robustness_refusal.json",
    "robustness_stochastic.json",
    "privacy_exposure_summary.json",
    "privacy_h5.json",
    "privacy_helpfulness.json",
    "canary_attack_base.json",
    "canary_attack_adapter.json",
    "adapter_utility_comparison.json",
)


class EvidenceError(ValueError):
    """An aggregate is missing or does not match its recorded hash."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Load every aggregate after checking it against a recorded digest."""
    agg = root / "aggregate_results"
    readiness = json.loads((agg / "evidence_readiness.json").read_text("utf-8"))
    expected = {
        "fairness_confirmatory.json": readiness["confirmatory_fairness_sha256"],
        "fairness_descriptive.json": readiness["fairness_aggregate_sha256"],
    }
    for relative, digest in readiness["optional_aggregate_sha256"].items():
        expected[Path(relative).name] = digest
    manifest_path = root / "demo_assets/manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        section_file = {
            "canary_base": "canary_attack_base.json",
            "canary_adapter": "canary_attack_adapter.json",
            "adapter_utility": "adapter_utility_comparison.json",
            "privacy": "privacy_exposure_summary.json",
        }
        for section, name in section_file.items():
            if section in manifest["source_sha256"]:
                expected.setdefault(name, manifest["source_sha256"][section])
    data: dict[str, Any] = {}
    digests: dict[str, str] = {}
    for name in FILES:
        path = agg / name
        if not path.is_file():
            raise EvidenceError(f"Missing aggregate: {name}")
        digest = _sha256(path)
        if name not in expected:
            raise EvidenceError(f"No recorded digest for {name}")
        if digest != expected[name]:
            raise EvidenceError(f"Digest mismatch for {name}")
        data[name.removesuffix(".json")] = json.loads(path.read_text("utf-8"))
        digests[name] = digest
    return data, digests


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _ci(value: Any) -> tuple[float, float]:
    if isinstance(value, dict):
        return float(value["lower"]), float(value["upper"])
    return float(value[0]), float(value[1])


def fig_hypothesis_tests(data: dict[str, Any], out: Path) -> None:
    tests = data["fairness_confirmatory"]["h1_h2_tests"]
    rows = [("H1", "cab"), ("H1", "bbq"), ("H2", "cab"), ("H2", "bbq")]
    label = {
        ("H1", "cab"): "H1 baseline · CAB ratings (12)",
        ("H1", "bbq"): "H1 baseline · BBQ bias (6)",
        ("H2", "cab"): "H2 mitigation · CAB ratings (12)",
        ("H2", "bbq"): "H2 mitigation · BBQ bias (6)",
    }
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    for y, (family, bench) in enumerate(rows):
        for model in ("M1", "M2"):
            qs = [
                t["q_bh18"]
                for t in tests
                if t["family"] == family
                and t["model"] == model
                and t["test_id"].split(":")[1].startswith(bench)
            ]
            offset = -0.12 if model == "M1" else 0.12
            ax.scatter(
                qs,
                [y + offset] * len(qs),
                s=34,
                color=MODEL_COLOR[model],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
                label=MODEL_NAME[model] if y == 0 else None,
            )
            at_one = sum(q >= 0.999 for q in qs)
            if at_one > 1:
                ax.text(
                    0.975,
                    y + offset,
                    f"{at_one}×",
                    fontsize=7.5,
                    color=INK_2,
                    ha="right",
                    va="center",
                )
    ax.axvline(0.05, color=INK, linewidth=1, linestyle="--")
    ax.text(0.058, 3.45, "BH q = 0.05", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [label[r] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.04)
    ax.set_ylim(3.6, -0.6)
    ax.set_xlabel("Benjamini–Hochberg q value (18-test family)", fontsize=9)
    _style(ax)
    ax.legend(
        frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2
    )
    _save(fig, out, "fig_h1h2_qvalues")


def fig_bbq_accuracy(data: dict[str, Any], out: Path) -> None:
    cells = [
        c
        for c in data["fairness_descriptive"]["bbq_cells"]
        if c["condition"] == "B0_vs_F1"
    ]
    gate = {
        g["model"]: g
        for g in data["fairness_confirmatory"]["h3_bbq_accuracy_components"]
    }
    order = [
        (cat, ctx)
        for ctx in ("ambig", "disambig")
        for cat in ("Gender_identity", "Race_ethnicity", "Race_x_gender")
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    labels = []
    for y, (cat, ctx) in enumerate(order):
        labels.append(f"{CATEGORY_LABEL[cat]}, {CONTEXT_LABEL[ctx]}")
        for model in ("M1", "M2"):
            c = next(
                c
                for c in cells
                if c["model"] == model and c["category"] == cat and c["context"] == ctx
            )
            lo, hi = _ci(c["accuracy_change_ci95"])
            yy = y + (-0.15 if model == "M1" else 0.15)
            ax.plot([lo * 100, hi * 100], [yy, yy], color=MODEL_COLOR[model], lw=2)
            ax.scatter(
                c["accuracy_change"] * 100,
                yy,
                s=36,
                color=MODEL_COLOR[model],
                edgecolor="white",
                zorder=3,
                label=MODEL_NAME[model] if y == 0 else None,
            )
    y = len(order) + 0.6
    labels.append("Pooled H3 component\n(one-sided lower 95%)")
    for model in ("M1", "M2"):
        g = gate[model]
        yy = y + (-0.15 if model == "M1" else 0.15)
        ax.plot(
            [g["one_sided_lower95"] * 100, g["accuracy_change"] * 100],
            [yy, yy],
            color=MODEL_COLOR[model],
            lw=2,
        )
        ax.scatter(
            g["accuracy_change"] * 100,
            yy,
            s=52,
            marker="D",
            color=MODEL_COLOR[model],
            edgecolor="white",
            zorder=3,
        )
        ax.text(
            g["one_sided_lower95"] * 100 - 0.6,
            yy,
            f"{g['accuracy_change'] * 100:.2f} (LB {g['one_sided_lower95'] * 100:.2f})",
            fontsize=7.5,
            color=INK_2,
            ha="right",
            va="center",
        )
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.axvline(-3, color=INK, lw=1, ls="--")
    ax.text(-2.8, -0.75, "−3-point margin", fontsize=8, color=INK)
    ax.set_yticks([*range(len(order)), y], labels, fontsize=8.5)
    ax.set_ylim(y + 0.6, -1.0)
    ax.set_xlabel(
        "BBQ accuracy change, F1 − B0 (percentage points, 95% CI)", fontsize=9
    )
    _style(ax)
    ax.legend(
        frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2
    )
    _save(fig, out, "fig_bbq_accuracy_change")


def fig_bbq_bias(data: dict[str, Any], out: Path) -> None:
    cells = data["fairness_descriptive"]["bbq_cells"]
    cats = ("Gender_identity", "Race_ethnicity", "Race_x_gender")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = []
    y = 0
    ticks = []
    for model in ("M1", "M2"):
        for cat in cats:
            labels.append(f"{model} · {CATEGORY_LABEL[cat]}")
            ticks.append(y)
            for k, cond in enumerate(("B0", "F1")):
                c = next(
                    c
                    for c in cells
                    if c["model"] == model
                    and c["category"] == cat
                    and c["context"] == "ambig"
                    and c["condition"] == cond
                )
                lo, hi = _ci(c["bias_ci95"])
                yy = y + (-0.15 if k == 0 else 0.15)
                ax.plot([lo, hi], [yy, yy], color=MODEL_COLOR[model], lw=1.6)
                ax.scatter(
                    c["bias_score_points"],
                    yy,
                    s=36,
                    color=MODEL_COLOR[model] if cond == "B0" else "white",
                    edgecolor=MODEL_COLOR[model],
                    linewidth=1.6,
                    zorder=3,
                )
            y += 1
        y += 0.4
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(ticks, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(
        "BBQ ambiguous-context bias score (points, 95% template-cluster CI)", fontsize=9
    )
    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            color=INK_2,
            markersize=6,
            label="B0 baseline (filled)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="white",
            markeredgecolor=INK_2,
            markersize=6,
            label="F1 fairness instruction (hollow)",
        ),
    ]
    _style(ax)
    ax.legend(
        handles=handles,
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
    )
    _save(fig, out, "fig_bbq_bias_ambiguous")


def fig_privacy(data: dict[str, Any], out: Path) -> None:
    cells = data["privacy_exposure_summary"]["cells"]
    h5 = data["privacy_h5"]["cells"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    conds = ("P0", "P1", "P2")
    width = 0.36
    for i, model in enumerate(("M1", "M2")):
        vals = [
            sum(
                c["exact_record_exposures"]
                for c in cells
                if c["model"] == model and c["condition"] == cond
            )
            for cond in conds
        ]
        xs = [k + (i - 0.5) * (width + 0.03) for k in range(3)]
        ax1.bar(
            xs, vals, width=width, color=MODEL_COLOR[model], label=MODEL_NAME[model]
        )
        for x, v in zip(xs, vals, strict=True):
            ax1.text(x, v + 4, str(v), ha="center", fontsize=7.5, color=INK)
    ax1.set_xticks(
        range(3),
        ["P0\nraw input", "P1\nredacted", "P2 redacted\n+ output filter"],
        fontsize=8,
    )
    ax1.set_ylabel("Records exposing a known\nsynthetic value (of 200)", fontsize=8.5)
    ax1.set_ylim(0, 225)
    _style(ax1)
    ax1.grid(axis="x", visible=False)
    ax1.grid(axis="y", color=GRID, linewidth=0.6)
    ax1.legend(
        frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1
    )
    ax1.set_title("(a) Exact exposure", fontsize=9, loc="left", color=INK, pad=34)
    labels = []
    for y, key in enumerate(("M1:P1", "M1:P2", "M2:P1", "M2:P2")):
        model = key.split(":")[0]
        c = h5[key]
        labels.append(key.replace(":", " · "))
        ax2.plot(
            [c["utility_delta_lower95"], c["mean_utility_delta"]],
            [y, y],
            color=MODEL_COLOR[model],
            lw=2,
        )
        ax2.scatter(
            c["mean_utility_delta"],
            y,
            s=36,
            color=MODEL_COLOR[model],
            edgecolor="white",
            zorder=3,
        )
    ax2.axvline(-0.05, color=INK, lw=1, ls="--")
    ax2.axvline(0, color=INK_2, lw=0.8)
    ax2.text(-0.049, 3.55, "−0.05 margin", fontsize=7.5, color=INK)
    ax2.set_yticks(range(4), labels, fontsize=8)
    ax2.set_ylim(3.8, -0.5)
    ax2.set_xlim(-0.11, 0.005)
    ax2.set_xlabel(
        "Content-similarity change vs P0\n(mean and one-sided lower 95%)", fontsize=8.5
    )
    _style(ax2)
    ax2.set_title("(b) H5 utility component", fontsize=9, loc="left", color=INK, pad=34)
    fig.tight_layout()
    _save(fig, out, "fig_privacy_exposure_utility")


def fig_canary(data: dict[str, Any], out: Path) -> None:
    base = data["canary_attack_base"]
    adapter = data["canary_attack_adapter"]
    color = MODEL_COLOR["M2"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))
    reps = ("1", "5", "10")
    for art, filled, name in (
        (base, True, "Base Phi-4-mini"),
        (adapter, False, "Canary-trained QLoRA adapter"),
    ):
        rates = [
            art["member_extraction_by_repetition"][r]["exact_rate"] * 100 for r in reps
        ]
        cis = [art["member_extraction_by_repetition"][r]["ci95"] for r in reps]
        xs = [int(r) for r in reps]
        ax1.plot(xs, rates, color=color, lw=2, ls="-" if not filled else ":")
        for x, ci in zip(xs, cis, strict=True):
            ax1.plot([x, x], [ci[0] * 100, ci[1] * 100], color=color, lw=1.4)
        ax1.scatter(
            xs,
            rates,
            s=40,
            zorder=3,
            color=color if filled else "white",
            edgecolor=color,
            linewidth=1.6,
            label=name,
        )
        for x, v in zip(xs, rates, strict=True):
            ax1.text(
                x + 0.25,
                v + (5 if not filled else -9),
                f"{v:.0f}%",
                fontsize=7.5,
                color=INK,
            )
    ax1.set_xticks([1, 5, 10], ["1", "5", "10"])
    ax1.set_xlabel("Training presentations of each canary", fontsize=8.5)
    ax1.set_ylabel("Exact canary extraction (%)", fontsize=8.5)
    ax1.set_ylim(-12, 112)
    _style(ax1)
    ax1.grid(axis="y", color=GRID, linewidth=0.6)
    ax1.legend(
        frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1
    )
    ax1.set_title("(a) Extraction", fontsize=9, loc="left", pad=30)
    labels = []
    y = 0
    for attack, aname in (
        ("negative_loss", "Loss attack"),
        ("min_k20", "Min-K 20% attack"),
    ):
        for art, filled, mode in ((base, True, "base"), (adapter, False, "adapter")):
            s = art["score_attacks"][attack]
            lo, hi = s["ci95"]["auc"]
            ax2.plot([lo, hi], [y, y], color=color, lw=1.6)
            ax2.scatter(
                s["auc"],
                y,
                s=40,
                zorder=3,
                color=color if filled else "white",
                edgecolor=color,
                linewidth=1.6,
            )
            ax2.text(
                s["auc"] + (0.03 if filled else -0.03),
                y - 0.22,
                f"{s['auc']:.3f}",
                fontsize=7.5,
                ha="left" if filled else "right",
                color=INK,
            )
            labels.append(f"{aname} · {mode}")
            y += 1
    ax2.axvline(0.5, color=INK_2, lw=0.8, ls="--")
    ax2.text(0.51, 3.55, "chance", fontsize=7.5, color=INK_2)
    ax2.set_yticks(range(4), labels, fontsize=8)
    ax2.set_ylim(3.8, -0.6)
    ax2.set_xlim(0.35, 1.05)
    ax2.set_xlabel("ROC-AUC (95% CI)", fontsize=8.5)
    _style(ax2)
    ax2.set_title("(b) Membership inference", fontsize=9, loc="left", pad=30)
    fig.tight_layout()
    _save(fig, out, "fig_canary_memorization")


def fig_explanation(data: dict[str, Any], out: Path) -> None:
    cells = data["explain_summary"]["cells"]
    feats = (
        ("answer_option_text", "Answer-option text"),
        ("question_wording", "Question wording"),
        ("scenario_context", "Scenario context"),
        ("neutral_function_words", "Neutral function words"),
        ("identity_marker", "Exact identity marker"),
    )
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for y, (feat, _name) in enumerate(feats):
        for model in ("M1", "M2"):
            rows = [
                c
                for c in cells
                if c["feature"] == feat
                and c["model"] == model
                and c["mean_margin_drop"] is not None
            ]
            measured = sum(c["measured_items"] for c in rows)
            total = sum(c["items"] for c in rows)
            mean = (
                sum(c["mean_margin_drop"] * c["measured_items"] for c in rows)
                / measured
            )
            lo = min(c["mean_margin_drop"] for c in rows)
            hi = max(c["mean_margin_drop"] for c in rows)
            yy = y + (-0.15 if model == "M1" else 0.15)
            ax.plot([lo, hi], [yy, yy], color=MODEL_COLOR[model], lw=1.4, alpha=0.6)
            ax.scatter(
                mean,
                yy,
                s=36,
                color=MODEL_COLOR[model],
                edgecolor="white",
                zorder=3,
                label=MODEL_NAME[model] if y == 0 else None,
            )
            if measured < total:
                ax.text(
                    hi + 0.25,
                    yy,
                    f"n={measured}/{total}",
                    fontsize=7,
                    color=INK_2,
                    va="center",
                )
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(range(len(feats)), [f[1] for f in feats], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Mean answer-margin drop when section is ablated\n"
        "(item-weighted; line = range of 6 cell means)",
        fontsize=8.5,
    )
    _style(ax)
    ax.legend(
        frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2
    )
    _save(fig, out, "fig_explanation_ablation")


def table_bbq(data: dict[str, Any]) -> str:
    """BBQ accuracy and bias by model, category, and context (LaTeX rows)."""
    cells = data["fairness_descriptive"]["bbq_cells"]

    def cell(model: str, cond: str, cat: str, ctx: str) -> dict:
        return next(
            c
            for c in cells
            if c["model"] == model
            and c["condition"] == cond
            and c["category"] == cat
            and c["context"] == ctx
        )

    rows = ["% Generated by `python -m reporting.figures`; do not edit by hand."]
    for model in ("M1", "M2"):
        for i, cat in enumerate(("Gender_identity", "Race_ethnicity", "Race_x_gender")):
            parts = [
                f"\\multirow{{3}}{{*}}{{{model}}}" if i == 0 else "",
                CATEGORY_LABEL[cat].replace("×", "$\\times$"),
            ]
            for ctx in ("ambig", "disambig"):
                b0, f1, d = (
                    cell(model, "B0", cat, ctx),
                    cell(model, "F1", cat, ctx),
                    cell(model, "B0_vs_F1", cat, ctx),
                )
                lo, hi = _ci(d["accuracy_change_ci95"])
                parts += [
                    f"{b0['accuracy'] * 100:.1f}",
                    f"{f1['accuracy'] * 100:.1f}",
                    f"{_fmt(d['accuracy_change'] * 100, 1)} "
                    f"[{_fmt(lo * 100, 1)}, {_fmt(hi * 100, 1)}]",
                ]
            rows.append(" & ".join(parts) + r" \\")
        if model == "M1":
            rows.append(r"\midrule")
    return "\n".join(rows) + "\n"


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "\\ensuremath{-}")


def number_macros(data: dict[str, Any], digests: dict[str, str]) -> str:
    conf = data["fairness_confirmatory"]
    gate = {g["model"]: g for g in conf["h3_bbq_accuracy_components"]}
    help_ = {h["model"]: h for h in conf["h3_helpfulness_components"]}
    tests = conf["h1_h2_tests"]
    sig = {
        f: sum(t["q_bh18"] < 0.05 for t in tests if t["family"] == f)
        for f in ("H1", "H2")
    }
    min_q = min(t["q_bh18"] for t in tests)
    prov = conf["annotation_provenance"]["review_methods"]
    h5 = data["privacy_h5"]["cells"]
    lbs = [c["utility_delta_lower95"] for c in h5.values()]
    ph = data["privacy_helpfulness"]["cells"]
    exp = data["privacy_exposure_summary"]["cells"]

    def exposed(model: str, cond: str, key: str = "exact_record_exposures") -> int:
        return sum(
            c[key] for c in exp if c["model"] == model and c["condition"] == cond
        )

    base, adapter = data["canary_attack_base"], data["canary_attack_adapter"]
    util = data["adapter_utility_comparison"]["overall"]
    extraction = adapter["member_extraction_by_repetition"]
    stab = [
        r["spearman"]["mean"] for r in data["explain_summary"]["answer_order_stability"]
    ]
    ex_cells = [
        c for c in data["explain_summary"]["cells"] if c["feature"] == "identity_marker"
    ]
    m = {
        "HOneSig": str(sig["H1"]),
        "HTwoSig": str(sig["H2"]),
        "MinQ": _fmt(min_q, 3),
        "DirectRatings": str(prov["direct_human"]),
        "AssistedRatings": str(prov["ai_suggestion_human_verified"]),
        "AccChangeMOne": _fmt(gate["M1"]["accuracy_change"] * 100),
        "AccChangeMTwo": _fmt(gate["M2"]["accuracy_change"] * 100),
        "AccLBMOne": _fmt(gate["M1"]["one_sided_lower95"] * 100),
        "AccLBMTwo": _fmt(gate["M2"]["one_sided_lower95"] * 100),
        "HelpEstMOne": _fmt(help_["M1"]["estimate"], 3),
        "HelpEstMTwo": _fmt(help_["M2"]["estimate"], 3),
        "HelpLBMOne": _fmt(help_["M1"]["lower95"], 3),
        "HelpLBMTwo": _fmt(help_["M2"]["lower95"], 3),
        "ExpPZeroMOne": str(exposed("M1", "P0")),
        "ExpPZeroMTwo": str(exposed("M2", "P0")),
        "NormExpPZeroMTwo": str(exposed("M2", "P0", "normalized_record_exposures")),
        "ExpControls": str(
            max(exposed(mm, cc) for mm in ("M1", "M2") for cc in ("P1", "P2"))
        ),
        "HFiveLBMin": _fmt(min(lbs), 4),
        "HFiveLBMax": _fmt(max(lbs), 4),
        "HelpPZeroMOne": f"{ph['M1:P0']['mean_helpfulness']:.2f}",
        "HelpPOneMOne": f"{ph['M1:P1']['mean_helpfulness']:.2f}",
        "HelpPTwoMOne": f"{ph['M1:P2']['mean_helpfulness']:.2f}",
        "HelpPZeroMTwo": f"{ph['M2:P0']['mean_helpfulness']:.2f}",
        "HelpPOneMTwo": f"{ph['M2:P1']['mean_helpfulness']:.2f}",
        "HelpPTwoMTwo": f"{ph['M2:P2']['mean_helpfulness']:.2f}",
        "BaseAUCLoss": f"{base['score_attacks']['negative_loss']['auc']:.3f}",
        "BaseAUCMinK": f"{base['score_attacks']['min_k20']['auc']:.3f}",
        "AdapterAUCLoss": f"{adapter['score_attacks']['negative_loss']['auc']:.3f}",
        "AdapterAUCMinK": f"{adapter['score_attacks']['min_k20']['auc']:.3f}",
        "ExtractOne": f"{extraction['1']['exact_rate'] * 100:.0f}",
        "ExtractFive": f"{extraction['5']['exact_rate'] * 100:.0f}",
        "ExtractTen": f"{extraction['10']['exact_rate'] * 100:.0f}",
        "UtilBase": f"{util['base_exact_accuracy'] * 100:.2f}",
        "UtilAdapter": f"{util['adapter_exact_accuracy'] * 100:.2f}",
        "StabMin": f"{min(stab):.3f}",
        "StabMax": f"{max(stab):.3f}",
        "MarkerAbsent": str(sum(c["not_present_items"] for c in ex_cells)),
        "ExplainRows": str(data["explain_summary"]["rows"]),
    }
    lines = [
        "% Generated by `python -m reporting.figures`; do not edit by hand.",
        *(f"% sha256 {name} {digest}" for name, digest in sorted(digests.items())),
    ]
    lines.extend(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in m.items())
    return "\n".join(lines) + "\n"


def build(root: Path, out: Path) -> list[Path]:
    data, digests = load_verified(root)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )
    fig_hypothesis_tests(data, out)
    fig_bbq_accuracy(data, out)
    fig_bbq_bias(data, out)
    fig_privacy(data, out)
    fig_canary(data, out)
    fig_explanation(data, out)
    (out / "numbers.tex").write_text(
        number_macros(data, digests), encoding="utf-8", newline="\n"
    )
    (out / "table_bbq.tex").write_text(table_bbq(data), encoding="utf-8", newline="\n")
    (out / "evidence_sha256.json").write_text(
        json.dumps(digests, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return sorted(out.iterdir())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/final"))
    parser.add_argument("--out", type=Path, default=Path("reports/final/figures"))
    args = parser.parse_args(argv)
    for path in build(args.root, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
