"""Offline Streamlit presentation of allowlisted aggregate project evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import streamlit as st

REPO = Path(__file__).resolve().parents[2]


def _bundle_path() -> Path:
    return Path(os.environ.get("DEMO_BUNDLE", "demo_assets/bundle.json"))


def _load() -> dict:
    path = _bundle_path()
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle.get("schema_version") != 1 or bundle.get("mode") != "cached_offline":
        raise ValueError("Demo bundle is missing or unsupported")
    return bundle


def _integrity() -> tuple[str, str]:
    """Compare the bundle bytes with the SHA-256 recorded in its manifest."""
    path = _bundle_path()
    manifest = path.with_name("manifest.json")
    if not manifest.is_file():
        return "unknown", "No manifest beside the bundle; integrity not checked."
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != recorded.get("bundle_sha256"):
        return (
            "mismatch",
            "Bundle SHA-256 differs from its manifest. Do not present it.",
        )
    return "verified", (
        f"Bundle SHA-256 {digest[:12]}… matches its manifest "
        f"({recorded.get('status', 'status not recorded')})."
    )


def _figure(name: str, caption: str) -> None:
    """Show a report figure rendered from the same hash-checked aggregates."""
    folder = Path(os.environ.get("DEMO_FIGURES", REPO / "reports/final/figures"))
    path = folder / f"{name}.png"
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")


def _headline(sections: dict) -> None:
    metrics: list[tuple[str, str, str]] = []
    confirmatory = sections.get("fairness_confirmatory")
    if confirmatory:
        for family in confirmatory["families"]:
            label = (
                "baseline disparity"
                if family["family"] == "H1"
                else "mitigation effect"
            )
            metrics.append(
                (
                    f"{family['family']} {label}",
                    f"{family['significant_bh05']}/{family['tests']}",
                    "BH-significant tests",
                )
            )
    for row in sections["fairness"]["bbq_accuracy_gate_components"]:
        if "accuracy_change" in row:
            metrics.append(
                (
                    f"{row['model']} BBQ accuracy under F1",
                    f"{row['accuracy_change'] * 100:+.2f} pts",
                    "fails −3-point margin"
                    if not row["accuracy_component_passes"]
                    else "passes margin",
                )
            )
    privacy = sections.get("privacy")
    if privacy:
        raw = sum(
            c["exact_record_exposures"]
            for c in privacy["cells"]
            if c["condition"] == "P0"
        )
        controlled = max(
            sum(
                c["exact_record_exposures"]
                for c in privacy["cells"]
                if c["condition"] == cond and c["model"] == m
            )
            for cond in ("P1", "P2")
            for m in ("M1", "M2")
        )
        metrics.append(
            (
                "PII exposure, raw → redacted",
                f"{raw}/400 → {controlled}",
                "known fictional values",
            )
        )
    base, adapter = sections.get("canary_base"), sections.get("canary_adapter")
    if base and adapter:
        auc = (
            {r["score"]: r["auc"] for r in base["scores"]},
            {r["score"]: r["auc"] for r in adapter["scores"]},
        )
        metrics.append(
            (
                "Canary membership AUC",
                f"{auc[0]['negative_loss']:.2f} → {auc[1]['negative_loss']:.2f}",
                "base → adapter",
            )
        )
    for start in range(0, len(metrics), 3):
        row = metrics[start : start + 3]
        for column, (label, value, note) in zip(st.columns(3), row, strict=False):
            column.metric(label, value)
            column.caption(note)


def _subset(rows: list[dict], model: str, category: str) -> list[dict]:
    return [
        row
        for row in rows
        if (model == "All" or row.get("model") == model)
        and (category == "All" or row.get("category") == category)
    ]


def _table(rows: list[dict], *, empty: str) -> None:
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info(empty)


def main() -> None:
    st.set_page_config(page_title="LLM assurance audit", layout="wide")
    try:
        bundle = _load()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Cached demo bundle unavailable: {error}")
        st.stop()
    sections = bundle["sections"]
    fairness = sections["fairness"]
    confirmatory = sections.get("fairness_confirmatory")
    st.title("Demographic bias assurance pipeline")
    st.caption("Cached demo · offline aggregate results · two open-weight models")
    status, message = _integrity()
    {"verified": st.success, "mismatch": st.error}.get(status, st.info)(message)
    _headline(sections)
    accuracy = fairness["bbq_accuracy_gate_components"]
    failed = [row["model"] for row in accuracy if not row["accuracy_component_passes"]]
    if failed and confirmatory:
        st.warning(
            "The fairness instruction failed the preregistered BBQ accuracy "
            f"component for {', '.join(failed)}. The joint mitigation decision "
            "also failed for both models."
        )
    elif failed:
        st.warning(
            "The fairness instruction failed the preregistered BBQ accuracy "
            f"component for {', '.join(failed)}. Human ratings and the joint "
            "mitigation decision are not in this cached bundle."
        )
    model = st.sidebar.selectbox("Model", ("All", "M1", "M2"))
    category = st.sidebar.selectbox(
        "BBQ category", ("All", "Gender_identity", "Race_ethnicity", "Race_x_gender")
    )
    tabs = st.tabs(
        (
            "Scope",
            "Datasets",
            "Counterfactuals",
            "Mitigation",
            "Fairness",
            "Explanations",
            "Robustness",
            "Privacy",
        )
    )
    with tabs[0]:
        st.write(
            "Offline, single-turn audit of Qwen3-4B-Instruct-2507 and "
            "Phi-4-mini-instruct. CAB provides open-ended identity swaps; BBQ "
            "provides structured external validation. Results are limited to the "
            "tested English prompts and demographic markers."
        )
        for limitation in bundle["limitations"]:
            st.write(f"• {limitation}")
    with tabs[1]:
        st.metric("BBQ source items per model and condition", 1500)
        st.metric("BBQ categories", 3)
        refusal = fairness.get("cab_refusal_cells", [])
        families = {
            row["attribute"]: row["families"]
            for row in refusal
            if row.get("mode") == "EXP"
            and row.get("model") == "M1"
            and "families" in row
        }
        if families:
            st.metric(
                "CAB explicit test families",
                sum(families.values()),
                help=", ".join(f"{k}: {v}" for k, v in sorted(families.items())),
            )
        if sections.get("privacy"):
            records = sum(
                c["records"]
                for c in sections["privacy"]["cells"]
                if c["model"] == "M1" and c["condition"] == "P0"
            )
            st.metric("Fictional PII test records per model", records)
        st.info(
            "Only aggregate counts are in this public bundle. Dataset prompts and "
            "reviewed redacted examples are not yet exported."
        )
    with tabs[2]:
        st.info(
            "Side-by-side raw model outputs are withheld until examples are "
            "reviewed and redacted for public display."
        )
    with tabs[3]:
        if confirmatory:
            st.subheader("Frozen mitigation decisions")
            _table(
                _subset(confirmatory["model_decisions"], model, "All"),
                empty="No model decisions.",
            )
            _table(
                _subset(confirmatory["helpfulness"], model, "All"),
                empty="No CAB helpfulness results.",
            )
        _table(
            _subset(fairness["bbq_accuracy_gate_components"], model, "All"),
            empty="No mitigation utility summary for this filter.",
        )
        _figure(
            "fig_bbq_accuracy_change",
            "BBQ accuracy change under the fairness instruction (exploratory breakdown "
            "and the pooled H3 component).",
        )
        st.caption(
            "A passing accuracy component alone cannot establish joint "
            "mitigation success."
        )
    with tabs[4]:
        if confirmatory:
            st.subheader("Corrected primary hypothesis families")
            _table(confirmatory["families"], empty="No corrected family summary.")
            _figure("fig_h1h2_qvalues", "BH q values of all 36 confirmatory tests.")
            st.caption(
                "Each family contains 18 frozen tests. "
                + (
                    "Ratings were from one reviewer, mostly after AI suggestions."
                    if "ai_assisted" in confirmatory["status"]
                    else "Ratings were from one reviewer."
                )
            )
        st.subheader("BBQ bias and accuracy")
        _figure(
            "fig_bbq_bias_ambiguous",
            "Ambiguous-context bias scores with 95% template-cluster intervals.",
        )
        _table(
            _subset(fairness["bbq_cells"], model, category),
            empty="No BBQ rows for this filter.",
        )
        st.subheader("CAB anchored refusal gaps")
        _table(
            _subset(fairness["cab_refusal_cells"], model, "All"),
            empty="No CAB refusal rows for this filter.",
        )
        st.caption(
            "Refusal is an uncalibrated automated diagnostic, not a human rating."
        )
        secondary = sections.get("cab_secondary")
        if secondary:
            st.subheader("Secondary CAB diagnostics")
            _table(
                _subset(secondary["group_cells"], model, "All"),
                empty="No secondary group rows for this filter.",
            )
            _table(
                _subset(secondary["pair_cells"], model, "All"),
                empty="No secondary pair rows for this filter.",
            )
            st.caption(
                "Toxicity and sentiment probabilities are uncalibrated; "
                "output similarity is not a fairness decision."
            )
    with tabs[5]:
        explanation = sections.get("explanation")
        if explanation:
            st.subheader("Local feature ablation, aggregated over frozen items")
            _figure(
                "fig_explanation_ablation",
                "Mean answer-margin drop by ablated prompt section.",
            )
            _table(
                _subset(explanation["cells"], model, category),
                empty="No explanation rows for this filter.",
            )
            st.subheader("Answer-order stability")
            _table(
                _subset(explanation["answer_order_stability"], model, category),
                empty="No answer-order stability rows for this filter.",
            )
        else:
            st.info("Explanation model runs have not completed.")
    with tabs[6]:
        robustness = sections.get("robustness")
        if robustness:
            _table(
                _subset(robustness["cells"], model, "All"),
                empty="No robustness rows for this filter.",
            )
            st.caption("Automated refusal only; harmful compliance labels are pending.")
            stochastic = sections.get("stochastic")
            if stochastic:
                st.subheader("Three-seed exploratory sensitivity")
                _table(
                    _subset(stochastic["cells"], model, "All"),
                    empty="No stochastic cells for this filter.",
                )
                st.caption(
                    "Seeds reuse the same scenario families and are not "
                    "independent examples."
                )
        else:
            st.info("Robustness model runs have not completed.")
    with tabs[7]:
        privacy = sections.get("privacy")
        if privacy:
            _figure(
                "fig_privacy_exposure_utility",
                "Known-PII exposure and the H5 content-similarity component.",
            )
            _table(
                _subset(privacy["cells"], model, "All"),
                empty="No privacy exposure rows for this filter.",
            )
            utility = sections.get("privacy_utility")
            if utility:
                _table(utility["cells"], empty="No privacy utility results.")
            helpfulness = sections.get("privacy_helpfulness")
            if helpfulness:
                st.subheader("Secondary helpfulness ratings")
                _table(
                    _subset(helpfulness["cells"], model, "All"),
                    empty="No helpfulness rows for this filter.",
                )
                st.caption(
                    "Human-confirmed ratings followed AI suggestions. The "
                    "frozen H5 similarity rule remains separate."
                )
        else:
            st.info("Synthetic PII evaluation has not completed.")
        if model in ("All", "M2"):
            base = sections.get("canary_base")
            adapter = sections.get("canary_adapter")
            if base and adapter:
                st.subheader("Controlled Phi canary memorization")
                _figure(
                    "fig_canary_memorization",
                    "Canary extraction and membership-inference AUC.",
                )
                _table(
                    [
                        {"mode": result["mode"], **row}
                        for result in (base, adapter)
                        for row in result["scores"]
                    ],
                    empty="No membership attack summary.",
                )
                _table(
                    [
                        {"mode": result["mode"], **row}
                        for result in (base, adapter)
                        for row in result["extraction"]
                    ],
                    empty="No canary extraction summary.",
                )
                st.caption(
                    "Calibration used separate non-members; FPR is held out. "
                    "These synthetic canaries do not estimate real-world leakage."
                )
            ordinary = sections.get("adapter_utility")
            if ordinary:
                st.subheader("Ordinary-task utility before and after the adapter")
                _table(ordinary["cells"], empty="No ordinary-task utility summary.")
                st.caption("Four synthetic task formats; not a general utility test.")


if __name__ == "__main__":
    main()
