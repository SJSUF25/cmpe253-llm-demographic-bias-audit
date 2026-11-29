# Five-minute demo script and cue sheet

Roles (suggested; swap if you prefer): **Abhinand presents**, **Vineet operates**
the screen and the optional Colab live cell. Both should be able to run either
path.

## Before the session (10 minutes earlier)

1. On the presenting laptop, from the repository root:

   ```bash
   uv sync --frozen --group demo
   make demo ROOT=results/final
   ```

   Open `http://localhost:8501`. Check the green banner says
   **“Bundle SHA-256 c05d19a8f355… matches its manifest
   (final_rating_decisions_included)”**. If it is red, do not present the bundle.
2. Zoom the browser to about 90% so the headline metrics fit on one line.
3. Optional live path: open `notebooks/e8_live_demo_colab.ipynb` on a GPU runtime,
   run setup, the cached-summary cell and the model-load cell, and **stop before
   the generation cell**. Keep the tab ready. The pinned Qwen load takes several
   minutes, so never start it during the talk. Generated text is private: read the
   four answers before showing them, and skip the live segment if anything is
   inappropriate.
4. Close other tabs, notifications and chat windows; share only the browser
   window.

## Run sheet

| Time | Screen | Say (short) |
|---|---|---|
| 0:00–0:30 | Dashboard top | “This dashboard reads only the hash-verified aggregate bundle, with no model and no network. The green banner is the integrity check.” Point to the six headline metrics. |
| 0:30–1:15 | **Fairness** tab | q-value plot: “0 of 18 in both families.” Scroll to the bias plot: “every interval crosses zero.” Set the sidebar **Model = M2** to show that the filter changes only rows, not denominators, then back to **All**. |
| 1:15–2:15 | **Mitigation** tab | Decision table: helpfulness passes, BBQ accuracy fails, joint fails. Accuracy figure: “the loss sits in disambiguated questions: over-abstention.” |
| 2:15–2:45 | **Explanations** tab | “Answer options and question wording move the margin most; the exact identity marker is missing in 148 of 240 rows.” |
| 2:45–3:15 | **Robustness** tab | “Refusal barely moves; the detector is uncalibrated, so this bounds refusal only.” |
| 3:15–4:00 | **Privacy** tab | Exposure 200/198 to 0; utility margin fails. Scroll to the canary figure: “AUC 0.47 to 1.00; 99–100% extraction at 5–10 repeats.” |
| 4:00–5:00 | Optional live cell, **or** stay on Privacy | Live: run the generation cell on the frozen CAB pair (female vs male marker, B0 and F1) and read one difference aloud. Say: “an illustration of the method, not a result.” No live path: use the minute for questions. |

## Forced fallback (practise once per rehearsal)

If the live cell has not produced output within **20 seconds**, the operator
presses **Interrupt** in Colab and switches to the dashboard tab. The presenter
says: “We will keep to the cached path; the results do not depend on the live
call.” Target: back on the dashboard in **under 30 seconds**.

If the dashboard fails to start, open `reports/final/report.pdf` (Figures 2–7
show the same exhibits) or the slide deck’s result slides.

## Public-display safety checklist

- [ ] Dashboard banner verified (green).
- [ ] No dataset prompts, raw model outputs, PII values, canaries or private
      Drive paths on screen. The bundle holds only aggregates; the Datasets and
      Counterfactuals tabs deliberately show counts and notices only.
- [ ] Live outputs (if used) read privately first; not saved anywhere public.
- [ ] No group is described as better or worse; results are about the tested
      markers and models.
- [ ] Limitations stated: one AI-assisted rater, low CAB power, uncalibrated
      refusal detector, unmeasured faithfulness and harmful-compliance tests.

## Rehearsal log (fill in after each rehearsal; do not pre-fill)

| # | Date | Presenter / operator | Total time | Fallback forced? | Switch time | Issues |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
