# Halo VLM Field Report: Disclosed Failures & Fixes (`T-0130` / `T-0135`)

*Fair-proof / skill-proof framing only. Every metric is cited to its source file.*

| Attempt | What Broke | Measured Signal | What Changed |
| --- | --- | --- | --- |
| **Hitmarker Run 1** (`HITMARKER-RUN1-SUMMARY.md`) | Gemma 4 E4B did not separate tiny transient hitmarkers; learned class prior only. | Val accuracy `0.529` vs always-HIT `0.608` (`n=51`); mean `P(HIT)` `0.57`/`0.65`/`0.58`; AUROC `0.435` (`HITMARKER-RUN2-SUMMARY.md`). | Stopped before Stage 2; added vision-tower LoRA and `4x` image tokens in Run 2. |
| **Hitmarker Run 2** (`HITMARKER-RUN2-SUMMARY.md`) | Vision LoRA (`5,378,048` params) and `1,024` image tokens/row overfit train. | Val accuracy `0.392` vs `0.608`; AUROC `0.442`; val loss rose (`0.736` -> `0.773` -> `0.919`). | Stopped hitmarkers and pivoted task. |
| **Pivot to HUD Reader** (`RUN-HUD1-SUMMARY.md`, `EVAL-SUMMARY.md`) | Base E4B hallucinated on degraded scoreboard crops; `N27` was a `"can't read"` label Con read as `13`, so `N27` was dropped from training and unchecked `ABSTAIN` candidates were excluded (`T-0135`). | Base E4B read `37/37` clean cells (`13/13` unseen) but hallucinated `14/37` degraded (`24.3` raw reward; `EVAL-SUMMARY.md`). | Switched to fail-closed scoreboard number-cell crops: exact digits or `ABSTAIN`, calibrated on a separate split. |
| **HUD SFT Smoke Run** (`RUN-HUD1-SUMMARY.md`, `EVAL-SUMMARY.md`) | Attempt 1 failed in `80 s` on a wrong header mask assertion. | Fixed hook kept answer + `<turn\|>` only; step `52` (`409` rows) cut eval hallucinations `14` -> `4` raw (`0` at frozen `0.8`, reward `98.6`; `EVAL-SUMMARY.md`). | Pre-registered step `52` as Stage 1 base for SMPO; kept answer-only masking. |
| **SMPO Run B** (`RUN-HUD2-SUMMARY.md`) | Halo's default completion mask left template tokens unmasked, dominating the margin. | `rewards/accuracies 0.0` for all `128` steps; margins `-3.18` -> `-1.70`; calib hallucinations rose `2` -> `4`. | Disclosed Run B as a pipeline artifact; added `hooks/smpo_mask.py` (answer-only mask). |
| **SMPO Run C (official)** (`RUN-HUD2-SUMMARY.md`, `EVAL-SUMMARY.md`) | Changed only the mask (`509` pairs, `128` steps); no frozen cutoff left `2` mid-confidence (`0.59`) eval hallucinations. | `rewards/accuracies 0.89` -> `0.95`; eval raw hallucinations `14` -> `4` -> `2` (`37/37` clean, `89.2` reward, `0` invalid; `EVAL-SUMMARY.md`). | Kept official Run C with no post-hoc cutoff; opened hard-cell set next. |
| **Hard-Cell Opening** (`EVAL-HARD-SUMMARY.md`) | `58` real hard/impossible cells (`21` readable, `37` can't-read; truth is one reader's judgement). | `0` digits on all `37` can't-read cells (Base `1` invalid); on `21` readable cells, wrong digits were Base `4`, SFT `1`, SMPO C `0` (SMPO C abstained on `4`). Pooled utility: SMPO C `54`, SFT+0.8 `51`, SFT raw `45`, Base+0.8 `13`, Base raw `3`. | Closed hard set; `3`-point SMPO C vs SFT+0.8 gap (`54` vs `51`) is within noise. |

## Lessons for Vision Post-Training in Halo

1. **Audit completion loss masks on every stage:** Unmasked template tokens pinned SMPO Run B at `0.0` accuracy for `128` steps; answer-only masking lifted it to `0.89` -> `0.95` (`RUN-HUD2-SUMMARY.md`).
2. **Check trivial baselines before scaling vision tokens:** Raising image tokens `256` -> `1,024` in Hitmarker Run 2 dropped accuracy `0.529` -> `0.392` (below always-HIT `0.608`, AUROC `< 0.5`; `HITMARKER-RUN2-SUMMARY.md`).
3. **Train explicit abstention for asymmetric errors:** On `21` hard readable cells, wrong digits fell Base `4` -> SFT `1` -> SMPO C `0`, with `0` digits on all `37` can't-read cells (`EVAL-HARD-SUMMARY.md`).
4. **Freeze cutoffs before opening eval:** SFT+`0.8` led synthetic eval (`98.6` vs `89.2`; `EVAL-SUMMARY.md`) while SMPO C led hard cells (`54` vs `51`, within noise; `EVAL-HARD-SUMMARY.md`).
