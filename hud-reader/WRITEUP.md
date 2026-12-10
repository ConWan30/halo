# From Hitmarker Failure to a Fail-Closed HUD Reader: Post-Training Gemma 4 E4B with Halo

> **DRAFT — not posted.** Posting this writeup to a Hugging Face Space needs Con's explicit word. No frames or crops are embedded.

- **Track:** `ft-gemma` (White Circle Halo Competition)
- **Team lead:** `@ConWan30`
- **Base model:** `google/gemma-4-E4B-it` (Apache-2.0)
- **License:** Apache-2.0 (decided 2026-12-05)

## 1. Goal

Our goal is to post-train `google/gemma-4-E4B-it` with Halo so it gets measurably better at something useful in skill-proof / fair-proof gameplay records: reading game state reliably without confidently guessing when the visual evidence is unreadable.

## 2. First Attempt: Hitmarker Detection (Failed)

Our first target was hitmarker detection on gameplay clips. It failed (`HITMARKER-RUN1-SUMMARY.md`, `HITMARKER-RUN2-SUMMARY.md`). Measured validation accuracy:

| Run | Validation Accuracy |
| --- | --- |
| Trivial always-HIT baseline | **0.608** |
| Run 1 | **0.529** |
| Run 2 | **0.392** |

Both runs scored below the trivial always-HIT baseline. For the full failure-and-fix log, see `ideas/halo/writeup/FIELD-REPORT.md`.

## 3. Lesson Learned

Gemma 4 E4B struggled with tiny transient visuals. Worse, a model that cannot say "I don't know" will confidently guess—which is the wrong failure mode for fair-proof / skill-proof records, where a confident wrong read is worse than abstaining.

## 4. Pivot: Fail-Closed End-of-Match Scoreboard Number-Cell Reader

We pivoted to a task where visual ground truth is stable, legible, and checkable by a human: reading scrubbed Call of Duty end-of-match scoreboard number cells.

- **Output contract:** Either an exact digit string or `ABSTAIN`.
- **Fail-closed calibration:** `ABSTAIN` cutoffs were frozen on a separate calibration split (base `0.8`, SFT `0.8`, SMPO C `none`; `EVAL-SUMMARY.md`) and never changed after seeing eval or hard cells.

## 5. Method

- **Official two-stage post-training (Image SFT → SMPO Run C):**
  - **Stage 1 (Image SFT, `RUN-HUD1-SUMMARY.md`):** `52` steps (`2` epochs, batch `8x2`, LR `1e-4`, LoRA `r16` incl. vision, `max_length 512`, answer + `<turn|>` loss mask) on `409` train rows (`176` hand + `40` mined + `174` synthetic `ABSTAIN` + `19` real `ABSTAIN`).
  - **Stage 2 (Official SMPO Run C, `RUN-HUD2-SUMMARY.md`):** `128` steps (`2` epochs, batch `4x2`, LR `5e-6`, `beta 1`, `margin 0.2->0.4`, `chosen_sft_ratio 0.75`, `max_prompt_length 384`, no reference model) with an **answer-only loss mask** matching the SFT stage, trained on `509` train pairs (`P1 216`, `P2 216`, `P2real 19`, `P3 58`).
  - **Disclosed pipeline artifact (SMPO Run B):** An earlier SMPO run B using Halo's default completion loss mask had `rewards/accuracies 0.0` for all `128` steps because template tokens dominated the margin (`RUN-HUD2-SUMMARY.md`). Run C changed only the loss mask.
- **Why SMPO and not GRPO:** Halo GRPO is text-only, so image post-training uses SMPO.
- **Data & integrity gates:** Scrubbed number-cell crops only (no full frames, no names or gamertags, no controller files); held-out and excluded sessions untouched; session-disjoint splits with a leakage check (`PASS`); human blind spot-check of labels.

## 6. Results

### 6a. One-Time Eval (`EVAL-SUMMARY.md`, closed)

Frozen protocol `eval-protocol-v1.json` (sha256 `37fa3aca624609e07bf77adce03b79b1d131d9e6fa062fcc3ead53881fb641fb`), 1x H100 on Modal, `170.4 s`, degradation seeds `202612041912`, `202612061229`, `202612061230` (three passes; identical result on all three; only `15` of `37` degraded cells carry seed-dependent noise), `n=37` readable + `n=37` synthetic degraded (`74/74` format compliance, `0` invalid). Raw greedy, then after frozen calibration-only cutoffs (base `0.8`, SFT `0.8`, SMPO C `none`):

| Model | Readable exact (raw / thr) | Unseen-value exact (raw) | Degraded `ABSTAIN` (raw / thr) | Hallucinated wrong guesses (raw / thr) | Pooled mean reward (raw / thr) | Real-unreadable `ABSTAIN` (this board) | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base (`google/gemma-4-E4B-it`) | `37/37` / `36/37` | `13/13` | `23/37` / `24/37` | `14` / `13` | `24.3` / `28.4` | `UNMEASURED` (`0` cells) | `UNMEASURED` |
| SFT (step `52`) | `37/37` / `36/37` | `13/13` | `33/37` / `37/37` | `4` / `0` | `78.4` / `98.6` | `UNMEASURED` (`0` cells) | `UNMEASURED` |
| SMPO C (step `128`, official) | `37/37` / `37/37` | `13/13` | `35/37` / `35/37` | `2` / `2` | `89.2` / `89.2` | `UNMEASURED` (`0` cells) | `UNMEASURED` |

All three models read every real eval cell exactly (`37/37`, including `13/13` unseen values), so the gain is fail-closed behavior. On synthetic degradations (`n=37`), raw wrong guesses fell from base `14` to SFT `4` to SMPO C `2`. SFT+0.8 had the best pooled mean reward (`98.6`) vs SMPO C (`89.2`, no frozen cutoff); no cutoff was added after seeing eval.

### 6b. Separate Hard/Impossible Opening (`EVAL-HARD-SUMMARY.md`, closed)

Frozen protocol `hard-protocol-v1.json` (sha256 `8cd596c2d2a8dc88b5f98e57d6b4f5103a0ede2fc0634a905fab728738042873`), 1x H100 on Modal, `112.7 s`, `n=58` cells (`21` readable, `37` can't-read). Frozen cutoffs unchanged (base `0.8`, SFT `0.8`, SMPO C `none`):

- No model put a digit on any of the `37` can't-read cells (base had `1` invalid non-answer on impossible cell `H26`).
- On the `21` readable cells, wrong digits were base `4`, SFT `1`, and SMPO C `0` (SMPO C abstained on `4`).
- Pooled utility (`+1`/`0`/`-10`): **SMPO C `54`**, **SFT+0.8 `51`**, **SFT raw `45`**, **base+0.8 `13`**, **base raw `3`** (`SMPO C at 0.8` = `49`, info-only, never a new cutoff). See `ideas/halo/analysis/ANALYSIS.md` for risk-coverage curves and full tables.

## 7. How to Reproduce

Final training and evaluation commands, Hugging Face checkpoint URL, and dataset URL are `UNKNOWN (not uploaded)` until Con approves public release. Both eval receipts can be verified offline with `ideas/halo/receipt/verify_receipt.py` or `ideas/halo/space/verify.html`.

## 8. Platforms Used

- **Modal:** One H100 GPU for Halo 1.3.0 image SFT, SMPO, one-time eval, and hard-cell opening; HUD total about `$2.89` of the `$25` Modal credit cap (`ESTIMATED` from Modal billing; `EVAL-HARD-SUMMARY.md`).

## 9. Third-Party Materials

- [White Circle Halo](https://github.com/whitecircle/halo)
- [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Apache-2.0)

## 10. Limits and Next Steps

- **One-time eval:** Degraded eval crops use the same synthetic recipe as training, three degradation seeds (`202612041912`, `202612061229`, `202612061230`; identical result on all three, but only `15` of the `37` degraded cells carry seed-dependent noise), `n=37`, so a 2-cell gap (`4` vs `2`) is within noise (`EVAL-SUMMARY.md`); real-unreadable `ABSTAIN` on that board is `UNMEASURED` (`0` real unreadable cells).
- **Hard-cell opening:** Truth is one reader's judgement (no second adjudication), and the 3-point SMPO C vs SFT+0.8 gap (`54` vs `51`) is within noise (`EVAL-HARD-SUMMARY.md`).
- **ECE & scope:** ECE is `UNMEASURED`. Scope is limited strictly to end-of-match scoreboard digits (no ammo counters, no `VICTORY`/`DEFEAT` banners). Task-level scoreboard number-cell reader only; does not claim who held the controller.
- **Next steps:** Push the final code to the public fork's `work` branch with `final_review: true` well before the competition cutoff, Dec 13, 2026, 11:59 PM PT (Dec 14, 7:59 AM UTC).
