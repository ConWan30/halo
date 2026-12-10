# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it` (the same value as `extra.model`)
- Category (optimization tracks): n/a (`ft-gemma` post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: `modal`
- Team lead: `@ConWan30`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `google/gemma-4-E4B-it` (Apache-2.0) with Halo 1.3.0 on 1x H100 on Modal as a fail-closed Call of Duty end-of-match scoreboard number-cell reader (exact digit string or `ABSTAIN`; `ABSTAIN` cutoffs frozen on a separate calibration split, never on eval). Because Halo GRPO is text-only, our official method is image SFT (step 52) followed by LoRA SMPO run C (step 128, answer-only loss mask matching the SFT stage, no reference model, `chosen_sft_ratio` 0.75, `max_prompt_length` 384). An earlier SMPO run B (Halo default completion mask) was a pipeline artifact dominated by template-token margin (`rewards/accuracies` 0.0 for all 128 steps); run C changed only the mask.

## Result

- One-time eval, raw greedy with no cutoff, pooled mean reward (`points`): baseline `24.3` (base E4B), value `89.2` (SMPO C), repeats `3` (degradation seeds `202612041912`, `202612061229`, `202612061230`; SMPO C `89.2`, `89.2`, `89.2`, mean `89.2`, spread `0.0`; base `24.3` each time), 1x H100, `n=37` readable + `n=37` synthetic degraded. The manifest `seed` field holds the first run's seed; the other two are in `conditions`. Details: `hud-reader/eval-repeats/EVAL-REPEATS-SUMMARY.md`.
- Readable exact raw: `37` vs `37`. Frozen-thr (base `0.8`, SMPO C none): `36` vs `37`. Unseen-value exact raw (`n=13`): `13` vs `13`. Degraded `ABSTAIN` raw: `23` vs `35`; frozen-thr: `24` vs `35`. Hallucinated wrong guesses raw (lower is better): `14` vs `2`; frozen-thr: `13` vs `2`. Pooled mean reward frozen-thr: `28.4` vs `89.2` (SFT+0.8 was `98.6`, best on this board).
- Hard-cell pooled utility raw (`n=58`): `3` vs `54`. Frozen-thr: `13` vs `54` (SFT+0.8 was `51`; the 3-point gap is within noise).
- Why SMPO C mattered on the hard cells: it made 0 wrong reads without a cutoff, and it kept reads that the frozen SFT cutoff threw away. On H01 (`3075`) and H23 (`0`), SFT read the right digits but below `0.8` confidence (`0.754`, `0.752`), so SFT+0.8 abstained, while SMPO C read both. On H10 (`109`), where base read `1890` and raw SFT read `1090`, SMPO C abstained. SMPO C still abstained on 4 readable cells, and its 3-point lead over SFT+0.8 is within noise.

## How to reproduce

```bash
bash hud-reader/eval/run_eval.sh
```

Same command for `run.command` and `finetune.eval_command`. On the public Halo 1.3.0 image it pulls the public dataset, `google/gemma-4-E4B-it` and both adapters from Hugging Face without a token, rebuilds the degraded eval cells for seeds `202612041912`, `202612061229` and `202612061230`, merges `sft-stage1`, applies `smpo-stage2`, and prints pooled raw reward for base and trained. Outputs go to `~/halo-hud-eval-out`. One test run (1x H100, `4.2` minutes including downloads) printed base `24.3` and trained `89.2` for all three seeds. Training (`finetune.command`) is the two Modal launch scripts `hud-reader/hud1_modal.py` and `hud-reader/hud2_modal.py` (stages a then c, seed `20261204`); they need a Modal token, so they cannot be rerun as is without one.

1x H100 (`run.gpus: 1`, `run.hardware: H100`, `run.minutes: 4.2`). Recipe: `hud-reader/configs/smpo-hud.yaml`. Checkpoint: https://huggingface.co/ConWan30/halo-hud-digit-reader-gemma4-e4b-lora. Writeup (Hugging Face Space): https://huggingface.co/spaces/ConWan30/halo-hud-reader (updated 2026-12-09: adds "Platforms used" with the Modal spend from billing, the links to the model, dataset, public fork and X post, the reproduce command and the 3-seed results, and the Dec 13 PT cutoff). Dataset and eval data (split `eval`): https://huggingface.co/datasets/ConWan30/halo-hud-digit-cells (303 scrubbed real cells; synthetic rows regenerate from `hud-reader/` code plus a seed; the 58 hard cells are not published). X post: https://x.com/conwanzo/status/2130860907618320847. Cutoff: Dec 13, 2026, 11:59 PM PT (Dec 14, 7:59 AM UTC).

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://huggingface.co/google/gemma-4-E4B-it`

## Limits

One-time eval degradations are synthetic in-distribution (three degradation seeds `202612041912`, `202612061229`, `202612061230`, `n=37`, 2-cell gap within noise; identical result on all three, and only 15 of the 37 degraded cells carry seed-dependent noise) with `0` real unreadable cells (real-unreadable `ABSTAIN` UNMEASURED on that board). Separate hard-cell opening (`n=58`: `21` readable, `37` can't-read) relies on one reader's judgement and the 3-point SMPO C vs SFT+0.8 gap (`54` vs `51`) is within noise. ECE is UNMEASURED. Task-level scoreboard number-cell reader only; does not claim who held the controller.

## Acknowledgment

- Rules read and accepted by: `@ConWan30`, `2026-12-06`
