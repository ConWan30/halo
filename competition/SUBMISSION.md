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

## How to reproduce

```bash
# run.command is empty. No single command yet that reruns this result on the public Halo image.
```

1x H100 (`run.gpus: 1`, `run.hardware: H100`). `run.minutes` is not measured. Recipe: `hud-reader/configs/smpo-hud.yaml`. Checkpoint: https://huggingface.co/ConWan30/halo-hud-digit-reader-gemma4-e4b-lora. Writeup (Hugging Face Space): https://huggingface.co/spaces/ConWan30/halo-hud-reader. Dataset, eval data and X post are still empty in the manifest.

## What it builds on

- `https://github.com/whitecircle/halo`
- `https://huggingface.co/google/gemma-4-E4B-it`

## Limits

One-time eval degradations are synthetic in-distribution (three degradation seeds `202612041912`, `202612061229`, `202612061230`, `n=37`, 2-cell gap within noise; identical result on all three, and only 15 of the 37 degraded cells carry seed-dependent noise) with `0` real unreadable cells (real-unreadable `ABSTAIN` UNMEASURED on that board). Separate hard-cell opening (`n=58`: `21` readable, `37` can't-read) relies on one reader's judgement and the 3-point SMPO C vs SFT+0.8 gap (`54` vs `51`) is within noise. ECE is UNMEASURED. Task-level scoreboard number-cell reader only; does not claim who held the controller.

## Acknowledgment

- Rules read and accepted by: `@ConWan30`, `2026-12-06`
