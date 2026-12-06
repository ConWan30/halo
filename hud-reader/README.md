# HUD number-cell reader (Halo Competition `ft-gemma`)

Separable training, hooks, configs and eval helpers for the White Circle Halo Competition entry.
This folder is licensed under Apache-2.0. It is not a modification of Halo itself (Halo modifications stay under the Halo License).

This repository does not contain crops, frames, checkpoints or secrets. Training images stay out of git.

## Layout

- `configs/sft-hud.yaml` — Stage 1 image SFT recipe (step 52)
- `configs/smpo-hud.yaml` — Official Stage 2 SMPO run C recipe (step 128)
- `hooks/` — answer-only loss masks, pair building, merge and eval hooks
- `hud1_modal.py`, `hud2_modal.py` — Modal launchers used to train on 1x H100
- `hud_eval_once.py`, `hud_eval_hard.py` — closed one-time eval and hard-cell opening (do not rerun)
- `build_sft_v3.py`, `build_fresh_v3.py`, `synth_abstain.py`, `make_split_v3.py`, `leakage_check.py` — dataset-building and split hygiene
- `manifests/eval-protocol-v1.json` — frozen one-time eval protocol (sha256 `37fa3aca…b641fb`)
- `WRITEUP.md`, `FIELD-REPORT.md` — writeup drafts (the public Space is not posted yet)

## How to load the published adapters

The public model is https://huggingface.co/ConWan30/halo-hud-digit-reader-gemma4-e4b-lora

1. Load `google/gemma-4-E4B-it`.
2. Apply and merge the `sft-stage1/` adapter.
3. Apply the `smpo-stage2/` adapter on top of that merged model.

Do not apply `smpo-stage2` directly to the unmerged base.

## Local data

Scripts that once used box-absolute paths now default to `./local-data/`. Put crops there yourself; they are not in this repo.
