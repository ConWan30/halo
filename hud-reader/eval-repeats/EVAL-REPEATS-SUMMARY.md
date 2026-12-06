# Eval repeats (2 extra passes): frozen protocol v1, new degradation seeds only

Ordered by Con on 2026-12-06 12:29 PM CT ("Complete the two Evals"), to meet the competition's `result.repeats >= 3`. No training, no tuning.

- **Protocol:** `eval-protocol-v1.json`, sha256 `37fa3aca624609e07bf77adce03b79b1d131d9e6fa062fcc3ead53881fb641fb` (file unchanged; hash checked before launch).
- **Models, scored checkpoints:** base `google/gemma-4-E4B-it`; SFT step 52; SMPO C step 128 on the SFT stage-1 merge (the same adapters that produced `89.2`).
- **Decoding / prompts / thresholds / eval cells:** unchanged (greedy, `max_new_tokens 12`, frozen cutoffs base 0.8, SFT 0.8, SMPO C none). The 37 real readable cells are identical in every repeat.
- **What the seed changes:** only the noise in the synthetic degradations. Rebuild script `build_eval_repeat.py` first reproduced the original `eval_abstain.jsonl` byte for byte from seed `202612041912`, then built two new sets (seeds `202612061229` and `202612061230`; none dropped by the gate; same kind counts 8/8/7/7/7; same tau).
- **Only 15 of the 37 degraded cells carry seed-dependent noise** (washout 8, transition_fade 7). The other 22 (blur, occlude_first_digit, partial_crop) are deterministic and identical in every repeat. So these are repeats with fresh noise on 15 cells, not independent draws.
- **Run:** one Modal job, 1x H100, `ap-manoS9mSxKsLDQJ8WzTwBD`, 231.3 s for all 6 passes (per model pass 33-42 s). Original outputs on the volume were not touched; new outputs are under `runs/hud-eval-repeats/<seed>/`.

## Results (raw greedy, pooled over 37 readable + 37 degraded)

| Model | seed 202612041912 (original) | seed 202612061229 | seed 202612061230 | mean | spread |
| --- | --- | --- | --- | --- | --- |
| Base | 24.3 | 24.3 | 24.3 | 24.3 | 0.0 |
| SFT step 52 | 78.4 | 78.4 | 78.4 | 78.4 | 0.0 |
| SMPO C step 128 | 89.2 | 89.2 | 89.2 | 89.2 | 0.0 |

After the frozen cutoffs (base 0.8, SFT 0.8, SMPO C none): base 28.4 / 28.4 / 28.4, SFT 98.6 / 98.6 / 98.6, SMPO C 89.2 / 89.2 / 89.2.

Per repeat, identical for all three seeds: readable exact 37/37 (13/13 unseen) for every model; degraded `ABSTAIN` raw base 23/37, SFT 33/37, SMPO C 35/37; hallucinated wrong guesses raw 14 / 4 / 2; invalid 0.

On washout and transition_fade cells the answer confidences changed with the new noise in every repeat, but no model's decision changed on any cell. The three results are identical because the decisions did not move, so the repeats give no variance estimate beyond this.

Two path redactions were made for publication: the box-absolute fixture path became `./local-data/rowdigits/` and the Modal container `cwd` became `.`; the Modal script reads its hooks folder from `HUD_PIVOT`.
