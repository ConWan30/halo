"""SMPO answer-only loss mask (env HUD_SMPO_MASK=1). Halo tokenizes each SMPO completion as '<|turn>','model','\\n' + answer + '<turn|>','\\n','<eos>'.
The header and the trailing '\\n<eos>' are template tokens the SFT stage masked (never trained), and the rejected-side clipping makes them count
unevenly between chosen and rejected. This keeps only answer + '<turn|>' in the loss mask. Asserts the pattern per row."""
import os, re, json
OK = re.compile(r"(0|[1-9][0-9]{0,5}|ABSTAIN)<turn\|>"); _n = {"k": 0}
def install():
    if os.environ.get("HUD_SMPO_MASK") != "1": return
    import halo.data.collators.smpo as S
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(os.environ["HUD_TOK"]); orig = S.completion_labels
    def patched(ids, mask):
        labels = orig(ids, mask)
        for r in range(labels.shape[0]):
            pos = (labels[r] != -100).nonzero().flatten().tolist()
            if not pos: continue    # filler/empty rows left untouched
            toks = [tk.decode([int(ids[r, p])]) for p in pos]
            if toks[:3] != ["<|turn>", "model", "\n"] or "<turn|>" not in toks: raise ValueError(f"smpo_mask: unexpected completion tokens {toks!r}")
            end = toks.index("<turn|>")
            for i, p in enumerate(pos):
                if i < 3 or i > end: labels[r, p] = -100
            kept = "".join(toks[3:end + 1])
            if not OK.fullmatch(kept): raise ValueError(f"smpo_mask: kept {toks[3:end+1]!r}")
            if _n["k"] < 6:
                _n["k"] += 1; print("[smpo-mask] " + json.dumps({"before": toks, "kept": toks[3:end + 1]}), flush=True)
        return labels
    S.completion_labels = patched; print("[smpo-mask] installed", flush=True)
