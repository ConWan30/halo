"""HUD label-only loss mask. Halo's train_on_completions_only trains every token after '<|turn>model\\n':
the answer tokens, the turn closer '<turn|>', and a trailing '\\n'. This keeps the answer tokens + '<turn|>' (so generation stops)
and masks everything else (the header is already masked; the trailing newline is masked here). Asserts per row that the kept
tokens decode to exactly <digits|ABSTAIN> + '<turn|>'. Enabled by env HUD_MASK=1."""
import os, re, json
_LOG = os.environ.get("SMOKE_HOOK_LOG", "/tmp/hud_hooks.jsonl"); _st = {"n": 0}
OK = re.compile(r"(0|[1-9][0-9]{0,5}|ABSTAIN)<turn\|>")
def _log(rec):
    print("[hud-mask] " + json.dumps(rec), flush=True)
    try: open(_LOG, "a").write(json.dumps(rec) + "\n")
    except Exception: pass
def install():
    if os.environ.get("HUD_MASK") != "1": return
    from halo.data.collators import vlm as V
    orig = V.VLMDataCollator._build_labels
    def _build_labels(self, input_ids, attention_mask):
        labels = orig(self, input_ids, attention_mask); tok = self.tokenizer
        for r in range(labels.shape[0]):
            pos = (labels[r] != -100).nonzero().flatten().tolist()
            if not pos: raise ValueError("hud_mask: row has no trainable token")
            toks = [tok.decode([int(input_ids[r, p])]) for p in pos]
            end = next((i for i, t in enumerate(toks) if t == "<turn|>"), None)
            if end is None: raise ValueError(f"hud_mask: no <turn|> in trained tokens {toks!r}")
            # Halo trains the header too: ['<|turn>','model','\\n'] + answer + '<turn|>' (+ '\\n'). Mask header and trailing newline.
            hdr = ["<|turn>", "model", "\n"]
            start = 3 if toks[:3] == hdr else None
            if start is None: raise ValueError(f"hud_mask: unexpected header in trained tokens {toks!r}")
            for i, p in enumerate(pos):
                if i < start or i > end: labels[r, p] = -100
            kept = "".join(toks[start: end + 1])
            if not OK.fullmatch(kept): raise ValueError(f"hud_mask: kept tokens {toks[start:end+1]!r} are not <answer><turn|>")
            if _st["n"] < 6:
                _st["n"] += 1; _log({"hook": "hud_mask", "trained_before": toks, "trained_after": toks[start: end + 1], "n_kept": end + 1 - start})
        return labels
    V.VLMDataCollator._build_labels = _build_labels
    _log({"hook": "hud_mask", "status": "installed"})
