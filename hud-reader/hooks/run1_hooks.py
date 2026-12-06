"""Smoke-only runtime hooks (loaded via PYTHONPATH; no Halo image file is modified).

1. Audio-tower attention: Gemma 4 E4B has an audio tower whose class Gemma4AudioModel has
   _supports_sdpa = False. When the run pins sdpa (or Halo swaps it to sdpa_flex_sliding), the audio
   config inherits it and transformers raises at model init. This hook sets the audio sub-config's
   attention to "eager" when the audio tower is built, after from_pretrained has applied the run's
   attention. Text and vision keep the run's SDPA choice. Set SMOKE_AUDIO_ATTN=off to disable.
2. Locked image budget: BURST-SPEC (LOCKED) uses max_soft_tokens 70 (64 soft tokens per 144 px frame,
   processor resizes to 384x384). The E4B processor default is 280. Set SMOKE_SOFT_TOKENS=70.
3. Image accounting: wraps halo.data.vlm_render.run_vlm_processor (and the names collators bound at
   import) to log, for one row per call for the first few calls: images passed in, pixel_values
   shape, soft tokens per image, image-placeholder tokens in input_ids, sequence length.
"""
import json
import os
import sys

_LOG = os.environ.get("SMOKE_HOOK_LOG", "/tmp/smoke_hooks.jsonl")
_MAX_LOGGED_CALLS = 3
_state = {"calls": 0}


def _log(rec):
    rec["pid"] = os.getpid()
    try:
        with open(_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass
    print("[smoke-hook] " + json.dumps(rec), flush=True)


def _patch_audio_attn():
    want = os.environ.get("SMOKE_AUDIO_ATTN", "eager")
    if want == "off":
        return
    try:
        from transformers.models.gemma4 import modeling_gemma4 as m
    except Exception as e:  # pragma: no cover
        _log({"hook": "audio_attn", "status": "import_failed", "error": repr(e)})
        return
    cls = m.Gemma4AudioModel
    orig = cls.__init__

    def __init__(self, config, *a, **kw):
        before = getattr(config, "_attn_implementation", None)
        if isinstance(before, str) and ("sdpa" in before or before.startswith("flash")):
            config._attn_implementation_internal = want
        orig(self, config, *a, **kw)
        _log({"hook": "audio_attn", "audio_attn_before": before,
              "audio_attn_after": getattr(config, "_attn_implementation", None)})

    cls.__init__ = __init__


def _set_soft_tokens(processor):
    want = os.environ.get("SMOKE_SOFT_TOKENS", "")
    if not want:
        return None
    ip = getattr(processor, "image_processor", None)
    if ip is None or not hasattr(ip, "max_soft_tokens"):
        return None
    before = ip.max_soft_tokens
    ip.max_soft_tokens = int(want)
    return {"before": before, "after": ip.max_soft_tokens}


def _shape(x):
    try:
        return list(x.shape)
    except Exception:
        return None


def _describe(processor, texts, row_images, out):
    tok = getattr(processor, "tokenizer", processor)
    ids = out.get("input_ids")
    img_id = getattr(processor, "image_token_id", None) or getattr(tok, "image_token_id", None)
    rows = []
    n = min(len(texts), 1) if texts is not None else 0
    for i in range(n):
        row = {
            "images_passed_for_row": len(row_images[i]) if row_images and row_images[i] is not None else 0,
        }
        if ids is not None:
            r = ids[i]
            row["seq_len"] = int(r.shape[-1])
            if img_id is not None:
                row["image_placeholder_tokens_in_input_ids"] = int((r == img_id).sum())
        rows.append(row)
    info = {"rows": rows}
    for k in ("pixel_values", "image_position_ids", "num_soft_tokens_per_image"):
        if k in out:
            v = out[k]
            if k == "num_soft_tokens_per_image":
                try:
                    info[k] = v.tolist() if hasattr(v, "tolist") else list(v)
                except Exception:
                    info[k] = str(v)
            else:
                info[k + "_shape"] = _shape(v)
    ip = getattr(processor, "image_processor", None)
    if ip is not None and hasattr(ip, "max_soft_tokens"):
        info["image_processor_max_soft_tokens"] = ip.max_soft_tokens
    return info


def _patch_vlm_processor():
    try:
        import halo.data.vlm_render as vr
    except Exception as e:  # pragma: no cover
        _log({"hook": "vlm_processor", "status": "import_failed", "error": repr(e)})
        return
    orig = vr.run_vlm_processor
    soft_done = {"v": False}

    def wrapped(processor, texts, row_images, **overrides):
        if not soft_done["v"]:
            ch = _set_soft_tokens(processor)
            soft_done["v"] = True
            if ch:
                _log({"hook": "soft_tokens", **ch})
        out = orig(processor, texts, row_images, **overrides)
        _state["calls"] += 1
        if _state["calls"] <= _MAX_LOGGED_CALLS:
            try:
                _log({"hook": "vlm_processor", "call": _state["calls"],
                      "images_per_row_in_batch": [len(r) if r is not None else 0 for r in (row_images or [])],
                      **_describe(processor, texts, row_images, out)})
            except Exception as e:
                _log({"hook": "vlm_processor", "call": _state["calls"], "describe_error": repr(e)})
        return out

    vr.run_vlm_processor = wrapped
    # Collators that did `from halo.data.vlm_render import run_vlm_processor` hold their own reference.
    for name, mod in list(sys.modules.items()):
        if name.startswith("halo.") and getattr(mod, "run_vlm_processor", None) is orig:
            mod.run_vlm_processor = wrapped


_patch_audio_attn()
_patch_vlm_processor()
_log({"hook": "installed", "audio_attn": os.environ.get("SMOKE_AUDIO_ATTN", "eager"),
      "soft_tokens": os.environ.get("SMOKE_SOFT_TOKENS", "")})


# ---- run1 addition: answer-only loss mask (env RUN1_ANSWER_ONLY=1) ----
# Halo's train_on_completions_only trains every token after "<|turn>model\n": the label word plus the
# turn closer "<turn|>" and "\n". Con's rule for run1: loss on the answer only. This keeps, per row, only the
# first unmasked label position (the one-word label; HIT and MISS are single tokens in the Gemma 4 vocab) and
# masks the rest. It asserts that position holds an allowed answer token.
_ANSWER_IDS = {173263: "HIT", 103235: "MISS"}
_ans_state = {"logged": 0}


def _patch_answer_only():
    if os.environ.get("RUN1_ANSWER_ONLY") != "1":
        return
    try:
        from halo.data.collators import vlm as V
    except Exception as e:  # pragma: no cover
        _log({"hook": "answer_only", "status": "import_failed", "error": repr(e)})
        return
    orig = V.VLMDataCollator._build_labels

    def _build_labels(self, input_ids, attention_mask):
        labels = orig(self, input_ids, attention_mask)
        tok = self.tokenizer
        for r in range(labels.shape[0]):
            pos = (labels[r] != -100).nonzero().flatten().tolist()
            before = [tok.decode([int(input_ids[r, p])]) for p in pos]
            if not pos:
                raise ValueError("answer_only: row has no trainable token")
            ans = [p for p in pos if int(input_ids[r, p]) in _ANSWER_IDS]
            if len(ans) != 1:
                _log({"hook": "answer_only", "error": "expected exactly one label-word token among trained tokens",
                      "trained_before": before})
                raise ValueError(f"answer_only: trained tokens {before!r} hold {len(ans)} label words, expected 1")
            keep = ans[0]
            tid = int(input_ids[r, keep])
            for p in pos:
                if p != keep:
                    labels[r, p] = -100
            if _ans_state["logged"] < 4:
                _ans_state["logged"] += 1
                _log({"hook": "answer_only", "trained_before": before,
                      "trained_after": [tok.decode([tid])]})
        return labels

    V.VLMDataCollator._build_labels = _build_labels
    _log({"hook": "answer_only", "status": "installed"})


_patch_answer_only()
