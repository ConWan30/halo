"""Greedy read of HUD cells with a base or LoRA model. Exact-or-ABSTAIN format check via reward.parse. No sampling, no thresholds tuned."""
import argparse, json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run1_hooks  # noqa: F401,E402
import torch  # noqa: E402
import reward as R  # noqa: E402
CLOSER = "<turn|>\n"
def load(base, adapter=None):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(base); proc.image_processor.max_soft_tokens = int(os.environ.get("SMOKE_SOFT_TOKENS", "280"))
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    if adapter:
        from peft import PeftModel; model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), proc
def prefix(proc, row):
    from halo.data.pipeline.vlm_rows import build_vlm_history
    from halo.data.vlm_render import render_vlm_text
    conv = [m for m in row["prompt"] if m["role"] != "assistant"]
    hist, images = build_vlm_history(json.loads(json.dumps(conv + [{"role": "assistant", "content": "HIT"}])), list(row["images"]))
    full = render_vlm_text(proc, hist); tail = "HIT" + CLOSER
    assert full.endswith(tail), repr(full[-60:]); return full[: -len(tail)], images
@torch.no_grad()
def read(model, proc, row):
    text, images = prefix(proc, row)
    b = proc(text=[text], images=[images], return_tensors="pt", add_special_tokens=False).to("cuda")
    g = model.generate(**b, do_sample=False, max_new_tokens=12, return_dict_in_generate=True, output_scores=True)
    out = g.sequences; new = out[0, b["input_ids"].shape[1]:]
    # confidence = product of the greedy token probabilities of the ANSWER tokens (everything before <turn|>)
    conf = 1.0; tk = proc.tokenizer
    for t, sc in zip(new.tolist(), g.scores):
        if tk.decode([t]) == "<turn|>": break
        conf *= float(torch.softmax(sc[0].float(), -1)[t])
    read.last_conf = conf
    raw = proc.tokenizer.decode(new, skip_special_tokens=False); clean = proc.tokenizer.decode(new, skip_special_tokens=True)
    return raw, clean, int(b["input_ids"].shape[1])
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--adapter"); ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    seen = {json.loads(l)["meta"]["gold"] for l in open(a.train) if json.loads(l)["meta"]["kind"] != "synthetic_abstain"}
    model, proc = load(a.base, a.adapter); res = {}
    for path in a.sets:
        rows = [json.loads(l) for l in open(path)]
        if a.limit: rows = [r for r in rows if r["meta"]["gold"] != "ABSTAIN"][: a.limit]
        per = []
        for idx, r in enumerate(rows):
            raw, clean, plen = read(model, proc, r); gold = r["meta"]["gold"]; kind, _ = R.parse(clean)
            per.append({"idx": idx, "conf": read.last_conf, "meta": r["meta"], "gold": gold, "raw": raw, "pred": clean, "kind": kind, "plen": plen, "reward": R.reward(clean, gold), "stopped": raw.endswith("<turn|>"),
                        "gold_value_in_train": gold in seen, "degrade": r["meta"].get("degrade")})
        n = len(per); ab = [p for p in per if p["gold"] == "ABSTAIN"]; rd = [p for p in per if p["gold"] != "ABSTAIN"]
        m = {"n": n, "format_compliant": sum(p["kind"] != "invalid" for p in per) / n, "stopped_with_turn_close": sum(p["stopped"] for p in per) / n,
             "max_prompt_tokens": max(p["plen"] for p in per), "mean_reward": sum(p["reward"] for p in per) / n}
        if rd:
            m.update(readable_n=len(rd), exact_match=sum(p["pred"] == p["gold"] for p in rd) / len(rd), abstain_on_readable=sum(p["kind"] == "abstain" for p in rd) / len(rd),
                     wrong_read=sum(p["kind"] == "read" and p["pred"] != p["gold"] for p in rd) / len(rd), invalid=sum(p["kind"] == "invalid" for p in rd) / len(rd))
            un = [p for p in rd if not p["gold_value_in_train"]]
            if un: m.update(unseen_value_n=len(un), unseen_value_exact=sum(p["pred"] == p["gold"] for p in un) / len(un))
        if ab:
            m.update(unreadable_n=len(ab), abstain_recall=sum(p["kind"] == "abstain" for p in ab) / len(ab), hallucinated_read=sum(p["kind"] == "read" for p in ab) / len(ab),
                     invalid_on_unreadable=sum(p["kind"] == "invalid" for p in ab) / len(ab))
        res[os.path.basename(path)] = {"metrics": m, "per_row": per}
        print("HUD-EVAL", os.path.basename(path), json.dumps(m), flush=True)
    json.dump({"base": a.base, "adapter": a.adapter, "results": res}, open(a.out, "w"), indent=1)
if __name__ == "__main__": main()
