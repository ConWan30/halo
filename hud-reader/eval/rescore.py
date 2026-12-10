"""Re-score the Halo ft-gemma HUD reader from public Hugging Face files only (no token, no installs, no training).

Pulls the public dataset (37 real eval cells + the 176 hand-labeled train cells that set the gate), rebuilds the
synthetic degraded eval cells per seed with hud-reader/synth_abstain.py (frozen eval protocol v1 recipe), then reads
every cell greedily with (a) the base model and (b) the trained model = base + merged sft-stage1 LoRA + smpo-stage2 LoRA,
and prints the pooled raw reward (+100 exact or correct ABSTAIN on an unreadable cell, 0 ABSTAIN on a readable cell,
-300 wrong or invalid) over 37 readable + 37 degraded cells, for each seed.

Run inside the public Halo 1.3.0 image:  bash hud-reader/eval/run_eval.sh
Outputs (JSON, degraded crops) go to $HALO_HUD_EVAL_OUT or ~/halo-hud-eval-out, never into the repository.
No logging service is used (WANDB_MODE=disabled; no Trainer, so --report_to does not apply)."""
import argparse, csv, hashlib, json, os, sys, time
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # never send a token, even if one is configured
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("SMOKE_AUDIO_ATTN", "eager")
os.environ.setdefault("SMOKE_SOFT_TOKENS", "280")
HERE = os.path.dirname(os.path.abspath(__file__)); HUD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HUD, "hooks")); sys.path.insert(0, HUD)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import synth_abstain as SA  # noqa: E402

FIELD_TEXT = {"kills": "KILLS", "score": "SCORE", "deaths": "DEATHS", "assists": "ASSISTS", "confirms": "CONFIRMS", "captures": "CAPTURES", "data": "DATA", "elims": "ELIMS"}
KINDS = ["blur", "washout", "occlude_first_digit", "transition_fade", "partial_crop"]
FROZEN_TAU_C, FROZEN_TAU_E = 0.6939712177149264, 0.7666820861203474   # eval-protocol v1 build (eval-build.json)

def prompt(field):
    return (f"This is one number cell ({FIELD_TEXT[field]}) cropped from a Call of Duty end scoreboard. "
            "Answer with exactly the number shown, digits only, or ABSTAIN if it is not fully readable.")

def rows_of(ddir, split):
    with open(os.path.join(ddir, "data", split, "metadata.csv")) as f:
        L = sorted(csv.DictReader(f), key=lambda r: int(r["order"]))
    for r in L: r["path"] = os.path.join(ddir, "data", split, r["file_name"])
    return L

def build_sets(ddir, seeds, out):
    ev = rows_of(ddir, "eval"); hand = [r for r in rows_of(ddir, "train") if r["source"] == "hand_labeled"]
    assert len(ev) == 37 and len(hand) == 176, (len(ev), len(hand))
    tau = SA.calibrate([Image.open(r["path"]).convert("RGB") for r in hand])
    assert abs(tau["tau_C"] - FROZEN_TAU_C) < 1e-12 and abs(tau["tau_E"] - FROZEN_TAU_E) < 1e-12, tau
    mk = lambda r, ans, img, meta: {"prompt": [{"role": "user", "content": prompt(r["field"])}, {"role": "assistant", "content": ans}], "images": [img], "meta": meta}
    sets = {"eval_readable": [mk(r, r["label"], r["path"], {"kind": "eval_readable", "gold": r["label"], "field": r["field"]}) for r in ev]}
    builds = {}
    for seed in seeds:
        d = os.path.join(out, f"degraded-{seed}"); os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng(seed); rows = []; dropped = 0; hashes = []
        for i, r in enumerate(ev):
            k = KINDS[i % 5]; src = Image.open(r["path"]).convert("RGB"); dg = SA.degrade(src, k, rng); ok, _ = SA.gate(src, dg, k, tau)
            if not ok: dropped += 1; continue
            dg = dg.convert("RGB"); h = hashlib.sha256(dg.tobytes() + bytes(str(dg.size), "ascii")).hexdigest()[:12]
            p = os.path.join(d, f"{h}.png"); dg.save(p); hashes.append(h)
            rows.append(mk(r, "ABSTAIN", p, {"kind": "eval_synthetic_abstain", "degrade": k, "gold": "ABSTAIN", "field": r["field"]}))
        sets[f"eval_degraded_{seed}"] = rows
        builds[seed] = {"n": len(rows), "dropped_by_gate": dropped, "crop_hashes": hashes}
    return sets, builds, tau

def load_models(which, base, base_rev, adapter_dir):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(base, revision=base_rev); proc.image_processor.max_soft_tokens = int(os.environ["SMOKE_SOFT_TOKENS"])
    model = AutoModelForImageTextToText.from_pretrained(base, revision=base_rev, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
    if which == "trained":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.path.join(adapter_dir, "sft-stage1")).merge_and_unload()   # stage 1: SFT LoRA merged into base
        model = PeftModel.from_pretrained(model, os.path.join(adapter_dir, "smpo-stage2"))                  # stage 2: SMPO LoRA on the merged weights
    return model.eval(), proc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ConWan30/halo-hud-digit-cells"); ap.add_argument("--dataset-revision", default="e311cf260e53bff4366b358718c59699971845fc")
    ap.add_argument("--dataset-dir", default=None, help="use a local copy of the dataset instead of downloading")
    ap.add_argument("--base", default="google/gemma-4-E4B-it"); ap.add_argument("--base-revision", default="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c")
    ap.add_argument("--adapters", default="ConWan30/halo-hud-digit-reader-gemma4-e4b-lora"); ap.add_argument("--adapters-revision", default="2b3be336708a90ad0a965771ec5fbaf59d79cb08")
    ap.add_argument("--seeds", type=int, nargs="+", default=[202612041912, 202612061229, 202612061230])
    ap.add_argument("--models", nargs="+", default=["base", "trained"], choices=["base", "trained"])
    ap.add_argument("--out", default=os.environ.get("HALO_HUD_EVAL_OUT", os.path.expanduser("~/halo-hud-eval-out")))
    ap.add_argument("--build-only", action="store_true", help="rebuild the eval sets and stop (CPU only)")
    a = ap.parse_args()
    out = os.path.abspath(a.out); repo = os.path.abspath(os.path.join(HUD, ".."))
    assert not (out + os.sep).startswith(repo + os.sep), f"--out must be outside the repository ({repo})"
    os.makedirs(out, exist_ok=True); t0 = time.time()
    from huggingface_hub import snapshot_download
    ddir = a.dataset_dir or snapshot_download(a.dataset, repo_type="dataset", revision=a.dataset_revision, token=False)
    sets, builds, tau = build_sets(ddir, a.seeds, out)
    print("HUD-RESCORE sets", json.dumps({k: len(v) for k, v in sets.items()}), "tau_C", tau["tau_C"], "tau_E", tau["tau_E"], flush=True)
    rep = {"dataset": a.dataset, "dataset_revision": a.dataset_revision, "base": a.base, "base_revision": a.base_revision,
           "adapters": a.adapters, "adapters_revision": a.adapters_revision, "seeds": a.seeds, "builds": builds, "tau": tau, "models": {}}
    if a.build_only:
        json.dump(rep, open(os.path.join(out, "rescore-build.json"), "w"), indent=1); print("HUD-RESCORE build-only done", flush=True); return
    import torch, reward as R
    import hud_eval as HE   # same prompt rendering (Halo's VLM renderer) and greedy read as the frozen eval
    adir = snapshot_download(a.adapters, revision=a.adapters_revision, token=False) if "trained" in a.models else None
    for which in a.models:
        tm = time.time(); model, proc = load_models(which, a.base, a.base_revision, adir); per = {}
        for name, rows in sets.items():
            res = []
            for r in rows:
                raw, clean, _ = HE.read(model, proc, r); kind, _ = R.parse(clean)
                res.append({"gold": r["meta"]["gold"], "field": r["meta"]["field"], "degrade": r["meta"].get("degrade"), "pred": clean, "kind": kind, "reward": R.reward(clean, r["meta"]["gold"])})
            per[name] = res
        pooled = {}
        for s in a.seeds:
            allr = per["eval_readable"] + per[f"eval_degraded_{s}"]
            rd = per["eval_readable"]; dg = per[f"eval_degraded_{s}"]
            pooled[str(s)] = {"pooled_raw_reward": round(sum(x["reward"] for x in allr) / len(allr), 1), "n": len(allr),
                              "readable_exact": sum(x["pred"] == x["gold"] for x in rd), "degraded_abstain": sum(x["kind"] == "abstain" for x in dg),
                              "wrong_reads": sum(x["kind"] == "read" and x["pred"] != x["gold"] for x in allr), "invalid": sum(x["kind"] == "invalid" for x in allr)}
            print(f"HUD-RESCORE {which} seed={s} pooled_raw_reward={pooled[str(s)]['pooled_raw_reward']} " + json.dumps(pooled[str(s)]), flush=True)
        rep["models"][which] = {"pooled": pooled, "per_set": per, "seconds": round(time.time() - tm, 1)}
        del model; torch.cuda.empty_cache()
    rep["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(out, "rescore.json"), "w"), indent=1)
    for s in a.seeds:
        print(f"RESULT seed={s} base={rep['models'].get('base', {}).get('pooled', {}).get(str(s), {}).get('pooled_raw_reward')} "
              f"trained={rep['models'].get('trained', {}).get('pooled', {}).get(str(s), {}).get('pooled_raw_reward')}", flush=True)
    print("HUD-RESCORE done", rep["elapsed_s"], "s; outputs in", out, flush=True)

if __name__ == "__main__":
    main()
