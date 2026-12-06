"""REPEAT eval passes (Con, 2026-12-06 12:29 PM CT: "Complete the two Evals"). Frozen protocol eval-protocol-v1.json (sha 37fa3aca...).
Only the synthetic-degradation seed changes (2 new fixed seeds). Same models, same hooks/hud_eval.py, same greedy decoding, same thresholds.
Writes to a NEW output dir; the original one-shot output dir /hf/runs/hud-eval is read-only here (never touched)."""
import json, time, subprocess, threading, os
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
PIVOT = Path(os.environ.get("HUD_PIVOT", "../hud-pivot"))  # folder with run-hud1/hooks and eval-protocol-v1.json
SHA = "37fa3aca624609e07bf77adce03b79b1d131d9e6fa062fcc3ead53881fb641fb"
SEEDS = [202612061229, 202612061230]
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
app = modal.App("halo-hud-eval-repeats")
vol = modal.Volume.from_name("halo-smoke-hf-cache")
image = modal.Image.from_registry(HALO_IMAGE)
for s in SEEDS:
    image = image.add_local_dir(str(HERE / f"seed_{s}"), remote_path=f"/rep/{s}", copy=False)
image = (image.add_local_dir(str(PIVOT / "run-hud1" / "hooks"), remote_path="/hud-hooks", copy=False)
         .add_local_file(str(PIVOT / "eval-protocol-v1.json"), remote_path="/eval-protocol-v1.json"))
MODELS = [
    ("base", "google/gemma-4-E4B-it", None),
    ("sft", "google/gemma-4-E4B-it", "/hf/runs/hud1/sft/checkpoint-52"),
    ("smpo", "/hf/runs/hud2/stage1-merged", "/hf/runs/hud2/smpo_masked/checkpoint-128"),
]
SETS = "/hud-data/eval.jsonl /hud-data/eval_abstain.jsonl"
OUTROOT = "/hf/runs/hud-eval-repeats"
def _sh(cmd, name, timeout, logdir):
    t0 = time.time(); Path(logdir).mkdir(parents=True, exist_ok=True); logf = open(f"{logdir}/{name}.log", "a")
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1); tail = []
    def pump():
        for line in p.stdout:
            if "AddedToken(" in line or "Loading weights" in line: continue
            tail.append(line); del tail[:-200]; print(line, end="", flush=True); logf.write(line); logf.flush()
    th = threading.Thread(target=pump, daemon=True); th.start()
    try: rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired: p.kill(); rc = "TIMEOUT"
    th.join(timeout=10); logf.close(); print(f"EVAL-STEP {name}: rc={rc} seconds={time.time()-t0:.1f}", flush=True)
    return {"returncode": rc, "seconds": round(time.time() - t0, 1), "tail": "".join(tail)[-2000:]}
@app.function(image=image, gpu="H100", timeout=2400, cpu=8, memory=65536, volumes={"/hf": vol})
def run_repeats() -> dict:
    os.environ.update({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub", "HF_HUB_OFFLINE": "1", "SMOKE_AUDIO_ATTN": "eager", "SMOKE_SOFT_TOKENS": "280"})
    t0 = time.time(); rep = {"protocol_sha256": SHA, "started_unix": t0, "seeds": SEEDS, "runs": {}}
    for s in SEEDS:
        out = f"{OUTROOT}/{s}"
        if list(Path(out).glob("*.json")) if Path(out).exists() else []:
            raise SystemExit(f"REFUSING: outputs for seed {s} already exist. One pass per repeat seed.")
        Path(out).mkdir(parents=True, exist_ok=True)
        if os.path.islink("/hud-data") or os.path.exists("/hud-data"): os.remove("/hud-data")
        os.symlink(f"/rep/{s}", "/hud-data")
        rep["runs"][str(s)] = {}
        for name, base, adapter in MODELS:
            cmd = f"SMOKE_SOFT_TOKENS=280 python -u /hud-hooks/hud_eval.py --train /hud-data/train.jsonl --base {base} --sets {SETS} --out {out}/{name}.json"
            if adapter: cmd += f" --adapter {adapter}"
            rep["runs"][str(s)][name] = _sh(cmd, f"{s}-{name}", 600, f"{out}/logs")
            if rep["runs"][str(s)][name]["returncode"] != 0:
                rep["stopped"] = f"failed at {s}/{name}; no rerun"; break
        if "stopped" in rep: break
    rep["elapsed_s"] = round(time.time() - t0, 1)
    Path(f"{OUTROOT}/report.json").write_text(json.dumps(rep, indent=1)); vol.commit()
    print("REPEATS-DONE", json.dumps({"elapsed_s": rep["elapsed_s"], "stopped": rep.get("stopped")}), flush=True)
    return rep
@app.local_entrypoint()
def main():
    import hashlib
    got = hashlib.sha256((PIVOT / "eval-protocol-v1.json").read_bytes()).hexdigest()
    assert got == SHA, (got, SHA)
    rep = run_repeats.remote()
    Path(HERE / "repeats-report.json").write_text(json.dumps(rep, indent=1))
    print("saved report; elapsed_s", rep["elapsed_s"], "stopped", rep.get("stopped"))
