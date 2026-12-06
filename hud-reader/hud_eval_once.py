"""ONE-SHOT eval opening. Frozen protocol eval-protocol-v1.json. Do not rerun if this fails."""
import json, time, subprocess, threading
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
# Model paths and sha are baked from eval-protocol-v1.json (sha 37fa3aca...); the protocol file is not read at remote import.
SHA = "37fa3aca624609e07bf77adce03b79b1d131d9e6fa062fcc3ead53881fb641fb"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
app = modal.App("halo-hud-eval-once")
vol = modal.Volume.from_name("halo-smoke-hf-cache")
image = (modal.Image.from_registry(HALO_IMAGE)
         .add_local_dir(str(HERE / "run-hud1" / "data"), remote_path="/hud-data", copy=False)
         .add_local_dir(str(HERE / "run-hud1" / "hooks"), remote_path="/hud-hooks", copy=False)
         .add_local_file(str(HERE / "eval-protocol-v1.json"), remote_path="/eval-protocol-v1.json")
         .add_local_file(str(HERE / "eval-protocol-v1.sha256"), remote_path="/eval-protocol-v1.sha256"))
MODELS = [
    ("base", "google/gemma-4-E4B-it", None),
    ("sft", "google/gemma-4-E4B-it", "/hf/runs/hud1/sft/checkpoint-52"),
    ("smpo", "/hf/runs/hud2/stage1-merged", "/hf/runs/hud2/smpo_masked/checkpoint-128"),
]
SETS = "/hud-data/eval.jsonl /hud-data/eval_abstain.jsonl"
OUT = "/hf/runs/hud-eval"
def _sh(cmd, name, timeout):
    t0 = time.time(); Path(f"{OUT}/logs").mkdir(parents=True, exist_ok=True); logf = open(f"{OUT}/logs/{name}.log", "a")
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1); tail = []
    def pump():
        for line in p.stdout:
            if "AddedToken(" in line: continue
            tail.append(line); del tail[:-200]; print(line, end="", flush=True); logf.write(line); logf.flush()
    th = threading.Thread(target=pump, daemon=True); th.start()
    try: rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired: p.kill(); rc = "TIMEOUT"
    th.join(timeout=10); logf.close(); print(f"EVAL-STEP {name}: rc={rc} seconds={time.time()-t0:.1f}", flush=True)
    return {"returncode": rc, "seconds": round(time.time() - t0, 1), "tail": "".join(tail)[-3000:]}
@app.function(image=image, gpu="H100", timeout=1800, cpu=8, memory=65536, volumes={"/hf": vol})
def run_once() -> dict:
    import os, hashlib
    os.environ.update({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub", "HF_HUB_OFFLINE": "1", "SMOKE_AUDIO_ATTN": "eager", "SMOKE_SOFT_TOKENS": "280"})
    t0 = time.time(); Path(f"{OUT}/eval").mkdir(parents=True, exist_ok=True)
    # refuse to proceed if a prior eval output already exists on the volume (guards a stray rerun)
    prior = list(Path(f"{OUT}/eval").glob("*.json"))
    if prior:
        raise SystemExit(f"REFUSING: eval outputs already exist: {[p.name for p in prior]}. Protocol forbids a rerun.")
    rep = {"protocol_sha256": SHA, "started_unix": t0, "steps": {}, "models": [m[0] for m in MODELS]}
    ev = f"SMOKE_SOFT_TOKENS=280 python -u /hud-hooks/hud_eval.py --train /hud-data/train.jsonl"
    for name, base, adapter in MODELS:
        outp = f"{OUT}/eval/{name}.json"
        cmd = f"{ev} --base {base} --sets {SETS} --out {outp}"
        if adapter: cmd += f" --adapter {adapter}"
        rep["steps"][name] = _sh(cmd, name, 600)
        if rep["steps"][name]["returncode"] != 0:
            rep["stopped"] = f"failed at {name}; no rerun"
            break
    rep["elapsed_s"] = round(time.time() - t0, 1)
    Path(f"{OUT}/report.json").write_text(json.dumps(rep, indent=1)); vol.commit()
    print("EVAL-DONE", json.dumps({"elapsed_s": rep["elapsed_s"], "stopped": rep.get("stopped")}), flush=True)
    return rep
@app.local_entrypoint()
def main():
    import hashlib
    got = hashlib.sha256((HERE / "eval-protocol-v1.json").read_bytes()).hexdigest()
    assert got == SHA, (got, SHA)
    print("protocol", SHA, "(first scoring pass; earlier ap-01fBguItGNVJ4f2n9OFEvd failed at import, wrote no eval outputs)")
    rep = run_once.remote()
    (HERE / "run-hud1" / "eval-once-report.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["steps"].items(): print(f"== {k}: rc={v['returncode']} seconds={v['seconds']}")
    if rep.get("stopped"): print("STOPPED", rep["stopped"])
