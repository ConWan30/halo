"""ONE-SHOT hard-cell opening. Frozen protocol hard-protocol-v1.json. Derived from hud_eval_once.py. Do not rerun if this fails.
Run from the directory holding: run/ (hard.jsonl, crops/, hard-protocol-v1.json), ../run-hud1/hooks, ../run-hud1/data/train.jsonl."""
import json, time, subprocess, threading, hashlib
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
PROTO_SHA = "8cd596c2d2a8dc88b5f98e57d6b4f5103a0ede2fc0634a905fab728738042873"   # sha256 of hard-protocol-v1.json
ROWS_SHA = "fb0535b6d1c1a9d835d1b43b231dea1906eb70812482a5c986af180a8facd605"    # sha256 of hard.jsonl
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
app = modal.App("halo-hud-eval-hard-once")
vol = modal.Volume.from_name("halo-smoke-hf-cache")
HUD = HERE.parent / "run-hud1"
image = (modal.Image.from_registry(HALO_IMAGE)
         .add_local_dir(str(HERE / "run" / "crops"), remote_path="/hard-data/crops", copy=False)
         .add_local_file(str(HERE / "run" / "hard.jsonl"), remote_path="/hard-data/hard.jsonl")
         .add_local_file(str(HUD / "data" / "train.jsonl"), remote_path="/hud-data/train.jsonl")
         .add_local_dir(str(HUD / "hooks"), remote_path="/hud-hooks", copy=False)
         .add_local_file(str(HERE / "run" / "hard-protocol-v1.json"), remote_path="/hard-protocol-v1.json"))
MODELS = [  # identical to eval-protocol-v1.json
    ("base", "google/gemma-4-E4B-it", None),
    ("sft", "google/gemma-4-E4B-it", "/hf/runs/hud1/sft/checkpoint-52"),
    ("smpo", "/hf/runs/hud2/stage1-merged", "/hf/runs/hud2/smpo_masked/checkpoint-128"),
]
SETS = "/hard-data/hard.jsonl"
OUT = "/hf/runs/hud-eval-hard"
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
    import os
    os.environ.update({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub", "HF_HUB_OFFLINE": "1", "SMOKE_AUDIO_ATTN": "eager", "SMOKE_SOFT_TOKENS": "280"})
    assert hashlib.sha256(Path("/hard-protocol-v1.json").read_bytes()).hexdigest() == PROTO_SHA, "protocol hash mismatch"
    assert hashlib.sha256(Path(SETS).read_bytes()).hexdigest() == ROWS_SHA, "rows hash mismatch"
    t0 = time.time(); Path(f"{OUT}/eval").mkdir(parents=True, exist_ok=True)
    prior = list(Path(f"{OUT}/eval").glob("*.json"))
    if prior:
        raise SystemExit(f"REFUSING: hard-eval outputs already exist: {[p.name for p in prior]}. Protocol forbids a rerun.")
    rep = {"protocol_sha256": PROTO_SHA, "rows_sha256": ROWS_SHA, "started_unix": t0, "steps": {}, "models": [m[0] for m in MODELS]}
    ev = "SMOKE_SOFT_TOKENS=280 python -u /hud-hooks/hud_eval.py --train /hud-data/train.jsonl"
    for name, base, adapter in MODELS:
        outp = f"{OUT}/eval/{name}.json"
        cmd = f"{ev} --base {base} --sets {SETS} --out {outp}"
        if adapter: cmd += f" --adapter {adapter}"
        rep["steps"][name] = _sh(cmd, name, 600)
        if rep["steps"][name]["returncode"] != 0:
            rep["stopped"] = f"failed at {name}; no rerun"; break
    rep["elapsed_s"] = round(time.time() - t0, 1)
    Path(f"{OUT}/report.json").write_text(json.dumps(rep, indent=1)); vol.commit()
    print("EVAL-DONE", json.dumps({"elapsed_s": rep["elapsed_s"], "stopped": rep.get("stopped")}), flush=True)
    return rep
@app.local_entrypoint()
def main():
    got = hashlib.sha256((HERE / "run" / "hard-protocol-v1.json").read_bytes()).hexdigest(); assert got == PROTO_SHA, (got, PROTO_SHA)
    assert hashlib.sha256((HERE / "run" / "hard.jsonl").read_bytes()).hexdigest() == ROWS_SHA
    (HERE / "run" / "hard-eval-launched.flag").write_text("launched; no rerun\n")
    print("hard protocol", PROTO_SHA)
    rep = run_once.remote()
    (HERE / "run" / "eval-hard-report.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["steps"].items(): print(f"== {k}: rc={v['returncode']} seconds={v['seconds']}")
    if rep.get("stopped"): print("STOPPED", rep["stopped"])
