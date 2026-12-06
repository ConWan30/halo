"""HUD step 2 on Modal qortime7 (1x H100). Con approved 2026-12-04 6:47 PM CT: base-model abstain check, then SMPO, under the $25 cap (HUD total incl. the $0.69 already used).
Stage A: evals (base, SFT) on calibration (readable + degraded) with confidence; SFT greedy on TRAIN readable + fresh train-side degradations; build SMPO pairs; merge SFT adapter.
Stage B: SMPO on the merged SFT model (final checkpoint = last, fixed in advance) + calibration eval. Eval split is never shipped.
Usage: modal run --detach hud2_modal.py --stage a | b"""
import json, math, subprocess, threading, time, random
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"; MODEL_ID = "google/gemma-4-E4B-it"; RUN = "/hf/runs/hud1"; R2 = "/hf/runs/hud2"
RATE = 0.001097; CAP = 25.0; PRIOR_SPENT = 0.69
app = modal.App("halo-hud2")
vol = modal.Volume.from_name("halo-smoke-hf-cache")
image = (modal.Image.from_registry(HALO_IMAGE)
         .add_local_dir(str(HERE / "run-hud1" / "data"), remote_path="/hud-data", copy=False)
         .add_local_dir(str(HERE / "run-hud1" / "hooks"), remote_path="/hud-hooks", copy=False))
HOOK_ENV = "SMOKE_AUDIO_ATTN=eager SMOKE_SOFT_TOKENS=280"
SMPO_YAML = """# HUD SMPO on the merged SFT model (configs/smpo-hud.yaml values; steps/eval/save sized to the pair count). Final checkpoint = last, fixed in advance.
model_name_or_path: {model}
attn_implementation: sdpa
use_peft: true
dataset: /tmp/hud_smpo_ds
beta: 1.0
target_margin: 0.4
initial_margin: 0.2
chosen_sft_ratio: 0.75
loss_type: smooth_lower_bound
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 2
num_train_epochs: 2
learning_rate: 5.0e-6
lr_scheduler_type: cosine
warmup_steps: 5
max_length: 512
max_prompt_length: 384
max_completion_length: 16
min_log_prob: -2.3
lower_clip_percentile: 0.02
eval_strategy: steps
eval_steps: {steps}
save_strategy: steps
save_steps: {steps}
save_only_model: true
logging_steps: 1
logging_first_step: true
seed: 20261204
report_to: none
output_dir: {out}
"""
def _committer(stop):
    while not stop.wait(90):
        try: vol.commit()
        except Exception as e: print("periodic commit failed:", repr(e), flush=True)
def _sh(cmd, name, timeout):
    t0 = time.time(); Path(f"{R2}/logs").mkdir(parents=True, exist_ok=True); logf = open(f"{R2}/logs/{name}.log", "a")
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1); tail = []
    def pump():
        for line in p.stdout:
            if "AddedToken(" in line: continue
            tail.append(line); del tail[:-300]; print(line, end="", flush=True); logf.write(line); logf.flush()
    th = threading.Thread(target=pump, daemon=True); th.start()
    try: rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired: p.kill(); rc = "TIMEOUT"
    th.join(timeout=10); logf.close(); print(f"HUD2-STEP {name}: rc={rc} seconds={time.time()-t0:.1f}", flush=True)
    return {"returncode": rc, "seconds": round(time.time() - t0, 1), "tail": "".join(tail)[-4000:]}
def _prep():
    import os
    os.environ.update({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub", "HF_HUB_OFFLINE": "1"})
    vol.reload(); Path(f"{R2}/eval").mkdir(parents=True, exist_ok=True); Path(f"{R2}/data").mkdir(parents=True, exist_ok=True)
def _fin(rep, t0, name):
    el = time.time() - t0; rep["elapsed_s"] = round(el, 1); rep["gpu_cost_estimate_usd_ESTIMATED"] = round(el * RATE, 3); rep["cap_usd"] = CAP; rep["prior_spent_usd"] = PRIOR_SPENT
    Path(f"{R2}/report_{name}.json").write_text(json.dumps(rep, indent=1)); vol.commit(); print("HUD2-DONE", name, rep["elapsed_s"], rep["gpu_cost_estimate_usd_ESTIMATED"], flush=True); return rep
EV = "SMOKE_SOFT_TOKENS=280 python -u /hud-hooks/hud_eval.py --train /hud-data/train.jsonl"
CAL = "/hud-data/calib.jsonl /hud-data/calib_abstain.jsonl"
@app.function(image=image, gpu="H100", timeout=2400, cpu=8, memory=65536, volumes={"/hf": vol})
def stage_a() -> dict:
    _prep(); t0 = time.time(); stop = threading.Event(); threading.Thread(target=_committer, args=(stop,), daemon=True).start(); rep = {"stage": "a", "steps": {}}
    last = sorted(Path(f"{RUN}/sft").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))[-1]; rep["sft_adapter"] = str(last); assert last.name == "checkpoint-52", last
    rep["steps"]["eval_base"] = _sh(f"{EV} --base {MODEL_ID} --sets {CAL} --out {R2}/eval/base_calib2.json", "eval_base", 500)
    rep["steps"]["eval_sft"] = _sh(f"{EV} --base {MODEL_ID} --adapter {last} --sets {CAL} --out {R2}/eval/sft_calib2.json", "eval_sft", 500)
    rep["steps"]["sample_train"] = _sh(f"{EV} --base {MODEL_ID} --adapter {last} --sets /hud-data/train_readable.jsonl /hud-data/fresh.jsonl --out {R2}/eval/sft_train_mining.json", "sample_train", 1200)
    if any(v["returncode"] != 0 for v in rep["steps"].values()): stop.set(); return _fin(rep, t0, "a")
    import sys; sys.path.insert(0, "/hud-hooks"); import hud_pairs
    rd = lambda n: [json.loads(l) for l in open(f"/hud-data/{n}.jsonl")]  # noqa: E731
    mine = json.load(open(f"{R2}/eval/sft_train_mining.json"))["results"]
    trr, fr = rd("train_readable"), rd("fresh"); ro = mine["train_readable.jsonl"]["per_row"]; fo = mine["fresh.jsonl"]["per_row"]
    assert len(ro) == len(trr) and len(fo) == len(fr)
    P = hud_pairs.build(rd("train"), list(zip(trr, ro)), list(zip(fr, fo)))
    rep["pairs"] = {k: len(v) for k, v in P.items()}
    import collections
    rep["pairs"]["P3_by_type"] = dict(collections.Counter(x["type"] for x in P["P3"]))
    rep["sft_train_mining"] = {"readable_n": len(ro), "readable_misreads": sum(o["kind"] != "abstain" and o["pred"] != o["gold"] for o in ro), "readable_abstains": sum(o["kind"] == "abstain" for o in ro),
                               "fresh_n": len(fo), "fresh_abstain": sum(o["kind"] == "abstain" for o in fo), "fresh_digit_read": sum(o["kind"] == "read" for o in fo), "fresh_invalid": sum(o["kind"] == "invalid" for o in fo)}
    allp = P["P1"] + P["P2"] + P["P2real"] + P["P3"]; random.Random(20261204).shuffle(allp)
    with open(f"{R2}/data/smpo_pairs_train.jsonl", "w") as f:
        for q in allp: f.write(json.dumps(q) + "\n")
    cp = hud_pairs.calib_pairs(rd("calib"), rd("calib_abstain"))
    with open(f"{R2}/data/smpo_pairs_calib.jsonl", "w") as f:
        for q in cp: f.write(json.dumps(q) + "\n")
    rep["n_train_pairs"] = len(allp); rep["n_calib_pairs"] = len(cp); print("HUD2-PAIRS", json.dumps(rep["pairs"]), flush=True)
    rep["steps"]["merge"] = _sh(f"python -u /hud-hooks/hud_merge.py {MODEL_ID} {last} {R2}/stage1-merged", "merge", 600)
    stop.set(); return _fin(rep, t0, "a")
@app.function(image=image, gpu="H100", timeout=3000, cpu=8, memory=65536, volumes={"/hf": vol})
def stage_b() -> dict:
    _prep(); t0 = time.time(); stop = threading.Event(); threading.Thread(target=_committer, args=(stop,), daemon=True).start(); rep = {"stage": "b", "steps": {}}
    from datasets import Dataset, DatasetDict
    rd = lambda p: [json.loads(l) for l in open(p)]  # noqa: E731
    tr, ca = rd(f"{R2}/data/smpo_pairs_train.jsonl"), rd(f"{R2}/data/smpo_pairs_calib.jsonl")
    keep = lambda rs: [{k: r[k] for k in ("prompt", "chosen", "rejected", "images")} for r in rs]  # noqa: E731
    DatasetDict({"train": Dataset.from_list(keep(tr)), "test": Dataset.from_list(keep(ca))}).save_to_disk("/tmp/hud_smpo_ds")
    spe = math.ceil(len(tr) / 8); rep["train_pairs"] = len(tr); rep["steps_per_epoch"] = spe; rep["planned_final_step"] = spe * 2
    Path(f"{R2}/configs").mkdir(parents=True, exist_ok=True); Path(f"{R2}/configs/smpo.yaml").write_text(SMPO_YAML.format(model=f"{R2}/stage1-merged", steps=spe, out=f"{R2}/smpo"))
    rep["steps"]["smpo"] = _sh(f"{HOOK_ENV} SMOKE_HOOK_LOG={R2}/logs/hooks_smpo.jsonl python -u /hud-hooks/run_with_hooks.py scripts/training/preference/smpo.py {R2}/configs/smpo.yaml", "smpo", 1500)
    vol.commit()
    cks = sorted(Path(f"{R2}/smpo").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if rep["steps"]["smpo"]["returncode"] == 0 and cks:
        lastc = cks[-1]; hist = json.load(open(lastc / "trainer_state.json"))["log_history"]; rep["final_checkpoint"] = str(lastc); rep["checkpoints"] = [c.name for c in cks]
        rep["train_log"] = [h for h in hist if "eval_loss" not in h and any(k.startswith(("rewards", "logps", "sft_loss", "loss")) for k in h)]
        rep["eval_log"] = [h for h in hist if "eval_loss" in h or any(k.startswith("eval_") for k in h)]
        rep["steps"]["eval_smpo"] = _sh(f"{EV} --base {R2}/stage1-merged --adapter {lastc} --sets {CAL} --out {R2}/eval/smpo_calib2.json", "eval_smpo", 500)
    stop.set(); return _fin(rep, t0, "b")
@app.function(image=image, gpu="H100", timeout=3000, cpu=8, memory=65536, volumes={"/hf": vol})
def stage_c() -> dict:
    """SMPO v2: identical pairs/hyperparameters to stage B, only the completion loss mask is answer-only. Final checkpoint = last, fixed in advance."""
    global R2
    _prep(); t0 = time.time(); stop = threading.Event(); threading.Thread(target=_committer, args=(stop,), daemon=True).start(); rep = {"stage": "c", "steps": {}}
    from datasets import Dataset, DatasetDict
    rd = lambda p: [json.loads(l) for l in open(p)]  # noqa: E731
    tr, ca = rd(f"{R2}/data/smpo_pairs_train.jsonl"), rd(f"{R2}/data/smpo_pairs_calib.jsonl")
    keep = lambda rs: [{k: r[k] for k in ("prompt", "chosen", "rejected", "images")} for r in rs]  # noqa: E731
    DatasetDict({"train": Dataset.from_list(keep(tr)), "test": Dataset.from_list(keep(ca))}).save_to_disk("/tmp/hud_smpo_ds")
    spe = math.ceil(len(tr) / 8); rep["train_pairs"] = len(tr); rep["steps_per_epoch"] = spe; rep["planned_final_step"] = spe * 2
    out = f"{R2}/smpo_masked"; Path(f"{R2}/configs").mkdir(parents=True, exist_ok=True)
    Path(f"{R2}/configs/smpo_masked.yaml").write_text(SMPO_YAML.format(model=f"{R2}/stage1-merged", steps=spe, out=out))
    rep["steps"]["smpo"] = _sh(f"{HOOK_ENV} HUD_SMPO_MASK=1 HUD_TOK={R2}/stage1-merged SMOKE_HOOK_LOG={R2}/logs/hooks_smpo_masked.jsonl python -u /hud-hooks/run_with_hooks.py scripts/training/preference/smpo.py {R2}/configs/smpo_masked.yaml", "smpo_masked", 1500)
    vol.commit()
    cks = sorted(Path(out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if rep["steps"]["smpo"]["returncode"] == 0 and cks:
        lastc = cks[-1]; hist = json.load(open(lastc / "trainer_state.json"))["log_history"]; rep["final_checkpoint"] = str(lastc); rep["checkpoints"] = [c.name for c in cks]
        rep["train_log"] = [h for h in hist if "eval_loss" not in h and any(k.startswith(("rewards", "logps", "sft_loss", "loss")) for k in h)]
        rep["eval_log"] = [h for h in hist if "eval_loss" in h or any(k.startswith("eval_") for k in h)]
        rep["steps"]["eval_smpo"] = _sh(f"{EV} --base {R2}/stage1-merged --adapter {lastc} --sets {CAL} --out {R2}/eval/smpo_masked_calib2.json", "eval_smpo_masked", 500)
    stop.set(); return _fin(rep, t0, "c")
@app.local_entrypoint()
def main(stage: str = "a"):
    assert stage in ("a", "b", "c"); fn = {"a": stage_a, "b": stage_b, "c": stage_c}[stage]
    rep = fn.remote(); (HERE / "run-hud1" / f"report_hud2_{stage}.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["steps"].items(): print(f"== {k}: rc={v['returncode']} seconds={v['seconds']}")
