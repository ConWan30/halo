"""HUD reader SMOKE run (Stage 1 SFT only) on Modal workspace qortime7, 1x H100, Gemma 4 E4B, cached volume halo-smoke-hf-cache.
Con approved 2026-12-04 6:33 PM CT: 'Drop N27, add the 145809 cells, and launch the HUD smoke run under the $25 cap.'
Data: split-manifest-v3 train (+ calibration as monitor/read only). Eval split NOT shipped. No upload, no public step.
Cap: $25 of credits; this app has a hard function timeout (TIMEOUT_S) => worst case ~ TIMEOUT_S * H100_RATE_PER_S (printed). Spend limit stays $0.
Usage: modal run --detach hud1_modal.py"""
import json, math, subprocess, threading, time
from pathlib import Path
import modal
HERE = Path(__file__).resolve().parent
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"; MODEL_ID = "google/gemma-4-E4B-it"; RUN = "/hf/runs/hud1"
TIMEOUT_S = 2700; H100_RATE_PER_S = 0.001097   # list price ~$3.95/h; ESTIMATE, actual comes from the Modal billing report
CAP_USD = 25.0
app = modal.App("halo-hud1-sft-smoke")
vol = modal.Volume.from_name("halo-smoke-hf-cache")
image = (modal.Image.from_registry(HALO_IMAGE)
         .add_local_dir(str(HERE / "run-hud1" / "data"), remote_path="/hud-data", copy=False)
         .add_local_dir(str(HERE / "run-hud1" / "hooks"), remote_path="/hud-hooks", copy=False))
HOOK_ENV = "SMOKE_AUDIO_ATTN=eager SMOKE_SOFT_TOKENS=280"
SFT_YAML = """# HUD smoke SFT: Gemma 4 E4B, one number-cell image per row, LoRA, 1x H100. max_prompt_length 384 is SMPO-only (not an SFT key); here max_length 512 bounds the row.
model_name_or_path: {model}
attn_implementation: sdpa
use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules: '.*language_model\\..*\\.(q_proj|v_proj)|.*vision_tower\\..*\\.(q_proj|v_proj)\\.linear|.*embed_vision\\.embedding_projection'
dataset: /tmp/hud_sft_ds
conversation_field: prompt
images_field: images
per_device_train_batch_size: 8
per_device_eval_batch_size: 8
gradient_accumulation_steps: 2
num_train_epochs: 2
learning_rate: 1.0e-4
lr_scheduler_type: cosine
warmup_steps: 3
max_length: 512
train_on_completions_only: true
assistant_message_template: "<|turn>model\\n"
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
    t0 = time.time(); Path(f"{RUN}/logs").mkdir(parents=True, exist_ok=True); logf = open(f"{RUN}/logs/{name}.log", "a")
    p = subprocess.Popen(["bash", "-lc", cmd], cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    tail = []
    def pump():
        for line in p.stdout:
            if "AddedToken(" in line: continue
            tail.append(line); del tail[:-300]; print(line, end="", flush=True); logf.write(line); logf.flush()
    th = threading.Thread(target=pump, daemon=True); th.start()
    try: rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired: p.kill(); rc = "TIMEOUT"
    th.join(timeout=10); logf.close()
    print(f"HUD1-STEP {name}: rc={rc} seconds={time.time()-t0:.1f}", flush=True)
    return {"cmd": cmd, "returncode": rc, "seconds": round(time.time() - t0, 1), "tail": "".join(tail)[-5000:]}
@app.function(image=image, gpu="H100", timeout=TIMEOUT_S, cpu=8, memory=65536, volumes={"/hf": vol})
def smoke() -> dict:
    import os
    os.environ.update({"HF_HOME": "/hf", "HF_HUB_CACHE": "/hf/hub", "HF_HUB_OFFLINE": "1"})
    t_start = time.time(); stop = threading.Event(); threading.Thread(target=_committer, args=(stop,), daemon=True).start()
    Path(f"{RUN}/configs").mkdir(parents=True, exist_ok=True); Path(f"{RUN}/eval").mkdir(parents=True, exist_ok=True)
    rep = {"app": "halo-hud1-sft-smoke", "started_unix": t_start, "steps": {}, "timeout_s": TIMEOUT_S}
    rd = lambda n: [json.loads(l) for l in open(f"/hud-data/{n}.jsonl")]  # noqa: E731
    tr, ca = rd("train"), rd("calib")
    keep = lambda rs: [{"prompt": r["prompt"], "images": r["images"]} for r in rs]  # noqa: E731
    from datasets import Dataset, DatasetDict
    DatasetDict({"train": Dataset.from_list(keep(tr)), "test": Dataset.from_list(keep(ca))}).save_to_disk("/tmp/hud_sft_ds")
    spe = math.ceil(len(tr) / 16); rep["train_rows"] = len(tr); rep["calib_rows"] = len(ca); rep["steps_per_epoch"] = spe
    Path(f"{RUN}/configs/sft.yaml").write_text(SFT_YAML.format(model=MODEL_ID, steps=spe, out=f"{RUN}/sft"))
    rep["steps"]["sft"] = _sh(f"{HOOK_ENV} HUD_MASK=1 SMOKE_HOOK_LOG={RUN}/logs/hooks_sft.jsonl python -u /hud-hooks/run_with_hooks.py scripts/training/sft.py {RUN}/configs/sft.yaml", "sft", timeout=1500)
    vol.commit()
    cks = sorted(Path(f"{RUN}/sft").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if rep["steps"]["sft"]["returncode"] == 0 and cks:
        last = cks[-1]; hist = json.load(open(last / "trainer_state.json"))["log_history"]
        rep["train_log"] = [{"step": h["step"], "loss": h["loss"], "grad_norm": h.get("grad_norm")} for h in hist if "loss" in h and "eval_loss" not in h]
        rep["eval_log"] = [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in hist if "eval_loss" in h]
        rep["checkpoints"] = [c.name for c in cks]; rep["final_checkpoint"] = str(last)
        ev = (f"SMOKE_SOFT_TOKENS=280 python -u /hud-hooks/hud_eval.py --base {MODEL_ID} --train /hud-data/train.jsonl")
        rep["steps"]["eval_final"] = _sh(f"{ev} --adapter {last} --sets /hud-data/calib.jsonl /hud-data/calib_abstain.jsonl --out {RUN}/eval/final_calib.json", "eval_final", timeout=600)
        rep["steps"]["eval_train_sample"] = _sh(f"{ev} --adapter {last} --sets /hud-data/train.jsonl --limit 60 --out {RUN}/eval/final_train_sample.json", "eval_train", timeout=400)
        rep["steps"]["eval_base"] = _sh(f"{ev} --sets /hud-data/calib.jsonl --out {RUN}/eval/base_calib.json", "eval_base", timeout=400)
    el = time.time() - t_start
    rep["elapsed_s"] = round(el, 1); rep["cost_estimate_usd_ESTIMATED"] = round(el * H100_RATE_PER_S, 3); rep["cap_usd"] = CAP_USD; rep["finished_unix"] = time.time()
    Path(f"{RUN}/report.json").write_text(json.dumps(rep, indent=1)); stop.set(); vol.commit()
    print("HUD1-DONE", json.dumps({k: rep.get(k) for k in ("elapsed_s", "cost_estimate_usd_ESTIMATED")}), flush=True)
    return rep
@app.local_entrypoint()
def main():
    print(f"worst-case cost at timeout: ${TIMEOUT_S*H100_RATE_PER_S:.2f} (ESTIMATE) vs cap ${CAP_USD}")
    rep = smoke.remote()
    (HERE / "run-hud1").mkdir(exist_ok=True); (HERE / "run-hud1" / "report.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep["steps"].items(): print(f"== {k}: rc={v['returncode']} seconds={v['seconds']}")
