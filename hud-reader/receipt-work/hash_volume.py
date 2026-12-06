"""CPU-only Modal job: sha256 of every file in the checkpoint/model dirs named in eval-protocol-v1.json (read-only on the volume). Hashes only leave Modal."""
import modal, json
app = modal.App("halo-hud-receipt-hash"); vol = modal.Volume.from_name("halo-smoke-hf-cache")
image = modal.Image.debian_slim()
DIRS = {
 "sft_adapter_checkpoint-52": "/hf/runs/hud1/sft/checkpoint-52",
 "smpo_C_adapter_checkpoint-128": "/hf/runs/hud2/smpo_masked/checkpoint-128",
 "stage1_merged_model": "/hf/runs/hud2/stage1-merged",
 "base_E4B_snapshot": "/hf/hub/models--google--gemma-4-E4B-it/snapshots",
}
@app.function(image=image, cpu=4, memory=8192, timeout=1500, volumes={"/hf": vol})
def run():
    import os, hashlib
    vol.reload(); out = {}
    for name, d in DIRS.items():
        files = []
        for root, _, fs in os.walk(d):
            for f in sorted(fs):
                p = os.path.join(root, f); rp = os.path.realpath(p); h = hashlib.sha256()
                with open(rp, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
                files.append({"path": os.path.relpath(p, d), "bytes": os.path.getsize(rp), "sha256": h.hexdigest()})
        files.sort(key=lambda x: x["path"]); out[name] = {"root": d, "files": files}
    return out
@app.local_entrypoint()
def main():
    r = run.remote(); open("receipt-work/volume-hashes.json", "w").write(json.dumps(r, indent=1))
    for k, v in r.items(): print(k, len(v["files"]), sum(f["bytes"] for f in v["files"]))
