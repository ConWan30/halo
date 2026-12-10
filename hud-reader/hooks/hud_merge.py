import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import run1_hooks  # noqa
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
base, adapter, out = sys.argv[1:4]
proc = AutoProcessor.from_pretrained(base); proc.image_processor.max_soft_tokens = 280
m = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda")
m = PeftModel.from_pretrained(m, adapter).merge_and_unload(); m.save_pretrained(out, max_shard_size="5GB"); proc.save_pretrained(out); print("MERGED", out, flush=True)
