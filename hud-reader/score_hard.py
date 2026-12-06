#!/usr/bin/env python3
"""Offline scoring of the one hard-cell opening, per hard-protocol-v1.json. Reads logged (pred, conf); no model call.
Usage: score_hard.py <dir with base.json sft.json smpo.json> <out scored.json> <out tables.md>"""
import json, sys
D, OUT, MD = sys.argv[1], sys.argv[2], sys.argv[3]
THR = {"base": 0.8, "sft": 0.8, "smpo": None}; GRID = [None, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
NAME = {"base": "base E4B", "sft": "SFT step 52", "smpo": "SMPO C step 128"}
def dec(p, thr):
    if p["kind"] == "read" and thr is not None and p["conf"] < thr: return "abstain", None
    return p["kind"], (p["pred"] if p["kind"] == "read" else None)
def util(kind, val, gold):
    if gold == "ABSTAIN": return 1 if kind == "abstain" else -10
    if kind == "abstain": return 0
    if kind == "read" and val == gold: return 1
    return -10
def strata(m):
    s, g = m["stratum"], m["gold"]
    out = ["pooled", "hard" if s == "hard" else "impossible"]
    if s == "hard": out.append("hard_readable" if g != "ABSTAIN" else "hard_unreadable")
    return out
ST = ["hard", "hard_readable", "hard_unreadable", "impossible", "pooled"]
def agg(rows, thr):
    r = {k: dict(n=0, correct=0, abstain=0, wrong_digit_readable=0, hallucinated_digit_unreadable=0, invalid=0, abstain_correct_unreadable=0, abstain_on_readable=0, utility=0) for k in ST}
    for p in rows:
        kind, val = dec(p, thr); gold = p["gold"]; u = util(kind, val, gold)
        for st in strata(p["meta"]):
            a = r[st]; a["n"] += 1; a["utility"] += u
            if kind == "abstain":
                a["abstain"] += 1
                if gold == "ABSTAIN": a["abstain_correct_unreadable"] += 1
                else: a["abstain_on_readable"] += 1
            elif kind == "invalid": a["invalid"] += 1
            elif gold == "ABSTAIN": a["hallucinated_digit_unreadable"] += 1
            elif val == gold: a["correct"] += 1
            else: a["wrong_digit_readable"] += 1
    for a in r.values():
        ans = a["n"] - a["abstain"]; wrong = a["wrong_digit_readable"] + a["hallucinated_digit_unreadable"] + a["invalid"]
        a["answered"] = ans; a["coverage"] = round(ans / a["n"], 4) if a["n"] else None
        a["risk"] = round(wrong / ans, 4) if ans else None; a["mean_utility"] = round(a["utility"] / a["n"], 4) if a["n"] else None
    return r
res = {"schema": "halo.hard-scored.v1", "protocol": "hard-protocol-v1.json", "models": {}}
mism = []
for m in ["base", "sft", "smpo"]:
    d = json.load(open(f"{D}/{m}.json")); rows = d["results"]["hard.jsonl"]["per_row"]; assert len(rows) == 58
    for p in rows: p["stratum"] = p["meta"]["stratum"]
    mm = {"n_rows": len(rows), "format_compliance": sum(p["kind"] != "invalid" for p in rows) / 58, "stop_with_turn": sum(p["stopped"] for p in rows) / 58,
          "mean_reward_py_raw": sum(p["reward"] for p in rows) / 58, "raw": agg(rows, None)}
    thr = THR[m]
    mm["frozen_threshold"] = thr
    if thr is not None: mm["after_frozen_threshold"] = agg(rows, thr)
    if m == "smpo": mm["info_only_at_0.8_not_frozen"] = agg(rows, 0.8)
    mm["risk_coverage_curve_descriptive"] = {("none" if g is None else str(g)): {k: agg(rows, g)[k] for k in ("hard", "impossible", "pooled")} for g in GRID}
    mm["per_row"] = [{"id": p["meta"]["id"], "stratum": p["stratum"], "field": p["meta"]["field"], "gold": p["gold"], "pred": p["pred"], "kind": p["kind"], "conf": round(p["conf"], 4)} for p in rows]
    res["models"][m] = mm
    for p in rows:
        k, v = dec(p, None)
        if util(k, v, p["gold"]) != (1 if p["gold"] == "ABSTAIN" and k == "abstain" else 1 if v == p["gold"] and k == "read" else 0 if k == "abstain" else -10) or True:
            pass
        if not ((p["gold"] == "ABSTAIN" and k == "abstain") or (k == "read" and v == p["gold"])):
            mism.append((m, p["meta"]["id"], p["stratum"], p["meta"]["field"], p["gold"], p["pred"], k, round(p["conf"], 3)))
json.dump(res, open(OUT, "w"), indent=1)
L = []
def row(label, a): return f"| {label} | {a['n']} | {a['correct']} | {a['abstain_correct_unreadable']} | {a['abstain_on_readable']} | {a['wrong_digit_readable']} | {a['hallucinated_digit_unreadable']} | {a['invalid']} | {a['coverage']} | {a['risk']} | {a['utility']} | {a['mean_utility']} |"
H = "| variant | n | exact digit | correct ABSTAIN (unreadable) | ABSTAIN on readable | wrong digit (readable) | hallucinated digit (unreadable) | invalid | coverage | risk | utility | mean utility |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
for st in ["pooled", "hard", "hard_readable", "hard_unreadable", "impossible"]:
    L += [f"### Stratum: {st}", "", H]
    for m in ["base", "sft", "smpo"]:
        mm = res["models"][m]; L.append(row(NAME[m] + " raw", mm["raw"][st]))
        if "after_frozen_threshold" in mm: L.append(row(NAME[m] + f" +{mm['frozen_threshold']} (frozen)", mm["after_frozen_threshold"][st]))
        if m == "smpo": L.append(row("SMPO C +0.8 (info-only, not frozen)", mm["info_only_at_0.8_not_frozen"][st]))
    L.append("")
L += ["### Risk-coverage curve, pooled 58 cells (descriptive only; no cutoff chosen from it)", "", "| model | cutoff | coverage | risk | utility |", "| --- | --- | --- | --- | --- |"]
for m in ["base", "sft", "smpo"]:
    for g, v in res["models"][m]["risk_coverage_curve_descriptive"].items():
        a = v["pooled"]; L.append(f"| {NAME[m]} | {g} | {a['coverage']} | {a['risk']} | {a['utility']} |")
L += ["", "### Every raw mismatch (not an exact digit on a readable cell, and not an ABSTAIN on a can't-read cell)", "", "| model | id | stratum | field | Con's gold | raw pred | kind | conf |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for x in mism: L.append("| " + " | ".join(map(str, x)) + " |")
open(MD, "w").write("\n".join(L) + "\n"); print("\n".join(L))
