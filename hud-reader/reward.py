"""HUD reader reward (+100 exact read, 0 ABSTAIN, -300 wrong/invalid). DRAFT, not run on Modal.

Strict format check lives INSIDE the reward: the completion must be exactly one token-string: either
  ABSTAIN                      or
  a digit string  ^(0|[1-9][0-9]{0,5})$   (no leading zeros, 1-6 digits, no spaces/commas/units/newlines/prose)
Anything else (empty, prose, two answers, lower-case, trailing text, 'ABSTAIN?') is INVALID and scores the same as
a confident wrong read (-300): fail closed, so format drift cannot be a free way to hedge.
'Confident wrong' = the model committed to a digit string that != gold. (No separate confidence at sample time;
calibration threshold on ABSTAIN is applied afterwards on the calibration split, see PLAN.md.)
Gold ABSTAIN rows (unreadable crops): any digit string = -300, ABSTAIN = +100 (reading nothing correctly), so the
model is not paid to abstain on readable crops (ABSTAIN there = 0) but is paid for abstaining on unreadable ones.
"""
import re
EXACT, ABSTAIN_ON_READABLE, WRONG = 100.0, 0.0, -300.0
GOLD_ABSTAIN_CORRECT = 100.0
_NUM = re.compile(r"(0|[1-9][0-9]{0,5})")

def parse(completion: str):
    """Return ('abstain',None) | ('read',str) | ('invalid',None). Exact string match, no stripping beyond one trailing EOS-free exact."""
    if completion == "ABSTAIN":
        return "abstain", None
    if _NUM.fullmatch(completion):
        return "read", completion
    return "invalid", None

def reward(completion: str, gold: str) -> float:
    """gold = digit string, or 'ABSTAIN' for a crop that is unreadable by construction/verification."""
    kind, val = parse(completion)
    if kind == "invalid":
        return WRONG
    if gold == "ABSTAIN":
        return GOLD_ABSTAIN_CORRECT if kind == "abstain" else WRONG
    if kind == "abstain":
        return ABSTAIN_ON_READABLE
    return EXACT if val == gold else WRONG

def break_even_precision() -> float:
    """Answering beats abstaining on a readable crop iff 100p - 300(1-p) > 0  <=>  p > 0.75."""
    return 300.0 / (EXACT - WRONG)

if __name__ == "__main__":
    t = [("2880","2880",100),("2881","2880",-300),("ABSTAIN","2880",0),("abstain","2880",-300),("2880 ","2880",-300),
         ("2,880","2880",-300),("02880","2880",-300),("","2880",-300),("ABSTAIN","ABSTAIN",100),("12","ABSTAIN",-300),
         ("1234567","1234567",-300),("0","0",100),("The score is 2880","2880",-300)]
    for c,g,e in t: assert reward(c,g)==e,(c,g,reward(c,g),e)
    assert abs(break_even_precision()-0.75)<1e-9
    print("reward tests passed", len(t), "break-even precision", break_even_precision())
