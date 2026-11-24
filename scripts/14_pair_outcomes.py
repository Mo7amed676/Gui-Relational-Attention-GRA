"""Twin-pair outcome breakdown per model and primitive (CPU, reads results/*_t4_fp16.jsonl).
For each twin pair (A,B): A's target box = Ta, B's target box = Tb. Classify what the model clicked:
  both_right   : A in Ta and B in Tb
  swapped      : A in Tb and B in Ta   (it finds both objects but assigns them to the wrong instruction)
  one_right    : exactly one of the two clicks is correct (and the pair is not 'swapped')
  same_object  : both clicks inside the same box (Ta or Tb), at least one wrong  -> ignores the relation word
  other        : anything else (clicks elsewhere, or no click)
Writes results/pair_outcomes.csv and prints a table. 'swapped' high with 'both_right' low means the model
distinguishes the two objects but gets the relation backwards."""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results"); a = ap.parse_args()
inside = lambda xy, b: xy is not None and b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3]
rows = []
for p in sorted(glob.glob(os.path.join(a.dir, "*_t4_fp16.jsonl"))):
    model = os.path.basename(p)[:-6]
    pairs = {}
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); pairs.setdefault(r["pair_id"], []).append(r)
    for pid, v in pairs.items():
        if len(v) != 2:
            continue
        A, B = v
        Ta, Tb = A["target_bbox"], B["target_bbox"]
        a_ta, a_tb, b_ta, b_tb = (inside(A["pred_xy"], Ta), inside(A["pred_xy"], Tb),
                                  inside(B["pred_xy"], Ta), inside(B["pred_xy"], Tb))
        if a_ta and b_tb: o = "both_right"
        elif a_tb and b_ta: o = "swapped"
        elif a_ta or b_tb: o = "one_right"
        elif (a_ta and b_ta) or (a_tb and b_tb): o = "same_object"
        else: o = "other"
        # a_ta and b_ta (both on Ta) with A right is 'one_right' above; separate the pure same-object case:
        if o == "one_right" and ((a_ta and b_ta) or (a_tb and b_tb)): o = "same_object"
        rows.append(dict(model=model, primitive=A["primitive"], outcome=o))
df = pd.DataFrame(rows)
order = ["both_right", "swapped", "one_right", "same_object", "other"]
t = (df.groupby(["model", "primitive"]).outcome.value_counts(normalize=True).unstack(fill_value=0)
       .reindex(columns=order, fill_value=0))
t["n_pairs"] = df.groupby(["model", "primitive"]).size()
t.round(3).to_csv(os.path.join(a.dir, "pair_outcomes.csv"))
pd.set_option("display.width", 200, "display.max_rows", 300)
print(t.round(3).to_string())
