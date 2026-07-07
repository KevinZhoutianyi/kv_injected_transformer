import json, os, glob

base = "/home/ubuntu/latent_space_reasoning_ext/rv1/checkpoints"
rows = []
for d in sorted(glob.glob(base + "/*/results.json")):
    name = os.path.basename(os.path.dirname(d))
    r = json.load(open(d))
    rows.append((name, r.get("epoch"), r.get("condition"), r["val_acc"],
                 r["candidate_selection_rate"], len(r["per_example"])))
print(f"{'run':45s} {'ep':>3} {'cond':>10} {'acc':>7} {'cand':>6} {'n':>4}")
for name, ep, cond, acc, cand, n in rows:
    print(f"{name:45s} {str(ep):>3} {str(cond):>10} {acc:7.3f} {cand:6.3f} {n:>4}")
