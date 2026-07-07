import json, os

base = "/home/ubuntu/latent_space_reasoning_ext/rv1/checkpoints"
runs = ["rv1-icot-escalate-t1_b6d6","rv1-sp-escalate-t1_b6d6","rv1-fb-escalate-t1_b6d6",
        "rv1-no_latent-escalate-t1_b6d6",
        "rv1-icot-escalate-t2_b8d8","rv1-sp-escalate-t2_b8d8","rv1-fb-escalate-t2_b8d8",
        "rv1-no_latent-escalate-t2_b8d8"]
for r in runs:
    p = os.path.join(base, r, "results.json")
    if not os.path.exists(p):
        print(r, "MISSING"); continue
    d = json.load(open(p))
    pe = d["per_example"]
    # sample a few preds
    sample = pe[:4]
    print(f"\n=== {r} epoch={d.get('epoch')} val_acc={d['val_acc']:.3f} cand_sel={d['candidate_selection_rate']:.3f} n={len(pe)} ===")
    for e in sample:
        print(f"   idx={e['idx']} pred={e['pred']!r} target={e['target']!r} neg={e['neg_target']!r} correct={e['correct']}")
