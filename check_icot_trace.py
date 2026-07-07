import json

base = "/home/ubuntu/tianyi/reference/latent_space_reasoning/experiments/B_star_graph/9_starfb_llama1b/data/escalate_t1_b6d6"
sp = json.load(open(f"{base}/eval_sp/star_valid_graph_6_coconut.json"))
fb = json.load(open(f"{base}/eval_fb/star_valid_graph_6_coconut.json"))
print("n_sp", len(sp), "n_fb", len(fb))

# Fair-comparison check: same graphs, differ only in neighbor_k
same_graph = 0
for a, b in zip(sp, fb):
    if (sorted(map(tuple, a["edges"])) == sorted(map(tuple, b["edges"]))
            and a["root"] == b["root"] and a["target"] == b["target"]
            and a["neg_target"] == b["neg_target"]):
        same_graph += 1
print("SP vs FB identical graph (edges,root,target,neg):", same_graph, "/", len(sp))

# iCoT trace correctness on SP: neighbor_k[k][0] should be answer-path;
# neighbor_k[depth][0] should equal target. And the trace root->...->target must
# be a genuine edge-connected path.
edgeset = None
n_tip_is_target = 0
n_path_connected = 0
n_depth_mismatch = 0
for s in sp:
    depth = len(s["steps"])
    edges = set(map(tuple, s["edges"]))
    # tip check
    tip = s["neighbor_k"][str(depth)][0]
    if tip == s["target"]:
        n_tip_is_target += 1
    # full path connectivity: root, nk1[0], nk2[0], ..., target
    path = [s["root"]] + [s["neighbor_k"][str(k)][0] for k in range(1, depth + 1)]
    ok = all((path[i], path[i+1]) in edges for i in range(len(path) - 1))
    if ok:
        n_path_connected += 1
    # depth vs number of neighbor_k keys (excluding "0")
    nk_depths = max(int(k) for k in s["neighbor_k"])
    if nk_depths != depth:
        n_depth_mismatch += 1

print(f"tip==target: {n_tip_is_target}/{len(sp)}")
print(f"root->nk[k][0]->...->target edge-connected: {n_path_connected}/{len(sp)}")
print(f"depth != max(neighbor_k key): {n_depth_mismatch}/{len(sp)}")

# depth distribution in the eval set (this is a FIXED-topology eval b=6 d=6? or mixed?)
from collections import Counter
print("SP eval depth dist:", Counter(len(s["steps"]) for s in sp))
print("SP eval #rays dist:", Counter(len(s["neighbor_k"]) - 1 if False else None for s in sp) if False else "")
# rays = number of nodes at depth 1 in FB
print("FB eval #rays (nodes at depth1) dist:", Counter(len(b["neighbor_k"]["1"]) for b in fb))
print("Example SP[0] neighbor_k:", sp[0]["neighbor_k"])
print("Example FB[0] neighbor_k depth1:", fb[0]["neighbor_k"]["1"], "target", fb[0]["target"])
