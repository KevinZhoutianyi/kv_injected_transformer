import json, subprocess, os, sys
sys.path.insert(0, "/home/ubuntu/tianyi/reference/latent_space_reasoning/src")

# Generate SP and FB with identical topology params + seed
base = ["python","-m","latent_space_reasoning.datasets.generate_star_graphs",
        "--min_rays","2","--num_rays","4","--min_ray_length","2","--ray_length","4",
        "--exclude","3,4","--num_train","2000","--num_valid","300","--num_test","300","--seed","42"]
env = dict(os.environ, PYTHONPATH="/home/ubuntu/tianyi/reference/latent_space_reasoning/src")
cwd = "/home/ubuntu/tianyi/reference/latent_space_reasoning"
subprocess.run(base+["--output_dir","/tmp/gen_sp"], check=True, env=env, cwd=cwd,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
subprocess.run(base+["--full_bfs","--output_dir","/tmp/gen_fb"], check=True, env=env, cwd=cwd,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

sp = json.load(open("/tmp/gen_sp/star_valid_graph_4_coconut.json"))
fb = json.load(open("/tmp/gen_fb/star_valid_graph_4_coconut.json"))
print("n_sp", len(sp), "n_fb", len(fb))
same_graph = 0
for a,b in zip(sp,fb):
    if (sorted(map(tuple,a["edges"]))==sorted(map(tuple,b["edges"]))
        and a["root"]==b["root"] and a["target"]==b["target"] and a["neg_target"]==b["neg_target"]):
        same_graph+=1
print("identical (edges,root,target,neg) SP vs FB:", same_graph, "/", len(sp))
print("SP[0] neighbor_k:", sp[0]["neighbor_k"])
print("FB[0] neighbor_k:", fb[0]["neighbor_k"])
print("SP[0] target:", sp[0]["target"], "FB[0] target:", fb[0]["target"])
print("SP[0] steps:", sp[0]["steps"])
