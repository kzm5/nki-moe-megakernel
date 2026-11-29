"""Per prompt: first teacher-forced step whose scores differ between two captures, as absolute position (plen + step)."""
import glob, json, os, sys
import torch

a, b = sys.argv[1], sys.argv[2]
out = {}
for f in sorted(glob.glob(f"{a}/tf/tf_p*.pt")):
    nn = os.path.basename(f)[4:-3]
    x = torch.load(f); y = torch.load(f"{b}/tf/tf_p{nn}.pt")
    d = (x["scores"].float() != y["scores"].float()).any(-1).nonzero().flatten()
    if len(d):
        p = int(x["plen"]); s = int(d[0])
        out[nn] = {"plen": p, "first_step": s, "first_pos": p + s, "n_steps": x["scores"].shape[0],
                   "last_pos": p + x["scores"].shape[0] - 1, "n_differ": len(d)}
print(json.dumps(out))
