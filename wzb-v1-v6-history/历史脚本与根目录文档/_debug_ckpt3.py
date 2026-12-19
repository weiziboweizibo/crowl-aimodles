import os, sys, glob, torch

sys.path.insert(0, "/REDACTED_HOME/minimind-o-master")

ckpt_dir = "/REDACTED_HOME/minimind-o-master/checkpoints_v52_04b_textonly"
idx = "/tmp/_ckpt_index_v52.json"

# Check cache first
if os.path.exists(idx):
    import time
    if time.time() - os.path.getmtime(idx) < 300:
        print("USING CACHE")
        print(open(idx).read())
        exit()

print("BUILDING INDEX...")
cks = []
for fp in sorted(glob.glob(os.path.join(ckpt_dir, "*.pt"))):
    try:
        sz = os.path.getsize(fp)
        if sz < 1048576: continue
        mt = os.path.getmtime(fp)
        cd = torch.load(fp, map_location="cpu", weights_only=False)
        lv = cd.get("loss", float("inf"))
        cks.append((os.path.basename(fp), sz, mt, lv))
        print("  OK: %s loss=%s" % (os.path.basename(fp), lv), flush=True)
    except Exception as e:
        print("  FAIL: %s err=%s" % (os.path.basename(fp), e), flush=True)

cks.sort(key=lambda x: x[3])
lines = ["|".join([n, str(s), str(m), str(l)]) for n, s, m, l in cks]
out = "\n".join(lines)
open(idx, "w").write(out)
print("\nRESULT (%d items):" % len(cks))
print(out)
