import os, glob, torch

print("=== DEBUG weights_only=True ===")
pts = sorted(glob.glob("*.pt"))[:3]
for fp in pts:
    sz = os.path.getsize(fp)
    print("%s (%.1fMB)" % (fp, sz/1048576.0))
    try:
        cd = torch.load(fp, map_location="cpu", weights_only=True)
        if isinstance(cd, dict):
            print("  keys:", list(cd.keys())[:8])
            print("  loss:", cd.get("loss", "NO LOSS"))
        else:
            print("  type:", type(cd))
    except Exception as e:
        print("  ERROR: %s" % e)
