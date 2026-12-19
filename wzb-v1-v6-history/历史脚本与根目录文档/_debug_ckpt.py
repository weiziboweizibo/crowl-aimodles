import os, glob, torch

print("=== DEBUG ===")
print("CWD:", os.getcwd())
pts = sorted(glob.glob("*.pt"))
print("Found %d .pt files" % len(pts))
for fp in pts[:3]:
    sz = os.path.getsize(fp)
    print("  %s (%.1fMB)" % (fp, sz/1048576.0))
    try:
        cd = torch.load(fp, map_location="cpu", weights_only=False)
        print("    keys:", list(cd.keys())[:5])
        print("    loss:", cd.get("loss", "NO LOSS KEY"))
    except Exception as e:
        print("    ERROR: %s" % e)
