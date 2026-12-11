import io
import traceback
import zipfile
from pathlib import Path

import torch
from stable_baselines3 import SAC

with zipfile.ZipFile(r"runs\tilted_wiping_diagonal_seed42\final_model.zip", "r") as zf:
    try:
        with zf.open("policy.pth", "r") as f:
            torch.load(f, map_location="cpu", weights_only=False)
        print("ZipExtFile + cpu: OK")
    except Exception as e:
        print("ZipExtFile + cpu: FAILED ->", e)
    try:
        torch.load(
            io.BytesIO(zf.read("policy.pth")), map_location="cuda", weights_only=False
        )
        print("BytesIO + cuda: OK")
    except Exception as e:
        print("BytesIO + cuda: FAILED ->", e)

for dev in ["cpu", "auto"]:
    try:
        m = SAC.load(
            r"runs\tilted_wiping_diagonal_seed42\best\best_model.zip", device=dev
        )
        print("SAC.load OK with device=", dev)
    except Exception:
        print("SAC.load FAILED with device=", dev)
        traceback.print_exc()


run = Path("./runs/tilted_wiping_diagonal_seed42")
for zp in [run / "best" / "best_model.zip", run / "final_model.zip"]:
    print("Checking:", zp, "exists=", zp.exists())
    if not zp.exists():
        continue
    with zipfile.ZipFile(zp, "r") as zf:
        print("  zip crc check:", zf.testzip())
        for name in zf.namelist():
            if name.endswith(".pth"):
                try:
                    torch.load(
                        io.BytesIO(zf.read(name)),
                        map_location="cuda",
                        weights_only=True,
                    )
                    print("  OK:", name)
                except Exception as e:
                    print("  FAILED:", name, "->", e)
