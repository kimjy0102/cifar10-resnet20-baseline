import os
import re
import torch
import numpy as np

ckpt = torch.load("save_resnet20/model.th", map_location="cpu")
sd = ckpt["state_dict"]

# module. prefix 제거
sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

out_dir = "export_params"
os.makedirs(out_dir, exist_ok=True)

def safe_name(k: str) -> str:
    # 파일명 안전하게
    return re.sub(r"[^0-9a-zA-Z._-]+", "_", k)

for k, v in sd.items():
    # 원하는 것만 필터: conv/bn/linear 관련
    if ("conv" in k) or ("bn" in k) or ("linear" in k):
        # 버퍼 포함 여부는 취향: running_mean/var도 포함하려면 그대로 두면 됨
        npy_path = os.path.join(out_dir, safe_name(k) + ".npy")
        np.save(npy_path, v.cpu().numpy())

x = np.load("export_params/layer1.0.bn1.weight.npy")
print(x.shape, x.dtype)
print(x.flatten()[:20])
