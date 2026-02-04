import torch

ckpt = torch.load("save_resnet20/model.th")
print(type(ckpt))
print(ckpt.keys())

sd = ckpt['state_dict']
print(list(sd.keys())[:20])

for k, v in sd.items():
    print(k, tuple(v.shape), v.dtype)
