import torch

ckpt = torch.load("checkpoints/best.pt", map_location="cpu", weights_only=False)
ckpt.pop("optimizer_state", None)

torch.save(ckpt, "checkpoints/model.pt")
print("Tayyor:", list(ckpt.keys()))