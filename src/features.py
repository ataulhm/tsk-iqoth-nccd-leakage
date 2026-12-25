"""Step 2: make 224x224 images in three preprocessings and frozen DenseNet121 GAP features (1024-d).

  pad    : pad the shorter side with black to a square, then resize   (main analysis)
  resize : plain resize to 224x224 (aspect ratio distorted)           (ablation)
  crop   : centre-crop to a square of the shorter side, then resize   (ablation; keeps the body's scale)
Writes cache/images_<mode>.npy (uint8, N x 224 x 224 x 3) and cache/features_<mode>.npy (float32, N x 1024).
"""
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch  # noqa: F401  (sets deterministic flags exactly as in our earlier study)
from common import PRETRAINED, DATA, CACHE, OUT, ensure, load_manifest, write_json, Timer

SIZE = 224
# ImageNet mean and standard deviation, the normalisation DenseNet121 was trained with
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# Make one 224 x 224 RGB image. "pad" (main analysis) keeps the aspect ratio by adding black borders,
# so the wide Malignant scans are not stretched; "resize" and "crop" are used only in the ablation (Section 6.5).
def prep(im, mode):
    im = im.convert("RGB")
    w, h = im.size
    if mode == "pad":
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), (0, 0, 0))
        canvas.paste(im, ((s - w) // 2, (s - h) // 2))
        im = canvas
    elif mode == "crop":
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        im = im.crop((l, t, l + s, t + s))
    return np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)


def backbone(device):
    m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if PRETRAINED else None)
    return m.to(device).eval()


def to_input(u8, device):
    x = torch.as_tensor(u8, device=device).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
# Frozen features: output of the last dense block -> ReLU -> global average pooling = 1,024 numbers per image
def extract(model, imgs, device, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        f = model.features(to_input(imgs[i:i + bs], device))
        out.append(F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


if __name__ == "__main__":
    man = load_manifest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure(CACHE)
    model = backbone(device)
    info = {"device": str(device), "torch": torch.__version__, "torchvision": torchvision.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    for mode in ["pad", "resize", "crop"]:
        imgs = np.stack([prep(Image.open(DATA / p), mode) for p in man.path])
        np.save(CACHE / f"images_{mode}.npy", imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        with Timer() as t:
            feats = extract(model, imgs, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
        np.save(CACHE / f"features_{mode}.npy", feats)
        info[f"extract_seconds_{mode}"] = round(t.s, 3)
        info[f"ms_per_1k_images_{mode}"] = round(1000 * t.s / len(imgs) * 1000, 1)
        print(mode, imgs.shape, feats.shape, f"{t.s:.1f}s")
    write_json(info, OUT / "audit" / "features_info.json")
