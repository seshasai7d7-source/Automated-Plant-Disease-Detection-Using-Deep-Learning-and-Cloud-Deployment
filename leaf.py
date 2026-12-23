"""Shared image transformation, classifier and class activation map."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SIZE = 160
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def pixels(image):
    if image.width * image.height > 16_000_000:
        raise ValueError("Please use an image under 16 megapixels.")
    img = ImageOps.exif_transpose(image).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.array(img)


def tensor(array):
    return torch.from_numpy((array.astype(np.float32) / 255 - MEAN) / STD).movedim(-1, -3)


def backbone(pretrained=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    return mobilenet_v3_small(weights=weights).features.eval()


def load():
    torch.set_num_threads(2)
    data = torch.load(ROOT / "model.pt", map_location="cpu", weights_only=True)
    net = backbone()
    net.load_state_dict(data["features"])
    head = nn.Linear(576, len(data["labels"]))
    head.load_state_dict(data["linear"])
    return net, head.eval(), data["labels"], data["threshold"]


def predict(bundle, image):
    net, head, labels, threshold = bundle
    rgb = pixels(image)
    with torch.no_grad():
        features = net(tensor(rgb)[None])
    features.requires_grad_()
    scores = head(features.mean((2, 3)))[0]
    idx = scores.argmax().item()
    confidence = scores.detach().softmax(0)[idx].item()
    gradient = torch.autograd.grad(scores[idx], features)[0]
    heat = (features.detach() * gradient.mean((2, 3), keepdim=True)).sum(1).relu()[0]
    heat = (heat / heat.max().clamp_min(1e-8)).numpy()
    mask = Image.fromarray(np.uint8(heat * 190)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    overlay = Image.composite(Image.new("RGB", (SIZE, SIZE), "#ff612b"), Image.fromarray(rgb), mask)
    return labels[idx], confidence, overlay


def display(label):
    name = label.replace("Pepper__bell", "Bell pepper").replace("Tomato__Tomato_", "Tomato_")
    name = name.replace("YellowLeaf", "Yellow leaf").replace("Spider_mites_Two_spotted_spider_mite", "Spider mites")
    return " ".join(name.replace("_", " ").split())

