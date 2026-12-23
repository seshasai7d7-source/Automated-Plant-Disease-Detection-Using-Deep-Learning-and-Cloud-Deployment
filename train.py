"""Run from the repository root with plant.zip from Kaggle."""
import os
os.environ.setdefault("TORCH_HOME", ".cache")
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image
from leaf import backbone, pixels, tensor, load, predict, display

SEED = 42
out = Path("results")
out.mkdir(exist_ok=True)
torch.manual_seed(SEED)
torch.set_num_threads(4)
rng = np.random.default_rng(SEED)
archive = zipfile.ZipFile("plant.zip")
rows = {}
skipped = 0
for path in archive.namelist():
    if not path.lower().endswith((".jpg", ".png", ".jpeg")):
        continue
    label = path.split("/")[-2]
    raw = archive.read(path)
    key = hashlib.sha256(raw).hexdigest()
    if key in rows:
        if rows[key][0] != label:
            raise ValueError("Conflicting labels for identical image")
        skipped += 1
        continue
    rows[key] = (label, path)
counts = Counter(v[0] for v in rows.values())
labels = sorted(counts)
print(counts, "duplicates", skipped, flush=True)
assert len(labels) == 15
manifest = []
for label in labels:
    keys = sorted(k for k, v in rows.items() if v[0] == label)
    rng.shuffle(keys)
    for i, k in enumerate(keys):
        split = "train" if i < round(.7*len(keys)) else "val" if i < round(.85*len(keys)) else "test"
        manifest.append((k, label, split, rows[k][1]))
with open(out/"split.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["sha256", "class", "split", "file"])
    writer.writerows(manifest)
y = torch.tensor([labels.index(r[1]) for r in manifest])
tr, va, te = [torch.tensor([r[2] == s for r in manifest]) for s in ("train","val","test")]
net = backbone(True).to(memory_format=torch.channels_last)
def read(path):
    with Image.open(io.BytesIO(archive.read(path))) as img:
        return pixels(img)
cache = Path(".cache") / ("v1-" + hashlib.sha256((out/"split.csv").read_bytes()).hexdigest()[:16] + ".npz")
cache.parent.mkdir(exist_ok=True)
if not cache.exists():
    features, colors = [], []
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(manifest), 64):
            a = np.stack([read(r[3]) for r in manifest[i:i+64]])
            b = a[:,::4,::4].astype(np.float32)
            colors.append(np.concatenate([b.mean((1,2)), b.std((1,2))], axis=1))
            features.append(net(tensor(a)).mean((2,3)).numpy())
            if i % 1024 == 0:
                print(i, round(time.perf_counter()-start,1), flush=True)
    np.savez(cache, cnn=np.concatenate(features), rgb=np.concatenate(colors))
data = np.load(cache)
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

x = torch.tensor(data["cnn"])
mean, sd = x[tr].mean(0), x[tr].std(0).clamp_min(.001)
z = (x-mean)/sd
model = torch.nn.Linear(x.shape[1], len(labels))
optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
best = -1
history = []
train_idx = torch.where(tr)[0]
for epoch in range(1, 31):
    for batch in train_idx[torch.randperm(len(train_idx))].split(128):
        loss = torch.nn.functional.cross_entropy(model(z[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        scores = model(z[va])
        f1 = f1_score(y[va], scores.argmax(1), average="macro")
        history.append([epoch, float(torch.nn.functional.cross_entropy(model(z[tr]),y[tr])), float(torch.nn.functional.cross_entropy(scores,y[va])), float(f1)])
        if f1 > best:
            best, selected = f1, epoch
            w = model.weight/sd
            linear = {"weight":w.clone(), "bias":model.bias-w@mean}
with open(out/"epochs.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch","train_loss","validation_loss","validation_macro_f1"])
    writer.writerows(history)
model.load_state_dict(linear)
with torch.no_grad():
    prob = model(x).softmax(1)
conf, pred = prob.max(1)
# First threshold giving >= 95% validation accuracy with >= half retained.
threshold = .95
for t in np.arange(.5, .96, .05):
    keep = va & (conf >= t)
    if keep.sum() >= va.sum()/2 and (pred[keep]==y[keep]).float().mean() >= .95:
        threshold = round(float(t),2)
        break
torch.save(dict(features=net.state_dict(), linear=linear, labels=labels, threshold=threshold), "model.pt")
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
base.fit(data["rgb"][tr.numpy()], y[tr].numpy())
baseline = base.predict(data["rgb"][te.numpy()])
def report(p):
    return classification_report(y[te].numpy(),p,target_names=labels,output_dict=True,zero_division=0)
cm = confusion_matrix(y[te],pred[te])
with open(out/"confusion.csv","w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["actual / predicted",*labels])
    writer.writerows([[label,*row] for label,row in zip(labels,cm)])
with open(out/"predictions.csv","w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["sha256","truth","prediction","score"])
    for i in torch.where(te)[0].tolist():
        writer.writerow([manifest[i][0],labels[y[i]],labels[pred[i]],float(conf[i])])
bundle = load()
duration = []
ids = torch.where(te)[0].numpy()
for i in rng.choice(ids,51,replace=False):
    raw = archive.read(manifest[i][3])
    start = time.perf_counter()
    label, score, overlay = predict(bundle,Image.open(io.BytesIO(raw)))
    duration.append((time.perf_counter()-start)*1000)
    assert label == labels[pred[i]]
for matched in [True,False]:
    candidates = torch.where(te & ((pred==y)==matched))[0]
    if len(candidates):
        i = int(candidates[0])
        a = read(manifest[i][3])
        overlay = predict(bundle, Image.fromarray(a))[2]
        pair = Image.new("RGB",(320,160))
        pair.paste(Image.fromarray(a))
        pair.paste(overlay,(160,0))
        pair.save(out/("correct.png" if matched else "error.png"))
        print("Heatmap",manifest[i][0],labels[y[i]],labels[pred[i]])
accepted = te & (conf>=threshold)
summary = dict(seed=SEED,duplicates=skipped,train=int(tr.sum()),validation=int(va.sum()),test=int(te.sum()),
               epoch=selected,validation_macro_f1=float(best),threshold=threshold,
               accepted=int(accepted.sum()),accepted_correct=int((accepted & (pred==y)).sum()),
               latency_ms=np.percentile(duration[1:],[50,95]).tolist(),
               correct=int((te & (y==pred)).sum()),baseline=report(baseline),cnn=report(pred[te].numpy()))
(out/"metrics.json").write_text(json.dumps(summary,indent=2))
print({k:v for k,v in summary.items() if k not in ["baseline","cnn"]},summary["cnn"]["accuracy"])

