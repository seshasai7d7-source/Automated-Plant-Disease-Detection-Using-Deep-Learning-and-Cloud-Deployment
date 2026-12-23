"""Render evaluation charts from the saved CSVs, using only the standard library."""
from pathlib import Path
import csv
from html import escape

out = Path("results")
def svg(width, height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Arial,sans-serif"><rect width="100%" height="100%" fill="#fff"/>']
def text(x,y,s,size=14,color="#173c30",anchor="start"):
    chart.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>')
def save(name):
    (out/name).write_text("\n".join(chart+["</svg>"]),encoding="utf8")

with open(out/"confusion.csv") as f:
    rows=list(csv.reader(f))
chart=svg(1030,840)
text(28,42,"Which conditions did the classifier confuse?",26)
text(28,74,"Rows show actual labels. Columns show predicted class numbers. Shading represents the share of each row.",16)
for i in range(15):
    text(355+i*44,117,i+1,14,anchor="middle")
for i,row in enumerate(rows[1:]):
    label=" ".join(row[0].replace("Pepper__bell","Bell pepper").replace("Tomato__Tomato_","Tomato_").replace("Spider_mites_Two_spotted_spider_mite","Spider mites").replace("YellowLeaf","yellow leaf").replace("_"," ").split())
    y=130+i*44
    text(26,y+26,f"{i+1:02}   {label}",14)
    total=sum(map(int,row[1:]))
    for j,v in enumerate(row[1:]):
        x=333+j*44
        p=int(v)/total
        color="#126247" if i==j else "#be5729"
        chart.append(f'<rect x="{x}" y="{y}" width="42" height="42" fill="{color}" opacity="{.05+.95*p**.5}"/>')
        if int(v):
            text(x+21,y+26,v,14,"#fff" if p>.35 else "#192f29","middle")
text(28,816,"Green cells are correct predictions. Orange cells are errors. Empty cells represent zero images.")
save("confusion.svg")

with open(out/"epochs.csv") as f:
    history=list(csv.DictReader(f))
chart=svg(900,410)
text(30,40,"Classifier training across 30 epochs",24)
for left,keys,title in [(65,["train_loss","validation_loss"],"Cross-entropy loss"),(505,["validation_macro_f1"],"Validation macro F1")]:
    text(left,82,title,17)
    vals=[[float(r[k]) for r in history] for k in keys]
    lo,hi=min(map(min,vals)),max(map(max,vals))
    for j in range(5):
        y=112+j*53
        text(left-8,y+5,f"{hi-(hi-lo)*j/4:.3f}",12,anchor="end")
        chart.append(f'<path stroke="#dfe6e1" d="M{left} {y}h345"/>')
    for i in [1,5,10,15,20,25,30]:
        text(left+345*(i-1)/29,346,i,12,anchor="middle")
    for j,seq in enumerate(vals):
        color=["#156647","#b6481a"][j]
        pts=" ".join(f"{left+345*i/29},{112+212*(hi-v)/max(hi-lo,1e-8)}" for i,v in enumerate(seq))
        chart.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        text(left+155*j,382,keys[j].replace("_"," "),14,color)
save("training.svg")

