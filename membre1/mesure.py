import sys, time, csv, psutil, torch
from pathlib import Path
from PIL import Image

modele, taille = sys.argv[1], int(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "cpu"
imgs = [Image.open(p).convert("RGB") for p in sorted(Path("data/dev").glob("*.jpg"))]
proc = psutil.Process()

if modele == "yolo":
    from ultralytics import YOLO
    m = YOLO("yolo11n.pt")
    def run(img):
        r = m.predict(img, imgsz=taille, conf=0.5, classes=[0, 2, 16], device=dev, verbose=False)[0]
        return len(r.boxes)
else:
    from torchvision.models import detection as d
    from torchvision.transforms.functional import to_tensor
    w = d.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    m = d.fasterrcnn_resnet50_fpn(weights=w, min_size=taille, max_size=taille).eval().to(dev)
    def run(img):
        with torch.no_grad():
            out = m([to_tensor(img).to(dev)])[0]
        return sum(1 for s, l in zip(out["scores"].tolist(), out["labels"].tolist())
                   if s >= 0.5 and l in (1, 3, 18))

for img in imgs[:5]:          # échauffement, non compté
    run(img)

temps, pic = [], 0
for img in imgs:
    t = time.perf_counter()
    run(img)
    if dev == "cuda":
        torch.cuda.synchronize()
    temps.append((time.perf_counter() - t) * 1000)
    pic = max(pic, proc.memory_info().rss / 1e6)

moy = sum(temps) / len(temps)
gpu = torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0
ligne = [modele, taille, dev, round(moy, 1), round(1000 / moy, 1), round(pic), round(gpu)]
print(ligne)
with open("resultats.csv", "a", newline="") as f:
    csv.writer(f).writerow(ligne)