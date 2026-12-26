import sys, time, csv, json, math, os, platform, statistics, psutil, torch
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO

modele, taille = sys.argv[1], int(sys.argv[2])
if modele not in {"yolo", "rcnn"} or taille not in {320, 640}:
    raise SystemExit("Usage : python membre1/mesure.py yolo|rcnn 320|640")
dev = "cuda" if torch.cuda.is_available() else "cpu"
data = Path("data")
with open(data / "splits.json", encoding="utf-8") as f:
    dev_ids = json.load(f)["dev"]
gt = COCO(str(data / "annotations" / "instances_val2017.json"))
imgs = [
    Image.open(data / "dev" / gt.loadImgs(image_id)[0]["file_name"]).convert("RGB")
    for image_id in dev_ids
]
if not imgs:
    raise ValueError("Aucune image de développement n'est référencée dans splits.json.")
proc = psutil.Process()
materiel = {
    "systeme": platform.platform(),
    "processeur": platform.processor() or "non renseigné par le conteneur",
    "cpu_logiques": os.cpu_count(),
    "ram_totale_mb": round(psutil.virtual_memory().total / 1e6),
    "device_inference": dev,
    "torch": torch.__version__,
}
if dev == "cuda":
    materiel["gpu"] = torch.cuda.get_device_name(0)
Path("materiel.json").write_text(json.dumps(materiel, indent=2), encoding="utf-8")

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

if dev == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

temps, pic = [], 0
for img in imgs:
    t = time.perf_counter()
    run(img)
    if dev == "cuda":
        torch.cuda.synchronize()
    temps.append((time.perf_counter() - t) * 1000)
    pic = max(pic, proc.memory_info().rss / 1e6)

moy = sum(temps) / len(temps)
mediane = statistics.median(temps)
p90 = sorted(temps)[math.ceil(0.9 * len(temps)) - 1]
gpu = torch.cuda.max_memory_allocated() / 1e6 if dev == "cuda" else 0
ligne = [modele, taille, dev, round(moy, 1), round(mediane, 1), round(p90, 1),
         round(1000 / moy, 1), round(pic), round(gpu)]
print(ligne)
sortie = Path("resultats_temps.csv")
colonnes = ["modele", "taille", "device", "moyenne_ms", "mediane_ms", "p90_ms",
            "images_par_seconde", "ram_pic_mb", "vram_pic_mb"]
anciens = []
if sortie.exists() and sortie.stat().st_size:
    with open(sortie, newline="", encoding="utf-8") as f:
        anciens = [row for row in csv.DictReader(f)
                   if (row["modele"], row["taille"]) != (modele, str(taille))]
nouvelle_ligne = dict(zip(colonnes, ligne))
with open(sortie, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(colonnes)
    writer.writerows([[row[column] for column in colonnes] for row in anciens])
    writer.writerow(ligne)
