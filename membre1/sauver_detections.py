import sys, json, time, io, contextlib, torch
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO

modele, taille = sys.argv[1], int(sys.argv[2])
if modele not in {"yolo", "rcnn"} or taille not in {320, 640}:
    raise SystemExit("Usage : python membre1/sauver_detections.py yolo|rcnn 320|640")
dev = "cuda" if torch.cuda.is_available() else "cpu"
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO("data/annotations/instances_val2017.json")
ids = json.loads(Path("data/splits.json").read_text())["test"]

if modele == "yolo":
    from ultralytics import YOLO
    m = YOLO("yolo11n.pt")
    mapping = {0: 1, 2: 3, 16: 18}
    def run(img):
        r = m.predict(img, imgsz=taille, conf=0.001, classes=[0, 2, 16], device=dev, verbose=False)[0]
        return [[b[0], b[1], b[2] - b[0], b[3] - b[1], s, mapping[int(c)]]
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
else:
    from torchvision.models import detection as d
    from torchvision.transforms.functional import to_tensor
    w = d.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    m = d.fasterrcnn_resnet50_fpn(weights=w, min_size=taille, max_size=taille,
                                  box_score_thresh=0.001).eval().to(dev)
    def run(img):
        with torch.no_grad():
            out = m([to_tensor(img).to(dev)])[0]
        return [[b[0], b[1], b[2] - b[0], b[3] - b[1], s, c]
                for b, s, c in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist())
                if c in (1, 3, 18)]

first = Image.open(Path("data/test") / gt.loadImgs(ids[0])[0]["file_name"]).convert("RGB")
for _ in range(3):            # échauffement, non compté
    run(first)
if dev == "cuda":
    torch.cuda.synchronize()

resultat = {"model": modele, "size": taille, "device": dev, "images": {}}
for n, i in enumerate(ids, 1):
    img = Image.open(Path("data/test") / gt.loadImgs(i)[0]["file_name"]).convert("RGB")
    t = time.perf_counter()
    dets = run(img)
    if dev == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t) * 1000
    resultat["images"][str(i)] = {"ms": round(ms, 1), "dets": [[round(v, 2) for v in x] for x in dets]}
    if n % 50 == 0:
        print(n, "/", len(ids))

sortie = Path("membre1") / f"detections_{modele}_{taille}.json"
sortie.write_text(json.dumps(resultat), encoding="utf-8")
print("Sauvegardé :", sortie)
