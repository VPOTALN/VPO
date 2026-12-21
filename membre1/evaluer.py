import sys, json, csv, io, contextlib, torch
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

modele, taille = sys.argv[1], int(sys.argv[2])
dev = "cuda" if torch.cuda.is_available() else "cpu"
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO("data/annotations/instances_val2017.json")
ids = json.loads(Path("data/splits.json").read_text())["test"]
CATS = {1: "person", 3: "car", 18: "dog"}
dets = []

if modele == "yolo":
    from ultralytics import YOLO
    m = YOLO("yolo11n.pt")
    mapping = {0: 1, 2: 3, 16: 18}
    for i in ids:
        p = Path("data/test") / gt.loadImgs(i)[0]["file_name"]
        r = m.predict(p, imgsz=taille, conf=0.001, classes=[0, 2, 16], device=dev, verbose=False)[0]
        for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets.append({"image_id": i, "category_id": mapping[int(c)], "score": s,
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
else:
    from torchvision.models import detection as d
    from torchvision.transforms.functional import to_tensor
    w = d.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    m = d.fasterrcnn_resnet50_fpn(weights=w, min_size=taille, max_size=taille,
                                  box_score_thresh=0.001).eval().to(dev)
    for i in ids:
        p = Path("data/test") / gt.loadImgs(i)[0]["file_name"]
        with torch.no_grad():
            out = m([to_tensor(Image.open(p).convert("RGB")).to(dev)])[0]
        for b, s, c in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
            if c in CATS:
                dets.append({"image_id": i, "category_id": c, "score": s,
                             "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})

aps = {}
for c, nom in CATS.items():
    cat_dets = [x for x in dets if x["category_id"] == c]
    if not cat_dets:
        aps[nom] = 0.0
        continue
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, gt.loadRes(cat_dets), "bbox")
        E.params.imgIds, E.params.catIds = ids, [c]
        E.evaluate(); E.accumulate(); E.summarize()
    aps[nom] = max(E.stats[1], 0.0)

moy = sum(aps.values()) / 3
ligne = [modele, taille, round(aps["person"], 3), round(aps["car"], 3), round(aps["dog"], 3), round(moy, 3)]
print(ligne)
with open("ap.csv", "a", newline="") as f:
    csv.writer(f).writerow(ligne)