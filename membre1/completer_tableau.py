"""Joint les AP50, latences et effectifs d'annotations du test COCO."""

import csv
import importlib.metadata
import json
from pathlib import Path

import torch
from pycocotools.coco import COCO


ROOT = Path("data")
splits = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
test_ids = splits["test"]
coco = COCO(str(ROOT / "annotations" / "instances_val2017.json"))
category_ids = {"person": 1, "car": 3, "dog": 18}

with open("membre1/ap_test.csv", newline="", encoding="utf-8") as f:
    ap_rows = list(csv.DictReader(f))
ap_by_config = {(row["modele"], row["taille"]): row for row in ap_rows}
ap_rows = list(ap_by_config.values())
with open("resultats_temps.csv", newline="", encoding="utf-8") as f:
    time_rows = list(csv.DictReader(f))
times = {(row["modele"], row["taille"]): row for row in time_rows}

support = {}
for name, category_id in category_ids.items():
    ann_ids = coco.getAnnIds(imgIds=test_ids, catIds=[category_id], iscrowd=False)
    anns = coco.loadAnns(ann_ids)
    support[name] = {
        "images": len({ann["image_id"] for ann in anns}),
        "instances": len(anns),
    }

fields = ["modele", "taille", "n_images_test"]
for name in category_ids:
    fields += [f"images_{name}", f"instances_{name}", f"ap50_{name}"]
fields += ["ap50_macro", "moyenne_ms", "mediane_ms", "p90_ms", "ram_pic_mb", "vram_pic_mb"]
output = Path("resultats_detail.csv")
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for ap in ap_rows:
        row = {"modele": ap["modele"], "taille": ap["taille"], "n_images_test": len(test_ids)}
        for name in category_ids:
            row[f"images_{name}"] = support[name]["images"]
            row[f"instances_{name}"] = support[name]["instances"]
            row[f"ap50_{name}"] = ap[f"ap50_{name}"]
        row["ap50_macro"] = ap["ap50_macro"]
        measured = times[(ap["modele"], ap["taille"])]
        for column in ("moyenne_ms", "mediane_ms", "p90_ms", "ram_pic_mb", "vram_pic_mb"):
            source = {"moyenne_ms": "moyenne_ms", "mediane_ms": "mediane_ms",
                      "p90_ms": "p90_ms", "ram_pic_mb": "ram_pic_mb",
                      "vram_pic_mb": "vram_pic_mb"}[column]
            row[column] = measured[source]
        writer.writerow(row)

# platform.processor() est vide dans certains conteneurs WSL ; récupère le nom
# exposé dans /proc/cpuinfo pour documenter le matériel hôte.
hardware_path = Path("materiel.json")
hardware = json.loads(hardware_path.read_text(encoding="utf-8")) if hardware_path.exists() else {}
try:
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    model_line = next(line for line in cpuinfo.splitlines() if line.lower().startswith("model name"))
    hardware["processeur"] = model_line.split(":", 1)[1].strip()
except (OSError, StopIteration):
    pass
hardware["torch"] = torch.__version__
hardware["torch_cuda"] = torch.version.cuda
hardware["torchvision"] = importlib.metadata.version("torchvision")
hardware["ultralytics"] = importlib.metadata.version("ultralytics")
hardware_path.write_text(json.dumps(hardware, indent=2), encoding="utf-8")
print(f"Tableau récapitulatif : {output}")
print(json.dumps(support, indent=2))
