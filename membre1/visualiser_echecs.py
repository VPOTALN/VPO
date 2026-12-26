"""Crée des superpositions GT/prédictions pour l'inspection visuelle des cas."""

import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from pycocotools.coco import COCO


NAMES = {1: "person", 3: "car", 18: "dog"}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {"yolo", "rcnn"}:
        raise SystemExit("Usage : python membre1/visualiser_echecs.py yolo|rcnn 320|640")
    model, size = sys.argv[1], int(sys.argv[2])
    analysis = Path("membre1") / f"analyse_echecs_{model}_{size}.csv"
    prediction_file = Path("membre1") / f"detections_{model}_{size}.json"
    coco = COCO("data/annotations/instances_val2017.json")
    saved = json.loads(prediction_file.read_text(encoding="utf-8"))["images"]
    output_dir = Path("data") / f"inspection_echecs_{model}_{size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with analysis.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        image_id = int(row["image_id"])
        info = coco.loadImgs(image_id)[0]
        image = Image.open(Path("data/test") / info["file_name"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[image_id], catIds=list(NAMES), iscrowd=False))
        for ann in anns:
            x, y, w, h = ann["bbox"]
            draw.rectangle((x, y, x + w, y + h), outline="#00ff00", width=3)
            draw.text((x, max(0, y - 13)), f"GT {NAMES[ann['category_id']]}",
                      fill="#00ff00", stroke_width=2, stroke_fill="black")
        for det in saved.get(str(image_id), {}).get("dets", []):
            x, y, w, h, score, category = det
            if score < 0.5 or int(category) not in NAMES:
                continue
            draw.rectangle((x, y, x + w, y + h), outline="#ff3030", width=3)
            draw.text((x, min(image.height - 12, y + 2)),
                      f"P {NAMES[int(category)]} {score:.2f}",
                      fill="#ff3030", stroke_width=2, stroke_fill="black")
        image.save(output_dir / info["file_name"], quality=92)
    print(f"Superpositions enregistrées dans {output_dir} ({len(rows)} images).")


if __name__ == "__main__":
    main()
