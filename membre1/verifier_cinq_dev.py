"""Contrôle V47 : cinq images de développement, catégories et annotations.

Produit un CSV de contrôle et des images superposées pour vérifier visuellement
que les boîtes de référence correspondent aux images et aux catégories.
Lecture directe du JSON COCO pour fonctionner même sans pycocotools.
"""

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


DATA = Path("data")
CATEGORIES = {1: "person", 3: "car", 18: "dog"}
COLORS = {1: "#00a000", 3: "#0060ff", 18: "#ff8000"}
N_IMAGES = 5


def main():
    splits = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))
    dev_ids = splits["dev"][:N_IMAGES]
    coco = json.loads(
        (DATA / "annotations" / "instances_val2017.json").read_text(encoding="utf-8")
    )
    images_by_id = {image["id"]: image for image in coco["images"]}
    annotations_by_image = {}
    for annotation in coco["annotations"]:
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)
    output_dir = DATA / "inspection_cinq_dev"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for image_id in dev_ids:
        info = images_by_id[image_id]
        image_path = DATA / "dev" / info["file_name"]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        anns = [
            ann for ann in annotations_by_image.get(image_id, [])
            if ann["category_id"] in CATEGORIES and not ann.get("iscrowd", 0)
        ]
        draw = ImageDraw.Draw(image)
        counts = {name: 0 for name in CATEGORIES.values()}
        valid = True
        problems = []
        for ann in anns:
            if ann["image_id"] != image_id:
                valid = False
                problems.append(f"annotation {ann['id']} liée à une autre image")
                continue
            category_id = ann["category_id"]
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                valid = False
                problems.append(f"boîte vide pour annotation {ann['id']}")
            if x < 0 or y < 0 or x + w > width or y + h > height:
                valid = False
                problems.append(f"boîte hors image pour annotation {ann['id']}")
            name = CATEGORIES[category_id]
            counts[name] += 1
            draw.rectangle((x, y, x + w, y + h), outline=COLORS[category_id], width=3)
            draw.text((x, max(0, y - 13)), f"{name} #{ann['id']}",
                      fill=COLORS[category_id], stroke_width=2, stroke_fill="white")

        if not anns:
            valid = False
            problems.append("aucune annotation des classes étudiées")
        draw.rectangle((0, 0, width - 1, 18), fill="white")
        draw.text((4, 3), f"COCO {image_id} | {info['file_name']} | {width}x{height}",
                  fill="black")
        overlay = output_dir / info["file_name"]
        image.save(overlay, quality=92)
        rows.append({
            "image_id": image_id,
            "fichier": info["file_name"],
            "largeur": width,
            "hauteur": height,
            "annotations": len(anns),
            "person": counts["person"],
            "car": counts["car"],
            "dog": counts["dog"],
            "categories_ok": all(ann["category_id"] in CATEGORIES for ann in anns),
            "association_ok": valid,
            "problemes": "; ".join(problems),
            "superposition": str(overlay),
        })

    csv_path = Path("membre1") / "controle_cinq_dev.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Contrôle des {len(rows)} images : {csv_path}")
    print(f"Superpositions : {output_dir}")


if __name__ == "__main__":
    main()
