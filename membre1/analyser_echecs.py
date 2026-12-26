"""Extrait dix cas d'erreur ou de réussite fragile à partir des prédictions COCO."""

import csv
import json
import sys
from pathlib import Path

from pycocotools.coco import COCO


CAT_NAMES = {1: "person", 3: "car", 18: "dog"}
IOU_MIN = 0.5
SCORE_MIN = 0.5


def iou_xywh(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def intersection_over_detection(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    inter = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1)) * max(
        0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1)
    )
    return inter / (aw * ah) if aw * ah > 0 else 0.0


def analyze_image(coco, image_id, detections):
    ann_ids = coco.getAnnIds(imgIds=[image_id], catIds=list(CAT_NAMES))
    anns = coco.loadAnns(ann_ids)
    gt = [a for a in anns if not a.get("iscrowd", 0) and not a.get("ignore", 0)]
    crowd = [a for a in anns if a.get("iscrowd", 0)]
    pred_raw = [p for p in detections if p["score"] >= SCORE_MIN]
    pred = [p for p in pred_raw if not any(
        p["category_id"] == area["category_id"]
        and intersection_over_detection(p["bbox"], area["bbox"]) >= IOU_MIN
        for area in crowd
    )]
    candidates = []
    for gi, target in enumerate(gt):
        for pi, detection in enumerate(pred):
            overlap = iou_xywh(target["bbox"], detection["bbox"])
            candidates.append((overlap, gi, pi,
                               target["category_id"] == detection["category_id"]))
    candidates.sort(reverse=True)
    matched_gt, matched_pred, matched_ious, matched_scores = set(), set(), [], []
    for overlap, gi, pi, same_class in candidates:
        if overlap < IOU_MIN:
            break
        if same_class and gi not in matched_gt and pi not in matched_pred:
            matched_gt.add(gi)
            matched_pred.add(pi)
            matched_ious.append(overlap)
            matched_scores.append(pred[pi]["score"])

    fn = len(gt) - len(matched_gt)
    fp = len(pred) - len(matched_pred)
    min_iou = min(matched_ious) if matched_ious else None
    min_conf = min(matched_scores) if matched_scores else None
    fragile = not (fn or fp) and (
        (min_iou is not None and min_iou <= 0.65)
        or (min_conf is not None and min_conf <= 0.65)
    )
    return {
        "image_id": image_id,
        "n_gt": len(gt),
        "n_predictions_score_ge_0_5": len(pred_raw),
        "n_predictions_after_crowd_filter": len(pred),
        "predictions_ignored_as_crowd": len(pred_raw) - len(pred),
        "false_negatives": fn,
        "false_positives": fp,
        "matched": len(matched_gt),
        "min_matched_iou": min_iou if min_iou is not None else "",
        "min_matched_confidence": min_conf if min_conf is not None else "",
        "case_type": "échec" if fn or fp else (
            "réussite fragile" if fragile else "réussite sans fragilité détectée"
        ),
        "description": f"{fn} objet(s) manqué(s), {fp} fausse(s) détection(s)"
        if fn or fp else (
            "aucune erreur au seuil fixé, mais marge de confiance/IoU faible"
            if fragile else "aucune erreur ni marge faible selon les critères automatiques"
        ),
    }


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {"yolo", "rcnn"}:
        raise SystemExit("Usage : python membre1/analyser_echecs.py yolo|rcnn 320|640")
    model, size = sys.argv[1], int(sys.argv[2])
    prediction_file = Path("membre1") / f"detections_{model}_{size}.json"
    if not prediction_file.exists():
        raise FileNotFoundError(f"Prédictions manquantes : {prediction_file}")
    coco = COCO("data/annotations/instances_val2017.json")
    test_ids = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))["test"]
    saved = json.loads(prediction_file.read_text(encoding="utf-8"))["images"]

    rows = []
    for image_id in test_ids:
        raw = saved.get(str(image_id), {}).get("dets", [])
        dets = [
            {"bbox": values[:4], "score": values[4], "category_id": int(values[5])}
            for values in raw if int(values[5]) in CAT_NAMES
        ]
        rows.append(analyze_image(coco, image_id, dets))

    failures = sorted(
        (row for row in rows if row["case_type"] == "échec"),
        key=lambda row: (row["false_negatives"] + row["false_positives"],
                         row["false_negatives"], row["false_positives"]),
        reverse=True,
    )
    fragile = sorted(
        (row for row in rows if row["case_type"] == "réussite fragile"),
        key=lambda row: (
            float(row["min_matched_confidence"])
            if row["min_matched_confidence"] != "" else 1.0
        ),
    )
    selected = failures[:10]
    if len(selected) < 10:
        selected += fragile[:10 - len(selected)]

    output = Path("membre1") / f"analyse_echecs_{model}_{size}.csv"
    fields = ["image_id", "n_gt", "n_predictions_score_ge_0_5",
              "n_predictions_after_crowd_filter", "predictions_ignored_as_crowd", "false_negatives",
              "false_positives", "matched", "min_matched_iou",
              "min_matched_confidence", "case_type", "description"]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"Cas réellement observés : {len(failures)} images avec erreur, "
          f"{len(fragile)} réussites fragiles. Échantillon enregistré : {output}")


if __name__ == "__main__":
    main()
