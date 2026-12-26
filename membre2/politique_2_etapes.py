"""Extension V47 : YOLO rapide, puis Faster R-CNN pour les cas incertains.

Usage depuis la racine du dépôt : python membre2/politique_2_etapes.py
Le seuil de routage est fixé sur les 100 images de développement selon un
budget de 25 % ; les annotations du test ne servent pas à choisir ce seuil.
"""

import contextlib
import io
import json
import math
import statistics
import time
from pathlib import Path

import psutil
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ROOT = Path("data")
ANNOTATIONS = ROOT / "annotations" / "instances_val2017.json"
SPLITS = ROOT / "splits.json"
FAST_SIZE = 320
SLOW_SIZE = 640
ROUTE_BUDGET = 0.25
CATEGORIES = {1: "person", 3: "car", 18: "dog"}
YOLO_TO_COCO = {0: 1, 2: 3, 16: 18}


def load_models(device):
    from ultralytics import YOLO
    from torchvision.models import detection
    from torchvision.transforms.functional import to_tensor

    fast = YOLO("yolo11n.pt")
    weights = detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    slow = detection.fasterrcnn_resnet50_fpn(
        weights=weights, min_size=SLOW_SIZE, max_size=SLOW_SIZE,
        box_score_thresh=0.001,
    ).eval().to(device)
    return fast, slow, to_tensor


def predict_fast(model, image, device):
    result = model.predict(
        image, imgsz=FAST_SIZE, conf=0.001, classes=[0, 2, 16],
        device=device, verbose=False,
    )[0]
    predictions = []
    for box, score, label in zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
        result.boxes.cls.tolist(),
    ):
        x1, y1, x2, y2 = box
        predictions.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": float(score),
            "category_id": YOLO_TO_COCO[int(label)],
        })
    return predictions


def predict_slow(model, to_tensor, image, device):
    tensor = to_tensor(image).to(device)
    with torch.no_grad():
        output = model([tensor])[0]
    predictions = []
    for box, score, label in zip(
        output["boxes"].tolist(), output["scores"].tolist(),
        output["labels"].tolist(),
    ):
        if label not in CATEGORIES:
            continue
        x1, y1, x2, y2 = box
        predictions.append({
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": float(score),
            "category_id": int(label),
        })
    return predictions


def evaluate(coco, image_ids, predictions):
    if not predictions:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        results = coco.loadRes(predictions)
        evaluator = COCOeval(coco, results, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.params.catIds = list(CATEGORIES)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    # stats[1] = AP à IoU 0,50 ; stats[0] est l'AP moyennée de 0,50 à 0,95.
    return max(float(evaluator.stats[1]), 0.0)


def main():
    if not ANNOTATIONS.exists() or not SPLITS.exists():
        raise FileNotFoundError(
            "Données COCO absentes. Exécute d'abord membre1/preparer_donnees.py."
        )
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ANNOTATIONS))
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    dev_ids, test_ids = splits["dev"], splits["test"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast_model, slow_model, to_tensor = load_models(device)

    # Échauffement des deux réseaux sur une image de développement, non compté.
    warm_info = coco.loadImgs(dev_ids[0])[0]
    warm_image = Image.open(ROOT / "dev" / warm_info["file_name"]).convert("RGB")
    for _ in range(5):
        predict_fast(fast_model, warm_image, device)
    for _ in range(3):
        predict_slow(slow_model, to_tensor, warm_image, device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    process = psutil.Process()
    peak_rss_mb = process.memory_info().rss / 1e6

    fast_by_id, uncertainty = {}, {}
    fast_ms = {}
    # Passe rapide sur le développement et le test. Les prédictions lentes ne
    # sont calculées ensuite que pour les cas routés.
    for split_name, image_ids in (("dev", dev_ids), ("test", test_ids)):
        for image_id in image_ids:
            info = coco.loadImgs(image_id)[0]
            path = ROOT / split_name / info["file_name"]
            image = Image.open(path).convert("RGB")
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = predict_fast(fast_model, image, device)
            if device == "cuda":
                torch.cuda.synchronize()
            fast_ms[image_id] = (time.perf_counter() - start) * 1000
            peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / 1e6)
            for prediction in predictions:
                prediction["image_id"] = image_id
            fast_by_id[image_id] = predictions
            # Un score faible (ou aucune détection) signifie « incertain ».
            uncertainty[image_id] = max(
                (prediction["score"] for prediction in predictions), default=0.0
            )

    # Seuil déterminé uniquement sur le développement. Tri stable par ID pour
    # rendre le budget reproductible en cas d'égalité de confiance.
    n_route = max(1, math.ceil(ROUTE_BUDGET * len(dev_ids)))
    routed_dev = set(sorted(dev_ids, key=lambda i: (uncertainty[i], i))[:n_route])
    threshold = max(uncertainty[i] for i in routed_dev)
    # En test, application du seuil fixé ; aucune annotation test n'intervient.
    routed_test = {i for i in test_ids if uncertainty[i] <= threshold}

    def combined_predictions(image_ids, routed_ids):
        nonlocal peak_rss_mb
        output, slow_times = [], {}
        for image_id in image_ids:
            if image_id not in routed_ids:
                output.extend(fast_by_id[image_id])
                continue
            info = coco.loadImgs(image_id)[0]
            image = Image.open(ROOT / ("dev" if image_id in dev_ids else "test") /
                               info["file_name"]).convert("RGB")
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = predict_slow(slow_model, to_tensor, image, device)
            if device == "cuda":
                torch.cuda.synchronize()
            slow_times[image_id] = (time.perf_counter() - start) * 1000
            peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / 1e6)
            for prediction in predictions:
                prediction["image_id"] = image_id
            output.extend(predictions)
        return output, slow_times

    dev_combined, dev_slow_ms = combined_predictions(dev_ids, routed_dev)
    test_combined, test_slow_ms = combined_predictions(test_ids, routed_test)

    report = {
        "policy": "YOLO11n-320; route uncertain images to FasterRCNN-640",
        "device": device,
        "peak_process_rss_mb": round(peak_rss_mb, 1),
        "peak_cuda_allocated_mb": round(
            torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0, 1
        ),
        "route_budget_validation": ROUTE_BUDGET,
        "uncertainty_threshold_from_validation": threshold,
        "validation": {
            "routed_images": len(routed_dev),
            "route_fraction": len(routed_dev) / len(dev_ids),
            "ap50_fast_only": evaluate(coco, dev_ids,
                [p for i in dev_ids for p in fast_by_id[i]]),
            "ap50_two_stage": evaluate(coco, dev_ids, dev_combined),
            "mean_latency_ms_two_stage": sum(
                fast_ms[i] + dev_slow_ms.get(i, 0.0) for i in dev_ids
            ) / len(dev_ids),
        },
        "test": {
            "routed_images": len(routed_test),
            "route_fraction": len(routed_test) / len(test_ids),
            "ap50_fast_only": evaluate(coco, test_ids,
                [p for i in test_ids for p in fast_by_id[i]]),
            "ap50_two_stage": evaluate(coco, test_ids, test_combined),
            "mean_latency_ms_two_stage": sum(
                fast_ms[i] + test_slow_ms.get(i, 0.0) for i in test_ids
            ) / len(test_ids),
            "latency_median_ms_two_stage": statistics.median(
                fast_ms[i] + test_slow_ms.get(i, 0.0) for i in test_ids
            ),
            "latency_p90_ms_two_stage": sorted(
                fast_ms[i] + test_slow_ms.get(i, 0.0) for i in test_ids
            )[math.ceil(0.9 * len(test_ids)) - 1],
        },
    }
    output_path = Path("membre2/resultats_2_etapes.json")
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Résultats enregistrés dans {output_path}")


if __name__ == "__main__":
    main()
