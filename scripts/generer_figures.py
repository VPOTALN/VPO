"""Génère les figures du rapport LaTeX à partir des résultats mesurés."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(".")
OUT = ROOT / "rapport_latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    ("yolo", "320"): "YOLO11n-320",
    ("yolo", "640"): "YOLO11n-640",
    ("rcnn", "320"): "Faster R-CNN-320",
    ("rcnn", "640"): "Faster R-CNN-640",
}
COLORS = {
    "yolo": "#1f77b4",
    "rcnn": "#d62728",
}

with open(ROOT / "resultats_detail.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    row["ap"] = float(row["ap50_macro"])
    row["med"] = float(row["mediane_ms"])
    row["p90"] = float(row["p90_ms"])
    row["mean"] = float(row["moyenne_ms"])
    row["label"] = LABELS[(row["modele"], row["taille"])]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

# Figure 1 : précision macro vs latence médiane.
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for row in rows:
    ax.scatter(row["med"], row["ap"], s=80, color=COLORS[row["modele"]],
               edgecolor="white", linewidth=1, zorder=3)
    offsets = {"YOLO11n-320": (8, -14), "YOLO11n-640": (8, 6),
               "Faster R-CNN-320": (-8, 8), "Faster R-CNN-640": (-12, -18)}
    ax.annotate(row["label"], (row["med"], row["ap"]),
                xytext=offsets[row["label"]], textcoords="offset points",
                ha="right" if row["label"].endswith("640") else "left")
ax.set_xscale("log")
ax.set_xticks([50, 100, 200, 500, 1000, 2000])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Latence médiane par image (ms, échelle log)")
ax.set_ylabel("AP50 macro")
ax.set_ylim(0.54, 0.83)
ax.grid(axis="both", which="major", linestyle=":", linewidth=0.6, alpha=0.6)
ax.set_title("Compromis qualité–latence (200 images de test, CPU)")
fig.tight_layout()
fig.savefig(OUT / "compromis_ap_latence.png")
plt.close(fig)

# Figure 2 : latences médiane, moyenne et P90 par configuration.
fig, ax = plt.subplots(figsize=(6.6, 3.4))
positions = np.arange(len(rows))
width = 0.25
for i, (key, name, color) in enumerate([
    ("mean", "Moyenne", "#9ecae1"),
    ("med", "Médiane", "#3182bd"),
    ("p90", "P90", "#08519c"),
]):
    values = [row[key] for row in rows]
    ax.bar(positions + (i - 1) * width, values, width, label=name, color=color)
    if key == "p90":
        for x, value in zip(positions + (i - 1) * width, values):
            ax.text(x, value * 1.08, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(positions)
ax.set_xticklabels([row["label"].replace("Faster R-CNN", "FRCNN") for row in rows])
ax.set_yscale("log")
ax.set_ylabel("Temps par image (ms, échelle log)")
ax.set_title("Temps d'inférence mesurés sur les 100 images de développement")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.grid(axis="y", which="major", linestyle=":", linewidth=0.6, alpha=0.6)
fig.tight_layout()
fig.savefig(OUT / "latences_comparaison.png")
plt.close(fig)

# Figure 3 : politique à deux étapes, AP50 rapide vs deux étapes.
two_stage = json.loads((ROOT / "membre2" / "resultats_2_etapes.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
for ax, split, title in zip(axes, ["validation", "test"], ["Développement (100 images)", "Test (200 images)"]):
    quick = two_stage[split]["ap50_fast_only"]
    staged = two_stage[split]["ap50_two_stage"]
    bars = ax.bar(["YOLO11n-320\nseul", "Politique\n2 étapes"], [quick, staged],
                  color=["#9ecae1", "#2ca02c"], width=0.62)
    ax.set_ylim(0, 0.9)
    ax.set_title(title)
    ax.set_ylabel("AP50 macro")
    for bar, value in zip(bars, [quick, staged]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}",
                ha="center", va="bottom", fontsize=9)
    routed = two_stage[split]["routed_images"]
    total = 100 if split == "validation" else 200
    ax.text(0.98, 0.04, f"routées : {routed}/{total}", transform=ax.transAxes,
            ha="right", fontsize=8, style="italic")
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "deux_etapes.png")
plt.close(fig)

print("Figures générées dans", OUT)
