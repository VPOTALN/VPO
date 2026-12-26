#!/bin/sh
set -eu

# Exécuter depuis la racine du dépôt, dans un conteneur déjà construit.
python membre1/preparer_donnees.py
python membre1/verifier_cinq_dev.py

for model in yolo rcnn; do
  for size in 320 640; do
    python membre1/mesure.py "$model" "$size"
    python membre1/sauver_detections.py "$model" "$size"
    python membre1/evaluer.py "$model" "$size"
    python membre1/analyser_echecs.py "$model" "$size"
  done
done

python membre1/visualiser_echecs.py yolo 640
python membre2/politique_2_etapes.py
python membre1/completer_tableau.py
