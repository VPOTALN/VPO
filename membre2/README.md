# Partie membre 2 — politique de détection en deux étapes (V47)

## Principe

La politique exécute YOLO11n à 320 px sur chaque image. Le score d’incertitude
est `1 - confiance maximale` (aucune détection cible équivaut à une confiance
maximale nulle). Les images les moins confiantes sont reprises par Faster
R-CNN ResNet-50 FPN à 640 px. Les prédictions YOLO d’une image routée sont
remplacées par celles de Faster R-CNN : les scores des deux modèles ne sont
pas fusionnés.

Le budget est fixé à 25 % avant l’évaluation. Le seuil est déterminé à partir
des seules images de développement ; le test applique ce seuil sans le
réajuster. Le taux réellement routé au test est rapporté, car la distribution
des confiances peut différer.

## Exécution

Depuis la racine du dépôt, après préparation des données COCO :

```bash
python membre2/politique_2_etapes.py
```

Le script suppose que `data/annotations/instances_val2017.json`,
`data/splits.json`, `data/dev/` et `data/test/` existent. Il utilise les mêmes
modèles préentraînés que la comparaison du membre 1. Les dépendances sont
`torch`, `torchvision`, `ultralytics`, `Pillow`, `pycocotools` et `psutil`.
Dans un environnement virtuel, installe d’abord une paire `torch` / `torchvision`
compatible selon la page officielle PyTorch, puis lance :

```bash
python -m pip install -r membre2/requirements.txt
```

Les poids YOLO et torchvision seront téléchargés au premier lancement si
nécessaire.

Les résultats sont écrits dans `membre2/resultats_2_etapes.json` : AP50 rapide
et deux étapes, proportion routée, latence moyenne, médiane et P90. Le script
fait cinq échauffements YOLO et trois échauffements Faster R-CNN sur une image
de développement, hors mesure. Il rapporte aussi le pic de mémoire RAM du
processus et, si disponible, le pic de mémoire CUDA allouée.

## Limites à déclarer

- Le score d’incertitude est une heuristique fondée sur la confiance maximale,
  pas une probabilité calibrée d’erreur.
- L’AP50 du développement sert à décrire la politique, pas à choisir parmi des
  seuils après consultation du test.
- Documenter le matériel, les versions des bibliothèques et la provenance des
  poids dans le compte rendu final.
