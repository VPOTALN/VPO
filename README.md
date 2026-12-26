# VPO
Projet VPO

## Exécution avec Docker (CPU)

Le dépôt est monté dans le conteneur : les scripts, données et résultats restent
dans ce dossier sur l'hôte. Depuis la racine de `VPO-github` :

```bash
docker compose build
docker compose run --rm vpo sh scripts/run_all.sh
```

Le notebook `notebook.ipynb` orchestre la même exécution et affiche les CSV/JSON
produits. Il doit être exécuté depuis cette racine, après installation de Docker
Desktop et démarrage de son moteur.

Le conteneur épingle PyTorch 2.5.1, torchvision 0.20.1 et Ultralytics 8.3.0.
La préparation COCO télécharge l'archive d'annotations et les images retenues.
L'archive officielle est servie par COCO en HTTP ; l'endpoint HTTPS observé
présente un certificat au nom invalide dans ce conteneur. Le script vérifie que
l'archive téléchargée est bien un ZIP, sans désactiver de vérification TLS.
Les modèles préentraînés sont téléchargés lors de leur premier chargement. Cela
nécessite une connexion Internet et plusieurs Go d'espace libre. Le profil
fourni est CPU ; les temps ne sont donc pas comparables à une exécution GPU.

La préparation écrit aussi `data/split_recap.csv` et
`data/quasi_doublons_candidats.csv` (aucun candidat dHash à distance ≤ 4 trouvé).
Le contrôle demandé des cinq premières images de développement avec leurs
boîtes est dans `membre1/controle_cinq_dev.csv` et
`data/inspection_cinq_dev/` (script `membre1/verifier_cinq_dev.py`).
Le tableau combiné AP/latence/effectifs est dans `resultats_detail.csv`. Le
matériel est décrit dans `materiel.json`. Les temps sont dans
`resultats_temps.csv`, l'AP50 dans `membre1/ap_test.csv`, et les cas
d'erreur/fragiles sont produits dans `membre1/analyse_echecs_*.csv` à partir
des prédictions réellement sauvegardées. L'analyse des dix cas de YOLO-640 est
détaillée dans `rapport.md`.
