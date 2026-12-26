# Rapport — V47 : choix du détecteur sous contrainte de temps

> **État des résultats** — Les expériences sur le partage corrigé ont été
> exécutées dans Docker CPU. Les résultats ci-dessous proviennent de
> `resultats_detail.csv` et `membre2/resultats_2_etapes.json`. Les fichiers
> historiques `membre1/resultats.csv` et `membre1/ap.csv` correspondent à un
> ancien tirage aléatoire ; ils ne sont pas utilisés dans l'analyse finale.

## 1. Objectif

Comparer deux détecteurs préentraînés pour `person`, `car` et `dog` sous une
contrainte de temps. Les systèmes sont YOLO11n et Faster R-CNN ResNet-50 FPN,
chacun évalué avec une taille d'entrée de 320 puis 640 pixels. Aucun détecteur
n'est réentraîné et aucun seuil de poids n'est ajusté sur le test.

## 2. Données et séparation

Corpus : COCO 2017, images `val2017` et annotations `instances_val2017.json`.
Les images admissibles contiennent au moins une instance de `person`, `car` ou
`dog`. Le script trie leurs IDs COCO et retient les 300 premiers : les 100
premiers pour le développement et les 200 suivants pour le test local. Le
partage est déterministe (pas de graine aléatoire). `data/split_recap.csv`
conserve ID, fichier, partition et règle de sélection. Les candidats
quasi-doublons sont signalés par dHash dans `data/quasi_doublons_candidats.csv` ;
aucune paire à distance dHash ≤ 4 n'a été trouvée sur les 300 images.

Les images de COCO val servent ici de développement/test local conformément à
la consigne pédagogique ; elles ne constituent pas un test indépendant du
préentraînement COCO des détecteurs.

## 3. Systèmes et protocole

| Système | Poids préentraînés | Résolutions | Classes évaluées |
|---|---|---:|---|
| YOLO11n | `yolo11n.pt`, poids Ultralytics entraînés sur COCO | 320, 640 | person, car, dog |
| Faster R-CNN ResNet-50 FPN | poids `DEFAULT` de torchvision, COCO | 320, 640 | person, car, dog |

Les catégories sont filtrées aux trois classes demandées. La confiance minimale
de conservation pour le calcul AP est 0,001 ; les paramètres de post-traitement
des modèles restent ceux des implémentations préentraînées. Les mêmes IDs et
annotations sont utilisés pour les quatre configurations. La mesure de
latence inclut l'inférence et le post-traitement fourni par le modèle, après
échauffement. Le matériel et le dispositif CPU/GPU doivent être reportés avec
les résultats.

## 4. Mesures attendues

- Qualité : AP à IoU 0,50, par classe et macro-moyenne non pondérée des trois
  AP de classe (`membre1/evaluer.py`).
- Temps : moyenne, médiane, P90 et images par seconde, sur les 100 images de
  développement (`membre1/mesure.py`).
- Ressources : maximum RSS observé après les inférences et pic de mémoire CUDA
  allouée, si CUDA est disponible. Le RSS est échantillonné après chaque image.
- Traitement `iscrowd` : l'évaluation officielle `COCOeval` en mode bbox exclut
  les régions `iscrowd` des références individuelles et ignore les détections
  qui leur sont associées selon sa règle officielle ; l'analyse d'erreurs du
  projet applique en plus un filtre explicite d'intersection sur la détection
  (IoA ≥ 0,5) et publie le nombre de prédictions ignorées par image. Les
  régions `iscrowd` ne sont pas comptées comme des instances individuelles.
- Matériel : `materiel.json` (plateforme, processeurs logiques, RAM, device et
  version torch).
- Échecs : au moins dix cas observés ou, s'il y en a moins, des réussites
  fragiles identifiées à partir des sorties réellement sauvegardées. Les
  candidats produits automatiquement doivent être vérifiés visuellement.

| Détecteur | Taille | AP50 person | AP50 car | AP50 dog | AP50 macro | Moyenne (ms) | Médiane (ms) | P90 (ms) | RAM pic (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 320 | 0,592 | 0,401 | 0,964 | 0,653 | 56,3 | 51,4 | 71,4 | 662 |
| YOLO11n | 640 | 0,760 | 0,606 | 1,000 | 0,789 | 137,4 | 123,1 | 189,2 | 739 |
| Faster R-CNN | 320 | 0,552 | 0,395 | 0,808 | 0,585 | 883,6 | 827,0 | 1 093,5 | 828 |
| Faster R-CNN | 640 | 0,773 | 0,644 | 0,967 | 0,795 | 1 922,9 | 1 887,4 | 2 382,2 | 1 076 |

Le tableau reproductible détaillé est `resultats_detail.csv`. Le test contient
200 images, 620 personnes (185 images), 127 voitures (34 images) et seulement
7 chiens (7 images). L'AP de `dog` est donc très instable ; la macro-moyenne
donne néanmoins le même poids à chaque classe.

Matériel mesuré : CPU AMD Ryzen 7 PRO 5850U avec Radeon Graphics, 16 processeurs
logiques, environ 8 Go de RAM exposés au conteneur WSL2, inférence CPU (pas de
VRAM). Les versions logicielles exactes sont dans `materiel.json`.

## 4.1 Contrôle des cinq images de développement

Les cinq premières images de développement (IDs 139, 724, 785, 872, 885) ont
été chargées avec leurs boîtes de référence et contrôlées visuellement par
superposition (`data/inspection_cinq_dev/`). Le CSV
`membre1/controle_cinq_dev.csv` confirme pour chacune : dimensions cohérentes,
association image–annotations correcte, catégories limitées à `person`, `car`
et `dog`, et boîtes positives contenues dans l'image. Les cinq images
totalisent 14 instances annotées : 13 `person` et 1 `car`, aucune `dog` ;
aucune anomalie n'est relevée. Le script
`membre1/verifier_cinq_dev.py` lit directement le JSON COCO et recrée les
superpositions. La séance exigeait ce contrôle avant les essais ; il est ici
exécuté et archivé après coup, sans modifier les données.

## 5. Lecture du compromis

YOLO11n-320 est le plus rapide (médiane 51,4 ms) mais son AP50 macro est 0,653.
Passer YOLO à 640 fait gagner 0,136 point d'AP macro pour une latence médiane
de 123,1 ms. Faster R-CNN-320 est dominé par YOLO-320 : plus lent et moins
précis. Faster R-CNN-640 obtient le meilleur AP macro (0,795), mais seulement
0,006 de plus que YOLO-640, avec une médiane environ 15 fois plus élevée et
337 MB de RAM de pic en plus. Sur ce CPU, YOLO-640 est le compromis recommandé
si une latence médiane proche de 123 ms est acceptable ; YOLO-320 convient à
une contrainte de rapidité plus forte. Cette recommandation est conditionnelle,
car le cahier ne fixe pas de seuil numérique de latence maximal.

## 5. Extension membre 2 : routage en deux étapes

YOLO11n à 320 px analyse chaque image. L'incertitude est définie par
`1 - confiance maximale` parmi les détections des trois classes ; aucune
détection correspond à une confiance maximale de zéro. Faster R-CNN à 640 px
remplace les sorties rapides pour les cas les moins confiants. Le budget est
fixé à 25 % des images de développement ; le seuil associé est ensuite figé
et appliqué au test. L'AP50 du test n'est pas utilisée pour choisir le seuil.

Résultats observés dans `membre2/resultats_2_etapes.json` : seuil de confiance
maximale 0,5384, 25/100 images routées en développement et 47/200 (23,5 %) au
test. En validation, AP50 passe de 0,527 à 0,623, pour une latence moyenne de
614 ms. Au test, AP50 passe de 0,653 à 0,656 seulement ; la latence moyenne est
668 ms, la médiane 92 ms et le P90 2 605 ms. Le gain test est faible et le P90
montre le coût des reprises. La politique n'est donc pas meilleure que YOLO-640
pour ce compromis ; elle illustre toutefois le routage sous budget sans
réajuster le seuil sur le test. La confiance maximale reste une heuristique
non calibrée.

## 6. Analyse des erreurs

Après sauvegarde des sorties d'une configuration, lancer par exemple :

```bash
python membre1/analyser_echecs.py yolo 320
```

Les quatre CSV générés listent les images avec faux positifs/faux négatifs au seuil
qualitatif 0,5 et IoU 0,5. Les régions `iscrowd` sont exclues des références et
les prédictions principalement recouvertes par une région crowd de même classe
sont ignorées. Si moins de dix images en échec existent, le script complète
avec des réussites fragiles, clairement identifiées. Il faut ensuite examiner
les images et consigner pour chaque cas la cause plausible (petite échelle,
occlusion, foule, confusion de classe, boîte imprécise, etc.) sans attribuer
une cause non vérifiée. Les cas visuels inspectés ci-dessous proviennent de
`membre1/analyse_echecs_yolo_640.csv` et des superpositions générées par
`membre1/visualiser_echecs.py` :

Les erreurs automatiques sur 200 images sont : YOLO-320 117 images avec erreur
et 11 réussites fragiles ; YOLO-640 105 erreurs et 12 fragiles ; Faster R-CNN
320 115 erreurs et 9 fragiles ; Faster R-CNN 640 110 erreurs et 6 fragiles.

| ID COCO | Contexte constaté | Résultat à score ≥ 0,5 | Interprétation prudente |
|---:|---|---:|---|
| 39484 | Rue urbaine, voitures et piétons rapprochés | 17 manqués / 24 | Occlusions et objets serrés ; plusieurs piétons petits dans la scène. |
| 17959 | Festival avec cerfs-volants et personnes lointaines | 13 manqués / 13 | Échelle très faible des personnes ; une détection est absorbée par une région crowd. |
| 24021 | Photo de classe ancienne en noir et blanc | 13 manqués / 13 | Visages/personnes serrés, faible taille apparente et texture inhabituelle. |
| 36494 | Grande salle de restauration occupée | 13 manqués / 13 | Personnes assises, partiellement occultées par tables et mobilier ; 3 prédictions sont dans une région crowd. |
| 37689 | Piste de ski avec skieurs lointains | 13 manqués / 13 | Très petites silhouettes sur fond neigeux ; 3 prédictions sont ignorées comme crowd. |
| 39405 | Match de tennis et gradins | 13 manqués / 13 | Gradins denses ; une prédiction chevauche une annotation crowd et est ignorée dans l'analyse. |
| 52412 | Vue aérienne d'un grand parking | 13 manqués / 13 | Voitures très petites à cette résolution de scène. |
| 31118 | Rue de nuit, éclairage décoratif | 12 manqués / 15 | Contraste nocturne et occlusions ; 3 objets correctement appariés. |
| 33854 | Rue avec voitures anciennes et passants | 12 manqués / 17 | Plusieurs objets proches/partiellement coupés ; 5 appariements. |
| 19109 | Rue encombrée, véhicules et personnes | 11 manqués / 13, 1 FP | Fort chevauchement et classes proches ; 2 appariements et une fausse alerte. |

Ces observations décrivent les images et les boîtes à l'écran ; elles ne
permettent pas d'attribuer causalement chaque échec à un unique facteur. Les
identifiants sont les références reproductibles ; les superpositions annotées
ne sont pas versionnées avec le corpus et se recréent avec le script indiqué
(`membre1/visualiser_echecs.py`).

## 7. Provenance, licences et limites

COCO est fourni par ses auteurs avec des conditions distinctes pour annotations
et images ; consulter les licences indiquées par COCO avant redistribution.
L'archive COCO est récupérée depuis l'URL officielle HTTP, car le certificat
HTTPS de cet hôte a échoué à la vérification du nom dans l'environnement testé ;
le script contrôle au minimum l'intégrité structurelle du ZIP.
Les poids sont téléchargés depuis les distributions Ultralytics et torchvision
et ne sont pas inclus dans le dépôt. Les versions mesurées sont PyTorch 2.5.1,
torchvision 0.20.1 et Ultralytics 8.3.0. Les poids `yolo11n.pt` et torchvision
proviennent de préentraînements COCO : la comparaison est pédagogique et ne
garantit pas une indépendance du test vis-à-vis du préentraînement. Les images,
annotations, versions de bibliothèques et matériel utilisés sont consignés dans
les fichiers du projet.

## 7.1 Question de présentation individuelle

**Pourquoi un temps mesuré sur une seule image et sans échauffement peut-il
être trompeur ?** Un seul passage dépend fortement de la variance du système
(ordonnancement, cache, charge machine, première allocation mémoire) et ne
permet pas d'estimer la médiane ni le P90. Sans échauffement, le premier appel
inclut des coûts non représentatifs : initialisation des noyaux/compilations,
chargement paresseux de bibliothèques et allocation de mémoire. Un seul
exemple peut donc surestimer ou sous-estimer le régime établi. Le protocole
réalise plusieurs passages d'échauffement non comptés, puis mesure chaque image
des 100 images de développement et rapporte médiane et P90, plus robustes
qu'une mesure unique.

## 8. Commandes

Voir `README.md` pour les commandes Docker de préparation, mesure, prédiction,
évaluation et extension. Les anciens `membre1/resultats.csv` et `membre1/ap.csv`
restent présents à titre historique et correspondent à un ancien partage ; les
résultats finaux sont dans `resultats_temps.csv`, `membre1/ap_test.csv` et
`resultats_detail.csv`.
