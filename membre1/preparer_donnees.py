import json, random, urllib.request, zipfile
from pathlib import Path
from pycocotools.coco import COCO

DATA = Path("data")
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN = DATA / "annotations" / "instances_val2017.json"

DATA.mkdir(exist_ok=True)
if not ANN.exists():
    print("Téléchargement des annotations, patientez...")
    archive = DATA / "annotations.zip"
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extract("annotations/instances_val2017.json", DATA)

coco = COCO(str(ANN))
cat_ids = coco.getCatIds(catNms=["person", "car", "dog"])
ids = sorted({i for c in cat_ids for i in coco.getImgIds(catIds=[c])})

random.seed(47)
choisies = random.sample(ids, 300)
splits = {"dev": choisies[:100], "test": choisies[100:]}

for nom, liste in splits.items():
    print("Téléchargement des images :", nom)
    dossier = DATA / nom
    dossier.mkdir(exist_ok=True)
    for info in coco.loadImgs(liste):
        cible = dossier / info["file_name"]
        if not cible.exists():
            urllib.request.urlretrieve(info["coco_url"], cible)
    for c in coco.loadCats(cat_ids):
        n = len(set(liste) & set(coco.getImgIds(catIds=[c["id"]])))
        print(nom, ":", n, "images avec", c["name"])

(DATA / "splits.json").write_text(json.dumps(splits))
print("Terminé.")