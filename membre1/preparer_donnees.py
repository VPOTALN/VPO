import csv, json, time, urllib.request, zipfile
from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO

DATA = Path("data")
# COCO publie cette archive en HTTP. Le HTTPS de ce hôte présente un certificat
# au nom invalide dans l'environnement Docker observé ; ne pas contourner TLS.
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN = DATA / "annotations" / "instances_val2017.json"

DATA.mkdir(exist_ok=True)
if not ANN.exists():
    print("Téléchargement des annotations, patientez...")
    archive = DATA / "annotations.zip"
    # Reprise par plages HTTP : les téléchargements longs peuvent être coupés
    # par le proxy/réseau. On ne désactive jamais la sécurité TLS (URL COCO HTTP).
    head = urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=30)
    total = int(head.headers["Content-Length"])
    head.close()
    current = archive.stat().st_size if archive.exists() else 0
    if current > total:
        raise RuntimeError(f"Fichier partiel plus grand que l'archive attendue : {archive}")
    attempts = 0
    while current < total:
        request = urllib.request.Request(
            URL, headers={"Range": f"bytes={current}-{total - 1}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not content_range.startswith(f"bytes {current}-"):
                    raise RuntimeError(f"Reprise HTTP inattendue : {response.status} {content_range}")
                with open(archive, "ab") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        current += len(chunk)
                        if current % (25 * 1024 * 1024) < len(chunk) or current == total:
                            print(f"Téléchargé {current / 1e6:.0f}/{total / 1e6:.0f} Mo")
            if archive.stat().st_size != current:
                raise RuntimeError("Taille du fichier téléchargé incohérente")
            attempts = 0
        except Exception as error:
            attempts += 1
            if attempts >= 8:
                raise RuntimeError(
                    f"Téléchargement COCO interrompu à {current}/{total} octets; "
                    f"relancer le script pour reprendre. Dernière erreur : {error}"
                ) from error
            print(f"Connexion interrompue à {current}/{total} octets; reprise {attempts}/7")
            time.sleep(min(2 ** attempts, 30))
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Archive COCO invalide ou téléchargement interrompu : {archive}")
    with zipfile.ZipFile(archive) as z:
        z.extract("annotations/instances_val2017.json", DATA)


def ensure_image(url, target):
    """Télécharge une image COCO avec reprises, sans conserver un fichier tronqué."""
    if target.exists():
        try:
            with Image.open(target) as image:
                image.verify()
            return
        except Exception:
            target.unlink()

    temporary = target.with_name(target.name + ".part")
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                expected = response.headers.get("Content-Length")
                expected = int(expected) if expected else None
                received = 0
                with open(temporary, "wb") as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        received += len(chunk)
            if expected is not None and received != expected:
                raise RuntimeError(f"Image tronquée : {received}/{expected} octets")
            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(target)
            return
        except Exception as error:
            temporary.unlink(missing_ok=True)
            if attempt == 5:
                raise RuntimeError(f"Échec téléchargement {url}: {error}") from error
            print(f"Téléchargement interrompu ({attempt}/5), nouvelle tentative : {target.name}")
            time.sleep(min(attempt * 2, 10))

coco = COCO(str(ANN))
cat_ids = coco.getCatIds(catNms=["person", "car", "dog"])
ids = sorted({i for c in cat_ids for i in coco.getImgIds(catIds=[c])})

if len(ids) < 300:
    raise ValueError(
        f"Seulement {len(ids)} images COCO admissibles trouvées; "
        "la consigne exige 300. Faire valider un ajustement avant l'évaluation."
    )

# Consigne V47 : trier les IDs admissibles et prendre les 300 premiers.
choisies = ids[:300]
splits = {"dev": choisies[:100], "test": choisies[100:]}

for nom, liste in splits.items():
    print("Téléchargement des images :", nom)
    dossier = DATA / nom
    dossier.mkdir(exist_ok=True)
    for info in coco.loadImgs(liste):
        cible = dossier / info["file_name"]
        ensure_image(info["coco_url"], cible)
    for c in coco.loadCats(cat_ids):
        n = len(set(liste) & set(coco.getImgIds(catIds=[c["id"]])))
        print(nom, ":", n, "images avec", c["name"])

(DATA / "splits.json").write_text(json.dumps(splits))

# Récapitulatif stable des IDs et partitions ; la sélection est déterministe,
# il n'y a donc pas de graine aléatoire à enregistrer.
id_to_split = {image_id: split for split, image_ids in splits.items() for image_id in image_ids}
infos = {item["id"]: item for item in coco.loadImgs(choisies)}
with open(DATA / "split_recap.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id", "file_name", "split", "selection", "seed"])
    for image_id in choisies:
        writer.writerow([image_id, infos[image_id]["file_name"], id_to_split[image_id],
                         "300 premiers IDs COCO triés", "sans objet (sélection déterministe)"])

# Contrôle préliminaire des quasi-doublons par hash perceptuel (dHash).
# Les paires proches sont signalées pour inspection, jamais supprimées d'office.
def dhash(path):
    pixels = Image.open(path).convert("L").resize((9, 8))
    values = list(pixels.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (values[y * 9 + x] > values[y * 9 + x + 1])
    return bits

hashes = {}
for image_id in choisies:
    split = id_to_split[image_id]
    path = DATA / split / infos[image_id]["file_name"]
    hashes[image_id] = dhash(path)
with open(DATA / "quasi_doublons_candidats.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_id_1", "image_id_2", "split_1", "split_2", "distance_dhash"])
    for index, image_id in enumerate(choisies):
        for other_id in choisies[index + 1:]:
            distance = (hashes[image_id] ^ hashes[other_id]).bit_count()
            if distance <= 4:
                writer.writerow([image_id, other_id, id_to_split[image_id],
                                 id_to_split[other_id], distance])

print("Terminé.")
