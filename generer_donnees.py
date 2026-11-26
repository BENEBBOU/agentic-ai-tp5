"""Génère les données FICTIVES du TP5 :
- data/manuel_sav.pdf   : manuel de dépannage + politique de garantie (texte et schémas)
- data/clients.json     : registre des ventes (numéros de série, dates d'achat, extensions)
- exemples/*.png        : « photos / captures d'écran » envoyées par des clients

Le distributeur « ElectroNova » et ses produits sont inventés pour l'exercice.
"""
import json
import random
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RACINE = Path(__file__).parent
DATA = RACINE / "data"
EXEMPLES = RACINE / "exemples"
IMG_TMP = DATA / "_schemas"
for d in (DATA, EXEMPLES, IMG_TMP):
    d.mkdir(parents=True, exist_ok=True)


def police(taille, gras=False):
    for nom in (["arialbd.ttf", "DejaVuSans-Bold.ttf"] if gras else ["arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------- produits
PRODUITS = {
    "AquaClean 7000": {
        "type": "lave-linge",
        "couleur": (235, 238, 242),
        "codes": {
            "E01": ("Porte mal fermée", "Le verrou de hublot ne s'enclenche pas.",
                    "Ouvrir puis refermer fermement le hublot jusqu'au clic. Vérifier qu'aucun linge ne coince le joint. "
                    "Si le code persiste après 3 essais, le verrou de porte est défectueux : intervention technicien."),
            "E03": ("Vidange impossible", "L'eau ne s'évacue pas en fin de cycle.",
                    "Débrancher l'appareil. Ouvrir la trappe en bas à droite, vider l'eau résiduelle dans une bassine, "
                    "dévisser et nettoyer le filtre de vidange (pièces, cheveux, fils). Vérifier que le tuyau de vidange "
                    "n'est pas plié. Relancer un cycle « Essorage ». Si E03 réapparaît, la pompe de vidange est à remplacer."),
            "E05": ("Défaut de chauffage", "L'eau n'atteint pas la température demandée.",
                    "Vérifier que le disjoncteur dédié n'a pas sauté. Lancer un programme 40 °C à vide. Si le code persiste, "
                    "la résistance ou la sonde CTN est défectueuse : intervention technicien obligatoire (risque électrique)."),
            "E10": ("Arrivée d'eau insuffisante", "Le remplissage dépasse 8 minutes.",
                    "Vérifier que le robinet d'arrivée est ouvert, que le tuyau n'est pas plié et nettoyer le filtre-tamis "
                    "situé à l'arrière, au raccord du tuyau d'arrivée. Vérifier la pression d'eau du logement."),
        },
    },
    "FrostAir 12": {
        "type": "climatiseur",
        "couleur": (250, 250, 250),
        "codes": {
            "F1": ("Défaut sonde de température", "La sonde d'ambiance renvoie une valeur incohérente.",
                   "Couper l'alimentation 5 minutes puis redémarrer. Si F1 persiste, la sonde doit être remplacée par un technicien."),
            "F4": ("Filtres encrassés", "Le débit d'air est réduit.",
                   "Ouvrir le capot avant, retirer les deux filtres, les laver à l'eau tiède savonneuse, les laisser sécher "
                   "complètement puis les remettre. Nettoyage recommandé toutes les 2 semaines en été."),
            "F7": ("Fuite de fluide frigorigène", "La pression du circuit est trop basse.",
                   "Éteindre l'appareil et ne pas le relancer. La manipulation du fluide frigorigène est réservée à un "
                   "technicien certifié : ouvrir un ticket d'intervention."),
        },
    },
    "Barista S2": {
        "type": "machine à café",
        "couleur": (40, 40, 45),
        "codes": {
            "C2": ("Détartrage nécessaire", "Le calcaire réduit le débit d'eau.",
                   "Lancer le programme de détartrage (maintenir les touches Vapeur et Eau 5 secondes) avec un détartrant "
                   "liquide dilué dans 0,5 L d'eau. Durée : 25 minutes. Recommandé tous les 2 mois."),
            "C5": ("Réservoir d'eau vide ou mal positionné", "Le capteur ne détecte pas le réservoir.",
                   "Remplir le réservoir jusqu'au repère MAX et l'enfoncer jusqu'à la butée. Essuyer le capteur magnétique."),
            "C9": ("Moulin bloqué", "Le moulin à grains ne tourne pas.",
                   "Débrancher, vider le bac à grains et retirer les corps étrangers (petits cailloux). Ne jamais utiliser de "
                   "grains caramélisés ou huileux. Si C9 persiste, le moteur du moulin doit être remplacé."),
        },
    },
}


def dessiner_appareil(produit, code=None, photo=False):
    """Schéma de l'appareil avec son afficheur. photo=True : version « prise au téléphone »."""
    info = PRODUITS[produit]
    W, H = 640, 480
    img = Image.new("RGB", (W, H), (205, 210, 215) if photo else (255, 255, 255))
    d = ImageDraw.Draw(img)
    c = info["couleur"]
    fonce = c[0] < 100
    trait = (200, 200, 200) if fonce else (60, 60, 60)

    if info["type"] == "lave-linge":
        d.rounded_rectangle([150, 40, 490, 450], 20, fill=c, outline=trait, width=4)
        d.rectangle([150, 40, 490, 120], outline=trait, width=3)
        d.ellipse([220, 160, 420, 360], outline=trait, width=8)
        d.ellipse([250, 190, 390, 330], fill=(170, 200, 225))
        d.ellipse([400, 60, 450, 110], outline=trait, width=4)          # sélecteur
        ecran = [180, 58, 330, 104]
        d.rectangle([420, 410, 470, 440], outline=trait, width=2)        # trappe filtre
    elif info["type"] == "climatiseur":
        d.rounded_rectangle([40, 120, 600, 330], 40, fill=c, outline=trait, width=4)
        for y in range(270, 320, 10):
            d.line([90, y, 550, y], fill=trait, width=3)                 # ailettes
        ecran = [400, 150, 540, 205]
        d.text((70, 150), "FrostAir", fill=trait, font=police(30, True))
    else:
        d.rounded_rectangle([170, 30, 470, 450], 25, fill=c, outline=trait, width=4)
        d.rectangle([250, 280, 390, 300], fill=(90, 90, 95))             # bec
        d.rectangle([280, 300, 300, 340], fill=(90, 90, 95))
        d.rectangle([340, 300, 360, 340], fill=(90, 90, 95))
        d.rectangle([220, 400, 420, 430], fill=(70, 70, 75))             # grille
        ecran = [240, 80, 400, 140]
        for i, x in enumerate([235, 305, 375]):
            d.ellipse([x, 170, x + 30, 200], outline=trait, width=3)     # touches

    d.rectangle(ecran, fill=(15, 25, 20))
    texte = code or "--"
    f = police(int((ecran[3] - ecran[1]) * 0.75), True)
    tw = d.textlength(texte, font=f)
    d.text(((ecran[0] + ecran[2] - tw) / 2, ecran[1] + 4), texte, fill=(255, 80, 60) if code else (90, 255, 120), font=f)

    if not photo:
        d.text((20, H - 30), f"{produit} — afficheur" + (f" code {code}" if code else ""), fill=(0, 0, 0), font=police(18))
    return img


def photo_client(produit, code, numero_serie, sortie, angle):
    img = dessiner_appareil(produit, code, photo=True)
    d = ImageDraw.Draw(img)
    d.rectangle([20, 400, 300, 465], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    d.text((30, 405), f"ElectroNova — {produit}", fill=(0, 0, 0), font=police(16, True))
    d.text((30, 430), f"S/N : {numero_serie}", fill=(0, 0, 0), font=police(20, True))
    img = img.rotate(angle, expand=False, fillcolor=(180, 180, 180), resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    bruit = Image.effect_noise(img.size, 18).convert("RGB")
    img = Image.blend(img, bruit, 0.06)
    img.save(sortie)


# ---------------------------------------------------------------- PDF
def generer_pdf():
    doc = pymupdf.open()
    marge = 50

    def page_texte(titre, paragraphes, image=None):
        # La police PDF standard (Helvetica) n'a pas le tiret long : on le remplace
        titre = titre.replace("—", "-")
        paragraphes = [p.replace("—", "-") for p in paragraphes]
        page = doc.new_page(width=595, height=842)
        y = marge
        page.insert_text((marge, y + 10), titre, fontsize=18, fontname="helv")
        y += 40
        if image is not None:
            chemin = IMG_TMP / f"schema_{len(list(IMG_TMP.iterdir()))}.png"
            image.save(chemin)
            page.insert_image(pymupdf.Rect(marge + 60, y, 595 - marge - 60, y + 270), filename=str(chemin))
            y += 285
        for p in paragraphes:
            rect = pymupdf.Rect(marge, y, 595 - marge, 842 - marge)
            reste = page.insert_textbox(rect, p, fontsize=10.5, fontname="helv")
            y += (rect.height - reste) + 10 if reste >= 0 else 60

    page_texte("ElectroNova — Manuel du service après-vente", [
        "Ce manuel est destiné au service après-vente d'ElectroNova, distributeur d'électroménager. "
        "Il décrit les codes d'erreur des appareils distribués, les procédures de dépannage à réaliser "
        "par le client ou par un technicien, et la politique de garantie.",
        "Produits couverts : lave-linge AquaClean 7000, climatiseur FrostAir 12, machine à café Barista S2.",
        "Règle générale de sécurité : avant toute intervention, débrancher l'appareil. Toute opération sur un "
        "circuit électrique, un circuit de gaz frigorigène ou un composant sous pression est réservée à un "
        "technicien agréé ElectroNova. L'ouverture de l'appareil par une personne non agréée annule la garantie.",
    ])

    for produit, info in PRODUITS.items():
        paragraphes = [f"{produit} ({info['type']}). Le code d'erreur s'affiche sur l'écran de l'appareil, "
                       f"comme sur le schéma ci-dessus. Liste des codes :"]
        for code, (titre, cause, action) in info["codes"].items():
            paragraphes.append(f"Code {code} — {titre} ({produit}). Cause : {cause} Procédure : {action}")
        page_texte(f"{produit} — codes d'erreur et dépannage", paragraphes,
                   image=dessiner_appareil(produit, list(info["codes"])[1]))

    page_texte("Politique de garantie ElectroNova", [
        "Durée : tous les appareils sont garantis 24 mois, pièces et main-d'oeuvre, à compter de la date d'achat "
        "figurant sur la facture. Les pièces d'usure (filtres, joints, tuyaux, réservoirs) sont garanties 12 mois.",
        "Extension de garantie : le client peut souscrire l'extension « Sérénité » qui porte la garantie à 36 mois "
        "au total.",
        "Exclusions : la garantie ne couvre pas les dommages dus à une chute, un choc, une inondation ou un dégât "
        "des eaux, une surtension, une mauvaise utilisation non conforme au manuel, l'absence d'entretien "
        "(par exemple absence de détartrage de la machine à café ou de nettoyage des filtres du climatiseur), "
        "ni les appareils ouverts ou réparés par un réparateur non agréé.",
        "Procédure : le client fournit le numéro de série (étiquette S/N à l'arrière ou sous l'appareil). "
        "Le service après-vente vérifie la garantie dans le registre des ventes. Sous garantie : réparation gratuite "
        "ou échange standard. Hors garantie : un devis est établi (déplacement technicien 250 DH, main-d'oeuvre "
        "300 DH par heure, pièces en sus).",
        "Délais : intervention sous 72 heures ouvrées en zone urbaine, 5 jours ouvrés hors zone urbaine.",
    ])
    doc.save(DATA / "manuel_sav.pdf")
    doc.close()


# ---------------------------------------------------------------- registre des ventes
CLIENTS = [
    {"numero_serie": "AQ7-2025-00412", "produit": "AquaClean 7000", "client": "Client A",
     "date_achat": "2025-06-14", "extension_serenite": False, "remarques": ""},
    {"numero_serie": "AQ7-2022-01977", "produit": "AquaClean 7000", "client": "Client B",
     "date_achat": "2022-09-03", "extension_serenite": False, "remarques": ""},
    {"numero_serie": "FA12-2024-00088", "produit": "FrostAir 12", "client": "Client C",
     "date_achat": "2024-02-20", "extension_serenite": True, "remarques": ""},
    {"numero_serie": "BS2-2025-03150", "produit": "Barista S2", "client": "Client D",
     "date_achat": "2025-11-02", "extension_serenite": False,
     "remarques": "Appareil ouvert par un réparateur non agréé (signalé lors d'un précédent passage)."},
]

if __name__ == "__main__":
    random.seed(0)
    generer_pdf()
    (DATA / "clients.json").write_text(json.dumps(CLIENTS, indent=2, ensure_ascii=False), encoding="utf-8")
    photo_client("AquaClean 7000", "E03", "AQ7-2025-00412", EXEMPLES / "photo_lave_linge_E03.png", 4)
    photo_client("FrostAir 12", "F7", "FA12-2024-00088", EXEMPLES / "photo_climatiseur_F7.png", -3)
    photo_client("Barista S2", "C9", "BS2-2025-03150", EXEMPLES / "photo_cafe_C9.png", 2)
    print("PDF :", DATA / "manuel_sav.pdf")
    print("Registre :", DATA / "clients.json")
    print("Photos :", sorted(p.name for p in EXEMPLES.iterdir()))
