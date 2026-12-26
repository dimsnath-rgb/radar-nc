#!/usr/bin/env python3
"""Radars de pluie Météo-France (mosaïques 500 m) -> images de données pour les pages radar.
Nouvelle-Calédonie, La Réunion et Antilles.

  python radar.py            une récupération (à planifier toutes les 5 minutes)
  python radar.py --boucle   tourne en continu sur un ordinateur ou un serveur toujours allumé
  python radar.py --info fichier.h5    affiche le contenu d'un fichier

Variables d'environnement :
  MF_API_KEY                                 clé de l'API « Données radar » (portail-api.meteofrance.fr)
  WP_URL, RADAR_CLE                          envoi vers l'extrait WordPress (adresse du site, phrase secrète)
  FTP_HOST, FTP_USER, FTP_PASS, FTP_DIR      ou envoi par FTP (FTP_DIR = dossier « donnees »)
  SORTIE                                     à la place du FTP : dossier local où écrire
  ZONES                                      facultatif, par défaut nc,reunion,antilles
"""
import datetime as dt
import ftplib
import gzip
import io
import json
import os
import sys
import time

import h5py
import numpy as np
import requests
from PIL import Image
from pyproj import CRS, Transformer

RACINE = "https://public-api.meteofrance.fr/public/DPRadar/"
GARDER_HEURES = 24
HORS = 65535                                   # hors couverture radar

# zone affichée : nom dans l'API, puis ouest, est, sud, nord
ZONES = {
    "nc": ("NOUVELLE-CALEDONIE", 161.0, 171.0, -25.5, -17.5),
    "reunion": ("REUNION", 52.5, 58.5, -24.0, -18.0),
    "antilles": ("ANTILLES", -64.5, -58.0, 11.5, 19.5),
}


def mercator(lat):
    return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def grille(zone):
    """Grille de sortie de la zone, environ 500 m par pixel."""
    _, o, e, s, n = ZONES[zone]
    l = int(round((e - o) * 111320 * np.cos(np.radians((s + n) / 2)) / 500))
    h = int(round(l * float(mercator(n) - mercator(s)) / (e - o)))
    return {"ouest": o, "est": e, "sud": s, "nord": n, "largeur": l, "hauteur": h}


def texte(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def attributs(f, chemins):
    """Fusionne les attributs de plusieurs groupes ; le dernier l'emporte."""
    a = {}
    for c in chemins:
        if c in f:
            a.update(f[c].attrs)
    return {k: (v.item() if isinstance(v, np.ndarray) and v.size == 1 else v) for k, v in a.items()}


def lire_odim(contenu):
    """Lit une mosaïque ODIM HDF5. Renvoie les cumuls en centièmes de mm et la géométrie."""
    if contenu[:2] == b"\x1f\x8b":
        contenu = gzip.decompress(contenu)
    if contenu[:8] != b"\x89HDF\r\n\x1a\n":
        raise ValueError(f"ce n'est pas un fichier HDF5 (début : {contenu[:40]!r})")
    with h5py.File(io.BytesIO(contenu), "r") as f:
        brut = f["dataset1/data1/data"][()]
        what = attributs(f, ["what", "dataset1/what", "dataset1/data1/what"])
        dataset = attributs(f, ["dataset1/what"])
        where = attributs(f, ["where", "dataset1/where"])
    grandeur = texte(what.get("quantity", "?"))
    if grandeur != "ACRR":
        raise ValueError(f"grandeur inattendue : {grandeur} (attendu : ACRR, cumul de pluie)")

    mm = brut.astype(np.float64) * float(what.get("gain", 1.0)) + float(what.get("offset", 0.0))
    cumul = np.clip(np.rint(mm * 100), 0, HORS - 1).astype(np.uint16)
    if "undetect" in what:
        cumul[brut == what["undetect"]] = 0
    if "nodata" in what:
        cumul[brut == what["nodata"]] = HORS

    def instant(d, prefixe):
        date, heure = d.get(prefixe + "date"), d.get(prefixe + "time")
        if date is None or heure is None:
            return None
        return dt.datetime.strptime(texte(date) + texte(heure), "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)

    debut, fin = instant(dataset, "start"), instant(dataset, "end")
    moment = fin or instant(what, "")
    periode = round((fin - debut).total_seconds() / 60) if debut and fin and fin > debut else 5
    return cumul, moment, periode, where


def reprojeter(cumul, where, zone):
    """Place la grille Météo-France sur la grille Web Mercator de la carte (plus proche voisin)."""
    h, l = cumul.shape
    vers = Transformer.from_crs("EPSG:4326", CRS.from_proj4(texte(where["projdef"])), always_xy=True)
    x0, y0 = vers.transform(float(where["UL_lon"]), float(where["UL_lat"]))
    dx, dy = float(where["xscale"]), float(where["yscale"])

    # contrôle : le coin opposé doit tomber à la fin de la grille
    if "LR_lon" in where:
        x1, y1 = vers.transform(float(where["LR_lon"]), float(where["LR_lat"]))
        if abs((x1 - x0) / dx - l) > 3 or abs((y0 - y1) / dy - h) > 3:
            raise ValueError("géométrie incohérente entre les coins et la taille des pixels")

    gr = grille(zone)
    larg, haut_px = gr["largeur"], gr["hauteur"]
    lon = gr["ouest"] + (np.arange(larg) + 0.5) * (gr["est"] - gr["ouest"]) / larg
    haut, bas = float(mercator(gr["nord"])), float(mercator(gr["sud"]))
    y = haut - (np.arange(haut_px) + 0.5) * (haut - bas) / haut_px
    lat = np.degrees(2 * np.arctan(np.exp(np.radians(y))) - np.pi / 2)
    sortie = np.full((haut_px, larg), HORS, np.uint16)
    for r in range(haut_px):                    # ligne par ligne pour économiser la mémoire
        X, Y = vers.transform(lon, np.full(larg, lat[r]))
        col = np.floor((X - x0) / dx).astype(np.int64)
        lig = np.floor((y0 - Y) / dy).astype(np.int64)
        ok = (col >= 0) & (col < l) & (lig >= 0) & (lig < h)
        sortie[r, ok] = cumul[lig[ok], col[ok]]
    return sortie


def png(cumuls):
    """Valeur exacte conservée : rouge = octet fort, vert = octet faible."""
    rvb = np.zeros(cumuls.shape + (3,), np.uint8)
    rvb[..., 0] = cumuls >> 8
    rvb[..., 1] = cumuls & 255
    b = io.BytesIO()
    Image.fromarray(rvb, "RGB").save(b, "PNG", compress_level=9)
    return b.getvalue()


class Dossier:
    def __init__(self, chemin):
        self.chemin = chemin
        os.makedirs(chemin, exist_ok=True)

    def lire(self, nom):
        try:
            with open(os.path.join(self.chemin, nom), "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def ecrire(self, nom, contenu):
        tmp = os.path.join(self.chemin, nom + ".tmp")
        with open(tmp, "wb") as f:
            f.write(contenu)
        os.replace(tmp, os.path.join(self.chemin, nom))

    def effacer(self, nom):
        try:
            os.remove(os.path.join(self.chemin, nom))
        except FileNotFoundError:
            pass

    def fermer(self):
        pass


class Ftp:
    def __init__(self, zone):
        self.f = ftplib.FTP_TLS(os.environ["FTP_HOST"], os.environ["FTP_USER"], os.environ["FTP_PASS"], timeout=60)
        self.f.prot_p()
        self.f.cwd(os.environ["FTP_DIR"])
        try:
            self.f.mkd(zone)
        except ftplib.error_perm:              # le dossier existe déjà
            pass
        self.f.cwd(zone)

    def lire(self, nom):
        b = io.BytesIO()
        try:
            self.f.retrbinary("RETR " + nom, b.write)
        except ftplib.error_perm as e:
            if str(e).startswith("550"):
                return None
            raise
        return b.getvalue()

    def ecrire(self, nom, contenu):
        self.f.storbinary("STOR " + nom, io.BytesIO(contenu))

    def effacer(self, nom):
        try:
            self.f.delete(nom)
        except ftplib.error_perm:
            pass

    def fermer(self):
        self.f.quit()


def publier_wordpress(cumul, moment, periode, zone, radars):
    """Envoie une image à l'extrait WordPress, qui tient la liste et efface les anciennes."""
    r = requests.post(
        os.environ["WP_URL"].rstrip("/") + "/?rest_route=/radar-pluie/v1/image",
        headers={"X-Radar-Cle": os.environ["RADAR_CLE"], "User-Agent": "radar-regardsurleciel/1.0"},
        data={"zone": zone, "t": moment.strftime("%Y-%m-%dT%H:%M:%SZ"), "periode": periode,
              "grille": json.dumps(grille(zone)), "radars": json.dumps(list(radars))},
        files={"image": (moment.strftime("%Y%m%d%H%M") + ".png", png(cumul), "image/png")},
        timeout=90, allow_redirects=False)
    if r.status_code != 200:
        raise RuntimeError(f"WordPress a répondu {r.status_code} : {r.text[:300]}")
    return bool(r.json()["publie"])


def publier(cumul, moment, periode, zone, radars=()):
    if os.environ.get("WP_URL"):
        return publier_wordpress(cumul, moment, periode, zone, radars)
    cible = Dossier(os.path.join(os.environ["SORTIE"], zone)) if os.environ.get("SORTIE") else Ftp(zone)
    try:
        brut = cible.lire("index.json")
        index = json.loads(brut) if brut else {"images": []}
        t = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
        if any(i["t"] == t for i in index["images"]):
            return False
        nom = moment.strftime("%Y%m%d%H%M") + ".png"
        cible.ecrire(nom, png(cumul))

        images = sorted(index["images"] + [{"t": t, "f": nom, "periode": periode}], key=lambda i: i["t"])
        limite = (moment - dt.timedelta(hours=GARDER_HEURES)).strftime("%Y-%m-%dT%H:%M:%SZ")
        vieilles = [i for i in images if i["t"] <= limite]
        index = {"maj": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "grille": grille(zone),
                 "radars": list(radars) or index.get("radars", []),
                 "images": [i for i in images if i["t"] > limite]}
        cible.ecrire("index.json", json.dumps(index).encode())
        for i in vieilles:                       # effacées après la mise à jour de la liste
            cible.effacer(i["f"])
        return True
    finally:
        cible.fermer()


def chercher_radars(donnees):
    """Cherche, dans la liste des stations, tout ce qui a un nom et des coordonnées."""
    trouves = []
    if isinstance(donnees, dict):
        d = {str(k).lower(): v for k, v in donnees.items()}
        lat, lon = d.get("lat", d.get("latitude")), d.get("lon", d.get("longitude"))
        nom = d.get("nom", d.get("name", d.get("title")))
        try:
            if nom:
                trouves.append({"nom": str(nom).title(), "lat": float(lat), "lon": float(lon)})
        except (TypeError, ValueError):
            pass
        donnees = list(donnees.values())
    if isinstance(donnees, list):
        for element in donnees:
            trouves += chercher_radars(element)
    return trouves


def appeler(chemin):
    # la documentation officielle écrit /v1/ ; d'autres sources non : on essaie les deux
    for version in ("v1/", ""):
        r = requests.get(RACINE + version + chemin, headers={"apikey": os.environ["MF_API_KEY"]}, timeout=90)
        if r.status_code != 404:
            break
    if r.status_code != 200:
        raise RuntimeError(f"Météo-France a répondu {r.status_code} : {r.text[:300]}")
    return r


def liste_radars():
    try:
        return chercher_radars(appeler("liste-stations").json())
    except Exception as e:                      # facultatif : la pluie ne dépend pas de cette liste
        print("Liste des radars indisponible :", e, flush=True)
        return []


def recuperer():
    zones = [z.strip() for z in os.environ.get("ZONES", "nc,reunion,antilles").split(",") if z.strip()]
    stations, echecs = liste_radars(), []
    for zone in zones:
        try:
            api, o, e, s, n = ZONES[zone]
            r = appeler(f"mosaiques/{api}/observations/LAME_D_EAU/produit?maille=500")
            cumul, moment, periode, where = lire_odim(r.content)
            if moment is None:
                raise ValueError("date absente du fichier")
            ici = [q for q in stations if o <= q["lon"] <= e and s <= q["lat"] <= n]
            nouveau = publier(reprojeter(cumul, where, zone), moment, periode, zone, ici)
            print(f"{zone} {moment:%d/%m/%Y %H:%M} UTC : {'publiée' if nouveau else 'déjà en ligne'}", flush=True)
        except Exception as err:                # une zone en panne n'empêche pas les autres
            echecs.append(f"{zone} : {err}")
    if echecs:
        raise RuntimeError(" | ".join(echecs))


def info(chemin):
    with open(chemin, "rb") as f:
        contenu = f.read()
    if contenu[:2] == b"\x1f\x8b":
        contenu = gzip.decompress(contenu)
    with h5py.File(io.BytesIO(contenu), "r") as f:
        def montrer(nom, objet):
            forme = getattr(objet, "shape", "")
            print(nom, forme, {k: texte(v) if isinstance(v, bytes) else v for k, v in objet.attrs.items()})
        montrer("/", f)
        f.visititems(montrer)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--info":
        info(sys.argv[2])
    elif sys.argv[1:] == ["--boucle"]:
        while True:
            try:
                recuperer()
            except Exception as e:              # on garde la boucle en vie et on affiche l'erreur
                print("Erreur :", e, flush=True)
            time.sleep(120)
    else:
        recuperer()
