"""50-Strecken-Studie: In welchem Versuch schafft NEAT die erste ganze Runde?

    python studie.py              20 eigene Strecken malen (studie/hand_01 ... hand_20), Abbrechen mit der Ruecktaste
    python studie.py erzeugen     30 zufaellige Strecken (studie/zufall_01 ... zufall_30), jedes Mal dieselben
    python studie.py messen       jede Strecke mit 10 Zufallsstarts, Ergebnis in messdaten/studie.csv

Alle Strecken haben die normale Strassenbreite. Ein Lauf endet bei der ersten ganzen Runde, spaetestens nach Versuch 40.
"""
import contextlib
import csv
import glob
import io
import math
import os
import random
import statistics
import sys
from multiprocessing import Pool

ORDNER = "studie"
ANZAHL_HAND, ANZAHL_ZUFALL, STARTS, GRENZE = 20, 30, 10, 40


def _pfad(art, nr):
    return f"{ORDNER}/{art}_{nr:02d}"


def malen():
    """Mal-Bildschirm aus dem Spiel, eine Strecke nach der anderen. Vorhandene werden uebersprungen."""
    import pygame
    import malen as brett
    import scan
    import stationen

    brett.breite_geklickt = lambda e, y: False      # Breite fest, sonst sind die Strecken nicht vergleichbar
    brett.zeichne_breiten = lambda y: None
    scan.waehle_breite("normal")
    for nr in range(1, ANZAHL_HAND + 1):
        if os.path.exists(_pfad("hand", nr) + ".json"):
            continue
        pygame.display.set_caption(f"Studie: Strecke {nr} von {ANZAHL_HAND} (Ruecktaste = Pause)")
        try:
            if brett.zeichne(_pfad("hand", nr)) is None:
                break
        except stationen.Leerlauf:
            break
    fertig = len(glob.glob(f"{ORDNER}/hand_*.json"))
    print(f"{fertig} von {ANZAHL_HAND} Strecken gespeichert in {os.path.abspath(ORDNER)}")


def erzeugen():
    """30 geschlossene Runden aus zufaelligen Wellen um eine Ellipse, mit fester Zufallszahl."""
    import malen as brett
    import scan

    scan.waehle_breite("normal")
    zufall = random.Random(2026)
    nr = 1
    while nr <= ANZAHL_ZUFALL:
        wellen = [(k, zufall.uniform(0, 0.55 / k), zufall.uniform(0, 2 * math.pi)) for k in (2, 3, 4, 5)]
        punkte = []
        for i in range(240):
            t = 2 * math.pi * i / 240
            r = 1 + sum(a * math.sin(k * t + p) for k, a, p in wellen)
            punkte.append((scan.BREITE / 2 + 330 * r * math.cos(t), scan.HOEHE / 2 + 215 * r * math.sin(t)))
        if any(not (45 < x < scan.BREITE - 45 and 45 < y < scan.HOEHE - 45) for x, y in punkte):
            continue                                # waere am Bildrand abgeschnitten
        try:
            brett.strecke_aus_punkten(punkte, _pfad("zufall", nr))
        except scan.ScanFehler:
            continue                                # kreuzt sich oder ist zu eng
        nr += 1
    print(f"{ANZAHL_ZUFALL} Strecken in {ORDNER}/")


def _lauf(auftrag):
    """Ein Lauf: (Strecke, Zufallsstart) -> Versuch der ersten ganzen Runde, 0 = bis zur Grenze keine."""
    name, seed = auftrag
    import neat
    import train

    train.DATEI = os.devnull
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, "config-neat.txt")
    train.lade_strecke([name])

    class Fertig(Exception):
        pass

    versuch = [0]

    def bewerte(genome, config):
        versuch[0] += 1
        train.bewerte(genome, config)
        if any(a.runde_fertig for a in train.bewerte.letzte_laeufe[0]):
            raise Fertig

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            neat.Population(cfg, seed=seed).run(bewerte, GRENZE)
        except Fertig:
            return name, seed, versuch[0]
    return name, seed, 0


def zusammenfassung(zeilen):
    for art in ("hand", "zufall", ""):
        werte = [v or math.inf for n, _, v in zeilen if os.path.basename(n).startswith(art)]
        if not werte:
            continue
        m = statistics.median(werte)
        print(f"{art or 'alle':7s} {len(werte)} Laeufe: Median {'ueber ' + str(GRENZE) if m == math.inf else m}, "
              f"schon in Versuch 1: {sum(v == 1 for v in werte)}, nie bis {GRENZE}: {sum(v == math.inf for v in werte)}")


def messen():
    namen = sorted(p[:-5] for p in glob.glob(f"{ORDNER}/*.json"))
    auftraege = [(n.replace("\\", "/"), s) for n in namen for s in range(STARTS)]
    print(f"{len(namen)} Strecken, {len(auftraege)} Laeufe. Das dauert einige Minuten.")
    with Pool(max(1, (os.cpu_count() or 2) - 1), maxtasksperchild=1) as pool:
        zeilen = []
        for i, z in enumerate(pool.imap(_lauf, auftraege), 1):
            zeilen.append(z)
            if i % 20 == 0:
                print(f"{i} von {len(auftraege)}", flush=True)
    os.makedirs("messdaten", exist_ok=True)
    with open("messdaten/studie.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strecke", "zufallsstart", "versuch_erste_runde"])
        w.writerows(zeilen)
    zusammenfassung(zeilen)


if __name__ == "__main__":
    was = sys.argv[1] if len(sys.argv) > 1 else "malen"
    if was != "malen":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        sys.argv = [sys.argv[0], "--headless"]
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(ORDNER, exist_ok=True)
    {"malen": malen, "erzeugen": erzeugen, "messen": messen}[was]()
