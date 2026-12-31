"""100 Strecken nach 8 selbst gezeichneten: Ab welchem Versuch schafft NEAT die erste ganze Runde?

    python studie5.py erzeugen   je Stufe 2 Vorlagen (studie5/vorlagen/punkte.json) -> 25 Strecken, fester Zufallsstart
    python studie5.py messen     jede Strecke mit 30 Zufallsstarts, bis zur ersten Runde oder 40 Versuche
"""
import contextlib
import csv
import io
import json
import math
import os
import random
import sys
from multiprocessing import Pool

ORDNER, DATEI = "studie5", "messdaten/studie5_kurve.csv"
STUFEN = ("leicht", "mittel", "schwer", "sehr_schwer")


def erzeugen():
    """Vorlage glaetten; 1 Original, dann Varianten: leicht verformt, gespiegelt, andere Richtung, anderer Start."""
    import numpy as np
    import malen
    import scan

    scan.waehle_breite("normal")
    with open(f"{ORDNER}/vorlagen/punkte.json") as f:
        vorlagen = json.load(f)

    def glaetten(roh):
        p = malen._gleichmaessig(np.array(roh, float), scan.PUNKTE)
        k = 6
        rund = np.vstack([p[-k:], p, p[:k]])
        kern = np.ones(2 * k + 1) / (2 * k + 1)
        p = np.stack([np.convolve(rund[:, j], kern, mode="same")[k:-k] for j in (0, 1)], axis=1)
        return malen._gleichmaessig(p, scan.PUNKTE)

    def ins_bild(p):
        unten, oben = p.min(0), p.max(0)
        mass = min(1, 948 / (oben - unten)[0], 648 / (oben - unten)[1])
        mitte = (unten + oben) / 2
        q = (p - mitte) * mass
        return q + np.clip(mitte, [26 - q[:, 0].min(), 26 - q[:, 1].min()], [974 - q[:, 0].max(), 674 - q[:, 1].max()])

    def passt(p):
        return (p[:, 0].min() >= 23 and p[:, 0].max() <= 977 and p[:, 1].min() >= 23 and p[:, 1].max() <= 677
                and not scan.zu_eng([(float(x), float(y)) for x, y in p]))

    zufall = random.Random(2028)
    for stufe in STUFEN:
        nummer = 0
        for vorlage, anzahl in ((1, 13), (2, 12)):
            basis = ins_bild(glaetten(vorlagen[f"{stufe}_{vorlage}"]))
            k = 0
            while k < anzahl:
                p = basis.copy()
                if k:
                    t = np.linspace(0, 2 * math.pi, len(p), endpoint=False)
                    for achse in (0, 1):
                        for h in (3, 4, 5, 7):
                            p[:, achse] += zufall.uniform(0, 5) * np.sin(h * t + zufall.uniform(0, 6.3))
                    if zufall.random() < .5:
                        p[:, 0] = 1000 - p[:, 0]
                    if zufall.random() < .5:
                        p[:, 1] = 700 - p[:, 1]
                    if zufall.random() < .5:
                        p = p[::-1]
                    p = ins_bild(np.roll(p, zufall.randrange(len(p)), axis=0))
                if not passt(p):
                    assert k, f"Vorlage {stufe}_{vorlage} passt nicht"
                    continue
                k += 1
                nummer += 1
                scan.speichere_strecke([(float(x), float(y)) for x, y in p], f"{ORDNER}/{stufe}_{nummer:02d}")


def lauf(auftrag):
    """Ein Lauf -> je Versuch (Strecke, Start, Versuch, bester Anteil, mittlerer Anteil), Ende nach der ersten Runde."""
    name, seed = auftrag
    import neat
    import train

    train.DATEI = os.devnull
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, "config-neat.txt")
    train.lade_strecke([name])
    zeilen = []

    class Fertig(Exception):
        pass

    def bewerte(genome, config):
        train.bewerte(genome, config)
        autos = train.bewerte.letzte_laeufe[0]
        zeilen.append((name, seed, len(zeilen) + 1, round(max(a.anteil() for a in autos), 4),
                       round(sum(a.anteil() for a in autos) / len(autos), 4)))
        if any(a.runde_fertig for a in autos):
            raise Fertig

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            neat.Population(cfg, seed=seed).run(bewerte, 40)
        except Fertig:
            pass
    return zeilen


def messen():
    namen = [f"{ORDNER}/{s}_{i:02d}" for s in STUFEN for i in range(1, 26)]
    auftraege = [(n, 1000 * (j + 1) + s) for s in range(30) for j, n in enumerate(namen)]
    with Pool(os.cpu_count(), maxtasksperchild=4) as pool, open(DATEI, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strecke", "zufallsstart", "versuch", "bester_anteil", "mittel_anteil"])
        for i, zeilen in enumerate(pool.imap(lauf, auftraege), 1):
            w.writerows(zeilen)
            f.flush()
            if i % 100 == 0:
                print(i, "von", len(auftraege), flush=True)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    was = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.argv = [sys.argv[0], "--headless"]
    {"erzeugen": erzeugen, "messen": messen}[was]()
