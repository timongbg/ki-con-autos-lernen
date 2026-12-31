"""4 x 25 Strecken: Ab welchem Versuch schafft NEAT die erste ganze Runde, und wie weit kommt man ohne Lernen?

    python studie4.py erzeugen    je 25 Strecken in vier Stufen (studie4/), jedes Mal dieselben
    python studie4.py messen      jede Strecke mit 30 Zufallsstarts, mit NEAT und ohne Lernen (messdaten/studie4.csv)
    python studie4.py             Auswertung je Stufe und Bild docs/studie4.png (braucht matplotlib)

Die Stufen sind vor der Messung an der Form festgelegt (docs/studiendesign.md): Wechsel links/rechts und Radius der
engsten Kurve. "Ohne Lernen" heisst: in jedem Versuch 50 neue Netze mit den Anfangsgewichten von NEAT, keine Auswahl.
"""
import contextlib
import csv
import io
import math
import os
import random
import statistics
import sys
from multiprocessing import Pool

import studie
import studie_auswertung as A

ORDNER, DATEI = "studie4", "messdaten/studie4.csv"
ANZAHL, STARTS, GRENZE = 25, 30, 40
#         Name            Wechsel    Radius in px
STUFEN = {"leicht":       ((0, 0),   (75, 999)),
          "mittel":       ((2, 4),   (60, 75)),
          "schwer":       ((6, 8),   (48, 60)),
          "sehr_schwer":  ((10, 99), (35, 48))}
WELLEN = [((2, 3), 0.2), ((2, 3, 4, 5), 0.55), ((3, 5, 7), 0.7), ((4, 5, 6, 7), 0.6), ((5, 6, 7, 8), 0.6), ((2, 6, 8), 0.9)]


def stufe(k):
    for name, ((w0, w1), (r0, r1)) in STUFEN.items():
        if w0 <= k["wechsel"] <= w1 and r0 <= k["radius_px"] < r1:
            return name


def erzeugen():
    """Zufaellige Wellen um eine Ellipse. Jede Strecke wird vermessen und kommt nur in die Stufe, zu der ihre Form passt."""
    import malen as brett
    import scan

    scan.waehle_breite("normal")
    zufall = random.Random(2027)
    voll = dict.fromkeys(STUFEN, 0)
    probe = f"{ORDNER}/probe"
    versuch = 0
    while any(n < ANZAHL for n in voll.values()):
        ks, hoehe = WELLEN[versuch % len(WELLEN)]
        versuch += 1
        wellen = [(k, zufall.uniform(0, hoehe / k), zufall.uniform(0, 2 * math.pi)) for k in ks]
        punkte = []
        for i in range(400):
            t = 2 * math.pi * i / 400
            r = 1 + sum(a * math.sin(k * t + p) for k, a, p in wellen)
            punkte.append((scan.BREITE / 2 + 330 * r * math.cos(t), scan.HOEHE / 2 + 215 * r * math.sin(t)))
        if any(not (45 < x < scan.BREITE - 45 and 45 < y < scan.HOEHE - 45) for x, y in punkte):
            continue
        try:
            brett.strecke_aus_punkten(punkte, probe)
        except scan.ScanFehler:
            continue
        s = stufe(A.kennwerte(probe))
        if s and voll[s] < ANZAHL:
            voll[s] += 1
            for endung in (".json", ".png"):
                os.replace(probe + endung, f"{ORDNER}/{s}_{voll[s]:02d}{endung}")
    for endung in (".json", ".png"):
        if os.path.exists(probe + endung):
            os.remove(probe + endung)
    print(voll, f"aus {versuch} Versuchen")


def ohne_lernen(auftrag):
    """In jedem Versuch 50 frische Netze. -> Versuch der ersten ganzen Runde, 0 = bis zur Grenze keine."""
    name, seed = auftrag
    import neat
    import train

    train.DATEI = os.devnull
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, "config-neat.txt")
    train.lade_strecke([name])
    with contextlib.redirect_stdout(io.StringIO()):
        for versuch in range(1, GRENZE + 1):
            autos = neat.Population(cfg, seed=seed * 100 + versuch).population
            train.bewerte(list(autos.items()), cfg)
            if any(a.runde_fertig for a in train.bewerte.letzte_laeufe[0]):
                return name, seed, versuch
    return name, seed, 0


def _auftrag(a):
    verfahren, name, seed = a
    v = (studie._lauf if verfahren == "neat" else ohne_lernen)((name, seed))[2]
    return verfahren, name, seed, v


def messen():
    namen = [f"{ORDNER}/{s}_{i:02d}" for s in STUFEN for i in range(1, ANZAHL + 1)]
    auftraege = [(v, n, 1000 * (j + 1) + s) for j, n in enumerate(namen) for v in ("neat", "ohne") for s in range(STARTS)]
    random.Random(0).shuffle(auftraege)
    with Pool(os.cpu_count(), maxtasksperchild=4) as pool, open(DATEI, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["verfahren", "strecke", "zufallsstart", "versuch_erste_runde"])
        for i, z in enumerate(pool.imap_unordered(_auftrag, auftraege), 1):
            w.writerow(z)
            f.flush()
            if i % 100 == 0:
                print(i, "von", len(auftraege), flush=True)


def auswerten():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    je = {}
    with open(DATEI) as f:
        for z in csv.DictReader(f):
            je.setdefault((z["verfahren"], z["strecke"]), []).append(int(z["versuch_erste_runde"]) or math.inf)
    fig, ax = plt.subplots(figsize=(9, 4))
    for verfahren, farbe, text, weg in (("neat", "#C8102E", "NEAT", -0.17), ("ohne", "#777777", "ohne Lernen", 0.17)):
        for i, s in enumerate(STUFEN):
            strecken = [v for (vf, n), v in je.items() if vf == verfahren and os.path.basename(n).rsplit("_", 1)[0] == s]
            mediane = [statistics.median(v) for v in strecken]      # erst je Strecke, dann je Stufe
            geloest = sum(x < math.inf for v in strecken for x in v) / sum(map(len, strecken))
            erster = sum(x == 1 for v in strecken for x in v) / sum(map(len, strecken))
            m = statistics.median(mediane)
            print(f"{s:12s} {verfahren:5s} Strecken {len(strecken)}  Median {m}  geloest {geloest:.0%}  Versuch 1 {erster:.0%}")
            ax.scatter([i + weg] * len(mediane), [min(x, GRENZE + 3) for x in mediane], color=farbe, alpha=0.35, s=18)
            ax.plot([i + weg - 0.12, i + weg + 0.12], [min(m, GRENZE + 3)] * 2, color=farbe, lw=4,
                    label=text if i == 0 else None)
    ax.set_xticks(range(4), [s.replace("_", " ") for s in STUFEN])
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, GRENZE + 3], ["1", "2", "5", "10", "20", "nie"])
    ax.minorticks_off()
    ax.set_ylabel("erste Runde in Versuch (Median je Strecke)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("docs/studie4.png", dpi=150)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(ORDNER, exist_ok=True)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    was = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.argv = [sys.argv[0], "--headless"]
    {"erzeugen": erzeugen, "messen": messen}.get(was, auswerten)()
