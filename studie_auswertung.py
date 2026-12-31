"""Auswertung zu studie.py: Was macht eine Strecke schwer?

    python studie_auswertung.py pruefen   Gegenprobe: jede Strecke bekommt eigene Zufallsstarts (messdaten/studie_seeds.csv)
    python studie_auswertung.py teststrecke  track2 zum Vergleich (messdaten/studie_track2.csv)
    python studie_auswertung.py           Kennwerte je Strecke, Spearman-Zusammenhang, Bild docs/studie.png

Drei Kennwerte, vor dem Vergleich festgelegt: engste Kurve (Radius), Laenge, Zahl der Richtungswechsel.
"""
import csv
import json
import math
import os
import random
import statistics
import sys
from multiprocessing import Pool

import studie

ROH, PRUEF = "messdaten/studie.csv", "messdaten/studie_seeds.csv"
SCHRITT, BOGEN = 10, 8          # Mittellinie alle 10 px, Kurve ueber 80 px gemessen


def mittellinie(name):
    """Geschlossene Linie durch die Checkpoints (Catmull-Rom), in gleichen Abstaenden."""
    with open(name + ".json") as f:
        daten = json.load(f)
    p = [((c[0] + c[2]) / 2, (c[1] + c[3]) / 2) if len(c) == 4 else (c[0], c[1]) for c in daten["checkpoints"]]
    dicht = []
    for i in range(len(p)):
        a, b, c, d = (p[(i + k - 1) % len(p)] for k in range(4))
        for j in range(20):
            t = j / 20
            dicht.append(tuple(0.5 * (2 * b[x] + (c[x] - a[x]) * t + (2 * a[x] - 5 * b[x] + 4 * c[x] - d[x]) * t * t
                                      + (3 * b[x] - a[x] - 3 * c[x] + d[x]) * t ** 3) for x in (0, 1)))
    laenge = sum(math.dist(dicht[i - 1], dicht[i]) for i in range(len(dicht)))
    n = round(laenge / SCHRITT)
    punkte, weg, ziel = [], 0.0, 0.0
    for i in range(len(dicht)):
        a, b = dicht[i], dicht[(i + 1) % len(dicht)]
        d = math.dist(a, b)
        while d and ziel < weg + d and len(punkte) < n:
            t = (ziel - weg) / d
            punkte.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            ziel += laenge / n
        weg += d
    return punkte, laenge


def kennwerte(name):
    p, laenge = mittellinie(name)
    n = len(p)
    winkel = [math.atan2(p[(i + 1) % n][1] - p[i][1], p[(i + 1) % n][0] - p[i][0]) for i in range(n)]
    dreh = [math.remainder(winkel[(i + BOGEN) % n] - winkel[i], math.tau) for i in range(n)]
    radius = BOGEN * laenge / n / max(abs(w) for w in dreh)
    seiten = [w > 0 for w in dreh if abs(w) > math.radians(20)]      # fast gerade zaehlt nicht
    wechsel = sum(seiten[i] != seiten[i - 1] for i in range(len(seiten)))
    return {"radius_px": radius, "laenge_px": laenge, "wechsel": wechsel}


def lies(pfad):
    je = {}
    with open(pfad) as f:
        for z in csv.DictReader(f):
            je.setdefault(z["strecke"], []).append(int(z["versuch_erste_runde"]) or math.inf)
    return je


def raenge(x):
    s = sorted(x)
    return [s.index(v) + (s.count(v) - 1) / 2 for v in x]


def spearman(x, y):
    try:
        return statistics.correlation(raenge(x), raenge(y))
    except statistics.StatisticsError:
        return 0.0


def intervall(x, y):
    """95-%-Bereich durch Ziehen mit Zuruecklegen ueber die Strecken."""
    z = random.Random(1)
    r = sorted(spearman([x[i] for i in w], [y[i] for i in w])
               for w in ([z.randrange(len(x)) for _ in x] for _ in range(5000)))
    return r[125], r[4874]


def pruefen():
    namen = sorted(lies(ROH))
    # Startzahl haengt nur am Namen der Strecke, neue Strecken aendern alte Ergebnisse nicht
    auftraege = [(n, 1000 * int(n[-2:]) + (500000 if "hand_" in n else 0) + s)
                 for n in namen for s in range(studie.STARTS)]
    with Pool(max(1, os.cpu_count() - 1), maxtasksperchild=1) as pool:
        zeilen = pool.map(studie._lauf, auftraege, chunksize=1)
    with open(PRUEF, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strecke", "zufallsstart", "versuch_erste_runde"])
        w.writerows(zeilen)
    studie.zusammenfassung(zeilen)


def teststrecke():
    """track2 mit 30 eigenen Zufallsstarts (100 bis 129), sonst wie in der Studie."""
    with Pool(max(1, os.cpu_count() - 1), maxtasksperchild=1) as pool:
        z = pool.map(studie._lauf, [("track2", s) for s in range(100, 130)], chunksize=1)
    with open("messdaten/studie_track2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["strecke", "zufallsstart", "versuch_erste_runde"])
        w.writerows(z)
    print(kennwerte("track2"), "Median", statistics.median(v or math.inf for _, _, v in z))


def auswerten():
    """Zufallsstrecken und gemalte Strecken immer getrennt."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for pfad in (ROH, PRUEF):
        if not os.path.exists(pfad):
            continue
        alle = lies(pfad)
        for art in ("zufall", "hand"):
            je = {n: v for n, v in alle.items() if os.path.basename(n).startswith(art)}
            if len(je) < 3:
                continue
            namen = sorted(je)
            median = [statistics.median(je[n]) for n in namen]
            k = [kennwerte(n) for n in namen]
            print(f"\n{pfad}, {art}: {len(namen)} Strecken, Median je Strecke {min(median)} bis {max(median)}")
            for feld in k[0]:
                x = [w[feld] for w in k]
                r, (u, o) = spearman(x, median), intervall(x, median)
                print(f"  {feld:10s} {min(x):6.0f} bis {max(x):6.0f}   rho {r:+.2f}  ({u:+.2f} bis {o:+.2f})")
    je = lies(PRUEF if os.path.exists(PRUEF) else ROH)
    namen = sorted(je)
    fig, achsen = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    titel = {"radius_px": "engste Kurve (Radius in px)", "laenge_px": "Länge (px)", "wechsel": "Richtungswechsel"}
    for ax, (feld, text) in zip(achsen, titel.items()):
        for art, farbe, wer in (("zufall", "#111111", "Zufallsstrecken"), ("hand", "#C8102E", "gemalt")):
            n = [s for s in namen if os.path.basename(s).startswith(art)]
            if n:
                ax.scatter([kennwerte(s)[feld] for s in n], [statistics.median(je[s]) for s in n],
                           color=farbe, label=wer)
        ax.set_xlabel(text)
    achsen[0].set_ylabel("erste Runde in Versuch (Median)")
    achsen[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig("docs/studie.png", dpi=150)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    was = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.argv = [sys.argv[0], "--headless"]
    {"pruefen": pruefen, "teststrecke": teststrecke}.get(was, auswerten)()
