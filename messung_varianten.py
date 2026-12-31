"""Waeren andere Grundentscheidungen besser? Anzahl und Reichweite der Abstaende, Gas, Zahl der Autos.

    python messung_varianten.py            alle Varianten, messdaten/varianten.csv
    python messung_varianten.py auswerten  Tabelle aus der CSV

Vor dem Messen festgelegt: je Variante 30 Laeufe (Zufallsstarts 0 bis 29, fuer alle Varianten dieselben), 40 Versuche auf
track2. Hauptwert: Versuch der ersten ganzen Runde. Dazu: beste Rundenzeit und Runden des besten Netzes auf 7 unbekannten
Strecken vorwaerts und rueckwaerts. Jede Variante aendert genau eine Sache gegenueber "wie im Spiel". Das Spiel bleibt
unveraendert: Die Werte werden nur in diesem Programm umgestellt.
"""
import contextlib
import csv
import io
import math
import os
import re
import statistics
import sys
import tempfile
from multiprocessing import Pool

LAEUFE, VERSUCHE = 30, 40
DATEI = "messdaten/varianten.csv"
BASIS = {"winkel": [-90, -45, 0, 45, 90], "reichweite": 200, "gas": True, "autos": 50}
VARIANTEN = {
    "wie im Spiel": {},
    "3 Abstaende (-45, 0, 45)": {"winkel": [-45, 0, 45]},
    "3 Abstaende (-90, 0, 90)": {"winkel": [-90, 0, 90]},
    "7 Abstaende (alle 30 Grad)": {"winkel": [-90, -60, -30, 0, 30, 60, 90]},
    "Reichweite 100 px": {"reichweite": 100},
    "Reichweite 300 px": {"reichweite": 300},
    "ohne Gas (festes Tempo)": {"gas": False},
    "20 Autos": {"autos": 20},
    "100 Autos": {"autos": 100},
}


def _lauf(auftrag):
    name, samen = auftrag
    w = dict(BASIS, **VARIANTEN[name])
    sys.argv = [sys.argv[0], "--headless"]
    import neat
    import sim
    import train

    sim.SENSOR_WINKEL[:] = w["winkel"]
    sim.SENSOR_REICHWEITE = w["reichweite"]
    train.DATEI = os.devnull
    text = open("config-neat.txt", encoding="utf-8").read()
    for schluessel, wert in (("pop_size", w["autos"]), ("num_inputs", len(w["winkel"])), ("num_outputs", 2 if w["gas"] else 1)):
        text, n = re.subn(rf"(?m)^({schluessel}\s*=\s*)\S+", rf"\g<1>{wert}", text)
        assert n == 1, schluessel
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, f.name)
    os.remove(f.name)
    train.lade_strecke(["track2"])
    population = neat.Population(cfg, seed=samen)
    with contextlib.redirect_stdout(io.StringIO()):
        population.run(train.bewerte, VERSUCHE)
    erste = next((i + 1 for i, t in enumerate(train.rundenzeiten) if t is not None), 0)
    zeiten = [t for t in train.rundenzeiten if t is not None]

    netz = neat.nn.FeedForwardNetwork.create(population.best_genome, cfg)
    namen = ["track1"] + sorted("teststrecken/" + p[:-4] for p in os.listdir("teststrecken") if p.endswith(".png"))
    fremd = 0
    for strecke in namen:
        for rueck in (False, True):
            auto = sim.Auto(sim.Strecke(strecke, rueckwaerts=rueck))
            while auto.lebt and auto.frames < train.MAX_FRAMES:
                train.steuere(auto, netz)
            fremd += auto.runde_fertig
    return {"variante": name, "samen": samen, "versuch_erste_runde": erste,
            "beste_rundenzeit_s": round(min(zeiten), 2) if zeiten else "", "fremde_runden": int(fremd), "von": 2 * len(namen)}


def messen():
    auftraege = [(n, s) for n in VARIANTEN for s in range(LAEUFE)]
    os.makedirs("messdaten", exist_ok=True)
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool, open(DATEI, "w", newline="", encoding="utf-8") as f:
        schreiber = None
        for i, zeile in enumerate(pool.imap(_lauf, auftraege), 1):
            if schreiber is None:
                schreiber = csv.DictWriter(f, zeile.keys())
                schreiber.writeheader()
            schreiber.writerow(zeile)
            f.flush()
            print(i, "von", len(auftraege), flush=True)


def vorzeichentest(besser, schlechter):
    """Zweiseitiger Vorzeichentest fuer gepaarte Laeufe (Gleichstaende zaehlen nicht)."""
    n, k = besser + schlechter, min(besser, schlechter)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def auswerten():
    zeilen = list(csv.DictReader(open(DATEI, encoding="utf-8")))
    je = {n: {int(z["samen"]): z for z in zeilen if z["variante"] == n} for n in VARIANTEN}
    wert = lambda z: int(z["versuch_erste_runde"]) or math.inf
    print("Variante | Median 1. Runde | nie | frueher/spaeter als Spiel (p) | Rundenzeit | fremde Runden")
    for name, laeufe in je.items():
        if not laeufe:
            continue
        v = [wert(z) for z in laeufe.values()]
        frueher = sum(wert(z) < wert(je["wie im Spiel"][s]) for s, z in laeufe.items())
        spaeter = sum(wert(z) > wert(je["wie im Spiel"][s]) for s, z in laeufe.items())
        t = [float(z["beste_rundenzeit_s"]) for z in laeufe.values() if z["beste_rundenzeit_s"]]
        print(f"{name} | {statistics.median(v)} | {sum(x == math.inf for x in v)} | {frueher}/{spaeter} "
              f"({vorzeichentest(frueher, spaeter):.3f}) | {statistics.median(t):.1f} s | "
              f"{sum(int(z['fremde_runden']) for z in laeufe.values())} von {sum(int(z['von']) for z in laeufe.values())}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    (auswerten if sys.argv[1:] == ["auswerten"] else messen)()
