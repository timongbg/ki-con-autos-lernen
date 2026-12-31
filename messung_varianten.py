"""Waeren andere Grundentscheidungen besser? Anzahl und Reichweite der Abstaende, Gas, Zahl der Autos.

    python messung_varianten.py            alle Varianten, messdaten/varianten.csv
    python messung_varianten.py auswerten  Tabelle aus der CSV
    python messung_varianten.py strecken   Gegenprobe auf anderen Strecken, messdaten/varianten_strecken.csv
    python messung_varianten.py kontrolle  Reichweite oder Zahlengroesse? messdaten/varianten_kontrolle.csv
    python messung_varianten.py auswahl    Eltern, unveraenderte Beste, Tempo-Bonus, Abbruchzeit, messdaten/varianten_auswahl.csv
    python messung_varianten.py netz       Zahl versteckter Knoten in Station 2, messdaten/varianten_netz.csv
    python messung_varianten.py standard   Kandidaten fuer den neuen Standard, messdaten/varianten_standard.csv
    python messung_varianten.py station2   Reichweite beim Lernen aus Beispielen, messdaten/varianten_station2.csv

Vor dem Messen festgelegt: je Variante 30 Laeufe (Zufallsstarts 0 bis 29, fuer alle Varianten dieselben), 40 Versuche auf
track2. Hauptwert: Versuch der ersten ganzen Runde. Dazu: beste Rundenzeit und Runden des besten Netzes auf 7 unbekannten
Strecken vorwaerts und rueckwaerts. Jede Variante aendert genau eine Sache gegenueber "wie im Spiel". Das Spiel bleibt
unveraendert: Die Werte werden nur in diesem Programm umgestellt.

Gegenprobe (festgelegt nach dem ersten Ergebnis, vor dem Messen der Gegenprobe): Gilt der Unterschied auch beim Lernen auf
anderen Strecken? 7 Strecken (track1 und teststrecken/), je 20 Zufallsstarts, nur der Versuch der ersten Runde, hoechstens
40. Varianten: wie im Spiel, Reichweite 100 und 300, 7 Abstaende, ohne Gas. Gewertet je Strecke der Median.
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
DATEI_STRECKEN = "messdaten/varianten_strecken.csv"
GEGENPROBE = ["wie im Spiel", "Reichweite 100 px", "Reichweite 300 px", "7 Abstaende (alle 30 Grad)", "ohne Gas (festes Tempo)"]
BASIS = {"winkel": [-90, -45, 0, 45, 90], "reichweite": 200, "gas": True, "autos": 50, "faktor": 1, "start": 0.2, "schritt": 0.2, "tempo": 4.0, "eltern": 0.2, "beste": 2, "bonus": 20.0, "abbruch": 150}
# Vor dem Messen festgelegt: wie die Hauptmessung (30 Zufallsstarts, 40 Versuche auf track2, Vergleich mit "wie im Spiel")
AUSWAHL = {"Eltern: beste 10 %": {"eltern": 0.1}, "Eltern: beste 50 %": {"eltern": 0.5},
           "0 Beste unveraendert": {"beste": 0}, "5 Beste unveraendert": {"beste": 5},
           "ohne Tempo-Bonus": {"bonus": 0.0}, "Abbruch nach 75 Bildern": {"abbruch": 75},
           "Abbruch nach 300 Bildern": {"abbruch": 300}}
# Kontrolle: Eine kurze Reichweite macht die Zahlen ins Netz auch groesser (Abstand / Reichweite). Was davon wirkt?
KONTROLLE = {"200 px, Werte verdoppelt": {"faktor": 2}, "100 px, Werte halbiert": {"reichweite": 100, "faktor": 0.5},
             # nachtraeglich ergaenzt (nach der ersten Kontrolle), erkundend:
             "Startwerte 0,4": {"start": 0.4}, "Mutationsschritt 0,4": {"schritt": 0.4},
             "beides 0,4": {"start": 0.4, "schritt": 0.4},
             "300 px, Zahlen wie bei 200 px": {"reichweite": 300, "faktor": 1.5},
             "300 px, Zahlen wie bei 100 px": {"reichweite": 300, "faktor": 3},
             "ohne Gas, Tempo 7": {"gas": False, "tempo": 7.0}}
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


def _aufbauen(name, strecke):
    """Werte der Variante setzen und die Strecke laden. Gibt (train, sim, neat, config) zurueck."""
    w = dict(BASIS, **{**VARIANTEN, **KONTROLLE, **AUSWAHL, **STANDARD, **TEILER300}[name])
    sys.argv = [sys.argv[0], "--headless"]
    import neat
    import sim
    import train

    sim.SENSOR_WINKEL[:] = w["winkel"]
    sim.SENSOR_REICHWEITE = w["reichweite"]
    sim.GESCHWINDIGKEIT = w["tempo"]
    sim.ZEIT_BONUS_MAX = w["bonus"]
    sim.TIMEOUT_FRAMES = w["abbruch"]
    train.DATEI = os.devnull
    if w["faktor"] != 1:
        messen_ohne = sim.Auto.messe_sensoren

        def skaliert(auto):
            auto.sensoren = [x * w["faktor"] for x in messen_ohne(auto)]
            return auto.sensoren
        sim.Auto.messe_sensoren = skaliert
    text = open("config-neat.txt", encoding="utf-8").read()
    for schluessel, wert in (("pop_size", w["autos"]), ("num_inputs", len(w["winkel"])), ("num_outputs", 2 if w["gas"] else 1),
                             ("weight_init_stdev", w["start"]), ("bias_init_stdev", w["start"]),
                             ("weight_mutate_power", w["schritt"]), ("bias_mutate_power", w["schritt"]),
                             ("survival_threshold", w["eltern"]), ("elitism", w["beste"])):
        text, n = re.subn(rf"(?m)^({schluessel}\s*=\s*)\S+", rf"\g<1>{wert}", text)
        assert n == 1, schluessel
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(text)
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, f.name)
    os.remove(f.name)
    train.lade_strecke([strecke])
    return train, sim, neat, cfg


def _bis_zur_runde(auftrag):
    name, samen, strecke = auftrag
    train, _, neat, cfg = _aufbauen(name, strecke)

    class Fertig(Exception):
        pass

    def bewerte(genome, config):
        train.bewerte(genome, config)
        if train.rundenzeiten[-1] is not None:
            raise Fertig

    erste = 0
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            neat.Population(cfg, seed=samen).run(bewerte, VERSUCHE)
        except Fertig:
            erste = len(train.rundenzeiten)
    return {"variante": name, "strecke": strecke, "samen": samen, "versuch_erste_runde": erste}


def _namen():
    return ["track1"] + sorted("teststrecken/" + p[:-4] for p in os.listdir("teststrecken") if p.endswith(".png"))


def _lauf(auftrag):
    name, samen = auftrag
    train, sim, neat, cfg = _aufbauen(name, "track2")
    population = neat.Population(cfg, seed=samen)
    with contextlib.redirect_stdout(io.StringIO()):
        population.run(train.bewerte, VERSUCHE)
    erste = next((i + 1 for i, t in enumerate(train.rundenzeiten) if t is not None), 0)
    zeiten = [t for t in train.rundenzeiten if t is not None]

    netz = neat.nn.FeedForwardNetwork.create(population.best_genome, cfg)
    namen = _namen()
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


def strecken():
    auftraege = [(v, s, n) for v in GEGENPROBE for n in _namen() for s in range(20)]
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool, open(DATEI_STRECKEN, "w", newline="", encoding="utf-8") as f:
        schreiber = csv.DictWriter(f, ["variante", "strecke", "samen", "versuch_erste_runde"])
        schreiber.writeheader()
        for i, zeile in enumerate(pool.imap(_bis_zur_runde, auftraege), 1):
            schreiber.writerow(zeile)
            f.flush()
            print(i, "von", len(auftraege), flush=True)
    zeilen = list(csv.DictReader(open(DATEI_STRECKEN, encoding="utf-8")))
    for v in GEGENPROBE:
        je = []
        for n in _namen():
            w = [int(z["versuch_erste_runde"]) or math.inf for z in zeilen if z["variante"] == v and z["strecke"] == n]
            je.append(statistics.median(w))
        nie = sum(z["variante"] == v and z["versuch_erste_runde"] == "0" for z in zeilen)
        print(f"{v} | Median je Strecke {je} | nie {nie} von {20 * len(je)}")


def kontrolle(gruppe=KONTROLLE, datei="messdaten/varianten_kontrolle.csv"):
    auftraege = [(n, s) for n in gruppe for s in range(LAEUFE)]
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool:
        zeilen = pool.map(_lauf, auftraege, chunksize=1)
    with open(datei, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    for n in gruppe:
        t = [z for z in zeilen if z["variante"] == n]
        print(n, "| Median", statistics.median(z["versuch_erste_runde"] or math.inf for z in t),
              "| nie", sum(not z["versuch_erste_runde"] for z in t), "| fremde", sum(z["fremde_runden"] for z in t))


def _beispiele(auftrag):
    reichweite, strecke, weise, lauf = auftrag
    sys.argv = [sys.argv[0]]
    import random
    import sim
    sim.SENSOR_REICHWEITE = reichweite
    import messung_mensch as M
    s = M.Strecke(strecke)
    fahrten = M.fahre(s, M.Mensch(s, random.Random(lauf), **M.FAHRWEISEN[weise]), 1800)
    a = M.teste(M.lerne([(fahrten, 1)], lauf + 1, **M.JETZT), s)
    return {"reichweite": reichweite, "strecke": strecke, "fahrweise": weise, "lauf": lauf, "runde": int(a.runde_fertig)}


# Neuer Standard fuer Station 1 (Wunsch: nicht so schnell die ganze Strecke). Vor dem Messen festgelegt: gesucht ist
# Median erste Runde auf track2 zwischen 13 und 18 Versuchen und mindestens 28 von 30 Laeufen innerhalb der 30 Versuche am Stand.
# Nach der ersten Runde geaendert (neues Ziel des Ausstellers): moeglichst viele Laeufe mit erster Runde in Versuch 8 bis 15.
STANDARD = {f"Start {a}, Schritt {b}": {"start": a, "schritt": b}
            for a, b in ((0.1, 0.2), (0.2, 0.1), (0.1, 0.1), (0.05, 0.1), (0.05, 0.2), (0.1, 0.05),
                         (0.1, 0.15), (0.2, 0.15), (0.05, 0.15), (0.15, 0.15))}


NEU = "durch 300, Start 0.15, Schritt 0.25"   # gewaehlt (einstellungen.py), Gegenprobe auf den 7 anderen Strecken


def standard():
    kontrolle(STANDARD, "messdaten/varianten_standard.csv")


def standard_strecken():
    auftraege = [(NEU, s, n) for n in _namen() for s in range(20)]
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool:
        zeilen = pool.map(_bis_zur_runde, auftraege, chunksize=1)
    with open("messdaten/varianten_standard_strecken.csv", "w", newline="", encoding="utf-8") as f:
        schreiber = csv.DictWriter(f, ["variante", "strecke", "samen", "versuch_erste_runde"])
        schreiber.writeheader()
        schreiber.writerows(zeilen)
    je = [statistics.median(z["versuch_erste_runde"] or math.inf for z in zeilen if z["strecke"] == n) for n in _namen()]
    print(f"{NEU} | Median je Strecke {je} | nie {sum(not z['versuch_erste_runde'] for z in zeilen)} von {len(zeilen)}")


# Station 1 teilt Abstaende immer durch 300 (bei 200 px Sicht: Faktor 2/3). Neuer Standard dafuer. Vor dem Messen
# festgelegt: moeglichst viele Laeufe mit erster Runde in Versuch 8 bis 15, hoechstens 1 von 30 Laeufen ohne Runde in 30.
TEILER300 = {f"durch 300, Start {a}, Schritt {b}": {"faktor": 2 / 3, "start": a, "schritt": b}
             for a, b in ((0.1, 0.2), (0.15, 0.2), (0.2, 0.2), (0.15, 0.25), (0.2, 0.25), (0.15, 0.15))}


def teiler300():
    kontrolle(TEILER300, "messdaten/varianten_teiler300.csv")


def station2():
    import messung_mensch as M
    auftraege = [(r, s, f, lauf) for r in (100, 200, 300) for s in M.STRECKEN for f in M.FAHRWEISEN for lauf in range(20)]
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool:
        zeilen = pool.map(_beispiele, auftraege, chunksize=1)
    with open("messdaten/varianten_station2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    for r in (100, 200, 300):
        t = [z["runde"] for z in zeilen if z["reichweite"] == r]
        print(f"Reichweite {r} px: {sum(t)}/{len(t)} Runden")


def auswahl():
    kontrolle(AUSWAHL, "messdaten/varianten_auswahl.csv")


def _netz(auftrag):
    knoten, strecke, weise, lauf = auftrag
    sys.argv = [sys.argv[0]]
    import random
    import messung_mensch as M
    M.B.VERSTECKT = knoten
    s = M.Strecke(strecke)
    fahrten = M.fahre(s, M.Mensch(s, random.Random(lauf), **M.FAHRWEISEN[weise]), 1800)
    a = M.teste(M.lerne([(fahrten, 1)], lauf + 1, **M.JETZT), s)
    return {"knoten": knoten, "strecke": strecke, "fahrweise": weise, "lauf": lauf, "runde": int(a.runde_fertig)}


def netz():
    import messung_mensch as M
    groessen = (1, 2, 4, 8, 16, 32)
    auftraege = [(k, s, f, lauf) for k in groessen for s in M.STRECKEN for f in M.FAHRWEISEN for lauf in range(20)]
    with Pool(os.cpu_count() or 2, maxtasksperchild=1) as pool:
        zeilen = pool.map(_netz, auftraege, chunksize=1)
    with open("messdaten/varianten_netz.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    for k in groessen:
        t = [z["runde"] for z in zeilen if z["knoten"] == k]
        print(f"{k} versteckte Knoten | {sum(t)}/{len(t)} Runden")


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
    {"auswerten": auswerten, "strecken": strecken, "kontrolle": kontrolle, "station2": station2, "auswahl": auswahl, "netz": netz, "standard": standard, "teiler300": teiler300, "standard_strecken": standard_strecken}.get((sys.argv[1:] or [""])[0], messen)()
