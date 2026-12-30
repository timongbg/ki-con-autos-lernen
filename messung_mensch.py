"""Station 2 mit einem Testfahrer, der eher wie ein Mensch faehrt (ohne Fenster, kein echter Mensch!).

Start:  python messung_mensch.py [lernziel] [fahrzeit] [runden] [ueben] [duell] [fair]   (ohne Angabe: alle)

Die Testfahrer in messungen.py lenken direkt nach den 5 Augen. Dann kann das Netz sie leicht nachahmen, denn es sieht
genau dasselbe. Ein Mensch schaut dagegen auf die Strasse voraus, schaetzt ungenau, drueckt Tasten nur an oder aus und
kann sie nicht beliebig schnell wechseln. Genau das macht `Mensch`. Eine Reaktionszeit hat er nicht, und er crasht oft
(im Median 13-mal in 30 s). Er ist ein Pruefstein fuer schwierige Fahrer, kein Ersatz fuer Messungen mit Menschen. Fuenf Fahrweisen, drei Strecken: track2, eine im
Spiel gemalte und eine vom Papier gescannte Strecke (messdaten/strecken/).

lernziel:  Welche Antwort soll das Netz lernen? Die nachlaufende Lenkung (bis 30.12.), die Taste selbst, die Taste einige
           Bilder spaeter, jeweils mit und ohne gespiegelte Beispiele. 30 s Vorfahren.
fahrzeit:  Hilft laengeres Vorfahren? 10, 30, 60 und 120 s Spielzeit, frueheres und jetziges Lernen.
runden:    Wie viele Lernrunden? 0 bis 1500, jetziges Lernen.
ueben:     Netz scheitert: 5 oder 10 s nachueben, 4 Punkte vor dem Crash oder ab Start. Frueheres und jetziges Lernen.
duell:     Wie geht das Duell (duell.py) im Schnitt aus? Je Lauf ein NEAT-Training mit 20 Versuchen und ein Netz aus 30 s
           Vorfahren. Dann eine Runde auf der geuebten Strecke und auf 6 fremden (teststrecken/).
fair:      Duell bei gleicher Fahrzeit: NEAT uebt nur, bis alle Autos zusammen so lange gefahren sind wie der Testfahrer
           (30 s bis 5 min auf der Uhr, dazu 10 min). Dann eine Runde des besten Netzes bis dahin gegen das Netz aus Beispielen.
Gemessen wird immer: Schafft das Netz die ganze Runde? Ergebnis: messdaten/mensch_*.csv
"""
import csv
import math
import os
import random
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
WAHL, sys.argv = sys.argv[1:], sys.argv[:1]   # train.py liest sonst die Woerter als Streckennamen
import numpy as np

import beispiele as B
from sim import Auto, Strecke

STRECKEN = ("track2", "messdaten/strecken/gemalt", "messdaten/strecken/papier")
FAHRWEISEN = {   # takt: so viele Bilder bleibt eine Taste mindestens; irrtum: Grad; gas: wie gern er Gas gibt
    "geuebt": dict(takt=3, irrtum=4), "normal": dict(), "nervoes": dict(irrtum=11), "ohne_gas": dict(gas=0),
    "anfaenger": dict(takt=7, irrtum=11, versatz=3)}


def mittellinie(strecke):
    """Punkte alle 4 Pixel auf der Linie Start, Checkpoints, Start."""
    p = np.array([strecke.start] + strecke.checkpoints[:-1], float)
    q = np.vstack([p, p[:1]])
    weg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    z = np.arange(0, weg[-1], 4)
    return np.stack([np.interp(z, weg, q[:, j]) for j in (0, 1)], 1)


class Mensch:
    def __init__(self, strecke, zufall, takt=5, irrtum=7, voraus=45, totzone=8, gas=0.3, versatz=2.0):
        self.linie, self.zufall = mittellinie(strecke), zufall
        self.takt, self.irrtum, self.voraus, self.totzone = takt, irrtum, voraus, totzone
        self.gas, self.versatz = gas, versatz
        self.neu()

    def neu(self):
        self.stelle, self.neben, self.fehler, self.taste, self.warte = None, 0.0, 0.0, 0, 0
        self.gibt_gas = False

    def _winkel_zu(self, auto, punkt):
        ziel = math.degrees(math.atan2(punkt[1] - auto.y, punkt[0] - auto.x))
        return (ziel - auto.winkel + 180) % 360 - 180

    def tasten(self, auto):
        """(-1 links, 0 nichts, 1 rechts), Gas ja/nein"""
        abstand, n = np.hypot(*(self.linie - (auto.x, auto.y)).T), len(self.linie)
        if self.stelle is None:
            self.stelle = int(abstand.argmin())
        else:
            nahe = (self.stelle + np.arange(-5, 25)) % n
            self.stelle = int(nahe[abstand[nahe].argmin()])
        self.neben = 0.97 * self.neben + self.zufall.gauss(0, self.versatz)          # zielt mal zu weit links oder rechts
        self.fehler = 0.9 * self.fehler + self.zufall.gauss(0, self.irrtum * 0.44)   # schaetzt die Richtung ungenau
        if self.warte <= 0:
            i = self.stelle + int(self.voraus * max(1, auto.tempo / 3.2)) // 4
            quer = self.linie[(i + 1) % n] - self.linie[(i - 1) % n]
            quer = quer / (np.hypot(*quer) + 1e-9)
            ziel = self.linie[i % n] + np.array([-quer[1], quer[0]]) * max(-12, min(12, self.neben))
            w = self._winkel_zu(auto, ziel) + self.fehler
            neu = 0 if abs(w) < self.totzone else (1 if w > 0 else -1)
            if neu != self.taste:
                self.taste, self.warte = neu, self.takt + self.zufall.choice((0, 0, 1, 2))
            gerade = max(abs(self._winkel_zu(auto, self.linie[(self.stelle + j) % n])) for j in (12, 24, 36)) < 10
            self.gibt_gas = self.gas > 0 and gerade and self.zufall.random() < self.gas + 0.3
        self.warte -= 1
        return self.taste, self.gibt_gas


def fahre(strecke, mensch, bilder, nr=0):
    """Wie beispiele.fahre_selbst. Liste aus (Fahrt, Crash?), eine Fahrt = [(Augen, Lenkung, Taste, Gas), ...]"""
    fahrten, fahrt, auto, lenkung = [], [], B.auto_ab(strecke, nr), 0.0
    mensch.neu()
    for _ in range(bilder):
        augen = auto.messe_sensoren()
        taste, gas = mensch.tasten(auto)
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, taste - lenkung))
        gas = 1.0 if gas else B.GAS_NORMAL
        fahrt.append((augen, lenkung, taste, gas))
        auto.schritt(lenkung, gas)
        if not auto.lebt:
            fahrten.append((fahrt, not auto.runde_fertig))
            fahrt, auto, lenkung = [], B.auto_ab(strecke, nr), 0.0
            mensch.neu()
    return fahrten + [(fahrt, False)]


def beispiele(fahrten, taste=True, voraus=B.TASTE_VORAUS, spiegeln=True):
    X, Y = [], []
    for fahrt, crash in fahrten:
        ende = min(len(fahrt) - (B.WEG_VOR_CRASH if crash else 0), len(fahrt) - voraus)
        for i in range(max(0, ende)):
            X.append(fahrt[i][0])
            Y.append((fahrt[i + voraus][2 if taste else 1], fahrt[i][3]))
    X, Y = np.array(X, float).reshape(-1, 5), np.array(Y, float).reshape(-1, 2)
    return (np.vstack([X, X[:, ::-1]]), np.vstack([Y, Y * (-1, 1)])) if spiegeln else (X, Y)


FRUEHER = dict(taste=False, voraus=0, spiegeln=False, runden=100)   # so lernte Station 2 bis zum 30.12.2026
JETZT = dict(taste=True, voraus=B.TASTE_VORAUS, spiegeln=True, runden=B.EPOCHEN)


def lerne(teile, samen, taste, voraus, spiegeln, runden):
    """teile: Liste aus (Fahrten, Gewicht)"""
    X, Y = [], []
    for fahrten, mal in teile:
        x, y = beispiele(fahrten, taste, voraus, spiegeln)
        X += [x] * mal
        Y += [y] * mal
    X, Y, netz = np.vstack(X), np.vstack(Y), B.Netz(samen)
    if len(X):
        for _ in range(runden):
            netz.lerne(X, Y)
    return netz


def teste(netz, strecke):
    a = Auto(strecke)
    while a.lebt and a.frames < 4000:
        a.schritt(*netz.aktiviere(a.messe_sensoren()))
    return a


def _lauf(auftrag):
    was, name, weise, lauf = auftrag
    strecke = Strecke(name)

    def mensch(plus=0):
        return Mensch(strecke, random.Random(lauf + plus), **FAHRWEISEN[weise])

    zeilen = []

    def merke(bedingung, netz):
        a = teste(netz, strecke)
        zeilen.append({"strecke": name.split("/")[-1], "fahrweise": weise, "lauf": lauf, "bedingung": bedingung,
                       "runde": int(a.runde_fertig), "anteil": round(a.anteil(), 3)})
        return a

    fahrten = fahre(strecke, mensch(), 7200 if was == "fahrzeit" else 1800)
    if was == "lernziel":
        merke("frueher", lerne([(fahrten, 1)], lauf + 1, **FRUEHER))
        merke("frueher, gespiegelt", lerne([(fahrten, 1)], lauf + 1, **{**FRUEHER, "spiegeln": True}))
        merke("Lenkung 4 Bilder spaeter, gespiegelt",
              lerne([(fahrten, 1)], lauf + 1, **{**FRUEHER, "spiegeln": True, "voraus": 4}))
        for v in (0, 1, 2, 3, 4, 6):
            for sp in (False, True):
                merke(f"Taste {v} Bilder spaeter" + (", gespiegelt" if sp else ""),
                      lerne([(fahrten, 1)], lauf + 1, True, v, sp, 100))
        merke("jetzt", lerne([(fahrten, 1)], lauf + 1, **JETZT))
    elif was == "fahrzeit":
        for sekunden in (10, 30, 60, 120):
            teil, rest = [], sekunden * 60
            for fahrt, crash in fahrten:
                if len(fahrt) >= rest:
                    teil.append((fahrt[:rest], False))
                    break
                teil.append((fahrt, crash))
                rest -= len(fahrt)
            merke(f"frueher {sekunden} s", lerne([(teil, 1)], lauf + 1, **FRUEHER))
            merke(f"jetzt {sekunden} s", lerne([(teil, 1)], lauf + 1, **JETZT))
    elif was == "runden":
        (X, Y), netz = beispiele(fahrten), B.Netz(lauf + 1)
        for e in range(1501):
            if e in (0, 10, 20, 50, 100, 200, 400, 1500):
                merke(f"{e} Lernrunden", netz)
            netz.lerne(X, Y)
    elif was == "ueben":
        for art, wie in (("frueher", FRUEHER), ("jetzt", JETZT)):
            a = merke(f"{art}, vorher", lerne([(fahrten, 1)], lauf + 1, **wie))
            if a.runde_fertig:
                continue
            for wo, nr in (("vor dem Crash", max(0, a.cp_gesamt - B.VOR_DEM_CRASH)), ("ab Start", 0)):
                for sekunden in (5, 10):
                    neu = fahre(strecke, mensch(500), sekunden * 60, nr)
                    merke(f"{art}, {sekunden} s {wo}",
                          lerne([(fahrten, 1), (neu, B.UEBEN_ZAEHLT)], lauf + 1, **wie))
    return zeilen


def _duell_lauf(auftrag):
    import duell
    name, weise, lauf, nr = auftrag   # nr: eigener Samen je NEAT-Training, sonst zaehlte dasselbe Training mehrfach
    strecke = Strecke(name)
    fahrten = fahre(strecke, Mensch(strecke, random.Random(lauf), **FAHRWEISEN[weise]), 1800)
    netz = lerne([(fahrten, 1)], lauf + 1, **JETZT)
    neat_netz, stand = duell.lerne_neat(strecke, samen=nr)
    ergebnisse = []
    for wo in [name] + sorted("teststrecken/" + p[:-4] for p in os.listdir("teststrecken") if p.endswith(".png")):
        for wer, a in zip(("NEAT", "Netz"), duell.fahre_beide(neat_netz, netz, strecke if wo == name else Strecke(wo))):
            ergebnisse.append({"gelernt_auf": name.split("/")[-1], "fahrweise": weise, "lauf": lauf, "gefahren_auf": wo.split("/")[-1],
                               "fremd": int(wo != name), "wer": wer, "runde": int(a.runde_fertig), "anteil": round(a.anteil(), 3),
                               "zeit_s": round(a.frames / 60, 2) if a.runde_fertig else "",
                               "erste_runde_versuch": stand["erste"] or "", "neat_fahrzeit_min": round(stand["bilder"] / 3600, 1),
                               "neat_crashs": stand["crashs"], "crashs_vorfahren": sum(c for _, c in fahrten)})
    return ergebnisse


def messe_duell(laeufe=4):
    from multiprocessing import get_context
    from statistics import median
    auftraege = [(s, f, lauf) for s in STRECKEN for f in FAHRWEISEN for lauf in range(laeufe)]
    auftraege = [(*a, nr) for nr, a in enumerate(auftraege)]
    with get_context("spawn").Pool() as pool:
        z = [x for teil in pool.map(_duell_lauf, auftraege, chunksize=1) for x in teil]
    with open("messdaten/mensch_duell.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, z[0].keys())
        w.writeheader()
        w.writerows(z)
    for fremd in (0, 1):
        for wer in ("NEAT", "Netz"):
            t = [x for x in z if x["fremd"] == fremd and x["wer"] == wer]
            zeiten = [x["zeit_s"] for x in t if x["runde"]]
            print(f"duell: {'fremde Strecken' if fremd else 'geuebte Strecke'} {wer}: {len(zeiten)}/{len(t)} Runden, Median {median(zeiten)} s "
                  f"({min(zeiten)} bis {max(zeiten)})")
    eigene = [x for x in z if not x["fremd"] and x["wer"] == "NEAT"]
    erste = [x["erste_runde_versuch"] or 99 for x in eigene]
    print(f"duell: NEAT erste Runde in Versuch {median(erste)} (Median), {sum(e == 99 for e in erste)} von {len(erste)} nie; "
          f"Fahrzeit {median(x['neat_fahrzeit_min'] for x in eigene)} min, Crashs {median(x['neat_crashs'] for x in eigene)}, "
          f"Crashs beim Vorfahren {median(x['crashs_vorfahren'] for x in eigene)}", flush=True)


FAIR_SEKUNDEN = (30, 60, 120, 180, 240, 300, 600)      # auf der Uhr, in der Zeitlupe des Spiels


def _fair_lauf(auftrag):
    import duell
    name, weise, lauf, nr = auftrag
    strecke = Strecke(name)
    alle = fahre(strecke, Mensch(strecke, random.Random(lauf), **FAHRWEISEN[weise]), round(FAIR_SEKUNDEN[-1] * 60 * B.ZEITLUPE))
    ergebnisse = []
    for sekunden in FAIR_SEKUNDEN:
        rest = round(sekunden * 60 * B.ZEITLUPE)
        budget, fahrten = rest, []
        for bilder, crash in alle:       # dieselbe Fahrt, frueher abgebrochen
            if rest <= 0:
                break
            fahrten.append((bilder[:rest], crash and len(bilder) <= rest))
            rest -= len(bilder)
        netz = lerne([(fahrten, 1)], lauf + 1, **JETZT)

        class Halt(Exception):
            pass

        def pause(neat_netz, stand):
            raise Halt(neat_netz, stand)
        try:
            duell.lerne_neat(strecke, versuche=200, samen=nr, pause_nach=budget, pause=pause)
        except Halt as h:
            neat_netz, stand = h.args
        a, b = duell.fahre_beide(neat_netz, netz, strecke)
        ergebnisse.append({"gelernt_auf": name.split("/")[-1], "fahrweise": weise, "lauf": lauf, "sekunden_uhr": sekunden,
                           "fahrzeit_s": round(budget / 60, 1), "sieger": duell.sieger(a, b) or "gleich",
                           "neat_fahrten": stand["fahrten"], "neat_runde": int(a.runde_fertig), "neat_anteil": round(a.anteil(), 3),
                           "vorfahren_fahrten": len(fahrten), "netz_runde": int(b.runde_fertig), "netz_anteil": round(b.anteil(), 3),
                           "netz_zeit_s": round(b.frames / 60, 2) if b.runde_fertig else ""})
    return ergebnisse


def messe_fair(laeufe=4):
    from multiprocessing import get_context
    from statistics import median
    auftraege = [(s, f, lauf) for s in STRECKEN for f in FAHRWEISEN for lauf in range(laeufe)]
    auftraege = [(*a, nr) for nr, a in enumerate(auftraege)]
    with get_context("spawn").Pool() as pool:
        z = [x for teil in pool.map(_fair_lauf, auftraege, chunksize=1) for x in teil]
    with open("messdaten/mensch_fair.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, z[0].keys())
        w.writeheader()
        w.writerows(z)
    for s in FAIR_SEKUNDEN:
        t = [x for x in z if x["sekunden_uhr"] == s]
        print(f"fair: {s} s Uhr: Netz {sum(x['netz_runde'] for x in t)}/{len(t)} Runden, Median "
              f"{median(x['netz_zeit_s'] for x in t if x['netz_runde'])} s, {median(x['vorfahren_fahrten'] for x in t)} Fahrten | "
              f"NEAT {sum(x['neat_runde'] for x in t)}/{len(t)} Runden, Median {median(x['neat_anteil'] for x in t):.0%} der Strecke, "
              f"{median(x['neat_fahrten'] for x in t)} Fahrten | Sieger Netz {sum(x['sieger'] == 'Netz' for x in t)}, "
              f"NEAT {sum(x['sieger'] == 'NEAT' for x in t)}", flush=True)


def messe(was, laeufe=20):
    from multiprocessing import get_context
    auftraege = [(was, s, f, lauf) for s in STRECKEN for f in FAHRWEISEN for lauf in range(laeufe)]
    with get_context("spawn").Pool() as pool:
        zeilen = [z for teil in pool.map(_lauf, auftraege, chunksize=5) for z in teil]
    with open(f"messdaten/mensch_{was}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    print(f"{was}: ganze Runden (gesamt | " + " | ".join(s.split('/')[-1] for s in STRECKEN) + ")")
    for b in dict.fromkeys(z["bedingung"] for z in zeilen):
        t = [z for z in zeilen if z["bedingung"] == b]
        je = [[z["runde"] for z in t if z["strecke"] == s.split("/")[-1]] for s in STRECKEN]
        print(f"  {b:42s} {sum(z['runde'] for z in t):3d}/{len(t)} | " + " | ".join(f"{sum(j)}/{len(j)}" for j in je), flush=True)


if __name__ == "__main__":
    for was in WAHL or ("lernziel", "fahrzeit", "runden", "ueben", "duell", "fair"):
        {"duell": messe_duell, "fair": messe_fair}.get(was, lambda: messe(was))()
