"""Station 3 "Wo KI scheitert": Strecken, Netze und Messwerte fuer die vier Vorfuehrungen erzeugen.

Start (im Projektordner):  python station3_erzeugen.py             Strecken + gespeicherte Netze (einige Minuten)
                           python station3_erzeugen.py statistik   dazu die Erfolgsquoten als CSV (lange)

  kreisen    Belohnung = gefahrene Strecke, track2 mit breiterer Strasse und staerkerem Lenken: NEAT lernt Kreise statt Runden
  augen      ein ausgesuchtes NEAT-Netz, bei dem jedes seitliche Auge gebraucht wird
  einseitig  Netz aus Beispielen, die nur Linkskurven enthalten, scheitert an der ersten Rechtskurve
  auswendig  Netz, das nur Ort und Richtung kennt (keine Augen), scheitert, sobald die Strasse verlegt ist
Alle Samen sind fest. Die gelernten Netze liegen als Pickle in ORDNER.
"""
import copy
import csv
import json
import math
import os
import pickle
from multiprocessing import Pool
import random
import sys

import cv2
import neat
import numpy as np

import make_track
from sim import Auto, Strecke

ORDNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "station3")
CONFIG = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "config-neat.txt")
KREIS_BREITER, KREIS_LENKUNG = 15, 12.0   # wie experimente.py: Strasse je Seite breiter, Lenken je Bild
KREIS_FRAMES = 900          # feste Fahrzeit beim Kreisen: 15 s
KREIS_SAMEN = 7
AUGEN_SAMEN, AUGEN_VERSUCH = 17, 30
OVAL_SAMEN = 0
ORT_SAMEN = 3
VERLEGT = (28, 52, 70)      # Baustelle: von Punkt 28 bis 52 der Mittellinie (240 Punkte), hoechstens 70 Pixel nach aussen


def pfad(name):
    return os.path.join(ORDNER, name)


# ---------- Strecken ----------

def speichere_strecke(name, linie, breite=40):
    bild = np.zeros((700, 1000), np.uint8)
    cv2.polylines(bild, [np.array(linie, np.int32).reshape(-1, 1, 2)], True, 255, breite)
    cv2.imwrite(pfad(name + ".png"), bild)
    winkel = math.degrees(math.atan2(linie[1][1] - linie[0][1], linie[1][0] - linie[0][0]))
    punkte = [list(linie[i]) for i in range(6, len(linie), 6)] + [list(linie[0])]
    with open(pfad(name + ".json"), "w") as f:
        json.dump({"start": list(linie[0]), "winkel": winkel, "checkpoints": punkte}, f)


def oval(radius=170, halb=230):
    """Zwei Geraden, zwei Halbkreise. Vorwaerts nur Linkskurven, rueckwaerts nur Rechtskurven."""
    p = [(500 - halb + 2 * halb * i / 60, 350 + radius) for i in range(60)]
    p += [(500 + halb + radius * math.sin(math.pi * i / 60), 350 + radius * math.cos(math.pi * i / 60)) for i in range(60)]
    p += [(500 + halb - 2 * halb * i / 60, 350 - radius) for i in range(60)]
    p += [(500 - halb - radius * math.sin(math.pi * i / 60), 350 - radius * math.cos(math.pi * i / 60)) for i in range(60)]
    return p[20:] + p[:20]


def verlegte_strasse(von, bis, weite):
    """track2, aber zwischen Punkt von und bis der Mittellinie weich nach aussen verschoben."""
    linie, neu = make_track.mittellinie(schwer=True), []
    for i, (x, y) in enumerate(linie):
        if von < i < bis:
            (ax, ay), (bx, by) = linie[i - 1], linie[(i + 1) % len(linie)]
            laenge = math.hypot(bx - ax, by - ay)
            w = weite * math.sin(math.pi * (i - von) / (bis - von)) ** 2
            x, y = x + (by - ay) / laenge * w, y - (bx - ax) / laenge * w
        neu.append((x, y))
    return neu


def strecken():
    os.makedirs(ORDNER, exist_ok=True)
    speichere_strecke("oval", oval())
    speichere_strecke("baustelle", verlegte_strasse(*VERLEGT))


# ---------- Fahren ----------

def fahrt(netz, strecke, frames=2000, blind=(), timeout=True, sicht="augen", spur=None, lenkung_max=None):
    """Eine Fahrt. Gibt das Auto zurueck, dazu auto.weg (Pixel) und auto.drehung (Grad, + = rechtsherum).
    timeout=False: Kreisen ist erlaubt (keine Frist bis zum naechsten Checkpoint)."""
    auto = Auto(strecke, {"lenkung": lenkung_max} if lenkung_max else None)
    auto.weg = auto.drehung = 0.0
    while auto.lebt and auto.frames < frames:
        if not timeout:
            auto.frames_seit_cp = 0
        ein = ort(auto) if sicht == "ort" else [1.0 if i in blind else w for i, w in enumerate(auto.messe_sensoren())]
        lenkung, gas = netz.activate(ein)
        if spur is not None:
            spur.append((auto.x, auto.y, auto.winkel))
        auto.schritt(lenkung, gas)
        auto.weg += auto.tempo
        auto.drehung += max(-1, min(1, lenkung)) * auto.max_lenkung
    return auto


def crash_seite(auto, strecke):
    """'links' oder 'rechts' der Mittellinie in Fahrtrichtung."""
    ecken = strecke.checkpoints + strecke.checkpoints[:1]
    m = np.concatenate([np.linspace(ecken[i], ecken[i + 1], 20, endpoint=False) for i in range(len(ecken) - 1)])
    i = int(((m - [auto.x, auto.y]) ** 2).sum(1).argmin())
    t = m[(i + 1) % len(m)] - m[i - 1]
    return "rechts" if t[0] * (auto.y - m[i][1]) - t[1] * (auto.x - m[i][0]) > 0 else "links"


def neat_netz(genom):
    return neat.nn.FeedForwardNetwork.create(genom, CONFIG)


def evolution(laeufe, versuche, samen, belohnung, **fahren):
    """NEAT. Gibt pro Versuch (bestes Genom, seine Fahrten, alle Genome) zurueck."""
    verlauf = []

    def bewerte(genome, config):
        bestes = None
        for _, g in genome:
            netz = neat_netz(g)
            autos = [fahrt(netz, s, **fahren) for s in laeufe]
            g.fitness = sum(belohnung(a) for a in autos)
            if bestes is None or g.fitness > bestes[0].fitness:
                bestes = (g, autos)
        verlauf.append((copy.deepcopy(bestes[0]), bestes[1], copy.deepcopy([g for _, g in genome])))

    # frische Kopie: neat zaehlt neue Knoten in der Config weiter, sonst haengt das Ergebnis von frueheren Laeufen ab
    neat.Population(copy.deepcopy(CONFIG), seed=samen).run(bewerte, versuche)
    return verlauf


# ---------- 1. Kreisen ----------

def kreist(auto):
    """Mindestens drei volle Drehungen in dieselbe Richtung, kein Crash, nicht im Ziel."""
    return auto.lebt and not auto.runde_fertig and abs(auto.drehung) >= 1080


def kreisen(samen=KREIS_SAMEN, art="weg", versuche=20):
    """Gleiche breite Strasse und gleiches Lenken, nur die Belohnung ist verschieden."""
    belohnung = (lambda a: a.weg) if art == "weg" else (lambda a: a.fitness())
    return evolution([Strecke("track2", schmaler=-KREIS_BREITER)], versuche, samen, belohnung, frames=KREIS_FRAMES, timeout=False,
                     lenkung_max=KREIS_LENKUNG)


# ---------- 3. und 4. Lernen aus Beispielen ----------

class BeispielNetz:
    """Netz mit einer versteckten Schicht, lernt mit Adam. Mit h=8 dasselbe wie beispiele.Netz (Station 2)."""

    def __init__(self, samen, eingaben=5, h=8, streuung=None):
        z = np.random.default_rng(samen)
        if streuung is None:
            self.p = [z.normal(0, 0.5, (eingaben, h)), np.zeros(h), z.normal(0, 0.5, (h, 2)), np.zeros(2)]
        else:   # steilere Startgewichte: das Netz kann feine Unterschiede im Ort lernen
            self.p = [z.normal(0, streuung, (eingaben, h)), z.uniform(-1.5 * streuung, 1.5 * streuung, h),
                      z.normal(0, 0.3, (h, 2)), np.zeros(2)]

    def activate(self, ein):
        W1, b1, W2, b2 = self.p
        return np.tanh(np.tanh(np.asarray(ein) @ W1 + b1) @ W2 + b2)

    def lerne(self, X, Y, epochen, rate):
        """rate: Funktion Epoche -> Lernrate. Gibt den letzten Fehler zurueck."""
        m, v = [np.zeros_like(p) for p in self.p], [np.zeros_like(p) for p in self.p]
        for t in range(1, epochen + 1):
            W1, b1, W2, b2 = self.p
            h = np.tanh(X @ W1 + b1)
            aus = np.tanh(h @ W2 + b2)
            d_aus = 2 * (aus - Y) / len(X) * (1 - aus ** 2)
            d_h = d_aus @ W2.T * (1 - h ** 2)
            for p, g, mi, vi in zip(self.p, [X.T @ d_h, d_h.sum(0), h.T @ d_aus, d_aus.sum(0)], m, v):
                mi[:] = 0.9 * mi + 0.1 * g
                vi[:] = 0.999 * vi + 0.001 * g * g
                p -= rate(t - 1) * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
        return float(((aus - Y) ** 2).mean())


def vorfahrer(augen, gas):
    """Programmierter Fahrer: lenkt immer zur Mitte der Strasse, gleiches Tempo."""
    return max(-1.0, min(1.0, 6 * (augen[3] - augen[1]) + 3 * (augen[4] - augen[0]))), gas


def oval_beispiele(richtungen, gesamt=1800):
    X, Y = [], []
    for rueck in richtungen:
        auto = Auto(Strecke(pfad("oval"), rueckwaerts=rueck))
        for _ in range(gesamt // len(richtungen)):
            augen = auto.messe_sensoren()
            X.append(augen)
            Y.append(vorfahrer(augen, -0.4))
            auto.schritt(*Y[-1])
            if not auto.lebt:
                auto = Auto(auto.strecke)
    return np.array(X), np.array(Y)


def einseitig(samen=OVAL_SAMEN):
    """Zwei Netze, gleich viele Beispiele: eins nur mit Linkskurven, eins mit beiden Richtungen."""
    netze = []
    for richtungen in ((False,), (False, True)):
        n = BeispielNetz(samen)
        n.lerne(*oval_beispiele(richtungen), 100, lambda i: 0.03)
        netze.append(n)
    return netze


def ort(auto):
    """Was das Netz ohne Augen weiss: wo es ist und wohin es zeigt."""
    w = math.radians(auto.winkel)
    return [(auto.x - 500) / 250, (auto.y - 350) / 250, math.cos(w), math.sin(w)]


def auswendig(samen=ORT_SAMEN):
    """Vier Runden auf track2 (mit kleinen Stoessen, damit auch das Zurueckfinden vorkommt). Zwei Netze lernen aus
    denselben Beispielen: eins sieht nur den Ort, eins nur die Augen."""
    z, strecke = random.Random(samen), Strecke("track2")
    O, A, Y = [], [], []
    for _ in range(4):
        auto, stoss = Auto(strecke), 0
        while auto.lebt and auto.frames < 1500:
            augen = auto.messe_sensoren()
            O.append(ort(auto))
            A.append(augen)
            Y.append(vorfahrer(augen, -0.7))
            if auto.frames % 40 == 0:
                stoss = z.choice([-0.6, 0.6])
            gestossen = auto.frames % 40 < 4 and auto.frames > 5
            auto.schritt(stoss if gestossen else Y[-1][0], Y[-1][1])
    merker = BeispielNetz(samen, 4, 64, 3)   # groesser und laenger trainiert: einen Ort auswendig lernen ist schwerer
    merker.lerne(np.array(O), np.array(Y), 2000, lambda i: 0.01 if i < 1000 else 0.003 if i < 1600 else 0.001)
    seher = BeispielNetz(samen)              # dasselbe Netz wie in Station 2
    seher.lerne(np.array(A), np.array(Y), 100, lambda i: 0.03)
    return merker, seher


# ---------- Speichern ----------

def speichere(name, inhalt):
    with open(pfad(name), "wb") as f:
        pickle.dump(inhalt, f)
    print("gespeichert:", name, flush=True)


def erzeuge_kreisen():
    verlauf = kreisen()
    erster = next(i for i, (_, (a,), _) in enumerate(verlauf) if kreist(a))
    normal = kreisen(art="runde", versuche=40)
    speichere("kreisen.pkl", {"versuche": [1, erster + 1, len(verlauf)],
                              "beste": [verlauf[i][0] for i in (0, erster, -1)],
                              "alle": [verlauf[i][2] for i in (0, erster, -1)],
                              "normal": normal[-1][0], "normal_versuch": len(normal)})


def erzeuge_netze():
    erzeuge_kreisen()
    laeufe = [Strecke("track2", rueckwaerts=r, schmaler=s) for s in (0, 6) for r in (False, True)]
    speichere("augen.pkl", evolution(laeufe, AUGEN_VERSUCH, AUGEN_SAMEN, lambda a: a.fitness())[-1][0])
    for name, netze in (("einseitig", einseitig()), ("auswendig", auswendig())):
        # nur Zahlen speichern (Gewichte), keine Klassen: W1, b1, W2, b2
        speichere(name + ".pkl", {"problem": netze[0].p, "vergleich": netze[1].p})


def schreibe_csv(name, zeilen):
    with open(os.path.join("messdaten", f"station3_{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, zeilen[0])
        w.writeheader()
        w.writerows(zeilen)


def _kreisen_zeile(auftrag):
    art, versuche, s = auftrag
    v = kreisen(s, art, versuche)
    k, r = [kreist(a) for _, (a,), _ in v], [a.runde_fertig for _, (a,), _ in v]
    erg = k if art == "weg" else r
    return {"belohnung": art, "samen": s, "erster_erfolg": erg.index(True) + 1 if any(erg) else "",
            "kreist_am_ende": int(k[-1]), "runde_am_ende": int(r[-1]), "weg_ende": round(v[-1][1][0].weg)}


def statistik_kreisen(samen=range(30)):
    auftraege = [(art, versuche, s) for art, versuche in (("weg", 20), ("runde", 40)) for s in samen]
    with Pool(os.cpu_count() or 2) as pool:
        schreibe_csv("kreisen_strasse", pool.map(_kreisen_zeile, auftraege, chunksize=1))


def statistik(samen=range(30)):
    statistik_kreisen(samen)
    zeilen = []
    for s in samen:
        for name, netz in zip(("nur_links", "beide"), einseitig(s)):
            z = {"samen": s, "netz": name}
            for richtung in (False, True):
                st = Strecke(pfad("oval"), rueckwaerts=richtung)
                a = fahrt(netz, st)
                r = "rechtskurven" if richtung else "linkskurven"
                z[r] = round(a.anteil(), 3)
                z[r + "_crash"] = "" if a.runde_fertig else crash_seite(a, st)
            zeilen.append(z)
    schreibe_csv("einseitig", zeilen)
    zeilen = []
    neu = [("track2", False), (pfad("baustelle"), False), ("track2", True), ("track1", False)]
    neu += [("teststrecken/" + t, False) for t in ("t1_breit_sanft", "t2_normal", "t3_schmal", "t4_sehr_schmal",
                                                   "t5_kurvig", "t6_schmal_kurvig")]
    for s in samen:
        for name, sicht, netz in zip(("ort", "augen"), ("ort", "augen"), auswendig(s)):
            z = {"samen": s, "netz": name}
            for n, rueck in neu:
                a = fahrt(netz, Strecke(n, rueckwaerts=rueck), sicht=sicht)
                z[os.path.basename(n) + ("_rueckwaerts" if rueck else "")] = round(a.anteil(), 3)
            zeilen.append(z)
    schreibe_csv("auswendig", zeilen)


if __name__ == "__main__":
    strecken()
    erzeuge_netze()
    if "statistik" in sys.argv:
        statistik()
