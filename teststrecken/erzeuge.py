"""Erzeugt Teststrecken, die beim Training NIE vorkommen (fuer den Overfitting-Test).

Jede Strecke: zufaellige Form (Seed), eigene Breite und Kurvigkeit.
Aufruf aus dem Projektordner: python teststrecken/erzeuge.py
"""
import json
import math
import os
import random
import cv2
import numpy as np

BREITE, HOEHE = 1000, 700
ORDNER = os.path.dirname(os.path.abspath(__file__))
# (Name, Strassenbreite in px, Kurvigkeit, Seed)
STRECKEN = [("t1_breit_sanft", 50, 0.6, 1), ("t2_normal", 40, 1.0, 2), ("t3_schmal", 32, 1.0, 3),
            ("t4_sehr_schmal", 26, 0.9, 4), ("t5_kurvig", 40, 1.5, 5), ("t6_schmal_kurvig", 32, 1.5, 6)]


def mittellinie(kurvig, seed, n=240):
    """Zufaellige geschlossene Kurve: Kreis plus Wellen (Harmonische 2..9)."""
    rnd = random.Random(seed)
    wellen = [(k, rnd.uniform(0.03, 0.12) * kurvig * 3 / k, rnd.uniform(0, 2 * math.pi)) for k in range(2, 10)]
    punkte = []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = 1 + sum(a * math.sin(k * t + ph) for k, a, ph in wellen)
        punkte.append((r * math.cos(t), r * math.sin(t)))
    # ins Bild einpassen (mit Rand)
    xs, ys = [p[0] for p in punkte], [p[1] for p in punkte]
    s = min((BREITE - 140) / (max(xs) - min(xs)), (HOEHE - 140) / (max(ys) - min(ys)))
    return [(70 + (x - min(xs)) * s, 70 + (y - min(ys)) * s) for x, y in punkte]


def ok(linie, breite):
    """Strecke darf sich nicht selbst zu nahe kommen (sonst Abkuerzung durch die Wand)."""
    n = len(linie)
    for i in range(n):
        for j in range(i + 20, n):
            if min(j - i, n - j + i) < 20:
                continue
            if math.dist(linie[i], linie[j]) < breite + 25:
                return False
    return True


def erstelle(name, breite, kurvig, seed):
    while True:   # so lange neue Formen probieren, bis eine gueltig ist
        linie = mittellinie(kurvig, seed)
        if ok(linie, breite):
            break
        seed += 100
    bild = np.zeros((HOEHE, BREITE), dtype=np.uint8)
    cv2.polylines(bild, [np.array(linie, dtype=np.int32).reshape(-1, 1, 2)], True, 255, breite)
    cv2.imwrite(os.path.join(ORDNER, f"{name}.png"), bild)
    winkel = math.degrees(math.atan2(linie[1][1] - linie[0][1], linie[1][0] - linie[0][0]))
    cps = [list(linie[i]) for i in range(6, len(linie), 6)] + [list(linie[0])]
    with open(os.path.join(ORDNER, f"{name}.json"), "w") as f:
        json.dump({"start": list(linie[0]), "winkel": winkel, "checkpoints": cps}, f)
    print(name, "Breite", breite, "Kurvigkeit", kurvig, "Seed", seed)


if __name__ == "__main__":
    for s in STRECKEN:
        erstelle(*s)
