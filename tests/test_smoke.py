"""Schnelltests: laeuft die Simulation, das Training (ohne Fenster) und der Scan?
Start:  python tests/test_smoke.py
"""
import os
import sys
import tempfile

wurzel = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(wurzel)                      # sim.py und scan.py suchen Dateien im aktuellen Ordner
sys.path.insert(0, wurzel)
sys.argv = [sys.argv[0], "--headless"]   # train.py liest sys.argv

import cv2
import neat
import numpy as np
import make_vorlage as V
import scan
import train
from sim import Strecke, Auto


def test_strecke_und_auto():
    for rueck in (False, True):
        for schmal in (0, 6):
            s = Strecke("track2", rueckwaerts=rueck, schmaler=schmal)
            assert s.checkpoints and s.ist_strasse(*s.start)
            a = Auto(s)
            for _ in range(30):
                a.schritt(0.0, 0.0)
            assert 0.0 <= a.anteil() <= 1.0


def test_training_ohne_fenster():
    train.DATEI = os.path.join(tempfile.mkdtemp(), "netz.pkl")   # nicht das echte bestes_netz.pkl ueberschreiben
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(wurzel, "config-neat.txt"))
    neat.Population(config).run(train.bewerte, 2)
    assert len(train.verlauf) == 2 and os.path.exists(train.DATEI)


def blatt(mit_linie):
    """Kuenstliches Foto der Vorlage: 4 Marker, optional eine schwarze Ellipse durch den Start-Pfeil."""
    bild = np.full((V.H, V.B, 3), 255, np.uint8)
    for nr, (ex, ey) in V.MARKER_ECKEN.items():
        m = np.array(V.marker_bild(nr))
        bild[ey - V.MARKER // 2: ey + V.MARKER // 2, ex - V.MARKER // 2: ex + V.MARKER // 2] = m
    if mit_linie:
        mitte = (V.B // 2, V.FY + V.FELD_H // 2)
        achsen = (1000, V.FELD_H // 2 - 240)    # unterster Punkt liegt genau am Start
        cv2.ellipse(bild, mitte, achsen, 0, 0, 360, (20, 20, 20), 40)
    return cv2.cvtColor(bild, cv2.COLOR_RGB2BGR)


def test_scan_gute_zeichnung():
    name = os.path.join(tempfile.mkdtemp(), "besucher")
    scan.scanne(blatt(True), name)
    s = Strecke(name)
    assert len(s.checkpoints) > 10 and s.ist_strasse(*s.start)


def test_scan_leeres_blatt():
    try:
        scan.scanne(blatt(False), os.path.join(tempfile.mkdtemp(), "x"))
    except scan.ScanFehler:
        return
    raise AssertionError("leeres Blatt haette einen ScanFehler geben muessen")


if __name__ == "__main__":
    tests = [t for n, t in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "Tests bestanden")
