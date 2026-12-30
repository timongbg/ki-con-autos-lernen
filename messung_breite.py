"""Station 1: Wie viele Versuche braucht NEAT bis zur ersten ganzen Runde, wenn dieselbe Strecke schmal, normal oder breit ist?

Start:  python messung_breite.py     (12 Trainings je Strecke und Breite, hoechstens 30 Versuche) -> messdaten/breite.csv
"""
import contextlib
import csv
import io
import json
import os
import statistics
import sys
import tempfile
from multiprocessing import get_context

STRECKEN = ("track2", "messdaten/strecken/gemalt", "messdaten/strecken/papier")


def lauf(auftrag):
    sys.argv = [sys.argv[0], "--headless"]
    with contextlib.redirect_stdout(io.StringIO()):
        import duell
        import numpy as np
        import scan
        from sim import Strecke
        strecke, breite, samen = auftrag
        with open(strecke + ".json") as f:
            daten = json.load(f)
        punkte = np.array([daten["start"]] + daten["checkpoints"][:-1])
        linie = scan._glatt(scan._gleichmaessig(punkte, scan.PUNKTE), 2)   # gleiche Mittellinie fuer alle Breiten
        scan.waehle_breite(breite)
        with tempfile.TemporaryDirectory() as ordner:
            name = os.path.join(ordner, "s")
            scan.speichere_strecke([tuple(map(float, p)) for p in linie], name)
            s = Strecke(name)
        _, stand = duell.lerne_neat(s, versuche=30, samen=samen)
    return {"strecke": strecke.split("/")[-1], "breite": breite, "samen": samen, "erste_runde_versuch": stand["erste"] or ""}


if __name__ == "__main__":
    breiten = ("schmal", "normal", "breit")
    with get_context("spawn").Pool() as pool:
        zeilen = pool.map(lauf, [(s, b, i) for s in STRECKEN for b in breiten for i in range(12)], chunksize=1)
    with open("messdaten/breite.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    for s in STRECKEN:
        for b in breiten:
            v = sorted(z["erste_runde_versuch"] or 99 for z in zeilen if z["strecke"] == s.split("/")[-1] and z["breite"] == b)
            print(f"{s:28s} {b:7s} Median {statistics.median(v)}, {v} (99 = nie)", flush=True)
