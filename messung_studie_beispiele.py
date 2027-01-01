"""Station 2 und Duell auf den 8 Vorlagen-Strecken der Studie (studie5, je Stufe Strecke 01 und 14).
Vorgefahren ist der Testfahrer aus messung_mensch.py, kein Mensch.

Start:  python messung_studie_beispiele.py
Ergebnis: messdaten/studie5_vorfahren.csv, studie5_fair.csv, studie5_duell.csv
"""
import csv
import os
import random
import sys
from multiprocessing import get_context

sys.argv = sys.argv[:1]
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import messung_mensch as M

STRECKEN = tuple(f"studie5/{s}_{n:02d}" for s in ("leicht", "mittel", "schwer", "sehr_schwer") for n in (1, 14))
MINUTEN = (1, 2, 3)   # Vorfahren, Zeit auf der Uhr (Zeitlupe des Spiels)
M.STRECKEN, M.FAIR_SEKUNDEN = STRECKEN, (30,)


def vorfahren(auftrag):
    name, weise, lauf = auftrag
    strecke = M.Strecke(name)
    alle = M.fahre(strecke, M.Mensch(strecke, random.Random(lauf), **M.FAHRWEISEN[weise]),
                   round(max(MINUTEN) * 60 * 60 * M.B.ZEITLUPE))
    zeilen = []
    for minuten in MINUTEN:
        rest, fahrten = round(minuten * 60 * 60 * M.B.ZEITLUPE), []
        for bilder, crash in alle:   # dieselbe Fahrt, frueher abgebrochen
            if rest <= 0:
                break
            fahrten.append((bilder[:rest], crash and len(bilder) <= rest))
            rest -= len(bilder)
        auto = M.teste(M.lerne([(fahrten, 1)], lauf + 1, **M.JETZT), strecke)
        zeilen.append({"strecke": name.split("/")[-1], "fahrweise": weise, "lauf": lauf, "minuten_uhr": minuten,
                       "runde": int(auto.runde_fertig), "anteil": round(auto.anteil(), 3),
                       "crashs_vorfahren": sum(c for _, c in fahrten)})
    return zeilen


if __name__ == "__main__":
    auftraege = [(s, f, lauf) for s in STRECKEN for f in M.FAHRWEISEN for lauf in range(20)]
    with get_context("spawn").Pool() as pool:
        zeilen = [z for teil in pool.map(vorfahren, auftraege, chunksize=1) for z in teil]
    with open("messdaten/studie5_vorfahren.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, zeilen[0].keys())
        w.writeheader()
        w.writerows(zeilen)
    # Duell: dieselben Funktionen wie messung_mensch.py, je Strecke und Fahrweise 3 Laeufe
    for name, messen in (("fair", M.messe_fair), ("duell", M.messe_duell)):
        with open(f"messdaten/mensch_{name}.csv", "rb") as f:
            alt = f.read()   # die Messung auf den urspruenglichen 3 Strecken bleibt erhalten
        messen(3)
        os.replace(f"messdaten/mensch_{name}.csv", f"messdaten/studie5_{name}.csv")
        with open(f"messdaten/mensch_{name}.csv", "wb") as f:
            f.write(alt)
