"""NEAT gegen Netz aus Beispielen bei gleich viel Fahrzeit, fuer alle Zahlen des Vergleichs.

Start:  python messung_gleich.py

Budget in gefahrenen Bildern (60 je Sekunde): Beim Netz zaehlt die Fahrt des simulierten Fahrers, bei NEAT die Fahrzeit
aller Autos zusammen. Gleiche Fahrzeit heisst nicht gleiche Information: Das Netz sieht zu jedem Bild die richtige Taste,
NEAT bekommt je Auto nur eine Punktzahl. 3 Strecken x 5 Testfahrer x 4 Laeufe, je eine Runde auf der geuebten und auf
6 fremden Strecken. Ergebnis: messdaten/gleich.csv
"""
import csv
import os
import random
from multiprocessing import get_context
from statistics import mean, median

import messung_mensch as M

MINUTEN = (0.5, 2, 5, 10, 30, 60)


def _lauf(auftrag):
    import duell
    from sim import Strecke
    name, weise, lauf, nr = auftrag
    strecke = Strecke(name)
    fremde = ["teststrecken/" + p[:-4] for p in sorted(os.listdir("teststrecken")) if p.endswith(".png")]
    alle = M.fahre(strecke, M.Mensch(strecke, random.Random(lauf), **M.FAHRWEISEN[weise]), round(MINUTEN[-1] * 3600))
    zeilen = []
    for minuten in MINUTEN:
        budget = rest = round(minuten * 3600)
        fahrten = []
        for bilder, crash in alle:       # dieselbe Fahrt, frueher abgebrochen
            if rest <= 0:
                break
            fahrten.append((bilder[:rest], crash and len(bilder) <= rest))
            rest -= len(bilder)
        netz = M.lerne([(fahrten, 1)], lauf + 1, **M.JETZT)

        class Halt(Exception):
            pass

        def pause(neat_netz, stand):
            raise Halt(neat_netz, stand)
        try:
            duell.lerne_neat(strecke, versuche=100000, samen=nr, pause_nach=budget, pause=pause)
        except Halt as h:
            neat_netz, stand = h.args
        else:
            raise RuntimeError("NEAT endete vor dem Budget")
        for wo in [name] + fremde:
            for wer, a in zip(("NEAT", "Netz"), duell.fahre_beide(neat_netz, netz, strecke if wo == name else Strecke(wo))):
                zeilen.append({"gelernt_auf": name.split("/")[-1], "fahrweise": weise, "lauf": lauf, "minuten": minuten,
                               "gefahren_auf": wo.split("/")[-1], "fremd": int(wo != name), "wer": wer,
                               "runde": int(a.runde_fertig), "zeit_s": round(a.frames / 60, 2) if a.runde_fertig else "",
                               "neat_versuch": stand["versuch"]})
    return zeilen


if __name__ == "__main__":
    auftraege = [(s, f, lauf) for s in M.STRECKEN for f in M.FAHRWEISEN for lauf in range(4)]
    auftraege = [(*a, nr) for nr, a in enumerate(auftraege)]
    with get_context("spawn").Pool() as pool:
        z = []
        for i, teil in enumerate(pool.imap(_lauf, auftraege, chunksize=1), 1):
            z += teil
            print(i, "von", len(auftraege), flush=True)
    with open("messdaten/gleich.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, z[0].keys())
        w.writeheader()
        w.writerows(z)
    for m in MINUTEN:
        for wer in ("NEAT", "Netz"):
            for fremd in (0, 1):
                t = [x for x in z if x["minuten"] == m and x["wer"] == wer and x["fremd"] == fremd]
                zeiten = [x["zeit_s"] for x in t if x["runde"]]
                print(f"{m:5} min {wer:4} {'fremd ' if fremd else 'geuebt'} {len(zeiten):3}/{len(t)} "
                      f"Median {median(zeiten) if zeiten else '-'} s, NEAT-Versuch {median(x['neat_versuch'] for x in t)}")
