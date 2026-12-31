"""Hilft "Kurve ueben" wirklich? Testfahrer aus messung_mensch.py (kein Mensch!).

Start:  python messung_ueben.py

Netze, die nach 30 s Vorfahren rausfliegen, ueben die Stelle ein- oder zweimal je 10 s (Spielzeit).
frueher: ab der Strassenmitte vor der Stelle, Netz lernt von vorn mit allen Beispielen.
jetzt:   uebernehmen in der Lage, in der die KI ankommt (beispiele.uebernahmen), Netz lernt weiter (beispiele.weiterlernen).
"Geschafft" = das Netz kommt danach an der Stelle vorbei. Ergebnis: messdaten/mensch_ueben_stelle.csv
"""
import copy
import csv
import random

import messung_mensch as M   # setzt auch die Umgebung fuer den Lauf ohne Fenster
import numpy as np

import beispiele as B
from sim import Auto, Strecke

# "sauber" zielt fast fehlerfrei und wechselt die Tasten schnell. So jemand zeigt nie, wie man sich aus schiefer Lage rettet.
M.FAHRWEISEN["sauber"] = dict(takt=2, irrtum=2, versatz=0.5)
FAHRWEISEN = ("sauber", "geuebt", "normal", "nervoes")
LAEUFE = 60          # je Strecke und Fahrweise so viele Fahrer probieren; es zaehlen nur die, deren Netz scheitert


def vorbei(a, ziel):
    return a.runde_fertig or a.cp_gesamt >= ziel


def uebe(mensch, lagen, strecke, stueck=10 ** 6):
    """Wie beispiele.uebe fuer 10 s, ohne Fenster."""
    fahrten, fahrt, versuch, lenkung = [], [], 0, 0.0
    auto = copy.copy(lagen[0])
    start_cp = auto.cp_gesamt
    mensch.neu()
    for _ in range(B.UEBUNGSZEIT):
        augen = auto.messe_sensoren()
        taste, gas = mensch.tasten(auto)
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, taste - lenkung))
        gas = 1.0 if gas else B.GAS_NORMAL
        fahrt.append((augen, lenkung, taste, gas))
        auto.schritt(lenkung, gas)
        if not auto.lebt or auto.cp_gesamt - start_cp >= stueck:
            fahrten.append((fahrt, not auto.lebt and not auto.runde_fertig))
            versuch += 1
            fahrt, auto, lenkung = [], copy.copy(lagen[versuch % len(lagen)]), 0.0
            start_cp = auto.cp_gesamt
            mensch.neu()
    return fahrten + [(fahrt, False)]


def _lauf(auftrag):
    name, weise, lauf = auftrag
    strecke = Strecke(name)

    def mensch(plus):
        return M.Mensch(strecke, random.Random(lauf + plus), **M.FAHRWEISEN[weise])
    fahrten = M.fahre(strecke, mensch(0), 1800)
    netz = M.lerne([(fahrten, 1)], lauf + 1, **M.JETZT)
    a = M.teste(netz, strecke)
    if a.runde_fertig:
        return []
    nr = max(0, a.cp_gesamt - B.VOR_DEM_CRASH)
    ziel = min(a.cp_gesamt + 4, len(strecke.checkpoints))   # deutlich an der Crash-Stelle vorbei (rund 200 Pixel weiter)
    zeile = {"strecke": name.split("/")[-1], "fahrweise": weise, "lauf": lauf}
    # frueher
    alte, neu = netz, []
    for k in (1, 2):
        neu += uebe(mensch(500 * k), [B.auto_ab(strecke, nr)], strecke)
        alte = M.lerne([(fahrten, 1), (neu, B.UEBEN_ZAEHLT)], lauf + 1, **M.JETZT)
        e = M.teste(alte, strecke)
        zeile[f"frueher_{k}"], zeile[f"frueher_runde_{k}"] = int(vorbei(e, ziel)), int(e.runde_fertig)
    # jetzt: dieselbe Rechnung wie im Spiel
    X, Y = M.beispiele(fahrten, spiegeln=False)
    X, Y, jetzt, geuebt = list(X), list(Y), netz, 0
    for k in (1, 2):
        x, y = M.beispiele(uebe(mensch(500 * k), B.uebernahmen(jetzt, strecke, nr) or B.schiefe_starts(strecke, nr), strecke, B.UEBEN_STUECK),
                          spiegeln=False)
        X += list(x)
        Y += list(y)
        geuebt += len(x)
        jetzt = B.weiterlernen(jetzt, X, Y, geuebt, strecke)
        e = M.teste(jetzt, strecke)
        zeile[f"jetzt_{k}"], zeile[f"jetzt_runde_{k}"] = int(vorbei(e, ziel)), int(e.runde_fertig)
    return [zeile]


if __name__ == "__main__":
    from multiprocessing import get_context
    auftraege = [(s, f, lauf) for s in M.STRECKEN for f in FAHRWEISEN for lauf in range(LAEUFE)]
    with get_context("spawn").Pool() as pool:
        z = [x for teil in pool.map(_lauf, auftraege, chunksize=1) for x in teil]
    with open("messdaten/mensch_ueben_stelle.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, z[0].keys())
        w.writeheader()
        w.writerows(z)
    for weise in FAHRWEISEN + ("alle",):
        t = [x for x in z if weise in ("alle", x["fahrweise"])]
        if t:
            print(f"ueben {weise}: {len(t)} gescheiterte Netze | " + " | ".join(
                f"{k} {sum(x[k] for x in t)}" for k in ("frueher_1", "frueher_2", "jetzt_1", "jetzt_2", "frueher_runde_2", "jetzt_runde_2")), flush=True)
