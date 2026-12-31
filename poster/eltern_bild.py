"""Erzeugt fig/eltern.tex: zwei Eltern-Netze und ihr Kind aus einem echten NEAT-Lauf (Seed 11, Strecke track2).
Aufruf im Hauptordner des Repos:  python poster/eltern_bild.py
"""
import os
import random
import sys

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
sys.path.insert(0, os.getcwd())
sys.argv = [sys.argv[0], "--headless"]

import neat
import train
import eltern

SEED, KIND_VERSUCH = 11, 5
train.DATEI = os.devnull                      # das gespeicherte beste Netz nicht ueberschreiben

random.seed(SEED)
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "config-neat.txt")
train.lade_strecke(["track2"])
pop = neat.Population(config)
train.population = pop
stand = {"vorige": {}, "nr": 0, "fund": None}


def bewerte(genomes, cfg):
    train.bewerte(genomes, cfg)
    autos = train.bewerte.letzte_laeufe[0]
    if stand["nr"] == KIND_VERSUCH:
        stand["fund"] = eltern.bestes_kind(genomes, autos, stand["vorige"], pop.reproduction.ancestors)
    stand["vorige"] = eltern.merke(genomes, autos)
    stand["nr"] += 1


pop.run(bewerte, KIND_VERSUCH + 1)
kind, weit, (a, weit_a, _), (b, weit_b, _) = stand["fund"]
anders = eltern.aenderungen(kind, a)


def netz(genom, x, titel, markiert=()):
    zeilen = [r"\begin{scope}[shift={(%dmm,0)}]" % x]
    ein = {-1 - i: (0, 32 - i * 8) for i in range(5)}
    aus = {1: (38, 24), 0: (38, 8)}
    orte = {**ein, **aus}
    for (von, nach), c in sorted(genom.connections.items(), key=lambda kv: (kv[0] in markiert)):
        if c.enabled and von in orte and nach in orte:
            farbe = "rot" if (von, nach) in markiert else "tinte"
            zeilen.append(r"\draw[%s, line width=%.2fpt] (%dmm,%dmm) -- (%dmm,%dmm);"
                          % (farbe, 0.5 + 4.5 * min(1.0, abs(c.weight)), *orte[von], *orte[nach]))
    for p in ein.values():
        zeilen.append(r"\filldraw[fill=white, draw=tinte, line width=1.2pt] (%dmm,%dmm) circle (2mm);" % p)
    for p in aus.values():
        zeilen.append(r"\fill[tinte] (%dmm,%dmm) circle (3mm);" % p)
    zeilen.append(r"\node[font=\winzig, anchor=north] at (19mm,-4mm) {%s};" % titel)
    zeilen.append(r"\end{scope}")
    return zeilen


def prozent(w):
    return r"\textbf{%d\,\%% weit}" % round(w * 100)


teile = [r"% erzeugt von eltern_bild.py, nicht von Hand aendern", r"\begin{tikzpicture}"]
teile += netz(a, 4, "A: " + prozent(weit_a))
teile += [r"\node[font=\cond\fontsize{44}{44}\selectfont] at (60mm,16mm) {+};"]
teile += netz(b, 78, "B: " + prozent(weit_b))
teile += [r"\fill[tinte] (132mm,15mm) rectangle (156mm,17mm); \fill[tinte] (155mm,11mm) -- (166mm,16mm) -- (155mm,21mm) -- cycle;"]
teile += netz(kind, 190, "Kind: " + prozent(weit), markiert=set(anders))
teile += [r"\end{tikzpicture}\par"]
open("poster/fig/eltern.tex", "w").write("\n".join(teile) + "\n")
print(round(weit_a, 3), round(weit_b, 3), round(weit, 3), len(anders), len([n for n in kind.nodes if n > 1]))
