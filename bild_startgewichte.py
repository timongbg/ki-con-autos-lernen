"""Bild: Was machen kleine und grosse Startgewichte? Je Groesse dieselben Zufallsnetze, nur die Zahlen skaliert.

Start:  python bild_startgewichte.py   (braucht matplotlib)  -> docs/startgewichte.pdf
"""
import os
import statistics

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neat
from matplotlib.colors import ListedColormap

from sim import Auto, Strecke

STUFEN = ((0.05, "sehr klein (0,05)"), (0.2, "klein (0,2), so im Spiel"), (1.0, "groß (1,0)"))
# Versuch der ersten Runde auf track2, 30 Starts, Grenze 40 (messung_breit_start.py; Median)
LAUF = {0.05: ("nicht in 40 Versuchen", "Versuch 10"), 0.2: ("nicht in 40 Versuchen", "Versuch 8"),
        1.0: ("Versuch 5", "Versuch 5")}
EINGANG = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]


def netze(breite, samen):
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, "config-neat.txt")
    cfg.genome_config.weight_init_stdev = cfg.genome_config.bias_init_stdev = breite
    genome = neat.Population(cfg, seed=samen).population
    return [(g, neat.nn.FeedForwardNetwork.create(g, cfg)) for g in genome.values()]


def fahre(strecke, netz):
    auto, weg = Auto(strecke), []
    while auto.lebt and auto.frames < 2000:
        auto.schritt(*netz.activate(auto.messe_sensoren()))
        weg.append((auto.x, auto.y))
    return auto, weg


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    strecke = Strecke("track2")
    bild = plt.imread("track2.png")
    fig, achsen = plt.subplots(2, 3, figsize=(15, 8.6), height_ratios=[1, 1.5])
    for spalte, (breite, titel) in enumerate(STUFEN):
        oben, unten = achsen[0][spalte], achsen[1][spalte]
        g = netze(breite, 1)[0][0]           # dasselbe erste Netz, nur groessere Zahlen
        for i in range(5):
            for j in range(2):
                v = g.connections[(-i - 1, j)].weight
                oben.plot([0, 1], [4 - i, 3 - 2 * j], color="#C8102E" if v < 0 else "#111111",
                          lw=0.3 + 7 * min(abs(v), 2), solid_capstyle="round", zorder=1)
            oben.text(-0.06, 4 - i, EINGANG[i], ha="right", va="center", fontsize=12)
        for j, name in enumerate(("Lenken", "Gas")):
            oben.text(1.07, 3 - 2 * j, name, va="center", fontsize=12, fontweight="bold")
        oben.scatter([0] * 5 + [1] * 2, [4, 3, 2, 1, 0, 3, 1], s=110, c="white", edgecolors="#111111", zorder=2)
        oben.set_xlim(-0.6, 1.4)
        oben.axis("off")
        oben.set_title(titel, fontsize=17, fontweight="bold")

        unten.imshow(bild > bild.mean(), cmap=ListedColormap(["#ffffff", "#d0d0d0"]))
        for _, netz in netze(breite, 1):
            auto, weg = fahre(strecke, netz)
            x, y = zip(*weg)
            unten.plot(x, y, color="#111111", lw=0.9, alpha=0.6)
            unten.plot(x[-1], y[-1], "x", color="#C8102E", ms=6)
        unten.axis("off")

        alle = [fahre(strecke, netz)[0] for s in range(1, 41) for _, netz in netze(breite, s)]
        runden = sum(a.runde_fertig for a in alle)
        mittel = statistics.median(a.anteil() for a in alle)
        unten.set_title(f"{runden} von {len(alle)} Netzen schaffen eine Runde\nMitte aller Netze: {mittel:.0%} der Strecke",
                        fontsize=12)
        unten.text(0.5, -0.04, f"Erste Runde, reiner Zufall: {LAUF[breite][0]}\nErste Runde, mit Lernen (NEAT): {LAUF[breite][1]}",
                   transform=unten.transAxes, ha="center", va="top", fontsize=13, fontweight="bold")
        print(titel, runden, len(alle), f"{mittel:.1%}", "erste 50:", sum(fahre(strecke, n)[0].runde_fertig for _, n in netze(breite, 1)))
    fig.text(0.5, 0.012, "Ein Versuch = 50 Netze. Versuchszahlen: Mitte aus 30 Starts (Grenze 40).\n"
             "Linien oben: ein Zufallsnetz, dick = große Zahl, rot = negativ.  Unten: 50 Zufallsnetze im ersten "
             "Versuch, schwarz = Weg, Kreuz = Ende (Unfall oder Runde geschafft).", ha="center", fontsize=12)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig("docs/startgewichte.pdf", dpi=150, metadata={"Creator": None, "Producer": None})


if __name__ == "__main__":
    main()
