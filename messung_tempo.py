"""Gegenprobe: Was bringt NEAT nach der ersten Runde? Beste Rundenzeit nach 20 Versuchen (1000 Autos), mit NEAT und
ohne Lernen (20 x 50 neue Netze), bei Anfangsstreuung 0,2 (Spiel) und 1,0.

Start:  python messung_tempo.py   -> messdaten/studie4_tempo.csv
Je Stufe die Strecken 01 bis 05 aus studie4/, je 3 Zufallsstarts, vor der Messung so festgelegt.
"""
import contextlib
import csv
import io
import os
import statistics
import sys
from multiprocessing import Pool

VERSUCHE = 20
STUFEN = ("leicht", "mittel", "schwer", "sehr_schwer")


def lauf(auftrag):
    breite, verfahren, name, seed = auftrag
    import neat
    import train

    train.DATEI = os.devnull
    cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                      neat.DefaultStagnation, "config-neat.txt")
    cfg.genome_config.weight_init_stdev = cfg.genome_config.bias_init_stdev = breite
    train.lade_strecke([name])
    zeiten = []

    def bewerte(genome, config):
        train.bewerte(genome, config)
        zeiten.extend(a.frames / 60 for a in train.bewerte.letzte_laeufe[0] if a.runde_fertig)

    with contextlib.redirect_stdout(io.StringIO()):
        if verfahren == "neat":
            neat.Population(cfg, seed=seed).run(bewerte, VERSUCHE)
        else:
            for v in range(VERSUCHE):
                bewerte(list(neat.Population(cfg, seed=seed * 100 + v).population.items()), cfg)
    return breite, verfahren, name, seed, round(min(zeiten), 2) if zeiten else ""


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    sys.argv = [sys.argv[0], "--headless"]
    auftraege = [(b, v, f"studie4/{st}_{i:02d}", 100 * j + k)
                 for b in (0.2, 1.0) for v in ("neat", "ohne")
                 for j, (st, i) in enumerate((st, i) for st in STUFEN for i in range(1, 6)) for k in range(3)]
    with Pool(os.cpu_count(), maxtasksperchild=4) as pool:
        z = []
        for n, zeile in enumerate(pool.imap_unordered(lauf, auftraege), 1):
            z.append(zeile)
            if n % 20 == 0:
                print(n, "von", len(auftraege), flush=True)
    with open("messdaten/studie4_tempo.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["streuung", "verfahren", "strecke", "zufallsstart", "beste_rundenzeit_s"])
        w.writerows(sorted(z))
    for b in (0.2, 1.0):
        for st in STUFEN:
            for v in ("neat", "ohne"):
                t = [x[4] for x in z if x[0] == b and x[1] == v and os.path.basename(x[2]).rsplit("_", 1)[0] == st]
                g = [x for x in t if x != ""]
                print(b, st, v, f"Runde {len(g)}/{len(t)}, Median {statistics.median(g) if g else '-'} s")
