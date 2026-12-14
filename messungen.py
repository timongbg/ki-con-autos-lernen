"""Messungen fuer Paper und Poster (ohne Fenster). Dauert ein paar Minuten.

Start:  python messungen.py              (alle Messungen)
        python messungen.py schummel     (nur eine: schummel, regler, augen, beispiele)

schummel:  5 Laeufe: 20 Versuche normal, dann 15 im Schummel-Modus.
           Gemessen: Rundenzeit des besten Netzes (Schnitt der letzten 3 Versuche jeder Phase).
augen:     Augen zuhalten: 5 Netze (je 15 Versuche trainiert), jedes Auge einzeln abgeschaltet.
           Gemessen: wie oft das Netz auf track2 vorwaerts und rueckwaerts die ganze Runde schafft (von 10 Fahrten).
beispiele: Lernen aus Beispielen mit programmierten Testfahrern (keine Menschen!):
           "sauber" reagiert schnell und macht selten Fehler, "schlampig" reagiert spaet und lenkt oft falsch.
           Je 6 Laeufe. Gemessen: schafft die gelernte KI die ganze Runde (vorwaerts)?
"""
import io
import contextlib
import os
import random
import statistics
import sys
import tempfile

ordner = os.path.dirname(os.path.abspath(__file__))
os.chdir(ordner)
WAHL = [a for a in sys.argv[1:] if not a.startswith("--")] or ["schummel", "regler", "augen", "beispiele"]
sys.argv = [sys.argv[0], "--headless"]   # train.py liest sys.argv (sonst haelt es "schummel" fuer eine Strecke)
import neat
import numpy as np
import train
from sim import Auto

train.DATEI = os.path.join(tempfile.mkdtemp(), "netz.pkl")   # das echte bestes_netz.pkl nicht ueberschreiben
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                     neat.DefaultStagnation, os.path.join(ordner, "config-neat.txt"))


def rundenzeit(netz):
    """Netz faehrt die sichtbare Strecke einmal. Sekunden fuer die Runde oder None (nicht geschafft)."""
    a = Auto(train.strecke)
    while a.lebt and a.frames < train.MAX_FRAMES:
        aus = netz.activate(a.messe_sensoren())
        a.schritt(aus[0], aus[1])
    return a.frames / train.FPS if a.runde_fertig else None


def messe_schummel(laeufe=5, normal=20, schummel=15):
    print(f"Schummel-Modus: {laeufe} Laeufe, {normal} Versuche normal, dann {schummel} Schummel")
    for lauf in range(laeufe):
        random.seed(lauf)
        train.lade_strecke(["track2"])
        zeiten = []

        def bewerte(genomes, cfg):
            train.SCHUMMEL = train.bewerte.zaehler >= normal
            train.bewerte(genomes, cfg)
            bester = max((g for _, g in genomes), key=lambda g: g.fitness)
            zeiten.append(rundenzeit(neat.nn.FeedForwardNetwork.create(bester, cfg)))

        with contextlib.redirect_stdout(io.StringIO()):   # Ausgabe pro Versuch unterdruecken
            neat.Population(config).run(bewerte, normal + schummel)
        train.SCHUMMEL = False
        schnitt = [statistics.mean([z for z in teil if z is not None] or [float("nan")])
                   for teil in (zeiten[normal - 3:normal], zeiten[-3:])]
        print(f"  Lauf {lauf + 1}: bestes Auto normal {schnitt[0]:.1f} s, im Schummel-Modus {schnitt[1]:.1f} s")


def messe_regler(laeufe=3, versuche=25):
    print(f"Belohnungs-Regler: je Stufe {laeufe} Laeufe mit {versuche} Versuchen von vorn")
    for anteil in (0.0, 0.25, 0.5, 0.75, 1.0):
        zeiten = []
        for lauf in range(laeufe):
            random.seed(200 + lauf)
            train.lade_strecke(["track2"])
            train.SCHUMMEL = anteil

            def bewerte(genomes, cfg):
                train.bewerte(genomes, cfg)
                bester = max((g for _, g in genomes), key=lambda g: g.fitness)
                zeiten.append((lauf, rundenzeit(neat.nn.FeedForwardNetwork.create(bester, cfg))))

            with contextlib.redirect_stdout(io.StringIO()):
                neat.Population(config).run(bewerte, versuche)
        train.SCHUMMEL = 0.0
        # pro Lauf: Rundenzeit des besten Autos im letzten Versuch
        letzte = [[z for l, z in zeiten if l == n][-1] for n in range(laeufe)]
        fertig = [z for z in letzte if z is not None]
        text = f"{statistics.mean(fertig):.1f} s" if fertig else "-"
        print(f"  {anteil * 100:3.0f} % Ueberleben: ganze Runde in {len(fertig)} von {laeufe} Laeufen, Zeit {text}  ({', '.join('-' if z is None else f'{z:.1f}' for z in letzte)})", flush=True)


def messe_augen(netze=5, versuche=15):
    import augen
    from sim import Strecke
    print(f"Augen zuhalten: {netze} Netze, je {versuche} Versuche trainiert, 10 Fahrten pro Auge (5 Netze x vorwaerts/rueckwaerts)")
    trainierte = []
    for lauf in range(netze):
        random.seed(100 + lauf)
        train.lade_strecke(["track2"])
        with contextlib.redirect_stdout(io.StringIO()):
            bester = neat.Population(config).run(train.bewerte, versuche)
        trainierte.append(neat.nn.FeedForwardNetwork.create(bester, config))
    strecken = [Strecke("track2"), Strecke("track2", rueckwaerts=True)]
    namen = ["kein Auge aus", "links", "schräg links", "vorne", "schräg rechts", "rechts"]
    for nr, name in enumerate(namen):
        blind = set() if nr == 0 else {nr - 1}
        geschafft = 0
        for netz in trainierte:
            for s in strecken:
                a = Auto(s)
                while a.lebt and a.frames < train.MAX_FRAMES:
                    augen.fahre(netz, a, blind)
                geschafft += a.runde_fertig
        print(f"  {name:15s}: {geschafft} von {netze * len(strecken)} Fahrten ganze Runde")


def testfahrer(verzoegerung, fehlerquote, zufall):
    """Programmierter Fahrer mit Pfeiltasten: lenkt dahin, wo mehr Platz ist, mit Verzoegerung und Fehlern."""
    gedaechtnis = []

    def tasten(augen):
        d = augen[3] - augen[1] + 0.5 * (augen[4] - augen[0])
        gedaechtnis.append(1 if d > 0.08 else (-1 if d < -0.08 else 0))
        taste = gedaechtnis[-verzoegerung] if len(gedaechtnis) >= verzoegerung else 0
        if zufall.random() < fehlerquote:
            taste = zufall.choice([-1, 0, 1])
        return taste, augen[2] > 0.8    # (links/rechts, Gas)
    return tasten


def sammle_beispiele(fahrer):
    """Wie beispiele.fahre_selbst, nur ohne Fenster: 30 s fahren, Lenkung weich, kurz vor Crash weglassen."""
    import beispiele as B
    X, Y, fahrt, crashs = [], [], [], 0
    auto, lenkung = Auto(train.strecke), 0.0
    for _ in range(B.FAHRZEIT):
        augen = auto.messe_sensoren()
        ziel, gas_taste = fahrer(augen)
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, ziel - lenkung))
        gas = 1.0 if gas_taste else B.GAS_NORMAL
        fahrt.append((augen, (lenkung, gas)))
        auto.schritt(lenkung, gas)
        if not auto.lebt:
            if not auto.runde_fertig:
                crashs += 1
                fahrt = fahrt[:-B.WEG_VOR_CRASH]
            X += [a for a, _ in fahrt]
            Y += [z for _, z in fahrt]
            fahrt, auto, lenkung = [], Auto(train.strecke), 0.0
    X += [a for a, _ in fahrt]
    Y += [z for _, z in fahrt]
    return np.array(X), np.array(Y, float), crashs


def messe_beispiele(laeufe=6):
    import beispiele as B
    train.lade_strecke(["track2"])
    print(f"Lernen aus Beispielen: {laeufe} Laeufe pro Testfahrer (programmiert, keine Menschen)")
    for name, verzoegerung, fehlerquote in (("sauber", 2, 0.02), ("schlampig", 3, 0.25)):
        geschafft, alle_crashs = 0, []
        for lauf in range(laeufe):
            X, Y, crashs = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf)))
            netz = B.Netz()
            for _ in range(B.EPOCHEN):
                netz.lerne(X, Y)
            a = Auto(train.strecke)
            while a.lebt and a.frames < train.MAX_FRAMES:
                aus = netz.aktiviere(a.messe_sensoren())
                a.schritt(aus[0], aus[1])
            geschafft += a.runde_fertig
            alle_crashs.append(crashs)
        print(f"  {name}: Fahrer crasht im Schnitt {statistics.mean(alle_crashs):.0f}-mal in 30 s, "
              f"KI schafft die ganze Runde in {geschafft} von {laeufe} Laeufen")


if __name__ == "__main__":
    if "schummel" in WAHL:
        messe_schummel()
    if "regler" in WAHL:
        messe_regler()
    if "augen" in WAHL:
        messe_augen()
    if "beispiele" in WAHL:
        messe_beispiele()
