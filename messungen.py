"""Messungen fuer Paper und Poster (ohne Fenster). Dauert ein paar Minuten.

Start:  python messungen.py              (alle Messungen)
        python messungen.py schummel     (nur eine: schummel, regler, augen, beispiele, lernkurve, gehirne)

schummel:  5 Laeufe: 20 Versuche normal, dann 15 im Schummel-Modus.
           Gemessen: Rundenzeit des besten Netzes (Schnitt der letzten 3 Versuche jeder Phase).
regler:    Belohnungs-Regler: 5 Stufen (0, 25, 50, 75, 100 % Ueberleben) x 10 Samen, je 25 Versuche.
           Gemessen: Rundenzeit des besten Netzes nach jedem Versuch. Ergebnis: messdaten/regler.csv
           (aufteilen: --stufen=0,0.25,0.5 und --stufen=0.75,1)
augen:     Augen zuhalten: 10 Netze (Samen 0-9, je 15 Versuche trainiert), jedes Auge einzeln abgeschaltet.
           Gemessen: schafft das Netz auf track2 vorwaerts und rueckwaerts die ganze Runde? -> messdaten/augen.csv
lernkurve: 10 unabhaengige Laeufe (Zufallssamen 0-9) mit je 30 Versuchen auf track2, genau wie im Spiel.
           Pro Versuch gespeichert: Fortschritt, Rundenzeit, Anzahl Arten, Groesse des Netzes, gefahrene Frames.
           Danach faehrt das beste Netz jedes Laufs auf 7 Strecken, die es nie gesehen hat (je vorwaerts
           und rueckwaerts). Ergebnis: messdaten/lernkurve.csv und messdaten/verallgemeinerung.csv
           Aufteilen auf mehrere Prozesse: python messungen.py lernkurve --samen=0-4  (und --samen=5-9)
gehirne:   Kann man die Netze lesen? 10 Netze (wie bei augen: Samen 0-9, je 15 Versuche). Jedes Netz faehrt track2;
           an jeder Stelle der Fahrt wird gemessen, wie stark Lenken und Gas auf jedes Auge reagieren
           (kleine Aenderung am Auge, Aenderung am Ausgang = Empfindlichkeit). -> messdaten/gehirne.csv
beispiele: Lernen aus Beispielen mit programmierten Testfahrern (keine Menschen!):
           "sauber" reagiert schnell und macht selten Fehler, "schlampig" reagiert spaet und lenkt oft falsch,
           "ausrutscher" faehrt sauber, lenkt aber alle 1,5 s kurz (4 Frames) zur Seite und rettet sich zurueck.
           Je 20 Laeufe. Gemessen: schafft die gelernte KI die ganze Runde (vorwaerts)? -> messdaten/beispiele.csv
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
WAHL = [a for a in sys.argv[1:] if not a.startswith("--")] or ["schummel", "regler", "augen", "beispiele", "lernkurve", "gehirne"]
SAMEN = next((a.split("=")[1] for a in sys.argv if a.startswith("--samen=")), "0-9")
SAMEN = list(range(int(SAMEN.split("-")[0]), int(SAMEN.split("-")[-1]) + 1))
STUFEN_TEXT = next((a.split("=")[1] for a in sys.argv if a.startswith("--stufen=")), "")
STUFEN = [float(x) for x in STUFEN_TEXT.split(",")] if STUFEN_TEXT else [0.0, 0.25, 0.5, 0.75, 1.0]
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


def speichere_csv(name, zeilen):
    """Messwerte als CSV in messdaten/ (bei Teil-Laeufen mit den Samen im Namen, z.B. regler_0-4.csv)."""
    import csv
    os.makedirs("messdaten", exist_ok=True)
    endung = f"_{SAMEN[0]}-{SAMEN[-1]}" if SAMEN != list(range(10)) else ""
    endung += f"_{STUFEN_TEXT}" if name == "regler" and STUFEN_TEXT else ""
    datei = f"messdaten/{name}{endung}.csv"
    with open(datei, "w", newline="") as f:
        schreiber = csv.DictWriter(f, fieldnames=list(zeilen[0]))
        schreiber.writeheader()
        schreiber.writerows(zeilen)
    print("gespeichert:", datei, flush=True)


def messe_regler(versuche=25):
    """Belohnungs-Regler: fuer jede Stufe (Anteil "Ueberleben" an den Punkten) 10 Laeufe von vorn.
    Gemessen: Rundenzeit des besten Netzes nach jedem Versuch (track2 vorwaerts)."""
    print(f"Belohnungs-Regler: Stufen {STUFEN}, Samen {SAMEN[0]}-{SAMEN[-1]}, je {versuche} Versuche", flush=True)
    zeilen = []
    for anteil in STUFEN:
        for samen in SAMEN:
            train.lade_strecke(["track2"])
            train.SCHUMMEL = anteil

            def bewerte(genomes, cfg):
                train.bewerte(genomes, cfg)
                bester = max((g for _, g in genomes), key=lambda g: g.fitness)
                zeit = rundenzeit(neat.nn.FeedForwardNetwork.create(bester, cfg))
                zeilen.append({"ueberleben_anteil": anteil, "samen": samen, "versuch": len(train.verlauf),
                               "rundenzeit_s": "" if zeit is None else round(zeit, 2)})

            with contextlib.redirect_stdout(io.StringIO()):
                neat.Population(config, seed=samen).run(bewerte, versuche)
            letzte = zeilen[-1]["rundenzeit_s"]
            print(f"  {anteil * 100:3.0f} % Ueberleben, Samen {samen}: letzte Rundenzeit {letzte or '-'} s", flush=True)
        train.SCHUMMEL = 0.0
    speichere_csv("regler", zeilen)


def messe_augen(versuche=15):
    """Augen zuhalten: pro Samen ein Netz trainieren (15 Versuche), dann jedes Auge einzeln abschalten.
    Gemessen: schafft das Netz auf track2 vorwaerts bzw. rueckwaerts die ganze Runde?"""
    import augen
    from sim import Strecke
    print(f"Augen zuhalten: Samen {SAMEN[0]}-{SAMEN[-1]}, je {versuche} Versuche trainiert", flush=True)
    namen = ["keins", "links", "schräg links", "vorne", "schräg rechts", "rechts"]
    zeilen = []
    for samen in SAMEN:
        train.lade_strecke(["track2"])
        with contextlib.redirect_stdout(io.StringIO()):
            bester = neat.Population(config, seed=100 + samen).run(train.bewerte, versuche)
        netz = neat.nn.FeedForwardNetwork.create(bester, config)
        for nr, name in enumerate(namen):
            blind = set() if nr == 0 else {nr - 1}
            for rueck in (False, True):
                a = Auto(Strecke("track2", rueckwaerts=rueck))
                while a.lebt and a.frames < train.MAX_FRAMES:
                    augen.fahre(netz, a, blind)
                zeilen.append({"samen": samen, "auge_aus": name, "rueckwaerts": int(rueck),
                               "runde": int(a.runde_fertig), "anteil": round(a.anteil(), 3)})
        print(f"  Samen {samen}: ohne Abschalten {sum(z['runde'] for z in zeilen[-12:-10])}/2 Runden", flush=True)
    speichere_csv("augen", zeilen)


def testfahrer(verzoegerung, fehlerquote, zufall, abdriften=0, drift_laenge=4):
    """Programmierter Fahrer mit Pfeiltasten: lenkt dahin, wo mehr Platz ist, mit Verzoegerung und Fehlern.
    abdriften: alle so viele Frames lenkt er drift_laenge Frames lang absichtlich zur Seite (ein Ausrutscher,
    immer wieder derselbe Fehler) und rettet sich dann zurueck in die Mitte."""
    gedaechtnis = []
    drift = [0]

    def tasten(augen):
        d = augen[3] - augen[1] + 0.5 * (augen[4] - augen[0])
        gedaechtnis.append(1 if d > 0.08 else (-1 if d < -0.08 else 0))
        taste = gedaechtnis[-verzoegerung] if len(gedaechtnis) >= verzoegerung else 0
        if zufall.random() < fehlerquote:
            taste = zufall.choice([-1, 0, 1])
        if abdriften:
            if len(gedaechtnis) % abdriften == 0:
                drift[0] = zufall.choice([-1, 1])
            if len(gedaechtnis) % abdriften < drift_laenge:
                taste = drift[0]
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


def messe_beispiele(laeufe=20):
    """Lernen aus Beispielen mit programmierten Testfahrern (keine Menschen!), je 20 Laeufe."""
    import beispiele as B
    train.lade_strecke(["track2"])
    print(f"Lernen aus Beispielen: {laeufe} Laeufe pro Testfahrer (programmiert, keine Menschen)", flush=True)
    zeilen = []
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    for name, verzoegerung, fehlerquote, abdriften in fahrer:
        for lauf in range(laeufe):
            X, Y, crashs = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften))
            netz = B.Netz()
            for _ in range(B.EPOCHEN):
                fehler = netz.lerne(X, Y)
            a = Auto(train.strecke)
            while a.lebt and a.frames < train.MAX_FRAMES:
                aus = netz.aktiviere(a.messe_sensoren())
                a.schritt(aus[0], aus[1])
            zeilen.append({"fahrer": name, "lauf": lauf, "beispiele": len(X), "crashs_fahrer": crashs,
                           "fehler_ende": round(fehler, 4), "runde": int(a.runde_fertig),
                           "anteil": round(a.anteil(), 3)})
        teil = [z for z in zeilen if z["fahrer"] == name]
        print(f"  {name}: Fahrer crasht im Schnitt {statistics.mean(z['crashs_fahrer'] for z in teil):.1f}-mal in 30 s, "
              f"KI schafft die ganze Runde in {sum(z['runde'] for z in teil)} von {laeufe} Laeufen", flush=True)
    speichere_csv("beispiele", zeilen)


def messe_lernkurve(versuche=30):
    """Lernkurven fuer Poster und Paper: mehrere unabhaengige Laeufe, damit man Streuung sieht."""
    import csv
    from sim import Strecke
    os.makedirs("messdaten", exist_ok=True)
    endung = f"_{SAMEN[0]}-{SAMEN[-1]}" if SAMEN != list(range(10)) else ""
    unbekannt = ["track1"] + sorted(p[:-4] for p in os.listdir("teststrecken") if p.endswith(".png"))
    unbekannt = [n if n == "track1" else "teststrecken/" + n for n in unbekannt]
    zeilen, test = [], []
    print(f"Lernkurve: Samen {SAMEN[0]}-{SAMEN[-1]}, je {versuche} Versuche auf track2", flush=True)
    for samen in SAMEN:
        train.lade_strecke(["track2"])
        population = neat.Population(config, seed=samen)
        frames_gesamt = [0]

        def bewerte(genomes, cfg):
            train.bewerte(genomes, cfg)
            alle = train.bewerte.letzte_laeufe
            frames_gesamt[0] += sum(a.frames for autos in alle for a in autos)
            bester = max((g for _, g in genomes), key=lambda g: g.fitness)
            sichtbar = alle[0]
            versteckt = len([k for k in bester.nodes if k not in cfg.genome_config.output_keys])
            zeilen.append({
                "samen": samen, "versuch": len(train.verlauf),
                "bester_anteil": round(train.verlauf[-1], 4),
                "mittel_anteil": round(sum(a.anteil() for a in sichtbar) / len(sichtbar), 4),
                "bester_schnitt_4_fahrten": round(max(sum(autos[i].anteil() for autos in alle) / len(alle)
                                                      for i in range(len(genomes))), 4),
                "rundenzeit_s": "" if train.rundenzeiten[-1] is None else round(train.rundenzeiten[-1], 2),
                "arten": len(population.species.species),
                "versteckte_knoten": versteckt,
                "verbindungen": sum(c.enabled for c in bester.connections.values()),
                "frames_gesamt": frames_gesamt[0],
            })

        with contextlib.redirect_stdout(io.StringIO()):
            population.run(bewerte, versuche)
        erste = next((z["versuch"] for z in zeilen if z["samen"] == samen and z["bester_anteil"] >= 0.999), None)
        netz = neat.nn.FeedForwardNetwork.create(population.best_genome, config)
        geschafft = 0
        for name in unbekannt:
            for rueck in (False, True):
                a = Auto(Strecke(name, rueckwaerts=rueck))
                while a.lebt and a.frames < train.MAX_FRAMES:
                    aus = netz.activate(a.messe_sensoren())
                    a.schritt(aus[0], aus[1])
                test.append({"samen": samen, "strecke": name, "rueckwaerts": int(rueck),
                             "runde": int(a.runde_fertig), "zeit_s": round(a.frames / train.FPS, 2) if a.runde_fertig else ""})
                geschafft += a.runde_fertig
        print(f"  Samen {samen}: erste ganze Runde in Versuch {erste}, unbekannte Strecken {geschafft}/{2 * len(unbekannt)}",
              flush=True)
    for datei, daten in ((f"messdaten/lernkurve{endung}.csv", zeilen), (f"messdaten/verallgemeinerung{endung}.csv", test)):
        with open(datei, "w", newline="") as f:
            schreiber = csv.DictWriter(f, fieldnames=list(daten[0]))
            schreiber.writeheader()
            schreiber.writerows(daten)
        print("gespeichert:", datei)


def messe_gehirne(versuche=15):
    """Was hat jedes Netz gelernt? Empfindlichkeit von Lenken und Gas fuer jedes Auge, gemittelt ueber eine Fahrt.
    Gleiche Netze wie bei augen (Samen 100 + samen). Positiv beim Lenken = lenkt nach rechts, wenn das Auge mehr Platz sieht."""
    print(f"Gehirne lesen: Samen {SAMEN[0]}-{SAMEN[-1]}, je {versuche} Versuche trainiert", flush=True)
    namen = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
    zeilen = []
    for samen in SAMEN:
        train.lade_strecke(["track2"])
        with contextlib.redirect_stdout(io.StringIO()):
            bester = neat.Population(config, seed=100 + samen).run(train.bewerte, versuche)
        netz = neat.nn.FeedForwardNetwork.create(bester, config)
        a = Auto(train.strecke)
        zustaende = []
        while a.lebt and a.frames < train.MAX_FRAMES:
            augen = a.messe_sensoren()
            zustaende.append(list(augen))
            aus = netz.activate(augen)
            a.schritt(aus[0], aus[1])
        schritt = 0.05
        versteckt = len([k for k in bester.nodes if k not in config.genome_config.output_keys])
        verbindungen = sum(c.enabled for c in bester.connections.values())
        for i, name in enumerate(namen):
            lenken, gas = [], []
            for z in zustaende:
                hoch, runter = list(z), list(z)
                hoch[i] = min(1.0, z[i] + schritt)
                runter[i] = max(0.0, z[i] - schritt)
                a_hoch, a_runter = netz.activate(hoch), netz.activate(runter)
                lenken.append((a_hoch[0] - a_runter[0]) / (hoch[i] - runter[i]))
                gas.append((a_hoch[1] - a_runter[1]) / (hoch[i] - runter[i]))
            zeilen.append({"samen": samen, "auge": name, "lenken": round(statistics.mean(lenken), 3),
                           "gas": round(statistics.mean(gas), 3), "runde": int(a.runde_fertig),
                           "versteckte_knoten": versteckt, "verbindungen": verbindungen})
        teil = zeilen[-5:]
        print(f"  Samen {samen}: Runde {a.runde_fertig}, {versteckt} versteckte Knoten, {verbindungen} Verbindungen, "
              f"Lenken je Auge {[z['lenken'] for z in teil]}, Gas je Auge {[z['gas'] for z in teil]}", flush=True)
    speichere_csv("gehirne", zeilen)


if __name__ == "__main__":
    if "lernkurve" in WAHL:
        messe_lernkurve()
    if "schummel" in WAHL:
        messe_schummel()
    if "regler" in WAHL:
        messe_regler()
    if "augen" in WAHL:
        messe_augen()
    if "beispiele" in WAHL:
        messe_beispiele()
    if "gehirne" in WAHL:
        messe_gehirne()
