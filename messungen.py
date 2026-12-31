"""Messungen fuer Paper und Poster (ohne Fenster). Dauert ein paar Minuten.

Start:  python messungen.py              (alle Messungen)
        python messungen.py schummel     (nur eine: schummel, regler, augen, beispiele, lernkurve, gehirne,
                                          korrigieren, dauer, reaktion)

schummel:  5 Laeufe: 40 Versuche normal, dann 20 im Schummel-Modus.
           Gemessen: Rundenzeit des besten Netzes (Schnitt der letzten 3 Versuche jeder Phase).
regler:    Belohnungs-Regler: 5 Stufen (0, 25, 50, 75, 100 % Ueberleben) x 10 Samen, je 40 Versuche.
           Gemessen: Rundenzeit des besten Netzes nach jedem Versuch. Ergebnis: messdaten/regler.csv
           (aufteilen: --stufen=0,0.25,0.5 und --stufen=0.75,1)
augen:     Augen zuhalten: 10 Netze (Samen 0-9, je 40 Versuche trainiert), jedes Auge einzeln abgeschaltet.
           Gemessen: schafft das Netz auf track2 vorwaerts und rueckwaerts die ganze Runde? -> messdaten/augen.csv
lernkurve: 10 unabhaengige Laeufe (Zufallssamen 0-9) mit je 40 Versuchen auf track2, genau wie im Spiel.
           Pro Versuch gespeichert: Fortschritt, Rundenzeit, Anzahl Arten, Groesse des Netzes, gefahrene Frames.
           Danach faehrt das beste Netz jedes Laufs auf 7 Strecken, die es nie gesehen hat (je vorwaerts
           und rueckwaerts). Ergebnis: messdaten/lernkurve.csv und messdaten/verallgemeinerung.csv
           Aufteilen auf mehrere Prozesse: python messungen.py lernkurve --samen=0-4  (und --samen=5-9)
           Mit --fest: Vergleich ohne Strukturwachstum (festes Netz 5 -> 2, nur die Gewichte werden vererbt und
           veraendert, keine neuen Knoten oder Verbindungen) -> messdaten/lernkurve_fest*.csv
dauer:     Wie lange schaut ein Besucher in Station 1 zu, bis das erste Auto eine ganze Runde schafft?
           10 Samen, gezaehlt wird die sichtbare Fahrt bei 60 Bildern/s (ohne Startampel). -> messdaten/dauer.csv
gehirne:   Kann man die Netze lesen? 10 Netze (wie bei augen: Samen 0-9, je 40 Versuche). Jedes Netz faehrt track2;
           an jeder Stelle der Fahrt wird gemessen, wie stark Lenken und Gas auf jedes Auge reagieren
           (kleine Aenderung am Auge, Aenderung am Ausgang = Empfindlichkeit). -> messdaten/gehirne.csv
beispiele: Lernen aus Beispielen mit programmierten Testfahrern (keine Menschen!):
           "sauber" reagiert schnell und macht selten Fehler, "schlampig" reagiert spaet und lenkt oft falsch,
           "ausrutscher" faehrt sauber, lenkt aber alle 1,5 s kurz (4 Frames) zur Seite und rettet sich zurueck.
           Je 20 Laeufe. Gemessen: schafft die gelernte KI die ganze Runde (vorwaerts)? -> messdaten/beispiele.csv
korrigieren: Was hilft, wenn Nachmachen scheitert? Dieselben 3 Testfahrer, je 20 Laeufe, 6 Bedingungen:
           bc30   = 30 s vorfahren (wie oben, Vergleich)
           bc60   = 60 s vorfahren (gleich viele Beispiele wie die Korrektur-Verfahren)
           dart   = 30 s vorfahren mit "Seitenwind": alle 1,5 s wird 4 Frames lang zur Seite gelenkt, gespeichert
                    wird, was der Fahrer lenkt (Laskey et al. 2017, DART)
           dagger = 30 s vorfahren, dann 2 x 15 s: die KI faehrt, der Fahrer lenkt mit, seine Tasten werden
                    Beispiele, danach lernt die KI neu (Ross et al. 2011, DAgger; so wie "Mitlenken" im Spiel)
           hg     = wie dagger, aber der Fahrer greift nur ein, wenn es eng wird (ein Auge < 0,12), und faehrt,
                    bis wieder Platz ist (Kelly et al. 2019, HG-DAgger)
           -> messdaten/korrigieren.csv
reaktion:  Hilft Mitlenken auch, wenn der Mitlenker langsam reagiert wie ein Mensch? Vorfahren wie bei
           korrigieren, beim Mitlenken reagiert derselbe Fahrer erst nach 4, 7, 12 oder 18 Frames
           (Spielzeit; 7 Frames = 200 ms echte Zeit in der Zeitlupe 0,6 des Spiels, 12 = 200 ms ohne
           Zeitlupe). Je Testfahrer 20 Laeufe. -> messdaten/reaktion.csv
fremd:     Kommt die KI aus Beispielen (30 s Vorfahren auf track2) auch auf fremden Strecken klar? Je Testfahrer
           10 Laeufe, jedes Netz faehrt track1 und die 6 Teststrecken vorwaerts und rueckwaerts.
           -> messdaten/beispiele_fremd.csv
faul:      Mitlenken, wenn der Mitlenker nur bei deutlichen Fehlern der KI drueckt: ohne Taste = geradeaus
           (alt) gegen ohne Taste = KI bestaetigen (neu). -> messdaten/mitlenken_faul.csv
lerntempo: Warum lernen beide KIs so schnell? Nachmachen (Station 2, je Testfahrer 20 Laeufe): Netz ohne Training, mit
           vertauschten Antworten, mit weniger Lernrunden, mit weniger Fahrzeit, mit anderen Startgewichten, mit
           Vorfahren auf einer anderen Strecke (track1), und ein lineares Modell zum Vergleich. Immer gefahren auf track2.
           Evolution (Station 1): Wie viele von 2000 zufaelligen Netzen schaffen ohne jedes Lernen eine Runde?
           -> messdaten/lerntempo.csv und messdaten/lerntempo_zufallsnetze.csv
lernrunden: Wie viele Lernrunden sind gut? Andere Testfahrten und andere Startgewichte als bei lerntempo. Nach 50 bis
           1500 Lernrunden: ganze Runden auf track2, Fehler auf den Beispielen und auf einer zweiten Fahrt, die das Netz
           nie gesehen hat; nach 100 und 1500 zusaetzlich 7 fremde Strecken vorwaerts. -> messdaten/lernrunden.csv
           Alle Zeiten zu Station 2 (30 s, 15 s) sind Spielzeit: 60 Bilder = 1 s. In der Zeitlupe dauert es laenger.
bremse:    Station 1 wurde absichtlich langsamer eingestellt. Welche Einstellung bremst? 4 Faelle (Startwerte und
           Mutationen je gross oder klein), je Samen ein Lauf bis zur ersten ganzen Runde. -> messdaten/bremse*.csv
kurve:     Station 2, Schritt 5. Wo die KI scheitert, uebt der Testfahrer 5 s. Vergleich: 2 oder 4 Punkte vor dem Crash oder
           nochmal am Start losfahren, neue Beispiele einfach oder dreifach zaehlen. -> messdaten/kurve.csv
teilstrecke: Warum schafft die KI eine Runde, obwohl der Mensch keine geschafft hat? Der Testfahrer wird nach einem Teil
           der Strecke immer wieder an den Start gesetzt. -> messdaten/teilstrecke.csv
uebung:    Bis zum 30.12. uebten die Autos in jedem Versuch zusaetzlich unsichtbar rueckwaerts und mit enger Strasse.
           Was bringt das auf fremden Strecken? Je Samen 0-9 einmal mit allen 4 Fahrten und einmal nur mit der sichtbaren, 40 Versuche auf track2, dann track1 und
           die 6 Teststrecken vorwaerts und rueckwaerts. -> messdaten/uebungsfahrten.csv
"""
import io
import contextlib
import os
import random
import statistics
import sys
import pickle
import tempfile

ordner = os.path.dirname(os.path.abspath(__file__))
os.chdir(ordner)
WAHL = [a for a in sys.argv[1:] if not a.startswith("--")] or ["schummel", "regler", "augen", "beispiele", "lernkurve",
                                                               "gehirne", "korrigieren", "dauer", "reaktion",
                                                               "fremd", "uebung", "faul", "frueh", "sortieren",
                                                               "lerntempo", "lernrunden", "bremse", "kurve", "teilstrecke"]
SAMEN = next((a.split("=")[1] for a in sys.argv if a.startswith("--samen=")), "0-9")
SAMEN = list(range(int(SAMEN.split("-")[0]), int(SAMEN.split("-")[-1]) + 1))
STUFEN_TEXT = next((a.split("=")[1] for a in sys.argv if a.startswith("--stufen=")), "")
STUFEN = [float(x) for x in STUFEN_TEXT.split(",")] if STUFEN_TEXT else [0.0, 0.25, 0.5, 0.75, 1.0]
FEST = "--fest" in sys.argv   # Vergleich: keine Strukturmutationen, nur Gewichte (festes Netz 5 -> 2)
sys.argv = [sys.argv[0], "--headless"]   # train.py liest sys.argv (sonst haelt es "schummel" fuer eine Strecke)
import neat
import numpy as np
import train
from sim import Auto

train.DATEI = os.path.join(tempfile.mkdtemp(), "netz.pkl")   # das echte bestes_netz.pkl nicht ueberschreiben
config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                     neat.DefaultStagnation, os.path.join(ordner, "config-neat.txt"))
if FEST:
    g = config.genome_config
    g.conn_add_prob = g.conn_delete_prob = g.node_add_prob = g.node_delete_prob = g.enabled_mutate_rate = 0.0


def rundenzeit(netz):
    """Netz faehrt die sichtbare Strecke einmal. Sekunden fuer die Runde oder None (nicht geschafft)."""
    a = Auto(train.strecke)
    while a.lebt and a.frames < train.MAX_FRAMES:
        aus = netz.activate(a.messe_sensoren())
        a.schritt(aus[0], aus[1])
    return a.frames / train.FPS if a.runde_fertig else None


def messe_schummel(laeufe=5, normal=40, schummel=20):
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


def messe_regler(versuche=40):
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


def messe_augen(versuche=40):
    """Augen zuhalten: pro Samen ein Netz trainieren (40 Versuche), dann jedes Auge einzeln abschalten.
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


def sammle_beispiele(fahrer, frames=None, seitenwind=None, frueher=False):
    """Wie beispiele.fahre_selbst, nur ohne Fenster: 30 s fahren, Lenkung weich, kurz vor Crash weglassen.
    frueher: Lernziel ist wie bis 30.12.2026 die weich nachlaufende Lenkung im selben Bild (Messungen zum Mitlenken).
    seitenwind = (alle, laenge, zufall): alle so viele Frames wird laenge Frames lang voll zur Seite gelenkt;
    als Beispiel gespeichert wird trotzdem, was der Fahrer lenkt (DART)."""
    import beispiele as B
    X, Y, fahrt, crashs = [], [], [], 0

    def behalte(fahrt, crash):
        if frueher:
            fahrt = fahrt[:-B.WEG_VOR_CRASH] if crash else fahrt
            X.extend(a for a, _, _ in fahrt)
            Y.extend(z for _, z, _ in fahrt)
        else:
            B.merke(fahrt, crash, X, Y)

    auto, lenkung, stoss = Auto(train.strecke), 0.0, 0.0
    for f in range(frames or B.FAHRZEIT):
        augen = auto.messe_sensoren()
        ziel, gas_taste = fahrer(augen)
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, ziel - lenkung))
        gas = 1.0 if gas_taste else B.GAS_NORMAL
        fahrt.append((augen, (lenkung if frueher else ziel, gas), None))
        ausgefuehrt = lenkung
        if seitenwind:
            alle, laenge, zufall = seitenwind
            if f % alle == 0:
                stoss = zufall.choice([-1.0, 1.0])
            if f % alle < laenge:
                ausgefuehrt = stoss
        auto.schritt(ausgefuehrt, gas)
        if not auto.lebt:
            crashs += not auto.runde_fertig
            behalte(fahrt, not auto.runde_fertig)
            fahrt, auto, lenkung = [], Auto(train.strecke), 0.0
    behalte(fahrt, False)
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
            Xa, Ya = B.lernbeispiele(X, Y, 0)
            for _ in range(B.EPOCHEN):
                fehler = netz.lerne(Xa, Ya)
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


def gleiche_gruppierung(g1, g2, k=3):
    """Wie aehnlich sind zwei Gruppierungen derselben Lagen? Anteil der Lagen, die in beiden zusammen bleiben, bei der
    besten Zuordnung der Gruppennummern (die Nummern selbst sind beliebig)."""
    import itertools
    import numpy as np
    g1, g2 = np.asarray(g1), np.asarray(g2)
    return max(float((g1 == np.array(p)[g2]).mean()) for p in itertools.permutations(range(k)))


def messe_sortieren(laeufe=20):
    """Clustering (sortieren.py): k-Means mit K = 3 auf den Augenwerten der 30 s Vorfahren, ohne Tasten.
    Gemessen wird, ob die Gruppen etwas mit dem zu tun haben, was der Fahrer gedrueckt hat:
    spreizung = Unterschied zwischen der Gruppe mit dem kleinsten und dem groessten mittleren Lenken (-1..1),
    eta2 = Anteil der Streuung des Lenkens, den die Gruppen erklaeren (0 = nichts, 1 = alles).
    Dazu die Stabilitaet: findet ein zweiter Durchlauf mit anderen Zufalls-Starts dieselbe Gruppierung?"""
    import numpy as np
    import sortieren
    train.lade_strecke(["track2"])
    print(f"Sortieren (k-Means, K={sortieren.K}): {laeufe} Laeufe pro Testfahrer", flush=True)
    zeilen = []
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    for name, verzoegerung, fehlerquote, abdriften in fahrer:
        for lauf in range(laeufe):
            X, Y, _ = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften))
            Xa = np.asarray(X, float)
            mitte, gruppe, verlauf = sortieren.ordne(*sortieren.bestes_kmeans(Xa))
            stand = sortieren.auswerten(Xa, Y, mitte, gruppe)
            beste = None   # zweiter Durchlauf mit anderen Starts (Samen 100 bis 104)
            for samen in range(100, 100 + sortieren.STARTS):
                m2, g2, v2 = sortieren.kmeans(Xa, sortieren.K, samen)
                summe = float(((Xa - m2[g2]) ** 2).sum())
                if beste is None or summe < beste[0]:
                    beste = (summe, m2, g2, v2)
            m2, g2, _ = sortieren.ordne(beste[1], beste[2], beste[3])
            lenken = np.asarray(Y, float)[:, 0]
            zwischen = sum((gruppe == j).sum() * (lenken[gruppe == j].mean() - lenken.mean()) ** 2
                           for j in range(sortieren.K) if (gruppe == j).any())
            l = [z["lenken"] for z in stand]
            gesamt = float(((Xa - Xa.mean(0)) ** 2).sum())
            rest = {}   # welcher Anteil der Streuung der Augenwerte bleibt innerhalb der Gruppen (K = 2, 3, 4)?
            for k in (2, 3, 4):
                mk, gk, _ = sortieren.bestes_kmeans(Xa, k)
                rest[k] = round(float(((Xa - mk[gk]) ** 2).sum()) / gesamt, 3)
            zeilen.append({"fahrer": name, "lauf": lauf, "beispiele": len(X),
                           "rest_k2": rest[2], "rest_k3": rest[3], "rest_k4": rest[4],
                           "anteil_klein": round(min(z["anteil"] for z in stand), 3),
                           "anteil_gross": round(max(z["anteil"] for z in stand), 3),
                           "spreizung": round(max(l) - min(l), 3),
                           "eta2": round(float(zwischen / ((lenken - lenken.mean()) ** 2).sum()), 3),
                           "gleiche_gruppierung": round(gleiche_gruppierung(gruppe, g2), 3)})
        teil = [z for z in zeilen if z["fahrer"] == name]
        print(f"  {name}: Spreizung (Median) {statistics.median(z['spreizung'] for z in teil):.2f}, "
              f"eta2 (Median) {statistics.median(z['eta2'] for z in teil):.2f}, "
              f"zweiter Durchlauf gleich (Median) {statistics.median(z['gleiche_gruppierung'] for z in teil):.2f}, "
              f"Rest-Streuung K=2/3/4 (Median) {statistics.median(z['rest_k2'] for z in teil):.2f}/"
              f"{statistics.median(z['rest_k3'] for z in teil):.2f}/{statistics.median(z['rest_k4'] for z in teil):.2f}, "
              f"kleinste Gruppe im Schnitt {statistics.mean(z['anteil_klein'] for z in teil) * 100:.0f} %", flush=True)
    speichere_csv("sortieren", zeilen)


def lerne_netz(X, Y, samen=0, geuebt=0, frueher=False):
    """Lernen wie im Spiel (Station 2). frueher: ohne gespiegelte Beispiele, 100 Lernrunden (bis 30.12.2026)."""
    import beispiele as B
    netz = B.Netz(samen)
    X, Y = (np.array(X), np.array(Y, float)) if frueher else B.lernbeispiele(X, Y, geuebt)
    for _ in range(100 if frueher else B.EPOCHEN):
        netz.lerne(X, Y)
    return netz


def teste_netz(netz):
    a = Auto(train.strecke)
    while a.lebt and a.frames < train.MAX_FRAMES:
        aus = netz.aktiviere(a.messe_sensoren())
        a.schritt(aus[0], aus[1])
    return int(a.runde_fertig), round(a.anteil(), 3)


def mitlenken(netz, fahrer, frames, nur_wenn_eng=False, gefahr=0.12, sicher=0.30, mindest=20, ausgleich=0,
              faul=False, bestaetigen=False):
    """Die KI faehrt, der Fahrer lenkt mit (DAgger). nur_wenn_eng: der Fahrer uebernimmt erst, wenn ein Auge
    weniger als gefahr sieht, und faehrt mindestens `mindest` Frames, bis wieder Platz ist (HG-DAgger).
    ausgleich: die Taste wird der Lage von so vielen Bildern vorher zugeordnet (wie im Spiel, beispiele.AUSGLEICH).
    faul: der Fahrer drueckt nur, wenn die KI deutlich anders lenkt als er (Unterschied ab 0,6), sonst nichts.
    bestaetigen: ohne Taste wird die eigene Ausgabe der KI gespeichert (wie im Spiel seit 21.12.), sonst
    gilt keine Taste als "geradeaus, normales Gas".
    Gibt die neuen Beispiele und die Zahl der Eingriffe zurueck."""
    import beispiele as B
    X, Y, eingriffe, verlauf, ohne_taste = [], [], 0, [], []
    auto, lenkung, uebernommen, seit = Auto(train.strecke), 0.0, False, 0
    for bild in range(frames):
        augen = auto.messe_sensoren()
        verlauf.append(augen)
        alt = verlauf[-1 - ausgleich] if len(verlauf) > ausgleich else None
        ziel, gas_taste = fahrer(augen)    # der Fahrer schaut immer zu
        aus = netz.aktiviere(augen)
        if faul and abs(ziel - aus[0]) < 0.6:
            ziel, gas_taste = 0, False
        taste = ziel != 0 or gas_taste
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, ziel - lenkung))
        gas = 1.0 if gas_taste else B.GAS_NORMAL
        if nur_wenn_eng and not uebernommen and min(augen) < gefahr:
            uebernommen, seit, eingriffe = True, 0, eingriffe + 1
        if uebernommen:
            X.append(augen); Y.append((lenkung, gas))
            auto.schritt(lenkung, gas)
            seit += 1
            if seit >= mindest and min(augen) > sicher:
                uebernommen = False
        else:
            if bestaetigen and not taste:
                ohne_taste.append((bild, len(X)))
                X.append(augen); Y.append((float(aus[0]), float(aus[1])))
            elif not nur_wenn_eng and alt is not None:
                X.append(alt); Y.append((lenkung, gas))
            if nur_wenn_eng:
                lenkung = float(aus[0])
            auto.schritt(aus[0], aus[1])
        if not auto.lebt:
            if not auto.runde_fertig:   # wie im Spiel: kurz vor einem Crash heisst keine Taste nicht "passt so"
                for b, stelle in reversed(ohne_taste):
                    if b > bild - B.WEG_VOR_CRASH:
                        del X[stelle], Y[stelle]
            auto, lenkung, uebernommen, verlauf, ohne_taste = Auto(train.strecke), 0.0, False, [], []
    return X, Y, eingriffe


def messe_korrigieren(laeufe=20):
    """Was hilft, wenn die nachahmende KI scheitert? Vergleich von 6 Bedingungen, je Testfahrer 20 Laeufe."""
    import beispiele as B
    train.lade_strecke(["track2"])
    print(f"Korrigieren: {laeufe} Laeufe je Testfahrer und Bedingung (programmiert, keine Menschen)", flush=True)
    zeilen = []
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    T = B.FAHRZEIT
    for name, verzoegerung, fehlerquote, abdriften in fahrer:
        for bedingung in ("bc30", "bc60", "dart", "dagger", "hg"):
            for lauf in range(laeufe):
                f = testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften)
                eingriffe = ""
                if bedingung == "bc60":
                    X, Y, crashs = sammle_beispiele(f, 2 * T, frueher=True)
                elif bedingung == "dart":
                    X, Y, crashs = sammle_beispiele(f, T, (90, 4, random.Random(500 + lauf)), frueher=True)
                else:
                    X, Y, crashs = sammle_beispiele(f, T, frueher=True)
                X, Y = list(X), [tuple(y) for y in Y]
                if bedingung in ("dagger", "hg"):
                    eingriffe = 0
                    for _ in range(2):
                        x2, y2, e = mitlenken(lerne_netz(X, Y, frueher=True), f, T // 2, nur_wenn_eng=bedingung == "hg")
                        X += x2; Y += y2; eingriffe += e
                runde, anteil = teste_netz(lerne_netz(X, Y, frueher=True))
                zeilen.append({"fahrer": name, "bedingung": bedingung, "lauf": lauf, "beispiele": len(X),
                               "crashs_fahrer": crashs, "eingriffe": eingriffe if bedingung == "hg" else "",
                               "runde": runde, "anteil": anteil})
            teil = [z for z in zeilen if z["fahrer"] == name and z["bedingung"] == bedingung]
            print(f"  {name:12s} {bedingung:7s} KI schafft die Runde in {sum(z['runde'] for z in teil):2d} von {laeufe}",
                  flush=True)
    speichere_csv("korrigieren", zeilen)


def messe_reaktion(laeufe=20, reaktionen=(2, 4, 7, 12), ausgleiche=(0, 4)):
    """Mitlenken mit langsamer Reaktion: Die Korrektur passt dann zu einer Lage von vor 200 bis 300 ms."""
    import beispiele as B
    train.lade_strecke(["track2"])
    print(f"Reaktionszeit beim Mitlenken: {laeufe} Laeufe je Testfahrer (programmiert, keine Menschen)", flush=True)
    zeilen = []
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    T = B.FAHRZEIT
    for name, verzoegerung, fehlerquote, abdriften in fahrer:
        for reaktion, ausgleich in [(r, a) for r in reaktionen for a in ausgleiche]:
            for lauf in range(laeufe):
                f = testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften)
                X, Y, _ = sammle_beispiele(f, T, frueher=True)
                X, Y = list(X), [tuple(y) for y in Y]
                for _ in range(2):
                    langsam = testfahrer(reaktion, fehlerquote, random.Random(700 + lauf), abdriften)
                    x2, y2, _ = mitlenken(lerne_netz(X, Y, frueher=True), langsam, T // 2, ausgleich=ausgleich)
                    X += x2; Y += y2
                runde, anteil = teste_netz(lerne_netz(X, Y, frueher=True))
                zeilen.append({"fahrer": name, "reaktion_frames": reaktion, "ausgleich": ausgleich,
                               "lauf": lauf, "runde": runde, "anteil": anteil})
            teil = [z for z in zeilen if z["fahrer"] == name and z["reaktion_frames"] == reaktion
                    and z["ausgleich"] == ausgleich]
            print(f"  {name:12s} Reaktion {reaktion:2d} Bilder, Ausgleich {ausgleich}: KI schafft die Runde in "
                  f"{sum(z['runde'] for z in teil):2d} von {laeufe}", flush=True)
    speichere_csv("reaktion", zeilen)


def messe_fremd(laeufe=10):
    """Nachmachen auf fremden Strecken: Netz lernt auf track2, faehrt dann Strecken, die es nie gesehen hat."""
    from sim import Strecke
    namen = ["track1"] + ["teststrecken/" + p[:-4] for p in sorted(os.listdir("teststrecken")) if p.endswith(".png")]
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    print(f"Beispiele auf fremden Strecken: {laeufe} Laeufe pro Testfahrer, {2 * len(namen)} Fahrten je Netz", flush=True)
    zeilen = []
    for name, verzoegerung, fehlerquote, abdriften in fahrer:
        for lauf in range(laeufe):
            train.lade_strecke(["track2"])
            X, Y, _ = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften))
            netz = lerne_netz(X, Y)
            eigene, _ = teste_netz(netz)
            for strecke in namen:
                for rueck in (False, True):
                    a = Auto(Strecke(strecke, rueckwaerts=rueck))
                    while a.lebt and a.frames < train.MAX_FRAMES:
                        aus = netz.aktiviere(a.messe_sensoren())
                        a.schritt(aus[0], aus[1])
                    zeilen.append({"fahrer": name, "lauf": lauf, "eigene_strecke_runde": eigene, "strecke": strecke,
                                   "rueckwaerts": int(rueck), "runde": int(a.runde_fertig),
                                   "anteil": round(a.anteil(), 3)})
        teil = [z for z in zeilen if z["fahrer"] == name]
        eigen = sum(z["eigene_strecke_runde"] for z in teil) // (2 * len(namen))
        print(f"  {name}: eigene Strecke {eigen}/{laeufe}, fremde Strecken {sum(z['runde'] for z in teil)}/{len(teil)}",
              flush=True)
    speichere_csv("beispiele_fremd", zeilen)


TESTFAHRER = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
LERNTEMPO_RUNDEN = (0, 10, 30, 100, 200, 500, 1500)


class LinearesModell:
    """Kleinste Quadrate: Lenken und Gas als gewichtete Summe der 5 Augen (12 Zahlen, kein Netz)."""

    def __init__(self, X, Y):
        self.W = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]

    def aktiviere(self, augen):
        return np.append(augen, 1.0) @ self.W


def _lerntempo_lauf(auftrag):
    """Ein Testfahrer, ein Lauf, alle Bedingungen (eigene Funktion, damit mehrere Laeufe parallel rechnen koennen)."""
    import beispiele as B
    (name, verzoegerung, fehlerquote, abdriften), lauf = auftrag
    zeilen = []

    def merke(bedingung, netz, n):
        runde, anteil = teste_netz(netz)
        zeilen.append({"fahrer": name, "lauf": lauf, "bedingung": bedingung, "beispiele": n,
                       "runde": runde, "anteil": anteil})

    def lerne(X, Y, samen=0):
        return lerne_netz(X, Y, samen)

    def fahre(strecke):
        train.lade_strecke([strecke])
        return sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften))[:2]

    X1, Y1 = fahre("track1")
    X, Y = fahre("track2")   # ab hier ist track2 geladen: alle Tests laufen dort
    netz = B.Netz()
    Xa, Ya = B.lernbeispiele(X, Y, 0)
    for e in range(max(LERNTEMPO_RUNDEN) + 1):
        if e in LERNTEMPO_RUNDEN:
            merke(f"lernrunden_{e}", netz, len(X))
        netz.lerne(Xa, Ya)
    merke("antworten_vertauscht", lerne(X, Y[np.random.default_rng(lauf).permutation(len(Y))]), len(X))
    for sekunden in (2, 5, 10):
        n = sekunden * train.FPS
        merke(f"nur_{sekunden}_s", lerne(X[:n], Y[:n]), n)
    merke("andere_startgewichte", lerne(X, Y, samen=lauf + 1), len(X))
    merke("startgewichte_ohne_lernen", B.Netz(lauf + 1), 0)
    merke("vorgefahren_auf_track1", lerne(X1, Y1), len(X1))
    merke("linear", LinearesModell(X, Y), len(X))
    return zeilen


def _zufallsnetze(samen):
    """Zufaellige Netze fahren track2 einmal, ohne jedes Lernen (so entstehen die 50 Autos im ersten Versuch)."""
    train.lade_strecke(["track2"])
    zeilen = []
    for nr, genom in neat.Population(config, seed=samen).population.items():
        netz = neat.nn.FeedForwardNetwork.create(genom, config)
        a = Auto(train.strecke)
        while a.lebt and a.frames < train.MAX_FRAMES:
            aus = netz.activate(a.messe_sensoren())
            a.schritt(aus[0], aus[1])
        zeilen.append({"samen": samen, "netz": nr, "runde": int(a.runde_fertig), "anteil": round(a.anteil(), 3)})
    return zeilen


def messe_lerntempo(laeufe=20, populationen=40):
    """Warum geht das Lernen so schnell, und lernt das Netz wirklich nur aus den Beispielen?"""
    import time
    from multiprocessing import Pool
    import beispiele as B
    train.lade_strecke(["track2"])
    X, Y, _ = sammle_beispiele(testfahrer(2, 0.02, random.Random(11)))
    dauer = []
    for _ in range(5):
        start = time.perf_counter()
        lerne_netz(X, Y)
        dauer.append(time.perf_counter() - start)
    print(f"Lerntempo: Netz mit {sum(p.size for p in B.Netz().teile())} Zahlen, {len(X)} Beispiele, reine Rechenzeit "
          f"fuer {B.EPOCHEN} Lernrunden im Median {statistics.median(dauer):.2f} s", flush=True)
    with Pool() as pool:
        teile = pool.map(_lerntempo_lauf, [(f, lauf) for f in TESTFAHRER for lauf in range(laeufe)], chunksize=1)
        zufall = [z for teil in pool.map(_zufallsnetze, range(100, 100 + populationen)) for z in teil]
    zeilen = [z for teil in teile for z in teil]
    for b in dict.fromkeys(z["bedingung"] for z in zeilen):
        je = [[z for z in zeilen if z["bedingung"] == b and z["fahrer"] == f[0]] for f in TESTFAHRER]
        print(f"  {b:28s} ganze Runden " + " / ".join(f"{sum(z['runde'] for z in t):2d}" for t in je)
              + f" von {laeufe},  Median Strecke "
              + " / ".join(f"{100 * statistics.median(z['anteil'] for z in t):3.0f} %" for t in je), flush=True)
    print(f"  Zufallsnetze ohne Lernen: {sum(z['runde'] for z in zufall)} von {len(zufall)} schaffen eine ganze Runde, "
          f"{sum(z['anteil'] >= 0.25 for z in zufall)} mindestens ein Viertel", flush=True)
    speichere_csv("lerntempo", zeilen)
    speichere_csv("lerntempo_zufallsnetze", zufall)


def _lernrunden_lauf(auftrag):
    import beispiele as B
    from sim import Strecke
    (name, verzoegerung, fehlerquote, abdriften), lauf = auftrag
    train.lade_strecke(["track2"])

    def fahre(samen):
        return sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(samen), abdriften))[:2]

    X, Y = fahre(1000 + lauf)
    X2, Y2 = fahre(5000 + lauf)   # zweite Fahrt desselben Fahrers, nur zum Pruefen
    fremd = [Strecke(n) for n in ["track1"] + ["teststrecken/" + p[:-4] for p in sorted(os.listdir("teststrecken"))
                                               if p.endswith(".png")]]
    netz, zeilen = B.Netz(lauf + 1), []
    Xa, Ya = B.lernbeispiele(X, Y, 0)
    for e in range(1, 1501):
        netz.lerne(Xa, Ya)
        if e not in (50, 75, 100, 150, 200, 300, 500, 1000, 1500):
            continue
        runden_fremd = ""
        if e in (B.EPOCHEN, 1500):
            runden_fremd = 0
            for s in fremd:
                a = Auto(s)
                while a.lebt and a.frames < train.MAX_FRAMES:
                    aus = netz.aktiviere(a.messe_sensoren())
                    a.schritt(aus[0], aus[1])
                runden_fremd += int(a.runde_fertig)
        runde, anteil = teste_netz(netz)
        zeilen.append({"fahrer": name, "lauf": lauf, "lernrunden": e, "runde": runde, "anteil": anteil,
                       "fehler_beispiele": round(float(((netz.aktiviere(X) - Y) ** 2).mean()), 4),
                       "fehler_neue_fahrt": round(float(((netz.aktiviere(X2) - Y2) ** 2).mean()), 4),
                       "runden_fremd_von_7": runden_fremd})
    return zeilen


def messe_lernrunden(laeufe=20):
    """Der Fehler sinkt immer weiter, aber faehrt die KI auch immer besser?"""
    from multiprocessing import Pool
    with Pool() as pool:
        teile = pool.map(_lernrunden_lauf, [(f, lauf) for f in TESTFAHRER for lauf in range(laeufe)], chunksize=1)
    zeilen = [z for teil in teile for z in teil]
    print(f"Lernrunden: {laeufe} Laeufe je Testfahrer")
    for f in TESTFAHRER:
        for e in sorted({z["lernrunden"] for z in zeilen}):
            t = [z for z in zeilen if z["fahrer"] == f[0] and z["lernrunden"] == e]
            fremd = [z["runden_fremd_von_7"] for z in t if z["runden_fremd_von_7"] != ""]
            print(f"  {f[0]:12s} {e:5d}: {sum(z['runde'] for z in t):2d} von {laeufe} Runden, Fehler "
                  f"{statistics.mean(z['fehler_beispiele'] for z in t):.3f}, neue Fahrt "
                  f"{statistics.mean(z['fehler_neue_fahrt'] for z in t):.3f}"
                  + (f", fremde Strecken {sum(fremd)} von {7 * laeufe}" if fremd else ""), flush=True)
    speichere_csv("lernrunden", zeilen)


def messe_uebung(versuche=40):
    """Evolution mit und ohne die zusaetzlichen Uebungsfahrten, getestet auf nie gesehenen Strecken."""
    from sim import Strecke
    namen = ["track1"] + ["teststrecken/" + p[:-4] for p in sorted(os.listdir("teststrecken")) if p.endswith(".png")]
    print(f"Uebungsfahrten: Samen {SAMEN[0]}-{SAMEN[-1]}, je {versuche} Versuche, mit und ohne", flush=True)
    zeilen = []
    for modus in ("alle_4", "nur_sichtbar"):
        for samen in SAMEN:
            train.lade_strecke(["track2"])
            if modus == "alle_4":   # frueher in Station 1: zusaetzlich unsichtbar andersherum und mit enger Strasse
                train.laeufe = [Strecke("track2", rueckwaerts=r, schmaler=s) for s in (0, train.SCHMALER) for r in (False, True)]
            population = neat.Population(config, seed=samen)
            with contextlib.redirect_stdout(io.StringIO()):
                population.run(train.bewerte, versuche)
            netz = neat.nn.FeedForwardNetwork.create(population.best_genome, config)
            for strecke in namen:
                for rueck in (False, True):
                    a = Auto(Strecke(strecke, rueckwaerts=rueck))
                    while a.lebt and a.frames < train.MAX_FRAMES:
                        aus = netz.activate(a.messe_sensoren())
                        a.schritt(aus[0], aus[1])
                    zeilen.append({"modus": modus, "samen": samen, "strecke": strecke, "rueckwaerts": int(rueck),
                                   "runde": int(a.runde_fertig)})
        teil = [z for z in zeilen if z["modus"] == modus]
        print(f"  {modus}: {sum(z['runde'] for z in teil)}/{len(teil)} ganze Runden auf fremden Strecken", flush=True)
    speichere_csv("uebungsfahrten", zeilen)


def messe_faul(laeufe=20, reaktionen=(4, 7)):
    """Mitlenken mit einem fleissigen und einem faulen Fahrer (drueckt nur bei deutlichem Fehler der KI),
    ohne Taste = geradeaus (Spiel bis 20.12.) gegen ohne Taste = bestaetigen (Spiel ab 21.12.). Ausgleich 4."""
    import beispiele as B
    train.lade_strecke(["track2"])
    fahrer = (("sauber", 2, 0.02, 0), ("schlampig", 3, 0.25, 0), ("ausrutscher", 2, 0.02, 90))
    print(f"Mitlenken mit faulem Fahrer: {laeufe} Laeufe je Fall", flush=True)
    zeilen = []
    for faul in (True, False):
        for name, verzoegerung, fehlerquote, abdriften in fahrer:
            for reaktion in reaktionen:
                for bestaetigen in (False, True):
                    ok = 0
                    for lauf in range(laeufe):
                        X, Y, _ = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf),
                                                              abdriften), frueher=True)
                        X, Y = list(X), [tuple(y) for y in Y]
                        for _ in range(2):
                            helfer = testfahrer(reaktion, fehlerquote, random.Random(700 + lauf), abdriften)
                            x2, y2, _ = mitlenken(lerne_netz(X, Y, frueher=True), helfer, B.KORREKTUR_ZEIT, ausgleich=B.AUSGLEICH,
                                                  faul=faul, bestaetigen=bestaetigen)
                            X += x2
                            Y += y2
                        runde, anteil = teste_netz(lerne_netz(X, Y, frueher=True))
                        ok += runde
                        zeilen.append({"mensch": "faul" if faul else "fleissig", "fahrer": name,
                                       "reaktion_frames": reaktion, "ohne_taste": "bestaetigen" if bestaetigen
                                       else "geradeaus", "lauf": lauf, "runde": runde, "anteil": anteil})
                    print(f"  {'faul' if faul else 'fleissig'} {name} Reaktion {reaktion} ohne Taste = "
                          f"{'bestaetigen' if bestaetigen else 'geradeaus'}: {ok}/{laeufe}", flush=True)
    speichere_csv("mitlenken_faul", zeilen)


def messe_dauer(samen_liste=range(10), hoechstens=40):
    """Sekunden sichtbare Fahrt (60 Bilder/s) bis zur ersten ganzen Runde in Station 1."""
    class Fertig(Exception):
        pass
    zeilen = []
    print("Dauer bis zur ersten ganzen Runde (sichtbare Fahrt)", flush=True)
    for samen in samen_liste:
        train.lade_strecke(["track2"])
        population = neat.Population(config, seed=samen)
        sekunden = [0.0]

        def bewerte(genomes, cfg):
            train.bewerte(genomes, cfg)
            sichtbar = train.bewerte.letzte_laeufe[0]
            sekunden[0] += max(a.frames for a in sichtbar) / train.FPS
            if any(a.runde_fertig for a in sichtbar):
                raise Fertig

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                population.run(bewerte, hoechstens)
        except Fertig:
            pass
        zeilen.append({"samen": samen, "versuche": len(train.verlauf), "sekunden": round(sekunden[0], 1)})
        print(f"  Samen {samen}: erste Runde in Versuch {len(train.verlauf)} nach {sekunden[0]:.1f} s", flush=True)
    speichere_csv("dauer", zeilen)


def messe_bremse(hoechstens=60):
    """Was macht NEAT langsamer: kleine Startwerte, kleine Mutationen oder erst beides zusammen?"""
    class Fertig(Exception):
        pass
    alt, neu = (1.0, 0.5, 0.1), (0.2, 0.2, 0.02)   # Streuung der Startwerte, Mutation, neu ausgewuerfelter Anteil
    faelle = {"beides gross (vorher)": alt, "nur Startwerte klein": (neu[0],) + alt[1:],
              "nur Mutationen klein": alt[:1] + neu[1:], "beides klein (jetzt)": neu}
    g = config.genome_config
    zeilen = []

    def bewerte(genomes, cfg):
        train.bewerte(genomes, cfg)
        if train.rundenzeiten[-1] is not None:
            raise Fertig

    print(f"Bremse: Samen {SAMEN[0]}-{SAMEN[-1]}, Versuche bis zur ersten ganzen Runde", flush=True)
    for name, (start, mutation, ersatz) in faelle.items():
        for art in ("weight", "bias"):
            setattr(g, art + "_init_stdev", start)
            setattr(g, art + "_mutate_power", mutation)
            setattr(g, art + "_replace_rate", ersatz)
        werte = []
        for samen in SAMEN:
            train.lade_strecke(["track2"])
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    neat.Population(config, seed=samen).run(bewerte, hoechstens)
            except Fertig:
                pass
            werte.append(len(train.verlauf))
            zeilen.append({"einstellung": name, "samen": samen, "versuche": werte[-1],
                           "geschafft": int(train.rundenzeiten[-1] is not None)})
        print(f"  {name}: Median {statistics.median(werte)}, {min(werte)} bis {max(werte)}", flush=True)
    speichere_csv("bremse", zeilen)


def messe_lernkurve(versuche=40):
    """Lernkurven fuer Poster und Paper: mehrere unabhaengige Laeufe, damit man Streuung sieht."""
    import csv
    from sim import Strecke
    os.makedirs("messdaten", exist_ok=True)
    endung = ("_fest" if FEST else "") + (f"_{SAMEN[0]}-{SAMEN[-1]}" if SAMEN != list(range(10)) else "")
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


def messe_gehirne(versuche=40):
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


def messe_frueh(versuche=(5, 10, 20)):
    """Wie gut ist das gespeicherte Netz, wenn jemand Station 1 schon nach wenigen Versuchen beendet?
    Gemessen mit allen Augen auf track2 vorwaerts und rueckwaerts (Grund fuer referenz_netz.pkl in Station 3)."""
    import augen
    from sim import Strecke
    print(f"Fruehes Netz: Samen {SAMEN[0]}-{SAMEN[-1]}, nach {list(versuche)} Versuchen", flush=True)
    zeilen = []
    for anzahl in versuche:
        for samen in SAMEN:
            train.lade_strecke(["track2"])
            with contextlib.redirect_stdout(io.StringIO()):
                neat.Population(config, seed=100 + samen).run(train.bewerte, anzahl)
            with open(train.DATEI, "rb") as f:
                netz = neat.nn.FeedForwardNetwork.create(pickle.load(f), config)
            for rueck in (False, True):
                a = Auto(Strecke("track2", rueckwaerts=rueck))
                while a.lebt and a.frames < train.MAX_FRAMES:
                    augen.fahre(netz, a, set())
                zeilen.append({"versuche": anzahl, "samen": samen, "rueckwaerts": int(rueck),
                               "runde": int(a.runde_fertig)})
        teil = [z for z in zeilen if z["versuche"] == anzahl]
        print(f"  nach {anzahl} Versuch(en): {sum(z['runde'] for z in teil)}/{len(teil)} Runden", flush=True)
    speichere_csv("frueh_gespeichert", zeilen)


def _kurve_lauf(auftrag):
    """Vorfahren (10 s, damit genug Netze scheitern), lernen. Scheitert die KI: 5 s nachueben, dann neu lernen."""
    import beispiele as B
    (name, verzoegerung, fehlerquote, abdriften), lauf = auftrag
    train.lade_strecke(["track2"])

    def lerne(X, Y, geuebt=0):
        return lerne_netz(X, Y, lauf + 1, geuebt)

    def nachueben(nr, frames):
        fahrer = testfahrer(verzoegerung, fehlerquote, random.Random(9000 + lauf), abdriften)
        X, Y, fahrt, auto, lenkung = [], [], [], B.auto_ab(train.strecke, nr), 0.0
        for _ in range(frames):
            augen = auto.messe_sensoren()
            ziel, gas_taste = fahrer(augen)
            lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, ziel - lenkung))
            gas = 1.0 if gas_taste else B.GAS_NORMAL
            fahrt.append((augen, (ziel, gas), None))
            auto.schritt(lenkung, gas)
            if not auto.lebt:
                B.merke(fahrt, not auto.runde_fertig, X, Y)
                fahrt, auto, lenkung = [], B.auto_ab(train.strecke, nr), 0.0
        B.merke(fahrt, False, X, Y)
        return X, Y

    X, Y, _ = sammle_beispiele(testfahrer(verzoegerung, fehlerquote, random.Random(11 + lauf), abdriften), B.GENUG)
    X, Y = list(X), [tuple(y) for y in Y]
    a = Auto(train.strecke)
    netz = lerne(X, Y)
    while a.lebt and a.frames < train.MAX_FRAMES:
        a.schritt(*netz.aktiviere(a.messe_sensoren()))
    zeilen = [{"fahrer": name, "lauf": lauf, "bedingung": "vorher", "runde": int(a.runde_fertig), "anteil": round(a.anteil(), 3)}]
    if a.runde_fertig:
        return zeilen
    for bedingung, nr, mal in (("ab_start_dreifach", 0, 3), ("2_vor_crash_dreifach", max(0, a.cp_gesamt - 2), 3),
                               ("4_vor_crash_einfach", max(0, a.cp_gesamt - 4), 1),
                               ("4_vor_crash_dreifach", max(0, a.cp_gesamt - 4), 3)):   # so im Spiel
        x2, y2 = nachueben(nr, B.UEBEN_GENUG)
        B.UEBEN_ZAEHLT = mal
        runde, anteil = teste_netz(lerne(X + x2, Y + y2, len(x2)))
        zeilen.append({"fahrer": name, "lauf": lauf, "bedingung": bedingung, "runde": runde, "anteil": anteil})
    B.UEBEN_ZAEHLT = 3
    return zeilen


def messe_kurve(laeufe=80):
    from multiprocessing import Pool
    with Pool() as pool:
        teile = pool.map(_kurve_lauf, [(f, lauf) for f in TESTFAHRER for lauf in range(laeufe)], chunksize=1)
    zeilen = [z for teil in teile for z in teil]
    print(f"Kurve nachueben: {laeufe} Laeufe je Testfahrer (programmiert, keine Menschen)")
    for f in TESTFAHRER:
        for b in dict.fromkeys(z["bedingung"] for z in zeilen):
            t = [z for z in zeilen if z["fahrer"] == f[0] and z["bedingung"] == b]
            if t:
                print(f"  {f[0]:12s} {b:20s} {sum(z['runde'] for z in t):2d} von {len(t):2d} Runden, "
                      f"Median Strecke {100 * statistics.median(z['anteil'] for z in t):.0f} %", flush=True)
    speichere_csv("kurve", zeilen)


def _teilstrecke_lauf(auftrag):
    import beispiele as B
    (name, verzoegerung, fehlerquote, abdriften), lauf, grenze = auftrag
    train.lade_strecke(["track2"])
    fahrer = testfahrer(verzoegerung, fehlerquote, random.Random(500 + lauf), abdriften)
    X, Y, fahrt, auto, lenkung = [], [], [], Auto(train.strecke), 0.0
    for _ in range(B.FAHRZEIT):
        augen = auto.messe_sensoren()
        ziel, gas_taste = fahrer(augen)
        lenkung += max(-B.LENK_SCHRITT, min(B.LENK_SCHRITT, ziel - lenkung))
        gas = 1.0 if gas_taste else B.GAS_NORMAL
        fahrt.append((augen, (ziel, gas), None))
        auto.schritt(lenkung, gas)
        if not auto.lebt or auto.anteil() >= grenze:   # Grenze erreicht: zurueck an den Start
            B.merke(fahrt, not auto.lebt and not auto.runde_fertig, X, Y)
            fahrt, auto, lenkung = [], Auto(train.strecke), 0.0
    B.merke(fahrt, False, X, Y)
    runde, anteil = teste_netz(lerne_netz(X, Y, lauf + 1))
    return {"fahrer": name, "lauf": lauf, "gesehen": grenze, "runde": runde, "anteil": anteil}


def messe_teilstrecke(laeufe=20):
    from multiprocessing import Pool
    grenzen = (1.0, 0.75, 0.5, 0.25, 0.15)
    with Pool() as pool:
        zeilen = pool.map(_teilstrecke_lauf, [(f, lauf, g) for g in grenzen for f in TESTFAHRER for lauf in range(laeufe)])
    print(f"Teilstrecke: {laeufe} Laeufe je Testfahrer (programmiert, keine Menschen)")
    for g in grenzen:
        print(f"  gesehen bis {g * 100:3.0f} %: ganze Runden " + " / ".join(
            str(sum(z["runde"] for z in zeilen if z["gesehen"] == g and z["fahrer"] == f[0])) for f in TESTFAHRER), flush=True)
    speichere_csv("teilstrecke", zeilen)


if __name__ == "__main__":
    bekannt = ("lernkurve schummel regler augen beispiele gehirne korrigieren dauer reaktion fremd uebung faul frueh "
               "sortieren lerntempo bremse lernrunden kurve teilstrecke").split()
    if set(WAHL) - set(bekannt):
        sys.exit(f"Unbekannte Messung: {' '.join(set(WAHL) - set(bekannt))}. Es gibt: {' '.join(bekannt)}. "
                 "Station 2 und Duell misst messung_mensch.py.")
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
    if "korrigieren" in WAHL:
        messe_korrigieren()
    if "dauer" in WAHL:
        messe_dauer()
    if "reaktion" in WAHL:
        messe_reaktion()
    if "fremd" in WAHL:
        messe_fremd()
    if "uebung" in WAHL:
        messe_uebung()
    if "faul" in WAHL:
        messe_faul()
    if "frueh" in WAHL:
        messe_frueh()
    if "sortieren" in WAHL:
        messe_sortieren()
    if "lerntempo" in WAHL:
        messe_lerntempo()
    if "bremse" in WAHL:
        messe_bremse()
    if "lernrunden" in WAHL:
        messe_lernrunden()
    if "kurve" in WAHL:
        messe_kurve()
    if "teilstrecke" in WAHL:
        messe_teilstrecke()
