"""Schnelltests: laeuft die Simulation, das Training (ohne Fenster) und der Scan?
Start:  python tests/test_smoke.py
"""
import os
import sys
import tempfile

wurzel = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(wurzel)                      # sim.py und scan.py suchen Dateien im aktuellen Ordner
sys.path.insert(0, wurzel)
sys.argv = [sys.argv[0], "--headless"]   # train.py liest sys.argv

import cv2
import neat
import pygame
import numpy as np
import make_vorlage as V
import scan
import train
from sim import Strecke, Auto


def test_strecke_und_auto():
    for rueck in (False, True):
        for schmal in (0, 6):
            s = Strecke("track2", rueckwaerts=rueck, schmaler=schmal)
            assert s.checkpoints and s.ist_strasse(*s.start)
            a = Auto(s)
            for _ in range(30):
                a.schritt(0.0, 0.0)
            assert 0.0 <= a.anteil() <= 1.0


def test_training_ohne_fenster():
    train.DATEI = os.path.join(tempfile.mkdtemp(), "netz.pkl")   # nicht das echte bestes_netz.pkl ueberschreiben
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(wurzel, "config-neat.txt"))
    neat.Population(config).run(train.bewerte, 2)
    assert len(train.verlauf) == 2 and os.path.exists(train.DATEI)


def test_schummel_modus():
    """Schummel-Modus: Punkte = Frames bis zum Crash, unabhaengig von Checkpoints."""
    a = Auto(Strecke("track2"))
    for _ in range(30):
        a.schritt(0.0, 0.0)
    train.SCHUMMEL = True
    try:
        assert train.punkte(a) == a.frames > 0
    finally:
        train.SCHUMMEL = False
    assert train.punkte(a) == a.fitness()


def test_belohnungs_regler():
    """Regler: dazwischen ist die Bewertung die Mischung aus Fortschritt und Ueberleben, Pfeiltasten verstellen ihn."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # Tastendruecke brauchen ein (unsichtbares) Fenstersystem
    pygame.display.init()
    train.pygame = pygame   # train.py importiert pygame nur mit Fenster; verarbeite_tasten braucht es
    a = Auto(Strecke("track2"))
    for _ in range(30):
        a.schritt(0.0, 0.0)
    try:
        train.SCHUMMEL = 0.5
        erwartet = 0.5 * a.fitness() + 0.5 * a.frames * train.FRAMES_PUNKTE
        assert abs(train.punkte(a) - erwartet) < 1e-9
        train.SCHUMMEL = 0.0
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP, mod=0, unicode=""))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP, mod=0, unicode=""))
        train.verarbeite_tasten()
        assert train.SCHUMMEL == 0.5
        for _ in range(5):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN, mod=0, unicode=""))
        train.verarbeite_tasten()
        assert train.SCHUMMEL == 0.0
        # beim Selbstfahren (L) und Augen-Spiel (G) duerfen Pfeil hoch/runter und C die Belohnung nicht aendern
        train.REGLER_AKTIV = False
        for taste in (pygame.K_UP, pygame.K_c):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=taste, mod=0, unicode=""))
        train.verarbeite_tasten()
        assert train.SCHUMMEL == 0.0
    finally:
        train.SCHUMMEL = 0.0
        train.REGLER_AKTIV = True
        del train.pygame


def test_strecke_malen():
    """Mit der Maus gemalte Runde wird zur fahrbaren Strecke, zu kurze oder sich kreuzende Striche werden abgelehnt."""
    import math
    import malen
    name = os.path.join(tempfile.mkdtemp(), "gemalt")
    runde = [(500 + 380 * math.cos(t / 100 * 2 * math.pi), 350 + 250 * math.sin(t / 100 * 2 * math.pi)) for t in range(100)]
    assert malen.strecke_aus_punkten(runde, name) == name
    strecke = Strecke(name)
    assert len(strecke.checkpoints) > 10 and strecke.ist_strasse(*strecke.start)
    for schlecht in ([(10, 10), (20, 20)] * 8, [(100 + i * 5, 300) for i in range(200)] + [(1100 - i * 5, 310) for i in range(200)]):
        try:
            malen.strecke_aus_punkten(schlecht, name)
            assert False, "haette abgelehnt werden muessen"
        except scan.ScanFehler:
            pass


def test_wasd_steuerung():
    """Selbstfahren: A/D lenken, W gibt Gas, S bremst (Pfeiltasten gehen auch); ohne Taste gemuetliches Tempo."""
    import collections
    import beispiele

    def tasten(*keys):
        z = collections.defaultdict(bool)
        for k in keys:
            z[k] = True
        return z
    assert beispiele.lenken_und_gas(tasten()) == (0.0, beispiele.GAS_NORMAL)
    assert beispiele.lenken_und_gas(tasten(pygame.K_w, pygame.K_d)) == (1.0, 1.0)
    assert beispiele.lenken_und_gas(tasten(pygame.K_s, pygame.K_a)) == (-1.0, -1.0)
    assert beispiele.lenken_und_gas(tasten(pygame.K_UP, pygame.K_LEFT)) == (-1.0, 1.0)


def test_missionen_vollstaendig():
    """Jede Mission hat Menue-Karte, Einfuehrung und "Das hast du gelernt"."""
    import missionen
    for n in (1, 2, 3):
        assert missionen.MISSIONEN[n]["titel"] and missionen.EINFUEHRUNG[n] and missionen.EINFUEHRUNG_FACH[n]
        satz, zeilen, fach = missionen.LEKTION[n]
        assert satz and zeilen and fach
    # Tipp-Fragen vor Mission 3: zu jeder Wahl im Menue eine Frage mit drei Antworten (Tasten 1 2 3)
    for art in ("schummeln", "augen"):
        satz, frage, antworten = missionen.TIPP_FRAGEN[art]
        assert satz and frage.endswith("?") and len(antworten) == 3


def test_lernen_aus_beispielen():
    """Das Netz aus beispiele.py lernt per Gradientenabstieg: Fehler sinkt auf einfachen Beispielen."""
    import beispiele
    zufall = np.random.default_rng(0)
    X = zufall.random((300, 5))
    Y = np.stack([np.tanh(2 * (X[:, 3] - X[:, 1])), np.full(300, -0.7)], axis=1)   # "lenke dahin, wo Platz ist"
    netz = beispiele.Netz()
    fehler = [netz.lerne(X, Y) for _ in range(300)]
    assert fehler[-1] < fehler[0] * 0.2
    assert netz.aktiviere(X[0]).shape == (2,)


def test_augen_zuhalten():
    """Abgeschaltetes Auge: Netz bekommt BLIND_WERT, die Anzeige (auto.sensoren) bekommt 0, andere Augen bleiben."""
    import augen
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(wurzel, "config-neat.txt"))
    genom = neat.Population(config).population[1]
    netz = neat.nn.FeedForwardNetwork.create(genom, config)
    gesehen = []
    orig = netz.activate
    netz.activate = lambda eingabe: gesehen.append(list(eingabe)) or orig(eingabe)
    a = Auto(Strecke("track2"))
    augen.fahre(netz, a, {0, 4})
    assert gesehen[0][0] == gesehen[0][4] == augen.BLIND_WERT
    assert a.sensoren[0] == a.sensoren[4] == 0.0
    assert 0.0 <= gesehen[0][2] <= 1.0


def test_referenz_netz_faehrt():
    """Mission 3 und das Menue brauchen ein Netz, das mit allen Augen sicher faehrt (sonst gibt es nichts zu vergleichen)."""
    import augen
    genom, config = augen.lade_netz()
    assert genom is not None
    netz = neat.nn.FeedForwardNetwork.create(genom, config)
    for rueck in (False, True):
        a = Auto(Strecke("track2", rueckwaerts=rueck))
        while a.lebt and a.frames < train.MAX_FRAMES:
            augen.fahre(netz, a, set())
        assert a.runde_fertig


def test_sortieren_findet_gruppen():
    """k-Means (sortieren.py) findet drei klar getrennte Haufen wieder, nummeriert sie von links nach rechts
    und gibt bei gleichem Samen dieselbe Gruppierung zurueck."""
    import numpy as np
    import sortieren
    zufall = np.random.default_rng(0)
    # links viel Platz schraeg links, vorne, rechts viel Platz schraeg rechts (Spalten = 5 Augen)
    mitten = np.array([[0.1, 0.7, 0.2, 0.1, 0.1], [0.1, 0.2, 0.7, 0.2, 0.1], [0.1, 0.1, 0.2, 0.7, 0.1]])
    X = np.vstack([m + zufall.normal(0, 0.03, (100, 5)) for m in mitten])
    mitte, gruppe, verlauf = sortieren.ordne(*sortieren.bestes_kmeans(X))
    wahr = np.repeat([0, 1, 2], 100)
    assert (gruppe == wahr).mean() > 0.99, "drei getrennte Haufen muessen gefunden werden"
    assert np.allclose(mitte, mitten, atol=0.05)
    assert len(verlauf) >= 2 and np.array_equal(verlauf[-1][1], gruppe)
    assert [sortieren.gruppenname(m, X.mean(0)) for m in mitte] == ["Mehr Platz links", "Vorne viel Platz", "Mehr Platz rechts"]
    # zwei Gruppen "vorne": die mit weniger Platz vorne kommt zuerst, die Nummern bleiben bei jedem Lauf gleich
    vorn = np.array([[0.1, 0.2, 0.3, 0.2, 0.1], [0.1, 0.2, 0.8, 0.2, 0.1], [0.1, 0.7, 0.2, 0.1, 0.1]])
    m2, g2, _ = sortieren.ordne(vorn, np.array([0, 1, 2]), [(vorn, np.array([0, 1, 2]))])
    assert np.allclose(m2[:, 2], [0.2, 0.3, 0.8]) and list(g2) == [1, 2, 0]
    m1, g1, _ = sortieren.bestes_kmeans(X)
    m2, g2, _ = sortieren.bestes_kmeans(X)
    assert np.array_equal(g1, g2)
    # ein Haufen leer geworden (alle Punkte gleich): darf nicht abstuerzen
    sortieren.bestes_kmeans(np.zeros((150, 5)))


def blatt(mit_linie):
    """Kuenstliches Foto der Vorlage: 4 Marker, optional eine schwarze Ellipse durch den Start-Pfeil."""
    bild = np.full((V.H, V.B, 3), 255, np.uint8)
    for nr, (ex, ey) in V.MARKER_ECKEN.items():
        m = np.array(V.marker_bild(nr))
        bild[ey - V.MARKER // 2: ey + V.MARKER // 2, ex - V.MARKER // 2: ex + V.MARKER // 2] = m
    if mit_linie:
        mitte = (V.B // 2, V.FY + V.FELD_H // 2)
        achsen = (1000, V.FELD_H // 2 - 240)    # unterster Punkt liegt genau am Start
        cv2.ellipse(bild, mitte, achsen, 0, 0, 360, (20, 20, 20), 40)
    return cv2.cvtColor(bild, cv2.COLOR_RGB2BGR)


def test_scan_gute_zeichnung():
    name = os.path.join(tempfile.mkdtemp(), "besucher")
    scan.scanne(blatt(True), name)
    s = Strecke(name)
    assert len(s.checkpoints) > 10 and s.ist_strasse(*s.start)


def test_scan_leeres_blatt():
    try:
        scan.scanne(blatt(False), os.path.join(tempfile.mkdtemp(), "x"))
    except scan.ScanFehler:
        return
    raise AssertionError("leeres Blatt haette einen ScanFehler geben muessen")


if __name__ == "__main__":
    tests = [t for n, t in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "Tests bestanden")
