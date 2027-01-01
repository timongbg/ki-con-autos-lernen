"""Schnelltests: laeuft die Simulation, das Training (ohne Fenster) und der Scan?
Start:  python tests/test_smoke.py
"""
import glob
import math
import os
import subprocess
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


def test_stationen_vollstaendig():
    """Jede Station hat Menue-Karte, Einfuehrung und "Das hast du gelernt"."""
    import stationen
    for n in (1, 2, 3):
        assert stationen.STATIONEN[n]["titel"] and stationen.EINFUEHRUNG[n] and stationen.EINFUEHRUNG_FACH[n]
        satz, zeilen, fach = stationen.LEKTION[n]
        assert satz and zeilen and fach
    # Station 3: zu jedem Experiment Tipp-Frage, Aufloesung und eine Vorfuehrung
    import experimente
    assert set(stationen.EXPERIMENTE) == set(experimente.ABLAUF)
    for e in stationen.EXPERIMENTE.values():
        assert e["frage"].endswith("?") and len(e["antworten"]) == 3 and 0 <= e["richtig"] < 3 and e["warum"] and e["echt"]


def test_experimente_zeigen_was_im_text_steht():
    """Station 3: Die gespeicherten Netze tun, was die Aufloesung behauptet."""
    import experimente as ex
    def fahre(fahrer, frames=2000):
        while fahrer.auto.lebt and fahrer.auto.frames < frames:
            fahrer.schritt()
        return fahrer
    def netz(genom):
        return neat.nn.FeedForwardNetwork.create(genom, config).activate
    config = ex._neat_config()
    ordner = lambda n: os.path.join(ex.ORDNER, n)
    # 1. Kreisen bringt mehr Meter als die Runde, und niemand faehrt dabei ins Ziel
    daten, platz = ex._lade("kreisen"), Strecke("track2", schmaler=-ex.KREIS_BREITER)
    kreis = fahre(ex.Fahrer(netz(daten["beste"][2]), platz, None, kreisen_erlaubt=True), ex.KREIS_FRAMES)
    runde = fahre(ex.Fahrer(netz(daten["normal"]), platz, None, kreisen_erlaubt=True), ex.KREIS_FRAMES)
    assert kreis.auto.lebt and runde.auto.runde_fertig and kreis.weg > 2 * runde.weg
    # 2. Alle Augen offen: Runde. Ein Auge zu: Crash
    genom, _ = ex.augen_netz()
    for blind in (set(), {1}, {2}, {3}):
        f = ex.Fahrer(netz(genom), Strecke("track2"), None)
        f.blind = blind
        assert fahre(f).auto.runde_fertig == (not blind)
    # 3. und 4. Vergleichsnetz schafft beides, das andere nur das Geuebte
    for name, alt, neu, sicht in (("einseitig", Strecke(ordner("oval")), Strecke(ordner("oval"), rueckwaerts=True), "augen"),
                                  ("auswendig", Strecke("track2"), Strecke(ordner("baustelle")), "ort")):
        daten = ex._lade(name)
        for wer, s, erwartet, sinn in (("problem", alt, True, sicht), ("problem", neu, False, sicht),
                                       ("vergleich", neu, True, "augen")):
            assert fahre(ex.Fahrer(ex._beispielnetz(daten[wer]), s, None, sicht=sinn)).auto.runde_fertig == erwartet, (name, wer)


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
    """Station 3 und das Menue brauchen ein Netz, das mit allen Augen sicher faehrt (sonst gibt es nichts zu vergleichen)."""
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


def test_scan_unscharfes_foto():
    """Im unscharfen Foto faerbt der gruene Start-Pfeil die Linie, die ihn kreuzt. Das darf keine Luecke geben."""
    import make_vorlage as V
    bild = cv2.imread(os.path.join(wurzel, "vorlage_a4.png"))
    mitte = (V.FX + V.FELD_B // 2, V.FY + V.FELD_H // 2)
    cv2.ellipse(bild, mitte, (1000, V.START[1] - mitte[1]), 0, 0, 360, (40, 30, 30), 28, cv2.LINE_AA)   # durch den Pfeil
    foto = np.full((720, 1280, 3), 100, np.uint8)
    klein = cv2.resize(bild, (900, 636), interpolation=cv2.INTER_AREA)
    foto[40:676, 190:1090] = klein
    name = os.path.join(tempfile.mkdtemp(), "besucher")
    scan.scanne(cv2.GaussianBlur(foto, (0, 0), 2.5), name)
    s = Strecke(name)
    assert s.ist_strasse(*s.start)


def freies_blatt(art, wand):
    """Kuenstliches Kamerabild: ein weisses Blatt ohne Marker, schraeg vor eine Wand gehalten."""
    bild = np.full((720, 1280, 3), wand, np.uint8)
    rand = np.int32([(290, 130), (1010, 100), (1040, 610), (260, 630)])
    cv2.fillPoly(bild, [rand], (232, 234, 236))
    w = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    if art == "acht":
        linie = np.stack([650 + 250 * np.sin(w), 365 + 150 * np.sin(2 * w)], axis=1)
    else:
        r = 150 + 35 * np.cos(3 * w)
        linie = np.stack([650 + 1.6 * r * np.cos(w), 365 + r * np.sin(w)], axis=1)
    if art == "offen":
        linie = linie[:140]
    if art != "leer":
        cv2.polylines(bild, [linie.astype(np.int32).reshape(-1, 1, 2)], art != "offen", (50, 40, 35), 5, cv2.LINE_AA)
    rauschen = np.random.default_rng(0).normal(0, 4, bild.shape)
    return np.clip(cv2.GaussianBlur(bild, (0, 0), 1) + rauschen, 0, 255).astype(np.uint8)


def test_scan_freies_blatt():
    name = os.path.join(tempfile.mkdtemp(), "besucher")
    for wand in ((60, 60, 70), (215, 218, 220)):          # dunkle und helle Wand
        for foto in (freies_blatt("rund", wand), cv2.flip(freies_blatt("rund", wand), 1)):
            info = {}
            scan.scanne(foto, name, info)
            s = Strecke(name)
            assert len(s.checkpoints) > 10 and s.ist_strasse(*s.start) and info["linie"] is not None
        for art in ("leer", "offen", "acht"):
            try:
                scan.scanne(freies_blatt(art, wand), name)
            except scan.ScanFehler:
                continue
            raise AssertionError(f"{art}: haette einen ScanFehler geben muessen")


def gegenlicht(art):
    """Kuenstliches Kamerabild wie bei einem echten Fehlschlag: Das Blatt haengt vor einem hellen Fenster und ist dunkler als
    der Hintergrund. Duenner Strich, dazu eine Falte und ein durchscheinender Aufdruck."""
    bild = np.full((1080, 1920, 3), (105, 108, 110), np.uint8)
    bild[:, 1250:] = 252                                                       # Fenster
    cv2.rectangle(bild, (430, 230), (1410, 910), (152, 145, 143), -1)          # Blatt
    cv2.line(bild, (905, 230), (912, 910), (141, 135, 133), 3)                 # Falte
    for i, text in enumerate(("Hochschule", "Postfach 12", "Tel 0123")):       # Aufdruck
        cv2.putText(bild, text, (1190, 300 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 1, (120, 116, 118), 2, cv2.LINE_AA)
    w = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    r = 1 + 0.25 * np.cos(3 * w) + 0.1 * np.sin(5 * w)
    linie = np.stack([860 + 300 * r * np.cos(w), 590 + 210 * r * np.sin(w)], axis=1)
    if art == "linie":
        cv2.polylines(bild, [np.int32(linie).reshape(-1, 1, 2)], True, (95, 92, 92), 2, cv2.LINE_AA)
    rauschen = np.random.default_rng(1).normal(0, 3, bild.shape)
    return np.clip(cv2.GaussianBlur(bild, (0, 0), 0.8) + rauschen, 0, 255).astype(np.uint8), linie


def test_scan_gegenlicht():
    name, info = os.path.join(tempfile.mkdtemp(), "besucher"), {}
    foto, wahr = gegenlicht("linie")
    scan.scanne(foto, name, info, gruendlich=False)
    abstand = np.linalg.norm(wahr[:, None] - np.asarray(info["linie"])[None], axis=2)
    assert abstand.min(axis=1).max() < 12 and abstand.min(axis=0).max() < 12    # Pixel im Foto
    try:
        scan.scanne(gegenlicht("leer")[0], name)
    except scan.ScanFehler:
        return
    raise AssertionError("leeres Blatt vor dem Fenster haette einen ScanFehler geben muessen")


def test_w_ist_in_station_2_gas():
    """W wuerfelt nur waehrend der Evolution in Versuch 1 neu. Beim Fahren in Station 2 darf es niemanden rauswerfen."""
    quelle = open(os.path.join(wurzel, "start.py"), encoding="utf-8").read()
    ab = quelle.index("class Weiter(Exception)")
    raum = {"pygame": pygame, "train": train}
    exec(quelle[ab:quelle.index("def oeffne_kamera")], raum)
    train.verlauf.clear()
    raum["taste_im_training"](pygame.K_w)     # Station 2: nichts passiert
    raum["im_training"] = True
    try:
        raum["taste_im_training"](pygame.K_w)
    except raum["Weiter"] as w:
        assert w.wohin == "wuerfeln"
    else:
        raise AssertionError("in Versuch 1 soll W neu wuerfeln")


def test_ab_jeder_stelle_ueben():
    """Station 2: Man kann an jeder Stelle der Strecke starten, und nachgeuebte Beispiele zaehlen dreifach."""
    import beispiele as B
    for name in ("track1", "track2"):
        s = Strecke(name)
        for nr, (x, y) in enumerate(B.startpunkte(s)):
            assert s.ist_strasse(x, y) and B.naechster_punkt(s, x, y)[1] == 0
            a = B.auto_ab(s, nr)
            for _ in range(8):
                a.schritt(0.0, 0.0)
            assert a.lebt and a.cp_gesamt <= 2, (name, nr)
        ende = Auto(s)
        ende.cp_gesamt = 10
        assert B.vorschlag(s, ende) == 10 - B.VOR_DEM_CRASH
    X, Y = B.lernbeispiele([[0] * 5, [1] * 5], [(0, 0), (1, 1)], 1)
    n = 1 + B.UEBEN_ZAEHLT
    assert len(X) == len(Y) == 2 * n and X[:n, 0].sum() == B.UEBEN_ZAEHLT   # zweite Haelfte: gespiegelt


def test_lernziel_ist_die_taste():
    """Station 2: Gelernt wird die Taste 3 Bilder spaeter, Bilder vor dem Crash fallen weg, Spiegeln dreht die Lenkung um."""
    import beispiele as B
    B.ORTE.clear()
    fahrt = [([i, 0, 0, 0, -i], (1.0 if i >= 20 else 0.0, -0.7), (i, i)) for i in range(60)]
    X, Y = [], []
    assert B.merke(fahrt, True, X, Y) == 60 - B.WEG_VOR_CRASH == len(X) == len(Y) == len(B.ORTE)
    assert Y[20 - B.TASTE_VORAUS][0] == 1.0 and Y[19 - B.TASTE_VORAUS][0] == 0.0
    assert B.merke(fahrt[:2], False, X, Y) == 0
    Xa, Ya = B.lernbeispiele(X, Y, 0)
    assert list(Xa[len(X) + 5]) == [-5, 0, 0, 0, 5] and Ya[len(X) + 30][0] == -1.0 and Ya[len(X) + 30][1] == -0.7
    B.ORTE.clear()


def test_strassenbreite():
    """Die gewaehlte Breite landet in der Strecke, und danach gilt wieder normal."""
    import malen
    import scan
    kreis = [(500 + 330 * math.cos(t / 40 * math.pi), 350 + 220 * math.sin(t / 40 * math.pi)) for t in range(80)]
    flaeche = {}
    with tempfile.TemporaryDirectory() as ordner:
        for name in scan.BREITEN:
            scan.waehle_breite(name)
            flaeche[name] = Strecke(malen.strecke_aus_punkten(kreis, os.path.join(ordner, name))).maske.sum()
    scan.waehle_breite("normal")
    assert flaeche["schmal"] * 1.15 < flaeche["normal"] < flaeche["breit"] / 1.25
    assert scan.STRASSENBREITE == 40


def test_duell():
    """Duell: Beide lernen, die Wertung stimmt, und jeder Vergleich laesst sich abschalten."""
    import duell
    s = Strecke("track1")
    netz, stand = duell.lerne_neat(s, versuche=2, samen=1)
    assert stand["fahrten"] == 100 and len(stand["beste"]) == 2 and stand["crashs"] > 0 and len(netz([1.0] * 5)) == 2
    a, b = Auto(s), Auto(s)
    a.runde_fertig, a.frames, b.frames = True, 900, 100
    assert duell.sieger(a, b) == "NEAT" and duell.sieger(b, a) == "Netz"
    b.runde_fertig = True
    assert duell.sieger(a, b) == "Netz"
    erg = {"stand": stand, "daten": {"bilder": 60, "fahrten": 1, "crashs": 0, "anzahl": 60}, "rennen": (a, b), "neue_strecke": (b, a)}
    spalten, zeilen, saetze = duell.tabelle(erg)
    assert len(spalten) == 2 and len(zeilen) == 5 and len(saetze) == 2 and duell.aktiv()
    # Pause bei gleicher Fahrzeit: einmal, mit dem Stand von genau diesem Moment, und das Training laeuft danach gleich weiter
    pausen = []
    _, stand2 = duell.lerne_neat(s, versuche=2, samen=1, pause_nach=600, pause=lambda n, st: pausen.append((n, st)))
    assert len(pausen) == 1 and 600 <= pausen[0][1]["bilder"] < 650 and len(pausen[0][0]([1.0] * 5)) == 2
    assert stand2["beste"] == stand["beste"] and stand2["bilder"] == stand["bilder"]
    erg.update(gleich_stand=pausen[0][1], gleich_viel=(b, a))
    spalten, zeilen, saetze = duell.tabelle(erg)
    assert len(spalten) == 3 and all(len(w) == 3 for _, w in zeilen) and len(saetze) == 3
    del erg["gleich_stand"], erg["gleich_viel"]
    merken = dict(duell.VERGLEICHE)
    duell.VERGLEICHE.update(aufwand=False)
    del erg["rennen"]
    assert len(duell.tabelle(erg)[1]) == 1
    duell.VERGLEICHE.update(gleich_viel=False, rennen=False, neue_strecke=False)
    assert not duell.aktiv()
    duell.VERGLEICHE.update(merken)


if __name__ == "__main__":
    tests = [t for n, t in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(len(tests), "Tests bestanden")


def test_fahrzeit_wahl():
    """Station 2 und Duell: Zahl = Minuten auf der Uhr, 0 = 30 s, Enter = 2 Minuten; danach kann man neu vorfahren."""
    code = """
import pygame, train, beispiele, stationen
def druecke(taste):
    pygame.event.clear()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=taste))
for station in (2, 4):
    for taste, wert in ((pygame.K_0, 30), (pygame.K_5, 300), (pygame.K_RETURN, 120), (pygame.K_BACKSPACE, "intro")):
        druecke(taste)
        assert stationen.fahrzeit_wahl(station) == wert, (station, taste)
druecke(pygame.K_v)
assert stationen.lektion(2) == "beispiele"
beispiele.neue_tasten = lambda: [pygame.K_v]
train.sprung = True
assert beispiele.ki_faehrt(beispiele.Netz(1), 10)[0] == "vorfahren"
beispiele.neue_tasten = lambda: [pygame.K_3]
assert beispiele.ki_faehrt(beispiele.Netz(1), 10)[0] == "ueben" and beispiele.WUNSCH[0] is not None
"""
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    ordner = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code], cwd=ordner, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]


def test_kurven():
    """Kurven sind in Fahrtrichtung nummeriert, und die getippte Zahl waehlt genau diese Kurve."""
    import kurven
    import pygame
    for name, anzahl in (("track2", 7), ("teststrecken/t2_normal", 4)):
        k = kurven.finde(Strecke(name))
        assert [x["nr"] for x in k] == list(range(1, anzahl + 1))
        assert [x["erster"] for x in k] == sorted(x["erster"] for x in k)
        assert all(0 <= x["start"] <= x["erster"] for x in k)
    assert kurven.gedrueckt([pygame.K_3], k)["nr"] == 3
    assert kurven.gedrueckt([pygame.K_9, pygame.K_a], k) is None


def test_eltern_kind():
    """Station 1: Das gezeigte Kind ist neu, seine Eltern stammen aus dem Versuch davor, und die Aenderungen stimmen."""
    code = """
import neat, copy, eltern, train, experimente
from sim import Strecke, Auto
pop = neat.Population(experimente._neat_config(), seed=3)
s = Strecke("track2")
merk, gefunden = {}, []
def bewerte(genomes, config):
    autos = []
    for _, g in genomes:
        netz, a = neat.nn.FeedForwardNetwork.create(g, config), Auto(s)
        while a.lebt and a.frames < 600:
            a.schritt(*netz.activate(a.messe_sensoren()))
        g.fitness = a.fitness(); autos.append(a)
    if merk:
        k = eltern.bestes_kind(genomes, autos, merk, pop.reproduction.ancestors)
        gefunden.append(k)
        kind, weit, a, b = k
        assert a[2] >= b[2] and kind.key not in merk
        assert not eltern.aenderungen(a[0], a[0])
    merk.clear(); merk.update(eltern.merke(genomes, autos))
pop.run(bewerte, 4)
assert len(gefunden) == 3 and all(gefunden)
"""
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    ordner = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code], cwd=ordner, env=env, capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr[-2000:]


def test_ueben_haelt_die_gewaehlte_kurve():
    """Kommt die KI nicht bis zur getippten Stelle, beginnt das Ueben dort und nicht an ihrer Crashstelle."""
    import beispiele, train

    class Geradeaus:
        def aktiviere(self, _):
            return 0.0, 1.0

    nr = len(train.strecke.checkpoints) - 3
    assert beispiele.uebernahmen(Geradeaus(), train.strecke, nr) == []
    starts = beispiele.schiefe_starts(train.strecke, nr)
    assert len(starts) == 4 and all(a.naechster_cp == nr for a in starts)


def test_nacht_neu():
    """Eigene Strecke bekommt fuer "Punkte fuers Fahren" eine runde Flaeche, acht Autos starten verschieden, langes
    Nichtstun fuehrt ins Menue."""
    code = """
import shutil, pygame, train, experimente as E, stationen as S
from sim import Strecke
for e in (".png", ".json"):
    shutil.copy("track2" + e, "test_eigen" + e)
E.EIGENE = "test_eigen"
s, runde = E._eigene_breit()
assert s.maske.sum() > Strecke("test_eigen").maske.sum() and 150 < runde < 400
autos = E._schwarm(Strecke("track2"), lambda ein: (0.0, 1.0), E.GOLD)
assert len(autos) == 8 and len({(round(a.auto.x), round(a.auto.y), a.auto.winkel) for a in autos}) > 4
S.LEERLAUF = 0
try:
    S._warte(lambda maus: pygame.time.wait(5), [])
except S.Leerlauf:
    print("ok")
"""
    umgebung = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=umgebung)
    finally:
        for datei in glob.glob("test_eigen*"):
            os.remove(datei)
    assert r.stdout.strip().endswith("ok"), r.stderr[-800:]


def test_fehler_fuehrt_ins_menue():
    """Ein unerwarteter Fehler beendet den Stand nicht; erst der dritte in einer Minute."""
    code = """
import start, stationen
n = [0]
def menue():
    n[0] += 1
    print("menue", n[0], flush=True)
    raise RuntimeError("Probe")
stationen.menue = menue
start.oeffne_kamera = lambda: None
start.main()
"""
    umgebung = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=umgebung)
    assert "menue 3" in r.stdout and "menue 4" not in r.stdout and r.returncode != 0, r.stderr[-800:]


def test_einstellungen_station_1():
    import einstellungen as E
    import sim
    E.zuruecksetzen()
    assert E.auto_werte() == {"winkel": sim.SENSOR_WINKEL, "reichweite": sim.SENSOR_REICHWEITE,
                              "lenkung": sim.MAX_LENKUNG, "tempo": sim.MAX_TEMPO, "teiler": 300}
    train.lade_strecke(["track2"])
    train.DATEI = os.path.join(tempfile.mkdtemp(), "netz.pkl")
    pfad = os.path.join(train.ordner, "config-neat.txt")
    try:
        for ende in (0, -1):   # alle Regler ganz unten, dann ganz oben
            for _, schluessel, stufen, *_ in E.REGLER:
                E.aktuell[schluessel] = stufen[ende]
            train.auto_werte = E.auto_werte()
            config = E.anwenden(neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                            neat.DefaultStagnation, pfad))
            population = neat.Population(config, seed=1)
            assert len(population.population) == E.aktuell["autos"]
            population.run(train.bewerte, 2)
            augen = len(train.Auto(train.strecke, train.auto_werte).messe_sensoren())
            assert augen == len(config.genome_config.input_keys) == len(train.augen_namen(augen))
            train.lade_strecke(["track2"])
        assert not os.path.exists(train.DATEI)   # oben: anderes Auto, Netz nicht speichern
        E.verstelle("augen", 1)
        assert E.aktuell["augen"] == 7 and not E.ist_standard()   # am Rand bleibt es stehen
        assert len(train.Auto(train.strecke).sensoren) == 5       # ohne Werte immer das normale Auto
    finally:
        E.zuruecksetzen()
        train.auto_werte = None
