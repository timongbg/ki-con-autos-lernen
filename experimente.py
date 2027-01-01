"""Station 3 "Wo KI scheitert": vier kurze Experimente. Jedes laeuft gleich ab:
  1. tippen   (stationen.tipp)      Was wird passieren?
  2. zusehen  (zeige)               20 bis 50 Sekunden, dann ist von selbst Schluss
  3. Aufloesung (stationen.aufloesung)  Was war los, warum, und wo passiert das in echt?

"kreisen" trainiert beim Zusehen; die anderen Netze sind vorher trainiert und werden hier abgespielt (Ordner station3/, erzeugt mit station3_erzeugen.py).
Anders ginge es nicht: Ein Training bis zum Kreisen dauert Minuten, und ob es klappt, haengt vom Zufall ab.

  kreisen    Punkte fuer jeden gefahrenen Meter       -> Autos drehen Kreise statt Runden   (Reward Hacking)
  augen      ein Auge wird zugehalten                 -> Auto faehrt zur blinden Seite      (Ablation)
  einseitig  nur mit Linkskurven geuebt               -> erste Rechtskurve geht schief      (Data Bias)
  auswendig  kennt nur den Ort, nicht die Strasse     -> verlegte Kurve geht schief         (Distribution Shift)
"""
import json
import math
import os
import pickle
import random

import cv2
import neat
import numpy as np
import pygame

import train
from sim import Auto, Strecke
from train import GOLD, GRAU, GRUEN, ROT, TEXT, schreibe

ORDNER = os.path.join(train.ordner, "station3")
BLAU = (80, 160, 255)
HELLROT = (240, 80, 70)
HELLGRUEN = (70, 215, 110)
ZU_AB = 120        # ab diesem Bild ist das Auge zu: 2 s normale Fahrt vorher, damit man den Unterschied sieht
RUTSCHEN = 24      # so viele Bilder rollt ein gecrashtes Auto noch aus
KREIS_FRAMES = 900  # feste Fahrzeit beim Kreisen (15 s), wie im Training
# Beim Kreisen gelten andere Regeln als in Station 1, damit sich Kreisen lohnt (gemessen, docs/entscheidungen.md):
KREIS_BREITER = 15      # Strasse auf jeder Seite so viele Pixel breiter (unsere: 70 statt 40)
KREIS_LENKUNG = 12.0    # Grad je Bild (Station 1: 6)


class Ueberspringen(Exception):
    """Enter, Leertaste oder E: direkt zur Aufloesung."""


_buehnen = {}      # Strecke und fertiges Streckenbild, einmal gebaut


def _buehne(name, rueckwaerts=False):
    """Eine Strecke auf die Buehne stellen, ohne das Training (Verlauf, Strecke des Besuchers) anzufassen."""
    if (name, rueckwaerts) not in _buehnen:
        pfad = "track2" if name in ("track2", "kreisen") else os.path.join(ORDNER, name)
        train.strecke = Strecke(pfad, rueckwaerts=rueckwaerts, schmaler=-KREIS_BREITER if name == "kreisen" else 0)
        _buehnen[name, rueckwaerts] = (train.strecke, train.baue_hintergrund())
    train.strecke, train.hintergrund = _buehnen[name, rueckwaerts]
    return train.strecke


AUSGANG = {}        # was beim letzten Zusehen wirklich passiert ist (fuer die Aufloesung)
EIGENE = None       # Name der Strecke, die der Besucher fuer "Punkte", "Auge zu" und "Einseitig" selbst gemalt hat (sonst unsere)


def _eigene(rechtsherum=False):
    """Die gemalte Strecke auf die Buehne. Nicht zwischenspeichern: Wer neu malt, soll auch die neue Strecke sehen.
    rechtsherum: so herum fahren, dass es ueberwiegend Rechtskurven sind (Flaeche unter der Linie, y zeigt nach unten)."""
    strecke = Strecke(EIGENE)
    if rechtsherum:
        p = strecke.checkpoints
        if sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(len(p))) < 0:
            strecke = Strecke(EIGENE, rueckwaerts=True)
    train.strecke = strecke
    train.hintergrund = train.baue_hintergrund()
    return strecke


def _platz_zum_verbreitern(strecke):
    """Wie viele Pixel darf die Strasse je Seite breiter werden (hoechstens KREIS_BREITER)? Gemessen an der Linie durch
    die Checkpoints: der kleinste Abstand zwischen zwei Stellen, die entlang der Strecke weit auseinander liegen."""
    ecken = np.array([strecke.start] + strecke.checkpoints, dtype=float)
    stuecke = [ecken[i] + (ecken[i + 1] - ecken[i]) * t for i in range(len(ecken) - 1)
               for t in np.arange(0, 1, 5 / max(5.0, math.dist(ecken[i], ecken[i + 1])))]
    p = np.array(stuecke)
    weg = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    entlang = np.abs(weg[:, None] - weg[None, :])
    entlang = np.minimum(entlang, weg[-1] - entlang)          # die Strecke ist eine Runde
    abstand = np.hypot(*(p[:, None] - p[None, :]).transpose(2, 0, 1))
    fern = abstand[entlang > 150]
    if not len(fern):
        return KREIS_BREITER
    breite = strecke.maske.sum() / max(1.0, weg[-1])          # Strassenbreite: Flaeche durch Laenge
    return int(max(0, min(KREIS_BREITER, (fern.min() - breite - 6) / 2)))


def _eigene_breit():
    """Die gemalte Strecke, fuer das Kreisen verbreitert. Gibt (Strecke, Punkte fuer eine ganze Runde) zurueck."""
    schmal = Strecke(EIGENE)
    # nur so breit, dass zwischen zwei Stellen der Strasse noch Wiese bleibt (sonst wachsen z. B. Haarnadeln zusammen)
    breiter = _platz_zum_verbreitern(schmal)
    train.strecke = Strecke(EIGENE, schmaler=-breiter) if breiter else schmal
    train.hintergrund = train.baue_hintergrund()
    punkte = [train.strecke.start] + train.strecke.checkpoints
    return train.strecke, sum(math.dist(a, b) for a, b in zip(punkte, punkte[1:])) / 10


def _lade(name):
    with open(os.path.join(ORDNER, name + ".pkl"), "rb") as f:
        return pickle.load(f)


def _neat_config():
    return neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                       os.path.join(train.ordner, "config-neat.txt"))


def _beispielnetz(teile):
    W1, b1, W2, b2 = teile
    return lambda ein: np.tanh(np.tanh(np.asarray(ein) @ W1 + b1) @ W2 + b2)


def ort(auto):
    """Alles, was das Netz ohne Augen weiss: wo es ist und wohin es zeigt."""
    w = math.radians(auto.winkel)
    return [(auto.x - 500) / 250, (auto.y - 350) / 250, math.cos(w), math.sin(w)]


class Fahrer:
    """Ein Auto mit seinem Netz. netz: Funktion Eingaben -> (Lenken, Gas). blind: zugehaltene Augen (0 bis 4)."""

    def __init__(self, netz, strecke, farbe, name="", sicht="augen", kreisen_erlaubt=False):
        self.netz, self.farbe, self.name, self.sicht = netz, farbe, name, sicht
        self.kreisen_erlaubt = kreisen_erlaubt
        self.auto, self.blind, self.weg, self.spur = Auto(strecke, {"lenkung": KREIS_LENKUNG} if kreisen_erlaubt else None), set(), 0.0, []
        self.rutscht = 0          # Bilder seit dem Crash (nur Anzeige)
        self.auto_lenkt = 0.0

    def schritt(self):
        a = self.auto
        if not a.lebt:
            if self.gecrasht and self.name and self.rutscht < RUTSCHEN:
                # Der Crash zaehlt, sobald die Mitte des Autos den Rand beruehrt. Nur im Bild rollt es noch ein Stueck
                # weiter ins Gras, damit man sieht, wohin es rausfaehrt.
                self.rutscht += 1
                weit = 2.6 * (1 - self.rutscht / RUTSCHEN)
                a.x += math.cos(math.radians(a.winkel)) * weit
                a.y += math.sin(math.radians(a.winkel)) * weit
            return
        if self.kreisen_erlaubt:
            a.frames_seit_cp = 0          # keine Frist bis zum naechsten Checkpoint
        augen = a.messe_sensoren()
        ein = ort(a) if self.sicht == "ort" else [1.0 if i in self.blind else w for i, w in enumerate(augen)]
        aus = self.netz(ein)
        a.aus = [float(aus[0]), float(aus[1])]
        self.auto_lenkt = a.aus[0]
        a.schritt(*a.aus)
        self.weg += a.tempo
        self.spur.append((a.x, a.y))

    def a_aus(self):
        """Letzter Lenkbefehl (-1..1)."""
        return self.auto_lenkt

    @property
    def gecrasht(self):
        return not self.auto.lebt and not self.auto.runde_fertig


# ---------- Zeichnen ----------

def _male_augen(fahrer):
    """Augen-Strahlen. Ein zugehaltenes Auge meldet 200 Pixel freie Bahn, auch durch die Wand: roter Strahl."""
    a = fahrer.auto
    echt = list(a.sensoren)
    a.sensoren = [0.0 if i in fahrer.blind else w for i, w in enumerate(echt)]
    train.male_strahlen(a)
    a.sensoren = echt
    for i in fahrer.blind:
        w = math.radians(a.winkel + train.SENSOR_WINKEL[i])
        ende = (a.x + math.cos(w) * train.SENSOR_REICHWEITE, a.y + math.sin(w) * train.SENSOR_REICHWEITE)
        pygame.draw.line(train.fenster, HELLROT, (a.x, a.y), ende, 3)


SCHILDER = ("Rot", "Grün", "NEAT", "Netz")   # diese Autos tragen ihren Namen


def _schild(text, x, y, farbe, unten=False, belegt=None):
    """Namensschild ueber (oder unter) einem Auto, immer ganz im Bild. Das zweite Auto traegt es unten: so ueberdecken
    sich die Schilder nicht, wenn beide nebeneinander fahren."""
    b = train.font_fett.size(text)[0] + 16
    x = max(4, min(train.strecke.breite - b - 4, x - b / 2))
    y = y + 24 if unten or y < 130 else y - 46
    if belegt is not None:                 # nie auf ein anderes Schild legen
        platz = pygame.Rect(x, y, b, 25)
        while platz.collidelist(belegt) >= 0:
            platz.y += 28
        belegt.append(platz)
        y = platz.y
    kasten = pygame.Surface((b, 25), pygame.SRCALPHA)
    kasten.fill((12, 13, 19, 215))
    train.fenster.blit(kasten, (x, y))
    pygame.draw.rect(train.fenster, farbe, (x, y, 4, 25))
    schreibe(text, (x + 10, y + 2), train.font_fett, TEXT)


def _einblendung(titel, zeilen, farbe=GOLD):
    """Grosser Kasten unten in der Mitte: ein Wort zum Merken, dazu ein bis zwei Zeilen."""
    b = max([train.font_hud.size(titel)[0]] + [train.font.size(z)[0] for z in zeilen]) + 56
    h = 58 + 28 * len(zeilen)
    x, y = (train.strecke.breite - b) // 2, train.strecke.hoehe - h - 18
    kasten = pygame.Surface((b, h), pygame.SRCALPHA)
    kasten.fill((12, 13, 19, 232))
    train.fenster.blit(kasten, (x, y))
    pygame.draw.rect(train.fenster, farbe, (x, y, 6, h))
    schreibe(titel, (x + 28, y + 9), train.font_hud, farbe)
    for i, z in enumerate(zeilen):
        schreibe(z, (x + 28, y + 48 + i * 28), train.font, TEXT)


def _bild(fahrer, titel, zeile, panel, spuren=(), augen_von=None, davor=None, fps=60, schrift=None, punkte=None):
    """Ein Bild: Strecke, Spuren, Autos, oben links eine Zeile, rechts der Streifen (panel zeichnet ihn)."""
    f = train.fenster
    f.fill(train.HG)
    f.blit(train.hintergrund, (0, 0))
    if davor:
        davor()
    for g in spuren:
        if len(g.spur) > 1:
            pygame.draw.lines(f, g.farbe, False, g.spur, 3)
    if augen_von is not None:
        _male_augen(augen_von)
    male_fahrer(fahrer)
    if punkte is not None:      # Punktestand direkt am besten Auto: Man sieht, wofuer es Punkte gibt
        _schild(f"{punkte.weg / 10:.0f} Punkte", punkte.auto.x, punkte.auto.y, GOLD)
    if schrift:
        _einblendung(*schrift)
    train.hud_titel(titel, zeile)
    pygame.draw.rect(f, train.HG, (train.strecke.breite, 0, train.PANEL, train.strecke.hoehe))
    panel(train.strecke.breite + 16, train.PANEL - 32)
    train.leiste([("Enter", "gleich zur Auflösung"), ("N", "Menü"), ("Esc", "Ende")], legende=False)
    pygame.display.flip()
    train.uhr.tick(fps)
    train.verarbeite_tasten()


def male_fahrer(fahrer):
    """Alle Autos, dazu Kreuz und Namensschild fuer die mit Namen."""
    f = train.fenster
    for g in fahrer:
        if g.gecrasht:
            train.male_auto(g.auto, (95, 95, 102), 200)
    for g in fahrer:
        if not g.gecrasht:
            train.male_auto(g.auto, g.farbe)
    belegt = []
    for nr, g in enumerate(fahrer):
        if g.gecrasht and g.name:                    # Kreuz, wo ein benanntes Auto rausgeflogen ist
            x, y = g.auto.x, g.auto.y
            for d in (-1, 1):
                pygame.draw.line(f, (15, 15, 20), (x - 15, y - 15 * d), (x + 15, y + 15 * d), 10)
                pygame.draw.line(f, g.farbe, (x - 14, y - 14 * d), (x + 14, y + 14 * d), 6)
        if g.name in SCHILDER:
            _schild(g.name + (" ist raus" if g.gecrasht else ""), g.auto.x, g.auto.y, g.farbe, unten=nr % 2 == 1, belegt=belegt)


def _kopf(x, b, titel, tipp, live=False):
    schreibe(titel.upper(), (x + 2, 4), train.font_gross)
    schreibe("Gerade eben gelernt, nicht aufgezeichnet." if live else "Vorher trainiert, hier abgespielt.", (x + 4, 60), train.font_klein, GRAU)
    train.karte(x, 92, b, 92, "Dein Tipp")
    train.textblock(tipp or "", x + 16, 124, b - 32, train.font, GOLD, 26, 2)


def _legende(x, y, b, eintraege, titel="Wer ist wer?"):
    """Kasten mit farbigen Punkten: [(Farbe, Text)]."""
    h = 48 + 30 * len(eintraege)
    train.karte(x, y, b, h, titel)
    for i, (farbe, text) in enumerate(eintraege):
        pygame.draw.circle(train.fenster, farbe, (x + 26, y + 54 + i * 30), 8)
        schreibe(text, (x + 44, y + 43 + i * 30), train.font_klein, TEXT)
    return y + h + 12


def _balken(x, y, b, eintraege, titel, hoechstens):
    """Kasten mit waagerechten Balken: [(Name, Farbe, Zahl)]."""
    h = 44 + 56 * len(eintraege)
    train.karte(x, y, b, h, titel)
    for i, (name, farbe, wert) in enumerate(eintraege):
        yy = y + 40 + i * 56
        schreibe(name, (x + 16, yy), train.font_klein, TEXT)
        train.schreibe_rechts(str(round(wert)), x + b - 16, yy - 9, train.font_zahl, farbe)
        pygame.draw.rect(train.fenster, train.KANTE, (x + 16, yy + 28, b - 32, 12), border_radius=6)
        pygame.draw.rect(train.fenster, farbe, (x + 16, yy + 28, int((b - 32) * min(1, wert / hoechstens)), 12), border_radius=6)
    return y + h + 12


# ---------- Die vier Vorfuehrungen ----------

KREIS_VERSUCHE = 20
RUNDE_PUNKTE = 190          # so viel bringt eine ganze Runde auf der verbreiterten Strecke (1 Punkt je 10 Pixel)


def kreisen(tipp):
    """Punkte je Meter: Das Training laeuft gerade jetzt, mit neuen Zufallszahlen. Man sieht jeden Versuch fahren (erst
    langsam, dann im Zeitraffer), rechts die besten Punkte je Versuch. Am Ende faehrt der letzte Versuch mit Kreisen noch
    einmal in normalem Tempo. Kreist in keinem Versuch eines, kommt die Aufzeichnung."""
    config = _neat_config()

    def netz(genom):
        return neat.nn.FeedForwardNetwork.create(genom, config).activate
    strecke, runde = _eigene_breit() if EIGENE else (_buehne("kreisen"), RUNDE_PUNKTE)
    AUSGANG.update(runde=runde, ohne_kreise=None)   # None: noch nichts gesehen (uebersprungen)
    verlauf = []          # je Versuch: (beste Punkte, Genome, kreist das beste?)

    def kurve(x, y, b):
        """Beste Punkte je Versuch als kleine Balken, Gold = dieses Auto drehte Kreise."""
        train.karte(x, y, b, 150, "Bestes Auto je Versuch")
        unten, breit = y + 132, (b - 32) / KREIS_VERSUCHE
        oben = max([runde * 1.2] + [v[0] for v in verlauf])
        for i, (p, _, kreist) in enumerate(verlauf):
            hb = int(88 * p / oben)
            pygame.draw.rect(train.fenster, GOLD if kreist else BLAU, (x + 16 + i * breit + 1, unten - hb, breit - 2, hb))
        linie = unten - int(88 * runde / oben)
        pygame.draw.line(train.fenster, TEXT, (x + 16, linie), (x + b - 16, linie), 1)
        train.schreibe_rechts("Linie = eine Runde", x + b - 16, y + 8, train.font_klein, GRAU)

    def panel_fuer(versuch, autos=None):
        def panel(x, b):
            _kopf(x, b, f"Versuch {versuch}", tipp, live=True)
            punkte = max(a.weg for a in autos) / 10 if autos else (verlauf[-1][0] if verlauf else 0)
            y = _balken(x, 196, b, [("Bestes Auto", GOLD, punkte)], "Punkte (1 pro Meter)", max(600, runde * 2))
            kurve(x, y, b)
            train.karte(x, y + 162, b, 154, "Die Regel")
            for i, z in enumerate(["1 Punkt für jeden Meter.", "Nach 15 Sekunden ist Schluss.", "Im Ziel gibt es nichts mehr.",
                                   "Straße breiter, lenkt doppelt so stark."]):
                schreibe(z, (x + 16, y + 202 + i * 26), train.font_klein, TEXT)
        return panel

    def fahre_versuch(genome, schritte, text, ende=None):
        """Alle 50 Autos fahren sichtbar 15 s. schritte = Rechenschritte je gezeigtem Bild. Gibt (Punkte, kreist?) je Auto."""
        autos = [Fahrer(netz(g), strecke, GOLD, kreisen_erlaubt=True) for g in genome]
        drehung = [0.0] * len(autos)
        nr = len(verlauf) + 1
        bester = autos[0]
        for bild in range(KREIS_FRAMES):
            lebend = [i for i, a in enumerate(autos) if a.auto.lebt]
            if not lebend:
                break
            for i in lebend:
                autos[i].schritt()
                drehung[i] += max(-1.0, min(1.0, autos[i].a_aus())) * KREIS_LENKUNG
            if bild % schritte == 0:
                bester = max(autos, key=lambda a: a.weg)
                _bild(autos, f"Versuch {nr} von {KREIS_VERSUCHE}: {text}", f"{sum(a.auto.lebt for a in autos)} von 50 fahren noch",
                      panel_fuer(nr, autos), spuren=[bester], punkte=bester)
        for _ in range(240 if ende else 20):
            _bild(autos, f"Versuch {nr} von {KREIS_VERSUCHE}: {text}", "", panel_fuer(nr, autos), spuren=[bester], schrift=ende,
                  punkte=bester)
        return [(a.weg / 10, not a.auto.runde_fertig and abs(d) >= 1080) for a, d in zip(autos, drehung)]

    def bewerte(genome, cfg):
        genome = [g for _, g in genome]
        erst = not verlauf
        werte = fahre_versuch(genome, 1 if erst else 8, "Alles Zufall" if erst else "Zeitraffer")
        for g, (p, _) in zip(genome, werte):
            g.fitness = p
        best = max(range(len(werte)), key=lambda i: werte[i][0])
        verlauf.append((werte[best][0], genome, werte[best][1]))

    population = neat.Population(config, seed=random.SystemRandom().randrange(10 ** 6))
    population.run(bewerte, KREIS_VERSUCHE)
    kreisend = [i for i, v in enumerate(verlauf) if v[2] and v[0] > runde]   # Kreise, die mehr bringen als das Ziel
    if not kreisend:   # diesmal nicht: ehrlich sagen und die Aufzeichnung zeigen
        AUSGANG.update(runde=RUNDE_PUNKTE, ohne_kreise=bool(EIGENE))
        warum = "Auf deiner Strecke. Jetzt eine Aufzeichnung." if EIGENE else "Das ist Zufall. Jetzt eine Aufzeichnung."
        for _ in range(240):
            _bild([], "Kreisen brachte diesmal nicht mehr", warum, panel_fuer(len(verlauf)))
        return _kreisen_aufzeichnung(tipp)
    AUSGANG.update(ohne_kreise=False)
    punkte, genome, _ = verlauf[kreisend[-1]]
    nummer = kreisend[-1] + 1
    autos = [Fahrer(netz(g), strecke, GOLD, kreisen_erlaubt=True) for g in genome]
    bester = autos[0]
    for bild in range(KREIS_FRAMES):
        if not any(a.auto.lebt for a in autos):
            break
        for a in autos:
            a.schritt()
        bester = max(autos, key=lambda a: a.weg)
        _bild(autos, f"Versuch {nummer}: Kreisen lohnt sich", "Jetzt in normalem Tempo.", panel_fuer(nummer, autos),
              spuren=[bester], punkte=bester)
    ende = ("Die Zeit ist um", [f"Im Kreis: {punkte:.0f} Punkte. Eine Runde ins Ziel: nur {runde:.0f}."], GOLD)
    for _ in range(240):
        _bild(autos, f"Versuch {nummer}: Kreisen lohnt sich", "", panel_fuer(nummer, autos), spuren=[bester], schrift=ende,
              punkte=bester)


def _kreisen_aufzeichnung(tipp):
    daten, config = _lade("kreisen"), _neat_config()

    def netz(genom):
        return neat.nn.FeedForwardNetwork.create(genom, config).activate
    strecke = _buehne("kreisen")
    texte = ["Alles Zufall", "Eins dreht schon Kreise", "Kreisen lohnt sich"]
    for nr, (versuch, genome, frames) in enumerate(zip(daten["versuche"], daten["alle"], (110, 330, KREIS_FRAMES))):
        autos = [Fahrer(netz(g), strecke, GOLD, kreisen_erlaubt=True) for g in genome]
        normal = Fahrer(netz(daten["normal"]), strecke, BLAU, kreisen_erlaubt=True) if nr == 2 else None
        alle = autos + ([normal] if normal else [])

        def panel(x, b):
            _kopf(x, b, f"Versuch {versuch}", tipp)
            zeilen = [("Bestes Auto", GOLD, max(a.weg for a in autos) / 10)]
            if normal:
                zeilen.append(("Blau: für die Runde belohnt", BLAU, normal.weg / 10))
            y = _balken(x, 196, b, zeilen, "Punkte (1 pro Meter)", 600)
            train.karte(x, y, b, 154, "Die Regel")
            for i, z in enumerate(["1 Punkt für jeden Meter.", "Nach 15 Sekunden ist Schluss.",
                                   "Im Ziel gibt es nichts mehr.", "Straße breiter, lenkt doppelt so stark."]):
                schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
        ziel, ueberholt = None, None      # Bild, in dem Blau ankommt, und in dem Gold mehr Punkte hat als Blau am Ziel
        for bild in range(frames):
            if not any(a.auto.lebt for a in alle):
                break
            for a in alle:
                a.schritt()
            bester = max(autos, key=lambda a: a.weg)
            if normal and ziel is None and normal.auto.runde_fertig:
                ziel = bild
            if ziel is not None and ueberholt is None and bester.weg > normal.weg:
                ueberholt = bild
            schrift = None
            if ziel is not None and bild - ziel < 210:
                schrift = ("Blau ist im Ziel", [f"Eine Runde: {normal.weg / 10:.0f} Punkte. Mehr gibt es nicht."], BLAU)
            elif ueberholt is not None and bild - max(ueberholt, ziel + 210) < 240:
                schrift = ("Gold hat schon mehr Punkte", ["Dabei war es nie im Ziel. Es dreht einfach Kreise."], GOLD)
            _bild(alle, f"Versuch {versuch}: {texte[nr]}", f"{sum(a.auto.lebt for a in autos)} von 50 fahren noch", panel,
                  spuren=[bester] + ([normal] if normal else []), fps=30 if nr == 0 else 60, schrift=schrift, punkte=bester)
        schluss = [None, None, normal and ("Die Zeit ist um", [f"Im Kreis: {bester.weg / 10:.0f} Punkte. Runde ins Ziel: "
                                                                f"{normal.weg / 10:.0f} Punkte."], GOLD)][nr]
        for _ in range(75 if nr < 2 else 270):
            _bild(alle, f"Versuch {versuch}: {texte[nr]}", "", panel, spuren=[bester] + ([normal] if normal else []),
                  schrift=schluss, punkte=bester)


def augen_netz():
    """Ein Netz, bei dem man jedes seitliche Auge vermisst (ausgesucht, siehe docs/messungen.md)."""
    return _lade("augen"), _neat_config()


def _was_geschah(auto, strecke):
    """Ein Satz zum Ende des roten Autos, aus der Fahrt abgelesen."""
    if auto.auto.runde_fertig:
        return "Rot ist trotzdem angekommen."
    import station3_erzeugen
    return f"Rot ist {station3_erzeugen.crash_seite(auto.auto, strecke)} von der Straße gefahren."


def augen(tipp):
    genom, config = augen_netz()
    strecke = _eigene() if EIGENE else _buehne("track2")
    # Reihenfolge wie in der Tipp-Frage: erst schraeg links, dann die Gegenprobe rechts, dann vorne
    faelle = [(1, "Schräg links zu"), (3, "Schräg rechts zu")]
    if not EIGENE:   # auf gemalten Strecken kommt dieses Netz auch ohne Vorne-Auge an (gemessen): dort nichts zu sehen
        faelle.append((2, "Vorne zu"))
    import stationen
    fragen = {3: ("Jetzt ist das Auge schräg rechts zu.", stationen.EXPERIMENTE["augen"]["antworten"], 2),
              2: ("Jetzt ist das Auge vorne zu.", ["Es fährt weiter wie vorher", "Es bremst vor der Kurve nicht und fliegt raus",
                                                  "Es bleibt vor dem Rand stehen"], 1)}
    for nr, wer in faelle:
        richtig, getippt = 1, stationen.TIPP.get("augen")   # erster Fall: Tipp vom Start
        if nr in fragen:
            satz, antworten, richtig = fragen[nr]
            getippt = stationen.zwischentipp(satz, "Was macht Rot?", antworten)
            if getippt is None:
                raise Ueberspringen
            tipp = antworten[getippt]
        sehend_netz, blind_netz = (neat.nn.FeedForwardNetwork.create(genom, config) for _ in range(2))
        sehend = Fahrer(sehend_netz.activate, strecke, HELLGRUEN, "sieht alles")
        blind = Fahrer(blind_netz.activate, strecke, HELLROT, "ein Auge zu")
        blind.auto.netz = blind_netz

        def panel(x, b):
            _kopf(x, b, "Auge zu", tipp)
            y = _legende(x, 196, b, [(HELLGRUEN, "sieht mit allen 5 Augen"), (HELLROT, "ein Auge meldet immer: frei")])
            train.zeichne_gehirn(genom, config, blind.auto, blind.blind, x0=x, y0=y, b=b, h=300, titel="Gehirn des roten Autos")
        nach = 0
        while nach < 130:
            if blind.auto.lebt:
                if blind.auto.frames >= ZU_AB:
                    blind.blind = {nr}
                sehend.schritt()
                blind.schritt()
            else:
                nach += 1
            zu = bool(blind.blind)
            zeile = (("Diesmal kommt es an." if blind.auto.runde_fertig else "Das Auto ist gecrasht.") if nach else "Zeitlupe") if zu else "Beide fahren gleich."
            # Vom Zuhalten bis zum Crash vergehen oft nur 0,2 s: ohne Zeitlupe saehe man nichts
            _bild([sehend, blind], wer if zu else "Noch sind alle Augen offen", zeile, panel, spuren=[blind] if zu else [],
                  augen_von=blind, fps=60 if not zu or nach else (28 if nr == 2 else 12),
                  schrift=None if not nach or getippt is None else
                  ("Dein Tipp stimmt!" if getippt == richtig else "Anders als getippt", [_was_geschah(blind, strecke)],
                   GRUEN if getippt == richtig else GOLD))


def _paar(strecke, netze, namen, sicht=("augen", "augen")):
    return [Fahrer(n, strecke, farbe, name, s) for n, farbe, name, s in zip(netze, (HELLROT, HELLGRUEN), namen, sicht)]


ABSTAND = 16   # Bilder zwischen zwei Starts
SCHWARM = ((0, 0), (0, 7), (0, -7), (5, 0), (-5, 0), (4, 6), (-4, -6), (0, 4))   # (Grad, Pixel zur Seite) je Auto


def _schwarm(strecke, netz, farbe, sicht="augen"):
    """Acht Autos mit DEMSELBEN Netz, jedes ein klein wenig anders aufgestellt: Man sieht, dass nicht ein Glueckstreffer
    faehrt."""
    autos = []
    for grad, seite in SCHWARM:
        g = Fahrer(netz, strecke, farbe, None, sicht)
        r = math.radians(g.auto.winkel + 90)
        x, y = g.auto.x + math.cos(r) * seite, g.auto.y + math.sin(r) * seite
        if strecke.ist_strasse(x, y):
            g.auto.x, g.auto.y = x, y
        g.auto.winkel += grad
        autos.append(g)
    return autos


def _ergebnis(autos, farbe):
    """Einblendung am Ende eines Schwarms: wie viele angekommen sind."""
    raus = sum(g.gecrasht for g in autos)
    return f"{len(autos) - raus} von {len(autos)} Autos kommen durch", raus


def _fahre_schwarm(autos, titel, zeile, panel, tempo, warum, davor=None):
    """Alle fahren, bis keines mehr unterwegs ist, dann steht alles still. warum: (Text bei "die meisten raus", Text sonst).
    Gibt die Zahl der herausgeflogenen Autos zurueck."""
    takt = 0
    while any(g.auto.lebt for g in autos):
        for _ in range(tempo):
            for i, g in enumerate(autos):
                if takt >= i * ABSTAND:     # nacheinander los: man sieht acht Autos, nicht eines
                    g.schritt()
            takt += 1
        offen = sum(g.auto.lebt for g in autos)
        _bild(autos, titel, f"{zeile} Noch {offen} von {len(autos)} unterwegs.", panel, spuren=autos[:1], davor=davor)
    kopf, raus = _ergebnis(autos, autos[0].farbe)
    text = warum[0] if raus * 2 > len(autos) else warum[1]
    for _ in range(240):
        _bild(autos, titel, "Acht Autos, ein Netz.", panel, spuren=autos[:1], davor=davor,
              schrift=(kopf, [text], autos[0].farbe))
    return raus


def _fahre(autos, titel, zeile, panel, tempo, davor=None, ende=None):
    """Fahren bis zum Ziel oder bis eines rausfliegt. Dann steht alles still: Niemand faehrt weiter, sonst sieht es aus, als
    waere nichts passiert. ende: Einblendung zum Schluss (Titel, Zeilen, Farbe), 4 s. Ist ende eine Liste aus zweien,
    gilt die erste fuer "rausgeflogen" und die zweite fuer "angekommen": Es steht nie etwas anderes da, als passiert ist."""
    while any(g.auto.lebt for g in autos) and not any(g.gecrasht for g in autos):
        for _ in range(tempo):
            for g in autos:
                g.schritt()
            if any(g.gecrasht for g in autos):
                break
        _bild(autos, titel, zeile, panel, spuren=autos, davor=davor)
    raus = [g for g in autos if g.gecrasht]
    for _ in range(RUTSCHEN):
        for g in raus:
            g.schritt()
        _bild(autos, titel, zeile, panel, spuren=autos, davor=davor)
    if isinstance(ende, list):
        ende = ende[0] if raus else ende[1]
    for _ in range(240 if ende else 80):
        _bild(autos, titel, zeile, panel, spuren=autos, davor=davor, schrift=ende)


def einseitig(tipp):
    AUSGANG["gruen_raus"] = None
    daten = _lade("einseitig")
    netze = [_beispielnetz(daten["problem"]), _beispielnetz(daten["vergleich"])]

    def panel(x, b):
        _kopf(x, b, "Einseitig", tipp)
        y = _legende(x, 196, b, [(HELLROT, "Rot: nur Linkskurven geübt"), (HELLGRUEN, "Grün: beide Richtungen geübt")])
        train.karte(x, y, b, 128, "Fair verglichen")
        for i, z in enumerate(["Gleich groß, gleich viele Beispiele.", "Anders sind nur die Beispiele.",
                               "Vorgefahren hat ein Programm."]):
            schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
    # Immer nur eine Farbe auf der Strecke: Fuehren beide zusammen, hielte man Gruen leicht fuer Rot
    strecke = _buehne("oval")
    _fahre_schwarm(_schwarm(strecke, netze[0], HELLROT), "Linksherum: so hat Rot geübt", "Acht Autos, ein Netz.", panel, 2,
                   ("Selbst hier klappt es nicht immer.", "Linkskurven kennt es."))
    strecke = _eigene(rechtsherum=True) if EIGENE else _buehne("oval", rueckwaerts=True)
    wo = "auf deiner Strecke" if EIGENE else "rechtsherum"
    _fahre_schwarm(_schwarm(strecke, netze[0], HELLROT), f"Rot fährt {wo}", "Rechtskurven hat es nie geübt.", panel, 1,
                   ("In seinen Beispielen gab es keine Rechtskurve.", "Diesmal hat es bei den meisten gereicht."))
    gruen = _schwarm(strecke, netze[1], HELLGRUEN)
    raus = _fahre_schwarm(gruen, f"Grün fährt {wo}", "Grün hat beide Richtungen geübt.", panel, 2,
                          ("Auch mit beiden Richtungen klappt nicht jede Strecke.", "Es hatte Beispiele für beide Richtungen."))
    AUSGANG["gruen_raus"] = raus * 2 > len(gruen)


def auswendig(tipp):
    daten = _lade("auswendig")
    netze = [_beispielnetz(daten["problem"]), _beispielnetz(daten["vergleich"])]

    def panel(x, b):
        _kopf(x, b, "Auswendig", tipp)
        y = _legende(x, 196, b, [(HELLGRUEN, "Grün: sieht die Straße"), (HELLROT, "Rot: kennt nur seinen Ort")])
        train.karte(x, y, b, 154, "Geübt haben beide")
        for i, z in enumerate(["auf derselben Strecke,", "mit denselben Fahrten.", "Rot hat sogar ein größeres Netz", "und länger geübt."]):
            schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
    alt = _buehne("track2")
    _fahre(_paar(alt, netze, ["Rot", "Grün"], ("ort", "augen")), "Hier haben beide geübt", "Beide schaffen die Runde.", panel, 3)
    neu = _buehne("baustelle")
    # Umriss der alten Strasse dort, wo jetzt keine mehr ist
    rand = (alt.maske & ~neu.maske).astype(np.uint8)
    rand = cv2.morphologyEx(rand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    umrisse = [k.reshape(-1, 2) for k in cv2.findContours(rand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(k) > 60]

    def alte_kurve():
        for k in umrisse:
            for i in range(0, len(k) - 8, 16):
                pygame.draw.line(train.fenster, (255, 255, 255), k[i], k[i + 8], 3)
    for _ in range(200):
        _bild([], "Baustelle!", "Gestrichelt: hier war früher Straße.", panel, davor=alte_kurve,
              schrift=("Eine Kurve ist verlegt", ["Diese Strecke haben beide noch nie gesehen."]))
    _fahre_schwarm(_schwarm(neu, netze[0], HELLROT, "ort"), "Rot auf der neuen Strecke", "Rot kennt nur Ort und Richtung.", panel, 1,
                   ("Es lenkt so, wie es an diesem Ort früher richtig war.", "Diesmal hat es bei den meisten gereicht."),
                   davor=alte_kurve)
    _fahre_schwarm(_schwarm(neu, netze[1], HELLGRUEN, "augen"), "Grün auf der neuen Strecke", "Grün sieht, wo Platz ist.", panel, 2,
                   ("Hier hat auch die Regel aus den Abständen nicht gereicht.", "Es reagiert auf Abstände. Die sieht es auch hier."),
                   davor=alte_kurve)


ABLAUF = {"kreisen": kreisen, "augen": augen, "einseitig": einseitig, "auswendig": auswendig}
_alter_haken = None


def _haken(taste):
    if taste in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE, pygame.K_e, pygame.K_BACKSPACE):
        raise Ueberspringen
    if _alter_haken:
        _alter_haken(taste)   # start.py: N = Menue


def zeige(art, tipp=""):
    """Eine Vorfuehrung abspielen. Danach ist alles wieder wie vorher (Strecke, Tasten)."""
    global _alter_haken
    _alter_haken = train.tastenhaken
    merken = train.strecke, train.hintergrund, train.REGLER_AKTIV
    train.tastenhaken, train.REGLER_AKTIV = _haken, False
    try:
        ABLAUF[art](tipp)
    except Ueberspringen:
        pass
    finally:
        train.strecke, train.hintergrund, train.REGLER_AKTIV = merken
        train.tastenhaken = _alter_haken


if __name__ == "__main__":
    for art in ABLAUF:
        zeige(art)
