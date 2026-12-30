"""Station 3 "Wo KI scheitert": vier kurze Experimente. Jedes laeuft gleich ab:
  1. tippen   (stationen.tipp)      Was wird passieren?
  2. zusehen  (zeige)               15 bis 30 Sekunden, dann ist von selbst Schluss
  3. Aufloesung (stationen.aufloesung)  Was war los, warum, und wo passiert das in echt?

Alle Netze sind vorher trainiert und werden hier nur abgespielt (Ordner station3/, erzeugt mit station3_erzeugen.py).
Anders ginge es nicht: Ein Training bis zum Kreisen dauert Minuten, und ob es klappt, haengt vom Zufall ab.

  kreisen    Punkte fuer jeden gefahrenen Meter       -> Autos drehen Kreise statt Runden   (Reward Hacking)
  augen      ein Auge wird zugehalten                 -> Auto faehrt zur blinden Seite      (Ablation)
  einseitig  nur mit Linkskurven geuebt               -> erste Rechtskurve geht schief      (Data Bias)
  auswendig  kennt nur den Ort, nicht die Strasse     -> verlegte Kurve geht schief         (Distribution Shift)
"""
import math
import os
import pickle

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
KREIS_FRAMES = 900  # feste Fahrzeit beim Kreisen (15 s), wie im Training


class Ueberspringen(Exception):
    """Enter, Leertaste oder E: direkt zur Aufloesung."""


_buehnen = {}      # Strecke und fertiges Streckenbild, einmal gebaut


def _buehne(name, rueckwaerts=False):
    """Eine Strecke auf die Buehne stellen, ohne das Training (Verlauf, Strecke des Besuchers) anzufassen."""
    if (name, rueckwaerts) not in _buehnen:
        pfad = name if name == "track2" else os.path.join(ORDNER, name)
        train.strecke = Strecke(pfad, rueckwaerts=rueckwaerts)
        _buehnen[name, rueckwaerts] = (train.strecke, train.baue_hintergrund())
    train.strecke, train.hintergrund = _buehnen[name, rueckwaerts]
    return train.strecke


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
        self.auto, self.blind, self.weg, self.spur = Auto(strecke), set(), 0.0, []

    def schritt(self):
        a = self.auto
        if not a.lebt:
            return
        if self.kreisen_erlaubt:
            a.frames_seit_cp = 0          # keine Frist bis zum naechsten Checkpoint
        augen = a.messe_sensoren()
        ein = ort(a) if self.sicht == "ort" else [1.0 if i in self.blind else w for i, w in enumerate(augen)]
        aus = self.netz(ein)
        a.aus = [float(aus[0]), float(aus[1])]
        a.schritt(*a.aus)
        self.weg += a.tempo
        self.spur.append((a.x, a.y))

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


def _bild(fahrer, titel, zeile, panel, spuren=(), augen_von=None, davor=None, fps=60):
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
    for g in fahrer:
        if g.gecrasht:
            train.male_auto(g.auto, (95, 95, 102), 200)
    for g in fahrer:
        if not g.gecrasht:
            train.male_auto(g.auto, g.farbe)
    for g in fahrer:
        if g.gecrasht and g.name:                # Kreuz, wo ein benanntes Auto rausgeflogen ist
            x, y = g.auto.x, g.auto.y
            for d in (-1, 1):
                pygame.draw.line(f, (15, 15, 20), (x - 15, y - 15 * d), (x + 15, y + 15 * d), 10)
                pygame.draw.line(f, g.farbe, (x - 14, y - 14 * d), (x + 14, y + 14 * d), 6)
    train.hud_titel(titel, zeile)
    pygame.draw.rect(f, train.HG, (train.strecke.breite, 0, train.PANEL, train.strecke.hoehe))
    panel(train.strecke.breite + 16, train.PANEL - 32)
    train.leiste([("Enter", "gleich zur Auflösung"), ("N", "Menü"), ("Esc", "Ende")], legende=False)
    pygame.display.flip()
    train.uhr.tick(fps)
    train.verarbeite_tasten()


def _kopf(x, b, titel, tipp):
    schreibe(titel.upper(), (x + 2, 4), train.font_gross)
    schreibe("Vorher trainiert, hier abgespielt.", (x + 4, 60), train.font_klein, GRAU)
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
        train.schreibe_rechts(str(int(wert)), x + b - 16, yy - 9, train.font_zahl, farbe)
        pygame.draw.rect(train.fenster, train.KANTE, (x + 16, yy + 28, b - 32, 12), border_radius=6)
        pygame.draw.rect(train.fenster, farbe, (x + 16, yy + 28, int((b - 32) * min(1, wert / hoechstens)), 12), border_radius=6)
    return y + h + 12


# ---------- Die vier Vorfuehrungen ----------

def kreisen(tipp):
    daten, config = _lade("kreisen"), _neat_config()

    def netz(genom):
        return neat.nn.FeedForwardNetwork.create(genom, config).activate
    strecke = _buehne("parkplatz")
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
            train.karte(x, y, b, 128, "Die Regel")
            for i, z in enumerate(["1 Punkt für jeden Meter.", "Nach 15 Sekunden ist Schluss.",
                                   "Im Ziel gibt es nichts mehr."]):
                schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
        for bild in range(frames):
            if not any(a.auto.lebt for a in alle):
                break
            for a in alle:
                a.schritt()
            bester = max(autos, key=lambda a: a.weg)
            _bild(alle, f"Versuch {versuch}: {texte[nr]}", f"{sum(a.auto.lebt for a in autos)} von 50 fahren noch", panel,
                  spuren=[bester] + ([normal] if normal else []), fps=30 if nr == 0 else 60)
        for _ in range(60 if nr < 2 else 120):
            _bild(alle, f"Versuch {versuch}: {texte[nr]}", "", panel, spuren=[bester] + ([normal] if normal else []))


def augen_netz():
    """Ein Netz, bei dem man jedes seitliche Auge vermisst (ausgesucht, siehe docs/messungen.md)."""
    return _lade("augen"), _neat_config()


def augen(tipp):
    genom, config = augen_netz()
    strecke = _buehne("track2")
    # Reihenfolge wie in der Tipp-Frage: erst schraeg links, dann die Gegenprobe rechts, dann vorne
    for nr, wer in ((1, "Schräg links zu"), (3, "Schräg rechts zu"), (2, "Vorne zu")):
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
            zeile = ("Das Auto ist gecrasht." if nach else "Zeitlupe") if zu else "Beide fahren gleich."
            # Vom Zuhalten bis zum Crash vergehen oft nur 0,2 s: ohne Zeitlupe saehe man nichts
            _bild([sehend, blind], wer if zu else "Noch sind alle Augen offen", zeile, panel, spuren=[blind] if zu else [],
                  augen_von=blind, fps=60 if not zu or nach else (28 if nr == 2 else 12))


def _paar(strecke, netze, namen, sicht=("augen", "augen")):
    return [Fahrer(n, strecke, farbe, name, s) for n, farbe, name, s in zip(netze, (HELLROT, HELLGRUEN), namen, sicht)]


def _fahre_paar(paar, titel, zeile, panel, tempo, davor=None):
    """Fahren, bis alle fertig sind. Crasht jemand, bleibt das Bild 2 Sekunden stehen."""
    gesehen = False
    while any(g.auto.lebt for g in paar):
        for _ in range(tempo if gesehen or tempo < 3 else tempo):
            for g in paar:
                g.schritt()
            if not gesehen and any(g.gecrasht for g in paar):
                break
        _bild(paar, titel, zeile, panel, spuren=paar, davor=davor)
        if not gesehen and any(g.gecrasht for g in paar):
            gesehen, tempo = True, 4
            for _ in range(120):
                _bild(paar, titel, zeile, panel, spuren=paar, davor=davor)
    for _ in range(80):
        _bild(paar, titel, zeile, panel, spuren=paar, davor=davor)


def einseitig(tipp):
    daten = _lade("einseitig")
    netze = [_beispielnetz(daten["problem"]), _beispielnetz(daten["vergleich"])]

    def panel(x, b):
        _kopf(x, b, "Einseitig", tipp)
        y = _legende(x, 196, b, [(HELLROT, "hat nur Linkskurven geübt"), (HELLGRUEN, "hat beide Richtungen geübt")])
        train.karte(x, y, b, 128, "Fair verglichen")
        for i, z in enumerate(["Gleiches Netz, gleich viele Beispiele.", "Anders sind nur die Beispiele.",
                               "Vorgefahren hat ein Programm."]):
            schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
    strecke = _buehne("oval")
    _fahre_paar(_paar(strecke, netze[:1], ["Rot"]), "Linksherum: so hat Rot geübt", "Das klappt.", panel, 2)
    strecke = _buehne("oval", rueckwaerts=True)
    _fahre_paar(_paar(strecke, netze, ["Rot", "Grün"]), "Jetzt rechtsherum", "Rot sieht zum ersten Mal eine Rechtskurve.", panel, 1)


def auswendig(tipp):
    daten = _lade("auswendig")
    netze = [_beispielnetz(daten["problem"]), _beispielnetz(daten["vergleich"])]

    def panel(x, b):
        _kopf(x, b, "Auswendig", tipp)
        y = _legende(x, 196, b, [(HELLROT, "kennt nur seinen Ort"), (HELLGRUEN, "sieht die Straße (5 Augen)")])
        train.karte(x, y, b, 154, "Geübt haben beide")
        for i, z in enumerate(["auf derselben Strecke,", "mit denselben Fahrten.", "Rot hat sogar ein größeres Netz", "und länger geübt."]):
            schreibe(z, (x + 16, y + 40 + i * 26), train.font_klein, TEXT)
    alt = _buehne("track2")
    _fahre_paar(_paar(alt, netze, ["Rot", "Grün"], ("ort", "augen")), "Die bekannte Strecke", "Beide schaffen sie.", panel, 3)
    neu = _buehne("baustelle")
    # Umriss der alten Strasse dort, wo jetzt keine mehr ist
    rand = (alt.maske & ~neu.maske).astype(np.uint8)
    rand = cv2.morphologyEx(rand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    umrisse = [k.reshape(-1, 2) for k in cv2.findContours(rand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(k) > 60]

    def alte_kurve():
        for k in umrisse:
            for i in range(0, len(k) - 8, 16):
                pygame.draw.line(train.fenster, (255, 255, 255), k[i], k[i + 8], 3)
    paar = _paar(neu, netze, ["Rot", "Grün"], ("ort", "augen"))
    for _ in range(110):
        _bild(paar, "Baustelle!", "Eine Kurve ist verlegt. Gestrichelt: die alte Straße.", panel, davor=alte_kurve)
    _fahre_paar(paar, "Baustelle!", "Eine Kurve ist verlegt. Gestrichelt: die alte Straße.", panel, 1, davor=alte_kurve)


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
