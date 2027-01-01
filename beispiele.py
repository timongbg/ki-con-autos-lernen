"""Lernen aus Beispielen: Du faehrst selbst, ein kleines Netz lernt per Gradientenabstieg, dich nachzumachen.
Gegenstueck zur Evolution in train.py: dort lernen die Autos durch Ausprobieren, hier aus Beispielen.

Start:  python beispiele.py            (Strecke track2)
        python beispiele.py track1     (andere Strecke)
Im Spiel: Station 2 im Menue von start.py.

Ablauf:
  1. Selbst fahren:  A/D (oder Pfeil links/rechts) = lenken, W (hoch) = Gas, S (runter) = bremsen, Enter = fertig
                     (sonst nach der gewaehlten Zeit: 30 s bis 5 min auf der Uhr, im Spiel wegen der Zeitlupe 0,6-mal so viel)
  2. Sortieren:      k-Means gruppiert die Lagen ohne deine Tasten (sortieren.py, unueberwacht)
  3. Lernen:         das Netz lernt aus deinen Beispielen, man sieht die Fehlerkurve sinken
  4. KI faehrt:      das gelernte Netz faehrt einmal allein, dann bleibt das Bild stehen.  E = zurueck
  5. Kurve ueben:    Enter (crashnahe Stelle) oder eine Kurvenzahl: 15, 30 oder 60 s waehlen, dort von der KI uebernehmen.
                     Das Netz lernt vom alten Stand weiter, die neuen Beispiele zaehlen dreifach (messung_ueben.py).

Das Netz startet immer mit Zufallszahlen, es wird kein fertiges Netz geladen. Ohne Lernen schafft es keine Runde
(messungen.py lerntempo).
"""
import copy
import math
import time
import random

import numpy as np
import pygame

import kurven
import grafik
import stationen
import train
from train import schreibe, GOLD, GRUEN, TEXT, GRAU
from sim import Auto, SENSOR_WINKEL

FAHRZEIT = 30 * train.FPS   # Fahrzeit in den Messungen (30 s Spielzeit). Im Spiel waehlt man sie selbst (stationen.fahrzeit_wahl)
MIN_BEISPIELE = 120         # weniger als 2 s Fahrt: zu wenig zum Lernen
GENUG = 10 * train.FPS       # erst ab 10 s Spielzeit darf man "Fertig" druecken: nach 2 s Vorfahren schafft die KI
                            # nur 39 von 60 Runden, nach 10 s 60 von 60 (messungen.py lerntempo)
WEG_VOR_CRASH = 15          # die letzten Frames vor einem Crash sind schlechte Beispiele -> weglassen
GAS_NORMAL = -0.7           # ohne Taste: gemuetliches Tempo, ca. 2,8 px pro Frame (schneller war zu schwer)
LENK_SCHRITT = 0.3          # Lenkung folgt der Taste weich (0.2 war zu traege, 1.0 = sofort volle 6 Grad pro Frame)
TASTE_VORAUS = 3            # Lernziel: die Taste, die du 3 Bilder spaeter drueckst (0,05 s Spielzeit). Du siehst die Kurve kommen, das
                            # Netz kennt nur 5 Abstaende von jetzt und lenkt sonst zu spaet (messungen.py mensch)
VERSTECKT = 8               # Knoten in der versteckten Schicht: Netz 5 -> 8 -> 2
EPOCHEN = 200               # so oft sieht das Netz alle Beispiele. Gemessen: mehr bringt kaum noch etwas (messungen.py mensch)
STUFE = 20                  # alle 20 Lernrunden faehrt ein Auto mit dem Zwischenstand los (0, 20, ..., 200)
BILDER_PRO_EPOCHE = 3       # Lernen gebremst, damit man es sieht: 1 Lernrunde = 0,05 s, zusammen 10 s (Rechnen: ca. 0,05 s)
ZEITRAFFER = 2              # die Autos der Zwischenstaende fahren doppelt so schnell wie sonst
LERNRATE = 0.03
BLAU = (80, 160, 255)
UEBUNGSZEIT = 10 * train.FPS   # so lange dauert eine Runde Ueben (Spielzeit); danach: laenger ueben oder reicht
UEBEN_GENUG = 5 * train.FPS    # ab dann darf man "Fertig" druecken (gemessen wurde mit 5 s)
UEBEN_STUECK = 5               # nach so vielen Streckenpunkten (oder einem Crash) beginnt die Stelle von vorn
UEBEN_ZAEHLT = 3               # neue Beispiele zaehlen dreifach, sonst gehen sie neben bis zu 1800 alten unter
VOR_DEM_CRASH = 4              # vorgeschlagener Start: so viele Streckenpunkte vor dem Crash der KI. Gemessen: 2 sind zu
                               # knapp, der Fehler beginnt schon in der Anfahrt (messungen.py kurve)
ZEITLUPE = 0.6   # Selbstfahren laeuft mit 60 % der Bilder pro Sekunde, sonst ist es zu schnell zum Lenken (die KI faehrt spaeter normal)

SAMEN = [0]          # Startzahlen des Netzes: neu gewuerfelt fuer jeden Besucher, dann gleich bei jedem Neulernen.
                     # So liegt ein Unterschied nach dem Ueben an den neuen Beispielen und nicht am Wuerfeln.
ORTE = []            # Ort (x, y) zu jedem Beispiel aus dem Vorfahren: fuer sortieren.py, gleiche Reihenfolge wie X
_tasten = []         # Tasten, die seit dem letzten Bild gedrueckt wurden (ausser Esc, F, S)
_alter_haken = None  # Tasten-Funktion von start.py (N, B, ...), die weiter funktionieren soll


def _haken(taste):
    _tasten.append(taste)
    # E und Rueck fuehren in start.py sofort zur Lektion. Hier nicht weiterreichen: E liegt direkt neben W und D,
    # ein Verrutschen beim Fahren wuerde alle Beispiele loeschen. ki_faehrt behandelt E selbst.
    if _alter_haken and taste not in (pygame.K_e, pygame.K_BACKSPACE):
        _alter_haken(taste)   # start.py kann hier Weiter werfen (naechster Besucher usw.)


def neue_tasten():
    """Tasten abfragen und zurueckgeben, welche seit dem letzten Mal gedrueckt wurden."""
    _tasten.clear()
    train.verarbeite_tasten()
    _pruefe_leerlauf()
    return list(_tasten)


_eingabe = {"gesehen": 0.0, "zuletzt": 0.0, "maus": None}


def _pruefe_leerlauf():
    """Station 2: Drueckt und bewegt lange niemand etwas, ist der Besucher weg: zurueck ins Menue."""
    jetzt, maus = time.time(), pygame.mouse.get_pos()
    neu_hier = jetzt - _eingabe["gesehen"] > 5   # Die Station fragt ohnehin laufend: nach einer Pause neu zaehlen
    if neu_hier or _tasten or train.klicks or maus != _eingabe["maus"] or any(pygame.key.get_pressed()):
        _eingabe["zuletzt"] = jetzt
    _eingabe["gesehen"], _eingabe["maus"] = jetzt, maus
    if jetzt - _eingabe["zuletzt"] > stationen.LEERLAUF:
        _eingabe["gesehen"] = 0.0   # der naechste Besucher faengt neu an zu zaehlen
        raise stationen.Leerlauf


class Netz:
    """Kleines neuronales Netz mit fester Form (5 Augen -> 8 versteckt -> Lenken, Gas).
    Lernt mit Gradientenabstieg (Adam): Fehler ausrechnen, Ableitung nach jedem Gewicht (Backpropagation),
    jedes Gewicht ein kleines Stueck in die Richtung drehen, in der der Fehler kleiner wird."""

    def __init__(self, samen=0):
        zufall = np.random.default_rng(samen)   # Start mit zufaelligen Gewichten: das Netz kann noch nichts, geladen wird nichts
        self.W1 = zufall.normal(0, 0.5, (len(SENSOR_WINKEL), VERSTECKT))
        self.b1 = np.zeros(VERSTECKT)
        self.W2 = zufall.normal(0, 0.5, (VERSTECKT, 2))
        self.b2 = np.zeros(2)
        self.m = [np.zeros_like(p) for p in self.teile()]   # Adam: gleitender Mittelwert der Ableitungen
        self.v = [np.zeros_like(p) for p in self.teile()]   # Adam: gleitender Mittelwert der Quadrate
        self.schritte = 0

    def teile(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def aktiviere(self, augen):
        h = np.tanh(np.asarray(augen) @ self.W1 + self.b1)
        return np.tanh(h @ self.W2 + self.b2)

    def lerne(self, X, Y):
        """Eine Epoche: alle Beispiele einmal. Gibt den Fehler (mittlere quadratische Abweichung) zurueck."""
        h = np.tanh(X @ self.W1 + self.b1)
        aus = np.tanh(h @ self.W2 + self.b2)
        fehler = aus - Y
        # Backpropagation: Ableitung des Fehlers rueckwaerts durch das Netz
        d_aus = 2 * fehler / len(X) * (1 - aus ** 2)
        d_h = d_aus @ self.W2.T * (1 - h ** 2)
        ableitungen = [X.T @ d_h, d_h.sum(0), h.T @ d_aus, d_aus.sum(0)]
        self.schritte += 1
        for p, g, m, v in zip(self.teile(), ableitungen, self.m, self.v):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            m_hut = m / (1 - 0.9 ** self.schritte)
            v_hut = v / (1 - 0.999 ** self.schritte)
            p -= LERNRATE * m_hut / (np.sqrt(v_hut) + 1e-8)
        return float((fehler ** 2).mean())


# ---------- Zeichnen ----------

def zeichne_strecke(autos, strahlen_von=None, spur=None):
    """Strecke, optional eine Spur (deine Fahrt) und die Autos [(auto, farbe)]."""
    f = train.fenster
    f.fill(train.HG)
    f.blit(train.hintergrund, (0, 0))
    if spur:
        for x, y in spur[::3]:
            pygame.draw.circle(f, BLAU, (int(x), int(y)), 2)
    if strahlen_von is not None and strahlen_von.lebt:
        train.male_strahlen(strahlen_von)
    for a, farbe in autos:
        train.male_auto(a, farbe if a.lebt or a.runde_fertig else (95, 95, 102))


def titel_kasten(titel, zeile):
    train.hud_titel(titel, zeile)


def streifen(titel, unterzeile):
    """Streifen rechts leeren und Ueberschrift schreiben (wie im Training)."""
    pygame.draw.rect(train.fenster, train.HG, (train.strecke.breite, 0, train.PANEL, train.strecke.hoehe))
    x0 = train.strecke.breite + 16
    schreibe(titel.upper(), (x0 + 2, 4), train.font_gross)
    schreibe(unterzeile, (x0 + 4, 60), train.font_klein, GRAU)
    return x0, train.PANEL - 32


def zeilen_unten(zeilen, erste_farbe=GOLD):
    x0 = train.strecke.breite + 18
    for i, zeile in enumerate(zeilen):
        schreibe(zeile, (x0, 690 - len(zeilen) * 22 + i * 22), train.font_fett if i == 0 else train.font_klein,
                 erste_farbe if i == 0 else (205, 207, 220))


def zeichne_netz(netz, y0, augen=None, aus=None, h=250, soll=None):
    """Das Netz rechts im Fenster: Augen links, 8 versteckte Knoten, rechts Gas (oben) und Lenken (unten).
    Linien blau = plus, orange = minus, dicker = wichtiger (wie beim Gehirn in train.py).
    soll: deine Lenkung in diesem Beispiel, als weisser Ring neben der Antwort des Netzes (gelber Punkt)."""
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y0, b, h, "Gehirn der KI (feste Form)")
    oben, unten = y0 + 64, y0 + h - 40
    spalten = [len(SENSOR_WINKEL), VERSTECKT, 2]
    xs = [x0 + 130, x0 + 184, x0 + b - 96]
    pos = [[(xs[s], oben + (unten - oben) * (j + 0.5) / n) for j in range(n)] for s, n in enumerate(spalten)]
    pos[2].reverse()   # Gas oben, Lenken unten: dieselbe Reihenfolge wie beim Gehirn in Station 1 und 3
    train.gehirn_spalten(x0, y0, xs[1], xs[2])
    # Werte der Knoten fuer die Anzeige (wie aktiv ist jeder Knoten gerade?)
    versteckt = np.tanh(np.asarray(augen) @ netz.W1 + netz.b1) if augen is not None else None
    ebene = pygame.Surface((b, h), pygame.SRCALPHA)   # nur so gross wie der Kasten
    for stufe, (W, (links, rechts)) in enumerate(((netz.W1, (pos[0], pos[1])), (netz.W2, (pos[1], pos[2])))):
        for i, p in enumerate(links):
            for j, q in enumerate(rechts):
                g = W[i, j]
                if abs(g) > 0.15:   # ganz schwache Verbindungen weglassen, sonst sieht man nichts
                    quelle = (augen[i] if stufe == 0 else versteckt[i]) if augen is not None else 0.5
                    deck = int(70 + 185 * min(1.0, abs(quelle * g)))
                    farbe = (train.POSITIV if g > 0 else train.NEGATIV) + (deck,)
                    pygame.draw.line(ebene, farbe, (p[0] - x0, p[1] - y0), (q[0] - x0, q[1] - y0),
                                     int(1 + min(abs(g), 3)))
    train.fenster.blit(ebene, (x0, y0))
    for i, (px, py) in enumerate(pos[0]):
        frei = augen[i] if augen is not None else 0.5
        pygame.draw.circle(train.fenster, train._mische((34, 44, 62), train.STRAHL, frei), (int(px), int(py)), 9)
        pygame.draw.circle(train.fenster, (12, 12, 16), (int(px), int(py)), 9, 2)
        schreibe(train.AUGEN_NAMEN[i], (x0 + 16, py - 10), train.font_klein, TEXT)
    for j, (px, py) in enumerate(pos[1]):
        v = float(versteckt[j]) if versteckt is not None else 0.0
        farbe = train._mische((60, 62, 74), train.POSITIV if v > 0 else train.NEGATIV, abs(v))
        pygame.draw.circle(train.fenster, farbe, (int(px), int(py)), 6)
        pygame.draw.circle(train.fenster, (12, 12, 16), (int(px), int(py)), 6, 2)
    for i, (px, py) in enumerate(pos[2]):
        pygame.draw.circle(train.fenster, GOLD, (int(px), int(py)), 10)
        schreibe(["Lenken", "Gas"][i], (px + 16, py - 24), train.font_klein)
        if aus is not None:
            wert = max(-1.0, min(1.0, float(aus[i])))
            if i == 0:
                pygame.draw.line(train.fenster, GRAU, (px + 18, py + 6), (px + 78, py + 6), 2)
                if soll is not None:
                    pygame.draw.circle(train.fenster, TEXT, (int(px + 48 + 30 * soll), int(py + 6)), 10, 2)
                pygame.draw.circle(train.fenster, GOLD, (int(px + 48 + 30 * wert), int(py + 6)), 6)
            else:
                pygame.draw.rect(train.fenster, GRAU, (px + 18, py + 1, 60, 11), 1)
                pygame.draw.rect(train.fenster, GOLD, (px + 18, py + 1, int(60 * (wert + 1) / 2), 11))
    train.gehirn_legende(x0 + 16, y0 + h - 30)


def zeichne_kurve(fehler, y0, h=150):
    """Fehlerkurve: wie anders lenkt die KI als du? Sinkt beim Lernen."""
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y0, b, h, "Fehler (Abweichung von dir)")
    links, unten, breite, hoehe = x0 + 16, y0 + h - 30, b - 32, h - 76
    pygame.draw.line(train.fenster, train.KANTE, (links, unten), (links + breite, unten), 1)
    schreibe("Lernrunde 1", (links, unten + 4), train.font_klein, GRAU)
    train.schreibe_rechts(str(EPOCHEN * _MAL[0]), links + breite, unten + 4, train.font_klein, GRAU)
    if len(fehler) > 1:
        oben = max(fehler[0], 1e-6)
        punkte = [(links + breite * i / EPOCHEN, unten - hoehe * min(1, f / oben)) for i, f in enumerate(fehler)]
        pygame.draw.lines(train.fenster, GOLD, False, punkte, 3)
        train.schreibe_rechts(train.zahl(fehler[-1], 3), x0 + b - 14, y0 + 6, train.font_zahl, GOLD)


# ---------- Die drei Schritte ----------

def lenken_und_gas(gedrueckt):
    """Tastenzustand -> (Lenkwunsch -1..1, Gas). A/D oder Pfeil links/rechts lenken, W/hoch Gas, S/runter bremst."""
    links = gedrueckt[pygame.K_a] or gedrueckt[pygame.K_LEFT]
    rechts = gedrueckt[pygame.K_d] or gedrueckt[pygame.K_RIGHT]
    vor = gedrueckt[pygame.K_w] or gedrueckt[pygame.K_UP]
    zurueck = gedrueckt[pygame.K_s] or gedrueckt[pygame.K_DOWN]
    gas = 1.0 if vor else (-1.0 if zurueck else GAS_NORMAL)
    return float(bool(rechts)) - float(bool(links)), gas


def merke(fahrt, crash, X, Y):
    """Eine Fahrt [(Augen, (Lenktaste, Gas), Ort), ...] als Beispiele anhaengen. Vor einem Crash fallen die letzten Bilder weg.
    Gelernt wird die Taste selbst (-1, 0, 1), nicht die weich nachlaufende Lenkung: Die ist im Schnitt zu schwach und zu spaet."""
    ende = len(fahrt) - (WEG_VOR_CRASH if crash else 0)
    ende = max(0, min(ende, len(fahrt) - TASTE_VORAUS))
    for i in range(ende):
        X.append(fahrt[i][0])
        Y.append((fahrt[i + TASTE_VORAUS][1][0], fahrt[i][1][1]))
        ORTE.append(fahrt[i][2])
    return ende


def fahre_selbst(X, Y, spur, nummer, hinweis="", schritt="Schritt 1 von 5: Die KI schaut dir zu",
                 zeit=FAHRZEIT):
    """Schritt 1: Besucher faehrt mit den Pfeiltasten. Jedes Bild wird ein Beispiel (Augen -> Lenken, Gas).
    zeit: so viele Bilder darf man hoechstens fahren."""
    auto = Auto(train.strecke)
    lenkung, frame = 0.0, 0
    fahrt = []   # Beispiele dieser Fahrt seit dem letzten Start (fuer WEG_VOR_CRASH)
    crashs, fahrten = 0, 1
    while frame < zeit:
        tasten = neue_tasten()
        enter = pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        if (enter or geklickt) and len(X) + len(fahrt) >= GENUG:
            break
        gedrueckt = pygame.key.get_pressed()
        ziel, gas = lenken_und_gas(gedrueckt)
        lenkung += max(-LENK_SCHRITT, min(LENK_SCHRITT, ziel - lenkung))
        augen = auto.messe_sensoren()
        fahrt.append((augen, (ziel, gas), (auto.x, auto.y)))   # Ort dazu: fuer die Punkte beim Sortieren
        auto.schritt(lenkung, gas)
        spur.append((auto.x, auto.y))
        frame += 1
        if not auto.lebt:
            crashs += not auto.runde_fertig
            merke(fahrt, not auto.runde_fertig, X, Y)   # kurz vor dem Crash: schlechte Beispiele, zaehlen nicht
            fahrt, auto, lenkung = [], Auto(train.strecke), 0.0
            fahrten += 1
            if crashs >= 3 and len(X) < MIN_BEISPIELE:   # haelt z. B. eine Taste dauernd: frueh helfen
                hinweis = "Zu wenige Beispiele! Bleib auf der Straße."
        zeichne_strecke([(auto, BLAU)], strahlen_von=auto)
        titel_kasten(f"Fahr selbst! ({nummer}. Fahrt)", "Fahr sauber: Die KI kann auch deine Fehler lernen.")
        x0, b = streifen("Du fährst vor", schritt)
        rest = 1 - frame / zeit
        train.karte(x0, 92, b, 96, "Zeit")
        train.schreibe_rechts(f"{rest * zeit / (train.FPS * ZEITLUPE):.0f} s", x0 + b - 14, 94, train.font_zahl, GOLD)
        pygame.draw.rect(train.fenster, train.KANTE, (x0 + 16, 140, b - 32, 12), border_radius=6)
        pygame.draw.rect(train.fenster, GOLD, (x0 + 16, 140, int((b - 32) * rest), 12), border_radius=6)
        schreibe(f"Beispiele gesammelt: {len(X) + len(fahrt)}", (x0 + 16, 158), train.font_fett, TEXT)
        if hinweis.startswith("Zu wenige") and len(X) + len(fahrt) >= MIN_BEISPIELE:
            hinweis = ""   # reicht inzwischen: Warnung weg
        if hinweis:   # roter Kasten unter dem Titel (wie beim Schummel-Modus)
            kasten = pygame.Surface((470, 32), pygame.SRCALPHA)
            kasten.fill((150, 14, 36, 225))
            train.fenster.blit(kasten, (10, 82))
            schreibe(hinweis, (24, 88), train.font_fett)
        zeichne_netz_eingabe(augen, ziel, gas, 200)
        zeichne_fertig_knopf(len(X) + len(fahrt) >= GENUG)
        zeilen_unten(["Jedes Bild ist ein Beispiel:", "was die Augen sehen (helle Strahlen)",
                      "und wohin du gleich darauf lenkst.", "Kurz vor einem Crash zählt nicht."])
        train.leiste([("A D", "lenken"), ("W", "Gas"), ("S", "Bremse"), ("Enter", "fertig"), ("N", "Menü"),
                      ("Esc", "Ende")])
        if frame == 1:   # die Tasten gross zeigen, solange die Startampel laeuft
            x, y = train.strecke.breite // 2, train.strecke.hoehe - 120
            train.hud_kasten(x - 300, y, 600, 84)
            train.schreibe_mittig("A / D lenken     W Gas     S bremsen", x, y + 22, train.font_hud, GOLD)
        pygame.display.flip()
        if frame == 1:   # Beginn einer Fahrt: Startampel
            train.startampel()
        train.uhr.tick(max(5, int(train.FPS * ZEITLUPE)))   # Zeitlupe: weniger Bilder pro Sekunde
    merke(fahrt, False, X, Y)   # letzte Fahrt (ohne Crash) auch behalten
    ZULETZT["fahrten"] += fahrten
    ZULETZT["crashs"] += crashs


FERTIG_KNOPF = pygame.Rect(16, 444, 328, 64)   # im rechten Streifen (x relativ zum Streifen)
NEU_KNOPF = pygame.Rect(16, 514, 328, 42)
WUNSCH = [None]   # getippte Kurvenzahl aus ki_faehrt: dort gleich ueben, ohne die Stelle erst zu waehlen


def zeichne_fertig_knopf(genug):
    """Grosser Knopf: genug gefahren, jetzt soll die KI aus den Beispielen lernen (Klick oder Enter)."""
    if genug:
        zeichne_knopf("Fertig: KI wertet aus", "oder hier klicken")
    else:
        r = FERTIG_KNOPF.move(train.strecke.breite, 0)
        pygame.draw.rect(train.fenster, train.KARTE, r, border_radius=12)
        schreibe("Fahr noch ein bisschen …", (r.x + 18, r.y + 20), train.font, GRAU)


def zeichne_knopf(text, unterzeile):
    """Roter Knopf im rechten Streifen (Enter oder Klick), unter der Maus heller."""
    r = FERTIG_KNOPF.move(train.strecke.breite, 0)
    ueber = r.collidepoint(pygame.mouse.get_pos())
    pygame.draw.rect(train.fenster, (220, 30, 60) if ueber else train.AKZENT, r, border_radius=12)
    pygame.draw.rect(train.fenster, GOLD if ueber else (240, 120, 130), r, 2, border_radius=12)
    breite = train.taste_kaestchen("Enter", r.x + 16, r.y + 19)
    schreibe(text, (r.x + 28 + breite, r.y + 9), train.font, TEXT)
    schreibe(unterzeile, (r.x + 28 + breite, r.y + 36), train.font_klein, (250, 210, 215))


def zeichne_netz_eingabe(augen, lenkung, gas, y0, ki_lenkung=None):
    """Ein Beispiel als Tabelle: 5 Augen-Balken -> deine Lenkung und dein Gas."""
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y0, b, 232, "Ein Beispiel (jetzt gerade)")
    schreibe("Augen sehen", (x0 + 16, y0 + 40), train.font_titel, train.STRAHL)
    schreibe("Du drückst", (x0 + 226, y0 + 40), train.font_titel, GOLD)
    for i, (n, w) in enumerate(zip(train.AUGEN_NAMEN, augen)):
        y = y0 + 70 + i * 30
        schreibe(n, (x0 + 16, y), train.font_klein, TEXT)
        pygame.draw.rect(train.fenster, train.KANTE, (x0 + 120, y + 4, 80, 13), border_radius=4)
        pygame.draw.rect(train.fenster, train.STRAHL, (x0 + 120, y + 4, int(80 * w), 13), border_radius=4)
    pygame.draw.line(train.fenster, train.KANTE, (x0 + 214, y0 + 70), (x0 + 214, y0 + 210), 1)
    schreibe("Lenken", (x0 + 226, y0 + 72), train.font_klein, GRAU)
    pygame.draw.line(train.fenster, GRAU, (x0 + 226, y0 + 106), (x0 + 306, y0 + 106), 2)
    pygame.draw.line(train.fenster, GRAU, (x0 + 266, y0 + 100), (x0 + 266, y0 + 112), 1)
    if ki_lenkung is not None:   # was die KI gerade lenken wuerde: zeigt, warum das Auto nicht deinen Tasten folgt
        pygame.draw.circle(train.fenster, train.STRAHL, (int(x0 + 266 + 40 * ki_lenkung), y0 + 106), 10, 3)
    pygame.draw.circle(train.fenster, GOLD, (int(x0 + 266 + 40 * lenkung), y0 + 106), 7)
    if ki_lenkung is not None:
        pygame.draw.circle(train.fenster, train.STRAHL, (x0 + 232, y0 + 196), 6, 2)
        schreibe("KI lenkt", (x0 + 244, y0 + 188), train.font_klein, GRAU)
        pygame.draw.circle(train.fenster, GOLD, (x0 + 232, y0 + 216), 5)
        schreibe("du drückst", (x0 + 244, y0 + 208), train.font_klein, GRAU)
    schreibe("Gas", (x0 + 226, y0 + 132), train.font_klein, GRAU)
    pygame.draw.rect(train.fenster, GRAU, (x0 + 226, y0 + 162, 80, 13), 1)
    pygame.draw.rect(train.fenster, GOLD, (x0 + 226, y0 + 162, int(80 * (gas + 1) / 2), 13))


# ---------- Schritt 5: ab einer selbst gewaehlten Stelle neu ueben ----------

def startpunkte(strecke):
    """Punkte auf der Mittellinie, an denen man starten kann: der Start und alle Checkpoints ausser dem Ziel."""
    return [tuple(strecke.start)] + strecke.checkpoints[:-1]


def auto_ab(strecke, nr):
    """Ein Auto, das bei Startpunkt nr steht und zum naechsten Punkt schaut."""
    punkte, auto = startpunkte(strecke), Auto(strecke)
    auto.x, auto.y = punkte[nr]
    auto.naechster_cp = nr
    if nr:
        zx, zy = strecke.checkpoints[nr]
        auto.winkel = math.degrees(math.atan2(zy - auto.y, zx - auto.x))
    return auto


def naechster_punkt(strecke, x, y):
    """(Nummer, Abstand) des Startpunkts, der am naechsten bei (x, y) liegt."""
    d = [math.hypot(px - x, py - y) for px, py in startpunkte(strecke)]
    nr = min(range(len(d)), key=d.__getitem__)
    return nr, d[nr]


def vorschlag(strecke, ende):
    """Startpunkt kurz vor der Stelle, an der die KI gecrasht ist (ende: ihr Auto nach der Fahrt)."""
    return 0 if ende.runde_fertig else max(0, ende.cp_gesamt - VOR_DEM_CRASH)


def _kreuz(x, y, farbe):
    for breite, f in ((10, (15, 15, 20)), (6, farbe)):
        for d in (-1, 1):
            pygame.draw.line(train.fenster, f, (x - 14, y - 14 * d), (x + 14, y + 14 * d), breite)


def waehle_start(ende):
    """Die Strecke anklicken: Wo soll es losgehen? Gibt die Nummer des Startpunkts zurueck, oder None fuer zurueck."""
    nr = vorschlag(train.strecke, ende)
    nummern = kurven.finde(train.strecke)
    train.klicks.clear()
    while True:
        tasten = neue_tasten()
        gewaehlt = kurven.gedrueckt(tasten, nummern)
        if gewaehlt:
            nr = gewaehlt["start"]
        if pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten:
            return nr
        if pygame.K_BACKSPACE in tasten or pygame.K_e in tasten:
            return None
        anzahl = len(startpunkte(train.strecke))
        nr = (nr + sum(t in (pygame.K_RIGHT, pygame.K_d) for t in tasten)
              - sum(t in (pygame.K_LEFT, pygame.K_a) for t in tasten)) % anzahl
        for klick in train.klicks:
            if FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(klick):
                return nr
            neu, abstand = naechster_punkt(train.strecke, *klick)
            if abstand < 60:   # weit neben der Strasse: Klick gilt nicht
                nr = neu
        train.klicks.clear()
        maus = pygame.mouse.get_pos()
        zeichne_strecke([])
        for x, y in startpunkte(train.strecke):
            pygame.draw.circle(train.fenster, (225, 227, 235), (int(x), int(y)), 3)
        unter, abstand = naechster_punkt(train.strecke, *maus)
        if abstand < 60 and unter != nr:
            a = auto_ab(train.strecke, unter)
            train.male_auto_bei(a.x, a.y, a.winkel, BLAU, 120)
        if not ende.runde_fertig:
            _kreuz(ende.x, ende.y, (240, 80, 70))
        kurven.male(nummern, next((k["nr"] for k in nummern if k["start"] == nr), None))
        a = auto_ab(train.strecke, nr)
        pygame.draw.circle(train.fenster, GOLD, (int(a.x), int(a.y)), 30, 3)
        train.male_auto(a, BLAU)
        titel_kasten("Wo willst du starten?", "Kurvenzahl tippen, auf die Straße klicken oder A und D.")
        x0, b = streifen("Kurve üben", "Schritt 5 von 5: Zeig ihr eine Stelle nochmal")
        train.karte(x0, 92, b, 220, "So geht's")
        zeilen = ["Such dir eine Stelle aus.", "Wie lange, wählst du gleich.",
                  "Danach lernt die KI weiter:",
                  "alte und neue Beispiele zusammen.", "Neue zählen dreifach."]
        for i, z in enumerate(zeilen):
            schreibe(z, (x0 + 16, 132 + i * 32), train.font_klein, TEXT)
        if not ende.runde_fertig:
            train.karte(x0, 324, b, 96, "Rotes Kreuz")
            schreibe("Hier ist die KI rausgeflogen.", (x0 + 16, 362), train.font_klein, TEXT)
            schreibe("Vorschlag: kurz davor starten.", (x0 + 16, 386), train.font_klein, TEXT)
        zeichne_knopf("Ab hier fahren", "oder hier klicken")
        train.leiste([("1-9", "Kurve"), ("Klick", "Stelle wählen"), ("A D", "verschieben"), ("Enter", "losfahren"), ("Rück", "zurück"),
                      ("N", "Menü"), ("Esc", "Ende")], legende=False)
        pygame.display.flip()
        train.uhr.tick(train.FPS)


def uebe(nr, X, Y, spur, netz=None):
    """Der Besucher uebt die Stelle hinter Streckenpunkt nr. Mit netz uebernimmt er dort von der KI (uebernahmen), ohne
    faehrt er ab nr los. Haengt die neuen Beispiele an X, Y an (und ihre Orte an ORTE)."""
    train.klicks.clear()
    nummern = kurven.finde(train.strecke)
    kurve = next((k["nr"] for k in nummern if k["start"] == nr), None)
    runde_lang = uebezeit_wahl(kurve)
    if not runde_lang:
        return 0
    lagen = uebernahmen(netz, train.strecke, nr) if netz else []
    netz = netz if lagen else None   # ab hier: netz gesetzt heisst "man uebernimmt von der KI"
    lagen = lagen or schiefe_starts(train.strecke, nr)
    versuch = 0
    auto, lenkung, frame, fahrt, neu, crashs = copy.copy(lagen[0]), 0.0, 0, [], 0, 0
    start_cp, meldung = auto.cp_gesamt, ""
    ende_cp = next((k["letzter"] + 1 for k in nummern if k["start"] == nr), 0)   # getippte Kurve: erst an ihrem Ende neu
    zeit, warte = runde_lang, 0
    while True:
        if frame >= zeit and neu + len(fahrt) >= MIN_BEISPIELE:   # Zeit um: selbst entscheiden
            wahl = _noch_laenger(neu + len(fahrt))
            if wahl == "reicht":
                break
            zeit += runde_lang
            warte = 40
        tasten = neue_tasten()
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        if (pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten or geklickt) and neu + len(fahrt) >= UEBEN_GENUG:
            break
        if pygame.K_BACKSPACE in tasten and neu + len(fahrt) < MIN_BEISPIELE:
            return neu   # klappt nicht: andere Stelle waehlen
        ziel, gas = lenken_und_gas(pygame.key.get_pressed())
        lenkung += max(-LENK_SCHRITT, min(LENK_SCHRITT, ziel - lenkung))
        augen = auto.messe_sensoren()
        fahrt.append((augen, (ziel, gas), (auto.x, auto.y)))
        auto.schritt(lenkung, gas)
        spur.append((auto.x, auto.y))
        frame += 1
        if not auto.lebt or auto.cp_gesamt >= max(start_cp + UEBEN_STUECK, ende_cp):   # Crash oder Stelle geschafft: nochmal
            crash = not auto.lebt and not auto.runde_fertig
            crashs += crash
            meldung = "Crash. Gleich nochmal von vorn." if crash else "Geschafft. Gleich nochmal von vorn."
            ZULETZT["fahrten"] += 1
            ZULETZT["crashs"] += crash
            neu += merke(fahrt, crash, X, Y)
            versuch += 1
            fahrt, auto, lenkung, warte = [], copy.copy(lagen[versuch % len(lagen)]), 0.0, 40
            start_cp = auto.cp_gesamt
        zeichne_strecke([(auto, BLAU)], strahlen_von=auto)
        if kurve:
            kurven.male(nummern, kurve)
            train.male_auto(auto, BLAU)
        titel_kasten("Du übernimmst" if netz else "Du übst ab hier", meldung if warte else "Fahr sauber, dann lernt sie es richtig." if not crashs else
                     ("Starte etwas früher: Rück drücken." if crashs >= 3 and neu < MIN_BEISPIELE else "Danach geht es hier nochmal los."))
        x0, b = streifen(f"Kurve {kurve} üben" if kurve else "Kurve üben", "Schritt 5 von 5: Zeig ihr, wie es geht")
        rest = max(0.0, 1 - frame / zeit)
        train.karte(x0, 92, b, 96, "Zeit")
        train.schreibe_rechts(f"{rest * zeit / (train.FPS * ZEITLUPE):.0f} s", x0 + b - 14, 94, train.font_zahl, GOLD)
        pygame.draw.rect(train.fenster, train.KANTE, (x0 + 16, 140, b - 32, 12), border_radius=6)
        pygame.draw.rect(train.fenster, GOLD, (x0 + 16, 140, int((b - 32) * rest), 12), border_radius=6)
        schreibe(f"Neue Beispiele: {neu + len(fahrt)}", (x0 + 16, 158), train.font_fett, TEXT)
        zeichne_netz_eingabe(augen, ziel, gas, 200)
        if neu + len(fahrt) >= UEBEN_GENUG:
            zeichne_knopf("Fertig: weiterlernen", "oder hier klicken")
        else:
            zeichne_fertig_knopf(False)
        zeilen_unten(["Rette sie durch diese Kurve" if netz else "Gezielt neue Beispiele",
                      "Die KI kam bis hier. So wie sie steht,", "übernimmst du und fährst sauber weiter." ] if netz else
                     ["Zeig ihr diese Kurve", "Die KI kommt noch nicht bis hierher.", "Du startest dort, mal gerade, mal schief."])
        train.leiste([("A D", "lenken"), ("W", "Gas"), ("S", "Bremse"), ("Enter", "fertig"), ("N", "Menü"),
                      ("Esc", "Ende")])
        pygame.display.flip()
        if frame == 1:
            train.startampel()
        for _ in range(warte):   # kurz stehen: Man sieht, in welcher Lage man uebernimmt
            train.uhr.tick(train.FPS)
        warte = 0
        train.uhr.tick(max(5, int(train.FPS * ZEITLUPE)))
    ZULETZT["fahrten"] += 1
    return neu + merke(fahrt, False, X, Y)


UEBEZEITEN = (15, 30, 60)   # Sekunden auf der Uhr je Uebungsrunde


def uebezeit_wahl(kurve=None):
    """Vor dem Ueben: wie lange? Gibt die Rundenlaenge in Spielbildern zurueck, 0 fuer "doch nicht" (Rueck)."""
    train.klicks.clear()
    neue_tasten()
    knoepfe = [pygame.Rect(16, 150 + i * 56, 328, 44) for i in range(len(UEBEZEITEN))]
    while True:
        tasten = neue_tasten()
        klicks = list(train.klicks)
        train.klicks.clear()
        if pygame.K_BACKSPACE in tasten:
            return 0
        for i, (s, r) in enumerate(zip(UEBEZEITEN, knoepfe)):
            getippt = (pygame.K_1 + i) in tasten or (pygame.K_KP1 + i) in tasten or (i == 1 and (pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten))
            if getippt or any(r.move(train.strecke.breite, 0).collidepoint(p) for p in klicks):
                return round(s * train.FPS * ZEITLUPE)
        zeichne_strecke([])
        nummern = kurven.finde(train.strecke)
        kurven.male(nummern, kurve)
        titel_kasten("Wie lange willst du üben?", "Nach jeder Runde kannst du verlängern.")
        x0, b = streifen(f"Kurve {kurve} üben" if kurve else "Kurve üben", "Schritt 5 von 5: Zeig ihr, wie es geht")
        for i, (s, r) in enumerate(zip(UEBEZEITEN, knoepfe)):
            r = r.move(train.strecke.breite, 0)
            ueber = r.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(train.fenster, train.KANTE if ueber else train.KARTE, r, border_radius=10)
            pygame.draw.rect(train.fenster, GOLD, r, 2, border_radius=10)
            breite = train.taste_kaestchen(str(i + 1), r.x + 16, r.y + 11)
            schreibe(f"{s} Sekunden" + (" (Enter)" if i == 1 else ""), (r.x + 30 + breite, r.y + 10), train.font, TEXT)
        train.leiste([("1 2 3", "Zeit wählen"), ("Rück", "zurück"), ("N", "Menü"), ("Esc", "Ende")])
        pygame.display.flip()
        train.uhr.tick(train.FPS)


def _noch_laenger(anzahl):
    """Nach jeder Runde Ueben: weiter oder lernen lassen? Gibt "laenger" oder "reicht" zurueck."""
    train.klicks.clear()
    neue_tasten()
    knopf = pygame.Rect(16, 520, 328, 42)
    while True:
        tasten = neue_tasten()
        links = train.strecke.breite
        if pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten or any(FERTIG_KNOPF.move(links, 0).collidepoint(p) for p in train.klicks):
            return "reicht"
        if pygame.K_l in tasten or any(knopf.move(links, 0).collidepoint(p) for p in train.klicks):
            train.klicks.clear()
            return "laenger"
        train.klicks.clear()
        streifen("Kurve üben", "Die Zeit ist um")
        x0 = links + 16
        train.karte(x0, 92, train.PANEL - 32, 120, "Genug geübt?")
        schreibe(f"Neue Beispiele: {anzahl}", (x0 + 16, 132), train.font_fett, TEXT)
        schreibe("Mehr gute Fahrten können helfen.", (x0 + 16, 164), train.font_klein, TEXT)
        zeichne_knopf("Reicht: weiterlernen", "oder hier klicken")
        r = knopf.move(links, 0)
        pygame.draw.rect(train.fenster, train.KARTE, r, border_radius=10)
        pygame.draw.rect(train.fenster, GOLD, r, 2, border_radius=10)
        b = train.taste_kaestchen("L", r.x + 16, r.y + 9)
        schreibe("Länger üben", (r.x + 28 + b, r.y + 11), train.font_klein, TEXT)
        train.leiste([("Enter", "lernen"), ("L", "länger üben"), ("N", "Menü"), ("Esc", "Ende")], legende=False)
        pygame.display.flip()
        train.uhr.tick(train.FPS)


def _stufen_farbe(stufe):
    """Orange (wenig gelernt) bis hellblau (viel gelernt)."""
    return train._mische(train.NEGATIV, train.STRAHL, stufe / EPOCHEN)


def _male_stufen(gestartet):
    """Autos mit ihrer Lernrunden-Zahl. Kaputte Autos bleiben als blasses Wrack an der Crash-Stelle stehen;
    stehen mehrere an derselben Stelle (Wand oder Ziel), teilen sie sich ein Schild."""
    schilder = []   # [x, y, [Lernrunden], faehrt noch]
    for stufe, a in gestartet:
        train.male_auto(a, _stufen_farbe(stufe), 255 if a.lebt or a.runde_fertig else 120)
        nah = [s for s in schilder if not a.lebt and not s[3] and abs(s[0] - a.x) < 70 and abs(s[1] - a.y) < 50]
        if nah:
            nah[0][2].append(stufe)
        else:
            schilder.append([a.x, a.y, [stufe], a.lebt])
    for x, y, stufen, _ in schilder:
        text = ", ".join(str(s * _MAL[0]) for s in stufen)
        b = train.font_fett.size(text)[0] + 12
        x = max(4, min(int(x) - b // 2, train.strecke.breite - b - 4))
        pygame.draw.rect(train.fenster, (12, 12, 18), (x, int(y) - 38, b, 20), border_radius=4)
        schreibe(text, (x + 6, int(y) - 39), train.font_fett, _stufen_farbe(stufen[-1]))


def _balken(gestartet, y0, h=138):
    """Wie weit kam das Auto jedes Zwischenstands? Ein Balken je Auto."""
    x0, b = train.strecke.breite + 16, train.PANEL - 32
    train.karte(x0, y0, b, h, "So weit kommt jedes Auto")
    stufen = range(0, EPOCHEN + 1, STUFE)
    platz = (b - 28) / len(stufen)
    unten, hoehe = y0 + h - 26, h - 66
    pygame.draw.line(train.fenster, train.KANTE, (x0 + 14, unten), (x0 + b - 14, unten), 1)
    for i, s in enumerate(stufen):
        x = x0 + 14 + i * platz
        for stufe, a in gestartet:
            if stufe == s:
                hb = max(2, int(hoehe * a.anteil()))   # nur Umriss, solange das Auto noch faehrt
                pygame.draw.rect(train.fenster, _stufen_farbe(s), (x + 3, unten - hb, platz - 6, hb),
                                 2 if a.lebt else 0, border_radius=3)
        if i % 2 == 0:
            train.schreibe_mittig(str(s * _MAL[0]), int(x + platz / 2), unten + 3, train.font_klein, GRAU)


def lernbeispiele(X, Y, geuebt):
    """Alle Beispiele als Felder. Die letzten `geuebt` Stueck stehen mehrfach darin und wiegen beim Lernen so mehr.
    Jedes Beispiel kommt auch gespiegelt dazu (Augen links und rechts vertauscht, andersherum gelenkt): Eine Linkskurve
    ist im Spiegel eine Rechtskurve. Fachbegriff: Data Augmentation."""
    mal = np.ones(len(X), int)
    if geuebt:
        mal[-geuebt:] = UEBEN_ZAEHLT
    X, Y = np.repeat(np.array(X, float), mal, axis=0), np.repeat(np.array(Y, float), mal, axis=0)
    return np.vstack([X, X[:, ::-1]]), np.vstack([Y, Y * (-1, 1)])


UEBEN_MAL = 3        # nach dem Ueben lernt das Netz dreimal so lange weiter (600 statt 200 Runden, gemessen: 63 statt 49 von 69)
_MAL = [1]           # fuer die Anzeige: so viele Lernrunden stecken gerade in einem Schritt
UEBERNAHME = (60, 45, 30, 15)   # so viele Bilder vor der schwierigen Stelle uebernimmt man von der KI (reihum)


def uebernahmen(netz, strecke, nr):
    """Wo der Besucher beim Ueben einsteigt: in genau der Lage, in der die KI ankommt, kurz vor der schwierigen Stelle.
    Die Stelle ist VOR_DEM_CRASH Streckenpunkte hinter nr, oder frueher, wenn die KI schon vorher rausfliegt. Liste von Autos.

    Warum so: Startet man mittig und gerade auf der Strasse, zeigt man nur, was man bei guter Lage tut. Die KI kommt aber
    schief an und weiss dann nicht, wie man sich rettet (gemessen, docs/messungen.md)."""
    a, lagen = Auto(strecke), []
    while a.lebt and a.frames < train.MAX_FRAMES and a.cp_gesamt < nr + VOR_DEM_CRASH:
        lagen.append(copy.copy(a))
        a.schritt(*netz.aktiviere(a.messe_sensoren()))
    if not a.runde_fertig and a.cp_gesamt < nr:   # die KI kommt gar nicht bis zur gewaehlten Stelle
        return []
    return [copy.copy(lagen[max(0, len(lagen) - v)]) for v in UEBERNAHME]


def schiefe_starts(strecke, nr):
    """Startlagen an der gewaehlten Stelle, wenn die KI dort nie ankommt: leicht schraeg und neben der Mitte, damit man
    auch das Retten zeigt."""
    lagen = []
    for winkel, seite in ((0, 0), (12, 8), (-12, -8), (8, -8)):
        a = auto_ab(strecke, nr)
        r = math.radians(a.winkel + 90)
        x, y = a.x + math.cos(r) * seite, a.y + math.sin(r) * seite
        if strecke.ist_strasse(x, y):
            a.x, a.y = x, y
        a.winkel += winkel
        lagen.append(a)
    return lagen


def guete(auto):
    """Zum Vergleichen von Zwischenstaenden: erst die ganze Runde, dann die Strecke, mit Runde die kuerzere Zeit."""
    return auto.runde_fertig, auto.anteil(), -auto.frames if auto.runde_fertig else 0


def weiterlernen(altes, X, Y, geuebt, strecke):
    """Ohne Fenster, wie lerne() nach dem Ueben: vom alten Netz aus weiterlernen und den Zwischenstand behalten, der auf
    dieser Strecke am weitesten kommt (auch das alte Netz selbst ist dabei: es kann nicht schlechter werden)."""
    netz = copy.deepcopy(altes)
    Xa, Ya = lernbeispiele(X, Y, geuebt)
    beste, stand = None, 0
    for runde in range(UEBEN_MAL * EPOCHEN + 1):
        if runde % (UEBEN_MAL * STUFE) == 0:
            a = Auto(strecke)
            while a.lebt and a.frames < train.MAX_FRAMES:
                a.schritt(*netz.aktiviere(a.messe_sensoren()))
            if beste is None or guete(a) > beste[0]:
                beste, stand = (guete(a), copy.deepcopy(netz)), runde
        if runde < UEBEN_MAL * EPOCHEN:
            netz.lerne(Xa, Ya)
    beste[1].unveraendert = stand == 0
    return beste[1]


def lerne(X, Y, spur, geuebt=0, altes=None):
    """Schritt 3: Das Netz lernt per Gradientenabstieg aus den Beispielen, und man sieht es fahren: alle STUFE
    Lernrunden startet ein Auto mit einer Kopie des Netzes von genau diesem Moment (nichts ist nachgestellt).
    Fruehe Autos crashen meist sofort, spaetere kommen weiter. Rechts Fehlerkurve, Balken und Netz.
    geuebt: so viele der letzten Beispiele stammen vom Ueben einer Kurve, sie zaehlen UEBEN_ZAEHLT-fach."""
    weiter = geuebt and altes is not None
    netz = copy.deepcopy(altes) if weiter else Netz(SAMEN[0])   # nach dem Ueben: weiterlernen statt von vorn
    mal = _MAL[0] = UEBEN_MAL if weiter else 1
    Xa, Ya = lernbeispiele(X, Y, geuebt)
    fehler, gestartet, netze = [], [], {}
    # Ein festes Beispiel mit starker Lenkung: daran sieht man, wie die Antwort des Netzes zu deiner Taste wandert
    probe = int(np.argmax(np.abs(Ya[:, 0])))
    train.klicks.clear()
    train.sprung = False
    bild = 0

    def schritt():
        """1/60 Sekunde: vielleicht ein Auto losschicken, vielleicht eine Lernrunde, alle Autos ein Stueck weiter."""
        nonlocal bild
        runde = len(fehler)
        if runde % STUFE == 0 and runde not in netze:   # neuer Zwischenstand: Kopie des Netzes faehrt los
            netze[runde] = copy.deepcopy(netz)
            gestartet.append((runde, Auto(train.strecke)))
        if runde < EPOCHEN and bild % BILDER_PRO_EPOCHE == BILDER_PRO_EPOCHE - 1:
            for _ in range(mal):
                f = netz.lerne(Xa, Ya)
            fehler.append(f)
        for _ in range(ZEITRAFFER):
            for stufe, a in gestartet:
                if a.lebt:
                    aus = netze[stufe].aktiviere(a.messe_sensoren())
                    a.schritt(aus[0], aus[1])
        bild += 1

    while True:
        tasten = neue_tasten()
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        for _ in range(train.SPULEN if train.spult() else 1):
            schritt()
        if train.sprung:   # Z: alles zu Ende rechnen, dann das fertige Bild zeigen
            train.sprung = False
            while len(fehler) < EPOCHEN or EPOCHEN not in netze or any(a.lebt for _, a in gestartet):
                schritt()
        runde = len(fehler)
        fertig = runde >= EPOCHEN and EPOCHEN in netze
        if fertig and (pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten or geklickt):
            break
        zeichne_strecke([], spur=spur)
        _male_stufen(gestartet)
        titel_kasten("Die KI lernt von dir …" if not fertig else "Fertig gelernt",
                     "Zahl am Auto = so viele Lernrunden hatte sein Netz")
        x0, _ = streifen("Die KI lernt", f"Schritt 3 von 5: Lernrunde {len(fehler) * mal} von {EPOCHEN * mal}")
        zeichne_kurve(fehler, 92, h=130)
        _balken(gestartet, 230)
        if not fertig:
            zeichne_netz(netz, 376, X[probe], netz.aktiviere(X[probe]), h=216, soll=float(Ya[probe, 0]))
            if weiter and runde < 3 * STUFE:
                zeilen = ["Die KI lernt weiter, nicht von vorn", "Alte und neue Beispiele zusammen, die",
                          "neuen zählen dreifach. Behalten wird der", "Zwischenstand, der am weitesten kommt."]
            elif runde < 3 * STUFE:
                zeilen = ["Am Anfang rät das Netz nur", "Ring = deine Taste, Punkt = das Netz.",
                          "Jede Lernrunde ändert seine 66 Zahlen ein", "bisschen, damit der Punkt näher kommt."]
            elif runde < 6 * STUFE:
                zeilen = ["Jedes Beispiel zählt auch gespiegelt", "Aus deiner Linkskurve wird im Spiegel eine",
                          "Rechtskurve. So lernt das Netz beide", "Richtungen, auch wenn eine selten war."]
            else:
                zeilen = ["Jedes Auto ist ein Zwischenstand", f"Alle {STUFE * mal} Lernrunden startet ein Auto mit",
                          "dem Netz von genau diesem Moment.", "So siehst du, was es schon kann."]
        else:
            zeichne_knopf("Weiter", "das fertige Netz fährt allein")
            anteil = {s: a.anteil() for s, a in gestartet}
            ganz = [s for s, a in gestartet if a.runde_fertig]
            if ganz and any(a.lebt for s, a in gestartet if s < ganz[0]):
                ganz = []   # ein frueheres Auto faehrt noch: die Zahl koennte noch kleiner werden
            unterwegs = any(a.lebt for _, a in gestartet)
            if weiter:
                beste = max(gestartet, key=lambda p: guete(p[1]))
                ganz = []
            zeilen = ["Was hast du gesehen?",
                      f"{'Vor dem Üben' if weiter else 'Ohne Lernen'}: {anteil[0] * 100:.0f} % der Strecke.",
                      f"Nach {EPOCHEN * mal} {'weiteren ' if weiter else ''}Lernrunden: "
                      + ("fährt noch …" if gestartet[-1][1].lebt else f"{anteil[EPOCHEN] * 100:.0f} %."),
                      f"Behalten: der Stand mit {beste[0] * mal} ({beste[1].anteil() * 100:.0f} %)." if weiter and not unterwegs
                      else f"Erste ganze Runde: mit {ganz[0] * mal} Lernrunden." if ganz
                      else ("Noch sind Autos unterwegs …" if unterwegs else "Keine ganze Runde."),
                      ]
            gezeigt = beste[1] if weiter else gestartet[-1][1]   # das Netz, das gleich faehrt
            if gezeigt.runde_fertig:
                zeilen += ["Das Netz speichert keine Strecke, nur was", "bei welchem Abstand zu tun ist. Das kann",
                           "auch in neuen Kurven klappen."]
            elif not gezeigt.lebt:
                zeilen += ["Es ahmt dich nach, aber nicht perfekt.", "Kleine Fehler führen in Situationen, die du",
                           "nie gezeigt hast. Die kannst du gleich üben."]
        zeilen_unten(zeilen)
        train.leiste(([("Enter", "weiter")] if fertig else []) + [("N", "Menü"), ("Esc", "Ende")])
        if not fertig or any(a.lebt for _, a in gestartet):
            train.spul_knoepfe()
        pygame.display.flip()
        train.uhr.tick(train.FPS)
    for stufe, a in gestartet:   # Weiter gedrueckt, waehrend noch Autos fahren: ohne Anzeige zu Ende rechnen
        while a.lebt and a.frames < train.MAX_FRAMES:
            a.schritt(*netze[stufe].aktiviere(a.messe_sensoren()))
    if weiter:   # den Zwischenstand behalten, der am weitesten kam (Stand 0 = das alte Netz)
        stufe, a = max(gestartet, key=lambda p: guete(p[1]))
        netz = netze[stufe]
        netz.unveraendert = stufe == 0
    else:
        a = gestartet[-1][1]
    netz.anteil = a.anteil()   # so weit kommt das fertige Netz (jede Fahrt mit demselben Netz verlaeuft gleich)
    netz.fehler = fehler
    return netz


# Fuer "Das hast du gelernt": was deine KI geschafft hat. daten: das letzte Netz und was es gekostet hat (duell.py)
ZULETZT = {"ergebnisse": [], "beispiele": 0, "fahrten": 0, "crashs": 0, "daten": None}


def ki_faehrt(netz, anzahl, verlauf=None, altes=None):
    """Schritt 4: Das gelernte Netz faehrt einmal allein, danach bleibt das Bild stehen. altes: das Netz von vor dem
    Ueben, faehrt blass mit. Gibt ("ueben", "zurueck" oder "vorfahren", Auto am Ende) zurueck."""
    train.klicks.clear()   # Klicks aus der Lernphase sollen nichts ausloesen
    train.sprung = False
    beste = getattr(netz, "anteil", 0.0)
    verlauf = verlauf if verlauf is not None else []
    vorher = verlauf[-3:]   # Ergebnisse der frueheren Lernrunden
    auto, geist = Auto(train.strecke), Auto(train.strecke) if altes else None
    nummern = kurven.finde(train.strecke)
    WUNSCH[0] = None
    while True:
        tasten = neue_tasten()
        gewaehlt = kurven.gedrueckt(tasten, nummern)
        if gewaehlt:   # Zahl getippt: genau diese Kurve neu ueben
            verlauf.append(beste)
            WUNSCH[0] = gewaehlt["start"]
            return "ueben", auto
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        neu_geklickt = any(NEU_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        fertig = not auto.lebt
        weiter = pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten or geklickt
        if auto.runde_fertig:   # Runde geschafft: Enter beendet die Station, ueben kann man trotzdem
            ueben, ende = pygame.K_k in tasten, weiter or pygame.K_e in tasten
        else:
            ueben, ende = weiter and fertig, pygame.K_e in tasten
        if fertig and (pygame.K_v in tasten or neu_geklickt):
            return "vorfahren", auto
        if ueben or ende:
            verlauf.append(beste)
            return "ueben" if ueben else "zurueck", auto
        if pygame.K_r in tasten and fertig:   # dieselbe Fahrt nochmal ansehen
            auto, geist = Auto(train.strecke), Auto(train.strecke) if altes else None
        schritte = train.SPULEN if train.spult() else 1
        if train.sprung:   # Z: bis zum Ende der Fahrt rechnen
            train.sprung, schritte = False, 10 ** 6
        while schritte and (auto.lebt or (geist and geist.lebt)):
            schritte -= 1
            if auto.lebt:
                auto.schritt(*netz.aktiviere(auto.messe_sensoren()))
            if geist and geist.lebt:
                geist.schritt(*altes.aktiviere(geist.messe_sensoren()))
        augen = auto.messe_sensoren() if auto.lebt else auto.sensoren
        aus = netz.aktiviere(augen)
        zeichne_strecke([], strahlen_von=auto)
        if geist:
            train.male_auto(geist, (190, 192, 200), 130)
        kurven.male(nummern)
        train.male_auto(auto, GOLD if auto.runde_fertig else grafik.ART_FARBEN[0])
        if fertig and not auto.runde_fertig:
            _kreuz(auto.x, auto.y, (240, 80, 70))
        titel_kasten("Die KI fährt allein", "Blass: so fuhr sie vor dem Üben." if geist else f"gelernt aus {anzahl} Beispielen von dir")
        x0, b = streifen("Die KI fährt", "Schritt 4 von 5: Hände weg, sie fährt allein")
        train.karte(x0, 92, b, 100, "Wie weit kommt die KI?")
        jetzt = beste if fertig else auto.anteil()
        train.schreibe_rechts(f"{jetzt * 100:.0f} %", x0 + b - 14, 94, train.font_zahl, GOLD)
        pygame.draw.rect(train.fenster, train.KANTE, (x0 + 16, 142, b - 32, 12), border_radius=6)
        pygame.draw.rect(train.fenster, GRUEN if jetzt >= 0.999 else GOLD, (x0 + 16, 142, int((b - 32) * jetzt), 12),
                         border_radius=6)
        schreibe(("Vorher: " + ",  ".join(f"{v * 100:.0f} %" for v in vorher)) if vorher
                 else "Erste Fahrt der KI", (x0 + 16, 162), train.font_klein, GRAU)
        zeichne_netz(netz, 204, augen, aus, h=232)
        if fertig and getattr(netz, "unveraendert", False) and auto.runde_fertig:
            zeichne_knopf("Was habe ich gelernt?", "oder K: eine Stelle üben")
            zeilen_unten(["Das konnte sie schon", "Kein neuer Stand war besser. Die KI",
                          "behält ihr altes Netz."])
        elif fertig and getattr(netz, "unveraendert", False):
            zeichne_knopf("Nochmal üben", "diesmal länger")
            zeilen_unten(["Kein neuer Stand kam weiter", "Die KI behält ihr altes Netz. Übe noch",
                          "einmal, auch aus schiefer Lage."])
        elif not fertig:
            zeilen_unten(["Was fährt da?", "Nur das Netz. Es hat deine Beispiele",
                          "gelernt und muss jetzt allein klarkommen."])
        elif auto.runde_fertig:
            zeichne_knopf("Was habe ich gelernt?", "oder K: eine Stelle üben")
            zeilen_unten(["Geschafft: eine ganze Runde!", "Sie lernt aus einzelnen Momenten, was",
                          "bei welchem Abstand zu tun ist.", "Der Moment vor einem Crash zählt nicht."])
        elif vorher and beste < vorher[-1] - 0.05:
            zeichne_knopf("Nochmal üben", "zeig ihr eine Stelle genauer")
            zeilen_unten(["Vorher fuhr sie besser", "Das kommt vor: Ändert man eine Stelle,",
                          "ändern sich alle Zahlen im Netz mit."])
        else:
            zeichne_knopf("Diese Kurve üben", "zeig ihr, wie es geht")
            zeilen_unten(["Hier ist sie gescheitert", "Vielleicht fehlen ihr gute Beispiele für",
                          "diese Stelle. Du kannst sie ihr zeigen:", "Du startest kurz davor oder wo du willst."])
        if fertig:
            r = NEU_KNOPF.move(train.strecke.breite, 0)
            ueber = r.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(train.fenster, train.KANTE if ueber else train.KARTE, r, border_radius=10)
            pygame.draw.rect(train.fenster, GOLD if ueber else train.KANTE, r, 2, border_radius=10)
            breite = train.taste_kaestchen("V", r.x + 16, r.y + 9)
            schreibe("Neu vorfahren, Zeit wählen", (r.x + 28 + breite, r.y + 11), train.font_klein, TEXT)
            if nummern:
                schreibe(f"Zahl 1 bis {len(nummern)} tippen: diese Kurve neu üben", (r.x + 6, r.bottom + 6), train.font_klein, GOLD)
        train.leiste(([("K", "Kurve üben") if auto.runde_fertig else ("Enter", "Kurve üben"), ("R", "nochmal ansehen")]
                      if fertig else []) + [("E", "Station beenden"), ("N", "Menü"), ("Esc", "Ende")])
        if not fertig:
            train.spul_knoepfe()
        pygame.display.flip()
        train.uhr.tick(train.FPS)


def spiele(namen=None, sekunden=120):
    """Ganzer Ablauf auf der aktuellen Strecke (oder namen laden). sekunden: so lange darf man vorfahren, auf der Uhr.
    Gibt "zurueck" (E) oder "vorfahren" (von vorn, mit neuer Zeitwahl) zurueck."""
    global _alter_haken
    if namen:
        train.lade_strecke(namen)
    _alter_haken = train.tastenhaken if train.tastenhaken is not _haken else _alter_haken
    train.tastenhaken = _haken
    train.REGLER_AKTIV = False   # hier lernt die KI aus Beispielen, nicht aus Belohnung: kein Schummeln
    train.legende_an = False   # Tasten setzt jeder Schritt selbst (fahren, lernen, KI faehrt)
    ZULETZT.update(ergebnisse=[], beispiele=0, fahrten=0, crashs=0, daten=None)   # nicht die Zahlen des vorigen Besuchers zeigen
    ORTE.clear()
    SAMEN[0] = random.SystemRandom().randrange(10 ** 6)
    try:
        X, Y, spur = [], [], []   # Beispiele sammeln sich ueber alle Fahrten und Korrekturen
        nummer = 1
        hinweis = ""
        while len(X) < MIN_BEISPIELE:
            fahre_selbst(X, Y, spur, nummer, hinweis, zeit=round(sekunden * train.FPS * ZEITLUPE))
            nummer += 1
            # z.B. nur eine Pfeiltaste gedrueckt gehalten: jede Fahrt endet sofort im Crash, alles wird
            # weggelassen (WEG_VOR_CRASH). Ohne Beispiele kann das Netz nichts lernen -> nochmal fahren.
            hinweis = "Zu wenige Beispiele! Bleib auf der Straße."
        import sortieren
        sortieren.zeige(X, Y, ORTE)   # Clustering: dieselben Lagen, aber ohne deine Tasten
        ergebnisse = ZULETZT["ergebnisse"] = []   # Ergebnis der KI nach jedem Lernen (auch fuer die Lektion)
        netz, geuebt = None, 0
        while True:
            ZULETZT["beispiele"] = len(X)
            altes, netz = netz, lerne(X, Y, spur, geuebt, netz)
            ZULETZT["daten"] = {"strecke": train.strecke, "netz": netz, "anzahl": len(X), "bilder": len(spur),
                                "fahrten": ZULETZT["fahrten"], "crashs": ZULETZT["crashs"], "X": X, "Y": Y, "spur": spur, "geuebt": geuebt}
            wahl, ende = ki_faehrt(netz, len(X), ergebnisse, altes)
            if wahl != "ueben":
                return wahl
            neu = 0
            while neu < MIN_BEISPIELE:
                nr = WUNSCH[0] if WUNSCH[0] is not None else waehle_start(ende)
                WUNSCH[0] = None
                if nr is None:   # zurueck: die Fahrt der KI nochmal zeigen
                    ergebnisse.pop()
                    wahl, ende = ki_faehrt(netz, len(X), ergebnisse, altes)
                    if wahl != "ueben":
                        return wahl
                    continue
                neu += uebe(nr, X, Y, spur, netz)
            geuebt += neu
    finally:
        train.tastenhaken = _alter_haken
        train.REGLER_AKTIV = True


if __name__ == "__main__":
    spiele()
