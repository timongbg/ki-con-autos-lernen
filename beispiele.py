"""Lernen aus Beispielen: Du faehrst selbst, ein kleines Netz lernt per Gradientenabstieg, dich nachzumachen.
Gegenstueck zur Evolution in train.py: dort lernen die Autos durch Ausprobieren, hier aus Beispielen.

Start:  python beispiele.py            (Strecke track2)
        python beispiele.py track1     (andere Strecke)
In start.py: Taste L im Training (auf derselben Strecke).

Ablauf:
  1. Selbst fahren:  A/D (oder Pfeil links/rechts) = lenken, W (hoch) = Gas, S (runter) = bremsen, Enter = fertig (sonst nach 30 s)
  2. Lernen:         das Netz lernt aus deinen Beispielen, man sieht die Fehlerkurve sinken
  3. KI faehrt:      das gelernte Netz faehrt allein.  W = nochmal fahren (mehr Beispiele), E = zurueck
"""
import math
import numpy as np
import pygame
import train
from train import schreibe, GOLD, GRUEN, ROT, TEXT, GRAU, DUNKEL
from sim import Auto, SENSOR_WINKEL, SENSOR_REICHWEITE

FAHRZEIT = 30 * train.FPS   # so viele Frames darf man pro Runde selbst fahren (30 s)
MIN_BEISPIELE = 120         # weniger als 2 s Fahrt: zu wenig zum Lernen
WEG_VOR_CRASH = 15          # die letzten Frames vor einem Crash sind schlechte Beispiele -> weglassen
GAS_NORMAL = -0.7           # ohne Taste: gemuetliches Tempo, ca. 2,8 px pro Frame (schneller war zu schwer)
LENK_SCHRITT = 0.3          # Lenkung folgt der Taste weich (0.2 war zu traege, 1.0 = sofort volle 6 Grad pro Frame)
VERSTECKT = 8               # Knoten in der versteckten Schicht: Netz 5 -> 8 -> 2
EPOCHEN = 1500              # so oft sieht das Netz alle Beispiele
EPOCHEN_PRO_BILD = 6        # 1500 / 6 = 250 Bilder = ca. 4 s Animation
LERNRATE = 0.03
BLAU = (80, 160, 255)
ZEITLUPE = 0.6   # Selbstfahren laeuft mit 60 % der Bilder pro Sekunde, sonst ist es zu schnell zum Lenken (die KI faehrt spaeter normal)

_tasten = []         # Tasten, die seit dem letzten Bild gedrueckt wurden (ausser Esc, F, S)
_alter_haken = None  # Tasten-Funktion von start.py (N, B, ...), die weiter funktionieren soll


def _haken(taste):
    _tasten.append(taste)
    if _alter_haken:
        _alter_haken(taste)   # start.py kann hier Weiter werfen (naechster Besucher usw.)


def neue_tasten():
    """Tasten abfragen und zurueckgeben, welche seit dem letzten Mal gedrueckt wurden."""
    _tasten.clear()
    train.verarbeite_tasten()
    return list(_tasten)


class Netz:
    """Kleines neuronales Netz mit fester Form (5 Augen -> 8 versteckt -> Lenken, Gas).
    Lernt mit Gradientenabstieg (Adam): Fehler ausrechnen, Ableitung nach jedem Gewicht (Backpropagation),
    jedes Gewicht ein kleines Stueck in die Richtung drehen, in der der Fehler kleiner wird."""

    def __init__(self):
        zufall = np.random.default_rng(0)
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
    f.fill((14, 14, 20))
    f.blit(train.hintergrund, (0, 0))
    if spur:
        for x, y in spur[::3]:
            pygame.draw.circle(f, BLAU, (int(x), int(y)), 2)
    if strahlen_von is not None:
        a = strahlen_von
        for rel, frei in zip(SENSOR_WINKEL, a.sensoren):
            w = math.radians(a.winkel + rel)
            ende = (a.x + math.cos(w) * frei * SENSOR_REICHWEITE, a.y + math.sin(w) * frei * SENSOR_REICHWEITE)
            pygame.draw.line(f, (240, 130, 20), (a.x, a.y), ende, 3)
    for a, farbe in autos:
        train.male_auto(a, farbe)


def titel_kasten(titel, zeile):
    train.hud_titel(titel, zeile)


def zeilen_unten(zeilen, erste_farbe=TEXT):
    x0 = train.strecke.breite + 20
    for i, zeile in enumerate(zeilen):
        schreibe(zeile, (x0, 694 - len(zeilen) * 21 + i * 21), train.font_klein, erste_farbe if i == 0 else GRAU)


def zeichne_netz(netz, y0, augen=None, aus=None):
    """Das Netz rechts im Fenster: Augen links, 8 versteckte Knoten, Lenken und Gas rechts.
    Linien gruen = verstaerkt, rot = bremst, dicker = wichtiger (wie beim Gehirn in train.py)."""
    x0, b, h = train.strecke.breite + 20, train.PANEL - 40, 220
    pygame.draw.rect(train.fenster, DUNKEL, (x0, y0, b, h), border_radius=8)
    spalten = [len(SENSOR_WINKEL), VERSTECKT, 2]
    xs = [x0 + 110, x0 + 185, x0 + 255]
    pos = [[(xs[s], y0 + 28 + (h - 36) * (j + 0.5) / n) for j in range(n)] for s, n in enumerate(spalten)]
    train.gehirn_spalten(x0, y0, xs[1], xs[2])
    for W, (links, rechts) in ((netz.W1, (pos[0], pos[1])), (netz.W2, (pos[1], pos[2]))):
        for i, p in enumerate(links):
            for j, q in enumerate(rechts):
                g = W[i, j]
                if abs(g) > 0.15:   # ganz schwache Verbindungen weglassen, sonst sieht man nichts
                    pygame.draw.line(train.fenster, GRUEN if g > 0 else ROT, p, q, int(1 + min(abs(g), 3)))
    namen = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
    for i, (px, py) in enumerate(pos[0]):
        frei = augen[i] if augen is not None else 0.5
        pygame.draw.circle(train.fenster, (int(60 + 80 * frei), int(70 + 100 * frei), int(120 + 135 * frei)),
                           (int(px), int(py)), 9)
        schreibe(namen[i], (x0 + 8, py - 9), train.font_klein, GRAU)
    for px, py in pos[1]:
        pygame.draw.circle(train.fenster, (230, 230, 230), (int(px), int(py)), 6)
    for i, (px, py) in enumerate(pos[2]):
        pygame.draw.circle(train.fenster, GOLD, (int(px), int(py)), 10)
        schreibe(["Lenken", "Gas"][i], (px + 14, py - 22), train.font_klein)
        if aus is not None:
            wert = max(-1.0, min(1.0, float(aus[i])))
            if i == 0:
                pygame.draw.line(train.fenster, GRAU, (px + 14, py + 4), (px + 64, py + 4), 2)
                pygame.draw.circle(train.fenster, GOLD, (int(px + 39 + 25 * wert), int(py + 4)), 5)
            else:
                pygame.draw.rect(train.fenster, GRAU, (px + 14, py, 50, 9), 1)
                pygame.draw.rect(train.fenster, GOLD, (px + 14, py, int(50 * (wert + 1) / 2), 9))
    train.gehirn_legende(x0, y0 + h + 6)


def zeichne_kurve(fehler, y0):
    """Fehlerkurve: wie anders lenkt die KI als du? Sinkt beim Lernen."""
    x0, b, h = train.strecke.breite + 20, train.PANEL - 40, 140
    pygame.draw.rect(train.fenster, DUNKEL, (x0, y0, b, h), border_radius=8)
    if len(fehler) > 1:
        oben = max(fehler[0], 1e-6)
        punkte = [(x0 + 10 + (b - 20) * i / EPOCHEN, y0 + h - 10 - (h - 20) * min(1, f / oben))
                  for i, f in enumerate(fehler)]
        pygame.draw.lines(train.fenster, GOLD, False, punkte, 3)
        schreibe(f"Fehler: {fehler[-1]:.3f}", (x0 + b - 130, y0 + 8), train.font_klein, GOLD)


# ---------- Die drei Schritte ----------

def lenken_und_gas(gedrueckt):
    """Tastenzustand -> (Lenkwunsch -1..1, Gas). A/D oder Pfeil links/rechts lenken, W/hoch Gas, S/runter bremst."""
    links = gedrueckt[pygame.K_a] or gedrueckt[pygame.K_LEFT]
    rechts = gedrueckt[pygame.K_d] or gedrueckt[pygame.K_RIGHT]
    vor = gedrueckt[pygame.K_w] or gedrueckt[pygame.K_UP]
    zurueck = gedrueckt[pygame.K_s] or gedrueckt[pygame.K_DOWN]
    gas = 1.0 if vor else (-1.0 if zurueck else GAS_NORMAL)
    return float(bool(rechts)) - float(bool(links)), gas


def fahre_selbst(X, Y, spur, nummer, hinweis=""):
    """Schritt 1: Besucher faehrt mit den Pfeiltasten. Jedes Bild wird ein Beispiel (Augen -> Lenken, Gas)."""
    auto = Auto(train.strecke)
    lenkung, frame = 0.0, 0
    fahrt = []   # Beispiele dieser Fahrt seit dem letzten Start (fuer WEG_VOR_CRASH)
    neu = 0
    while frame < FAHRZEIT:
        tasten = neue_tasten()
        enter = pygame.K_RETURN in tasten or pygame.K_KP_ENTER in tasten
        geklickt = any(FERTIG_KNOPF.move(train.strecke.breite, 0).collidepoint(p) for p in train.klicks)
        train.klicks.clear()
        if (enter or geklickt) and len(X) + len(fahrt) >= MIN_BEISPIELE:
            break
        gedrueckt = pygame.key.get_pressed()
        ziel, gas = lenken_und_gas(gedrueckt)
        lenkung += max(-LENK_SCHRITT, min(LENK_SCHRITT, ziel - lenkung))
        augen = auto.messe_sensoren()
        fahrt.append((augen, (lenkung, gas)))
        auto.schritt(lenkung, gas)
        spur.append((auto.x, auto.y))
        frame += 1
        if not auto.lebt:
            if not auto.runde_fertig:
                fahrt = fahrt[:-WEG_VOR_CRASH]   # kurz vor dem Crash: schlechte Beispiele
            for a, z in fahrt:
                X.append(a)
                Y.append(z)
            neu += len(fahrt)
            fahrt, auto, lenkung = [], Auto(train.strecke), 0.0
        zeichne_strecke([(auto, BLAU)], strahlen_von=auto)
        titel_kasten(f"Fahr selbst! ({nummer}. Fahrt)", "A D lenken    W Gas    S Bremse")
        x0 = train.strecke.breite + 20
        schreibe("Du bringst der KI das Fahren bei", (x0, 20), train.font)
        rest = 1 - frame / FAHRZEIT
        pygame.draw.rect(train.fenster, DUNKEL, (x0, 60, train.PANEL - 40, 20), border_radius=6)
        pygame.draw.rect(train.fenster, GOLD, (x0, 60, int((train.PANEL - 40) * rest), 20), border_radius=6)
        schreibe(f"noch {rest * FAHRZEIT / train.FPS:.0f} s", (x0, 88), train.font_klein, GRAU)
        schreibe(f"Beispiele gesammelt: {len(X) + len(fahrt)}", (x0, 112), train.font, GOLD)
        if hinweis:   # roter Kasten unter dem Titel (wie beim Schummel-Modus)
            kasten = pygame.Surface((470, 34), pygame.SRCALPHA)
            kasten.fill((120, 20, 20, 225))
            train.fenster.blit(kasten, (8, 70))
            schreibe(hinweis, (20, 76), train.font_klein)
        schreibe("Das sieht die KI von dir:", (x0, 166), train.font_klein, GRAU)
        zeichne_netz_eingabe(augen, lenkung, gas, 190)
        zeichne_fertig_knopf(len(X) + len(fahrt) >= MIN_BEISPIELE)
        zeilen_unten(["Jedes Bild ist ein Beispiel:", "was die Augen sehen (orange Strahlen)",
                      "und was du in dem Moment drückst.", "Crash? Kein Problem, es geht weiter.",
                      "Kurz vor dem Crash zählt nicht."])
        if train.hilfetext:
            schreibe(train.hilfetext, (20, 668), train.font_klein, GRAU)
        pygame.display.flip()
        if frame == 1:   # Beginn einer Fahrt: Startampel
            train.startampel()
        train.uhr.tick(max(5, int(train.FPS * ZEITLUPE)))   # Zeitlupe: weniger Bilder pro Sekunde
    for a, z in fahrt:   # letzte Fahrt (ohne Crash) auch behalten
        X.append(a)
        Y.append(z)


FERTIG_KNOPF = pygame.Rect(20, 404, 320, 58)   # im rechten Streifen (x relativ zum Streifen)


def zeichne_fertig_knopf(genug):
    """Grosser Knopf: genug gefahren, jetzt soll die KI aus den Beispielen lernen (Klick oder Enter)."""
    r = FERTIG_KNOPF.move(train.strecke.breite, 0)
    if genug:
        ueber = r.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(train.fenster, (200, 30, 50) if ueber else (160, 20, 40), r, border_radius=12)
        pygame.draw.rect(train.fenster, GOLD, r, 2, border_radius=12)
        schreibe("Fertig: KI lernen lassen", (r.x + 18, r.y + 8), train.font, TEXT)
        schreibe("klicken oder Enter", (r.x + 18, r.y + 34), train.font_klein, (240, 200, 200))
    else:
        pygame.draw.rect(train.fenster, DUNKEL, r, border_radius=12)
        schreibe("Fahr noch ein bisschen ...", (r.x + 18, r.y + 17), train.font, GRAU)


def zeichne_netz_eingabe(augen, lenkung, gas, y0):
    """Ein Beispiel als Tabelle: 5 Augen-Balken -> deine Lenkung und dein Gas."""
    x0 = train.strecke.breite + 20
    namen = ["links", "schräg links", "vorne", "schräg rechts", "rechts"]
    pygame.draw.rect(train.fenster, DUNKEL, (x0, y0, train.PANEL - 40, 200), border_radius=8)
    for i, (n, w) in enumerate(zip(namen, augen)):
        y = y0 + 12 + i * 26
        schreibe(n, (x0 + 10, y), train.font_klein, GRAU)
        pygame.draw.rect(train.fenster, (60, 110, 200), (x0 + 120, y + 3, int(80 * w), 14))
    schreibe("Du:", (x0 + 220, y0 + 12), train.font_klein)
    schreibe("Lenken", (x0 + 220, y0 + 44), train.font_klein, GRAU)
    pygame.draw.line(train.fenster, GRAU, (x0 + 220, y0 + 76), (x0 + 300, y0 + 76), 2)
    pygame.draw.circle(train.fenster, GOLD, (int(x0 + 260 + 40 * lenkung), y0 + 76), 6)
    schreibe("Gas", (x0 + 220, y0 + 100), train.font_klein, GRAU)
    pygame.draw.rect(train.fenster, GRAU, (x0 + 220, y0 + 126, 80, 12), 1)
    pygame.draw.rect(train.fenster, GOLD, (x0 + 220, y0 + 126, int(80 * (gas + 1) / 2), 12))


def lerne(X, Y, spur):
    """Schritt 2: Netz lernt per Gradientenabstieg aus den Beispielen. Live: Fehlerkurve und Netz."""
    netz = Netz()
    Xa, Ya = np.array(X), np.array(Y, float)
    fehler = []
    while len(fehler) < EPOCHEN:
        neue_tasten()
        for _ in range(EPOCHEN_PRO_BILD):
            fehler.append(netz.lerne(Xa, Ya))
        zeichne_strecke([], spur=spur)
        titel_kasten("Die KI lernt von dir ...", f"aus {len(X)} Beispielen (blau = deine Fahrt)")
        x0 = train.strecke.breite + 20
        schreibe("Wie anders lenkt die KI als du?", (x0, 20), train.font)
        zeichne_kurve(fehler, 56)
        schreibe(f"Lernrunde {len(fehler)} von {EPOCHEN}", (x0, 204), train.font_klein, GRAU)
        schreibe("Das Gehirn der KI (feste Form)", (x0, 236), train.font)
        zeichne_netz(netz, 268)
        zeilen_unten(["So lernt die KI (Gradientenabstieg):", "Sie vergleicht ihre Antwort mit deiner.",
                      "Dann dreht sie jede Zahl im Netz ein", "kleines Stück so, dass der Fehler",
                      "kleiner wird. Immer wieder."])
        pygame.display.flip()
        train.uhr.tick(train.FPS)
    netz.fehler = fehler
    return netz


def ki_faehrt(netz, anzahl):
    """Schritt 3: Das gelernte Netz faehrt allein, immer wieder. W = nochmal fahren, E = zurueck."""
    beste = 0.0
    while True:
        auto = Auto(train.strecke)
        pause = 0
        while True:
            tasten = neue_tasten()
            if pygame.K_w in tasten:
                return "nochmal"
            if pygame.K_e in tasten:
                return "zurueck"
            augen = auto.messe_sensoren()
            aus = netz.aktiviere(augen)
            if auto.lebt:
                auto.schritt(aus[0], aus[1])
                beste = max(beste, auto.anteil())
            else:
                pause += 1
                if pause > train.FPS:   # 1 s stehen lassen, dann von vorn
                    break
            zeichne_strecke([(auto, GOLD if auto.runde_fertig else (BLAU if auto.lebt else ROT))], strahlen_von=auto)
            titel_kasten("Die KI fährt allein", f"gelernt aus {anzahl} Beispielen von dir")
            x0, b = train.strecke.breite + 20, train.PANEL - 40
            schreibe("Wie weit kommt die KI?", (x0, 20), train.font)
            pygame.draw.rect(train.fenster, DUNKEL, (x0, 56, b, 34), border_radius=8)
            pygame.draw.rect(train.fenster, GRUEN if beste >= 0.999 else GOLD, (x0, 56, int(b * beste), 34),
                             border_radius=8)
            schreibe("ganze Runde geschafft!" if beste >= 0.999 else f"{beste * 100:.0f} % der Strecke",
                     (x0 + 10, 60), train.font, (20, 20, 20) if beste > 0.5 else TEXT)
            schreibe("Das Gehirn der KI", (x0, 106), train.font)
            zeichne_netz(netz, 138, augen, aus)
            schreibe("W = nochmal fahren (mehr Beispiele)", (x0, 392), train.font_klein, GOLD)
            schreibe("E = Mission beenden", (x0, 414), train.font_klein, GOLD)
            zeilen_unten(["Zwei Wege, wie KI lernt:", "Evolution: keine Beispiele, viele Versuche.",
                          "Hier: deine Beispiele, ein Lernlauf.", "Aber: Sie kann nur so gut fahren",
                          "wie deine Beispiele. Wo du nie warst,", "weiß sie nicht weiter."])
            if train.hilfetext:
                schreibe(train.hilfetext, (20, 668), train.font_klein, GRAU)
            pygame.display.flip()
            train.uhr.tick(train.FPS)


def spiele(namen=None):
    """Ganzer Ablauf auf der aktuellen Strecke (oder namen laden). Kehrt zurueck, wenn jemand E drueckt."""
    global _alter_haken
    if namen:
        train.lade_strecke(namen)
    _alter_haken = train.tastenhaken if train.tastenhaken is not _haken else _alter_haken
    train.tastenhaken = _haken
    train.REGLER_AKTIV = False   # hier lernt die KI aus Beispielen, nicht aus Belohnung: kein Schummeln
    train.hilfetext = "E Mission beenden   N Menü   F Vollbild   Esc Ende"
    try:
        X, Y, spur = [], [], []   # Beispiele sammeln sich ueber alle Fahrten (W = mehr Beispiele)
        nummer = 1
        hinweis = ""
        while True:
            fahre_selbst(X, Y, spur, nummer, hinweis)
            nummer += 1
            if len(X) < MIN_BEISPIELE:
                # z.B. nur eine Pfeiltaste gedrueckt gehalten: jede Fahrt endet sofort im Crash, alles wird
                # weggelassen (WEG_VOR_CRASH). Ohne Beispiele kann das Netz nichts lernen -> nochmal fahren.
                hinweis = "Zu wenige Beispiele! Bleib auf der Straße."
                continue
            hinweis = ""
            netz = lerne(X, Y, spur)
            if ki_faehrt(netz, len(X)) == "zurueck":
                return
    finally:
        train.tastenhaken = _alter_haken
        train.REGLER_AKTIV = True


if __name__ == "__main__":
    spiele()
