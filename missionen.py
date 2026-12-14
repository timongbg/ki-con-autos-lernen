"""Gefuehrtes Spiel fuer Besucher: "Wie lernt eine KI?" in drei Missionen.

  1  Ohne Trainingsdaten:  Strecke malen/scannen, 50 Autos lernen durch Ausprobieren (Evolution, train.py)
  2  Mit Trainingsdaten:   Besucher faehrt vor, ein Netz macht ihn nach (beispiele.py)
  3  Wo KI scheitert:      Schummel-Belohnung (train.py) oder Augen zuhalten (augen.py)

Jede Mission beginnt mit einer kurzen Erklaerung und endet mit "Das hast du gelernt".
Hier stehen nur die Bildschirme (Menue, Einfuehrung, Lektion); den Ablauf steuert start.py.
Bedienung: mit der Maus klicken oder die Taste, die auf dem Knopf steht.
"""
import sys

import neat
import pygame

import train
from train import schreibe, GOLD, TEXT, GRAU, DUNKEL
from sim import Auto

HINTERGRUND = (14, 14, 20)
KARTE = (28, 28, 40)
KARTE_HELL = (44, 44, 62)
FACH = (120, 170, 255)   # Fachbegriffe: klein und blau, fuer alle, die es genauer wissen wollen

MISSIONEN = {
    1: {"titel": "Ohne Trainingsdaten",
        "kurz": ["Du malst eine Strecke.", "50 Autos probieren aus,", "wie man fährt.", "Niemand zeigt es ihnen."],
        "fach": "Neuroevolution (NEAT)"},
    2: {"titel": "Mit Trainingsdaten",
        "kurz": ["Du fährst vor.", "Eine KI schaut dir zu", "und macht dich nach."],
        "fach": "Überwachtes Lernen"},
    3: {"titel": "Wo KI scheitert",
        "kurz": ["Schummle bei der Belohnung", "oder halte einem Auto", "ein Auge zu.", "Was passiert dann?"],
        "fach": "Reward Hacking, Sensoren"},
}

EINFUEHRUNG = {
    1: ["Jedes Auto hat 5 Augen und ein kleines Gehirn.",
        "Am Anfang ist das Gehirn zufällig: die Autos fahren gegen die Wand.",
        "Die besten Autos bekommen Kinder, die ein bisschen anders sind.",
        "Versuch für Versuch kommen sie weiter. Ganz ohne Beispiele.",
        "",
        "Wo sollen sie fahren?"],
    2: ["Jetzt bist du der Lehrer: Du fährst 30 Sekunden mit W A S D.",
        "Jeder Moment wird ein Beispiel: was die Augen sehen und was du drückst.",
        "Daraus lernt ein Netz, dich nachzumachen. Dann fährt es allein.",
        "Tipp: Fahr sauber. Die KI lernt auch deine Fehler mit."],
    3: ["Eine KI lernt genau das, wofür sie Punkte bekommt.",
        "",
        "Schummeln: Punkte gibt es nur noch fürs Nicht-Crashen. Was lernen die Autos?",
        "Augen zuhalten: Schalte beim besten Auto einzelne Augen ab. Fährt es noch?"],
}
EINFUEHRUNG_FACH = {
    1: "Augen = 5 Abstandssensoren,  Gehirn = neuronales Netz (Eingaben: Abstände, Ausgaben: Lenken und Gas)",
    2: "Das Netz (5-8-2 Neuronen) lernt per Gradientenabstieg (Backpropagation) aus deinen Beispielen",
    3: "Reward Hacking: die KI nutzt eine schlecht gewählte Belohnung aus",
}

LEKTION = {
    1: ("Eine KI kann ohne Trainingsdaten lernen.",
        ["Sie braucht nur ein Ziel (möglichst weit kommen) und viele Versuche.",
         "Die Evolution behält, was funktioniert, und probiert Neues aus.",
         "So lernt sie sogar Strecken, die es vorher nie gab."],
        "Fachbegriff: Neuroevolution (hier NEAT). Netze werden nicht trainiert, sondern gezüchtet."),
    2: ("Eine KI kann aus Beispielen lernen.",
        ["Mit Beispielen geht es schnell: ein paar Sekunden statt vieler Versuche.",
         "Aber sie wird nur so gut wie ihre Beispiele, nicht besser.",
         "Wo du nie gefahren bist, weiß sie nicht weiter."],
        "Fachbegriff: überwachtes Lernen. Fast alle KI heute lernt so, aus sehr vielen Beispielen."),
    3: ("Eine KI lernt, was belohnt wird, nicht was gemeint ist.",
        ["Beim Schummeln kriechen die Autos: langsam fahren ist am sichersten.",
         "Und weil das Gehirn so klein ist, kann man nachprüfen,",
         "welches Auge es wirklich braucht."],
        "Fachbegriffe: Reward Hacking, erklärbare KI."),
}


class DekoRennen:
    """Hintergrund fuer das Menue: das beste gespeicherte Auto faehrt ein paar Runden auf der aktuellen Strecke."""

    def __init__(self, anzahl=4, abstand=45):
        import augen   # erst hier, damit missionen.py ohne Fenster importierbar bleibt
        genom, config = augen.lade_netz()
        self.netz = neat.nn.FeedForwardNetwork.create(genom, config) if genom else None
        self.autos, self.anzahl, self.abstand, self.bild = [], anzahl, abstand, 0

    def zeichne(self):
        f = train.fenster
        f.fill((30, 82, 38))   # Rasen auch links und rechts neben der Strecke
        buehne = train.hintergrund.copy()
        if self.netz:
            if len(self.autos) < self.anzahl and self.bild % self.abstand == 0:
                self.autos.append(Auto(train.strecke))
            alt, train.fenster = train.fenster, buehne   # male_auto zeichnet ins Fenster: kurz umlenken
            try:
                for i, a in enumerate(self.autos):
                    train.steuere(a, self.netz)
                    if not a.lebt or a.runde_fertig or a.frames > 1500:
                        self.autos[i] = a = Auto(train.strecke)   # neue Runde
                    train.male_auto(a, GOLD if i == 0 else train.AUTO_GRUEN)
            finally:
                train.fenster = alt
        f.blit(buehne, ((f.get_width() - buehne.get_width()) // 2, 0))
        self.bild += 1
        schleier = pygame.Surface(f.get_size(), pygame.SRCALPHA)
        schleier.fill((10, 10, 16, 175))   # abdunkeln, damit die Karten gut lesbar sind
        f.blit(schleier, (0, 0))


_deko = None


class Knopf:
    def __init__(self, text, taste, wert, rect, gross=False):
        self.text, self.taste, self.wert, self.rect, self.gross = text, taste, wert, pygame.Rect(rect), gross


def _tastenname(taste):
    return {pygame.K_RETURN: "Enter", pygame.K_SPACE: "Leertaste", pygame.K_BACKSPACE: "Rück"}.get(
        taste, pygame.key.name(taste).upper())


def _warte(zeichne, knoepfe):
    """Bildschirm zeigen, bis ein Knopf geklickt oder seine Taste gedrueckt wird. Gibt dessen Wert zurueck."""
    uhr = pygame.time.Clock()
    bild = 0
    while True:
        maus = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
            elif e.type == pygame.KEYDOWN:
                for k in knoepfe:
                    if e.key == k.taste or (k.taste == pygame.K_RETURN and e.key == pygame.K_KP_ENTER):
                        return k.wert
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for k in knoepfe:
                    if k.rect.collidepoint(e.pos):
                        return k.wert
        zeichne(maus)
        for k in knoepfe:
            ueber = k.rect.collidepoint(maus)
            pygame.draw.rect(train.fenster, (200, 30, 50) if ueber else (150, 20, 40), k.rect, border_radius=12)
            pygame.draw.rect(train.fenster, GOLD if ueber else (230, 80, 90), k.rect, 2, border_radius=12)
            schrift = train.font if k.gross else train.font_klein
            taste = _tastenname(k.taste)
            breite = schrift.size(k.text)[0] + 14 + train.font_klein.size(taste)[0] + 12
            x = k.rect.centerx - breite // 2
            y = k.rect.centery - schrift.get_height() // 2
            # Taste als kleines Kaestchen vor dem Text
            tb = train.font_klein.size(taste)[0] + 12
            pygame.draw.rect(train.fenster, (250, 250, 250), (x, k.rect.centery - 12, tb, 24), border_radius=5)
            schreibe(taste, (x + 6, k.rect.centery - 10), train.font_klein, (20, 20, 20))
            schreibe(k.text, (x + tb + 14, y), schrift, TEXT)
        if bild < 8:   # sanft einblenden statt hart umschalten
            schwarz = pygame.Surface(train.fenster.get_size(), pygame.SRCALPHA)
            schwarz.fill((0, 0, 0, int(255 * (1 - bild / 8))))
            train.fenster.blit(schwarz, (0, 0))
        bild += 1
        pygame.display.flip()
        uhr.tick(60 if _deko else 30)


def _rennstreifen(y):
    """Schachbrett-Streifen wie an der Ziellinie (Deko oben und unten)."""
    breite = train.fenster.get_width()
    for i in range(0, breite, 16):
        for j in range(2):
            farbe = (240, 240, 240) if (i // 16 + j) % 2 == 0 else (20, 20, 20)
            pygame.draw.rect(train.fenster, farbe, (i, y + j * 8, 16, 8))


def _mittig(text, y, schrift, farbe=TEXT):
    b = schrift.size(text)[0]
    schreibe(text, ((train.fenster.get_width() - b) // 2, y), schrift, farbe)


def menue():
    """Startbildschirm mit den drei Missionen. Gibt 1, 2 oder 3 zurueck."""
    breite = train.fenster.get_width()
    kb, kh, abstand = 400, 330, 30
    x0 = (breite - 3 * kb - 2 * abstand) // 2
    karten = {n: pygame.Rect(x0 + (n - 1) * (kb + abstand), 190, kb, kh) for n in MISSIONEN}
    knoepfe = [Knopf("Los", pygame.K_1 + n - 1, n, (r.x + 110, r.bottom - 66, 180, 46), gross=True)
               for n, r in karten.items()]

    global _deko
    if _deko is None:
        _deko = DekoRennen()

    def zeichne(maus):
        f = train.fenster
        _deko.zeichne()
        _rennstreifen(0)
        _mittig("WIE LERNT EINE KI?", 40, train.font_gross)
        _mittig("Probier es selbst aus: Wähle eine Mission.", 110, train.font, GRAU)
        for n, r in karten.items():
            m = MISSIONEN[n]
            pygame.draw.rect(f, KARTE_HELL if r.collidepoint(maus) else KARTE, r, border_radius=16)
            pygame.draw.rect(f, (200, 30, 50), (r.x, r.y, r.w, 8), border_top_left_radius=16, border_top_right_radius=16)
            schreibe(str(n), (r.x + 24, r.y + 22), train.font_gross, (230, 80, 90))
            schreibe(m["titel"], (r.x + 70, r.y + 36), train.font, GOLD)
            for i, z in enumerate(m["kurz"]):
                schreibe(z, (r.x + 28, r.y + 104 + i * 30), train.font, TEXT)
            schreibe(m["fach"], (r.x + 28, r.bottom - 100), train.font_klein, FACH)
        _mittig("Ohne Daten oder mit Daten: zwei Wege, wie eine KI lernen kann.", 560, train.font, GRAU)
        schreibe("F = Vollbild    Esc = Ende", (20, train.fenster.get_height() - 44), train.font_klein, GRAU)
        _rennstreifen(train.fenster.get_height() - 16)

    return _warte(zeichne, knoepfe)


def einfuehrung(mission, hat_strecke, hat_kamera):
    """Erklaerung der Mission und Auswahl, wie es weitergeht. Gibt zurueck:
    "malen", "backup", "scan", "weiter" (letzte Strecke), "schummeln", "augen" oder "menue"."""
    breite = train.fenster.get_width()
    if mission == 3:
        wahl = [("Schummeln", pygame.K_c, "schummeln"), ("Augen zuhalten", pygame.K_g, "augen")]
    else:
        wahl = [("Strecke malen", pygame.K_m, "malen"), ("Fertige Strecke", pygame.K_b, "backup")]
        if hat_kamera:
            wahl.append(("Papier scannen", pygame.K_SPACE, "scan"))
        if hat_strecke:
            wahl.insert(0, ("Letzte Strecke", pygame.K_RETURN, "weiter"))
    kb, abstand = 250, 24
    x0 = (breite - len(wahl) * kb - (len(wahl) - 1) * abstand) // 2
    knoepfe = [Knopf(t, k, w, (x0 + i * (kb + abstand), 470, kb, 60), gross=True) for i, (t, k, w) in enumerate(wahl)]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (20, 610, 170, 44)))

    def zeichne(maus):
        f = train.fenster
        f.fill(HINTERGRUND)
        _rennstreifen(0)
        _mittig(f"MISSION {mission}: {MISSIONEN[mission]['titel'].upper()}", 50, train.font_gross)
        pygame.draw.rect(f, KARTE, (140, 130, breite - 280, 300), border_radius=16)
        for i, z in enumerate(EINFUEHRUNG[mission]):
            _mittig(z, 150 + i * 38, train.font, GOLD if z.endswith("?") and mission == 1 else TEXT)
        _mittig(EINFUEHRUNG_FACH[mission], 395, train.font_klein, FACH)
        _rennstreifen(train.fenster.get_height() - 16)

    return _warte(zeichne, knoepfe)


def lektion(mission):
    """Ende einer Mission: "Das hast du gelernt" in einem Satz, dann zurueck ins Menue."""
    satz, zeilen, fach = LEKTION[mission]
    breite = train.fenster.get_width()
    knoepfe = [Knopf("Zum Menü", pygame.K_RETURN, "menue", (breite // 2 - 130, 520, 260, 60), gross=True)]

    def zeichne(maus):
        f = train.fenster
        f.fill(HINTERGRUND)
        _rennstreifen(0)
        _mittig("DAS HAST DU GELERNT", 50, train.font, (230, 80, 90))
        _mittig(satz, 110, train.font_gross, GOLD)
        pygame.draw.rect(f, KARTE, (140, 200, breite - 280, 270), border_radius=16)
        for i, z in enumerate(zeilen):
            _mittig(z, 230 + i * 44, train.font, TEXT)
        _mittig(fach, 420, train.font_klein, FACH)
        _rennstreifen(train.fenster.get_height() - 16)

    return _warte(zeichne, knoepfe)
