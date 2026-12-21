"""Gefuehrtes Spiel fuer Besucher: "Wie lernt eine KI?" in drei Missionen.

  1  Ohne Trainingsdaten:  Strecke malen/scannen, 50 Autos lernen durch Ausprobieren (Evolution, train.py)
  2  Mit Trainingsdaten:   Besucher faehrt vor, ein Netz macht ihn nach (beispiele.py)
  3  Wo KI scheitert:      Schummel-Belohnung (train.py) oder Augen zuhalten (augen.py)

Jede Mission beginnt mit einer kurzen Erklaerung und endet mit "Das hast du gelernt".
Hier stehen nur die Bildschirme (Menue, Einfuehrung, Lektion); den Ablauf steuert start.py.
Bedienung: mit der Maus klicken oder die Taste, die auf dem Knopf steht.
"""
import math
import sys

import neat
import pygame

import grafik
import train
from train import schreibe, GOLD, ROT, TEXT, GRAU
from sim import Auto

FACH = (120, 170, 255)   # Fachbegriffe: klein und blau, fuer alle, die es genauer wissen wollen

MISSIONEN = {
    1: {"titel": "Ohne Trainingsdaten",
        "kurz": ["Du malst eine Strecke.", "50 Autos probieren aus,", "wie man fährt.", "Niemand zeigt es ihnen."],
        "fach": "Neuroevolution (NEAT)"},
    2: {"titel": "Mit Trainingsdaten",
        "kurz": ["Du fährst vor.", "Eine KI schaut dir zu", "und macht dich nach.", "Dann korrigierst du sie."],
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
        "Wenn es Fehler macht: Lenk mit und zeig ihm, was richtig ist.",
        "",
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
        ["Das Lernen selbst dauert nur Sekunden, aber jemand muss vorfahren.",
         "Sie wird nur so gut wie ihre Beispiele, meist sogar etwas schlechter.",
         "Wo du nie gefahren bist, weiß sie nicht weiter. Mitlenken hilft genau dort."],
        "Fachbegriffe: überwachtes Lernen, Imitationslernen. Mitlenken heißt in der Forschung DAgger."),
    3: ("Eine KI lernt, was belohnt wird, nicht was gemeint ist.",
        ["Beim Schummeln kriechen die Autos: langsam fahren ist am sichersten.",
         "Und weil das Gehirn so klein ist, kann man nachprüfen,",
         "welches Auge es wirklich braucht."],
        "Fachbegriffe: Reward Hacking, erklärbare KI."),
}


# Erst tippen, dann ausprobieren (Predict-Observe-Explain, White & Gunstone 1992; "Predict" in PRIMM):
# Wer vorher eine Vermutung abgibt, schaut genauer hin und merkt, wenn die KI ihn ueberrascht.
TIPP_FRAGEN = {
    "schummeln": ("Punkte gibt es gleich nur noch fürs Nicht-Crashen.", "Was lernen die Autos dann?",
                  ["Schneller fahren", "Ganz langsam kriechen", "Im Kreis fahren"]),
    "augen": ("Du hältst dem besten Auto gleich ein Auge zu.", "Was passiert dann?",
              ["Es fährt weiter wie vorher", "Es fährt etwas schlechter", "Es crasht bald"]),
}
TIPP = {}   # letzter Tipp je Mission, wird in der Lektion gezeigt


class DekoRennen:
    """Hintergrund fuer das Menue: das beste gespeicherte Auto faehrt ein paar Runden auf der aktuellen Strecke."""

    def __init__(self, anzahl=4, abstand=45):
        import augen   # erst hier, damit missionen.py ohne Fenster importierbar bleibt
        genom, config = augen.lade_netz()
        self.netz = neat.nn.FeedForwardNetwork.create(genom, config) if genom else None
        self.autos, self.anzahl, self.abstand, self.bild = [], anzahl, abstand, 0

    def zeichne(self):
        f = train.fenster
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
                    train.male_auto(a, grafik.ART_FARBEN[i % len(grafik.ART_FARBEN)])
            finally:
                train.fenster = alt
        # Strecke fuellt das ganze Fenster (etwas vergroessert), abgedunkelt, damit die Karten gut lesbar sind
        faktor = max(f.get_width() / buehne.get_width(), f.get_height() / buehne.get_height())
        gross = pygame.transform.smoothscale(buehne, (int(buehne.get_width() * faktor),
                                                      int(buehne.get_height() * faktor)))
        f.blit(gross, ((f.get_width() - gross.get_width()) // 2, (f.get_height() - gross.get_height()) // 2))
        self.bild += 1
        schleier = pygame.Surface(f.get_size(), pygame.SRCALPHA)
        schleier.fill((10, 10, 16, 165))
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
            _male_knopf(k, k.rect.collidepoint(maus))
        if bild < 8:   # sanft einblenden statt hart umschalten
            schwarz = pygame.Surface(train.fenster.get_size(), pygame.SRCALPHA)
            schwarz.fill((0, 0, 0, int(255 * (1 - bild / 8))))
            train.fenster.blit(schwarz, (0, 0))
        bild += 1
        pygame.display.flip()
        uhr.tick(60 if _deko else 30)


def _male_knopf(k, ueber):
    """Knopf: rot (wie auf dem Poster), Taste als Kaestchen vor dem Text. Unter der Maus heller mit goldenem Rand."""
    zurueck = k.taste == pygame.K_BACKSPACE
    grund = (54, 56, 70) if zurueck else train.AKZENT
    if ueber:
        grund = tuple(min(255, int(c * 1.25 + 12)) for c in grund)
    pygame.draw.rect(train.fenster, grund, k.rect, border_radius=10)
    if ueber:
        pygame.draw.rect(train.fenster, GOLD, k.rect, 2, border_radius=10)
    schrift = train.font if k.gross else train.font_klein
    taste = _tastenname(k.taste)
    tb = max(26, train.font_taste.size(taste)[0] + 14)
    breite = tb + 12 + schrift.size(k.text)[0]
    x = k.rect.centerx - breite // 2
    train.taste_kaestchen(taste, x, k.rect.centery - 14)
    schreibe(k.text, (x + tb + 12, k.rect.centery - schrift.get_height() // 2), schrift, TEXT)


def _mittig(text, y, schrift, farbe=TEXT):
    b = schrift.size(text)[0]
    schreibe(text, ((train.fenster.get_width() - b) // 2, y), schrift, farbe)


def _kopf(titel, unterzeile=None, farbe=TEXT):
    """Ueberschrift oben: roter Balken, grosser Titel, darunter eine Zeile."""
    f = train.fenster
    pygame.draw.rect(f, train.AKZENT, (0, 0, f.get_width(), 6))
    _mittig(titel, 34, train.font_titelseite, farbe)
    if unterzeile:
        _mittig(unterzeile, 34 + train.font_titelseite.get_height() + 2, train.font, GRAU)


def _symbol(nummer, mitte, faktor=2.2):
    """Kleines Bild fuer jede Mission, mit den echten Autos aus dem Spiel (vergroessert)."""
    x, y = mitte
    k = faktor
    if nummer == 1:   # viele Autos (eine Population), verschiedene Familien
        for i in range(5):
            train.male_auto_gross(x - 30 * k + i * 15 * k, y + ((i % 2) * 6 - 3) * k, -20 + i * 10,
                                  grafik.ART_FARBEN[[0, 1, 0, 2, 3][i]], k)
    elif nummer == 2:   # du faehrst vor (blau), die KI faehrt hinterher (orange) auf deiner Spur
        spur = [(x - 44 * k, y + 8 * k), (x - 18 * k, y - 2 * k), (x + 12 * k, y + 3 * k), (x + 40 * k, y - 6 * k)]
        for i in range(len(spur) - 1):
            pygame.draw.line(train.fenster, (80, 160, 255), spur[i], spur[i + 1], 3)
        train.male_auto_gross(x + 26 * k, y - 2 * k, -14, (80, 160, 255), k)
        train.male_auto_gross(x - 18 * k, y - 2 * k, -8, grafik.ART_FARBEN[0], k)
    else:   # ein Auto mit 5 Augen, eines davon zugehalten
        fuss = (x, y + 14 * k)
        for nr, winkel in enumerate((-90, -45, 0, 45, 90)):
            w = math.radians(winkel - 90)
            laenge = 28 * k if nr != 1 else 16 * k
            ende = (fuss[0] + math.cos(w) * laenge, fuss[1] + math.sin(w) * laenge * 0.8)
            pygame.draw.line(train.fenster, train.STRAHL if nr != 1 else (120, 60, 70), fuss, ende, 3)
            pygame.draw.circle(train.fenster, train.STRAHL if nr != 1 else (120, 60, 70), (int(ende[0]), int(ende[1])), 4)
        w = math.radians(-45 - 90)
        e = (fuss[0] + math.cos(w) * 20 * k, fuss[1] + math.sin(w) * 16 * k)
        pygame.draw.line(train.fenster, ROT, (e[0] - 9, e[1] - 9), (e[0] + 9, e[1] + 9), 5)
        pygame.draw.line(train.fenster, ROT, (e[0] - 9, e[1] + 9), (e[0] + 9, e[1] - 9), 5)
        train.male_auto_gross(fuss[0], fuss[1], -90, grafik.ART_FARBEN[0], k)


def menue():
    """Startbildschirm mit den drei Missionen. Gibt 1, 2 oder 3 zurueck."""
    breite = train.fenster.get_width()
    kb, kh, abstand = 400, 400, 28
    x0 = (breite - 3 * kb - 2 * abstand) // 2
    karten = {n: pygame.Rect(x0 + (n - 1) * (kb + abstand), 196, kb, kh) for n in MISSIONEN}
    knoepfe = [Knopf("Los", pygame.K_1 + n - 1, n, (r.x + 24, r.bottom - 72, r.w - 48, 50), gross=True)
               for n, r in karten.items()]

    global _deko
    if _deko is None:
        _deko = DekoRennen()

    def zeichne(maus):
        f = train.fenster
        _deko.zeichne()
        _kopf("WIE LERNT EINE KI?", "Probier es selbst aus: Wähle eine Mission.")
        for n, r in karten.items():
            m = MISSIONEN[n]
            ueber = r.collidepoint(maus)
            karte = pygame.Surface(r.size, pygame.SRCALPHA)
            pygame.draw.rect(karte, (34, 36, 48, 245) if ueber else (22, 24, 32, 238), karte.get_rect(), border_radius=14)
            f.blit(karte, r.topleft)
            pygame.draw.rect(f, train.AKZENT, (r.x, r.y, r.w, 6), border_top_left_radius=14, border_top_right_radius=14)
            schreibe(f"0{n}", (r.x + 22, r.y + 14), train.font_gross, (235, 70, 90))
            schreibe(m["titel"].upper(), (r.x + 96, r.y + 26), train.font_hud, TEXT)
            _symbol(n, (r.centerx, r.y + 118), 2.0)
            for i, z in enumerate(m["kurz"]):
                schreibe(z, (r.x + 28, r.y + 172 + i * 28), train.font, (225, 226, 234))
            schreibe(m["fach"], (r.x + 28, r.bottom - 106), train.font_klein, FACH)
        _mittig("Ohne Daten oder mit Daten: zwei Wege, wie eine KI lernen kann.", 622, train.font, (210, 212, 224))
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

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
    kb, abstand = 270, 22
    x0 = (breite - len(wahl) * kb - (len(wahl) - 1) * abstand) // 2
    knoepfe = [Knopf(t, k, w, (x0 + i * (kb + abstand), 556, kb, 64), gross=True) for i, (t, k, w) in enumerate(wahl)]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (24, 636, 190, 48)))

    def zeichne(maus):
        f = train.fenster
        f.fill(train.HG)
        _kopf(f"MISSION {mission}: {MISSIONEN[mission]['titel'].upper()}")
        zeilen = EINFUEHRUNG[mission]
        hoehe = 150 + len(zeilen) * 34 + 50
        pygame.draw.rect(f, train.KARTE, (150, 140, breite - 300, hoehe), border_radius=16)
        _symbol(mission, (breite // 2, 196))
        for i, z in enumerate(zeilen):
            _mittig(z, 262 + i * 34, train.font, GOLD if z.endswith("?") else TEXT)
        _mittig(EINFUEHRUNG_FACH[mission], 140 + hoehe - 40, train.font_klein, FACH)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def tipp(art):
    """Vor dem Ausprobieren: Besucher tippt, was passieren wird. Gibt "weiter" oder "menue" (zurueck) zurueck."""
    satz, frage, antworten = TIPP_FRAGEN[art]
    breite = train.fenster.get_width()
    kb, abstand = 330, 22
    x0 = (breite - 3 * kb - 2 * abstand) // 2
    knoepfe = [Knopf(t, pygame.K_1 + i, i, (x0 + i * (kb + abstand), 432, kb, 64), gross=True)
               for i, t in enumerate(antworten)]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (24, 636, 190, 48)))

    def zeichne(maus):
        f = train.fenster
        f.fill(train.HG)
        _kopf("ERST TIPPEN, DANN AUSPROBIEREN")
        pygame.draw.rect(f, train.KARTE, (150, 150, breite - 300, 250), border_radius=16)
        _symbol(3, (breite // 2, 210))
        _mittig(satz, 282, train.font, TEXT)
        _mittig(frage, 322, train.font_gross, GOLD)
        _mittig("Falsch tippen ist okay. Am Ende siehst du deinen Tipp nochmal.", 516, train.font_klein, GRAU)
        train.leiste([("1 2 3", "tippen"), ("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    wahl = _warte(zeichne, knoepfe)
    if wahl == "menue":
        return "menue"
    TIPP[3] = antworten[wahl]
    return "weiter"


def lektion(mission):
    """Ende einer Mission: "Das hast du gelernt" in einem Satz, dann zurueck ins Menue."""
    satz, zeilen, fach = LEKTION[mission]
    breite = train.fenster.get_width()
    knoepfe = [Knopf("Zum Menü", pygame.K_RETURN, "menue", (breite // 2 - 140, 560, 280, 64), gross=True)]

    def zeichne(maus):
        f = train.fenster
        f.fill(train.HG)
        _kopf("DAS HAST DU GELERNT", None, (235, 70, 90))
        pygame.draw.rect(f, train.KARTE, (150, 150, breite - 300, 370), border_radius=16)
        _mittig(satz, 172, train.font_gross, GOLD)
        _symbol(mission, (breite // 2, 284))
        for i, z in enumerate(zeilen):
            _mittig(z, 350 + i * 38, train.font, TEXT)
        _mittig(fach, 482, train.font_klein, FACH)
        if getippt:
            _mittig(f"Dein Tipp vorher: „{getippt}“. Passt das zu dem, was du gesehen hast?", 528,
                    train.font_klein, GOLD)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    getippt = TIPP.pop(mission, None)
    return _warte(zeichne, knoepfe)
