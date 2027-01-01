"""Gefuehrtes Spiel fuer Besucher: "Wie lernt eine KI?" in drei Stationen.

  1  Ohne Beispiele:      Strecke malen/scannen, 50 Autos lernen durch Ausprobieren (Evolution, train.py)
  2  Mit Beispielen:      Besucher faehrt vor, die KI sortiert die Lagen (sortieren.py), ein Netz macht ihn nach (beispiele.py)
  3  Wo KI scheitert:      vier Experimente zum Tippen und Zusehen (experimente.py)
  4  Duell:                Ausprobieren (1) gegen Nachmachen (2) auf derselben Strecke (duell.py), abschaltbar

Jede Station beginnt mit einer kurzen Erklaerung und endet mit "Das hast du gelernt".
Hier stehen nur die Bildschirme (Menue, Einfuehrung, Lektion); den Ablauf steuert start.py.
Bedienung: mit der Maus klicken oder die Taste, die auf dem Knopf steht.
"""
import sys

import neat
import pygame

import einstellungen
import grafik
import train
from train import schreibe, GOLD, TEXT, GRAU
from sim import Auto

FACH = (120, 170, 255)   # Fachbegriffe: klein und blau, fuer alle, die es genauer wissen wollen

STATIONEN = {
    1: {"titel": "Ohne Beispiele",
        "kurz": ["Du malst eine Strecke.", "50 Autos probieren aus,", "wie man fährt.", "Niemand zeigt es ihnen."],
        "fach": "Lernen aus Belohnung: Neuroevolution (NEAT)"},
    2: {"titel": "Mit Beispielen",
        "kurz": ["Du fährst vor.", "Eine KI schaut dir zu", "und macht dich nach.", "Wo sie scheitert, übst du nochmal."],
        "fach": "Überwachtes Lernen, dazu Clustering"},
    3: {"titel": "Wo KI scheitert",
        "kurz": ["Vier kurze Experimente.", "Du tippst, was passiert,", "dann siehst du es", "und erfährst, warum."],
        "fach": "Reward Hacking, Ablation, Data Bias, Distribution Shift"},
    4: {"titel": "Duell",
        "kurz": ["NEAT (Weg aus Station 1) gegen", "dein Netz aus Station 2.", "Gleiche Strecke, gleiches Auto."],
        "fach": "Neuroevolution gegen Imitationslernen"},
}

EINFUEHRUNG = {
    1: ["Jedes Auto hat 5 Augen und ein kleines Gehirn.",
        "Anfangs ist das Gehirn zufällig: Die Autos fahren gegen die Wand.",
        "Wer am weitesten kommt, bekommt Kinder: Gehirne gemischt, verändert.",
        "Erst tut sich wenig, dann kommen sie weiter. Ohne Beispiel!",
        "",
        "Wo sollen sie fahren?"],
    2: ["Jetzt bist du der Lehrer: Du fährst mit W A S D vor.",
        "Jeder Moment ist ein Beispiel: was die Augen sehen, was du tust.",
        "Erst sortiert die KI ähnliche Lagen, ohne deine Tasten.",
        "Dann lernt ein Netz mit deinen Tasten und fährt allein.",
        "Scheitert es an einer Kurve, zeigst du ihm diese nochmal.",
        "",
        "Tipp: Fahr sauber. Die KI kann auch deine Fehler lernen."],
    3: ["Vier kurze Experimente. Erst tippst du, dann siehst du es.",
        "",
        "Punkte fürs Fahren: Jeder Meter zählt, das Ziel nicht.",
        "Auge zu: Ein Sensor fällt aus.",
        "Einseitig geübt: In den Beispielen fehlt etwas.",
        "Auswendig gelernt: Die Strecke ändert sich.",
        "Punkte, Auge zu und Einseitig gehen auch auf deiner Strecke."],
    4: ["Gleiches Auto, gleiche Strecke, zwei Lernwege.",
        "NEAT (wie Station 1, neu trainiert) probiert ohne Beispiele.",
        "Dein Netz (Station 2) macht nach: Es lernt nur aus deiner Fahrt.",
        "Erst üben beide gleich lang, dann darf NEAT viel länger üben.",
        "",
        "Wo sollen sie fahren?"],
}
EINFUEHRUNG_FACH = {
    1: "Augen = 5 Abstandssensoren,  Gehirn = neuronales Netz (Eingaben: Abstände, Ausgaben: Lenken und Gas)",
    2: "Sortieren: Clustering mit k-Means. Lernen: kleines neuronales Netz (Backpropagation).",
    3: "Punkte fürs Fahren lernt live. Die anderen Netze sind vorher trainiert.",
    4: "Beide starten mit Zufallszahlen. Eingaben (5 Augen) und Ausgaben (Lenken, Gas) sind gleich.",
}

LEKTION = {
    1: ("Eine KI kann ohne Beispiele lernen.",
        ["Versuch 1 ist reiner Zufall. Meist fliegen alle raus.",
         "Die besten bekommen Kinder: gemischt und zufällig verändert.",
         "So bleibt erhalten, was klappt. Jeder Versuch sind 50 Fahrten.",
         "Das Netz lernt eine Regel: Bei welchem Abstand wohin lenken?",
         "Die hilft oft auch auf fremden Strecken, aber nicht immer."],
        "Fachbegriffe: Neuroevolution (hier NEAT). Wie Reinforcement Learning lernt sie aus Belohnung statt aus Beispielen."),
    2: ("Eine KI kann aus Beispielen lernen.",
        ["In Station 1 lernte sie aus Belohnung, hier aus deiner Fahrt.",
         "Erst rät das Netz. Beim Lernen wird es dir immer ähnlicher.",
         "Fehler, die du immer wiederholst, kann sie mitlernen.",
         "Scheitert sie, können mehr Beispiele helfen. Sicher ist es nicht.",
         "Sortieren allein bringt ihr das Fahren nicht bei."],
        "Fachbegriffe: Clustering (unüberwacht), überwachtes Lernen, Imitationslernen. Spiegelbilder dazulegen: Data Augmentation."),
    3: ("Eine KI macht, was sie gelernt hat, nicht was du meinst.",
        ["Ungenaue Belohnung: Sie sammelt Punkte statt ans Ziel zu kommen.",
         "Fehlende Beispiele: Was sie nie gesehen hat, kann sie oft nicht.",
         "Auswendig gelernt: Ändert sich die Welt, liegt sie daneben.",
         "Von selbst merkt sie das nicht. Darum muss man sie testen."],
        "Fachbegriffe: Reward Hacking, Ablation, Data Bias, Distribution Shift"),
}


# Station 3: vier Experimente (Ablauf und Netze: experimente.py). Erst tippen, dann zusehen, dann die Aufloesung
# (Predict-Observe-Explain, White & Gunstone 1992; "Predict" in PRIMM): Wer vorher eine Vermutung abgibt, schaut genauer
# hin und merkt, wenn die KI ihn ueberrascht. Alle Zahlen in den Texten stehen in docs/messungen.md.
EXPERIMENTE = {
    "kreisen": {
        "knopf": "Punkte fürs Fahren", "satz": "Die Autos bekommen Punkte für jeden gefahrenen Meter.", "wer": [("Die Idee", "Wer weit fährt, fährt bestimmt gut. Oder?")],
        "frage": "Was lernen sie?",
        "antworten": ["Schnelle Runden fahren", "Im Kreis fahren", "Ganz langsam kriechen"], "richtig": 1,
        "titel": "Sie fahren im Kreis",
        "warum": ["Eine Runde bringt etwa 190 Punkte, dann ist Schluss.",
                  "Kreisen bringt in 15 Sekunden meist fast dreimal so viel.",
                  "Niemand hat ihnen gesagt, dass sie ins Ziel sollen.",
                  "Hier: Straße breiter, Lenkung doppelt so stark, so lohnt sich Kreisen.",
                  "So kreisten sie in 29 von 30 Trainings."],
        "echt": "Beispiel aus der Forschung: Im Spiel CoastRunners (OpenAI, 2016) gab es Punkte für getroffene Ziele, nicht für "
                "das Rennergebnis. Die KI fuhr im Kreis, sammelte dieselben Ziele wieder und beendete das Rennen nie.",
        "fach": "Fachbegriffe: Reward Hacking, Specification Gaming"},
    "augen": {
        "knopf": "Auge zu", "satz": "Zwei Autos mit demselben fertigen Netz. Beide fahren sauber.",
        "wer": [("Grün", "behält alle 5 Augen."), ("Rot", "bekommt das Auge schräg links zugehalten.")],
        "frage": "Was macht Rot?",
        "antworten": ["Es fährt weiter wie vorher", "Es fährt links von der Straße", "Es fährt rechts von der Straße"], "richtig": 1,
        "titel": "Es fährt zur blinden Seite",
        "warum": ["Das zugehaltene Auge meldet: alles frei. Also lenkt es dorthin.",
                  "Das Netz merkt nicht, dass ein Auge fehlt.",
                  "Ist vorne zu, bremst es vor der Kurve nicht.",
                  "Gleicher Start, gleiches Netz: Es crasht immer an derselben Stelle.",
                  "Dieses Netz ist ausgesucht. Andere kommen ohne manches Auge aus."],
        "echt": "Einordnung: Man schaltet gezielt einen Teil ab und misst die Wirkung. So prüft man, wofür ein Netz eine "
                "Eingabe braucht.",
        "fach": "Fachbegriffe: Ablation, Sensorausfall"},
    "einseitig": {
        "knopf": "Einseitig geübt", "satz": "Zwei Autos haben an Beispielen geübt. Beide hatten gleich viele.",
        "wer": [("Grün", "hat Linkskurven und Rechtskurven geübt."),
                ("Rot", "hat nur Linkskurven geübt. Jetzt kommt seine erste Rechtskurve.")],
        "frage": "Was macht Rot?",
        "antworten": ["Es lenkt einfach andersherum", "Es bremst und tastet sich vor", "Es fährt geradeaus oder links raus"], "richtig": 2,
        "titel": "Es fährt raus",
        "warum": ["In seinen Beispielen kam nie eine Rechtskurve vor.",
                  "Dass rechts nur gespiegelt ist, weiß das Netz nicht.",
                  "In Station 2 legen wir darum Spiegelbilder dazu.",
                  "Von je 30 Netzen schafften die Runde: Rot linksherum 22,",
                  "rechtsherum 0. Grün rechtsherum 23."],
        "echt": "Beispiel aus der Forschung: KI-Modelle zur Hautkrebs-Erkennung waren bei dunkler Haut deutlich schlechter. "
                "Mit Bildern verschiedener Hauttöne nachtrainiert, verschwand der Unterschied (Daneshjou u. a., 2022).",
        "fach": "Fachbegriff: Data Bias (Verzerrung durch einseitige Daten)"},
    "auswendig": {
        "knopf": "Auswendig gelernt", "satz": "Beide übten auf derselben Strecke. Jetzt wird eine Kurve verlegt.",
        "wer": [("Grün", "sieht mit 5 Augen. Es lernte: Bei diesen Abständen lenke ich so."),
                ("Rot", "hat keine Augen, kennt aber Ort und Richtung. Es lernte: Hier lenke ich so.")],
        "frage": "Wie fährt Rot auf der neuen Strecke?",
        "antworten": ["Es folgt der neuen Straße", "Es fährt dort, wo früher Straße war", "Es bleibt stehen"], "richtig": 1,
        "titel": "Es fährt die alte Straße",
        "warum": ["Rot hat gelernt: An diesem Ort lenke ich so.",
                  "Die neue Straße kann es nicht sehen.",
                  "Grün sieht Abstände. Seine Regel passt auch hier.",
                  "Je 30 Netze: Rot schaffte die alte Strecke 24 mal, die neue nie.",
                  "Grün schaffte beide immer."],
        "echt": "Beispiel aus der Forschung: KI zur Erkennung von Lungenentzündung auf Röntgenbildern war in 3 von 5 Vergleichen "
                "auf Bildern fremder Kliniken signifikant schlechter (Zech u. a., 2018). Darum testet man mit unabhängigen Daten.",
        "fach": "Fachbegriffe: Distribution Shift, fehlende Generalisierung"},
}
KURZ = {"kreisen": "Punkte", "augen": "Auge zu", "einseitig": "Einseitig", "auswendig": "Auswendig"}   # fuer "(gesehen)"
gesehen = set()   # welche Experimente dieser Besucher schon hatte (start.py leert das im Menue)
TIPP = {}         # letzter Tipp je Experiment


class DekoRennen:
    """Hintergrund fuer das Menue: das Referenz-Netz (augen.REFERENZ) faehrt ein paar Runden auf der aktuellen Strecke."""

    def __init__(self, anzahl=4, abstand=45):
        import augen   # erst hier, damit stationen.py ohne Fenster importierbar bleibt
        genom, config = augen.lade_netz()
        self.netz = neat.nn.FeedForwardNetwork.create(genom, config) if genom else None
        self.autos, self.anzahl, self.abstand, self.bild = [], anzahl, abstand, 0

    def zeichne(self, schleier=165, rechts=False):
        f = train.fenster
        buehne = train.hintergrund.copy()
        if self.netz:
            if self.autos and self.autos[0].strecke is not train.strecke:   # neue Strecke: wieder nacheinander starten
                self.autos.clear()
                self.bild = 0
            if len(self.autos) < self.anzahl and self.bild % self.abstand == 0:
                self.autos.append(Auto(train.strecke))
            alt, train.fenster = train.fenster, buehne   # male_auto zeichnet ins Fenster: kurz umlenken
            try:
                for i, a in enumerate(self.autos):
                    train.steuere(a, self.netz)
                    if not a.lebt or a.runde_fertig or a.frames > 1500 or a.strecke is not train.strecke:
                        self.autos[i] = a = Auto(train.strecke)   # neue Runde
                    train.male_auto(a, grafik.ART_FARBEN[i % len(grafik.ART_FARBEN)])
            finally:
                train.fenster = alt
        # Strecke fuellt das ganze Fenster (etwas vergroessert), abgedunkelt, damit die Karten gut lesbar sind
        if rechts:   # Menue: Strecke in Originalgroesse rechtsbuendig (scharf, nicht hochskaliert)
            f.fill(train.HG)
            f.blit(buehne, (f.get_width() - buehne.get_width(), 0))
        else:
            faktor = max(f.get_width() / buehne.get_width(), f.get_height() / buehne.get_height())
            gross = pygame.transform.smoothscale(buehne, (int(buehne.get_width() * faktor),
                                                          int(buehne.get_height() * faktor)))
            f.blit(gross, ((f.get_width() - gross.get_width()) // 2, (f.get_height() - gross.get_height()) // 2))
        self.bild += 1
        dunkel = pygame.Surface(f.get_size(), pygame.SRCALPHA)
        dunkel.fill((10, 10, 16, schleier))
        f.blit(dunkel, (0, 0))


_deko = None


class Knopf:
    def __init__(self, text, taste, wert, rect, gross=False):
        self.text, self.taste, self.wert, self.rect, self.gross = text, taste, wert, pygame.Rect(rect), gross


def _tastenname(taste):
    return {pygame.K_RETURN: "Enter", pygame.K_SPACE: "Leertaste", pygame.K_BACKSPACE: "Rück"}.get(
        taste, pygame.key.name(taste).upper())


def _umbrechen(text, schrift, breite):
    """Text in Zeilen teilen, die hoechstens `breite` Pixel breit sind."""
    zeilen, zeile = [], ""
    for wort in (w for w in text.split(" ") if w):   # nur an normalen Leerzeichen trennen ("56\u00a0%" bleibt zusammen)
        probe = (zeile + " " + wort).strip()
        if schrift.size(probe)[0] > breite and zeile:
            zeilen.append(zeile)
            zeile = wort
        else:
            zeile = probe
    return zeilen + [zeile] if zeile else zeilen


LEERLAUF = 180   # Sekunden ohne Maus und Tasten auf einem Auswahl- oder Textbild, dann zurueck ins Menue


ZIFFERNBLOCK = {getattr(pygame, f"K_KP{i}"): getattr(pygame, f"K_{i}") for i in range(10)}


class ZumMenue(Exception):
    """Esc ausserhalb des Menues."""


class Leerlauf(Exception):
    """Niemand mehr da: start.py vergisst Netz und Strecke des vorigen Besuchers."""


def _warte(zeichne, knoepfe, knoepfe_malen=True, menue=False):
    """Bildschirm zeigen, bis ein Knopf geklickt oder seine Taste gedrueckt wird. Gibt dessen Wert zurueck."""
    uhr = pygame.time.Clock()
    bild = 0
    zuletzt = anfang = pygame.time.get_ticks()
    while True:
        maus = pygame.mouse.get_pos()
        if pygame.time.get_ticks() - zuletzt > LEERLAUF * 1000:
            raise Leerlauf
        for e in pygame.event.get():
            if e.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                zuletzt = pygame.time.get_ticks()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE and train.esc_zum_menue and not menue:
                raise ZumMenue
            if (menue and train.esc_zum_menue and e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE
                    and pygame.time.get_ticks() - anfang < 2000):
                continue   # doppelt gedrueckt: das zweite Esc soll das Programm nicht gleich beenden
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_f:
                train.vollbild()
            elif e.type == pygame.KEYDOWN:
                for k in knoepfe:
                    if ZIFFERNBLOCK.get(e.key, e.key) == k.taste or (k.taste == pygame.K_RETURN and e.key == pygame.K_KP_ENTER):
                        return k.wert
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for k in knoepfe:
                    if k.rect.collidepoint(e.pos):
                        return k.wert
        zeichne(maus)
        for k in knoepfe if knoepfe_malen else ():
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


TAFEL = 720   # Breite der linken Tafel; rechts davon faehrt das echte Rennen weiter


def _tafel(maus=None):
    """Hintergrund fuer alle Bildschirme ausser dem Spiel: rechts das Rennen, links eine dunkle Tafel."""
    global _deko
    if _deko is None:
        _deko = DekoRennen()
    f = train.fenster
    _deko.zeichne(schleier=40, rechts=True)
    tafel = pygame.Surface((TAFEL, f.get_height()), pygame.SRCALPHA)
    tafel.fill((12, 13, 19, 238))
    f.blit(tafel, (0, 0))
    pygame.draw.rect(f, train.AKZENT, (0, 0, f.get_width(), 6))


def _ausgeglichen(text, schrift, breite):
    """Umbruch mit moeglichst gleich langen Zeilen (kein einzelnes Wort allein in der letzten Zeile):
    die schmalste Breite suchen, bei der es noch genauso viele Zeilen bleiben (wie CSS text-wrap: balance)."""
    zeilen = _umbrechen(text, schrift, breite)
    if len(zeilen) < 2:
        return zeilen
    unten, oben = breite // 2, breite
    while unten < oben:
        mitte = (unten + oben) // 2
        if len(_umbrechen(text, schrift, mitte)) == len(zeilen):
            oben = mitte
        else:
            unten = mitte + 1
    return _umbrechen(text, schrift, oben)


def _absatz(text, x, y, schrift, farbe, breite=TAFEL - 72, abstand=None):
    """Linksbuendiger Absatz mit ausgeglichenem Umbruch. Gibt die y-Position unter dem Absatz zurueck."""
    zeile_h = abstand or schrift.get_height() + 4
    for z in _ausgeglichen(text, schrift, breite):
        schreibe(z, (x, y), schrift, farbe)
        y += zeile_h
    return y


def _kasten(text, y, farbe, rand=None):
    """Hervorgehobener Absatz in einem dunklen Kasten mit farbigem Strich links. Hoehe passt sich dem Text an.
    Gibt die y-Position unter dem Kasten zurueck."""
    breite = TAFEL - 100
    zeilen = len(_ausgeglichen(text, train.font, breite))
    h = 28 + zeilen * 31
    pygame.draw.rect(train.fenster, (36, 38, 50), (32, y + 18, TAFEL - 64, h), border_radius=6)
    pygame.draw.rect(train.fenster, rand or farbe, (32, y + 18, 5, h))
    _absatz(text, 50, y + 32, train.font, farbe, breite=breite, abstand=31)
    return y + 18 + h


def _kopfzeile(titel, nummer=None):
    """Oben links der Titel; mit Nummer der Station im roten Feld wie in der Liste im Menue."""
    x = 32
    if nummer:
        pygame.draw.rect(train.fenster, train.AKZENT, (32, 34, 64, 80), border_radius=6)
        ziffer = train.font_gross.render(str(nummer), True, TEXT)
        train.fenster.blit(ziffer, ziffer.get_rect(center=(64, 74)))
        x = 116
    schreibe(titel.upper(), (x, 44), train.font_gross, TEXT)


def menue():
    """Startbildschirm: links die Stationen (und das Duell, falls eingeschaltet) als Liste (wie die Zeitentafel bei einem Rennen), rechts fahren
    echte Autos mit einem gelernten Netz. Gibt die Nummer zurueck."""
    import duell
    breite = TAFEL
    liste = [n for n in STATIONEN if n != 4 or duell.aktiv()]
    eng = len(liste) > 3
    zeilen_h, abstand, y0 = (120, 9, 172) if eng else (140, 14, 178)
    dy = (7, 39, 27, 93) if eng else (12, 50, 28, 110)   # Titel, Text, Zeilenabstand, Fachbegriff
    reihen = {n: pygame.Rect(32, y0 + (n - 1) * (zeilen_h + abstand), breite - 64, zeilen_h) for n in liste}
    knoepfe = [Knopf("", pygame.K_1 + n - 1, n, r) for n, r in reihen.items()]

    global _deko
    if _deko is None:
        _deko = DekoRennen()

    def zeichne(maus):
        f = train.fenster
        _tafel()
        schreibe("WIE LERNT EINE KI?", (32, 34), train.font_titelseite, TEXT)
        schreibe("Zwei Wege, wie eine KI lernt, und was dabei schiefgehen kann.", (34, 124), train.font, GRAU)
        for n, r in reihen.items():
            m = STATIONEN[n]
            ueber = r.collidepoint(maus)
            pygame.draw.rect(f, (36, 38, 50) if ueber else (24, 26, 35), r, border_radius=6)
            pygame.draw.rect(f, train.AKZENT, (r.x, r.y, 64, r.h), border_top_left_radius=6, border_bottom_left_radius=6)
            ziffer = train.font_gross.render(str(n), True, TEXT)
            f.blit(ziffer, ziffer.get_rect(center=(r.x + 32, r.centery)))
            if ueber:
                pygame.draw.rect(f, GOLD, r, 2, border_radius=6)
            x = r.x + 86
            schreibe(m["titel"].upper(), (x, r.y + dy[0]), train.font_hud, GOLD if ueber else TEXT)
            for i, z in enumerate(_ausgeglichen(" ".join(m["kurz"]), train.font, r.right - x - 24)[:2]):
                schreibe(z, (x, r.y + dy[1] + i * dy[2]), train.font, (214, 216, 226))
            schreibe(m["fach"], (x, r.y + dy[3]), train.font_klein, FACH)
        hinweis = "Live: Diese Autos lenkt ein Netz, das fahren gelernt hat."
        b = train.font_klein.size(hinweis)[0] + 28
        x = f.get_width() - b - 24
        etikett = pygame.Surface((b, 34), pygame.SRCALPHA)
        etikett.fill((12, 13, 19, 220))
        f.blit(etikett, (x, 646))
        pygame.draw.circle(f, train.AKZENT, (x + 14, 663), 5)
        schreibe(hinweis, (x + 26, 653), train.font_klein, TEXT)
        train.leiste([(" ".join(map(str, liste)), "Station wählen"), ("F", "Vollbild"), ("Esc", "Programm beenden")], legende=False)

    return _warte(zeichne, knoepfe, knoepfe_malen=False, menue=True)


def einfuehrung(station, hat_strecke, hat_kamera):
    """Erklaerung der Station und Auswahl, wie es weitergeht. Gibt zurueck:
    "malen", "backup", "scan", "weiter" (letzte Strecke), ein Experiment (Station 3) oder "menue"."""
    import experimente
    if station == 3:
        wahl = [(KURZ[art] + " (gesehen)" if art in gesehen else e["knopf"], pygame.K_1 + i, art)
                for i, (art, e) in enumerate(EXPERIMENTE.items())]
        wahl.append(("Strecke malen", pygame.K_m, "malen"))
        if experimente.EIGENE:
            wahl.append(("Fertige Strecke", pygame.K_b, "backup"))
    else:
        wahl = [("Strecke malen", pygame.K_m, "malen"), ("Fertige Strecke", pygame.K_b, "backup")]
        if hat_kamera:
            wahl.append(("Papier scannen", pygame.K_SPACE, "scan"))
        if hat_strecke:
            wahl.insert(0, ("Letzte Strecke", pygame.K_RETURN, "weiter"))
    if station == 4 and hat_strecke:
        import duell
        wahl[0] = ("Vorfahren", pygame.K_RETURN, "vorfahren")   # auf der letzten Strecke, mit Zeitwahl
        if duell.netz_vorhanden():   # du kommst aus Station 2 (oder einem Duell): auch gleich mit diesem Netz
            wahl[0:1] = [("Neu vorfahren", pygame.K_RETURN, "vorfahren"), ("Letztes Netz", pygame.K_l, "weiter")]
    kb, kh, ky = (TAFEL - 64 - 14) // 2, 56, 500
    if len(wahl) > 4:
        kh, ky = 46, 466
    knoepfe = [Knopf(t, k, w, (32 + (i % 2) * (kb + 14), ky + (i // 2) * (kh + 12), kb, kh), gross=True)
               for i, (t, k, w) in enumerate(wahl)]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (32, 642, 170, 44)))

    def zeichne(maus):
        _tafel()
        _kopfzeile(STATIONEN[station]["titel"], station)
        y = 162
        for z in EINFUEHRUNG[station]:
            if not z:
                y += 14
                continue
            y = _absatz(z, 34, y, train.font, GOLD if z.endswith("?") else TEXT, abstand=27) + 10
        if station == 3 and experimente.EIGENE:   # sonst sieht man nach dem Malen nicht, dass etwas passiert ist
            _absatz("Deine Strecke ist gespeichert. Wähle jetzt ein Experiment.", 34, max(y + 8, ky - 60), train.font_klein, GOLD)
        else:
            _absatz(EINFUEHRUNG_FACH[station], 34, max(y + 8, ky - 60), train.font_klein, FACH)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def tipp(art):
    """Vor dem Zusehen: Besucher tippt, was passieren wird. Gibt "weiter" oder "menue" (zurueck) zurueck."""
    e = EXPERIMENTE[art]
    farben = {"Grün": (70, 215, 110), "Rot": (240, 80, 70)}
    knoepfe = [Knopf(t, pygame.K_1 + i, i, (32, 424 + i * 62, TAFEL - 64, 52), gross=True)
               for i, t in enumerate(e["antworten"])]
    knoepfe.append(Knopf("Zurück", pygame.K_BACKSPACE, "menue", (32, 642, 170, 44)))

    def zeichne(maus):
        _tafel()
        _kopfzeile("Was glaubst du?", 3)
        y = _absatz(e["satz"], 34, 142, train.font, TEXT) + 8
        for name, text in e["wer"]:          # wer faehrt gleich, und was hat das Auto geuebt?
            farbe = farben.get(name, GOLD)
            zeilen = _ausgeglichen(text, train.font, TAFEL - 200)
            h = 20 + 28 * len(zeilen)
            pygame.draw.rect(train.fenster, (36, 38, 50), (32, y, TAFEL - 64, h), border_radius=6)
            pygame.draw.rect(train.fenster, farbe, (32, y, 6, h))
            schreibe(name, (52, y + 9), train.font, farbe)
            for i, z in enumerate(zeilen):
                schreibe(z, (138, y + 9 + i * 28), train.font, TEXT)
            y += h + 8
        _absatz(e["frage"], 34, y + 6, train.font_hud, GOLD)
        schreibe("Raten ist okay. Gleich siehst du es.", (222, 654), train.font_klein, GRAU)
        train.leiste([("1 2 3", "tippen"), ("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    wahl = _warte(zeichne, knoepfe)
    if wahl == "menue":
        return "menue"
    TIPP[art] = wahl
    return "weiter"


def zwischentipp(satz, frage, antworten):
    """Auge zu: vor jedem weiteren Fall wieder tippen. Gibt die Nummer der Antwort zurueck, None = ueberspringen."""
    knoepfe = [Knopf(t, pygame.K_1 + i, i, (32, 424 + i * 62, TAFEL - 64, 52), gross=True) for i, t in enumerate(antworten)]
    knoepfe.append(Knopf("Gleich zur Auflösung", pygame.K_RETURN, "weg", (32, 642, 340, 44)))

    def zeichne(maus):
        _tafel()
        _kopfzeile("Was glaubst du jetzt?", 3)
        y = _absatz(satz, 34, 170, train.font_hud, TEXT, abstand=34) + 40
        _absatz(frage, 34, y, train.font_hud, GOLD)
        train.leiste([("1 2 3", "tippen"), ("F", "Vollbild"), ("Esc", "Menü")], legende=False)

    wahl = _warte(zeichne, knoepfe)
    return None if wahl == "weg" else wahl


def aufloesung(art):
    """Nach dem Zusehen: Was war los, und warum? Gibt das naechste Experiment, "nochmal", "selbst", "intro" (Auswahl)
    oder "lektion" (alle gesehen) zurueck."""
    e = EXPERIMENTE[art]
    gesehen.add(art)
    offen = [a for a in EXPERIMENTE if a not in gesehen]
    knoepfe = [Knopf(f"Weiter: {EXPERIMENTE[offen[0]]['knopf']}" if offen else "Was habe ich gelernt?", pygame.K_RETURN,
                     offen[0] if offen else "lektion", (32, 586, 380, 50), gross=True),
               Knopf("Nochmal ansehen", pygame.K_r, "nochmal", (426, 586, 262, 50)),
               Knopf("Auswahl", pygame.K_BACKSPACE, "intro", (32, 646, 170, 40))]
    if art == "augen" and "selbst" not in gesehen:   # erst selbst ausprobieren, dann weiter: Enter fuehrt ins freie Spiel mit allen Augen
        weiter = knoepfe[0]
        weiter.taste, weiter.gross, weiter.rect = pygame.K_w, False, pygame.Rect(216, 646, 472, 40)
        knoepfe.append(Knopf("Jetzt du: Augen zuhalten", pygame.K_RETURN, "selbst", (32, 586, 380, 50), gross=True))
    elif art == "augen":
        knoepfe.append(Knopf("Nochmal selbst Augen zuhalten", pygame.K_g, "selbst", (216, 646, 472, 40)))
    richtig = TIPP.get(art) == e["richtig"]

    def zeichne(maus):
        import experimente
        eigene = experimente.EIGENE and art in ("augen", "einseitig", "kreisen")
        ersatz = art == "kreisen" and eigene and experimente.AUSGANG.get("ohne_kreise")   # gezeigt: unsere Strecke
        _tafel()
        _kopfzeile("Bei uns: im Kreis" if ersatz else e["titel"], 3)
        y = 134
        offen = art == "kreisen" and eigene and experimente.AUSGANG.get("ohne_kreise") is None   # vor dem Ende uebersprungen
        if art in TIPP:
            ende = ("noch offen." if offen else "passt zur Aufzeichnung." if ersatz and richtig
                    else "stimmt!" if richtig else "war es nicht.")
            schreibe(f"Dein Tipp „{e['antworten'][TIPP[art]]}“ " + ende, (34, y), train.font,
                     train.GRUEN if richtig and not offen else GOLD)
        y += 42
        warum = e["warum"]
        if eigene and art == "kreisen":
            runde = experimente.AUSGANG.get("runde", 190)
            warum = ["Auf deiner Strecke brachte Kreisen diesmal nicht mehr: Du sahst unsere Aufzeichnung."
                     if experimente.AUSGANG.get("ohne_kreise") else
                     f"Eine Runde auf deiner Strecke bringt etwa {runde:.0f} Punkte, dann ist Schluss.",
                     "Kreisen läuft weiter, bis die 15 Sekunden um sind.",
                     "Niemand hat ihnen gesagt, dass sie ins Ziel sollen.",
                     "Deine Straße ist hier breiter, die Lenkung doppelt so stark."]
            if offen:
                warum[0] = "Übersprungen: Auf deiner Strecke kann es anders ausgehen."
        if eigene and art == "augen":
            warum = [z for z in warum if not z.startswith("Ist vorne zu")]
        if eigene and art == "einseitig" and experimente.AUSGANG.get("gruen_raus") is None:
            warum = warum[:2] + warum[3:] + ["Übersprungen: Auf deiner Strecke kann es anders ausgehen."]
        if eigene and art == "einseitig" and experimente.AUSGANG.get("gruen_raus"):
            warum = ["Auf deiner Strecke scheitern beide Netze.", "Darum zeigt dieser Versuch hier nichts über",
                     "einseitiges Üben. Auf unserer Strecke schon."]
        for z in warum:
            y = _absatz(z, 34, y, train.font, TEXT, abstand=27) + 9
        y = _kasten(e["echt"], y - 6, TEXT, rand=GOLD)
        fach = e["fach"] + (". Zahlen: von unseren Teststrecken" if eigene and art != "kreisen" else "")
        _absatz(fach, 34, y + 12, train.font_klein, FACH)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


MINUTEN = (1, 2, 3, 4, 5)   # Auswahl, auf der Uhr. Taste = Zahl der Minuten
FAHRZEIT_TEXT = {
    2: ["Du fährst vor. Dein Netz lernt nur aus dieser Zeit.",
        "Längeres Vorfahren gibt mehr Beispiele. In unseren Tests wurde das Netz dadurch kaum schneller.",
        "Danach kannst du neu vorfahren und eine andere Zeit wählen."],
    4: ["Du fährst vor. Dein Netz lernt nur aus dieser Zeit.",
        "NEAT darf zuerst genauso lange üben wie du: Die Fahrzeit all seiner Autos zählt zusammen.",
        "Danach übt NEAT viel länger. So siehst du, was mehr Übung bringt."],
}


def fahrzeit_wahl(station):
    """Station 2 und Duell: Wie lange willst du vorfahren? Gibt die Sekunden zurueck oder "intro" (zurueck)."""
    wahl = [("30 Sekunden", pygame.K_0, 30)] + [(f"{m} Minute" + "n" * (m > 1) + (" (Enter)" if m == 2 else ""), pygame.K_0 + m, 60 * m)
                                                for m in MINUTEN]
    knoepfe = [Knopf(t, k, w, (32 + (i % 2) * 335, 400 + (i // 2) * 68, 321, 56), gross=True) for i, (t, k, w) in enumerate(wahl)]
    unsichtbar = Knopf("", pygame.K_RETURN, 120, (0, 0, 0, 0))
    zurueck = Knopf("Zurück", pygame.K_BACKSPACE, "intro", (32, 642, 170, 44))

    def zeichne(maus):
        _tafel()
        _kopfzeile("Wie lange fährst du vor?", station)
        y = 162
        for z in FAHRZEIT_TEXT[station]:
            y = _absatz(z, 34, y, train.font, TEXT, abstand=27) + 10
        schreibe("Du fährst in Zeitlupe: 2 Minuten sind im Spiel 1,2 Minuten.", (34, 342), train.font_klein, GRAU)
        schreibe("Mit genug Beispielen kannst du früher aufhören.", (34, 364), train.font_klein, GRAU)
        for k in knoepfe + [zurueck]:
            _male_knopf(k, k.rect.collidepoint(maus))
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe + [unsichtbar, zurueck], knoepfe_malen=False)


def duell_ergebnis(erg):
    """Nach dem Duell: eine Tabelle, ein Satz je Rennen. Gibt "menue" oder "vorfahren" (nochmal) zurueck."""
    import duell
    spalten, zeilen, saetze = duell.tabelle(erg)
    gedreht = all(n in erg for n in ("gleich_viel", "rennen")) and (
        duell.sieger(*erg["gleich_viel"]), duell.sieger(*erg["rennen"])) == ("Netz", "NEAT") and erg["gleich_viel"][1].runde_fertig
    knoepfe = [Knopf("Zum Menü", pygame.K_RETURN, "menue", (32, 630, 280, 52), gross=True),
               Knopf("Neu vorfahren", pygame.K_v, "vorfahren", (326, 630, 362, 52), gross=True)]

    def zeichne(maus):
        _tafel()
        _kopfzeile("Ergebnis", 4)
        rechts = [TAFEL - 34 - 140 * i for i in range(len(spalten))][::-1]
        y = 134
        for (name, farbe), x in zip(spalten, rechts):
            train.schreibe_rechts(name, x, y, train.font, farbe)
        y += 40
        for frage, werte in zeilen:
            schreibe(frage, (34, y + 3), train.font_klein, (214, 216, 226))
            for w, x in zip(werte, rechts):
                train.schreibe_rechts(str(w), x, y, train.font, TEXT)
            pygame.draw.line(train.fenster, (44, 46, 60), (34, y + 34), (TAFEL - 34, y + 34))
            y += 38
        y += 12
        for z in saetze:
            y = _absatz(z, 34, y, train.font, GOLD, abstand=27) + 6
        if gedreht:
            _kasten("Hier reichte mit Beispielen wenig Fahrzeit. NEAT brauchte viel mehr, war am Ende auf der geübten Strecke aber besser.", y, TEXT, rand=GOLD)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def _prozent(x):
    return f"{x * 100:.0f}\u00a0%"   # geschuetztes Leerzeichen: Zahl und % bleiben in einer Zeile


def dein_ergebnis(station):
    """Ein Satz mit den echten Zahlen dieses Besuchers (oder None). So ist die Lektion nicht fuer alle gleich."""
    if station == 1 and train.verlauf:
        versuche = len(train.verlauf)
        zeiten = [(i + 1, z) for i, z in enumerate(train.rundenzeiten) if z is not None]
        if not zeiten:
            return (f"Deine Autos: {versuche} Versuche, noch keine ganze Runde (bestes Auto {_prozent(max(train.verlauf))}). "
                    "Auf unserer Teststrecke, mit den Standardwerten, meist nach 8 bis 15 Versuchen, manchmal viel später.")
        rekord = min(z for _, z in zeiten)
        return (f"Deine Autos: erste ganze Runde in Versuch {zeiten[0][0]}, nach {versuche} Versuchen "
                f"Rekord {train.zahl(rekord)} s.")
    if station == 2:
        import beispiele
        erg = beispiele.ZULETZT["ergebnisse"]
        if erg:
            if len(erg) == 1:
                return f"Deine KI kam mit {beispiele.ZULETZT['beispiele']} Beispielen {_prozent(erg[0])} weit."
            return (f"Deine KI kam nach jedem Lernen so weit: {', '.join(_prozent(e) for e in erg)}. "
                    "Dazwischen hast du eine Stelle geübt.")
    return None


def versuche_ende(erste, maximal, autos=50):
    """Station 1 nach dem letzten Versuch: Wie viele waren noetig? Gibt "lektion", "wuerfeln" oder "menue" zurueck."""
    knoepfe = [Knopf("Was habe ich gelernt?", pygame.K_RETURN, "lektion", (32, 586, 380, 56), gross=True),
               Knopf("Neue Gehirne", pygame.K_w, "wuerfeln", (426, 586, 262, 56), gross=True),
               Knopf("Zum Menü", pygame.K_n, "menue", (32, 652, 170, 40)),
               Knopf("Anders einstellen", pygame.K_a, "einstellungen", (216, 652, 472, 40))]
    if erste == 1 and not einstellungen.ist_standard():
        saetze = ["Die erste ganze Runde gelang schon in Versuch 1.",
                  f"Mindestens eines von {autos} Zufallsgehirnen lenkte schon passend. Das kann auch an deinen Einstellungen liegen.",
                  "Probier andere Einstellungen oder male Links- und Rechtskurven."]
    elif erste == 1:
        saetze = ["Die erste ganze Runde gelang schon in Versuch 1.",
                  f"Das war Glück: Die Strecke ist so leicht, dass mindestens eines von {autos} Zufallsgehirnen schon passend lenkte.",
                  "Male Links- und Rechtskurven, dann reicht Zufall selten."]
    elif erste:
        saetze = [f"Die erste ganze Runde gelang in Versuch {erste}.",
                  f"Das sind {erste} mal {autos} = {erste * autos} Fahrten, bis ein Gehirn gut genug war.",
                  "In Versuch 1 waren alle Gehirne zufällig. Danach wurden immer die besten gemischt und verändert."]
    else:
        saetze = [f"In {maximal} Versuchen ({maximal * autos} Fahrten) hat es kein Auto ins Ziel geschafft.",
                  "Das kommt vor: Die Änderungen sind Zufall. Mit neuen Gehirnen geht es oft schneller."
                  if einstellungen.ist_standard() else
                  "Das kann an deinen Einstellungen liegen. Stell etwas um und probier es nochmal."]

    def zeichne(maus):
        _tafel()
        _kopfzeile(f"{maximal} Versuche sind vorbei", 1)
        y = 170
        for z in saetze:
            y = _absatz(z, 34, y, train.font_hud if z is saetze[0] else train.font, GOLD if z is saetze[0] else TEXT, abstand=34) + 18
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    return _warte(zeichne, knoepfe)


def lektion(station):
    """Ende einer Station: "Das hast du gelernt" in einem Satz. Gibt "menue" oder "beispiele" (Station 2: neu vorfahren) zurueck."""
    satz, zeilen, fach = LEKTION[station]
    knoepfe = [Knopf("Zum Menü", pygame.K_RETURN, "menue", (32, 600, 280, 56), gross=True)]
    if station == 1:
        knoepfe.append(Knopf("Anders einstellen", pygame.K_a, "einstellungen", (326, 600, 362, 56), gross=True))
    if station == 2:
        knoepfe.append(Knopf("Neu vorfahren", pygame.K_v, "beispiele", (326, 600, 362, 56), gross=True))

    def zeichne(maus):
        _tafel()
        _kopfzeile("Das hast du gelernt", station)
        y = _absatz(satz, 34, 160, train.font_hud, GOLD, abstand=34) + 12
        for z in zeilen:
            if station == 1:
                z = z.replace("50 Fahrten", f"{einstellungen.aktuell['autos']} Fahrten")
            y = _absatz(z, 34, y, train.font, TEXT, abstand=27) + 10
        y = _absatz(fach, 34, y + 10, train.font_klein, FACH)
        if ergebnis:
            y = _kasten(ergebnis, y, TEXT, rand=GOLD)
        train.leiste([("F", "Vollbild"), ("Esc", "Ende")], legende=False)

    ergebnis = dein_ergebnis(station)
    return _warte(zeichne, knoepfe)
