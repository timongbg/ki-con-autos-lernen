"""Das Programm fuer die Con: alles in EINEM Fenster, bedient mit wenigen Tasten.

Start:  python start.py              (python start.py --vollbild fuer Vollbild)

Ablauf:
  Scan-Bildschirm  -- Leertaste -->  Training (Autos lernen live)  -- N -->  wieder Scan-Bildschirm
  Im Training (nach L und G lernen die Autos dort weiter, wo sie aufgehoert haben):
                L = selbst fahren, eine KI lernt aus deinen Beispielen (beispiele.py), dort E = zurueck
                G = Augen zuhalten: das beste gespeicherte Auto faehrt, du schaltest Augen ab (augen.py), dort E = zurueck
  Auf jedem Bildschirm:  B = naechste Backup-Strecke,  F = Vollbild,  Esc = Ende
"""
import glob
import os
import sys
import traceback

ordner = os.path.dirname(os.path.abspath(__file__))
os.chdir(ordner)   # scan.py und sim.py suchen Dateien im aktuellen Ordner
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == "--vollbild"]   # train.py liest sys.argv

import cv2
import neat
import pygame
import augen
import beispiele
import malen
import scan
import train
from train import schreibe, GOLD, GRUEN, ROT, TEXT, GRAU, DUNKEL

# Backup-Strecken: fertige Strecken, falls ein Scan nicht klappt oder keiner zeichnen will
BACKUPS = ["track2", "track1"] + sorted(p[:-4].replace("\\", "/") for p in glob.glob("teststrecken/t*.png"))
HILFE = "N nächster Besucher   M malen   B Backup   L selbst fahren   G Augen zu   C Schummel   ↑↓ Belohnung   F Vollbild   Esc Ende"


class Weiter(Exception):
    """Wird mitten im Training geworfen, wenn jemand N oder B drueckt."""
    def __init__(self, wohin):
        self.wohin = wohin


def taste_im_training(taste):
    if taste == pygame.K_n:
        raise Weiter("scan")
    if taste == pygame.K_b:
        raise Weiter("backup")
    if taste == pygame.K_m:
        raise Weiter("malen")
    if taste == pygame.K_l:
        raise Weiter("beispiele")
    if taste == pygame.K_g:
        raise Weiter("augen")


def oeffne_kamera():
    """Webcam oeffnen (moeglichst hohe Aufloesung). Gibt None zurueck, wenn es keine gibt."""
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        return None
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return cam


def beenden(kamera):
    if kamera:
        kamera.release()
    pygame.quit()
    sys.exit()


def scan_bildschirm(kamera, meldung):
    """Zeigt die Kamera und wartet auf Leertaste (scannen) oder B (Backup).
    Gibt die Streckennamen zurueck, auf denen trainiert werden soll."""
    fenster, uhr = train.fenster, pygame.time.Clock()
    foto = None
    farbe = TEXT
    marker, bild_nr = {}, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                beenden(kamera)
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_f:
                pygame.display.toggle_fullscreen()
            elif e.key == pygame.K_b:
                return None   # Aufrufer waehlt die naechste Backup-Strecke
            elif e.key == pygame.K_m:
                return ["malen"]   # Strecke mit der Maus malen (Aufrufer startet den Mal-Bildschirm)
            elif e.key == pygame.K_SPACE:
                if foto is None:
                    meldung, farbe = "Keine Kamera gefunden. Mit B geht eine Backup-Strecke.", ROT
                    continue
                zeige(fenster, foto, "Scanne ...", GOLD)
                try:
                    scan.scanne(foto, "besucher")
                    return ["besucher"]
                except scan.ScanFehler as fehler:
                    meldung, farbe = str(fehler), ROT
                    cv2.imwrite("scan_fehler.png", foto)   # zum Nachschauen, warum es nicht geklappt hat
                except Exception:   # alles andere: nicht abstuerzen, Besucher bekommt einen netten Satz
                    traceback.print_exc()
                    cv2.imwrite("scan_fehler.png", foto)
                    meldung, farbe = "Das hat nicht geklappt. Bitte nochmal versuchen.", ROT
        if kamera:
            ok, bild = kamera.read()
            if ok:
                foto = bild
                bild_nr += 1
                if bild_nr % 3 == 0:   # Marker nicht in jedem Bild suchen, spart Rechenzeit
                    marker = scan.erkenne_marker(foto)
        zeige(fenster, foto, meldung, farbe, marker)
        uhr.tick(30)


def zeige(fenster, foto, meldung, farbe, marker=None):
    """Ein Bild des Scan-Bildschirms zeichnen: links Kamera, rechts Anleitung."""
    breite, hoehe = train.strecke.breite, train.strecke.hoehe
    fenster.fill((14, 14, 20))
    if foto is not None:
        faktor = min(breite / foto.shape[1], hoehe / foto.shape[0])
        klein = cv2.resize(foto, (int(foto.shape[1] * faktor), int(foto.shape[0] * faktor)))
        rgb = cv2.cvtColor(klein, cv2.COLOR_BGR2RGB)
        flaeche = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
        ox, oy = (breite - rgb.shape[1]) // 2, (hoehe - rgb.shape[0]) // 2
        fenster.blit(flaeche, (ox, oy))
        for ecken in (marker or {}).values():   # gefundene Ecken-Marker gruen umrahmen
            pygame.draw.polygon(fenster, GRUEN, [(ox + float(x) * faktor, oy + float(y) * faktor) for x, y in ecken], 4)
    else:
        schreibe("Keine Kamera", (380, 320), train.font_gross, GRAU)
    x0 = breite + 20
    schreibe("Neue Strecke!", (x0, 20), train.font_gross)
    for i, zeile in enumerate(["1  Blatt unter die Kamera legen", "2  Alle 4 Ecken müssen",
                               "    im Bild sein", "3  LEERTASTE drücken"]):
        schreibe(zeile, (x0, 110 + i * 40), train.font, TEXT)
    # Live-Anzeige: wie viele Ecken-Marker sieht die Kamera? (alle 4 = bereit zum Scannen)
    anzahl = len(marker or {})
    schreibe(f"Ecken erkannt: {anzahl} von 4", (x0, 280), train.font, GRUEN if anzahl == 4 else (GOLD if anzahl else GRAU))
    # Meldung (Fehler oder Hinweis) in einem Kasten, mehrzeilig
    pygame.draw.rect(fenster, DUNKEL, (x0, 330, train.PANEL - 40, 200), border_radius=10)
    zeilen, aktuell = [], ""
    for wort in meldung.split():
        if train.font.size(aktuell + " " + wort)[0] > train.PANEL - 70:
            zeilen.append(aktuell)
            aktuell = wort
        else:
            aktuell = (aktuell + " " + wort).strip()
    zeilen.append(aktuell)
    for i, zeile in enumerate(zeilen[:6]):
        schreibe(zeile, (x0 + 12, 342 + i * 30), train.font, farbe)
    schreibe("M = Strecke mit der Maus malen", (x0, 545), train.font_klein, GRAU)
    schreibe("B = Backup-Strecke    F = Vollbild", (x0, 570), train.font_klein, GRAU)
    schreibe("Esc = Ende", (x0, 595), train.font_klein, GRAU)
    pygame.display.flip()


def neue_evolution(namen):
    """Neue Strecke laden und eine frische Population (lauter Anfaenger-Autos) anlegen."""
    train.lade_strecke(namen)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(ordner, "config-neat.txt"))
    return neat.Population(config)


def trainiere(population):
    """Autos lernen lassen, bis jemand eine Taste drueckt (N, B, L, G).
    Wird dieselbe Population nochmal uebergeben, geht die Evolution dort weiter, wo sie war."""
    train.hilfetext = HILFE
    train.tipp = "L  Fahr selbst, die KI lernt von dir!"
    # Der abgebrochene Versuch hat den Zaehler schon erhoeht, wird aber jetzt wiederholt
    train.bewerte.zaehler = len(train.verlauf)
    population.run(train.bewerte, 10 ** 6)   # laeuft "ewig", bis Weiter geworfen wird


def main():
    kamera = oeffne_kamera()
    train.tastenhaken = taste_im_training
    meldung = "Blatt hinlegen, dann Leertaste drücken."
    backup_nr = -1
    wohin = "scan"
    population = None
    while True:
        if wohin == "malen":   # Strecke mit der Maus malen; bei Abbruch (Backspace) zurueck wohin man herkam
            gemalt = malen.zeichne()
            if gemalt is None:
                wohin = "evolution" if population is not None else "scan"
                continue
            namen = [gemalt]
            population = neue_evolution(namen)
            wohin = "evolution"
        elif wohin == "scan":
            namen = scan_bildschirm(kamera, meldung)
            if namen is None:   # B im Scan-Bildschirm
                wohin = "backup"
                continue
            if namen == ["malen"]:   # M im Scan-Bildschirm
                wohin = "malen"
                continue
            meldung = "Blatt hinlegen, dann Leertaste drücken."
        elif wohin == "backup":   # naechste Strecke aus der Liste
            backup_nr = (backup_nr + 1) % len(BACKUPS)
            namen = [BACKUPS[backup_nr]]
        if wohin in ("scan", "backup"):   # neue Strecke: Evolution beginnt von vorn
            population = neue_evolution(namen)
        elif wohin == "augen":   # Augen zuhalten mit dem gespeicherten besten Auto, danach (E) wieder Evolution
            try:
                augen.spiele()
                wohin = "evolution"
            except Weiter as w:
                wohin = w.wohin
            continue
        elif wohin == "beispiele":   # selbst fahren auf derselben Strecke, danach (E) wieder Evolution
            try:
                beispiele.spiele()
                wohin = "evolution"
            except Weiter as w:
                wohin = w.wohin
            continue
        # wohin == "evolution" (nach L oder G): dieselbe Population lernt weiter, kein Neustart
        try:
            trainiere(population)
        except Weiter as w:
            wohin = w.wohin


if __name__ == "__main__":
    main()
