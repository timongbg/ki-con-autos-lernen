"""Das Programm fuer die Con: alles in EINEM Fenster, gefuehrt als Spiel "Wie lernt eine KI?".

Start:  python start.py              (python start.py --vollbild fuer Vollbild)

Ablauf (stationen.py zeigt Menue, Einfuehrung und "Das hast du gelernt"):
  Menue  -> Station 1 "Ohne Beispiele": Strecke malen/scannen/fertige, 50 Autos lernen (Evolution)
         -> Station 2 "Mit Beispielen":     selbst fahren, ein Netz macht es nach (beispiele.py)
         -> Station 3 "Wo KI scheitert":     Schummel-Belohnung oder Augen zuhalten (augen.py)
  E beendet eine Station und zeigt, was man gelernt hat; danach wieder das Menue.
  Tasten fuer den Vorfuehrer im Training: N = naechster Besucher (Menue), M = malen, B = Backup-Strecke,
  L = selbst fahren, G = Augen zuhalten, C = Schummeln, Pfeil hoch/runter = Belohnung, F = Vollbild, Esc = Ende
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
import stationen
import scan
import train
from train import schreibe, GOLD, GRUEN, ROT, TEXT, GRAU

# Backup-Strecken: fertige Strecken, falls ein Scan nicht klappt oder keiner zeichnen will
BACKUPS = ["track2", "track1"] + sorted(p[:-4].replace("\\", "/") for p in glob.glob("teststrecken/t*.png"))
# Unten in der Leiste stehen nur die Tasten, die im jeweiligen Modus etwas tun
HILFE_IMMER = [("N", "Menü"), ("F", "Vollbild"), ("Esc", "Ende")]
HILFE = {1: [("E", "Fertig: Was habe ich gelernt?")] + HILFE_IMMER,
         3: [("E", "Fertig"), ("C", "Schummeln an/aus"), ("↑↓", "Belohnung mischen")] + HILFE_IMMER}


class Weiter(Exception):
    """Wird mitten im Training geworfen, wenn jemand N oder B drueckt."""
    def __init__(self, wohin):
        self.wohin = wohin


def taste_im_training(taste):
    if taste == pygame.K_n:
        raise Weiter("menue")   # naechster Besucher faengt beim Menue an
    if taste in (pygame.K_e, pygame.K_BACKSPACE):
        raise Weiter("lektion")   # Station fertig: "Das hast du gelernt"
    # Alles andere (Strecke, Modus) waehlt man im Menue, damit es nicht zu viele Tasten gibt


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
            elif e.key == pygame.K_BACKSPACE:
                return ["zurueck"]   # zurueck zur Einfuehrung der Station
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
    fenster.fill(train.HG)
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
        train.schreibe_mittig("Keine Kamera gefunden", breite // 2, 300, train.font_gross, GRAU)
        train.schreibe_mittig("Mit M malst du eine Strecke mit der Maus, mit B nimmst du eine fertige.",
                              breite // 2, 372, train.font, TEXT)
    x0, b = breite + 16, train.PANEL - 32
    pygame.draw.rect(fenster, train.HG, (breite, 0, train.PANEL, hoehe))
    schreibe("STRECKE SCANNEN", (x0 + 2, 4), train.font_gross)
    schreibe("Gemalte Strecke mit der Kamera einlesen", (x0 + 4, 60), train.font_klein, GRAU)
    train.karte(x0, 92, b, 168, "So geht's")
    for i, z in enumerate(["Blatt unter die Kamera", "Alle 4 Ecken im Bild", "Leertaste drücken"]):
        pygame.draw.circle(fenster, train.AKZENT, (x0 + 30, 147 + i * 36), 13)
        train.schreibe_mittig(str(i + 1), x0 + 30, 136 + i * 36, train.font_fett, TEXT)
        schreibe(z, (x0 + 54, 135 + i * 36), train.font, TEXT)
    # Live-Anzeige: wie viele Ecken-Marker sieht die Kamera? (alle 4 = bereit zum Scannen)
    anzahl = len(marker or {})
    train.karte(x0, 272, b, 70, "Ecken erkannt")
    for i in range(4):
        pygame.draw.circle(fenster, GRUEN if i < anzahl else train.KANTE, (x0 + 30 + i * 30, 320), 10)
    train.schreibe_rechts(f"{anzahl} von 4", x0 + b - 14, 306, train.font_fett,
                          GRUEN if anzahl == 4 else (GOLD if anzahl else GRAU))
    if meldung:
        train.karte(x0, 354, b, 190, "Hinweis")
        train.textblock(meldung, x0 + 16, 392, b - 32, train.font, farbe, 28, 5)
    train.leiste([("Leertaste", "scannen"), ("M", "mit der Maus malen"), ("B", "fertige Strecke"), ("Rück", "zurück"),
                  ("Esc", "Ende")], legende=False)
    pygame.display.flip()


def neue_evolution(namen):
    """Neue Strecke laden und eine frische Population (lauter Anfaenger-Autos) anlegen."""
    train.lade_strecke(namen)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(ordner, "config-neat.txt"))
    return neat.Population(config)


def trainiere(population, station):
    """Autos lernen lassen, bis jemand E oder N drueckt.
    Wird dieselbe Population nochmal uebergeben, geht die Evolution dort weiter, wo sie war."""
    # Belohnung aendern (C, Pfeile) gehoert zu Station 3; in Station 1 lernen die Autos ganz normal
    train.REGLER_AKTIV = station == 3
    train.tasten_hilfe = HILFE[3 if station == 3 else 1]
    train.legende_an = True
    train.population = population   # fuer die Farben der Arten (Familien)
    # Der abgebrochene Versuch hat den Zaehler schon erhoeht, wird aber jetzt wiederholt
    train.bewerte.zaehler = len(train.verlauf)
    population.run(train.bewerte, 10 ** 6)   # laeuft "ewig", bis Weiter geworfen wird


def main():
    kamera = oeffne_kamera()
    train.tastenhaken = taste_im_training
    meldung = ""   # Hinweis-Kasten erscheint erst, wenn es etwas zu melden gibt (wie beim Malen)
    backup_nr = -1
    population = None
    station = 1
    danach = "evolution"   # wohin es nach dem Waehlen einer Strecke geht (Station 2: selbst fahren)
    wohin = "menue"
    while True:
        if wohin == "menue":
            train.SCHUMMEL = 0.0   # Schummeln gilt nur in Station 3
            station = stationen.menue()
            wohin = "intro"
        elif wohin == "intro":
            wahl = stationen.einfuehrung(station, population is not None, kamera is not None)
            danach = "beispiele" if station == 2 else "evolution"
            if wahl in ("schummeln", "augen") and stationen.tipp(wahl) == "menue":
                wohin = "intro"   # Zurueck im Tipp-Bildschirm: wieder zur Erklaerung
            elif wahl in ("schummeln", "augen"):
                if population is None:   # noch keine Strecke: eine fertige nehmen
                    backup_nr = (backup_nr + 1) % len(BACKUPS)
                    population = neue_evolution([BACKUPS[backup_nr]])
                if wahl == "schummeln":
                    train.SCHUMMEL = 1.0
                    train.melde("Schummel AN: Punkte nur fürs Nicht-Crashen.|Schau aufs Gas: Was lernen die Autos?", 6)
                    wohin = "evolution"
                else:
                    wohin = "augen"
            else:
                if wahl == "weiter" and station == 1:   # gleiche Strecke, aber wieder lauter Anfaenger-Autos:
                    population = neue_evolution(train.namen)   # so stimmt "Versuch 1: nur Zufall" fuer jeden Besucher
                wohin = danach if wahl == "weiter" else wahl   # malen, backup, scan oder menue
        elif wohin == "lektion":
            stationen.lektion(station)
            wohin = "menue"
        elif wohin == "malen":   # Strecke mit der Maus malen; Backspace = zurueck zur Einfuehrung
            gemalt = malen.zeichne()
            if gemalt is None:
                wohin = "intro"
            else:
                population = neue_evolution([gemalt])
                wohin = danach
        elif wohin == "scan":
            namen = scan_bildschirm(kamera, meldung)
            if namen is None:   # B im Scan-Bildschirm
                wohin = "backup"
            elif namen == ["malen"]:
                wohin = "malen"
            elif namen == ["zurueck"]:
                wohin = "intro"
            else:
                population = neue_evolution(namen)
                wohin = danach
        elif wohin == "backup":   # naechste fertige Strecke aus der Liste
            backup_nr = (backup_nr + 1) % len(BACKUPS)
            population = neue_evolution([BACKUPS[backup_nr]])
            wohin = danach
        else:
            # Spiel-Bildschirme: Tasten werfen Weiter (z.B. E = fertig, N = naechster Besucher)
            try:
                if wohin == "augen":
                    station = 3
                    augen.spiele()
                    wohin = "lektion"
                elif wohin == "beispiele":
                    station = 2
                    beispiele.spiele()
                    wohin = "lektion"
                else:   # "evolution": dieselbe Population lernt weiter, kein Neustart
                    trainiere(population, station)
            except Weiter as w:
                wohin = w.wohin


if __name__ == "__main__":
    main()
