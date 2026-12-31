"""Das Programm fuer die Con: alles in EINEM Fenster, gefuehrt als Spiel "Wie lernt eine KI?".

Start:  python start.py              (python start.py --vollbild fuer Vollbild)

Ablauf (stationen.py zeigt Menue, Einfuehrung und "Das hast du gelernt"):
  Menue  -> Station 1 "Ohne Beispiele": Strecke malen/scannen/fertige, 50 Autos lernen (Evolution)
         -> Station 2 "Mit Beispielen":     selbst fahren, ein Netz macht es nach (beispiele.py)
         -> Station 3 "Wo KI scheitert":     vier Experimente: tippen, zusehen, Aufloesung (experimente.py)
         -> Duell:                          NEAT gegen dein Netz auf derselben Strecke (duell.py)
  E beendet eine Station und zeigt, was man gelernt hat; danach wieder das Menue.
  Tasten im Training: N = naechster Besucher (Menue), E = Station beenden, W in Versuch 1 = neue Gehirne wuerfeln,
  F = Vollbild, Esc = Ende
"""
import glob
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback

ordner = os.path.dirname(os.path.abspath(__file__))
os.chdir(ordner)   # scan.py und sim.py suchen Dateien im aktuellen Ordner
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a == "--vollbild"]   # train.py liest sys.argv

import cv2
import neat
import pygame
import augen
import beispiele
import duell
import einstellungen
import experimente
import malen
import stationen
import scan
import train
from train import schreibe, GOLD, GRUEN, ROT, TEXT, GRAU

# Backup-Strecken: fertige Strecken, falls ein Scan nicht klappt oder keiner zeichnen will
BACKUPS = ["track2", "track1"] + sorted(p[:-4].replace("\\", "/") for p in glob.glob("teststrecken/t*.png"))
# Unten in der Leiste stehen nur die Tasten, die im jeweiligen Modus etwas tun
HILFE = [("E", "Fertig: Was habe ich gelernt?"), ("N", "Menü"), ("F", "Vollbild"), ("Esc", "Ende")]


class Weiter(Exception):
    """Wird mitten im Training geworfen, wenn jemand N oder B drueckt."""
    def __init__(self, wohin):
        self.wohin = wohin


im_training = False   # True, solange in Station 1 die Evolution laeuft
MAX_VERSUCHE = 30     # so viele Versuche (Standardwerte, track2: erste ganze Runde im Median in Versuch 13 bis 14, in 29 von 30 Laeufen)


def taste_im_training(taste):
    if taste == pygame.K_n:
        raise Weiter("menue")   # naechster Besucher faengt beim Menue an
    if taste in (pygame.K_e, pygame.K_BACKSPACE):
        raise Weiter("lektion")   # Station fertig: "Das hast du gelernt"
    if taste == pygame.K_w and im_training and len(train.verlauf) == 0:   # nur hier: in Station 2 ist W das Gas
        raise Weiter("wuerfeln")   # Versuch 1 nochmal mit neu ausgewuerfelten Gehirnen
    # Alles andere (Strecke, Modus) waehlt man im Menue, damit es nicht zu viele Tasten gibt


def oeffne_kamera():
    """Webcam oeffnen (moeglichst hohe Aufloesung). Gibt None zurueck, wenn es keine gibt."""
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        return None
    stelle_kamera_ein(cam)
    return cam


def stelle_kamera_ein(cam):
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # sonst schaffen viele Kameras Full HD nur ruckelnd
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)


def beenden(kamera):
    if kamera:
        kamera.release()
    pygame.quit()
    sys.exit()


class Sucher(threading.Thread):
    """Sucht im Hintergrund staendig nach einer Strecke im Kamerabild, damit das Live-Bild fluessig bleibt."""

    def __init__(self):
        super().__init__(daemon=True)
        self.foto, self.laeuft = None, True
        self.info, self.fehler = {}, ""       # was im letzten geprueften Bild zu sehen war
        self.treffer, self.zeit = None, 0.0   # letztes Foto, aus dem eine Strecke wurde

    def run(self):
        ordner = tempfile.mkdtemp()
        probe, nr = os.path.join(ordner, "live"), 0
        while self.laeuft:
            foto, self.foto = self.foto, None
            if foto is None:
                time.sleep(0.02)
                continue
            info, fehler, nr = {}, "", nr + 1
            try:   # jedes dritte Bild gruendlich (blasse Linien, Vorlage), die anderen schnell
                scan.scanne(foto, probe, info, gruendlich=nr % 3 == 0)
                self.treffer, self.zeit = (foto, info), time.time()
            except scan.ScanFehler as f:
                fehler = str(f)
            except Exception:                 # ein kaputtes Bild darf die Suche nicht beenden
                traceback.print_exc()
            self.info = info
            # Die Meldung der gruendlichen Pruefung ist die genauere: sie bleibt bis zur naechsten gruendlichen stehen
            if nr % 3 == 0 or not fehler or not self.fehler:
                self.fehler = fehler
        shutil.rmtree(ordner, ignore_errors=True)


def merke_fehlerbild(bild):
    """Die letzten 5 nicht erkannten Bilder behalten (scan_fehler.png = neuestes, dann _2 bis _5), um nachzuschauen, warum
    es nicht geklappt hat. Sie bleiben auf diesem Rechner und stehen in .gitignore."""
    namen = ["scan_fehler.png"] + [f"scan_fehler_{i}.png" for i in range(2, 6)]
    for alt, neu in zip(namen[-2::-1], namen[:0:-1]):
        if os.path.exists(alt):
            os.replace(alt, neu)
    cv2.imwrite(namen[0], bild)


BREITE_Y = 426   # Kasten Strassenbreite im Scan-Bildschirm


def scan_bildschirm(kamera, meldung):
    """Zeigt die Kamera wie einen Spiegel und sucht dabei laufend die Strecke. Leertaste = erkannte Strecke nehmen.
    Gibt die Streckennamen zurueck, auf denen trainiert werden soll."""
    fenster, uhr = train.fenster, pygame.time.Clock()
    foto, farbe, bis = None, TEXT, 0.0   # bis: so lange bleibt die Meldung nach der Leertaste stehen
    sucher = Sucher()
    fehlbilder, zuletzt = 0, time.time()
    if kamera:
        sucher.start()
    try:
        while True:
            # Ein Treffer gilt noch 4 Sekunden, damit man Zeit hat, die Leertaste zu druecken
            treffer = sucher.treffer if sucher.treffer and time.time() - sucher.zeit < 4 else None
            if time.time() - zuletzt > stationen.LEERLAUF:
                raise stationen.Leerlauf
            for e in pygame.event.get():
                if e.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                    zuletzt = time.time()
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    raise stationen.ZumMenue
                if e.type == pygame.QUIT:
                    beenden(kamera)
                if malen.breite_geklickt(e, BREITE_Y):
                    sucher.treffer = None   # mit der neuen Breite nochmal suchen
                    continue
                if e.type != pygame.KEYDOWN:
                    continue
                if e.key == pygame.K_f:
                    train.vollbild()
                elif e.key == pygame.K_b:
                    return None   # Aufrufer waehlt die naechste Backup-Strecke
                elif e.key == pygame.K_m:
                    return ["malen"]   # Strecke mit der Maus malen (Aufrufer startet den Mal-Bildschirm)
                elif e.key == pygame.K_BACKSPACE:
                    return ["zurueck"]   # zurueck zur Einfuehrung der Station
                elif e.key == pygame.K_SPACE:
                    if foto is None:
                        meldung, farbe = "Keine Kamera gefunden. Mit B geht eine fertige Strecke.", ROT
                        bis = time.time() + 4
                        continue
                    bild = treffer[0] if treffer else foto
                    zeige(fenster, foto, "Wird geprüft …", GOLD, {}, False)
                    try:
                        scan.scanne(bild, "besucher")
                        return ["besucher"]
                    except scan.ScanFehler as fehler:
                        meldung, farbe = str(fehler), ROT
                    except Exception:   # alles andere: nicht abstuerzen, Besucher bekommt einen netten Satz
                        traceback.print_exc()
                        meldung, farbe = "Das hat nicht geklappt. Bitte nochmal versuchen.", ROT
                    bis = time.time() + 4   # erst jetzt: das Pruefen selbst kann dauern
                    try:
                        merke_fehlerbild(bild)
                    except OSError:   # z. B. vom Virenscanner gesperrt: nur das Nachschau-Bild fehlt dann
                        traceback.print_exc()
            if kamera:
                ok, bild = kamera.read()
                if ok:
                    foto, fehlbilder = bild, 0
                    if sucher.foto is None:
                        sucher.foto = foto.copy()
                else:
                    fehlbilder += 1
                if fehlbilder >= 30:   # Kamera abgezogen o. ae.: kein eingefrorenes Bild zeigen, neu oeffnen
                    foto, sucher.foto, sucher.treffer, fehlbilder = None, None, None, 0
                    sucher.info, sucher.fehler = {}, ""
                    kamera.release()
                    if kamera.open(0, cv2.CAP_DSHOW):
                        stelle_kamera_ein(kamera)
            if treffer:
                hinweis, ton = "Strecke erkannt! Drück die Leertaste.", GRUEN
            else:
                hinweis, ton = (meldung, farbe) if meldung and time.time() < bis else (sucher.fehler, GOLD)
            zeige(fenster, foto, hinweis, ton, treffer[1] if treffer else sucher.info, treffer is not None)
            uhr.tick(30)
    finally:
        sucher.laeuft = False


def zeige(fenster, foto, meldung, farbe, info, erkannt):
    """Ein Bild des Scan-Bildschirms zeichnen: links Kamera (gespiegelt), rechts Anleitung."""
    breite, hoehe = train.strecke.breite, train.strecke.hoehe
    fenster.fill(train.HG)
    if foto is not None:
        faktor = min(breite / foto.shape[1], hoehe / foto.shape[0])
        klein = cv2.flip(cv2.resize(foto, (int(foto.shape[1] * faktor), int(foto.shape[0] * faktor))), 1)
        rgb = cv2.cvtColor(klein, cv2.COLOR_BGR2RGB)
        flaeche = pygame.image.frombuffer(rgb.tobytes(), (rgb.shape[1], rgb.shape[0]), "RGB")
        ox, oy = (breite - rgb.shape[1]) // 2, (hoehe - rgb.shape[0]) // 2
        fenster.blit(flaeche, (ox, oy))

        def im_fenster(punkte):
            return [(ox + rgb.shape[1] - float(x) * faktor, oy + float(y) * faktor) for x, y in punkte]
        if info.get("ecken") is not None:   # gefundener Blattrand
            pygame.draw.polygon(fenster, GRUEN if erkannt else GOLD, im_fenster(info["ecken"]), 4)
        if info.get("linie") is not None:   # gefundene Linie
            pygame.draw.lines(fenster, GRUEN if erkannt else GOLD, True, im_fenster(info["linie"][::4]), 5)
    else:
        train.schreibe_mittig("Keine Kamera gefunden", breite // 2, 300, train.font_gross, GRAU)
        train.schreibe_mittig("Mit M malst du eine Strecke mit der Maus, mit B nimmst du eine fertige.",
                              breite // 2, 372, train.font, TEXT)
    x0, b = breite + 16, train.PANEL - 32
    pygame.draw.rect(fenster, train.HG, (breite, 0, train.PANEL, hoehe))
    schreibe("STRECKE SCANNEN", (x0 + 2, 4), train.font_gross)
    schreibe("Halte deine Zeichnung vor die Kamera", (x0 + 4, 60), train.font_klein, GRAU)
    train.karte(x0, 92, b, 204, "So geht's")
    for i, z in enumerate(["Dunkler, dicker Stift", "Eine geschlossene Linie", "Finger weg von der Linie", "Ruhig halten, Leertaste"]):
        pygame.draw.circle(fenster, train.AKZENT, (x0 + 30, 147 + i * 36), 13)
        train.schreibe_mittig(str(i + 1), x0 + 30, 136 + i * 36, train.font_fett, TEXT)
        schreibe(z, (x0 + 54, 135 + i * 36), train.font, TEXT)
    # Live-Anzeige: Blatt gefunden? Linie gefunden?
    train.karte(x0, 308, b, 106, "Die Kamera sieht")
    for i, (z, da) in enumerate((("Blatt", info.get("ecken") is not None), ("Strecke", erkannt))):
        pygame.draw.circle(fenster, GRUEN if da else train.KANTE, (x0 + 30, 359 + i * 32), 10)
        schreibe(z, (x0 + 54, 347 + i * 32), train.font, TEXT if da else GRAU)
    malen.zeichne_breiten(BREITE_Y)
    if meldung:
        train.karte(x0, 546, b, 150, "Hinweis")
        train.textblock(meldung, x0 + 16, 580, b - 32, train.font, farbe, 27, 4)
    train.leiste([("Leertaste", "Strecke nehmen"), ("1 2 3", "Breite"), ("M", "mit der Maus malen"), ("B", "fertige Strecke"), ("Rück", "zurück"),
                  ("Esc", "Ende")], legende=False)
    pygame.display.flip()


def neue_evolution(namen):
    """Neue Strecke laden und eine frische Population (lauter Anfaenger-Autos) anlegen."""
    train.lade_strecke(namen)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                         neat.DefaultStagnation, os.path.join(ordner, "config-neat.txt"))
    train.auto_werte = einstellungen.auto_werte()
    return neat.Population(einstellungen.anwenden(config))


def trainiere(population):
    """Autos lernen lassen, bis jemand E oder N drueckt.
    Wird dieselbe Population nochmal uebergeben, geht die Evolution dort weiter, wo sie war."""
    global im_training
    train.REGLER_AKTIV = False   # Belohnung aendern (C, Pfeile) gibt es nur noch in train.py allein, nicht am Stand
    train.tasten_hilfe = HILFE
    train.legende_an = True
    train.population = population   # fuer die Farben der Arten (Familien)
    # Der abgebrochene Versuch hat den Zaehler schon erhoeht, wird aber jetzt wiederholt
    train.bewerte.zaehler = len(train.verlauf)
    im_training = True
    train.sprung, train._sprung_bis = False, None
    try:
        if len(train.verlauf) < MAX_VERSUCHE:   # bis Weiter geworfen wird, hoechstens MAX_VERSUCHE
            population.run(train.bewerte, MAX_VERSUCHE - len(train.verlauf))
    finally:
        im_training = False


def main():
    kamera = oeffne_kamera()
    train.tastenhaken, train.esc_zum_menue = taste_im_training, True
    meldung = ""   # Hinweis-Kasten erscheint erst, wenn es etwas zu melden gibt (wie beim Malen)
    backup_nr = -1
    population = None
    station = 1
    experiment = None        # laufendes Experiment in Station 3
    ergebnis = None          # letztes Duell
    danach = "evolution"   # wohin es nach dem Waehlen einer Strecke geht (Station 2: selbst fahren)
    wohin = "menue"
    fehlerzeiten = []
    while True:
        try:
            if wohin == "menue":
                stationen.gesehen.clear()   # neuer Besucher: alle Experimente wieder offen
                experimente.EIGENE = None
                stationen.TIPP.clear()
                scan.waehle_breite("normal")
                einstellungen.zuruecksetzen()   # neuer Besucher: wieder Standard
                train.auto_werte = None
                station = stationen.menue()
                wohin = "intro"
            elif wohin == "intro":
                wahl = stationen.einfuehrung(station, population is not None, kamera is not None)
                # Duell auf einer neu gewaehlten Strecke: immer selbst vorfahren, nie still das Netz von vorher nehmen
                danach = "beispiele" if station == 2 else "einstellungen" if station == 1 else "duell" if wahl == "weiter" else "vorfahren"
                if wahl in stationen.EXPERIMENTE:
                    experiment, wohin = wahl, "tippen"
                elif station == 3 and wahl == "malen":   # eigene Strecke fuer die Experimente; Station 1 bleibt unberuehrt
                    if malen.zeichne("station3_eigen") is not None:
                        experimente.EIGENE = "station3_eigen"
                elif station == 3 and wahl == "backup":
                    experimente.EIGENE = None
                else:
                    if wahl == "weiter" and station == 1:   # gleiche Strecke, aber wieder lauter Anfaenger-Autos:
                        population = neue_evolution(train.namen)   # so stimmt "Versuch 1: nur Zufall" fuer jeden Besucher
                    wohin = danach if wahl == "weiter" else wahl   # malen, backup, scan oder menue
            elif wohin == "tippen":
                wohin = "intro" if stationen.tipp(experiment) == "menue" else "experiment"
            elif wohin == "aufloesung":
                wohin = stationen.aufloesung(experiment)
                if wohin in stationen.EXPERIMENTE:
                    experiment, wohin = wohin, "tippen"
                elif wohin == "nochmal":
                    wohin = "experiment"
            elif wohin == "duell_ergebnis":
                wohin = stationen.duell_ergebnis(ergebnis)
            elif wohin == "vorfahren" or (wohin == "duell" and not duell.netz_vorhanden()):
                sekunden = stationen.fahrzeit_wahl(4)
                wohin = "intro" if sekunden == "intro" else "duell_neu"
            elif wohin == "beispiele":
                sekunden = stationen.fahrzeit_wahl(2)
                wohin = "intro" if sekunden == "intro" else "beispiele_los"
            elif wohin == "einstellungen":   # Station 1: vor dem Start verstellen, was die Autos koennen
                wohin = einstellungen.bildschirm()
                if wohin == "evolution":
                    population = neue_evolution(train.namen)   # mit den gewaehlten Werten
            elif wohin == "wuerfeln":
                population = neue_evolution(train.namen)
                wohin = "evolution"
            elif wohin == "lektion":
                wohin = stationen.lektion(station)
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
                    if wohin == "experiment":
                        e = stationen.EXPERIMENTE[experiment]
                        experimente.zeige(experiment, e["antworten"][stationen.TIPP[experiment]])
                        wohin = "aufloesung"
                    elif wohin == "selbst":   # Augen selbst an- und ausschalten
                        augen.spiele()
                        stationen.gesehen.add("selbst")   # danach fuehrt Enter weiter statt nochmal hierher
                        wohin = "aufloesung"
                    elif wohin == "duell":   # mit dem letzten Netz auf dieser Strecke
                        ergebnis = duell.spiele()
                        wohin = "duell_ergebnis"
                    elif wohin == "duell_neu":   # erst selbst vorfahren
                        ergebnis = duell.spiele(neu_vorfahren=True, sekunden=sekunden)
                        wohin = "duell_ergebnis"
                    elif wohin == "beispiele_los":
                        wohin = "beispiele" if beispiele.spiele(sekunden=sekunden) == "vorfahren" else "lektion"
                    else:   # "evolution": dieselbe Population lernt weiter, kein Neustart
                        trainiere(population)
                        erste = next((i + 1 for i, t in enumerate(train.rundenzeiten) if t is not None), None)
                        wohin = stationen.versuche_ende(erste, MAX_VERSUCHE, population.config.pop_size)
                except Weiter as w:
                    wohin = w.wohin
                    if wohin == "menue":   # N = naechster Besucher: Das Netz des vorigen gehoert ihm nicht
                        beispiele.ZULETZT["daten"] = None
                        stationen.gesehen.clear()
        except stationen.ZumMenue:   # Esc auf einem Text- oder Auswahlbild: wie N
            beispiele.ZULETZT["daten"] = None
            wohin = "menue"
        except stationen.Leerlauf:   # lange nichts gedrueckt: Der Besucher ist weg, der naechste faengt frisch an
            beispiele.ZULETZT["daten"] = None
            population = None
            train.lade_strecke(["track2"])
            wohin = "menue"
        except Exception:   # unerwarteter Fehler: Bericht ins Terminal, der Stand laeuft weiter
            traceback.print_exc()
            fehlerzeiten = [t for t in fehlerzeiten if time.time() - t < 60] + [time.time()]
            if len(fehlerzeiten) >= 3:   # dreimal in einer Minute: nicht endlos im Kreis
                raise
            train.tastenhaken = taste_im_training
            beispiele.ZULETZT["daten"] = None
            population = None
            train.lade_strecke(["track2"])
            wohin = "menue"


if __name__ == "__main__":
    main()
