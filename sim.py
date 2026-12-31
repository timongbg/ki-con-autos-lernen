"""Simulation: Strecke (Pixelmaske) und Auto mit Sensoren."""
import json
import math
import cv2
import numpy as np

SENSOR_WINKEL = [-90, -45, 0, 45, 90]   # relativ zur Fahrtrichtung
SENSOR_REICHWEITE = 200                  # Pixel
GESCHWINDIGKEIT = 4.0                    # Pixel pro Frame, wenn ein Netz kein Gas-Ausgang hat
MIN_TEMPO = 2.0                          # Gas ganz weg:  2 Pixel pro Frame
MAX_TEMPO = 7.0                          # Vollgas:       7 Pixel pro Frame
MAX_LENKUNG = 6.0                        # Grad pro Frame
CHECKPOINT_RADIUS = 45                   # so nah muss das Auto ran
ZEIT_BONUS_MAX = 20.0                    # Bonus fuer eine superschnelle Runde
ZEIT_BONUS_FRAMES = 1200                 # ab so vielen Frames kein Bonus mehr (langsamste Runde ca. 1040)
TIMEOUT_FRAMES = 150                     # so lange darf es ohne neuen Checkpoint fahren


class Strecke:
    def __init__(self, name="track1", rueckwaerts=False, schmaler=0):
        """schmaler: Strasse auf jeder Seite um so viele Pixel schmaler machen (Uebung fuer enge Strecken),
        negativ = breiter (Station 3, Punkte fuers Fahren)."""
        # Graubild laden, alles > 127 ist Strasse
        # Ueber np.fromfile: cv2.imread oeffnet unter Windows keine Pfade mit Umlauten
        bild = cv2.imdecode(np.fromfile(f"{name}.png", np.uint8), cv2.IMREAD_GRAYSCALE)
        if schmaler > 0:
            # "Erodieren" knabbert an allen Raendern der Strasse gleich viel ab, die Form bleibt gleich
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * schmaler + 1, 2 * schmaler + 1))
            bild = cv2.erode(bild, kern)
        elif schmaler < 0:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1 - 2 * schmaler, 1 - 2 * schmaler))
            bild = cv2.dilate(bild, kern)
        self.maske = bild > 127
        self.hoehe, self.breite = self.maske.shape
        with open(f"{name}.json") as f:
            daten = json.load(f)
        self.start = tuple(daten["start"])
        self.start_winkel = daten["winkel"]
        self.checkpoints = [tuple(c) for c in daten["checkpoints"]]
        self.name = name
        self.rueckwaerts = rueckwaerts
        self.schmaler = schmaler
        if rueckwaerts:
            # andersherum fahren: Checkpoints umdrehen (Ziel = Start bleibt am Ende), Auto um 180 Grad drehen
            self.checkpoints = self.checkpoints[:-1][::-1] + [self.checkpoints[-1]]
            self.start_winkel += 180

    def ist_strasse(self, x, y):
        x, y = int(x), int(y)
        if x < 0 or y < 0 or x >= self.breite or y >= self.hoehe:
            return False
        return bool(self.maske[y, x])


class Auto:
    def __init__(self, strecke, werte=None):
        """werte: eigene Augen, Sichtweite, Lenkung und Hoechsttempo (Station 1, einstellungen.py); sonst der Standard oben."""
        self.strecke = strecke
        werte = werte or {}
        self.sensor_winkel = werte.get("winkel", SENSOR_WINKEL)
        self.reichweite = werte.get("reichweite", SENSOR_REICHWEITE)
        self.max_lenkung = werte.get("lenkung", MAX_LENKUNG)
        self.max_tempo = werte.get("tempo", MAX_TEMPO)
        self.teiler = werte.get("teiler", self.reichweite)   # Netz-Eingabe = Abstand / teiler, also 0..1
        self.x, self.y = strecke.start
        self.winkel = strecke.start_winkel
        self.lebt = True
        self.runde_fertig = False
        self.naechster_cp = 0       # Index des naechsten Checkpoints
        self.cp_gesamt = 0          # insgesamt erreichte Checkpoints
        self.frames_seit_cp = 0
        self.frames = 0             # Frames seit dem Start (fuer den Tempo-Bonus)
        self.tempo = GESCHWINDIGKEIT
        self.sensoren = [1.0] * len(self.sensor_winkel)

    def messe_sensoren(self):
        """Strahl pro Sensor, bis er auf Wand trifft. Ergebnis 0..1 (1 = frei)."""
        werte = []
        for rel in self.sensor_winkel:
            a = math.radians(self.winkel + rel)
            dx, dy = math.cos(a), math.sin(a)
            d = 0
            while d < self.reichweite and self.strecke.ist_strasse(self.x + dx * d, self.y + dy * d):
                d += 2
            werte.append(d / self.teiler)
        self.sensoren = werte
        return werte

    def schritt(self, lenkung, gas=None):
        """lenkung und gas in -1..1. Einmal bewegen, Kollision und Checkpoint pruefen.
        gas=None: konstantes Tempo (fuer alte Netze mit nur einem Ausgang)."""
        if not self.lebt:
            return
        self.frames += 1
        self.winkel += max(-1, min(1, lenkung)) * self.max_lenkung
        if gas is not None:
            # Gas -1..1 auf MIN_TEMPO..MAX_TEMPO umrechnen
            self.tempo = MIN_TEMPO + (self.max_tempo - MIN_TEMPO) * (max(-1, min(1, gas)) + 1) / 2
        a = math.radians(self.winkel)
        self.x += math.cos(a) * self.tempo
        self.y += math.sin(a) * self.tempo

        if not self.strecke.ist_strasse(self.x, self.y):
            self.lebt = False
            return

        cx, cy = self.strecke.checkpoints[self.naechster_cp]
        if math.hypot(self.x - cx, self.y - cy) < CHECKPOINT_RADIUS:
            self.cp_gesamt += 1
            self.naechster_cp = (self.naechster_cp + 1) % len(self.strecke.checkpoints)
            self.frames_seit_cp = 0
            if self.cp_gesamt >= len(self.strecke.checkpoints):
                self.runde_fertig = True
                self.lebt = False   # eine volle Runde geschafft: Ziel erreicht
        else:
            self.frames_seit_cp += 1
            if self.frames_seit_cp > TIMEOUT_FRAMES:
                self.lebt = False   # kommt nicht voran (z.B. Kreise fahren)

    def anteil(self):
        """Wie viel der Strecke geschafft ist, 0..1 (fuer die Kurve, ohne Tempo-Bonus)."""
        if self.runde_fertig:
            return 1.0
        cx, cy = self.strecke.checkpoints[self.naechster_cp]
        naehe = max(0.0, 1 - math.hypot(self.x - cx, self.y - cy) / 150)
        return min(1.0, (self.cp_gesamt + 0.5 * naehe) / len(self.strecke.checkpoints))

    def fitness(self):
        """Checkpoints zaehlen; Bruchteil fuer die Naehe zum naechsten (glaettet das Lernen)."""
        cx, cy = self.strecke.checkpoints[self.naechster_cp]
        naehe = max(0.0, 1 - math.hypot(self.x - cx, self.y - cy) / 150)
        wert = self.cp_gesamt + 0.5 * naehe
        if self.runde_fertig:
            # Tempo-Bonus: je weniger Frames fuer die Runde, desto mehr (Gas geben und gute Linie lohnt sich)
            wert += ZEIT_BONUS_MAX * max(0.0, 1 - self.frames / ZEIT_BONUS_FRAMES)
        return wert
