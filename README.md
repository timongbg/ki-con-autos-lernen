# Wie lernt eine KI? Autos lernen fahren, mit und ohne Beispiele

Exponat für die **KI-Con 2027 (11.01.2027)** · Einzelarbeit, Timon Gemberg-Wiesike, HSD

Ein Rennspiel, in dem man selbst erlebt, wie eine KI lernt: einmal ohne Beispiele, nur aus Belohnung (Station 1), einmal mit
Beispielen (Station 2), und wo beides scheitert (Station 3). In Station 1 zeichnen Besucher eine Rennstrecke
(mit der Maus oder auf Papier mit Kamera-Scan), und 50 simulierte Autos lernen live, diese Strecke zu fahren.
Niemand programmiert ihnen das Fahren ein: Die besten Autos jedes Versuchs bekommen „Kinder“ (gemischte und leicht
veränderte Kopien ihrer Gehirne). Anfangs tut sich wenig, nach 5 bis 14 Versuchen schafft das erste Auto die Runde.

| Station 1, Versuch 1: Alle fahren gegen die Wand | Station 1, Versuch 11: Das erste Auto schafft die Runde |
|---|---|
| ![Versuch 1](docs/fenster_versuch1.png) | ![Versuch 11](docs/fenster_spaeter.png) |

Station 2: Alle 10 Lernrunden fährt ein Auto mit dem Netz von genau diesem Moment los. Die Zahl am Auto nennt die Lernrunden.

![Das Netz lernt](docs/netz_lernt.png)

Was wann und warum geändert wurde, steht in [`docs/entwicklung.md`](docs/entwicklung.md).

## Ablauf auf der Con

Das Programm ist ein geführtes Spiel: **„Wie lernt eine KI?“** Im Startmenü wählt man eine von drei Stationen
(klicken oder Taste 1–3). Jede beginnt mit einer kurzen Erklärung und endet mit **„Das hast du gelernt“** (Taste E).

| Station | Was man tut | Was man lernt |
|---|---|---|
| 1 Ohne Beispiele | Strecke malen, scannen oder fertige nehmen; 50 Autos lernen durch Ausprobieren | KI kann ohne Beispiele lernen, nur mit Ziel und vielen Versuchen (Neuroevolution, Lernen aus Belohnung) |
| 2 Mit Beispielen | selbst fahren (WASD), die KI sortiert die Lagen (Clustering), ein Netz macht es nach | KI lernt aus Beispielen und kann dabei auch Fehler übernehmen (überwachtes Lernen); Sortieren allein bringt ihr das Fahren nicht bei (unüberwachtes Lernen) |
| 3 Wo KI scheitert | Schummel-Belohnung oder Augen zuhalten | KI lernt, was belohnt wird, nicht was gemeint ist; ein kleines Netz kann man prüfen |

```
Menü  ->  Station (Erklärung -> Spiel)  ->  E = „Das hast du gelernt“  ->  Menü   (N = nächster Besucher)
```

![Startmenü](docs/menue.png)

Die einzelnen Teile:

1. **Zeichnen:** Auf der Vorlage ([`vorlage_a4.pdf`](vorlage_a4.pdf)) zeichnet man *eine* geschlossene Linie durch den Start-Pfeil.
2. **Scannen (oder malen):** Die Kamera findet die vier Ecken-Marker (ArUco) und richtet das Blatt gerade. Aus der Linie wird eine Straße
   mit fester Breite, damit die Breite nicht vom Stift abhängt.
   Ohne Papier geht es auch: Mit „Strecke malen“ (Taste **M**) malt man die Strecke direkt mit der Maus (`malen.py`), Loslassen startet das Lernen.
3. **Lernen:** 50 Autos fahren gleichzeitig. Rechts im Bild sieht man, wie weit das beste Auto kommt, und sein „Gehirn“ live.
4. **Selbst fahren (Station 2):** Der Besucher fährt die Strecke 30 Sekunden Spielzeit (1800 Bilder, wegen der Zeitlupe 50 Sekunden auf der Uhr) mit WASD (A/D lenken, W Gas, S bremsen; Pfeiltasten gehen auch). Danach sortiert k-Means (`sortieren.py`) die Lagen in drei Gruppen, ohne die Tasten zu sehen, und zeigt, was man in jeder Gruppe im Schnitt gedrückt hat (Clustering, unüberwacht). Dann lernt ein kleines Netz
   per Gradientenabstieg aus den Beispielen, ihn nachzumachen, und fährt danach allein. Macht die KI Fehler, lenkt man mit (Enter),
   und die Tasten werden zu neuen Beispielen. Drückt man nichts, heißt das „passt so“: gespeichert wird dann, was die KI selbst tut.
   Ein blauer Ring zeigt dabei, was die KI gerade lenkt, ein gelber Punkt, was man drückt;
   unter dem Ergebnis steht, wie weit die KI nach den vorigen Lernrunden kam. So sieht man zwei Wege, wie KI lernt: durch Ausprobieren (Evolution) und aus Beispielen.
5. **Erst tippen (Station 3):** Vor Schummeln oder Augen zuhalten tippt man mit 1–3, was passieren wird. Der Tipp steht am Ende unter
   „Das hast du gelernt“ (Methode: Predict-Observe-Explain).
   **Augen zuhalten (Station 3, Wahl „Augen zuhalten“):** Ein fertig trainiertes Auto (`referenz_netz.pkl`) fährt allein. Mit den Tasten 1–5 schaltet man einzelne Augen
   (Sensoren) ab und sieht live, ob es noch fährt. Im Gehirn bekommt das abgeschaltete Auge ein rotes Kreuz. Das Netz ist so klein,
   dass man nachprüfen kann, was es wirklich braucht.
   Mit E beendet man eine Station („Das hast du gelernt“). Auch „Letzte Strecke“ in Station 1 beginnt wieder mit Zufallsnetzen.
6. **Schummel-Modus (Station 3, Wahl „Schummeln“, Taste C wie Cheat):** Punkte gibt es nur noch fürs Nicht-Crashen, Checkpoints zählen nicht. Nach einigen
   Versuchen fahren die Autos im Schneckentempo (Runde ca. 18 s statt ca. 6 s), denn wer schnell im Ziel ist, sammelt weniger Punkte: KI lernt, was belohnt wird, nicht was gemeint ist.
   Mit Pfeil hoch/runter stellt man stufenweise ein, wie stark Überleben gegenüber Fortschritt zählt (0–100 %).
   Bis 25 % fahren die Autos noch normal, ab 50 % kippt es ins Schneckentempo.

| Vorlage | Scan: Foto (links) → Strecke (rechts) |
|---|---|
| ![Vorlage](docs/vorlage.png) | ![Scan](docs/scan_beispiel.png) |

**Scannen ohne Vorlage:** Jedes helle Blatt geht. Mit dunklem Stift eine geschlossene Linie ohne Kreuzung zeichnen, das Blatt
quer vor die Kamera halten und warten, bis die Strecke grün nachgezogen wird. Dann Leertaste. Blasser Bleistift klappt nur bei gutem
Licht und wenn das Blatt das Bild fast ausfüllt.

*Das Scan-Beispiel stammt von einem künstlich erzeugten Testfoto (schräg, mit Schatten und Rauschen).*

## Wie die Autos lernen

- **Augen:** 5 Abstandssensoren (links, schräg links, vorne, schräg rechts, rechts), Reichweite 200 px.
- **Gehirn:** ein kleines neuronales Netz, das mit **NEAT** entsteht (NeuroEvolution of Augmenting Topologies,
  Bibliothek `neat-python`). NEAT verändert sowohl die Gewichte als auch die Form des Netzes, es kann also Knoten
  und Verbindungen hinzufügen.
- **Ausgänge:** Lenken (±6° pro Frame) und Gas (2–7 px pro Frame).
- **Bewertung (Fitness):** Checkpoints entlang der Strecke, dazu ein Bonus für schnelle Runden. Wer nicht weiterkommt
  (z. B. weil es im Kreis fährt), scheidet nach 150 Frames aus.
- **Fortpflanzung:** NEAT teilt die Autos in Arten mit ähnlichen Netzen ein, gemessen meist nur 1 Art, selten 2 (im Spiel: gleiche Farbe = gleiche Art). In jeder Art fahren die 2 besten
  unverändert weiter, die besten 20 % werden Eltern, und alle anderen fallen weg.
- **Damit es nicht nur eine Strecke auswendig lernt:** Jedes Netz fährt jede Strecke in beide Richtungen,
  jeweils einmal normal und einmal mit schmalerer Straße. Groß gezeigt wird die normale Fahrt, die drei anderen laufen danach auf kleinen Strecken im Schnelldurchlauf.

## Ergebnisse (Messungen)

Kurzfassung. Verfahren, Vergleiche und alle Werte stehen in [`docs/messungen.md`](docs/messungen.md), Rohdaten in
[`messdaten/`](messdaten).

| Frage | Ergebnis |
|---|---|
| Fahren die Autos am Anfang gegen die Wand? | Ja. Bestes Auto in Versuch 1: 8 % der Strecke (Median, 10 Läufe). 0 von 2000 Zufallsnetzen schaffen die Runde |
| Wann klappt in Station 1 die erste ganze Runde? | nach 5 bis 14 Versuchen, Median 8,5 (30 Läufe), im Median nach 48 s Zuschauen (10 Läufe) |
| Fahren die Netze auch auf neuen Strecken? | 139 von 140 Runden auf 7 Strecken, die sie nie gesehen haben |
| Wie lernt das Netz in Station 2? | ganze Runden von 60: ohne Lernen 0, nach 10 Lernrunden 0, nach 30 Lernrunden 3, nach 100 Lernrunden 54 |
| Was passiert mit Schummel-Belohnung? | Die Autos kriechen: Runde etwa 18 s statt 5,8 s (Median, je 10 Läufe) |
| Braucht das Auto alle Augen? | ganze Runden von 20: alle Augen an 20, eines aus je nach Auge 2 bis 13 |
| Kann man das Netz lesen? | Mehr Platz schräg links: lenkt nach links (9 von 10 Netzen). Mehr Platz schräg rechts: lenkt nach rechts (9 von 10) |

Station 2 ist mit programmierten Testfahrern gemessen, nicht mit Menschen.

## Starten

Unter Windows reicht ein Doppelklick auf `start.bat` (installiert beim ersten Mal die Pakete und startet im Vollbild).

```bash
pip install -r requirements.txt

python start.py              # DAS Programm für die Con (Scan -> Training), --vollbild für Vollbild
python train.py            # nur Training auf track2 (oder: python train.py track1)
python train.py --zeige    # gespeichertes bestes Netz fahren lassen
python train.py --schummel # Training im Schummel-Modus
python beispiele.py        # selbst fahren, KI lernt aus deinen Beispielen
python augen.py            # Augen zuhalten mit dem festen Referenz-Netz
python messungen.py        # alle Messungen, Ergebnisse als CSV in messdaten/ (ohne Fenster, dauert länger)
python scan.py foto.jpg    # ein Foto einer Zeichnung scannen
python make_vorlage.py     # Zeichenvorlage neu erzeugen
```

**Tasten in `start.py`:**

- Bedienung per Maus (Knöpfe)
- 1–3 = Station wählen
- Station 1: M = Strecke malen, B = fertige Strecke
- E = Station beenden
- N = Menü (nächster Besucher)
- Station 2: W/A/S/D fahren, Enter oder Klick = fertig (KI sortiert), Enter = KI lernen lassen, danach Enter = mitlenken (KI korrigieren)
- Station 3: 1–3 = Tipp abgeben, C = Schummeln an/aus, ↑/↓ = Belohnung mischen, 1–5 = Auge zu/auf
- F = Vollbild
- Esc = Ende

## Tests

```bash
python tests/test_smoke.py   # Simulation, Training ohne Fenster, Scan (läuft auch automatisch bei jedem Pull Request)
```

## Dateien

| Datei | Inhalt |
|---|---|
| [`start.py`](start.py) | Programm für die Con: ein Fenster mit Scan-Bildschirm, Training und Backup-Strecken |
| [`train.py`](train.py) | NEAT-Training und Anzeige (Autos, Fortschritt, Gehirn) |
| [`beispiele.py`](beispiele.py) | Lernen aus Beispielen: selbst fahren, kleines Netz (5-8-2) lernt per Gradientenabstieg |
| [`sortieren.py`](sortieren.py) | Clustering: k-Means sortiert die Lagen deiner Fahrt in drei Gruppen, ohne deine Tasten zu sehen (unüberwachtes Lernen) |
| [`augen.py`](augen.py) | Augen zuhalten: ein fertig trainiertes Auto fährt, Sensoren lassen sich einzeln abschalten |
| [`referenz_netz.pkl`](referenz_netz.pkl) | festes Netz für Station 3 und das Menü (trainiert am 21.12. mit den damaligen NEAT-Werten, 30 Versuche auf `track2`, schafft alle 16 Runden auf den 8 Strecken). Das Netz aus Station 1 (`bestes_netz.pkl`) ist nach wenigen Versuchen noch zu schwach: nach 5, 10, 20 Versuchen 0, 15, 20 von 20 Runden mit allen Augen |
| [`stationen.py`](stationen.py) | Menü, Erklärungen und „Das hast du gelernt“ der drei Stationen |
| [`malen.py`](malen.py) | Strecke mit der Maus malen (Station 1, Taste M) |
| [`messungen.py`](messungen.py) | alle Messungen (Lernkurve, Verallgemeinerung, Schummel-Modus, Belohnungs-Regler, Augen zuhalten, Gehirne, Lernen aus Beispielen, Mitlenken, Reaktionszeit, fauler Mitlenker, fremde Strecken, Übungsfahrten, festes Netz, Wartezeit, Lerntempo, Lernrunden, Bremse) |
| [`messdaten/`](messdaten) | Rohdaten der Messungen als CSV (Grundlage der Diagramme auf dem Poster) |
| [`docs/`](docs) | [Messungen im Detail](docs/messungen.md), [Protokoll der Änderungen](docs/entwicklung.md), Bilder |
| [`grafik.py`](grafik.py) | Aussehen: Rennstrecke aus der Straßenmaske (Randlinien, Kerbs, Kies, Rasen, Bäume, Tribüne) und Autos |
| [`sim.py`](sim.py) | Simulation: Strecke als Pixelmaske, Auto mit Sensoren, Checkpoints, Fitness |
| [`scan.py`](scan.py) | Kamera-Scan: Vorlage mit Markern oder freies Blatt, Linie, Mittellinie, Straße |
| [`make_vorlage.py`](make_vorlage.py) | Zeichenvorlage A4 mit ArUco-Markern |
| [`make_track.py`](make_track.py) | erzeugt die Teststrecken `track1` und `track2` |
| [`teststrecken/`](teststrecken) | 6 unbekannte Strecken für den Overfitting-Test |
| [`assets/`](assets) | Rennwagen von oben (`auto_lack.png` wird in der Farbe der Art eingefärbt, `auto_teile.png` liegt darüber) (erzeugt mit `python grafik.py`) und Schriften Barlow / Barlow Condensed (OFL) |
| [`config-neat.txt`](config-neat.txt) | NEAT-Einstellungen (50 Autos, 5 Eingänge, 2 Ausgänge) |

## Stand

- Fertig: geführtes Spiel mit 3 Stationen (Evolution, Sortieren und Nachmachen mit Mitlenken, Schummeln und Augen zuhalten), Rennstrecken-Grafik, Strecke malen, Scan, Zeichenvorlage, Messungen mit 10 bis 20 Läufen.
- Noch offen: Test mit echtem Ausdruck und Webcam (bisher nur künstliche Fotos). Alle Messungen zum Nachmachen nutzen programmierte Testfahrer: Ob Menschen genauso gut vorfahren und mitlenken, ist noch nicht geprüft.

## Lizenz

MIT, siehe [`LICENSE`](LICENSE).
