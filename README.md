# Wie lernt eine KI? Autos lernen fahren, mit und ohne Beispiele

Exponat für die **KI-Con 2027 (11.01.2027)** · Einzelarbeit, Timon Gemberg-Wiesike, HSD

Ein Rennspiel, in dem man selbst erlebt, wie eine KI lernt: einmal ohne Beispiele, nur aus Belohnung (Station 1), einmal mit
Beispielen (Station 2), und wo beides scheitert (Station 3). In Station 1 zeichnen Besucher eine Rennstrecke
(mit der Maus oder auf Papier mit Kamera-Scan), und 50 simulierte Autos lernen live, diese Strecke zu fahren.
Niemand programmiert ihnen das Fahren ein: Die besten Autos jedes Versuchs bekommen „Kinder“ (gemischte und leicht
veränderte Kopien ihrer Gehirne). Anfangs tut sich wenig, auf unserer Teststrecke mit den Standardwerten meist nach 8 bis 15 Versuchen, manchmal viel später, schafft das erste Auto die Runde.

| Station 1, Versuch 1: reiner Zufall, alle fliegen raus | Station 1, Versuch 8: In Versuch 7 kam das erste Auto ganz herum |
|---|---|
| ![Versuch 1](docs/fenster_versuch1.png) | ![Versuch 8](docs/fenster_spaeter.png) |

Die Bilder zu Station 2 und zum Duell stammen aus Läufen mit einem simulierten Fahrer, nicht mit einem Menschen.

Station 2: Alle 20 Lernrunden fährt ein Auto mit dem Netz von genau diesem Moment los. Die Zahl am Auto nennt die Lernrunden.

![Das Netz lernt](docs/netz_lernt.png)

Duell: NEAT und das Netz aus der eigenen Fahrt auf derselben Strecke.

![Duell](docs/duell.png)

Was wann und warum geändert wurde, steht in [`docs/entwicklung.md`](docs/entwicklung.md).

## Ablauf auf der Con

Das Programm ist ein geführtes Spiel: **„Wie lernt eine KI?“** Im Startmenü wählt man eine von drei Stationen oder das Duell
(klicken oder Taste 1–4). Jede beginnt mit einer kurzen Erklärung. Die Stationen 1 bis 3 enden mit
**„Das hast du gelernt“** (Station 1 und 2 mit Taste E, Station 3 nach dem vierten Experiment), das Duell mit einer Ergebnistafel.

| Station | Was man tut | Was man lernt |
|---|---|---|
| 1 Ohne Beispiele | Strecke malen, scannen oder fertige nehmen; 7 Werte einstellen (Startgewichte, Mutation, Autos, Augen, Sichtweite, Lenkung, Tempo); 50 Autos lernen durch Ausprobieren | KI kann ohne Beispiele lernen, nur mit Ziel und vielen Versuchen (Neuroevolution, Lernen aus Belohnung) |
| 2 Mit Beispielen | selbst fahren (WASD), die KI sortiert die Lagen (Clustering), ein Netz macht es nach | KI lernt aus Beispielen und kann dabei auch Fehler übernehmen (überwachtes Lernen); Sortieren allein bringt ihr das Fahren nicht bei (unüberwachtes Lernen) |
| 3 Wo KI scheitert | vier kurze Experimente: tippen, zusehen, Auflösung | KI lernt, was belohnt wird, nicht was gemeint ist; ohne passende Beispiele oder Sensoren scheitert sie |
| 4 Duell | NEAT (Station 1) und das Netz aus der eigenen Fahrt (Station 2) lernen dieselbe Strecke und treten gegeneinander an, erst mit gleicher Fahrzeit (30 s bis 5 min wählbar), dann nach viel mehr Übung für NEAT | Mit Beispielen reicht wenig Fahrzeit; ohne Beispiele braucht es viel mehr, dafür zählt das Tempo |

```
Menü  ->  Station (Erklärung -> Spiel)  ->  E = „Das hast du gelernt“  ->  Menü   (N = nächster Besucher)
```

![Startmenü](docs/menue.png)

Die einzelnen Teile:

1. **Zeichnen:** Auf ein weißes Blatt zeichnet man *eine* geschlossene Linie. Es geht auch mit der Vorlage ([`vorlage_a4.pdf`](vorlage_a4.pdf)), dann durch den Start-Pfeil.
2. **Scannen (oder malen):** Die Kamera sucht die Linie (bei der Vorlage über vier Ecken-Marker, ArUco). Aus der Linie wird eine Straße
   in der gewählten Breite (schmal, normal oder breit), sie hängt also nicht vom Stift ab.
   Ohne Papier geht es auch: Mit „Strecke malen“ (Taste **M**) malt man die Strecke direkt mit der Maus (`malen.py`), Loslassen startet das Lernen.
3. **Lernen:** 50 Autos fahren gleichzeitig. Rechts im Bild sieht man, wie weit das beste Auto kommt, und sein „Gehirn“ live.
4. **Selbst fahren (Station 2):** Der Besucher wählt, wie lange er vorfährt (30 Sekunden bis 5 Minuten auf der Uhr, im Spiel wegen der Zeitlupe 0,6-mal so viel), und fährt mit WASD (A/D lenken, W Gas, S bremsen; Pfeiltasten gehen auch). Danach sortiert k-Means (`sortieren.py`) die Lagen in drei Gruppen, ohne die Tasten zu sehen, und zeigt, was man in jeder Gruppe im Schnitt gedrückt hat (Clustering, unüberwacht). Dann lernt ein kleines Netz
   per Gradientenabstieg aus den Beispielen, ihn nachzumachen, und fährt danach allein. Scheitert die KI, klickt man eine Stelle der
   Strecke an, übt ab dort noch einmal, und sie lernt mit alten und neuen Beispielen weiter.
5. **Vier Experimente (Station 3, `experimente.py`):** Erst tippt man mit 1–3, was passiert. Dann sieht man je nach Experiment etwa eine Drittelminute bis eine Minute zu, danach
   steht da, warum es so kam (Methode: Predict-Observe-Explain). „Punkte fürs Fahren“ lernt live mit neuen Zufallszahlen; die anderen Netze sind vorher trainiert. „Punkte fürs Fahren“, „Auge zu“ und „Einseitig geübt“ gehen auch auf einer selbst gemalten Strecke (bei „Punkte“ wird die Straße dafür breiter).
   - **Punkte fürs Fahren:** 1 Punkt pro gefahrenem Meter. Auf breiterer Straße mit stärkerer Lenkung drehen die Autos Kreise, statt ins Ziel zu fahren.
   - **Auge zu:** Das zugehaltene Auge meldet „alles frei“, das Auto fährt zur blinden Seite. Danach kann man selbst beliebig Augen zuhalten.
   - **Einseitig geübt:** Das Netz hat nur Linkskurven gesehen und scheitert an der ersten Rechtskurve.
   - **Auswendig gelernt:** Das Netz kennt nur seinen Ort. Eine Kurve wird verlegt, und es fährt die alte Straße.

| Station 2: Stelle zum Üben wählen | Station 3: Punkte fürs Fahren | Station 3: auswendig gelernt |
|---|---|---|
| ![Stelle wählen](docs/stelle_waehlen.png) | ![Im Kreis](docs/im_kreis.png) | ![Auswendig](docs/auswendig.png) |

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
- **Ein Versuch = eine Fahrt aller 50 Autos,** und die sieht man. Geübt wird nur die gezeigte Strecke.

## Ergebnisse (Messungen)

Kurzfassung. Verfahren, Vergleiche und alle Werte stehen in [`docs/messungen.md`](docs/messungen.md), Rohdaten in
[`messdaten/`](messdaten).

| Frage | Ergebnis |
|---|---|
| Fahren die Autos am Anfang gegen die Wand? | Ja. Bestes Auto in Versuch 1: 8 % der Strecke (Median, 30 Läufe). 0 von 2000 Zufallsnetzen schaffen die Runde auf der Teststrecke. Auf leichteren Strecken kommt das vor ([docs/studie.md](docs/studie.md)) |
| Wann klappt in Station 1 die erste ganze Runde? | mit den Standardwerten auf unserer Teststrecke im Median in Versuch 13 bis 14 (29 von 30 Läufen innerhalb von 30 Versuchen), siehe [`entscheidungen.md`](docs/entscheidungen.md) |
| Fahren die Netze auch auf neuen Strecken? | oft: 320 von 420 Runden auf 7 Strecken, die sie nie gesehen haben |
| Wie lernt das Netz in Station 2? | ganze Runden von 60: ohne Lernen 0, nach 10 Lernrunden 0, nach 30 Lernrunden 37, nach 200 Lernrunden 59 |
| Klappt das auch bei schwierigen Fahrern? | Testfahrer, der wie ein Mensch vorausschaut und oft crasht: 277 von 300 Runden. Früher waren es 12 (anderes Lernziel, ohne Spiegeln, weniger Lernrunden) |
| Hilft es, eine Stelle nachzuüben? | oft: programmierte Testfahrer kommen nach zwei Runden in 163 von 176 Fällen über die Stelle, mit Menschen nicht geprüft (docs/messungen.md, „Kurve üben: hilft das?“) |
| NEAT oder Nachmachen? | NEAT nach 20 Versuchen (Median 63 Minuten Fahrzeit aller Autos) fährt gegen das Netz aus 30 s Vorfahren schneller (7,9 gegen 13,6 s), das Netz aus Beispielen schafft öfter fremde Strecken (311 gegen 228 von 360) |
| Was passiert mit falscher Belohnung? | Punkte pro Meter: Auf der breiteren Straße mit doppelt so starker Lenkung kreisen am Ende Autos in 29 von 30 Trainings |
| Was, wenn Beispiele fehlen? | Nur Linkskurven geübt: rechtsherum 0 von 30 Netzen, mit beiden Richtungen 23 von 30 |
| Was, wenn sich die Strecke ändert? | Netz ohne Augen: 0 von 30 auf verlegter Straße, mit Augen 30 von 30 |
| Braucht das Auto alle Augen? | ganze Runden von 20: alle Augen an 17, eines aus je nach Auge 0 bis 13 |
| Kann man das Netz lesen? | Mehr Platz schräg links: lenkt nach links (8 von 10 Netzen). Mehr Platz schräg rechts: lenkt nach rechts (9 von 10) |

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
python augen.py            # Augen zuhalten mit einem fertigen Netz
python messungen.py        # Messungen zu Station 1 und frühere Fassungen, CSV in messdaten/ (ohne Fenster, dauert länger)
python messung_mensch.py   # Station 2 und Duell mit programmiertem Testfahrer
python messung_ueben.py    # „Kurve üben“: hilft das?
python messung_breite.py   # schmale, normale, breite Straße
python scan.py foto.jpg    # ein Foto einer Zeichnung scannen
python make_vorlage.py     # Zeichenvorlage neu erzeugen
```

**Tasten in `start.py`:**

- Bedienung per Maus (Knöpfe)
- 1–4 = Station wählen
- Station 1: M = Strecke malen, B = fertige Strecke, Leertaste = Papier scannen, W in Versuch 1 = neue Gehirne würfeln
- E = Station 1 und 2 beenden („Das hast du gelernt“)
- N = Menü (nächster Besucher)
- Station 2: W/A/S/D fahren, Enter oder Klick = fertig (KI sortiert), Enter = KI lernen lassen, danach Enter = an der Crashstelle üben oder die Kurvenzahl tippen, 1 bis 3 = Übezeit
- Station 2, weitere Tasten: 0–5 = Vorfahrzeit wählen, K = nach einer ganzen Runde trotzdem eine Kurve üben, V = neu vorfahren, R = Fahrt nochmal ansehen, L = beim Üben länger üben; im Duell: L = letztes Netz wieder nehmen
- Station 3: 1–4 = Experiment, 1–3 = Tipp, Enter = weiter, R = nochmal ansehen, bei „Auge zu“ danach selbst Augen zuhalten (1–5 oder klicken)
- Station 1, 2 und Duell: Leertaste halten = Zeitraffer, Z = springen (zur ersten ganzen Runde oder ans Ende)
- Strecke malen und scannen: 1–3 = Straße schmal, normal, breit
- F = Vollbild
- Esc = zurück ins Menü; im Menü beendet Esc das Programm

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
| [`experimente.py`](experimente.py) | die vier Experimente von Station 3 |
| [`station3/`](station3) | Strecken und gespeicherte Netze dafür, erzeugt mit [`station3_erzeugen.py`](station3_erzeugen.py) |
| [`eltern.py`](eltern.py) | Station 1: zeigt, wie aus zwei Eltern-Gehirnen ein Kind entsteht |
| [`kurven.py`](kurven.py) | Kurven einer Strecke finden und nummerieren (zum gezielten Üben) |
| [`duell.py`](duell.py) | Duell: NEAT gegen das Netz aus der eigenen Fahrt, erst bei gleicher Fahrzeit, dann nach 20 Versuchen und auf einer neuen Strecke |
| [`augen.py`](augen.py) | Augen zuhalten: ein fertig trainiertes Auto fährt, Sensoren lassen sich einzeln abschalten |
| [`referenz_netz.pkl`](referenz_netz.pkl) | festes Netz, das im Menü fährt (trainiert am 21.12. mit den damaligen NEAT-Werten, schafft alle 16 Runden auf den 8 Strecken) |
| [`stationen.py`](stationen.py) | Menü, Erklärungen und „Das hast du gelernt“ der drei Stationen |
| [`malen.py`](malen.py) | Strecke mit der Maus malen (Station 1, Taste M) |
| [`messung_breite.py`](messung_breite.py) | Station 1 auf schmaler, normaler und breiter Straße |
| [`messung_mensch.py`](messung_mensch.py) | Station 2 und Duell mit einem Testfahrer, der auf die Straße vorausschaut |
| [`messung_ueben.py`](messung_ueben.py) | misst, ob „Kurve üben“ hilft |
| [`messungen.py`](messungen.py) | Messungen (Lernkurve, Verallgemeinerung, Augen zuhalten, Gehirne, Lernen aus Beispielen, eine Stelle nachüben, nur Teile der Strecke sehen, frühere Fassungen mit Schummel-Belohnung und Mitlenken, Reaktionszeit, fauler Mitlenker, fremde Strecken, Übungsfahrten, festes Netz, Wartezeit, Lerntempo, Lernrunden, Bremse) |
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

- Fertig: geführtes Spiel mit 3 Stationen und Duell (Evolution, Sortieren, Nachmachen und gezieltes Üben, vier Experimente zum Scheitern), Rennstrecken-Grafik, Strecke malen, Scan, Zeichenvorlage, Messungen (Umfang je Messung in docs/messungen.md).
- Noch offen: Scan mit mehr echten Kameras und Räumen testen (bisher ein echtes Kamerabild, sonst nachgestellte). Alle Messungen zum Nachmachen nutzen programmierte Testfahrer: Ob Menschen genauso gut vorfahren und üben, ist noch nicht geprüft.

## Lizenz

MIT, siehe [`LICENSE`](LICENSE).
