# Wie lernt eine KI? Autos lernen fahren, mit und ohne Beispiele

Exponat für die **KI-Con 2027 (11.01.2027)** · Einzelarbeit, Timon Gemberg-Wiesike, HSD

Ein Rennspiel, in dem man selbst erlebt, wie eine KI lernt: einmal ohne Beispiele, nur aus Belohnung (Mission 1), einmal mit
Beispielen (Mission 2), und wo beides scheitert (Mission 3). In Mission 1 zeichnen Besucher eine Rennstrecke
(mit der Maus oder auf Papier mit Kamera-Scan), und 50 simulierte Autos lernen live, diese Strecke zu fahren.
Niemand programmiert ihnen das Fahren ein: Die besten Autos jedes Versuchs bekommen „Kinder“ (leicht veränderte
Kopien ihres Gehirns), und so wird jeder Versuch besser.

| Versuch 1: fast alle fahren gegen die Wand | Versuch 6: die Autos fahren ganze Runden |
|---|---|
| ![Versuch 1](docs/fenster_versuch1.png) | ![Versuch 6](docs/fenster_spaeter.png) |

## Ablauf auf der Con

Das Programm ist ein geführtes Spiel: **„Wie lernt eine KI?“** Im Startmenü wählt man eine von drei Missionen
(klicken oder Taste 1–3). Jede beginnt mit einer kurzen Erklärung und endet mit **„Das hast du gelernt“** (Taste E).

| Mission | Was man tut | Was man lernt |
|---|---|---|
| 1 Ohne Beispiele | Strecke malen, scannen oder fertige nehmen; 50 Autos lernen durch Ausprobieren | KI kann ohne Beispiele lernen, nur mit Ziel und vielen Versuchen (Neuroevolution, Lernen aus Belohnung) |
| 2 Mit Beispielen | selbst fahren (WASD), die KI sortiert die Lagen (Clustering), ein Netz macht es nach | KI lernt aus Beispielen und übernimmt dabei Fehler, die immer wieder vorkommen (überwachtes Lernen); Sortieren allein bringt ihr das Fahren nicht bei (unüberwachtes Lernen) |
| 3 Wo KI scheitert | Schummel-Belohnung oder Augen zuhalten | KI lernt, was belohnt wird, nicht was gemeint ist; ein kleines Netz kann man prüfen |

```
Menü  ->  Mission (Erklärung -> Spiel)  ->  E = „Das hast du gelernt“  ->  Menü   (N = nächster Besucher)
```

![Startmenü](docs/menue.png)

Die einzelnen Teile:

1. **Zeichnen:** Auf der Vorlage ([`vorlage_a4.pdf`](vorlage_a4.pdf)) zeichnet man *eine* geschlossene Linie durch den Start-Pfeil.
2. **Scannen (oder malen):** Die Kamera findet die vier Ecken-Marker (ArUco) und richtet das Blatt gerade. Aus der Linie wird eine Straße
   mit fester Breite, damit die Breite nicht vom Stift abhängt.
   Ohne Papier geht es auch: Mit „Strecke malen“ (Taste **M**) malt man die Strecke direkt mit der Maus (`malen.py`), Loslassen startet das Lernen.
3. **Lernen:** 50 Autos fahren gleichzeitig. Rechts im Bild sieht man, wie weit das beste Auto kommt, und sein „Gehirn“ live.
4. **Selbst fahren (Mission 2):** Der Besucher fährt die Strecke 30 Sekunden Spielzeit (1800 Bilder, wegen der Zeitlupe 50 Sekunden auf der Uhr) mit WASD (A/D lenken, W Gas, S bremsen; Pfeiltasten gehen auch). Danach sortiert k-Means (`sortieren.py`) die Lagen in drei Gruppen, ohne die Tasten zu sehen, und zeigt, was man in jeder Gruppe im Schnitt gedrückt hat (Clustering, unüberwacht). Dann lernt ein kleines Netz
   per Gradientenabstieg aus den Beispielen, ihn nachzumachen, und fährt danach allein. Macht die KI Fehler, lenkt man mit (Enter),
   und die Tasten werden zu neuen Beispielen. Drückt man nichts, heißt das „passt so“: gespeichert wird dann, was die KI selbst tut.
   Ein blauer Ring zeigt dabei, was die KI gerade lenkt, ein gelber Punkt, was man drückt;
   unter dem Ergebnis steht, wie weit die KI nach den vorigen Lernrunden kam. So sieht man zwei Wege, wie KI lernt: durch Ausprobieren (Evolution) und aus Beispielen.
5. **Erst tippen (Mission 3):** Vor Schummeln oder Augen zuhalten tippt man mit 1–3, was passieren wird. Der Tipp steht am Ende unter
   „Das hast du gelernt“ (Methode: Predict-Observe-Explain).
   **Augen zuhalten (Mission 3, Wahl „Augen zuhalten“):** Ein fertig trainiertes Auto (`referenz_netz.pkl`) fährt allein. Mit den Tasten 1–5 schaltet man einzelne Augen
   (Sensoren) ab und sieht live, ob es noch fährt. Im Gehirn bekommt das abgeschaltete Auge ein rotes Kreuz. Das Netz ist so klein,
   dass man nachprüfen kann, was es wirklich braucht.
   Mit E beendet man eine Mission („Das hast du gelernt“). Geht man danach in Mission 1 zurück, lernt die Evolution dort weiter, wo sie aufgehört hat.
6. **Schummel-Modus (Mission 3, Wahl „Schummeln“, Taste C wie Cheat):** Punkte gibt es nur noch fürs Nicht-Crashen, Checkpoints zählen nicht. Nach einigen
   Versuchen fahren die Autos im Schneckentempo (Runde ca. 18 s statt ca. 6 bis 9 s, siehe Messungen): KI lernt, was belohnt wird, nicht was gemeint ist.
   Mit Pfeil hoch/runter stellt man stufenweise ein, wie stark Überleben gegenüber Fortschritt zählt (0–100 %).
   Bis 25 % fahren die Autos noch normal, ab 50 % kippt es ins Schneckentempo.

| Vorlage | Scan: Foto (links) → Strecke (rechts) |
|---|---|
| ![Vorlage](docs/vorlage.png) | ![Scan](docs/scan_beispiel.png) |

*Das Scan-Beispiel stammt von einem künstlich erzeugten Testfoto (schräg, mit Schatten und Rauschen).*

## Wie die Autos lernen

- **Augen:** 5 Abstandssensoren (links, schräg links, vorne, schräg rechts, rechts), Reichweite 200 px.
- **Gehirn:** ein kleines neuronales Netz, das mit **NEAT** entsteht (NeuroEvolution of Augmenting Topologies,
  Bibliothek `neat-python`). NEAT verändert sowohl die Gewichte als auch die Form des Netzes, es kann also Knoten
  und Verbindungen hinzufügen.
- **Ausgänge:** Lenken (±6° pro Frame) und Gas (2–7 px pro Frame).
- **Bewertung (Fitness):** Checkpoints entlang der Strecke, dazu ein Bonus für schnelle Runden. Wer nicht weiterkommt
  (z. B. weil es im Kreis fährt), scheidet nach 150 Frames aus.
- **Fortpflanzung:** NEAT teilt die Autos in Arten mit ähnlichen Netzen ein, gemessen meist 1–3 (im Spiel: gleiche Farbe = gleiche Art). In jeder Art fahren die 2 besten
  unverändert weiter, die besten 20 % werden Eltern, und alle anderen fallen weg.
- **Damit es nicht nur eine Strecke auswendig lernt:** Jedes Netz fährt jede Strecke vorwärts und rückwärts,
  jeweils einmal normal und einmal mit schmalerer Straße. Gezeigt wird nur die normale Fahrt vorwärts.

## Ergebnisse (Messungen)

| Test | Ergebnis |
|---|---|
| Lernkurve auf `track2` (10 Läufe, je 30 Versuche) | erste ganze Runde nach 1–6 Versuchen (Median 3); Rundenzeit des besten Autos (Median) 15,5 s nach 6 Versuchen, 5,8 s nach 30; fertige Netze mit 0–3 versteckten Knoten und 5–10 Verbindungen |
| Verallgemeinerung (die 10 fertigen Netze auf 7 nie gesehenen Strecken, vorwärts und rückwärts) | 140/140 ganze Runden |
| Overfitting, nur normal breit trainiert | auf unbekannten Strecken mit 40–50 px Breite 10/10, bei 32 px nur 7/10, bei 26 px 6/10 |
| Overfitting, mit Schmal-Training | 80/80 Fahrten auf 8 Strecken geschafft, auch bei 26 px Breite |
| Belohnungs-Regler (je Stufe 10 Läufe, 25 Versuche von vorn) | Runde des besten Autos (Median) bei 0 % / 25 % Überleben 6,3 s / 6,1 s, bei 50 % / 75 % / 100 % 18,5 s / 18,7 s / 18,4 s: der Kipppunkt liegt zwischen 25 % und 50 % |
| Schummel-Modus (5 Läufe, je 20 Versuche normal + 15 Schummel) | Runde des besten Autos 6,1–9,2 s normal, 17,5–19,8 s im Schummel-Modus |
| Augen zuhalten (10 Netze, je 15 Versuche trainiert, je eine Fahrt vorwärts und rückwärts) | ohne Einschränkung 20/20 ganze Runden; mit einem abgeschalteten Auge links 0, schräg links 2, vorne 0, schräg rechts 0, rechts 4 von 20: kein Auge ist überflüssig |
| Gehirne lesen (dieselben 10 Netze, wie stark Lenken und Gas auf jedes Auge reagieren, gemittelt über eine Runde) | mehr Platz schräg links → lenkt nach links (10/10 Netze), mehr Platz schräg rechts → lenkt nach rechts (10/10), mehr Platz vorne → mehr Gas (8/10) |
| Lernen aus Beispielen, programmierte Testfahrer (je 20 Läufe) | sauberer Fahrer (0 Crashs): KI schafft die Runde 10/20, schlampiger Fahrer (ca. 6 Crashs in 30 s): 9/20, Fahrer mit immer gleichem kurzen Ausrutscher (ca. 1,3 Crashs): 1/20. Das gilt für die 1500 Lernrunden im Spiel. Mit 100 Lernrunden sind es 19 / 20 / 15 (nächste Zeilen) |
| Lernt die KI wirklich nur aus den Beispielen? (`messungen.py lerntempo`; dieselben 3 Testfahrer, je 20 Läufe, gefahren auf track2) | Das Netz startet mit Zufallszahlen, geladen wird nichts. Ohne Lernen 0 von 60 ganzen Runden, mit zufällig vertauschten Antworten 0 von 60, nach den ersten 100 Lernrunden 54 von 60. Die reine Rechenzeit für alle 1500 Lernrunden liegt bei etwa 0,2 s, die Anzeige streckt sie auf etwa 4 s. Das geht so schnell, weil das Netz nur 66 Zahlen hat und jede der 1500 Lernrunden bis zu 1800 Beispiele nutzt. Wer auf track1 statt track2 vorfährt, bekommt nach 1500 Lernrunden 1 / 6 / 2 statt 10 / 9 / 1 von 20 Runden auf track2: Die Vorfahrstrecke macht also einen Unterschied |
| Wie viele Lernrunden? (`messungen.py lernrunden`; andere Testfahrten und andere Startgewichte, je 20 Läufe) | ganze Runden sauber / schlampig / Ausrutscher: nach 100 Lernrunden 20 / 20 / 16, nach 300 11 / 20 / 11, nach 1500 7 / 8 / 1 (100 gegen 1500 zusammen 56 gegen 16 von 60, Fisher-Test p < 0,001). Auf 7 fremden Strecken 417 gegen 346 von 420. Dabei sinkt der Fehler weiter, auch auf einer zweiten Fahrt, die das Netz nie gesehen hat (sauber 0,105 auf 0,073). Es ist also kein gewöhnliches Overfitting auf die Beispiele: Die Tasten genauer nachzumachen heißt nicht, besser zu fahren. Warum genau, ist nicht untersucht. Das Spiel nutzt 1500 Lernrunden |
| Warum lernt die Evolution so schnell? (`messungen.py lerntempo` und `messdaten/lernkurve*.csv`) | Ein Versuch sind 200 Fahrten (50 Autos, je 4 Fahrten). Bis zur ersten ganzen Runde sammeln die Autos im Median 7,7 Minuten Fahrzeit (1,9 bis 18 Minuten, alle Autos zusammen). Die Aufgabe ist klein: 12 Zahlen im Startnetz (10 Verbindungen, 2 Schwellenwerte), und 4 von 2000 Zufallsnetzen schaffen track2 ganz ohne Lernen |
| Mitlenken (DAgger) gegen andere Verfahren, dieselben 3 Testfahrer, je 20 Läufe | (alles mit 1500 Lernrunden) ganze Runden bei 30 s Vorfahren / 60 s Vorfahren / 30 s Vorfahren + 2 × 15 s Mitlenken: sauber 10 / 16 / 20, schlampig 9 / 14 / 14, mit Ausrutscher 1 / 1 / 13 von 20. Mitlenken ist nie schlechter als gleich lang weiterfahren und hilft am meisten bei einem wiederholten Fehler (13 statt 1 von 20, Fisher-Test p < 0,001; beim sauberen Fahrer 20 statt 16, p = 0,11). Seitenwind beim Vorfahren (DART): 14 / 11 / 4; nur bei Gefahr eingreifen (HG-DAgger): 15 / 6 / 0. Mit 100 Lernrunden schafft schon 30 s Vorfahren 19 / 20 / 15 und Mitlenken 20 / 20 / 20: Der große Vorteil des Mitlenkens gilt also nur für lange trainierte Netze |
| Unsichtbare Übungsfahrten (`messungen.py uebung`; 10 Samen, 30 Versuche auf track2, danach 7 nie gesehene Strecken vorwärts und rückwärts) | mit allen 4 Fahrten (vorwärts, rückwärts, je normal und schmaler) 140/140 ganze Runden, nur mit der sichtbaren Fahrt 122/140: 3 von 10 Netzen schaffen dann nur 8 von 14 fremden Fahrten. Die Übungsfahrten machen die Netze verlässlicher, kosten aber etwa 4- bis 5-mal so viel Rechenzeit (gemessen: rund 55 s statt 11 s je Samen) |
| Mitlenken mit einem „faulen“ Mitlenker, der nur drückt, wenn die KI deutlich anders lenkt als er (`messungen.py faul`; 3 Testfahrer, Reaktion 4 und 7 Bilder, Ausgleich 4, je 20 Läufe) | Gilt keine Taste als „geradeaus“ (Spiel bis 20.12.), wird die KI schlechter als ohne Mitlenken: 3 von 120 ganzen Runden. Gilt keine Taste als „passt so“ (Spiel ab 21.12.): 54 von 120 (Fisher-Test p < 0,001); sauber 16 und 17, schlampig 4 und 4, Ausrutscher 9 und 4 von 20. Beim fleißigen Mitlenker ändert sich fast nichts (90 gegen 89 von 120). Beim schlampigen Fahrer bleibt faules Mitlenken unter nur Vorfahren (4 statt 9 von 20) |
| Netz nach kurzem Training (`messungen.py frueh`; 10 Samen, track2 vorwärts und rückwärts, alle Augen an) | Wer Mission 1 nach 1, 2 oder 3 Versuchen beendet, hinterlässt ein Netz, das 2, 10 bzw. 12 von 20 Runden schafft. Deshalb fahren Mission 3 und das Menü mit dem festen `referenz_netz.pkl` (16 von 16 Runden auf allen 8 Strecken) |
| Nachmachen auf fremden Strecken (`messungen.py fremd`; Netz lernt 30 s Vorfahren auf track2, fährt dann track1 und 6 Teststrecken, je vorwärts und rückwärts; je Testfahrer 10 Läufe) | ganze Runden: eigene Strecke sauber 6 / schlampig 3 / Ausrutscher 0 von 10, fremde Strecken 123 / 94 / 119 von 140. Fremde Strecken sind für die KI aus Beispielen nicht schwerer als die eigene (track2 ist von allen die schwerste: 9 von 30 gegenüber 17 bis 30 von 30 auf jeder fremden). Das Netz kennt keine Orte, nur die 5 Abstände |
| Reaktionszeit beim Mitlenken (dieselben 3 Testfahrer, je 20 Läufe; beim Mitlenken reagiert der Fahrer verzögert, die Taste wird mit oder ohne Ausgleich von 4 Bildern der Lage zugeordnet) | ganze Runden von 20 nach dem Mitlenken, sauber / schlampig / mit Ausrutscher. Reaktion 2 Bilder: ohne Ausgleich 20 / 14 / 12, mit 20 / 11 / 13. 4 Bilder: ohne 11 / 11 / 8, mit **20 / 14 / 15**. 7 Bilder: ohne 0 / 4 / 5, mit **17 / 13 / 11**. 12 Bilder: ohne 1 / 2 / 1, mit 0 / 4 / 6. Zum Vergleich nur 30 s Vorfahren: 10 / 9 / 1. Im Spiel läuft Mitlenken in Zeitlupe 0,4 mit Ausgleich 4, 200 ms Reaktion sind dort etwa 5 Bilder. Ohne Ausgleich und bei zu später Korrektur hilft Mitlenken nicht. Der Testfahrer ist ein strenges Modell (er sieht nicht voraus). Ob Besucher schnell genug mitlenken, muss ein Test mit Menschen zeigen |
| Festes Netz 5 → 2 statt NEAT (nur Gewichte werden vererbt, 10 Läufe) | erste ganze Runde nach Median 3,5 Versuchen (NEAT: 3), Rundenzeit nach 30 Versuchen 5,7 s (NEAT: 5,8 s), ebenfalls 140/140 auf neuen Strecken. Für diese Aufgabe ist das Wachsen des Netzes also nicht nötig |
| Sortieren (Clustering, `messungen.py sortieren`; k-Means mit K = 3 auf den 5 Augenwerten der 30 s Vorfahren, ohne Tasten; 3 Testfahrer, je 20 Läufe) | Die Gruppen unterscheiden sich im Lenken: Median der Spreizung (kleinstes bis größtes mittleres Lenken, Skala −1 bis 1) 0,66 / 0,94 / 0,63 (sauber / schlampig / Ausrutscher). Sie erklären aber nur 14 / 20 / 15 % der Streuung des Lenkens (eta², Median): Sortieren allein reicht nicht zum Fahren. Ein zweiter Durchlauf mit anderen Zufalls-Starts findet in 55 von 60 Läufen dieselbe Gruppierung (mindestens 95 % der Lagen bleiben bei bester Zuordnung der Gruppennummern zusammen), in 5 Läufen eine etwas andere (63 bis 76 %): k-Means kann in verschiedenen Lösungen enden, darum startet das Spiel 5-mal und behält die engste. K = 3 ist unsere Wahl: Der Anteil der Streuung der Augenwerte, der innerhalb der Gruppen bleibt, sinkt von K = 2 (Median 0,66 bis 0,68) über K = 3 (0,39 bis 0,44) auf K = 4 (0,27 bis 0,30); die Abnahme wird kleiner, einen scharfen Knick gibt es nicht |
| Wartezeit in Mission 1 (10 Läufe, sichtbare Fahrt bei 60 Bildern/s) | erste ganze Runde nach Median 27 s Zuschauen (13–40 s; 95-%-Bootstrap-Intervall des Medians 22 bis 34 s, aus `messdaten/dauer.csv`, 10 000 Ziehungen), Median 3 Versuche (Intervall 2 bis 5) |
| Scan mit künstlichen Fotos | 3 gute Fotos richtig erkannt, 4 Fehlerfälle mit verständlicher Meldung abgelehnt |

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
python messungen.py        # alle Messungen aus der Tabelle oben, Ergebnisse als CSV in messdaten/ (ohne Fenster, dauert länger)
python scan.py foto.jpg    # ein Foto der Vorlage scannen
python make_vorlage.py     # Zeichenvorlage neu erzeugen
```

**Tasten in `start.py`:**

- Bedienung per Maus (Knöpfe)
- 1–3 = Mission wählen
- Mission 1: M = Strecke malen, B = fertige Strecke
- E = Mission beenden
- N = Menü (nächster Besucher)
- Mission 2: W/A/S/D fahren, Enter oder Klick = fertig (KI sortiert), Enter = KI lernen lassen, danach Enter = mitlenken (KI korrigieren)
- Mission 3: 1–3 = Tipp abgeben, C = Schummeln an/aus, ↑/↓ = Belohnung mischen, 1–5 = Auge zu/auf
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
| [`referenz_netz.pkl`](referenz_netz.pkl) | festes Netz für Mission 3 und das Menü (30 Versuche auf `track2`, schafft alle 16 Runden auf den 8 Strecken). Das Netz aus Mission 1 (`bestes_netz.pkl`) ist nach wenigen Versuchen oft noch zu schwach: nach 1, 2, 3 Versuchen 2, 10, 12 von 20 Runden mit allen Augen |
| [`missionen.py`](missionen.py) | Menü, Erklärungen und „Das hast du gelernt“ der drei Missionen |
| [`malen.py`](malen.py) | Strecke mit der Maus malen (Mission 1, Taste M) |
| [`messungen.py`](messungen.py) | Messungen aus der Tabelle „Ergebnisse“ (Lernkurve, Verallgemeinerung, Schummel-Modus, Belohnungs-Regler, Augen zuhalten, Gehirne, Lernen aus Beispielen, Mitlenken, Reaktionszeit, fauler Mitlenker, fremde Strecken, Übungsfahrten, festes Netz, Wartezeit, Lerntempo, Lernrunden) |
| [`messdaten/`](messdaten) | Rohdaten der Messungen als CSV (Grundlage der Diagramme auf dem Poster) |
| [`grafik.py`](grafik.py) | Aussehen: Rennstrecke aus der Straßenmaske (Randlinien, Kerbs, Kies, Rasen, Bäume, Tribüne) und Autos |
| [`sim.py`](sim.py) | Simulation: Strecke als Pixelmaske, Auto mit Sensoren, Checkpoints, Fitness |
| [`scan.py`](scan.py) | Kamera-Scan: Marker, Entzerrung, Linie, Mittellinie, Straße |
| [`make_vorlage.py`](make_vorlage.py) | Zeichenvorlage A4 mit ArUco-Markern |
| [`make_track.py`](make_track.py) | erzeugt die Teststrecken `track1` und `track2` |
| [`teststrecken/`](teststrecken) | 6 unbekannte Strecken für den Overfitting-Test |
| [`assets/`](assets) | Rennwagen von oben (`auto_lack.png` wird in der Farbe der Art eingefärbt, `auto_teile.png` liegt darüber) (erzeugt mit `python grafik.py`) und Schriften Barlow / Barlow Condensed (OFL) |
| [`config-neat.txt`](config-neat.txt) | NEAT-Einstellungen (50 Autos, 5 Eingänge, 2 Ausgänge) |

## Stand

- Fertig: geführtes Spiel mit 3 Missionen (Evolution, Sortieren und Nachmachen mit Mitlenken, Schummeln und Augen zuhalten), Rennstrecken-Grafik, Strecke malen, Scan, Zeichenvorlage, Messungen mit 10 bis 20 Läufen.
- Noch offen: Test mit echtem Ausdruck und Webcam (bisher nur künstliche Fotos). Alle Messungen zum Nachmachen nutzen programmierte Testfahrer: Ob Menschen genauso gut vorfahren und mitlenken, ist noch nicht geprüft.

## Lizenz

MIT, siehe [`LICENSE`](LICENSE).
