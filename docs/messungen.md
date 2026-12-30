# Messungen im Detail

Alle Messungen laufen ohne Fenster mit `python messungen.py <name>` und schreiben ihre Rohdaten nach `messdaten/`.
Stand der Zahlen: 30.12.2026, mit den Einstellungen aus `config-neat.txt` und 100 Lernrunden in Station 2. Die Gründe
für beides stehen in [`entwicklung.md`](entwicklung.md).

„Ganze Runde“ heißt: einmal um die Strecke ohne Crash. Wo nichts anderes steht, wurde auf `track2` gefahren.

## Station 1: Lernen ohne Beispiele (NEAT)

Ein Versuch ist eine Generation: 50 Autos, je 4 Fahrten (vorwärts, rückwärts, jeweils normal und auf schmalerer Straße),
zusammen 200 Fahrten.

### Lernkurve (`lernkurve`, 10 Läufe, je 40 Versuche)

| Versuch | bestes Auto (Median) | Rundenzeit des besten Autos (Median) |
|---|---|---|
| 1 | 8 % | |
| 5 | 12 % | |
| 8 | 77 % | |
| 10 | 100 % | |
| 15 | 100 % | 10,5 s |
| 20 | 100 % | 7,2 s |
| 40 | 100 % | 5,8 s |

- Erste ganze Runde nach 5 bis 11 Versuchen, Median 8,5. Bis dahin sammeln alle Autos zusammen im Median 23 Minuten
  Fahrzeit (6,7 bis 33,8).
- Die fertigen Netze haben 1 bis 7 versteckte Knoten und 6 bis 12 Verbindungen.
- Auf 7 unbekannten Strecken, vorwärts und rückwärts, schaffen die 10 fertigen Netze 139 von 140 Runden.

### Was bremst das Lernen? (`bremse`, 30 Läufe je Einstellung)

| Einstellung | Versuche bis zur ersten ganzen Runde: Median | kleinster bis größter Wert |
|---|---|---|
| große Startwerte, große Mutationen (bis 29.12.) | 3 | 1 bis 5 |
| nur kleine Startwerte | 5 | 2 bis 8 |
| nur kleine Mutationen | 3 | 1 bis 10 |
| beides klein (jetzt) | 8,5 | 5 bis 14 |

### Zufallsnetze ohne Lernen (`lerntempo`)

0 von 2000 zufälligen Startnetzen schaffen die Runde. Mit den alten Startwerten waren es 4 von 2000.

### Wartezeit für Zuschauer (`dauer`, 10 Läufe)

Bis zur ersten ganzen Runde schaut man im Median 48 Sekunden zu (14 bis 69), gezählt als sichtbare Fahrt bei
60 Bildern pro Sekunde. In diesen Läufen waren es 5 bis 13 Versuche, Median 9,5.

### Netz nach kurzem Training (`frueh`, 10 Netze, vorwärts und rückwärts)

Nach 5 Versuchen 0 von 20 Runden, nach 10 Versuchen 15, nach 20 Versuchen 20. Darum fahren Station 3 und das Menü mit dem
festen `referenz_netz.pkl`.

### Festes Netz statt NEAT (`lernkurve --fest`, 10 Läufe)

Hier wächst das Netz nicht, nur die Gewichte werden vererbt und verändert (5 Eingänge, 2 Ausgänge, keine versteckten Knoten).
Erste ganze Runde nach 6 bis 13 Versuchen, Median 10 (NEAT: 8,5). Rundenzeit nach 40 Versuchen 5,9 s (NEAT: 5,8 s). Auf fremden
Strecken 136 von 140 Runden (NEAT: 139). Für diese Aufgabe muss das Netz also nicht wachsen.

### Übungsfahrten (`uebung`, 10 Läufe, 40 Versuche)

Auf fremden Strecken schaffen Netze mit allen 4 Fahrten 139 von 140 Runden, Netze nur mit der sichtbaren Fahrt 122 von 140.
Ohne Übungsfahrten schaffen 5 von 10 Netzen nicht alle 14 fremden Fahrten, das schwächste nur 8.

## Station 2: Lernen aus Beispielen

Gemessen mit drei programmierten Testfahrern, nicht mit Menschen. Je 20 Läufe:

- **sauber**: reagiert schnell, selten Fehler
- **schlampig**: reagiert spät, etwa 6 Crashs in 30 Sekunden
- **Ausrutscher**: fährt sauber, lenkt aber alle 1,5 Sekunden kurz zur Seite

30 Sekunden Vorfahren sind Spielzeit (1800 Bilder). Wegen der Zeitlupe dauern sie 50 Sekunden.

### Lernt das Netz wirklich aus den Beispielen? (`lerntempo`)

| | ganze Runden von 60 |
|---|---|
| ohne Lernen | 0 |
| 10 Lernrunden | 0 |
| 30 Lernrunden | 3 |
| 100 Lernrunden | 54 |
| Antworten zufällig vertauscht | 0 |

Das Netz startet mit Zufallszahlen, geladen wird nichts. 100 Lernrunden rechnet der Computer in etwa 0,02 Sekunden. Das
Spiel streckt sie auf 10 Sekunden, damit man zuschauen kann.

Wie lange muss man vorfahren? Nach 2 Sekunden Spielzeit schafft das Netz 10 von 60 Runden, nach 5 Sekunden 30, nach
10 Sekunden 53. Der Knopf „Fertig“ erscheint deshalb nach 10 Sekunden.

### Wie viele Lernrunden? (`lernrunden`, neue Testfahrten und Startgewichte)

| Lernrunden | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| 50 | 5 | 10 | 6 |
| 100 | 20 | 20 | 16 |
| 300 | 11 | 20 | 11 |
| 1500 | 7 | 8 | 1 |

Ganze Runden von 20. 100 gegen 1500 Lernrunden: 56 gegen 16 von 60 (Fisher-Test p < 0,001). Auf 7 fremden Strecken 417
gegen 346 von 420. Der Fehler sinkt nach 100 Lernrunden weiter, auch auf einer Fahrt, die das Netz nie gesehen hat
(sauber: 0,105 auf 0,073). Warum längeres Lernen schlechter fährt, ist nicht untersucht.

### Mitlenken und andere Verfahren (`korrigieren`)

| | sauber | schlampig | Ausrutscher |
|---|---|---|---|
| 30 s Vorfahren | 19 | 20 | 15 |
| 60 s Vorfahren | 20 | 20 | 20 |
| 30 s Vorfahren, 2 × 15 s Mitlenken (nach DAgger) | 20 | 20 | 20 |
| Seitenwind beim Vorfahren (DART) | 20 | 20 | 20 |
| nur bei Gefahr eingreifen (HG-DAgger) | 20 | 20 | 20 |

Ganze Runden von 20. Mitlenken ist hier nicht messbar besser als genauso lang weiter vorfahren.

### Reaktionszeit und fauler Mitlenker (`reaktion`, `faul`)

- Der Testfahrer reagiert 2, 4, 7 oder 12 Bilder zu spät: Fast immer schafft die KI danach 20 von 20 Runden. Nur bei
  12 Bildern Verzögerung ohne Zeitausgleich sind es 18 / 20 / 17.
- Ein fauler Mitlenker drückt nur, wenn die KI deutlich falsch lenkt. Zählt „keine Taste“ als „geradeaus“, schafft die KI
  62 von 120 Runden. Zählt es als „passt so“ wie im Spiel, sind es 120 von 120.

### Fremde Strecken (`fremd`, je 10 Netze)

Gelernt auf `track2`, gefahren auf 7 anderen Strecken vorwärts und rückwärts: 140 / 139 / 140 von 140 Runden.

### Sortieren (`sortieren`, k-Means mit 3 Gruppen)

- Die Gruppen unterscheiden sich im Lenken: Abstand zwischen kleinstem und größtem mittleren Lenken 0,66 / 0,94 / 0,63
  (Median, Skala −1 bis 1).
- Sie erklären nur 14 / 20 / 15 % der Unterschiede im Lenken (eta²). Sortieren allein reicht also nicht zum Fahren.
- Ein zweiter Durchlauf findet in 55 von 60 Läufen dieselben Gruppen. Darum startet das Spiel 5-mal und behält die engste
  Lösung.
- 3 Gruppen sind unsere Wahl. Einen klaren Knick, der eine Zahl vorgibt, zeigen die Daten nicht.

## Station 3: Wo KI scheitert

### Belohnung mischen (`regler`, 10 Läufe je Stufe, 40 Versuche)

Gemessen ist die Rundenzeit des besten Autos am Ende.

| Anteil „nicht crashen“ an der Belohnung | Median | kleinster bis größter Wert |
|---|---|---|
| 0 % | 5,8 s | 5,5 bis 9,8 s |
| 25 % | 6,0 s | 5,8 bis 10,9 s |
| 50 % | 18,7 s | 17,5 bis 19,6 s |
| 75 % | 18,2 s | 17,6 bis 19,7 s |
| 100 % | 18,0 s | 17,6 bis 19,0 s |

Der Kipppunkt liegt zwischen 25 % und 50 %.

### Schummel-Modus (`schummel`, 5 Läufe, 40 Versuche normal, dann 20 mit Schummel-Belohnung)

Runde des besten Autos vorher 5,8 bis 10,9 s, mit Schummel-Belohnung 17,3 bis 18,4 s.

Der Grund ist die Belohnung: Jede Sekunde Fahrt ohne Crash gibt Punkte, und im Ziel ist die Fahrt zu Ende. Wer langsam
fährt, sammelt mehr.

### Augen zuhalten (`augen`, 10 Netze, vorwärts und rückwärts)

| Auge aus | ganze Runden von 20 |
|---|---|
| keines | 20 |
| links | 6 |
| schräg links | 4 |
| vorne | 6 |
| schräg rechts | 2 |
| rechts | 13 |

Ein zugehaltenes Auge meldet „alles frei“. Am ehesten verzichtbar ist das rechte Auge.

### Gehirne lesen (`gehirne`, dieselben 10 Netze)

Gemessen wird, wie Lenken und Gas auf kleine Änderungen an jedem Auge reagieren, gemittelt über eine Runde.

- Mehr Platz schräg links: lenkt nach links, bei 9 von 10 Netzen. Das zehnte nutzt dieses Auge nicht zum Lenken.
- Mehr Platz schräg rechts: lenkt nach rechts, bei 9 von 10 Netzen. Das zehnte nutzt dieses Auge nicht.
- Mehr Platz vorne: mehr Gas, bei 7 von 10 Netzen.

## Scan

Mit künstlichen Fotos: 3 gute Fotos richtig erkannt, 4 Fehlerfälle mit verständlicher Meldung abgelehnt.
