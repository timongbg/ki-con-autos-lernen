# Warum so? Die Grundentscheidungen

Stand 31.12.2026. Zahlen aus `messung_varianten.py`, Rohdaten in `messdaten/varianten*.csv`. Vorab festgelegt waren die
Regeln der Hauptmessung. Gegenprobe und Kontrollen kamen nach den ersten Ergebnissen dazu (erkundend). Ehrlich getrennt: was eine Quelle stützt, was gemessen ist, was Wahl ohne Vergleich ist.

## Autos
- **Grund:** Erfolg und Scheitern sieht jeder sofort, auch ohne Vorwissen. Lenken lernen ist eine alte, gut untersuchte
  Aufgabe: ALVINN lenkte 1989 ein echtes Fahrzeug, gelernt aus Beispielen (simulierte Straßenbilder)
  ([Pomerleau](https://www.ri.cmu.edu/publications/alvinn-an-autonomous-land-vehicle-in-a-neural-network/)), evolvierte Netze
  in Rennsimulationen gibt es seit Langem ([Togelius und Lucas 2005](https://arxiv.org/abs/cs/0611006)).
- **Nicht gemessen:** andere Aufgaben (z. B. laufende Figuren, Spiele). Das ist eine Wahl.

## Abstände statt Ort
- **Grund:** Wer nur Ort und Richtung kennt, lernt die Strecke auswendig. In Station 3 schafften solche Netze die verlegte
  Kurve in 0 von 30 Fällen (Netzgröße und Lernzeit waren dabei verschieden).
- Abstandssensoren zum Rand nutzt auch der Rennsimulator TORCS, mit 19 Sensoren von −90° bis +90°
  ([Handbuch](https://arxiv.org/abs/1304.1672)).

## 5 Sensoren
- **Grund:** deckt die vordere Hälfte ab, ist links und rechts gleich (nötig zum Spiegeln der Beispiele in Station 2) und
  lässt sich noch zeichnen und erklären.
- **Gemessen** (30 Läufe, `track2`, Versuch der ersten Runde im Median):

| Sensoren | 1. Runde | nie bis 40 | unbekannte Strecken |
|---|---|---|---|
| 3 (−90, 0, 90) | – | 29 von 30 | 21 von 420 |
| 3 (−45, 0, 45) | 11 | 0 | 316 von 420 |
| **5 (wie im Spiel)** | **9** | 1 | 308 von 420 |
| 7 (alle 30°) | 8 | 1 | 342 von 420 |

  Entscheidend ist, **wohin** die Sensoren schauen: ohne schräge Sensoren geht es fast nie. 3 schräge (−45, 0, 45) sind von
  5 nicht unterscheidbar (p = 0,25). 7 lernten schneller als 5 (p = 0,019, nach Holm-Korrektur 0,044; Gegenprobe:
  5 Strecken schneller, 2 gleich). Wir bleiben bei 5, weil es sich leichter zeigen und erklären lässt.

## Reichweite 200 Pixel
- **Ehrlich:** eine Wahl ohne Vergleich. Gemessen lernt das Spiel damit langsamer als möglich: mit 100 px kam die erste Runde
  im Median nach 6 statt 9 Versuchen (Gegenprobe: 5 Strecken schneller, 2 gleich), mit 300 px nach 15,5.
- **Warum:** nicht die Sichtweite, sondern wie groß die Schritte der Evolution im Verhältnis zu den Eingaben wirken. Ins Netz
  geht Abstand geteilt durch Reichweite. Auf `track2`, je 30 Läufe:

| Einstellung | 1. Runde im Median |
|---|---|
| wie im Spiel (200 px) | 9 |
| 200 px, Zahlen verdoppelt | 5 |
| 100 px, Zahlen halbiert | 10,5 |
| 300 px, Zahlen wie bei 100 px | 5 |
| Startgewichte 0,4 statt 0,2 | 7 |
| Mutationsschritt 0,4 statt 0,2 | 6 |

- Für das Spiel ist langsameres Lernen kein Nachteil: Startgewichte und Schritte sind absichtlich klein, damit man das
  Lernen sieht ([`entwicklung.md`](entwicklung.md)).
- Beim Lernen aus Beispielen (Station 2) macht die Reichweite wenig aus: 286, 277 und 271 von 300 Runden (100, 200, 300 px).

## Lenken und Gas
- **Grund:** die beiden Grundbedienungen eines Autos (TORCS hat zusätzlich eine Bremse). Weil das Netz das Tempo wählt,
  kann es nach der ersten Runde noch besser werden, und man sieht das an der Rundenzeit.
- **Gemessen:** mit festem Tempo 4 px je Bild kam die erste Runde auf `track2` später (Median 15 statt 9) und die Rundenzeit
  war schlechter (8,7 statt 5,8 s). Auf 7 anderen Strecken war es uneinheitlich (3 früher, 1 gleich, 3 später). Mit festem
  Tempo 7 (Vollgas) schaffte in 30 von 30 Läufen kein Auto die Runde: Man muss vor Kurven langsamer werden können.

## 50 Autos
- **Gemessen:** 20 Autos: Median 17,5 Versuche, 11 von 30 Läufen nie. 100 Autos: Median 8, braucht aber doppelt so viele
  Fahrten je Versuch (rund 800 statt 450 Fahrten bis zur ersten Runde). 50 ist ein brauchbarer Mittelweg, kein Optimum.

## NEAT
- **Grund:** lernt ohne Beispielantworten, nur aus Punkten, beginnt mit dem kleinsten Netz und baut es aus
  ([Stanley und Miikkulainen 2002](https://nn.cs.utexas.edu/pub-view.php?PubID=114)). Das Wachsen lässt sich zeigen.
- **Ehrlich:** Für diese Aufgabe ist das Wachsen nicht nötig. Ein festes Netz (10 Läufe) schaffte 140 von 140
  unbekannte Runden, NEAT mit denselben zehn Zufallsstarts 92 von 140 (über 30 Läufe 320 von 420; die neue Messung oben
  hat eigene Läufe und kommt auf 308). Ein Unterschied im Lerntempo (Median 7,5 gegen 9) ist nicht gesichert.
- **Nicht gemessen:** andere Lernverfahren, etwa PPO (Reinforcement Learning mit Gradienten).

## Einstellungen und Standard in Station 1 (seit 31.12.2026 abends)
Besucher dürfen vor dem Start 7 Werte verstellen: Startgewichte, Mutation, Autos, Augen, Sichtweite, Lenkung, Höchsttempo.
- **Warum:** selbst ausprobieren statt nur zuschauen. Daneben wartet das Auto am Start und zeigt seine Augen; es fährt
  erst nach dem Start, damit nichts beim Einstellen ablenkt.
- **Nur Station 1.** Stationen 2 bis 4 nutzen gespeicherte oder verglichene Netze und bleiben fest.
- **Alle 7 sichtbar:** Wunsch des Ausstellers. Nicht mit Besuchern getestet.
- **Sichtweite:** In Station 1 bekommt das Netz jeden Abstand geteilt durch 300 (die größte Sichtweite), also 0 bis 1.
  Grund: Vorher wurde durch die eingestellte Sichtweite geteilt. Dann änderte der Regler nebenbei die Größe der Zahlen und
  damit die Lenkstärke (siehe oben). Jetzt ändert er nur, wie weit das Auto sieht.
- **Neuer Standard:** Startgewichte 0,15, Mutation 0,25 (vorher 0,2 / 0,2), damit die erste Runde später kommt. Auf `track2`
  (30 Läufe): Median 13,5 Versuche statt 9, 20 Läufe in Versuch 8 bis 15, keiner früher, 9 in 16 bis 30, 1 ohne Runde. Auf
  7 anderen Strecken (je 20 Läufe): Median je Strecke 2 bis 15,5 (vorher 1 bis 11), 2 von 140 ohne Runde (vorher 2). Auf
  leichten Strecken klappt es also weiter nach wenigen Versuchen.
- **Ehrlich:** Die Werte wurden unter 6 Paaren nach diesem Ziel ausgesucht (`messdaten/varianten_teiler300.csv`,
  `varianten_standard_strecken.csv`). Die Sichtweiten 100 und 300 sind mit dem neuen Standard nicht gemessen.
- Alle Zahlen oben, die Stationen 2 bis 4 und `docs/messungen.md` beziehen sich auf den bisherigen Stand: Startgewichte und
  Mutation 0,2 (`config-neat.txt`, unverändert), Abstand geteilt durch 200.

## Grenzen
Je Vergleich wird eine Einstellung geändert, teils mit Nebenwirkungen (die Reichweite ändert auch die Zahlengröße,
Sensoren und Gas ändern die Netzgröße). 30 Läufe auf einer Strecke, Gegenprobe auf 7 Strecken mit je 20. Die Simulation hat
keine Trägheit, kein Rutschen und kein Sensorrauschen.
