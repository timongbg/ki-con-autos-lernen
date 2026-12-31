# Warum so? Die Grundentscheidungen

Stand 31.12.2026. Zahlen aus `messung_varianten.py` (Regeln vor dem Messen im Skript festgelegt), Rohdaten in
`messdaten/varianten*.csv`. Ehrlich getrennt: was eine Quelle stützt, was gemessen ist, was Wahl ohne Vergleich ist.

## Autos
- **Grund:** Erfolg und Scheitern sieht jeder sofort, auch ohne Vorwissen. Lenken lernen ist eine alte, gut untersuchte
  Aufgabe: ALVINN lenkte 1989 ein echtes Fahrzeug nach menschlichen Beispielen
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

  Entscheidend ist, **wohin** die Sensoren schauen: ohne schräge Sensoren geht es fast nie. 7 waren etwas besser als 5,
  nach Korrektur für acht Vergleiche aber nicht gesichert (p = 0,019).

## Reichweite 200 Pixel
- **Ehrlich:** eine Wahl ohne Vergleich. Gemessen ist sie nicht die beste: mit 100 px kam die erste Runde im Median nach
  6 statt 9 Versuchen (auf allen 7 Gegenproben-Strecken gleich gut oder besser), mit 300 px nach 15,5.
- **Warum:** nicht die Sichtweite, sondern die Größe der Zahlen, die ins Netz gehen (Abstand geteilt durch Reichweite).
  200 px mit verdoppelten Zahlen: Median 5. 100 px mit halbierten Zahlen: 10,5. Unsere Vermutung: Bei kleinen
  Startgewichten braucht die Evolution größere Eingaben, um kräftig zu lenken. Die Vermutung selbst ist nicht geprüft.
- Beim Lernen aus Beispielen (Station 2) macht es wenig aus: 286, 277 und 271 von 300 Runden (100, 200, 300 px).

## Lenken und Gas
- **Grund:** die beiden Grundbedienungen eines Autos (TORCS hat zusätzlich eine Bremse). Weil das Netz das Tempo wählt,
  kann es nach der ersten Runde noch besser werden, und man sieht das an der Rundenzeit.
- **Gemessen:** ohne Gas (festes Tempo) kam die erste Runde später (Median 15 statt 9 Versuche) und die beste Rundenzeit war
  8,7 statt 5,8 s. Das feste Tempo war 4 px je Bild; andere feste Tempi sind nicht verglichen.

## 50 Autos
- **Gemessen:** 20 Autos: Median 17,5 Versuche, 11 von 30 Läufen nie. 100 Autos: Median 8. Je gefahrenem Auto sind 50
  sparsamer als 100 (rund 450 statt 800 Fahrten bis zur ersten Runde). 50 ist ein brauchbarer Mittelweg, kein Optimum.

## NEAT
- **Grund:** lernt ohne Beispielantworten, nur aus Punkten, beginnt mit dem kleinsten Netz und baut es aus
  ([Stanley und Miikkulainen 2002](https://nn.cs.utexas.edu/pub-view.php?PubID=114)). Das Wachsen lässt sich zeigen.
- **Ehrlich:** Für diese Aufgabe ist das Wachsen nicht nötig. Ein festes Netz war auf `track2` etwas schneller (Median 7,5
  statt 9) und schaffte 140 von 140 unbekannte Runden, NEAT 320 von 420.
- **Nicht gemessen:** andere Lernverfahren, etwa PPO (Reinforcement Learning mit Gradienten).

## Grenzen
Alle Vergleiche ändern nur eine Sache, mit 30 Läufen auf einer Strecke (Gegenprobe: 7 Strecken, je 20). Die Simulation
hat keine Trägheit, kein Rutschen und kein Sensorrauschen.
