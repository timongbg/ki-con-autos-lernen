# Studie mit 100 Strecken nach gezeichneten Vorlagen

Frage: Ab welchem Versuch (je 50 Autos) schafft NEAT die erste ganze Runde?

- Stufen: je 2 Strecken pro Stufe von Hand gezeichnet (`studie5/vorlagen/`), daraus je 25 (gespiegelt, leicht verformt,
  andere Richtung, anderer Start). Die Stufen sind vor der Messung durch die Zeichnung festgelegt.
- Je Strecke 30 Zufallsstarts, Grenze 40 Versuche. Gemessen mit dem Spielstand a1a7cb9 (Streuung der Startwerte 0,2).
- `python studie5.py erzeugen`, `python studie5.py messen`, Daten: `messdaten/studie5_kurve.csv`.

| Stufe | Median | Mittelwert (nie = 40) | Runde bis Versuch 15 | keine bis 40 |
|---|---|---|---|---|
| leicht | 2 | 2,3 | 100 % | 0 von 750 |
| mittel | 6 | 7,1 | 95 % | 6 von 750 |
| schwer | 9 | 11,4 | 86 % | 39 von 750 |
| sehr schwer | 9 | 10,9 | 90 % | 33 von 750 |
| alle | 7 | 7,9 | 93 % | 78 von 3000 |

Grenzen: 2 Vorlagen je Stufe, die 25 Strecken einer Stufe sind sich also ähnlich. "Schwer" und "sehr schwer"
unterscheiden sich in diesen Zahlen nicht.
