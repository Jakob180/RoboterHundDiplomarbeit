# Zusammenbau und Kalibrierung

Kurzanleitung für den Bau von Nova. Ausführlich steht alles in
`neuronales-netz-plan.md` (Abschnitt 5.4 und 5.5).

## 1. Vor dem Bau festlegen

Diese Punkte lassen sich nach dem Zusammenbau nur noch mühsam ändern.

**Kanäle:** Es gilt die Tabelle in Abschnitt 3. Die blauen Nummern am alten,
zerlegten Hund (je Bein Knie/Oberschenkel/Schulter = 0/1/2, 12/13/14, 4/5/6,
8/9/10) gelten nicht mehr: andere Kanäle und andere Reihenfolge. Wollt ihr lieber
die alte Belegung, muss sie in `src/servos.py` (`JOINTS`) eingetragen werden.
Vorne ist dort, wohin der X-Pfeil des Lagesensors zeigt (Kopf).

**Strom für die Servos:** Ein Servo an der Schraubklemme des PCA9685 geht (so
war der Prüfstand), 12 nicht. Zusammen ziehen sie in Spitzen weit über 10 A (bis
ca. 3 A je Servo), dafür sind Schraubklemme und Leiterbahnen der Platine nicht
gemacht. Deshalb eine eigene Verteilung:

- Vom LiPo (XT60) mit dickem Kabel (z. B. 1,5 mm²) zu einem Verteiler (Wago-
  oder Lüsterklemmen), von dort Plus und Minus zu den Servos.
- Das Signalkabel (orange/gelb) jedes Servos bleibt am PCA9685, nur Plus (rot)
  und Minus (braun) kommen vom Verteiler.
- Minus von LiPo, PCA9685 und Pi müssen verbunden sein, sonst verstehen die
  Servos das Signal nicht.
- Not-Aus bleibt wie am Prüfstand: XT60 abziehen. Mehr dazu (Sicherung,
  Schalter) im Plan, Abschnitt 4.4.

**Kabel für den Lagesensor und den I2C-Bus:** Beim Servo-Test am 2.12.2026 hat
der Strom eines einzigen Servos den I2C-Bus gestört (der Bus hing, Messwerte
fehlten). Im Hund hängen 12 Servos am selben Bus wie der Lagesensor. Deshalb:

- I2C-Kabel (Pi ↔ PCA9685 ↔ Lagesensor) so kurz wie möglich, SDA und SCL mit
  Masse verdrillen.
- Weg von den dicken Servo-Stromkabeln und den Servokabeln führen, nicht
  parallel daneben, höchstens im rechten Winkel kreuzen.
- Steckbrücken nicht lose wackeln lassen (festkleben oder löten), ein
  wackelnder Kontakt lässt den Bus genauso hängen.

**Lagesensor einbauen:** flach auf den Rahmen, möglichst in die Mitte (nahe am
Schwerpunkt), fest verschraubt oder geklebt, nicht auf Schaumstoff. Am
einfachsten so, wie die Software es erwartet: **Chip nach oben, X-Pfeil nach
vorne** (zum Kopf). Sitzt er anders, die Lage notieren (wohin X, wohin Z
zeigt), dann wird `MOUNT` in `src/mpu6050.py` angepasst. Nach dem Einbau ein
kurzer Kipp-Test (Hund nach vorne und zur Seite neigen), ob die Richtungen
stimmen.

**Servokabel:** an den Beinen entlang bündeln, mit etwas Spiel an den Gelenken
(die Beine bewegen sich), und weg vom Lagesensor.

**Platz für Lidar und Kamera (später SLAM):** Der Betreuer hat SLAM erwähnt
(Nova baut eine Karte und weiß, wo er ist), dafür kommt später ein Lidar dazu,
eventuell eine Kamera. Beim Bau schon einplanen: oben auf dem Rumpf eine Stelle
für das Lidar, mittig und so hoch, dass die Beine den Rundumblick nicht
verdecken; vorne Platz für die Kamera; Kabelweg zum Pi (meist USB). Zusammen ca.
150 bis 250 g, das wird vorher in der Simulation geprüft, weil die Servos laut
Messung eher schwach sind.

## 2. Vorher messen

Bevor die Teile verschraubt sind:

- **Wiegen:** alle gedruckten Teile, die Powerbank, Schrauben und Lager
  zusammen. Servo (67 g), Pi (46 g), PCA9685 (13 g) und LiPo (265 g) sind
  schon gewogen.
- **Beinlängen:** gemessen (22.11.2026) und im Modell eingetragen: Oberschenkel
  125 mm, Unterschenkel 122 mm bis zur Mitte des Fußrings, dazu der runde Fuß
  (20 mm), also 142 mm bis zum Boden. Am fertigen Hund noch einmal von Achse
  zu Achse nachmessen, dazu den seitlichen Versatz (Mitte Schulter-Sternhorn bis
  Mitte Oberschenkel, von vorne; im Modell 55 mm) und den Abstand der
  Schulterachsen vorne bis hinten (im Modell 186 mm).

## 3. Servos

- Alle 15 Servos stehen auf 90° und sind nummeriert (20.11.2026). **Nicht mehr
  von Hand verdrehen**, sonst stimmt die Mittelstellung nicht mehr.
- 12 kommen in den Hund, 3 bleiben Ersatz.
- Kanäle am PCA9685:

| Bein | Schulter | Oberschenkel | Knie |
|---|---|---|---|
| vorne links (FL) | 0 | 1 | 2 |
| vorne rechts (FR) | 3 | 4 | 5 |
| hinten links (RL) | 6 | 7 | 8 |
| hinten rechts (RR) | 9 | 10 | 11 |

Schreib dir beim Einbauen auf, welche Servo-Nummer an welchem Gelenk sitzt.

## 4. Hörner aufstecken: Stehpose bei 90°

![So stehen die Beine, wenn alle Servos auf 90° stehen](bilder/zusammenbau-stehpose.png)

Die Hörner kommen so auf die Servos (die ja auf 90° stehen), dass das Bein in
der **Stehpose** ist:

- **Schulter:** Hüftstück waagrecht, das Bein hängt von vorne gesehen
  senkrecht nach unten.
- **Oberschenkel:** knapp 50° aus der Senkrechten **nach hinten** geneigt. Das
  Knie liegt hinter der Schulter.
- **Knie:** Unterschenkel im rechten Winkel (90°) zum Oberschenkel. Der Fuß
  steht dann ungefähr senkrecht unter der Schulter.

Das Horn rastet nur in Stufen ein (bei 25 Zähnen alle 14,4°). Nimm die
Stellung, die am nächsten dran ist. Den Rest (bis ca. ±7°) gleicht die
Kalibrierung aus. Die rechten Beine sind spiegelbildlich, dort drehen die
Servos andersherum. Das ist normal, die Kalibrierung merkt das.

So steht Nova bei 190 mm Höhe (Schulterachse über dem Boden). Gelenke mit
Kugellagern: 688ZZ (8 × 16 × 5 mm), je Bein eins an Schulter, Hüfte und Knie.

## 5. Kalibrieren (am Pi)

Hund **aufbocken** (Beine hängen frei), jemand hält den XT60-Stecker, Servostrom an:

    cd ~/nova
    git pull
    .venv/bin/python src/calibrate.py --hardware

Das Programm geht alle 12 Gelenke nacheinander durch. Es bewegt immer nur
eins, höchstens 10° auf einmal und langsam. Für jedes Gelenk:

1. Mit `+2`, `-5`, `+0.5` usw. drehen, bis die **Bezugslage** erreicht ist, dann `ref`.
2. `dir`: Das Gelenk dreht 5°, du sagst, ob es in die Plus-Richtung ging (`j`/`n`).
3. Langsam in eine Richtung bis kurz vor den Anschlag (bevor etwas anstößt),
   dann `min`. In die andere Richtung, dann `max`.
4. `ok`. Mit `q` kannst du jederzeit abbrechen.

| Gelenk | Bezugslage (`ref`) | Plus-Richtung (`dir`) |
|---|---|---|
| Schulter | Bein von vorne gesehen senkrecht | Bein geht nach außen |
| Oberschenkel | Oberschenkel von der Seite gesehen senkrecht | Oberschenkel nach vorne |
| Knie | Knie im rechten Winkel (Geodreieck) | Knie weiter zu (mehr gebeugt) |

Gespeichert wird nach jedem Gelenk in `~/nova-kalibrierung.json`. Abbrechen
und später weitermachen geht: `--joint FR_lower` macht nur ein Gelenk.
Meldet das Programm, dass die Stehpose außerhalb der Grenzen liegt, sitzt
das Horn um einen Zahn versetzt: umstecken und das Gelenk neu kalibrieren.

Danach die Datei auf den Laptop holen und als `calibration.json` ins Repo
legen (macht Claude): Ab dann rechnen `servos.py`, die Hauptschleife und
auch die Simulation mit den echten Werten.

## 6. Erste Bewegungen (Plan 5.5)

Immer aufgebockt anfangen, jemand am Stecker:

    .venv/bin/python src/controller.py --hardware --seconds 10

Ohne `--policy` und ohne `--speed` steht Nova nur auf: Liegepose senden,
Servostrom an, Enter, langsam aufstehen, stehen, hinlegen. Danach Schritt
für Schritt: `--speed 50`, dann das Netz mit `--policy
model/policies/nova_residual_v2.onnx --k 0.25`. Mit `--log logs/lauf1.csv`
wird jeder Takt mitgeschrieben.
