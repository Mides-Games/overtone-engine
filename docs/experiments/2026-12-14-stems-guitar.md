# La guitarra separada como fuente de ataques (2026-12-14)

Pedido del dueño: "¿y si en vez de separar la batería para sacar los tiempos separamos
la guitarra, que es la que de verdad marca el ritmo? Es común que la batería se corra."
Si funciona, muchas pruebas; si no, buscar otras formas de subir los porcentajes.

**Veredicto: rechazado.** La guitarra sola hace que el motor rechace tres de cada
cuatro canciones de bandas; guitarra y batería juntas no ganan ninguna canción en held
out y pierden dos. No hay nada que pedir al servidor. Detalle abajo.

## 1. Qué puede separar Stemsplit

- Stemsplit (Mides-Games/stemsplit, nuestro U-Net) separa **cuatro** stems: drums, bass,
  vocals, other. **No tiene stem de guitarra.** Su "other" es todo lo que no es batería,
  bajo ni voz: en una canción de banda, sobre todo las guitarras (y teclados y pads).
  `STEMS_GUITAR` lee ese stem (`drum_signal.GUITAR_STEM = "other"`).
- El modelo con stem de guitarra conocido es **htdemucs_6s** de Demucs (guitar, piano,
  bass, drums, vocals, other). No está en esta PC ni se descargó: pesos de unas decenas de
  MB más PyTorch (cientos de MB), y sobre todo choca con la regla de licencias de
  Stemsplit ("no Demucs code or weights", nada entrenado con MUSDB18, que es no
  comercial). Su stem de guitarra tampoco es bueno según sus propios autores (el de piano
  lo declaran flojo). Usarlo sería una decisión del dueño, no un experimento.
- Pesos locales: `stemsplit-master/models/stemsplit.safetensors` (SHA-256 694c88…), que
  **no** son los del servidor (v0.2.0, 07e337…, el modelo de 30 épocas). No bajé los del
  servidor. Los números de abajo son con los pesos locales; la batería sola reproduce el
  resultado del servidor de 2026-11-15 en held out (−2,4 puntos, 0 arreglados / 1 roto),
  así que la diferencia de pesos no parece cambiar el veredicto.

## 2. Qué se implementó (rama `experiment/stems-guitar`)

- `params.STEMS_GUITAR` (apagado): el stem "other" como fuente de ataques del Rust core.
  Con `STEMS_DRUMS` también: los dos stems, cada uno normalizado a su pico, sumados.
- `params.STEMS_MIX_WEIGHT` (0): mezcla de vuelta el audio original (0 = solo stem).
- `params.STEMSPLIT_CACHE` (vacío): carpeta donde el bench guarda cada stem por audio y
  pesos (FLAC 24 bits + pico), para que cada variante separe una canción una sola vez.
  El worker nunca la usa.
- Experimentos `stems-guitar` y `stems-guitar-drums` en `overtone_runs.EXPERIMENTS`.
- Tests: `tests/test_overtone_signal.py::StemsGuitarTests` (separador falso: stem pedido,
  suma, mezcla, caché, fallo sin separador, experimentos registrados).

## 3. Cómo se midió

- Stage **bands-variable** completo en esta PC: 169 canciones del índice local, 160
  audios puntuados (118 dev / 42 held out, 674 / 227 mapas ranked), motor `app`, voto de
  Beat This! apagado, como las corridas del servidor. Lista de ranked: el osu!.db local
  (versión 20261118; el lector exige 20260924, pero sus guardas de formato pasan: 19 887
  mapas ranked/approved/loved).
- El baseline local reproduce el del servidor (master 449c419d, runs 428c5f / 2c021d):
  con el mismo lead, 33 de 33 canciones con el mismo veredicto.
- Puntuación: `bench/rankable.py` (`verdict`), lead ajustado en el dev de cada corrida,
  una canción pasa si alguno de sus mapas es rankable, pareado canción por canción,
  10 000 remuestreos sobre canciones (semilla 0).
- Script de comparación y corridas: fuera del repo (scratchpad de la sesión); los
  reportes quedaron en `%TEMP%/ovsg/runs/bands-variable/<variante>/interim-169.json`.

## 4. Resultados

Canciones rankable, baseline → variante, cambio con intervalo del 95 %:

| variante | split | canciones | rankable | cambio [IC 95 %] | arregladas / rotas | lead |
|---|---|---|---|---|---|---|
| stems-guitar | dev | 118 | 50,0 → 7,6 % | −42,4 [−51,7, −33,1] | 0 / 50 | +28,3 → +33,0 ms |
| stems-guitar | held out | 42 | 54,8 → 9,5 % | −45,2 [−59,5, −31,0] | 0 / 19 | |
| stems-guitar-drums | dev | 118 | 50,0 → 51,7 % | +1,7 [−1,7, +5,1] | 3 / 1 | +28,3 → +25,0 ms |
| stems-guitar-drums | held out | 42 | 54,8 → 50,0 % | −4,8 [−11,9, +0,0] | 0 / 2 | |
| stems-drums | dev | 118 | 50,0 → 51,7 % | +1,7 [−1,7, +5,1] | 3 / 1 | +28,3 → +22,0 ms |
| stems-drums | held out | 42 | 54,8 → 52,4 % | −2,4 [−7,1, +0,0] | 0 / 1 | |
| guitar+drums contra drums | dev | 118 | 51,7 → 51,7 % | +0,0 [−3,4, +3,4] | 2 / 2 | |
| guitar+drums contra drums | held out | 42 | 52,4 → 50,0 % | −2,4 [−11,9, +4,8] | 1 / 2 | |

Camino por canción (de 160): baseline 112 precisión / 47 legacy; guitarra 124
**rechazadas** / 35 legacy; guitarra+batería 125 precisión / 34 legacy. Una canción
(ONE OK ROCK - Re:make) no se decodifica en esta PC en ninguna variante.

**Por qué la guitarra sola falla.** En el primer minuto de seis canciones, la envolvente
de ataques del stem "other" es plana (percentil 95 / mediana 1,6-1,9, contra 3,1-6,7 del
stem de batería) y tiene el doble de picos (410-660 por minuto contra 230-390): guitarras
distorsionadas sostenidas más el ruido de la máscara. El core no encuentra un pulso
("No rhythmic pulse found") y rechaza la canción.

**El techo de elegir por canción.** Si un oráculo eligiera, canción por canción, la mejor
respuesta entre baseline y guitarra+batería: +2,5 puntos en dev (3 canciones) y **0** en
held out. Igual con la batería sola. Reglas sin el mapa (estabilidad, residuo, "si el
baseline fue legacy"): entre −1,7 y +0,8 en dev, 0 a −2,4 en held out.

**Costo** (esta PC, saturada por otras sesiones: tiempos orientativos). Análisis por
canción, mediana: baseline 58 s, guitarra 38 s (rechaza rápido), batería 64 s, guitarra+
batería 110 s (incluye separar). Separar una canción de 4,2 min: 1-3 min de pared y
0,9-1,1 GB (drums, other o ambos); en el servidor la batería sola costó 55-70 veces el
tiempo y 5-18 veces la RAM (2026-11-15).

**La guitarra mezclada 50/50 con el audio original** (`STEMS_MIX_WEIGHT=0.5`), en las
primeras 44 canciones del stage (32 dev / 12 held out, se corta ahí porque dev no gana):

| variante (44 canciones) | split | rankable | cambio [IC 95 %] | arregladas / rotas |
|---|---|---|---|---|
| guitarra + mezcla 50/50 | dev | 59,4 → 56,2 % | −3,1 [−15,6, +9,4] | 2 / 3 |
| guitarra + mezcla 50/50 | held out | 50,0 → 58,3 % | +8,3 [+0,0, +25,0] | 1 / 0 |
| guitarra + batería (las mismas 44) | dev | 59,4 → 62,5 % | +3,1 [−6,2, +12,6] | 2 / 1 |
| guitarra + batería (las mismas 44) | held out | 50,0 → 50,0 % | 0 | 0 / 0 |

Mezclar el audio de vuelta saca a la guitarra del rechazo (ninguna canción rechazada), pero
en dev pierde una canción neta; la de held out es una sola de 12. Por la regla de §3.1
(dev primero) no se corrió entero. (Una primera corrida dio error en casi todas las
canciones: un `select.py` de las herramientas locales tapaba el módulo de la biblioteca
estándar en el PYTHONPATH; nada del motor.)

## 5. Otras ideas para subir los porcentajes (bands, replay del servidor)

Con los bundles de master 449c419d (bands dev 428c5f / held out 2c021d; `replay.py
--check`: 114 de 114 audios reproducen), las 40 variantes de `overtone_runs.EXPERIMENTS`
que difieren de los defaults, re-medidas con `--relead`:

- Ninguna gana una canción en dev ni en held out.
- Pierden: `song-octave` y combinadas (−2,5 / −4,9 puntos), `change-on-beat` (−4,9 /
  −4,9), `drift-16-loose` (−4,9 / −2,4), `drift-32-loose`, `change-points-soft`,
  `octave-cap-off`, `tempo-runs-off`, `phrase-lines-off` (0 a −1,6 / 0 a −2,4).
- Las del tracker de v3 (`tracker-guard`, `piecewise`, `dbn-tracker`, `drummer`, …) dan 0
  porque el replay no ve los 49 audios que respondió v3: no quedan medidas por esto.

Dónde se pierden hoy las canciones de bands que no son curvas dibujadas (dev, 33
canciones): octava 12, tempo 11, líneas 6, offset 5. Las de tempo y líneas son casi
todas un cambio real de tempo que la grilla única de precisión no sigue (30.5) o el
tracker de v3 escribiendo 100-250 líneas; las de offset quedan a 10-16 ms, sin predictor
conocido (30.7).

## 6. Qué haría después

- **No** volver a la separación como fuente de ataques con Stemsplit: batería (dos
  veces), guitarra y ambas están medidas y ninguna gana held out; el techo por canción es
  de 3 canciones en dev y 0 en held out.
- Una guitarra de verdad necesitaría otro separador (htdemucs_6s u otro): es decisión de
  licencias del dueño, y el techo de arriba sugiere que tampoco movería mucho.
- Lo que sí mueve bands es escribir la segunda línea en un cambio real de tempo (30.5 /
  29.4) y el reparto de octava en canciones a ~200 BPM; ninguna de las dos se resuelve
  con otra fuente de ataques.
- Herramienta: en Windows, `overtone_runs.py worker --experiment X` fija los flags solo
  en el proceso padre; `corpus_b.run_analyses` analiza en procesos *spawn* que arrancan
  con los defaults, así que un experimento corrido así en Windows mide el baseline sin
  avisar. En Linux (el servidor) se hereda por *fork* y está bien. Acá se resolvió con un
  envoltorio local que aplica los flags en cada proceso; vale la pena arreglarlo en el
  repo (un `initializer` del pool) antes de otra medición local.
