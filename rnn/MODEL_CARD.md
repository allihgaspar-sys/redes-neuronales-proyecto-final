# Tarjeta de modelo: RNN para habla imaginada en EEG

## Detalles del modelo
- **Modelo final:** BiGRU(64) → BiGRU(32) → pooling por atención → Densa(32) → 9 clases (`rnn_F3_bp_bigru_attn`), elegido por F1 macro de validación entre 10 configuraciones de la entrega 3.
- **Entrada:** secuencia de log-potencia de corto plazo (ventana de 16 muestras, paso 8) de 5 bandas × 14 canales, es decir 15 pasos × 70 rasgos, normalizada con estadísticas de entrenamiento. Se calcula a partir de un fragmento de EEG de 1 s (128 muestras, Emotiv EPOC+, 128 Hz).
- **Salida:** probabilidades de 9 clases: Reposo, Ayuda, Baño, Dolor, Gracias, Hambre, No, Sed, Sí.
- **Tamaño y costo:** 87 818 parámetros, 1.27 M MACs por fragmento, 49 s de entrenamiento en GPU.
- **Entrenamiento:** AdamW (lr 1e-3, sin decaimiento de pesos), lote 64, hasta 200 épocas, parada temprana por F1 macro de validación (paciencia 40), dropout 0.3. PyTorch, semillas 42, 1 y 2.

## Uso previsto
- Investigación sobre decodificación de habla imaginada y sobre protocolos de evaluación en EEG.
- **No** debe usarse como interfaz de comunicación ni en decisiones sobre personas: su desempeño en registros nuevos es igual al azar.

## Datos
- EEGIS (Lara Arellano et al., Mendeley Data): 10 participantes, 4 044 fragmentos de 1 s, 9 clases y 337 ventanas de 8 s.
- Los fragmentos consecutivos comparten 48 muestras y cada 12 forman una ventana. La partición asigna ventanas completas: 233 / 52 / 52 (2 796 / 624 / 624 fragmentos).
- No hay identificador de participante, así que los mismos sujetos aparecen en entrenamiento y prueba.

## Métricas (prueba)

| Modelo | Partición | Exactitud | F1 macro |
|---|---|---|---|
| Azar | — | 0.111 | 0.111 |
| **Modelo final, 3 semillas** | por ventana | **0.105 ± 0.010** | **0.103 ± 0.010** |
| Modelo final, voto por ventana de 8 s | por ventana | 0.083 ± 0.022 | — |
| Random Forest, potencia por banda | por ventana | 0.085 | 0.081 |
| Modelo final (control con fuga) | aleatoria | 0.196 | 0.194 |
| Random Forest (control con fuga) | aleatoria | 0.283 | 0.271 |

La exactitud de entrenamiento llega a 0.98 y la pérdida de validación aumenta, lo que indica memorización. Con 52 ventanas de prueba, el error estándar de una exactitud de 0.11 es ≈ 0.043.

## Riesgos y limitaciones
- **Sin señal generalizable:** el modelo aprende rasgos propios de cada registro (sesión, impedancia, artefactos) y no los transfiere a registros nuevos. Las cifras altas que aparecen con particiones aleatorias se deben a la fuga.
- **Muestra pequeña:** 52 ventanas de prueba no permiten descartar una señal débil (por debajo de ≈ 8 puntos porcentuales).
- **Hardware de consumo:** 14 canales secos o semisecos, con baja relación señal-ruido para habla imaginada.

## Equidad
Sin identificadores ni datos demográficos no es posible evaluar el desempeño por sujeto, sexo o edad. Antes de cualquier uso aplicado se requiere una evaluación entre sujetos.

## Reproducción
Ver `README.md`, sección «Reproducir la línea RNN», y `scripts/run_rnn_entrega3.sh`.
