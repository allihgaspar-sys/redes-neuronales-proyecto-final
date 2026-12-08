# Tarjeta de modelo: CNN para cortes de TC renal

## Detalles del modelo
- **Modelo final:** E3: CNN de 4 bloques con doble convolución y BatchNorm (checkpoint `E3`), elegido por el mayor F1 macro medio de validación entre E3, E4, E5 y EfficientNetB0.
- **Entrada:** corte de TC 2D en RGB, redimensionado a 224×224, píxeles 0–255.
- **Salida:** probabilidades de 4 clases: `cyst`, `normal`, `stone`, `tumor`.
- **Tamaño y costo:** 1 208 548 parámetros, 2.59 GMACs por imagen, 4.49 ms por imagen (lotes de 32, GPU de Colab), 41.7 min de entrenamiento.
- **Marco:** TensorFlow/Keras. Semillas 42, 1 y 2.

## Uso previsto
- Investigación y docencia: estudio de arquitecturas CNN y de protocolos de evaluación sin fuga de datos.
- **No** es un dispositivo médico, no tiene validación clínica y no debe usarse para diagnóstico ni triaje de pacientes.

## Datos
- Conjunto público de TC renal de cuatro clases (Islam et al., 2022). Se recibieron 11 756 imágenes; se eliminaron 1 225 duplicados exactos (hash SHA-256 de píxeles) y quedaron 10 531.
- Los casi-duplicados se agruparon con embeddings de ResNet50 (distancia coseno ≤ 0.04, 3 431 grupos). La partición agrupada (6 558 / 1 916 / 2 057) estratifica por clase y vista y no comparte grupos.
- No hay identificador de paciente ni metadatos DICOM (edad, sexo, equipo, hospital).

## Métricas (prueba, evaluada una vez)

| Métrica | Valor |
|---|---|
| Exactitud | 0.876 (IC 95 % [0.862, 0.890]) |
| F1 macro | 0.876 (IC 95 % [0.863, 0.891]) |
| Familia, 3 semillas | exactitud 0.863 ± 0.026, F1 macro 0.858 ± 0.026 |
| F1 por clase (cyst / normal / stone / tumor) | 0.893 / 0.866 / 0.870 / 0.876 |
| Baseline Random Forest de histogramas | exactitud 0.796 |

Los intervalos se calcularon con bootstrap de 1 000 remuestreos sobre las imágenes de prueba. Como varias imágenes pueden venir del mismo paciente, los intervalos reales son más anchos.

## Riesgos y limitaciones
- **Fuga residual:** los grupos aproximan los estudios, pero cortes lejanos de un mismo paciente pueden seguir en particiones distintas. El desempeño en pacientes nuevos puede ser menor.
- **Atajos visuales:** Grad-CAM muestra activaciones sobre la pelvis, la columna o la mesa del tomógrafo en parte de los errores. El modelo puede depender de rasgos ajenos al riñón.
- **Error más frecuente:** tumor → normal (76 imágenes, 14.0 % de la clase real). Un falso negativo de tumor es el error clínicamente más grave.
- **Cambio de dominio:** fue entrenado con cortes JPG de una sola fuente. No se evaluó con otros tomógrafos, protocolos o poblaciones.
- **Calibración:** no se calibraron las probabilidades. Los errores de alta confianza existen (ver `cnn/results/figures/final_errores_test_top10.png`).

## Equidad
No se puede auditar el desempeño por sexo, edad o etnia porque el conjunto no incluye esos atributos. Se reporta el desempeño por clase y por vista (axial/coronal) en `cnn/results/tables/final_reporte_test_{axial,coronal}.csv`. Antes de cualquier uso con pacientes habría que evaluar subgrupos demográficos y de equipo.

## Reproducción
`python cnn/train_cnn.py --base_dir <BASE> --exp E3 --seed 42` y `--final` (ver README).
