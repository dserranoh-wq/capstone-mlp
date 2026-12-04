# Perceptrón multicapa: gradiente exacto y entrenamiento gobernado por el Hessiano

Código del capstone de Análisis Numérico (Universidad Nacional de Colombia, Sede Manizales, 2026-2).
Autores: Daniel David Serrano Hernández y Juan Pablo Ramírez Castrillón.

## Cómo reproducir los resultados

Requisitos: Python 3.13, NumPy 2.5 y SciPy 1.18 (versiones con las que se generaron las cifras).

```bash
pip install numpy scipy
OPENBLAS_NUM_THREADS=1 python mlp.py
```

El script tarda unos 20 s, fija las semillas y escribe `resultados.json` con todas las cifras del informe y del póster (experimentos E1–E7). Solo los tiempos de E3 cambian entre ejecuciones.

## Experimentos

| Exp. | Pregunta |
| --- | --- |
| E1 | ¿La retropropagación da el gradiente exacto? (comparación con la derivada de paso complejo) |
| E2 | ¿Qué precisión alcanzan las diferencias finitas según el paso ε? |
| E3 | ¿Cuánto cuesta el gradiente por retropropagación frente a diferencias finitas? |
| E4 | ¿Dónde está el umbral de estabilidad 2/λmax del gradiente descendente? |
| E5 | ¿Cómo influye el número de condición κ y qué logra estandarizar las entradas? |
| E6 | ¿Cómo se atenúa la señal de error con la profundidad? |
| E7 | ¿Vale el análisis local de estabilidad en un MLP no lineal? |

`resultados.json` es la ejecución oficial usada en el informe.
