# Pruebas de estrés

```bash
export RAY_AUTH_MODE=disabled
python -m pytest tests/stress -m "stress and not ray"   # datos, modelos y DB en proceso (~1 min)
python -m pytest tests/stress -m "stress and ray"       # sistema real con Ray (~2 min)
python -m pytest -m "not stress"                        # toda la suite menos estrés
```

| Fichero | Qué estresa |
|---|---|
| `test_stress_models.py` | Los 10 algoritmos con datos hostiles (columna constante, una clase, duplicados, 50/51 clases, 400 columnas, tamaño máximo), hiperparámetros en los bordes y fuera de rango, entradas de predicción hostiles, valores extremos permitidos por el catálogo, coste en disco, reanudación desde cada checkpoint posible |
| `test_stress_db.py` | 200 clientes, 1000 jobs de un cliente, tormentas de reintentos, reinicios con histórico, presupuestos de fallos (`max_lost`, `NEVER_STARTED`, `ARTIFACT_UNAVAILABLE`), caché e inferencia |
| `test_stress_system.py` | Ray + DB + 2 workers + HTTP: 10 usuarios concurrentes con los 10 algoritmos, avalancha de predicciones durante el entrenamiento, tormenta de `submit`/`upload`, cancelaciones en ráfaga, equidad de la cola, kNN grande, dataset de tamaño máximo, 4 averías encadenadas |

Las debilidades confirmadas están marcadas `xfail(strict=True)` con la causa en `reason`. La suite sigue en verde y,
si alguien corrige una de ellas, el test pasa a XPASS y falla para que se le quite la marca.
Las líneas `[métrica]` se ven con `-s`.
