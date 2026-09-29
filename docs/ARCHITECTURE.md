# Arquitectura de TTF

## Separación de capas

| Capa | Paquete | Entrada | Salida |
|---|---|---|---|
| Frontend | `app/streamlit_app.py` | acciones del usuario | `StudyConfig` editado; visualización de resultados |
| Configuration manager | `ttf/config.py` | JSON o formulario | `StudyConfig` (dataclasses serializables) |
| Data processing | `ttf/data` | archivo CSV o XLSX | `DataFrame` de solo lectura, metadatos (SHA-256), perfil de variables |
| Study design | `ttf/design` | datos + `population`, `time_zero`, `treatment`, `outcome`, `censoring`, `horizon`, `center` | `Cohort`: copia con variables derivadas `ttf_*`, flujo, registro, problemas |
| Confounding adjustment | `ttf/adjustment` | cohorte + `covariates`, `propensity_score`, `weighting` | `AdjustmentResult`: PS, pesos, balance, positividad |
| Outcome analysis | `ttf/outcome` | muestra ponderada + `survival`, `horizon` | `SurvivalAnalysis` o `PointOutcomeAnalysis`, `BootstrapResult` |
| Sensitivity analysis | `ttf/sensitivity.py` | datos + configuración + lista de `SensitivitySpec` | tabla comparativa |
| Validation engine | `ttf/validation.py` | problemas de todas las capas | lista de 15 comprobaciones, bloqueo ante problemas críticos |
| Reporting engine | `ttf/reporting` | `AnalysisResult` | tablas, figuras, texto, lista TARGET, informe HTML |
| Export | `ttf/export/scripts.py` | `StudyConfig` | scripts Python, R y Stata |
| Código en vivo | `ttf/export/live.py` | `StudyConfig`, paso actual | secciones de los scripts equivalentes a cada paso |
| Economic evaluation | `ttf/economics` | resultado de la emulación + `economics` + archivo de costos vinculado | caso base, incertidumbre, figuras e informe de costo-efectividad (no modifica el análisis clínico) |

Ninguna capa lee el estado de la interfaz. Cada función de análisis recibe la sección pertinente de `StudyConfig` y devuelve objetos estructurados que conservan estimaciones, errores estándar, IC 95%, valores p, diagnósticos, tablas y metadatos.

## Correspondencia con los objetos conceptuales de la especificación

| Especificación | `StudyConfig` |
|---|---|
| `study_design` | `population`, `time_zero`, `horizon`, `center` |
| `treatment_definition` | `treatment` |
| `outcome_definition` | `outcome`, `censoring` |
| `covariate_definition` | `covariates` |
| `ps_model` | `propensity_score` |
| `weighting_method` | `weighting` |
| `survival_model` | `survival` |
| `sensitivity_analysis` | `sensitivity` |

## Trazabilidad

```
archivo original (SHA-256)
  -> ttf_row (posición de la fila en el archivo)
  -> criterios de elegibilidad (FlowStep por criterio)
  -> ttf_treat, ttf_t0, ttf_time, ttf_event, ttf_end_reason (ProcessingLog)
  -> ttf_ps, ttf_weight_untruncated, ttf_weight (ProcessingLog)
  -> modelos (Cox, KM, RMST) con la configuración que los produjo
  -> informe y scripts
```

La base analítica exportada contiene las columnas originales de las filas incluidas y todas las variables derivadas, por lo que cada estimación puede reconstruirse desde los datos fuente.

## Validación

Los códigos de problema (`Issue.code`) se asignan a una etapa del asistente (`Issue.step`), lo que permite mostrar el estado ✓, ⚠ o ✕ en la barra lateral, y a una de las 15 comprobaciones de `validation.CHECKS`. `run_analysis` lanza `AnalysisBlockedError` cuando existe algún problema crítico.

## Extensión

* Un nuevo método de ponderación se añade en `adjustment/weighting.compute_weights`, en `config.METHOD_ESTIMAND` y en los generadores de scripts.
* Un nuevo método de PS se añade como función paralela a `fit_logistic_ps` que devuelva un `PSModel`.
* Un nuevo tipo de análisis de sensibilidad se añade en `sensitivity.expand` como transformación de la configuración.
