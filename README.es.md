<p align="center"><img src="ttf/assets/ttf_icon.svg" width="120" alt="Icono de Target Trial Facilitator (TTF)"></p>

# Target Trial Facilitator (TTF)

**Español** | [English](README.md) | [Sitio web del proyecto (en inglés)](https://cgt1989.github.io/TTF/)

[![Versión](https://img.shields.io/badge/versi%C3%B3n-v2.0.0-2a78d6)](https://github.com/cgt1989/TTF/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25771105.svg)](https://doi.org/10.5281/zenodo.25771105)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-green)](LICENSE)
[![Pruebas y ejecutable](https://github.com/cgt1989/TTF/actions/workflows/build.yml/badge.svg)](https://github.com/cgt1989/TTF/actions/workflows/build.yml)
[![Python 3.10 o superior](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Interfaz: Streamlit](https://img.shields.io/badge/interfaz-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Idiomas de la interfaz: español e inglés](https://img.shields.io/badge/idiomas-espa%C3%B1ol%20%7C%20English-orange)](#idioma)
[![Plataformas: Windows y Linux](https://img.shields.io/badge/plataformas-Windows%20%7C%20Linux-lightgrey)](#instalación-y-uso)
[![Scripts exportados: Python, R y Stata](https://img.shields.io/badge/scripts-Python%20%7C%20R%20%7C%20Stata-informational)](#flujo-de-trabajo)

Aplicación web para el análisis reproducible de estudios observacionales mediante emulación de un ensayo objetivo (*Target Trial Emulation*, TTE). TTF guía al investigador desde la importación de la base de datos hasta un informe metodológico completo, registra cada decisión analítica y exporta scripts que reproducen el análisis en Python, R y Stata.

La versión v2.0.0 (October Release) implementa el diseño que describe la guía TARGET (Cashin et al., JAMA 2025): emulación de un ensayo pragmático de grupos paralelos con asignación individual y ajuste por confusores basales.

## Instalación y uso

```bash
pip install -r requirements.txt
pip install -e .
streamlit run app/streamlit_app.py          # interfaz tipo wizard
```

Plataformas: `TTF.exe` para Windows (véase más abajo) y `streamlit run` en Linux, donde se ejecutan las pruebas automatizadas en cada cambio. La versión para macOS está prevista.

La aplicación se abre en el paso 0, *Cómo preparar tus datos*, que explica en lenguaje sencillo el sentido de la emulación de ensayos objetivo y cómo organizar la base (una fila por participante, tratamiento 1/0, desenlace 1/0 con sus fechas o un tiempo en una sola unidad y covariables medidas en el tiempo cero o antes), con una plantilla CSV descargable.

<p align="center"><img src="docs/screenshots/guide.png" width="720" alt="Paso 0: cómo preparar tus datos"></p>

En la interfaz, el botón *Cargar datos de demostración* carga una cohorte simulada de cáncer de pulmón EGFR+ (afatinib frente a quimioterapia) con una configuración completa.

### Ventana de bienvenida

Al abrir TTF, por cualquiera de sus vías, se muestra una ventana de bienvenida con los autores y las capacidades de la aplicación: una ventana nativa al abrir `TTF.exe` y un diálogo en la interfaz web al usar `streamlit run`. La casilla *No volver a mostrar* guarda la preferencia en el perfil del usuario (`%APPDATA%\TTF\settings.json` en Windows, `~/.config/ttf/settings.json` en otros sistemas) y el botón *Acerca de TTF* de la barra lateral la vuelve a abrir.

<p align="center"><img src="docs/screenshots/welcome_exe.png" width="620" alt="Ventana de bienvenida de TTF"></p>

### Idioma

La interfaz está disponible en español y en inglés. El selector de la esquina superior derecha cambia el idioma de las etiquetas, los mensajes de validación, las tablas y las figuras sin perder la configuración del análisis; la elección se guarda en el mismo archivo de preferencias y se aplica también a las ventanas de bienvenida. El idioma del informe se elige por separado en el paso 13 y, por defecto, coincide con el de la interfaz.

<p align="center"><img src="docs/screenshots/language.png" width="300" alt="Selector de idioma"></p>

### Ejecutable para Windows

`TTF.exe` es un ejecutable único con el icono de TTF que no requiere instalar Python. Al abrirlo se inicia un servidor local (solo accesible desde el propio equipo, en `127.0.0.1`) y la interfaz se abre en el navegador predeterminado; cerrar la ventana de consola detiene la aplicación. Los datos no salen del equipo.

* Descarga: sección [Releases](https://github.com/cgt1989/TTF/releases) del repositorio, archivo `TTF-<versión>-windows-x64.exe`. Cada etiqueta `v*` genera la *release* correspondiente; las compilaciones intermedias quedan como artefacto `TTF-windows-x64` en la pestaña *Actions*.
* Mientras el ejecutable se descomprime se muestra una pantalla de carga y, a continuación, la ventana de bienvenida.
* El primer arranque puede tardar entre 20 y 60 segundos, porque el ejecutable descomprime sus componentes.
* El ejecutable no está firmado digitalmente, por lo que Windows SmartScreen puede mostrar una advertencia (*Más información* > *Ejecutar de todas formas*).
* `TTF.exe --selftest` ejecuta el análisis de demostración sin interfaz y verifica la instalación; `TTF.exe --no-welcome` omite la ventana de bienvenida.

Compilación local en Windows:

```bash
pip install -r requirements.txt pyinstaller
pip install -e .
python packaging/make_version_info.py
pyinstaller packaging/ttf.spec --noconfirm      # resultado: dist/TTF.exe
```

Ejecución sin interfaz a partir de una configuración guardada:

```bash
ttf-run examples/demo_config.json examples/demo_nsclc.csv --out resultados --lang es
```

Se generan el informe HTML, los resultados en JSON, la base analítica con las variables derivadas, el registro de procesamiento y los scripts `ttf_analysis.py`, `ttf_analysis.R` y `ttf_analysis.do`.

Pruebas automatizadas:

```bash
python -m pytest
```

Capturas de la interfaz con los datos de demostración: [docs/screenshots](docs/screenshots). Un informe de ejemplo generado automáticamente está en [examples/demo_report_es.html](examples/demo_report_es.html) y los scripts exportados en [examples/](examples).

<p align="center"><img src="docs/screenshots/survival.png" width="720" alt="Paso 10: análisis de supervivencia"></p>

## Flujo de trabajo

| Paso | Módulo | Contenido |
|---|---|---|
| 0 | Cómo preparar tus datos | Guía previa a la carga: formato del archivo, codificación del tratamiento (1/0), del desenlace y del tiempo, covariables basales, plantilla descargable y lista de verificación |
| 1 | Data | Importación (CSV, XLSX), perfil de variables, inferencia de tipos corregible, identificadores, variables constantes y con datos faltantes |
| 2 | Population | Criterios de inclusión y exclusión secuenciales, N en tiempo real y diagrama de flujo |
| 3 | Time zero | Definición del inicio del seguimiento y detección de tiempo inmortal respecto del inicio del tratamiento |
| 4 | Treatment | Variable, categoría de tratamiento y de comparador, tamaños de grupo y desproporción |
| 5 | Outcome | Tiempo hasta el evento (desde fechas o variable precalculada), binario o continuo; censura, horizonte temporal y tabla de mecanismos de censura |
| 6 | Baseline covariates | Clasificación obligatoria de todas las variables disponibles (ajuste o no utilizada, con justificación opcional), DAG construido a partir de la clasificación, confirmación de la medición basal y advertencias temporales y conceptuales |
| 7 | Propensity score | Regresión logística con coeficientes, OR, IC 95%, distribución y solapamiento del PS (los valores p no se usan para seleccionar covariables) |
| 8 | Weighting | Estimando (ATE, ATT, ATO), IPTW, IPTW estabilizada, ponderación por solapamiento, pesos ATT y emparejamiento por propensity score (PSM); truncamiento y *trimming* explícitos |
| 9 | Diagnostics | Validación del análisis (15 comprobaciones), SMD antes y después, Love plot, solapamiento del PS antes y después del ajuste, positividad y pesos |
| 10 | Survival analysis | Kaplan-Meier sin ponderar y ponderado, curvas por subgrupos, Cox ponderado con varianza robusta, residuos de Schoenfeld, RMST y bootstrap opcional |
| 11 | Sensitivity analysis | Métodos alternativos, truncamiento, *trimming*, especificación del PS, horizontes, subgrupos exploratorios y análisis por centro |
| 11b | Multiverse (opcional) | Multiverso de ensayos objetivo: variación conjunta de decisiones metodológicas y curva de especificación |
| 12 | Cost-effectiveness (opcional) | Análisis de costo-efectividad con desenlaces clínicos a partir de los resultados de la emulación: perspectiva, horizonte, moneda, descuento, costos por paciente, efectividad, ICER, beneficio monetario neto, análisis de sensibilidad univariado, de dos vías, probabilístico y de escenarios, e informe con la lista CHEERS 2022 |
| 13 | Report | Análisis final, informe automático (español o inglés) con opción de guardarlo como PDF, figuras en alta calidad, lista TARGET, configuración, resultados y scripts |

La barra lateral indica el estado de cada etapa (✓ completada, ⚠ advertencia, ✕ error, ○ pendiente). Las etapas se pueden revisar en cualquier orden sin perder la configuración.

## Análisis de costo-efectividad (versión 1.0.1)

El paso 12, opcional, permite realizar un análisis de costo-efectividad (CEA) después de la emulación, siguiendo la secuencia *emulación del ensayo objetivo → efectividad clínica → costos → efectividad incremental → ICER → incertidumbre*. El módulo es exclusivamente de costo-efectividad: la efectividad se expresa con desenlaces clínicos observables (supervivencia global, años de vida, tiempo medio de supervivencia restringido, supervivencia libre de progresión, años libres de progresión, muertes, progresiones, hospitalizaciones o eventos adversos evitados, o una variable numérica propia) y no se implementan años de vida ajustados por calidad, utilidades, análisis de costo-utilidad o de costo-beneficio, impacto presupuestario ni modelos de Markov, de supervivencia particionada o de microsimulación.

* **Integración con la emulación.** El módulo reutiliza intervención, comparador, identificador, seguimiento, desenlace, eventos, pesos del análisis principal y centro; muestra esta información en modo de solo lectura y no vuelve a solicitarla. Costos y efectos se estiman en la misma población objetivo que el análisis clínico, que no se modifica.
* **Asistente en 11 secciones**, cada una con un apartado *¿Qué es esto?*: perspectiva (sistema de salud, prestador, pagador, social o paciente, que determina las categorías de costo admitidas), horizonte temporal (1, 3, 5 o 10 años, toda la vida o personalizado), moneda y año de precios con tipos de cambio y ajuste por inflación, tasas de descuento (nunca asumidas), datos de costos, medida de efectividad, estimación de la efectividad, caso base, análisis de sensibilidad, análisis probabilístico, resultados e informe.
* **Costos.** Uso de recursos o costos por paciente desde la base principal o desde un archivo vinculado por el identificador, costos unitarios multiplicados por cantidades, montos fijos por paciente y costos por unidad de tiempo con vida, libre de progresión o tras la progresión. Cada parámetro registra valor, unidad, moneda, año de precios, fuente, publicación, autor, año, DOI, URL, país y notas. Los datos económicos faltantes no se imputan: el análisis se detiene con el mensaje *Missing cost parameter* o *Missing effectiveness parameter*.
* **Efectividad.** La razón de riesgos no se usa como efectividad incremental; la supervivencia se transforma en tiempo medio restringido o años de vida. Si el horizonte supera el seguimiento, se ajustan seis modelos paramétricos (exponencial, Weibull, Gompertz, log-normal, log-logístico y gamma generalizada) con AIC, BIC y la comparación visual de los periodos observado y extrapolado; TTF nunca elige el modelo.
* **Resultados.** Costo y efectividad incrementales, ICER con su unidad generada automáticamente (por ejemplo, CLP por año de vida ganado), descripción de la dominancia sin recomendar estrategias, beneficio monetario neto para los umbrales que introduce el usuario, plano de costo-efectividad con cuadrantes rotulados, curva de aceptabilidad y botón *¿Cómo se calculó?*, que muestra fórmula, insumos, fuente de datos y supuestos de cada resultado.
* **Incertidumbre.** Se separan la incertidumbre muestral (contribuciones individuales de costos y efectos de los mismos pacientes), la de parámetros (distribuciones gamma, beta, normal o log-normal; 1.000 a 50.000 simulaciones con semilla) y la estructural (escenarios de modelo, horizonte y estructura de costos), además de análisis univariados con diagrama de tornado y de dos vías.
* **Informe y reproducibilidad.** Informe de 20 secciones con la lista CHEERS 2022, especificación exportable en JSON y script de Python que reproduce la emulación y la evaluación económica. El capítulo de costo-efectividad se incorpora también al informe principal.

<p align="center"><img src="docs/screenshots/cea_base.png" width="720" alt="Paso 12: caso base del análisis de costo-efectividad"></p>

El ejemplo [examples/demo_report_cea_es.html](examples/demo_report_cea_es.html) usa la cohorte simulada y un archivo sintético de uso de recursos ([examples/demo_nsclc_resources.csv](examples/demo_nsclc_resources.csv), configuración en `examples/demo_config_cea.json`). Los costos unitarios son valores sintéticos de demostración, no precios reales, y todos los resultados lo indican. Desde la línea de comandos:

```bash
ttf-run examples/demo_config_cea.json examples/demo_nsclc.csv --costs examples/demo_nsclc_resources.csv --out resultados --lang es
```

## Novedades de la versión 1.0.0

### Selección causal de covariables y DAG

El paso 6 ya no se limita a elegir covariables. Un recuadro recuerda que la selección debe apoyarse en el conocimiento clínico y el razonamiento causal, y no en asociaciones estadísticas ni en valores p. A continuación, la aplicación muestra el tratamiento y el desenlace, que quedan excluidos del propensity score, y exige clasificar **todas** las variables disponibles como *Ajustar (propensity score)* o *No utilizar en el ajuste*. Si una base tiene 30 variables, 1 de tratamiento, 1 de desenlace y 8 elegidas para el ajuste, TTF identifica las 20 restantes sin clasificar y no permite avanzar hasta que se clasifiquen (un botón las marca en bloque como *No utilizar en el ajuste*). Cada decisión admite una justificación opcional que no bloquea el análisis: no es un confusor según el DAG, mediador causal, variable colisionadora, variable posterior al tratamiento, variable instrumental, redundante o representada por otra variable, información insuficiente para establecer su relación causal, no corresponde a una variable basal u otra razón con texto libre.

Con cada cambio se redibuja un diagrama acíclico dirigido (DAG): las covariables de ajuste aparecen como causas comunes del tratamiento (I) y del desenlace (O); los instrumentos (Z), mediadores (M), colisionadoras (C) y variables posteriores al tratamiento (P) se sitúan en su posición causal en rojo, y el resto de las variables no utilizadas, en gris. El diagrama representa los supuestos declarados por el equipo investigador y no relaciones estimadas a partir de los datos. Se incorpora al informe, junto con la tabla de clasificación y sus justificaciones, como registro reproducible de las decisiones de ajuste, y los scripts de R y Stata lo documentan en comentarios.

<p align="center"><img src="docs/screenshots/covariates.png" width="720" alt="Paso 6: clasificación causal de las variables y DAG"></p>

En el paso 9, un segundo recuadro advierte que un buen balance estadístico no demuestra que el conjunto de ajuste sea causalmente correcto.

### Panel de código en vivo

El interruptor *Código en vivo*, junto al selector de idioma, divide la interfaz en tres zonas: los pasos a la izquierda, el análisis en el centro y, a la derecha, el código de R, Stata o Python equivalente al paso actual (lectura del CSV, criterios de elegibilidad, tiempo cero, propensity score, pesos, balance, Kaplan-Meier y Cox). El código se regenera a partir de la configuración con cada cambio y corresponde a las secciones de los scripts exportados; el script completo se puede ver y descargar desde el mismo panel.

<p align="center"><img src="docs/screenshots/code_panel.png" width="720" alt="Panel de código en vivo"></p>

### Figuras, solapamiento del PS y curvas por subgrupos

* **Solapamiento del propensity score.** Además de los histogramas especulares, los pasos 7 y 9 y el informe muestran las densidades kernel del PS por estrategia en la muestra sin ajustar y en la ajustada (o emparejada).
* **Kaplan-Meier por subgrupos.** El paso 10 permite dibujar las curvas por estrategia dentro de los niveles de cualquier variable (por ejemplo, sexo o edad categorizada). Las variables numéricas con muchos valores se agrupan por puntos de corte definidos por el usuario o por cuantiles. Es un análisis descriptivo: las curvas ajustadas usan los pesos del análisis principal y el propensity score no se reestima dentro de cada subgrupo.
* **Figuras en alta calidad.** El paso 13 exporta las figuras seleccionadas en PNG, PDF, SVG, TIFF o JPEG, a 150, 300, 600 o 1200 ppp, en un archivo ZIP.
* **Informe en PDF.** El informe HTML incluye un botón *Guardar como PDF* que abre el cuadro de impresión del navegador; el botón no aparece en el documento impreso.

<p align="center"><img src="docs/screenshots/figure_export.png" width="720" alt="Exportación de figuras en alta calidad"></p>

### Próximas implementaciones

El botón *Próximas implementaciones*, bajo *Acerca de TTF*, resume los desarrollos planificados: validación de la aplicación mediante una emulación de ensayo objetivo completa, comparada con un análisis de referencia definido previamente por los autores; análisis económicos (costos, costo efectividad y otras metodologías); una versión nativa sin dependencia de Streamlit; una versión para Mac, e interoperabilidad con plataformas de captura de datos clínicos como REDCap.

## Datos multicéntricos

Al definir la variable centro (paso 11), TTF ofrece:

* Descripción por centro (tamaño, proporción en cada estrategia, eventos y seguimiento) con alertas para centros pequeños, con pocos eventos o con una sola estrategia.
* Curvas de Kaplan-Meier y de hazard acumulado de Nelson-Aalen por centro y estrategia, sin ponderar y ponderadas.
* Hazard ratio por centro (Cox ponderado dentro de cada centro) con forest plot, Q de Cochran, I² y prueba de interacción tratamiento × centro en un modelo estratificado, identificados como exploratorios.
* Cox estratificado por centro y errores estándar agrupados por centro (con advertencia cuando hay menos de 30 centros).
* Análisis de sensibilidad excluyendo un centro cada vez o restringidos a determinados centros.

## Multiverso de ensayos objetivo (opcional)

El paso 11b permite variar conjuntamente decisiones metodológicas defendibles: método de ponderación, truncamiento, *trimming*, covariables opcionales, criterios de elegibilidad opcionales, manejo de datos faltantes, horizonte temporal y estratificación por centro. Cada combinación se analiza con el proceso completo y los resultados se muestran como una curva de especificación, junto con la distribución de los hazard ratios, la proporción de especificaciones cuyo intervalo excluye el valor nulo, el cociente entre la varianza atribuible a las especificaciones y la varianza muestral, y el cambio promedio del log hazard ratio asociado a cada decisión. El multiverso describe la dependencia del resultado respecto de las decisiones analíticas; no es una prueba de hipótesis ni se usa para elegir una especificación.

Las figuras siguientes corresponden a los datos simulados de demostración (`examples/demo_nsclc.csv`). Se variaron siete decisiones: método de ponderación (IPTW estabilizada, IPTW, solapamiento), truncamiento de pesos (ninguno, percentiles 1 y 99), inclusión de `comorbidity_index` y de `egfr_mutation`, aplicación del criterio de exclusión por tratamiento sistémico previo, horizonte temporal (60 o 36 meses) y estratificación del Cox por centro, lo que produjo 192 especificaciones.

<p align="center"><img src="docs/figures/multiverse_specification_curve.png" width="820" alt="Curva de especificación del multiverso de demostración"></p>

En el panel superior, cada especificación aparece ordenada según su hazard ratio, con su IC 95%; la forma del marcador indica el estimando (círculo, ATE; cuadrado, ATO) y el círculo naranja señala el análisis principal. El panel inferior muestra las opciones que definen cada especificación; en negro, la opción del análisis principal. En este ejemplo, los 192 hazard ratios se situaron entre 0,58 y 0,67 (mediana 0,62), todos los IC 95% excluyeron el 1 y el análisis principal (HR 0,64) ocupó el percentil 71. La varianza del log HR entre especificaciones fue el 23% de la varianza muestral promedio.

<p align="center"><img src="docs/figures/multiverse_decision_influence.png" width="720" alt="Influencia descriptiva de cada decisión"></p>

La segunda figura resume, para cada opción alternativa, el cociente promedio entre el hazard ratio obtenido y el de la opción del análisis principal, estimado con un modelo lineal descriptivo del log HR sobre todas las decisiones. En los datos de demostración, excluir `egfr_mutation` del propensity score fue la decisión con mayor influencia (cociente 0,93), mientras que el método de ponderación y el truncamiento modificaron el HR en menos de un 1%. Ambas figuras, la tabla de especificaciones y los resúmenes se muestran en el paso 11b y se incorporan al informe final cuando el multiverso se incluye en el análisis.

## Emparejamiento por propensity score

Además de la ponderación, el paso 8 ofrece emparejamiento por propensity score (PSM) para estimar el ATT. Cada participante tratado se empareja con hasta *k* comparadores mediante el algoritmo voraz del vecino más cercano sobre el logit del propensity score, con o sin reemplazo y dentro de un caliper expresado en desviaciones estándar combinadas del logit (0,2 por defecto, según Austin, 2011). Los tratados se procesan en un orden determinista (por defecto, de mayor a menor propensity score), por lo que los scripts de R y Stata reproducen exactamente la misma muestra emparejada.

La muestra emparejada se representa mediante pesos (1 para los tratados emparejados, la suma de 1/*k* para cada comparador y 0 para los no emparejados). Así, el balance antes del ajuste y el análisis crudo siguen usando toda la cohorte, mientras que las curvas de Kaplan-Meier, el modelo de Cox y el RMST ajustados se estiman en la muestra emparejada. Sin reemplazo, la varianza robusta se agrupa por conjunto emparejado; con reemplazo, la aplicación advierte que esa varianza no considera la reutilización de comparadores y recomienda el bootstrap, que repite el emparejamiento en cada réplica. También se informan los tratados que quedan sin pareja, porque en ese caso la estimación se refiere a los tratados emparejados y no a todos los tratados.

<p align="center"><img src="docs/screenshots/matching.png" width="720" alt="Paso 8: emparejamiento por propensity score"></p>

El informe [examples/demo_report_psm_es.html](examples/demo_report_psm_es.html) muestra un análisis completo con emparejamiento (configuración en `examples/demo_config_psm.json`). En los datos simulados hay casi dos tratados por cada comparador, por lo que el emparejamiento 1:1 sin reemplazo dejaría sin pareja a cerca de la mitad de los tratados. Por eso el ejemplo usa emparejamiento 1:1 con reemplazo, caliper de 0,2 e intervalos bootstrap. Se emparejaron 587 de 600 tratados con 210 comparadores distintos y la SMD máxima bajó de 0,38 a 0,13. El hazard ratio fue 0,69 (IC 95% robusto 0,55 a 0,87; bootstrap 0,52 a 0,78). El informe advierte el desbalance residual en cinco términos y que un mismo comparador llegó a representar a 19 tratados.

## Principios metodológicos incorporados

* Las covariables del PS deben ser basales; las variables que definen el tratamiento, el desenlace o la censura se bloquean y las declaradas posteriores al tiempo cero impiden el análisis.
* Todas las variables disponibles deben clasificarse explícitamente (ajuste o no utilizada) antes de avanzar, y la clasificación se documenta como un DAG declarado (VanderWeele, 2019; Tennant et al., 2021).
* El balance se evalúa con diferencias de medias estandarizadas, con el mismo denominador antes y después del ajuste; no se usan pruebas de hipótesis.
* Truncamiento y *trimming* nunca se aplican de forma silenciosa y quedan registrados en el informe.
* Los tiempos de seguimiento negativos bloquean el análisis salvo decisión explícita de excluirlos.
* Los problemas críticos detienen el análisis; las advertencias se muestran y se incorporan a la interpretación.
* El informe distingue estimando y modelo, y formula la interpretación causal condicionada a los supuestos de identificación.

## Validación numérica

Los estimadores se implementaron de forma transparente en `ttf/outcome` y se contrastaron con R 4.3.3 y el paquete `survival` 3.5-8 (`tests/test_survival_reference.py`):

* Cox ponderado (Efron y Breslow, con y sin estratos): coeficientes, varianza robusta y del modelo, y log-verosimilitud idénticos hasta 1e-5.
* `cox.zph` (transformaciones km, rank e identity, con pesos y estratos): estadísticos idénticos hasta 1e-4.
* Kaplan-Meier con pesos (varianza robusta) y sin pesos (Greenwood), IC log-log y mediana con su IC.
* RMST sin ponderar idéntico a la fórmula de `survRM2`.
* El script R exportado reproduce el HR, su IC, la prueba de riesgos proporcionales y las diferencias de RMST del motor de la aplicación (`tests/test_pipeline.py`).
* Emparejamiento por propensity score (1:1 y 1:k, con y sin reemplazo): la muestra emparejada, el hazard ratio con varianza agrupada por conjunto emparejado, la prueba de riesgos proporcionales y el RMST coinciden con el script de R exportado y `survival` (`tests/test_matching.py`).
* Hazard acumulado de Nelson-Aalen (con y sin pesos), Cox con errores agrupados por centro, hazard ratios por centro, Q de Cochran, I² y prueba de interacción tratamiento × centro: idénticos a R.

El do-file de Stata sigue los mismos pasos, pero no se ejecutó en el entorno de pruebas. El multiverso se reproduce con el script de Python.

## Arquitectura

Véase [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) y la descripción de métodos en [docs/METHODS.md](docs/METHODS.md).

```
ttf/
  config.py          configuración estructurada (JSON): única fuente de las decisiones analíticas
  audit.py           problemas de validación (Critical, Warning, Information) y registro de procesamiento
  i18n.py            textos bilingües (español e inglés) de mensajes, tablas y registro
  data/              importación y perfil de variables                      (Data processing)
  design/            población, tiempo cero, tratamiento, desenlace, censura (Study design)
  adjustment/        propensity score, pesos, balance, positividad          (Confounding adjustment)
  outcome/           Kaplan-Meier, Cox, Schoenfeld, RMST, bootstrap          (Outcome analysis)
  sensitivity.py     análisis de sensibilidad y subgrupos                   (Sensitivity analysis)
  validation.py      motor de validación                                    (Validation engine)
  pipeline.py        orquestación y resultados estructurados
  reporting/         tablas, figuras, texto, lista TARGET e informe HTML    (Reporting engine)
  economics/         análisis de costo-efectividad (configuración, costos, efectividad, extrapolación, incertidumbre, informe)
  export/            scripts reproducibles en Python, R y Stata y código por paso (panel en vivo)
app/streamlit_app.py interfaz (Frontend)
packaging/           lanzador de escritorio y especificación de PyInstaller (TTF.exe)
```

## Limitaciones de la versión v2.0.0 (October Release)

* Métodos previstos pero no implementados: emparejamiento óptimo o completo (*full matching*), IPWRA, AIPW, Super Learner, GBM y random forest para el PS, imputación múltiple, formatos SAV y DTA.
* No se implementan diseños con clonación, censura artificial y ponderación (periodos de gracia, estrategias sostenidas) ni ensayos secuenciales; la aplicación advierte cuando el diseño los requeriría.
* La varianza robusta trata los pesos como fijos; para el análisis final se recomienda el bootstrap que reestima el propensity score.
* La prueba de riesgos proporcionales con pesos de probabilidad inversa es aproximada, por lo que se acompaña de diagnósticos gráficos.
* Los datos de demostración son simulados y no deben interpretarse clínicamente; los costos unitarios de la demostración son sintéticos.
* El análisis económico se limita a costo-efectividad con desenlaces clínicos; los costos individuales observados no se extrapolan más allá del seguimiento y los desenlaces de conteo se refieren al seguimiento observado.

## Autores

Carlos González-Torres, Eva Madrid, Jean-Gabriel Minonzio y Leonel Muñoz (Universidad de Valparaíso).

Comentarios y sugerencias: carlos.gonzalezt@postgrado.uv.cl

## Licencia y cita

TTF se distribuye bajo licencia MIT (véase [LICENSE](LICENSE)). Para citar el software use los metadatos de [CITATION.cff](CITATION.cff) (botón *Cite this repository* de GitHub) o la siguiente referencia:

> González-Torres C, Madrid E, Minonzio JG, Muñoz L. Target Trial Facilitator (TTF): a guided application for the reproducible analysis of observational data under the target trial emulation framework [software]. Version 2.0.0. Zenodo; 2026. doi:10.5281/zenodo.25771105

Este DOI identifica la versión 2.0.0. Para referirse al conjunto de versiones de TTF, use [10.5281/zenodo.25771104](https://doi.org/10.5281/zenodo.25771104).

## Referencias metodológicas principales

1. Hernán MA, Robins JM. Using big data to emulate a target trial when a randomized trial is not available. Am J Epidemiol. 2016;183(8):758-64. doi:10.1093/aje/kwv254
2. Hernán MA, Sauer BC, Hernández-Díaz S, Platt R, Shrier I. Specifying a target trial prevents immortal time bias and other self-inflicted injuries in observational analyses. J Clin Epidemiol. 2016;79:70-5. doi:10.1016/j.jclinepi.2016.04.014
3. Cashin AG, Hansford HJ, Hernán MA, Swanson SA, Lee H, Jones MD, et al. Transparent reporting of observational studies emulating a target trial: the TARGET statement. JAMA. 2025;334(12):1084-93. doi:10.1001/jama.2025.13350
4. Austin PC, Stuart EA. Moving towards best practice when using inverse probability of treatment weighting (IPTW) using the propensity score to estimate causal treatment effects in observational studies. Stat Med. 2015;34(28):3661-79. doi:10.1002/sim.6607
5. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. J Am Stat Assoc. 2018;113(521):390-400. doi:10.1080/01621459.2016.1260466
6. Steegen S, Tuerlinckx F, Gelman A, Vanpaemel W. Increasing transparency through a multiverse analysis. Perspect Psychol Sci. 2016;11(5):702-12. doi:10.1177/1745691616658637
7. Simonsohn U, Simmons JP, Nelson LD. Specification curve analysis. Nat Hum Behav. 2020;4(11):1208-14. doi:10.1038/s41562-020-0912-z
8. Ferguson EL, Zimmerman SC, Jiang C, Choi M, Meyers TJ, Hoffmann TJ, et al. Uncertainty in the estimated effects of statin initiation on risk of dementia: using a multiverse analysis to assess sources of variability. Eur J Epidemiol. 2025;40(4):407-17. doi:10.1007/s10654-025-01231-y
9. Austin PC. Variance estimation when using inverse probability of treatment weighting (IPTW) with survival analysis. Stat Med. 2016;35(30):5642-55. doi:10.1002/sim.7084
10. Royston P, Parmar MKB. Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome. BMC Med Res Methodol. 2013;13:152. doi:10.1186/1471-2288-13-152
11. Austin PC. Optimal caliper widths for propensity-score matching when estimating differences in means and differences in proportions in observational studies. Pharm Stat. 2011;10(2):150-61. doi:10.1002/pst.433
12. Austin PC. The use of propensity score methods with survival or time-to-event outcomes: reporting measures of effect similar to those used in randomized experiments. Stat Med. 2014;33(7):1242-58. doi:10.1002/sim.5984
13. Austin PC, Cafri G. Variance estimation when using propensity-score matching with replacement with survival or time-to-event outcomes. Stat Med. 2020;39(11):1623-40. doi:10.1002/sim.8502
14. VanderWeele TJ. Principles of confounder selection. Eur J Epidemiol. 2019;34(3):211-9. doi:10.1007/s10654-019-00494-6
15. Tennant PWG, Murray EJ, Arnold KF, Berrie L, Fox MP, Gadd SC, et al. Use of directed acyclic graphs (DAGs) to identify confounders in applied health research: review and recommendations. Int J Epidemiol. 2021;50(2):620-32. doi:10.1093/ije/dyaa213
16. Husereau D, Drummond M, Augustovski F, de Bekker-Grob E, Briggs AH, Carswell C, et al. Consolidated Health Economic Evaluation Reporting Standards 2022 (CHEERS 2022) statement: updated reporting guidance for health economic evaluations. BMJ. 2022;376:e067975. doi:10.1136/bmj-2021-067975
17. Ramsey SD, Willke RJ, Glick H, Reed SD, Augustovski F, Jonsson B, et al. Cost-effectiveness analysis alongside clinical trials II-An ISPOR Good Research Practices Task Force report. Value Health. 2015;18(2):161-72. doi:10.1016/j.jval.2015.02.001
18. Kreif N, Grieve R, Sadique MZ. Statistical methods for cost-effectiveness analyses that use observational data: a critical appraisal tool and review of current practice. Health Econ. 2013;22(4):486-500. doi:10.1002/hec.2806
19. Stinnett AA, Mullahy J. Net health benefits: a new framework for the analysis of uncertainty in cost-effectiveness analysis. Med Decis Making. 1998;18(2 Suppl):S68-80. doi:10.1177/0272989X98018002S09
20. Fenwick E, Claxton K, Sculpher M. Representing uncertainty: the role of cost-effectiveness acceptability curves. Health Econ. 2001;10(8):779-87. doi:10.1002/hec.635
21. Briggs AH, Weinstein MC, Fenwick EA, Karnon J, Sculpher MJ, Paltiel AD. Model parameter estimation and uncertainty analysis: a report of the ISPOR-SMDM Modeling Good Research Practices Task Force Working Group-6. Med Decis Making. 2012;32(5):722-32. doi:10.1177/0272989X12458348
22. Latimer NR. Survival analysis for economic evaluations alongside clinical trials--extrapolation with patient-level data: inconsistencies, limitations, and a practical guide. Med Decis Making. 2013;33(6):743-54. doi:10.1177/0272989X12472398
23. Cox C, Chu H, Schneider MF, Muñoz A. Parametric survival analysis and taxonomy of hazard functions for the generalized gamma distribution. Stat Med. 2007;26(23):4352-74. doi:10.1002/sim.2836

El informe automático incluye la lista completa de referencias citadas en cada análisis.
