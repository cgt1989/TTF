# Métodos estadísticos implementados

## Construcción del seguimiento

Con fechas, el seguimiento comienza en el tiempo cero y termina en la primera de las siguientes fechas: evento, pérdida de seguimiento, fin administrativo del estudio, otras reglas de censura o último seguimiento. Un evento posterior a una fecha de censura que trunca el seguimiento (pérdida, fin administrativo u otra regla) se trata como censura en esa fecha. Si se define un horizonte máximo, el seguimiento se censura administrativamente en él. Las unidades se convierten con 7 días por semana, 365,25/12 días por mes y 365,25 días por año.

## Propensity score y pesos

El PS se estima con regresión logística (`statsmodels.GLM`, familia binomial). Las covariables continuas y las ordinales con codificación lineal entran de forma lineal; las binarias, categóricas y ordinales con codificación por indicadores entran como variables indicadoras respecto de la categoría de referencia. Las columnas constantes o colineales se eliminan y se informa de ello.

| Método | Peso tratados | Peso comparadores | Estimando |
|---|---|---|---|
| IPTW | 1/e | 1/(1 - e) | ATE |
| IPTW estabilizada | P(A=1)/e | P(A=0)/(1 - e) | ATE |
| Pesos ATT | 1 | e/(1 - e) | ATT |
| Solapamiento | 1 - e | e | ATO |
| Emparejamiento (PSM) | 1 si está emparejado | Σ 1/k de sus conjuntos | ATT (tratados emparejados) |

El truncamiento limita los pesos a percentiles de su distribución (interpolación lineal, tipo 7 de R). El *trimming* excluye participantes con PS fuera de un intervalo y modifica la población objetivo; el PS no se reestima tras la exclusión.

## Emparejamiento por propensity score

Emparejamiento voraz del vecino más cercano sobre el logit del PS. Caliper = c × DE combinada del logit, con DE combinada = sqrt((s1² + s0²)/2); c = 0,2 por defecto (Austin, 2011) y sin caliper si c no se define. Los tratados se procesan por PS decreciente (o creciente, o en el orden de los datos), con empates según el orden de las filas; para cada uno se eligen hasta k comparadores disponibles dentro del caliper, del más cercano al más lejano (empates según el orden de las filas). Sin reemplazo, cada comparador se usa una sola vez. Pesos: 1 para los tratados emparejados, Σ 1/k_s sobre los conjuntos s de cada comparador y 0 para los no emparejados. El balance "antes" usa toda la cohorte; el "después", los pesos del emparejamiento con el denominador del ATT (DE de los tratados). Las curvas ponderadas, el Cox y el RMST ajustados usan solo los participantes con peso positivo; sin reemplazo, la varianza robusta del Cox y del RMST se agrupa por conjunto emparejado (equivale a `coxph(..., weights, cluster = conjunto)`). El truncamiento no se aplica al emparejamiento. El bootstrap repite la estimación del PS y el emparejamiento en cada réplica.

## Balance y positividad

SMD para variables continuas: (m1 - m0)/DE_ref; para proporciones: (p1 - p0)/sqrt(p(1 - p) combinada). DE_ref se calcula en la muestra sin ponderar (combinada para ATE y ATO, del grupo tratado para ATT) y se mantiene tras la ponderación. Se informan además las razones de varianzas de las variables continuas. La positividad se describe con la distribución del PS por grupo, la región de soporte común, los PS cercanos a 0 o 1, la distribución de los pesos y el tamaño muestral efectivo de Kish, (Σw)²/Σw².

## Clasificación causal de las variables (DAG declarado)

Las variables candidatas son todas las columnas de la base, salvo las que definen el tratamiento, el desenlace, el tiempo cero, la censura y el identificador, y las de tipo identificador o texto. Cada una debe clasificarse como covariable de ajuste o como no utilizada en el ajuste; las pendientes generan la advertencia `COV_UNCLASSIFIED` y bloquean el avance en la interfaz, y una variable clasificada de ambas formas genera `COV_CONFLICTING_CLASSIFICATION`. La justificación es opcional. El DAG se construye de forma determinista a partir de la clasificación: covariables de ajuste como causas comunes de I y O; instrumentos como causas solo de I; mediadores en la vía I → M → O; colisionadoras como efectos comunes de I y O; variables posteriores al tratamiento como efectos de I, y el resto como nodos sin aristas. El diagrama no se estima a partir de los datos y no modifica el modelo del PS, que usa exactamente las covariables de ajuste. El criterio sigue los principios de selección de confusores de VanderWeele (2019) y las recomendaciones de reporte de DAG de Tennant et al. (2021).

## Solapamiento del propensity score

Densidades kernel gaussianas (`scipy.stats.gaussian_kde`, ancho de banda de Scott) del PS por estrategia en [0, 1]: sin ponderar en la muestra completa y, si hay ajuste, ponderadas por los pesos del análisis principal usando solo los participantes con peso positivo (muestra emparejada en el PSM). Es una descripción gráfica de la positividad y no una prueba.

## Kaplan-Meier por subgrupos

Las curvas se estiman por estrategia dentro de cada nivel de la variable elegida. Las variables numéricas con más de 6 valores distintos se agrupan en intervalos cerrados por la izquierda, [a, b), definidos por puntos de corte del usuario o por los cuantiles que forman *k* grupos de tamaño similar (3 por defecto). Las curvas ajustadas usan los pesos del análisis principal y los participantes con peso positivo; el PS no se reestima dentro de los subgrupos, por lo que el balance dentro de cada subgrupo no está garantizado y el análisis es descriptivo.

## Kaplan-Meier

S(t) = Π(1 - d_j/n_j) con recuentos ponderados. La varianza de log S(t) se estima con el jackknife infinitesimal:

Var[log S(t)] = Σ_i w_i² [Σ_{t_j ≤ t} -(dN_ij - Y_ij h_j)/(n_j - d_j)]²

que coincide exactamente con la fórmula de Greenwood cuando todos los pesos valen 1 y con `survfit(..., weights, robust = TRUE)` de R en presencia de pesos. Los IC por defecto usan la escala log(-log). La mediana y su IC siguen la convención de R (Brookmeyer y Crowley).

## Modelo de Cox

Verosimilitud parcial ponderada con aproximación de Efron (por defecto) o Breslow para empates, estratos opcionales (centro), algoritmo de Newton-Raphson con reducción de paso y criterio de convergencia relativo 1e-9 en la log-verosimilitud. La varianza robusta de Lin y Wei se obtiene de los residuos de score ponderados (dfbeta), con las mismas convenciones que `coxph(..., robust = TRUE)`.

## Riesgos proporcionales

Prueba de score de Grambsch y Therneau para β(t) = β + θ g(t), con g(t) = transformación km (1 - S(t-)), rank, identity o log, igual a `cox.zph` de `survival` 3.x. Los residuos de Schoenfeld escalados se representan frente al tiempo con suavizado lowess, junto con el gráfico log(-log S).

## RMST

Área bajo la curva de Kaplan-Meier (ponderada o no) hasta τ. La varianza se obtiene de la función de influencia:

IF_i = Σ_{t_j ≤ min(τ, T_i)} A_j h_j/(n_j - d_j) - δ_i A_{j(i)}/(n_{j(i)} - d_{j(i)}),  A_j = ∫_{t_j}^{τ} S(u) du

que equivale a la fórmula de `survRM2` sin pesos. τ no puede superar el máximo seguimiento observado en ninguno de los grupos.

## Bootstrap

Remuestreo no paramétrico de individuos de la cohorte elegible, con reestimación del PS, del *trimming*, de los pesos y del truncamiento en cada réplica, y conservación de la codificación de covariables. Se informan IC por percentiles y las réplicas fallidas.

## Desenlaces binarios y continuos

Medias ponderadas de Hajek por grupo y diferencias (y razones) con errores estándar de la función de influencia.

## Hazard acumulado de Nelson-Aalen

H(t) = Σ d_j/n_j con recuentos ponderados. Sin pesos, la varianza es la de Aalen (Σ d_j/n_j²); con pesos, el jackknife infinitesimal que trata los pesos como fijos, ambas iguales a `survival::survfit`. Los IC se calculan en escala logarítmica.

## Varianza agrupada por centro

Opcionalmente, las funciones de influencia (residuos de score ponderados en el Cox; función de influencia del RMST) se suman dentro de cada centro antes de elevarlas al cuadrado, lo que equivale a `coxph(..., cluster = centro)`. En la diferencia de RMST ambas estrategias comparten conglomerados, por lo que se agrega la influencia de la diferencia. Con pocos centros este estimador tiende a subestimar la varianza y la aplicación lo advierte.

## Análisis por centro

Curvas de Kaplan-Meier y Nelson-Aalen por centro y estrategia con los pesos del modelo principal (no reestimados por centro). En cada centro con ambas estrategias y eventos en ambas se ajusta un Cox ponderado con varianza robusta. Heterogeneidad: Q = Σ (β_c - β̄)²/se_c², con β̄ la media ponderada por 1/se_c², e I² = max(0, (Q - gl)/Q) (Higgins y Thompson, 2002). Interacción: prueba de Wald conjunta de los términos tratamiento × centro en un Cox estratificado por centro con varianza robusta.

## Multiverso de ensayos objetivo

Cada decisión incluida define una dimensión con sus opciones; la opción del análisis principal siempre forma parte de la rejilla. Se analizan todas las combinaciones o, si superan el máximo configurado, una muestra aleatoria reproducible que incluye el análisis principal. Cada especificación se ejecuta con el proceso completo (cohorte, propensity score, pesos, Cox y RMST). Resúmenes: distribución de los HR, proporción de IC por debajo, por encima o que incluyen 1, percentil del análisis principal, cociente var(log HR entre especificaciones)/media(se²) (Ferguson et al., 2025) y coeficientes de un modelo lineal descriptivo del log HR sobre indicadores de cada opción (cambio promedio respecto de la opción principal). Cambiar el método de ponderación puede cambiar el estimando, lo que se señala en la figura y en el informe.
