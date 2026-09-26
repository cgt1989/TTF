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

El truncamiento limita los pesos a percentiles de su distribución (interpolación lineal, tipo 7 de R). El *trimming* excluye participantes con PS fuera de un intervalo y modifica la población objetivo; el PS no se reestima tras la exclusión.

## Balance y positividad

SMD para variables continuas: (m1 - m0)/DE_ref; para proporciones: (p1 - p0)/sqrt(p(1 - p) combinada). DE_ref se calcula en la muestra sin ponderar (combinada para ATE y ATO, del grupo tratado para ATT) y se mantiene tras la ponderación. Se informan además las razones de varianzas de las variables continuas. La positividad se describe con la distribución del PS por grupo, la región de soporte común, los PS cercanos a 0 o 1, la distribución de los pesos y el tamaño muestral efectivo de Kish, (Σw)²/Σw².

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
