# Scorecard de crédito y modelo de PD desde cero

Un mini proyecto para aprender cómo un banco estima la **probabilidad de default (PD)** de un cliente y la convierte en un **puntaje de crédito** (scorecard). Todo corre en tu computadora en menos de un minuto, con una base de datos **inventada** de 10,000 clientes.

> Los datos son 100% sintéticos. No representan a ninguna persona ni entidad real.

![Tasa de default por banda de puntaje](img/default_por_banda.png)

## Qué vas a aprender

- Qué es la **PD** y por qué se modela con **regresión logística**.
- Cómo agrupar variables en tramos (**binning**) y medir su poder con **WoE** e **IV**.
- Cómo evaluar un modelo de riesgo con **AUC, Gini y KS**.
- Cómo transformar el modelo en una **scorecard de puntos** (base 600, PDO 20).

## El flujo completo

```mermaid
flowchart LR
    A[01_generar_datos.py<br/>Base sintética<br/>10,000 clientes] --> B[Limpieza<br/>ingresos faltantes]
    B --> C[Partición<br/>70% entrenamiento<br/>30% prueba]
    C --> D[Binning<br/>5 tramos por variable]
    D --> E[WoE e IV<br/>por tramo]
    E --> F{IV >= 0.02?}
    F -- Sí --> G[Regresión logística<br/>sobre WoE]
    F -- No --> X[Variable descartada]
    G --> H[Métricas<br/>AUC · Gini · KS]
    G --> I[Scorecard<br/>puntos por tramo]
    I --> J[Puntaje de cada cliente<br/>y bandas de riesgo]
```

## Estructura

```
scorecard-pd-credito/
├── src/
│   ├── 01_generar_datos.py      # crea data/clientes.csv
│   └── 02_modelo_scorecard.py   # WoE/IV, modelo, métricas, scorecard y gráficos
├── data/clientes.csv            # base sintética (ya incluida)
├── outputs/                     # tablas: IV, scorecard, puntajes, métricas
├── img/                         # gráficos generados
└── requirements.txt
```

## Cómo replicarlo paso a paso

1. **Clona el repositorio**
   ```bash
   git clone https://github.com/cordovatorres8/scorecard-pd-credito.git
   cd scorecard-pd-credito
   ```
2. **Crea un entorno e instala las librerías**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate    |  Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Genera la base de datos** (opcional, ya viene incluida)
   ```bash
   python src/01_generar_datos.py
   ```
4. **Entrena el modelo y arma la scorecard**
   ```bash
   python src/02_modelo_scorecard.py
   ```
5. **Revisa los resultados** en `outputs/` (tablas CSV y métricas) y en `img/` (gráficos).

## La base de datos

| Variable | Descripción |
|---|---|
| `edad` | Edad del cliente (21 a 69 años) |
| `ingreso_mensual` | Ingreso en soles (2% vacío, para practicar limpieza) |
| `antiguedad_laboral` | Años en el empleo actual |
| `deuda_total` | Deuda total en el sistema |
| `ratio_deuda_ingreso` | Deuda total / ingreso anual |
| `num_atrasos_12m` | Veces que se atrasó en los últimos 12 meses |
| `uso_linea_pct` | % de la línea de crédito que usa |
| `tipo_vivienda` | propia, alquilada o familiar |
| `default_12m` | **Objetivo**: 1 si cayó en default en los siguientes 12 meses |

La tasa de default es de alrededor de **14%**.

## Conceptos clave en 1 minuto

**PD (probabilidad de default).** La probabilidad de que un cliente no pague en un horizonte de tiempo (aquí, 12 meses). La regresión logística es el modelo clásico porque su salida siempre está entre 0 y 1.

**WoE (Weight of Evidence).** Para cada tramo de una variable mide qué tanto se inclina hacia buenos o malos:

```math
WoE = \ln\left(\frac{\text{Dist. buenos}}{\text{Dist. malos}}\right)
```

Donde *Dist. buenos* es la proporción del total de buenos que cae en ese tramo (y lo mismo para malos).

WoE positivo = tramo más seguro; negativo = tramo más riesgoso.

**IV (Information Value).** Resume el poder predictivo de toda la variable:

```math
IV = \sum_{\text{tramos}} \left(\text{Dist. buenos} - \text{Dist. malos}\right) \times WoE
```

| IV | Poder |
|---|---|
| < 0.02 | sin poder |
| 0.02 a 0.1 | débil |
| 0.1 a 0.3 | medio |
| > 0.3 | fuerte |

![Information Value por variable](img/information_value.png)

**AUC y Gini.** El AUC es la probabilidad de que el modelo le dé más riesgo a un malo que a un bueno escogidos al azar. Gini = 2 × AUC − 1.

**KS.** La máxima separación entre la distribución acumulada de buenos y malos. Cuanto más alto, mejor separa.

**Scorecard.** Convierte el modelo en puntos fáciles de leer. Aquí, **600 puntos equivalen a odds de 50 buenos por cada malo**, y cada **20 puntos** (PDO) las odds se duplican.

```
Factor = PDO / ln(2)
Offset = 600 − Factor × ln(50)
Puntos del tramo = −(β × WoE + intercepto / n) × Factor + Offset / n
```

## Resultados

| Métrica (muestra de prueba) | Valor |
|---|---|
| AUC | 0.68 |
| Gini | 0.36 |
| KS | 0.27 |
| Tasa de default real | 14.0% |
| PD promedio estimada | 13.9% |

La PD promedio estimada casi coincide con la tasa real: el modelo está bien **calibrado**.

![Curva ROC](img/curva_roc.png)

![Distribución del puntaje](img/distribucion_puntaje.png)

Un extracto de la scorecard (`outputs/scorecard.csv`):

| Variable | Tramo | Tasa de default | WoE | Puntos |
|---|---|---|---|---|
| edad | hasta 30 | 20.2% | −0.44 | 64 |
| edad | más de 60 | 7.9% | 0.64 | 97 |
| ratio_deuda_ingreso | hasta 0.12 | 9.1% | 0.48 | 92 |
| ratio_deuda_ingreso | más de 0.45 | 21.2% | −0.50 | 62 |

## Retos para practicar

1. Cambia `N_TRAMOS` de 5 a 10. ¿Mejora o empeora el AUC? ¿Por qué podría sobreajustar?
2. Revisa que el WoE de cada variable sea **monótono** (que suba o baje en orden). Si no lo es, junta tramos.
3. Agrega una variable nueva en `01_generar_datos.py` (por ejemplo, `num_productos`) y mira su IV.
4. Cambia la base de la scorecard a 500 puntos y PDO 40. ¿Cambia el orden de los clientes?
5. Calcula el **PSI** entre la muestra de entrenamiento y la de prueba para ver si la población es estable.

## Licencia

MIT. Úsalo, cópialo y mejóralo libremente.
