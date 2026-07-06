# Green RecSys — Hito 3 (código)

Comparación de la **tasa de emisiones de CO₂** vs. calidad de ranking en recomendadores
basados en *knowledge graph*. El código de H3 está **dividido por familia de modelos** en
notebooks independientes para sobrevivir a cortes de sesión de Colab: cada notebook corre solo
su familia y **guarda los resultados de forma incremental** en un almacén compartido que luego
consume el notebook de análisis.

## Estructura

| Archivo | Qué hace |
|---|---|
| `greenrec_common.py` | **Módulo compartido**: loaders de datasets + KG, métricas, CodeCarbon, runners de RecBole y SSLRec (con los parches de compatibilidad), `RunStore` (guardado incremental/resumible) y `run_and_log` (orquesta una corrida y captura TODO). |
| `H3_1_baselines.ipynb` | Random, MostPopular |
| `H3_2_embedding.ipynb` | CKE, KTUP, MKR, CFKG (RecBole) |
| `H3_3_gnn.ipynb` | RippleNet, KGCN, KGNNLS, KGAT (RecBole) |
| `H3_4_sslrec.ipynb` | KGIN, KGCL, KGRec, DiffKG (SSLRec, vía subprocess) |
| `H3_5_analysis.ipynb` | Carga `h3_results.csv` → tablas, conclusiones **por familia**, figuras y **ejemplos de recomendaciones** |
| `H3_6_finetuning.ipynb` | **Costo de fine-tuning** en ml-100k: barrido OFAT (3 valores/hiperparámetro), sensibilidad por modelo y CO₂ proyectado del grid completo. Guarda en `h3_finetune.csv` (separado). |
| `Paper/` | **Paper final** en formato NeurIPS 2024: `paper.tex`, `references.bib`, `neurips_2024.sty` y `figs/` (figuras exportadas de `H3_5_analysis.ipynb`). Compilar con pdfLaTeX + BibTeX (p.ej. Overleaf). Todas las tablas del paper provienen de `h3_results.csv` y `h3_finetune.csv`. |

## Cómo correr (Colab)

1. **Sube `greenrec_common.py` a tu Google Drive** en `MyDrive/GreenRecSys/H3/`
   (los notebooks lo buscan ahí; también aceptan `/content` o el repo clonado).
2. Abre el notebook de la familia que quieras correr.
3. Ejecuta la **celda de bootstrap** (instala dependencias). La primera vez, si reinstala
   `numpy<2`, **pide reiniciar el runtime** — reinícialo y vuelve a ejecutar (`Run all`).
4. El notebook monta Drive y guarda en `MyDrive/GreenRecSys/H3/h3_results.csv`.
5. Cuando termines de correr las familias, abre `H3_5_analysis.ipynb` para las tablas y figuras.

> **Resiliencia a cortes:** los resultados se guardan **tras cada modelo**. Si la sesión se
> corta, vuelve a ejecutar el mismo notebook: las corridas ya completadas (`status=ok`) se
> **saltan** automáticamente (resume).

## Qué se guarda (por cada `dataset × modelo × seed`)

`h3_results.csv` — una fila con:
- **Métricas completas** (Precision/Recall/Hit/MAP/nDCG/MRR + Diversity/ItemCoverage/Novelty/MeanPop),
  calculadas con nuestro evaluador sobre las recomendaciones (comparable entre todos los modelos).
- **CO₂** (kg y mg) y **desglose de energía** de CodeCarbon (CPU/GPU/RAM kWh, potencia, duración).
- **Eficiencia ambiental** `nDCG_per_gCO2`, tiempos de entrenamiento/inferencia.
- **n.º de parámetros entrenables**, config usada, framework, hardware (GPU/CPU), seed, timestamp.
- Para SSLRec: además su Recall/nDCG auto-reportado (`sslrec_*`) para contraste.

`recs/<dataset>__<modelo>__s<seed>.json.gz` — el **top-K por usuario** (IDs). Permite
**recomputar cualquier métrica** o mostrar **ejemplos de recomendaciones** sin re-entrenar.

## Ajustes frecuentes
- **Datasets**: edita `DATASETS` en la celda de configuración (p.ej. `['ml-100k','lastfm-2k','ml-1m']`).
- **Hiperparámetros RecBole**: `run_and_log(..., recbole_config={'epochs': 30})`.
- **Epochs de SSLRec**: variable `SSLREC_EPOCHS` en el notebook `H3_4_sslrec.ipynb`.

## Notas
- KGAT depende de DGL/torchdata y puede fallar en Colab (torch 2.x / Python 3.12). Si falla,
  queda como `status=error` y el resto continúa.
- Los modelos SSLRec se integran clonando el repo de SSLRec y parchándolo en tiempo de ejecución
  (shim de `torch_scatter`, etc.); todo eso lo maneja `greenrec_common.py`.
