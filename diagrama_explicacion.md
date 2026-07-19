# Explicacion de los diagramas del notebook Made With ML

Este documento explica las seis hojas del archivo `diagrama_notebook.drawio`, que resume el flujo principal de `notebooks/madewithml.ipynb`.

El notebook desarrolla un flujo completo de machine learning para clasificar proyectos de Made With ML: parte desde datos crudos, construye datasets procesados, entrena un modelo basado en SciBERT, evalua su comportamiento y finalmente expone inferencia batch y online.

## 1. Vista general

La primera hoja muestra el flujo end-to-end del notebook. Su objetivo no es entrar en cada implementacion, sino ubicar las grandes etapas y los artefactos que pasan de una fase a otra.

El recorrido comienza con el **setup**, donde se preparan imports, configuracion de GPU/CUDA, Ray, paths y almacenamiento local. Luego viene la fase de **data ingestion**, donde el dataset se carga desde un CSV local o remoto, y se transforma en estructuras de pandas o Ray Dataset segun el momento del notebook.

Despues aparece **data splitting**, donde se separan los datos en train, validation y test con estratificacion por `tag`. Esta separacion es importante porque el problema es multiclase y se busca preservar la distribucion de clases en los splits.

La etapa de **EDA** permite inspeccionar la distribucion de tags, palabras frecuentes y ejemplos por clase. Esta fase ayuda a entender el problema antes de transformar los datos para entrenamiento.

Luego sigue **preprocessing**, que concentra el feature engineering, limpieza de texto, codificacion de labels, tokenizacion con SciBERT y procesamiento distribuido con Ray `map_batches`.

La segunda gran zona del diagrama corresponde al entrenamiento:

- `Training setup`: seeds, `load_data` y `CustomPreprocessor`.
- `Model`: SciBERT con dropout y una cabeza lineal de clasificacion.
- `Batching`: padding, `collate_fn`, tensores de PyTorch y device.
- `Training loop`: `train_step`, `eval_step`, class weights y checkpointing.
- `Ray TorchTrainer`: orquestacion del entrenamiento, metricas y checkpoints.

Desde ahi se derivan tres caminos:

- **Experiment tracking**, para registrar experimentos con MLflow.
- **Tuning**, para probar multiples configuraciones con Ray Tune.
- **Evaluation**, para medir y diagnosticar el modelo.

Finalmente, el flujo termina en **Serving**, donde el modelo entrenado se usa para inferencia batch y para una API online con FastAPI y Ray Serve.

La vista general tambien incluye dos artefactos centrales:

- **Artefactos de datos**: `df`, `train_df`, `val_df`, `test_df` y Ray Datasets.
- **Artefactos de modelo**: `best_checkpoint`, `TorchPredictor` y metricas.

## 2. Data & preprocessing

La segunda hoja detalla como el notebook transforma el CSV crudo en datasets tokenizados listos para entrenamiento.

El punto de entrada es el **dataset source**. El notebook usa `datasets/dataset.csv` si existe localmente; si no, puede usar el CSV remoto del proyecto Made With ML. Las columnas crudas principales son:

- `id`
- `created_on`
- `title`
- `description`
- `tag`

La pregunta guia de esta hoja es: como convertir cada proyecto en texto y label numerico para una clasificacion multiclase.

El diagrama separa dos rutas.

### Ruta exploratoria en pandas

Esta ruta se usa para inspeccionar, entender y validar transformaciones rapidamente.

Primero se carga el dataset con `pd.read_csv(DATASET_LOC)`. Luego se divide con `train_test_split`, generando `train_df` y `val_df` con estratificacion por `tag`.

Sobre esta version en pandas se ejecuta EDA:

- `value_counts`
- distribucion de tags
- word clouds por clase
- inspeccion de ejemplos

Despues comienza el preprocessing textual. El feature engineering crea una columna `text` combinando `title` y `description`. Luego `clean_text(text)` aplica limpieza: lowercase, eliminacion de stopwords, stemming y limpieza con regex.

Finalmente, el DataFrame limpio elimina columnas que ya no se usan directamente (`id`, `created_on`, `title`, `description`) y conserva la informacion necesaria para modelar: texto limpio y etiqueta.

### Contratos compartidos

La parte central del diagrama representa los contratos que conectan pandas, Ray y entrenamiento.

Primero esta el **label encoding**:

- `tags = train_df.tag.unique()`
- `class_to_index`
- `index_to_class`

Este mapping convierte etiquetas textuales en ids numericos para entrenamiento, y permite decodificar predicciones despues.

Luego aparece el **Tokenizer SciBERT**, basado en `BertTokenizer` con el modelo `allenai/scibert_scivocab_uncased`.

La funcion `preprocess(df, class_to_index)` empaqueta las transformaciones clave:

- feature engineering
- limpieza
- label encoding
- tokenizacion

Esto convierte cada fila en un registro preparado para el modelo.

### Ruta distribuida con Ray

La ruta Ray es la que escala y alimenta el entrenamiento posterior.

Primero se carga el CSV con `ray.data.read_csv`, se aplica `random_shuffle(seed=1234)` y luego se divide con `stratify_split(ds)` para obtener `train_ds` y `val_ds`.

Despues se usa `map_batches(preprocess)` con `batch_format="pandas"` y `fn_kwargs={class_to_index}`. Esto permite aplicar la misma funcion de preprocessing sobre batches distribuidos.

La salida es un dataset procesado con:

- texto limpio
- target numerico
- `ids`
- `masks`

Ese contrato de salida es lo que consumen `collate_fn`, PyTorch y Ray Train en la etapa siguiente.

## 3. Training internals

La tercera hoja explica como el notebook convierte datasets procesados en un modelo entrenado, metricas y checkpoints.

La entrada principal viene desde preprocessing: `train_ds` y `val_ds` ya contienen `text`, `targets`, `ids` y `masks`.

Primero se prepara el entorno reproducible:

- `set_seeds()`
- `load_data()`
- limpieza de memoria CUDA

Luego aparece `CustomPreprocessor`, que tiene dos responsabilidades:

- `fit()`: aprende `class_to_index`.
- `transform()`: aplica `preprocess` sobre un Ray Dataset.

Los datasets se materializan con `train_ds.materialize()` y `val_ds.materialize()` para que Ray pueda reutilizarlos de forma eficiente durante el entrenamiento.

### Componentes PyTorch

El modelo base es `BertModel` usando SciBERT (`allenai/scibert_scivocab_uncased`). A partir de su `hidden_size` se define `embedding_dim`.

La clase `FinetunedLLM` envuelve ese modelo base:

1. Toma la salida pooled de SciBERT.
2. Aplica dropout.
3. Usa una capa `Linear(num_classes)` para clasificar.

El batching se maneja con:

- `pad_array`, que normaliza la longitud de `ids` y `masks`.
- `collate_fn`, que convierte `ids`, `masks` y `targets` en tensores de PyTorch en el device adecuado.

Luego se definen componentes de entrenamiento:

- class weights
- loss function
- optimizer
- scheduler

### Loop por worker

El entrenamiento real vive dentro de `train_loop_per_worker(config)`.

La configuracion incluye hiperparametros como:

- `dropout_p`
- `lr`
- `lr_factor`
- `lr_patience`
- `num_epochs`
- `batch_size`
- `num_classes`

Dentro del loop se inicializan modelo, optimizador, scheduler y se ejecutan epochs.

Cada epoch usa:

- `train_step`: itera sobre batches, ejecuta forward pass, calcula loss, hace backward y actualiza parametros.
- `eval_step`: ejecuta inferencia sobre validacion, calcula `val_loss`, `y_true` y `y_pred`.

### Orquestacion con Ray Train

Ray Train envuelve el loop PyTorch para distribuir ejecucion, datos y checkpoints.

El diagrama muestra:

- `ScalingConfig`: numero de workers y recursos CPU/GPU.
- `RunConfig`: path de almacenamiento y configuracion de checkpoints.
- `DataConfig`: reglas para dividir datasets entre workers.
- `TorchTrainer`: combina loop, configs, datasets y metadata.
- `trainer.fit()`: ejecuta el entrenamiento.

La salida principal es:

- `results.metrics_dataframe`: metricas por epoch.
- `results.best_checkpoints`: mejor checkpoint segun `val_loss`.

Estos artefactos alimentan evaluacion, tracking, tuning e inferencia.

## 4. Experiment tracking & tuning

La cuarta hoja explica como el notebook registra experimentos con MLflow, ejecuta multiples trials con Ray Tune/HyperOpt y recupera el mejor checkpoint para evaluacion o serving.

Esta hoja existe porque `Experiment tracking`, `Dashboard`, `Loading` y `Hyperparameter tuning` no son pasos aislados: juntos forman el mecanismo para comparar corridas y decidir que modelo usar.

### MLflow tracking setup

Primero se configura un tracking store local:

```python
MODEL_REGISTRY = Path(f"{EFS_DIR}/mlflow")
MLFLOW_TRACKING_URI = "file://" + str(MODEL_REGISTRY.absolute())
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
```

Esto le dice a MLflow donde guardar experimentos, runs, metricas, parametros y artefactos.

Luego se crea un nombre de experimento:

```python
experiment_name = f"llm-{int(time.time())}"
```

Ese experimento agrupa la corrida normal y los trials de tuning.

La pieza que conecta Ray con MLflow es:

```python
mlflow_callback = MLflowLoggerCallback(
    tracking_uri=MLFLOW_TRACKING_URI,
    experiment_name=experiment_name,
    save_artifact=True,
)
```

Con `save_artifact=True`, MLflow conserva tambien artefactos de Ray como `progress.csv`, `result.json` y checkpoints.

### Entrenamiento registrado

El callback se inserta en `RunConfig`:

```python
run_config = RunConfig(
    callbacks=[mlflow_callback],
    checkpoint_config=checkpoint_config,
    storage_path=EFS_DIR,
    local_dir=EFS_DIR,
)
```

Luego se crea un `TorchTrainer` normal, pero ahora cada llamada a `train.report(...)` queda registrada en MLflow.

Durante el entrenamiento se reportan:

- `epoch`
- `lr`
- `train_loss`
- `val_loss`
- checkpoint

Esta corrida es la baseline registrada: usa los hiperparametros manuales definidos en `train_loop_config`.

### Ray Tune + HyperOpt

La seccion de tuning usa Ray Tune para ejecutar multiples trials:

```python
num_runs = 10
```

Cada trial es una corrida distinta con una combinacion de hiperparametros.

El punto inicial es:

```python
initial_params = [{
    "train_loop_config": {
        "dropout_p": 0.5,
        "lr": 1e-4,
        "lr_factor": 0.8,
        "lr_patience": 3,
    }
}]
```

Luego se define el espacio de busqueda:

```python
param_space = {
    "train_loop_config": {
        "dropout_p": tune.uniform(0.3, 0.9),
        "lr": tune.loguniform(1e-5, 5e-4),
        "lr_factor": tune.uniform(0.1, 0.9),
        "lr_patience": tune.uniform(1, 10),
    }
}
```

HyperOptSearch decide que combinaciones probar dentro de ese espacio. No evita correr trials; decide cuales conviene probar.

Tambien se usa `ConcurrencyLimiter` para controlar cuantos trials se ejecutan al mismo tiempo y `AsyncHyperBandScheduler` para priorizar trials segun `val_loss`.

Finalmente:

```python
results = tuner.fit()
```

ejecuta los trials. Como el `RunConfig` tambien contiene el callback de MLflow, cada trial queda registrado como un run comparable.

### Dashboard, comparacion y loading

MLflow permite inspeccionar visualmente los runs:

```bash
mlflow server -h 0.0.0.0 -p 8080 --backend-store-uri $EFS_DIR/mlflow
```

En local, si `EFS_DIR` no existe en la terminal, se puede usar la ruta directa:

```bash
mlflow server -h 0.0.0.0 -p 8080 --backend-store-uri efs/mlflow
```

El notebook tambien consulta los runs desde Python:

```python
sorted_runs = mlflow.search_runs(
    experiment_names=[experiment_name],
    order_by=["metrics.val_loss ASC"],
)
```

Esto ordena las corridas por menor `val_loss`. Luego se puede elegir `best_run` o `best_trial`.

Para recuperar el modelo, el notebook usa:

```python
def get_best_checkpoint(run_id):
    artifact_dir = urlparse(mlflow.get_run(run_id).info.artifact_uri).path
    results = Result.from_path(artifact_dir)
    return results.best_checkpoints[0][0]
```

Esta funcion transforma un `run_id` de MLflow en un checkpoint de Ray Train. Ese checkpoint se usa para reconstruir:

```python
predictor = TorchPredictor.from_checkpoint(best_checkpoint)
```

La salida de esta hoja es el puente hacia las secciones posteriores: `Evaluation diagnostics` y `Serving path` consumen el checkpoint o predictor seleccionado.

## 5. Evaluation diagnostics

La quinta hoja explica como el notebook transforma un checkpoint entrenado en evidencia sobre la calidad del modelo.

La entrada viene de dos lugares:

- `best_checkpoint / run_id`: producido por Ray Train, Ray Tune o MLflow.
- `test_ds`: split retenido para evaluacion final.

La pregunta guia es no quedarse solo con el score global, sino entender donde falla el modelo, por que falla y si se comporta como esperamos.

### Prediccion y probabilidades

Primero se reconstruye el predictor:

```python
TorchPredictor.from_checkpoint(best_checkpoint)
```

Esto restaura el modelo finetuned y el preprocessor. Luego se aplica:

```python
preprocessor.transform(test_ds)
```

El split de prueba pasa por limpieza, label encoding y tokenizacion.

Despues se generan predicciones con:

- `predict_dataset`
- `predict_proba`

Los artefactos resultantes son:

- `y_true`
- `y_pred`
- `y_prob`
- nombres de clases

### Metricas y matrices

Con `y_true` y `y_pred` se calculan metricas globales:

- precision
- recall
- F1

Luego se calculan metricas por clase con un reporte fine-grained, equivalente a un `classification_report`. Esto permite identificar que tags funcionan bien y cuales son debiles.

La confusion matrix cruza clases reales contra clases predichas. Su valor esta en mostrar pares de clases que el modelo confunde con frecuencia.

### Analisis de errores

El diagrama incluye tres tipos de diagnostico.

Primero, los ejemplos donde la probabilidad asignada a la clase correcta cae bajo cierto threshold. Estos casos pueden revelar ejemplos ambiguos o clases mal aprendidas.

Segundo, `cleanlab` con `find_label_issues`, que detecta ejemplos sospechosos o potencialmente mal etiquetados usando confidence learning.

Tercero, slice metrics. El notebook define slices como `nlp_llm` y `short_text` para medir rendimiento en subconjuntos especificos. Esto permite detectar fallas sistematicas que no siempre aparecen en la metrica global.

### Interpretabilidad y comportamiento

La hoja tambien incluye LIME y behavioral testing.

LIME usa `LimeTextExplainer` y `classifier_fn` para explicar que tokens empujan una prediccion. Esto ayuda a revisar si el modelo esta usando senales razonables.

Behavioral testing usa casos construidos para validar invariancias, expectativas y posibles regresiones. Es una forma mas controlada de verificar comportamiento antes de exponer el modelo.

La salida conceptual de esta hoja es una decision para serving: solo conviene servir el modelo cuando las metricas son aceptables, los errores estan entendidos y existe una regla razonable para manejar predicciones inseguras.

## 6. Serving path

La sexta hoja cierra el flujo del notebook: toma el mejor modelo y lo usa para inferencia batch y online.

La entrada comun es el `run_id` seleccionado desde MLflow:

```python
run_id = sorted_runs.iloc[0].run_id
```

Luego se recupera el mejor checkpoint:

```python
best_checkpoint = get_best_checkpoint(run_id=run_id)
```

Con ese checkpoint se construye el predictor:

```python
predictor = TorchPredictor.from_checkpoint(best_checkpoint)
```

Este predictor reutiliza los contratos definidos antes: modelo entrenado, preprocessor y logica de prediccion.

### Batch inference offline

La ruta batch usa Ray Dataset.

Primero se transforma `test_ds`:

```python
preprocessed_ds = preprocessor.transform(test_ds)
```

Luego se ejecuta:

```python
predictor.predict_dataset(preprocessed_ds, batch_size=128)
```

Esta ruta sirve para procesar muchos registros offline, generar reportes, evaluar datasets completos o alimentar pipelines batch.

### Online inference base

La ruta online introduce FastAPI y Ray Serve.

Primero se define una app:

```python
app = FastAPI(
    title="Made With ML",
    description="Classify machine learning projects.",
    version="0.1",
)
```

Luego `ModelDeployment` se decora con:

- `@serve.deployment`
- `@serve.ingress(app)`

En `__init__`, el deployment configura MLflow, recupera el checkpoint y carga `TorchPredictor` en CPU para serving.

El endpoint principal es:

```python
@app.post("/predict/")
```

La request espera JSON con `title` y `description`. Con esos campos se crea un `sample_ds` usando:

```python
ray.data.from_items(...)
```

Luego se llama:

```python
predict_proba(ds=sample_ds, predictor=self.predictor)
```

La respuesta contiene prediccion y probabilidades por clase.

### Custom logic robusta

El notebook muestra un problema habitual: los modelos neuronales pueden ser demasiado confiados y siempre devolver alguna clase, incluso con texto sin sentido.

Para manejarlo, se define `ModelDeploymentRobust`, que agrega un threshold:

```python
threshold = 0.9
```

Despues de `predict_proba`, revisa la probabilidad de la clase predicha:

```python
if prob[pred] < self.threshold:
    results[i]["prediction"] = "other"
```

Si la confianza es baja, la prediccion se cambia a `other`. Si la confianza es suficiente, se mantiene la clase original.

La respuesta final de la API tiene la forma:

```json
{
  "results": [
    {
      "prediction": "...",
      "probabilities": {}
    }
  ]
}
```

Esta ultima hoja conecta todo lo anterior: el modelo entrenado, el preprocessor, el checkpoint, `predict_proba`, la evaluacion de confianza y la exposicion mediante una API.

## Cierre

Con estas seis hojas, el diagrama cubre el flujo principal del notebook:

1. Vista general del sistema.
2. Preparacion y transformacion de datos.
3. Entrenamiento interno del modelo.
4. Experiment tracking, MLflow, dashboard, loading y tuning.
5. Evaluacion y diagnostico.
6. Serving batch y online.
