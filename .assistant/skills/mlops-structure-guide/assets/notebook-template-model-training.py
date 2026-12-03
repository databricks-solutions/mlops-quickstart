# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Model Training Notebook
# MAGIC
# MAGIC This notebook trains a model on the feature table and registers it to Unity Catalog with the `@challenger` alias.
# MAGIC
# MAGIC **TODO:** Adapt this notebook to your algorithm, features, target, and metrics.

# COMMAND ----------

# Install dependencies
%pip install -r ../../requirements.txt
dbutils.library.restartPython()

# COMMAND ----------

# Define widgets for parameterization
dbutils.widgets.text("catalog_name", "mlops_quickstart_dev")
dbutils.widgets.text("schema_name", "iris")
dbutils.widgets.text("model_version", "1")

catalog_name = dbutils.widgets.get("catalog_name")
schema_name = dbutils.widgets.get("schema_name")
model_version = dbutils.widgets.get("model_version")

print(f"Catalog: {catalog_name}")
print(f"Schema: {schema_name}")
print(f"Model version: {model_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Set up MLflow experiment
# MAGIC
# MAGIC Use a user-scoped experiment to avoid collisions during development.

# COMMAND ----------

import mlflow
import mlflow.sklearn

# Get current user email
user_email = spark.sql("SELECT current_user()").collect()[0][0]

# Set experiment to user-scoped path to avoid collisions
# TODO: Change "iris_model" to your model name
experiment_path = f"/Users/{user_email}/iris_model_{catalog_name}"
mlflow.set_experiment(experiment_path)

print(f"MLflow experiment: {experiment_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load feature table
# MAGIC
# MAGIC Read the feature table created by the data ingestion notebook.

# COMMAND ----------

import pandas as pd

# TODO: Change "iris_data" to your feature table name
table_name = f"{catalog_name}.{schema_name}.iris_data"

# Load data. mlflow.data.load_delta keeps a reference to the UC table so the run records lineage to it.
train_source = mlflow.data.load_delta(table_name=table_name)
df = train_source.df.toPandas()

print(f"Loaded {len(df)} rows from {table_name}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Prepare features and target
# MAGIC
# MAGIC **TODO:** Adapt this to your features and target column.

# COMMAND ----------

from sklearn.model_selection import train_test_split

# Define features and target
# TODO: Change feature and target column names to match your dataset
feature_cols = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target_col = 'target'

X = df[feature_cols]
y = df[target_col]

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {len(X_train)} rows")
print(f"Test set: {len(X_test)} rows")
print(f"\nFeatures: {feature_cols}")
print(f"Target: {target_col}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Train model
# MAGIC
# MAGIC **TODO:** Replace with your chosen algorithm.

# COMMAND ----------

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# TODO: Replace DecisionTreeClassifier with your algorithm
# Examples:
# - Classification: RandomForestClassifier, LogisticRegression, XGBClassifier
# - Regression: LinearRegression, XGBRegressor, RandomForestRegressor
# - Clustering: KMeans, DBSCAN (no target column needed)

model = DecisionTreeClassifier(random_state=42, max_depth=5)
model.fit(X_train, y_train)

print("✓ Model trained successfully")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Evaluate and log metrics
# MAGIC
# MAGIC **TODO:** Adapt metrics to your problem type.

# COMMAND ----------

# Make predictions
y_pred = model.predict(X_test)

# Compute metrics
# TODO: Change metrics based on your problem type:
# - Classification: accuracy, f1_score, precision_score, recall_score, roc_auc_score
# - Regression: mean_squared_error, mean_absolute_error, r2_score
# - Clustering: silhouette_score, davies_bouldin_score

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')

print(f"Accuracy:  {accuracy:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Log to MLflow and register model
# MAGIC
# MAGIC MLflow 3 pattern ([Track and compare models using MLflow Logged Models](https://docs.databricks.com/aws/en/mlflow/logged-model)):
# MAGIC 1. `log_model(name=...)` creates a **LoggedModel**: a first-class entity with its own ID, params, and metrics.
# MAGIC 2. `log_metrics(model_id=..., dataset=...)` links the metrics to that LoggedModel and to the dataset they were computed on.
# MAGIC 3. `register_model("models:/<model_id>", ...)` registers the LoggedModel in Unity Catalog.
# MAGIC
# MAGIC Register the model with the `@challenger` alias. The deployment pipeline will promote it to `@champion` after evaluation.

# COMMAND ----------

from mlflow.models.signature import infer_signature

# Register models in Unity Catalog (the Databricks default in MLflow 3; set it explicitly)
mlflow.set_registry_uri("databricks-uc")

# TODO: Change "iris_model" to your model name
model_short_name = "iris_model"
model_name = f"{catalog_name}.{schema_name}.{model_short_name}"

# TODO: Keep these in sync with the hyperparameters you passed to the model in Step 4
params = {"algorithm": "DecisionTreeClassifier", "max_depth": 5, "random_state": 42, "test_size": 0.2}

with mlflow.start_run() as run:
    # Log the model as a LoggedModel. MLflow 3 uses `name` (not `artifact_path`).
    # Unity Catalog needs a signature: infer it from the inputs and the model's outputs.
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name=model_short_name,
        params=params,
        signature=infer_signature(X_train, model.predict(X_train)),
        input_example=X_train.head(),
    )

    # Link the test metrics to the LoggedModel and to the test dataset.
    # TODO: Rename the dataset and keep the metric names in sync with Step 5
    test_dataset = mlflow.data.from_pandas(
        X_test.assign(**{target_col: y_test}), name="test", targets=target_col
    )
    mlflow.log_metrics(
        metrics={
            "test_accuracy": accuracy,
            "test_f1_score": f1,
            "test_precision": precision,
            "test_recall": recall,
        },
        model_id=model_info.model_id,
        dataset=test_dataset,
    )

    # Log the feature table as the run's input, for lineage
    mlflow.log_input(train_source, context="training")

print(f"✓ Logged model {model_info.model_id} from run {run.info.run_id}")

# COMMAND ----------

# Register the LoggedModel you just trained and give it the @challenger alias.
# Use the LoggedModel URI (models:/<model_id>), the MLflow 3 replacement for runs:/<run_id>/model.
registered_model = mlflow.register_model(f"models:/{model_info.model_id}", model_name)

client = mlflow.MlflowClient()
client.set_registered_model_alias(model_name, "challenger", registered_model.version)

print(f"✓ Registered model {model_name} version {registered_model.version}")
print(f"✓ Set @challenger alias")

# Optional: register the best LoggedModel in the experiment instead of the one you just trained.
# Rank only on metrics computed on the same dataset, so scores from different test splits never compete:
#
# best_model = mlflow.search_logged_models(
#     experiment_ids=[mlflow.get_experiment_by_name(experiment_path).experiment_id],
#     filter_string="metrics.test_accuracy > 0",
#     datasets=[{"dataset_name": "test", "dataset_digest": test_dataset.digest}],
#     order_by=[
#         {"field_name": "metrics.test_accuracy", "ascending": False, "dataset_name": "test", "dataset_digest": test_dataset.digest},
#         {"field_name": "creation_time", "ascending": False},
#     ],
#     max_results=1,
#     output_format="list",
# )[0]
# registered_model = mlflow.register_model(f"models:/{best_model.model_id}", model_name)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC Model training and registration complete. The model is now available as `@challenger` in the Unity Catalog. The deployment pipeline will evaluate it and promote to `@champion` if it passes approval criteria.
