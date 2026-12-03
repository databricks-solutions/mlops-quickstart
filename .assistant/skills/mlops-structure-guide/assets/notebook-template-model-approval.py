# Databricks notebook source

# COMMAND ----------

# MAGIC %md
# MAGIC # Model Approval Notebook
# MAGIC
# MAGIC Part 2 of the MLflow 3 Deployment Pipeline.
# MAGIC
# MAGIC This notebook applies business logic to decide whether the `@challenger` model should be promoted to production. It can be:
# MAGIC - Automated (if metrics meet criteria)
# MAGIC - Manual (require a human to set an approval tag)
# MAGIC - Hybrid (metrics check + manual review)
# MAGIC
# MAGIC **TODO:** Adapt approval criteria to your business requirements.

# COMMAND ----------

# Install dependencies
%pip install -r ../../../requirements.txt
dbutils.library.restartPython()

# COMMAND ----------

# Define widgets for parameterization
dbutils.widgets.text("catalog_name", "mlops_quickstart_dev")
dbutils.widgets.text("schema_name", "iris")

catalog_name = dbutils.widgets.get("catalog_name")
schema_name = dbutils.widgets.get("schema_name")

print(f"Catalog: {catalog_name}")
print(f"Schema: {schema_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load challenger model and evaluation metrics

# COMMAND ----------

import mlflow
import pandas as pd

# TODO: Change "iris_model" to your model name
model_name = f"{catalog_name}.{schema_name}.iris_model"

client = mlflow.tracking.MlflowClient()

# Get challenger version
challenger_version = client.get_model_version_by_alias(model_name, "challenger")
print(f"Challenger version: {challenger_version.version}")
print(f"Status: {challenger_version.status}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Define approval criteria
# MAGIC
# MAGIC **TODO:** Adapt these thresholds to your business requirements.
# MAGIC
# MAGIC Examples:
# MAGIC - Minimum accuracy threshold (e.g., >= 0.95)
# MAGIC - Improvement over champion (e.g., +5%)
# MAGIC - Business metric requirements
# MAGIC - Fairness/bias checks
# MAGIC - Resource constraints

# COMMAND ----------

# TODO: Set approval thresholds appropriate for your use case
APPROVAL_CRITERIA = {
    'min_accuracy': 0.90,              # Minimum accuracy required
    'min_f1_score': 0.85,              # Minimum F1 score
    'improvement_over_champion': -0.05  # Allow slight decrease (e.g., -5%)
}

print("Approval Criteria:")
for criterion, value in APPROVAL_CRITERIA.items():
    print(f"  {criterion}: {value}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Retrieve evaluation metrics

# COMMAND ----------

# Read the evaluation metrics from the LoggedModel behind each model version (MLflow 3 pattern).
# The evaluation notebook linked them to the eval dataset, so filter on that name.
# TODO: Keep this in sync with EVAL_DATASET_NAME in the evaluation notebook
EVAL_DATASET_NAME = "eval"

def get_eval_metrics(model_version):
    logged_model = mlflow.get_logged_model(model_version.model_id)
    return {
        m.key: m.value
        for m in sorted(logged_model.metrics or [], key=lambda m: m.timestamp)  # latest value wins
        if m.dataset_name == EVAL_DATASET_NAME
    }

metrics = get_eval_metrics(challenger_version)
if not metrics:
    raise Exception(
        f"No '{EVAL_DATASET_NAME}' metrics found on LoggedModel {challenger_version.model_id}. "
        "Please run the evaluation notebook first."
    )

print(f"\nEvaluation Metrics (from LoggedModel {challenger_version.model_id}):")
challenger_accuracy = metrics.get('eval_accuracy', 'N/A')
challenger_f1 = metrics.get('eval_f1_score', 'N/A')
print(f"  Challenger Accuracy: {challenger_accuracy}")
print(f"  Challenger F1 Score: {challenger_f1}")

improvement = None
try:
    champion_version = client.get_model_version_by_alias(model_name, "champion")
    champion_metrics = get_eval_metrics(champion_version)
except Exception:
    champion_metrics = {}  # no champion yet (first deployment)

if 'eval_accuracy' in champion_metrics and isinstance(challenger_accuracy, float):
    champion_accuracy = champion_metrics['eval_accuracy']
    improvement = challenger_accuracy - champion_accuracy
    print(f"  Champion Accuracy: {champion_accuracy}")
    print(f"  Improvement: {improvement:+.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Apply approval logic

# COMMAND ----------

# Automated approval based on criteria
approval_decision = True
rejection_reasons = []

# Check minimum accuracy
if isinstance(challenger_accuracy, (int, float)):
    if challenger_accuracy < APPROVAL_CRITERIA['min_accuracy']:
        approval_decision = False
        rejection_reasons.append(
            f"Accuracy {challenger_accuracy:.4f} < required {APPROVAL_CRITERIA['min_accuracy']:.4f}"
        )

# Check minimum F1 score
if isinstance(challenger_f1, (int, float)):
    if challenger_f1 < APPROVAL_CRITERIA['min_f1_score']:
        approval_decision = False
        rejection_reasons.append(
            f"F1 Score {challenger_f1:.4f} < required {APPROVAL_CRITERIA['min_f1_score']:.4f}"
        )

# Check improvement over champion
if improvement is not None:
    if improvement < APPROVAL_CRITERIA['improvement_over_champion']:
        approval_decision = False
        rejection_reasons.append(
            f"Improvement {improvement:+.4f} < required {APPROVAL_CRITERIA['improvement_over_champion']:+.4f}"
        )

# Print decision
print("="*60)
if approval_decision:
    print("✓ APPROVED FOR DEPLOYMENT")
else:
    print("❌ REJECTED - DOES NOT MEET CRITERIA")
    print("\nRejection Reasons:")
    for reason in rejection_reasons:
        print(f"  - {reason}")
print("="*60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Set approval tag on model version
# MAGIC
# MAGIC Record the approval decision as a tag on the model version.

# COMMAND ----------

# Set approval status tag
approval_status = "approved" if approval_decision else "rejected"

client.set_model_version_tag(
    model_name,
    challenger_version.version,
    "approval_status",
    approval_status
)

# Set additional tags for traceability
client.set_model_version_tag(
    model_name,
    challenger_version.version,
    "evaluated_at",
    pd.Timestamp.now().isoformat()
)

print(f"✓ Set approval_status={approval_status} on model version {challenger_version.version}")

# Fail if rejected
if not approval_decision:
    print("\n⚠️  Model rejected. Stopping deployment.")
    raise Exception(f"Model approval failed. Reasons: {'; '.join(rejection_reasons)}")
else:
    print("\n✓ Proceeding to deployment step (3_model_deployment.py)")
