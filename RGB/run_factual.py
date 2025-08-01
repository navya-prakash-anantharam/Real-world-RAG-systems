
from rag_eval import evaluate_model_on_task
import os

BASE_PATH = "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING"
MODEL_ID = "llama3-70b-8192"
TASK_NAME = "counterfactual"
TASK_PATH = os.path.join(BASE_PATH, "en_fact.json")

noise_ratios = None
print(f"\n======== Evaluating {MODEL_ID} on Integration Task with Noise Ratios ========")

csv_name = f"LLaMA70B_factual.csv"
metrics = evaluate_model_on_task(
    model_id=MODEL_ID,
    task_path=TASK_PATH,
    task_type=TASK_NAME,
    output_csv=csv_name,
    noise_ratio=noise_ratios,
    k=10,
    sample_limit=15
)
print(f"Error correction rate → Results: {metrics}")