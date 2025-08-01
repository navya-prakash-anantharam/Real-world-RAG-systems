
from rag_eval import evaluate_model_on_task
import os

BASE_PATH = "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING"
MODEL_ID = "llama3-70b-8192"
TASK_NAME = "rejection"
TASK_PATH = os.path.join(BASE_PATH, "en_int.json")

noise_ratios = None

print(f"\n======== Evaluating {MODEL_ID} on Integration Task with Noise Ratios ========")

for noise_ratio in noise_ratios:
    csv_name = f"LLaMA70B_integration_noise_{int(noise_ratio * 100)}.csv"
    metrics = evaluate_model_on_task(
        model_id=MODEL_ID,
        task_path=TASK_PATH,
        task_type=TASK_NAME,
        output_csv=csv_name,
        noise_ratio=noise_ratio,
        k=10,
        sample_limit=50
    )
    print(f"Results: {metrics}")
