# from rag_eval import evaluate_model_on_task
# #from download_data import download_and_extract_rgb_dataset
# import os
# #download_and_extract_rgb_dataset()


# BASE_PATH = "data/RGB-master/data"

# TASKS = {
#     "noise": os.path.join(BASE_PATH, "en_refine.json"),
#     "rejection": os.path.join(BASE_PATH, "en.json"),
#     "integration": os.path.join(BASE_PATH, "en_int.json"),
#     "counterfactual": os.path.join(BASE_PATH, "en_fact.json"),
# }

# MODELS = {
#     "LLaMA-8B": "llama3-8b-8192",
#     "LLaMA-70B": "llama3-70b-8192"
# }

# for model_name, model_id in MODELS.items():
#     print(f"\n======== Evaluating {model_name} via Groq ========")
#     for task_name, path in TASKS.items():
#         csv_name = f"{model_name.replace('-', '')}_{task_name}_results.csv"
#         metrics = evaluate_model_on_task(model_id, path, task_name, output_csv=csv_name)
#         print(f"{task_name.title()} Results: {metrics}")

from rag_eval import evaluate_model_on_task
import os

BASE_PATH = "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING"
MODEL_ID = "llama3-70b-8192"
TASK_NAME = "noise"
TASK_PATH = os.path.join(BASE_PATH, "en_refine.json")

noise_ratios = [0.0, 0.2, 0.4, 0.6]

print(f"\n======== Evaluating LLaMA-70B via Groq ========")

for noise_ratio in noise_ratios:
    csv_name = f"LLaMA70B_noise_{int(noise_ratio * 100)}.csv"
    metrics = evaluate_model_on_task(
        model_id=MODEL_ID,
        task_path=TASK_PATH,
        task_type=TASK_NAME,
        output_csv=csv_name,
        noise_ratio=noise_ratio,
        k=10,
        sample_limit=50
    )
    print(f"Noise Ratio {noise_ratio} → Results: {metrics}")
