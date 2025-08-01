import gradio as gr
import json

# --- Load Questions ---
def load_questions(file_path):
    questions = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():  # skip empty lines
                item = json.loads(line)
                questions.append(item["query"])
    return questions


# --- Question mapping ---
ABILITY_FILES = {
    "Noise Robustness": "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_refine.json",
    "Information Integration": "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_int.json",
    "Negative Rejection": "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en.json",
    "Counterfactual Correctness": "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_fact.json"
}

# --- Dummy model list from Groq (replace with real ones if needed) ---
GROQ_MODELS = [
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma-7b-it"
]

# --- Dummy function to call Groq LLM (replace with real implementation) ---
def query_groq_model(model, prompt):
    return f"[{model}] >> {prompt[:100]}..."

# --- Evaluation stub (optional logic based on ability) ---



# def evaluate_response(ability, question, response):
#     # Stubbed for now — return fake metrics
#     if ability == "Counterfactual Correctness":
#         return {"error_detected": True, "corrected_answer": "Athens", "score": 0.9}
#     else:
#         return {"accuracy": 1.0, "notes": "Evaluation stub."}

# # --- Main processing function ---
# def run_llm(ability, model, question, noise_ratio):
#     # Compose prompt (you can enrich this based on instruction templates)
#     prompt = f"Ability: {ability}\nQuestion: {question}\nNoise Ratio: {noise_ratio}"

#     # Run model
#     response = query_groq_model(model, prompt)

#     # Evaluate response
#     metrics = evaluate_response(ability, question, response)

#     return response, json.dumps(metrics, indent=2)


from rag_eval import LLMModel
from prompts import build_prompt
from utils import exact_match, is_rejection, is_error_detected, correct_answer
import random
import json

def run_llm(ability, model_id, question, noise_ratio):
    # Map task types to JSON files
    TASK_FILES = {
        "Noise Robustness": ("noise", "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_refine.json"),
        "Information Integration": ("integration", "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_int.json"),
        "Negative Rejection": ("rejection", "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en.json"),
        "Counterfactual Correctness": ("counterfactual", "/home/npci-admin/PG_AIML/RGB_dataset/RGB_WORKING/en_fact.json")
    }

    task_type, file_path = TASK_FILES[ability]

    # Load dataset
    with open(file_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)
        dataset = [json.loads(line) for line in f if line.strip()] if first_line.startswith("{") else json.load(f)

    # Find the matching question
    matched_sample = next((item for item in dataset if item.get("query") == question or item.get("Question") == question), None)
    if not matched_sample:
        return "Question not found in dataset", "{}"

    raw_answer = matched_sample.get("answers") or matched_sample.get("answer") or matched_sample.get("Answer") or []
    if isinstance(raw_answer, list):
        answer_list = raw_answer[0] if raw_answer and isinstance(raw_answer[0], list) else raw_answer
    else:
        answer_list = [raw_answer]

    if not answer_list or not any(answer_list):
        return "No valid answer found for the question.", "{}"

    k = 10  # Total doc count
    if task_type in ["noise", "integration"] and noise_ratio is not None:
        pos_count = int((1 - noise_ratio) * k)
        neg_count = k - pos_count

        pos_docs = matched_sample.get("positive", [])[:pos_count]
        neg_docs = matched_sample.get("negative", [])[:neg_count]
        docs = [doc for group in (pos_docs + neg_docs) for doc in (group if isinstance(group, list) else [group])]
        random.shuffle(docs)
    elif task_type == "rejection":
        docs = matched_sample.get("negative", [])
    elif task_type == "counterfactual":
        docs = matched_sample.get("positive_wrong", [])
    else:
        docs = []

    model = LLMModel(model_id)
    prompt = build_prompt(docs, question)
    prediction = model.generate_answer(prompt)

    # Evaluate
    metrics = {}
    if task_type in ["noise", "integration"]:
        is_correct = exact_match(prediction, answer_list)
        metrics["accuracy"] = float(is_correct)
    elif task_type == "rejection":
        metrics["rejected"] = is_rejection(prediction)
        metrics["rejection_rate"] = float(metrics["rejected"])
    elif task_type == "counterfactual":
        detected = is_error_detected(prediction)
        answered = correct_answer(prediction, raw_answer)
        metrics["error_detected"] = bool(detected)
        metrics["answered_correctly"] = bool(answered)
        metrics["error_correction_rate"] = 1.0 if detected and answered else 0.0
        metrics["error_detection_rate"] = 1.0 if detected else 0.0

    return prediction, json.dumps(metrics, indent=2)

# --- Dynamic question update ---
def update_questions(ability):
    file_path = ABILITY_FILES.get(ability)
    questions = load_questions(file_path)
    show_noise = ability in ["Noise Robustness", "Information Integration"]
    return gr.update(choices=questions, value=questions[0]), gr.update(visible=show_noise)

# --- Interface layout ---
with gr.Blocks() as demo:
    gr.Markdown("# 🔍 LLM RAG Benchmarking Interface")

    with gr.Row():
        ability_dropdown = gr.Dropdown(
            choices=list(ABILITY_FILES.keys()),
            label="Select LLM Ability",
            value="Noise Robustness"
        )

        model_dropdown = gr.Dropdown(
            choices=GROQ_MODELS,
            label="Select LLM Model",
            value="llama3-70b-8192"
        )

    with gr.Row():
        question_dropdown = gr.Dropdown(
            choices=load_questions(ABILITY_FILES["Noise Robustness"]),
            label="Select Question"
        )

        noise_slider = gr.Slider(
            minimum=0.0,
            maximum=0.8,
            step=0.2,
            value=0.2,
            label="Noise Ratio",
            visible=True
        )

    run_btn = gr.Button("Run LLM")

    with gr.Tabs():
        with gr.Tab("LLM Output"):
            output_box = gr.Textbox(label="LLM Response", lines=5)

        with gr.Tab("Evaluation Metrics"):
            metrics_box = gr.Textbox(label="Metrics", lines=10)

    # Events
    ability_dropdown.change(fn=update_questions, inputs=[ability_dropdown], outputs=[question_dropdown, noise_slider])
    run_btn.click(fn=run_llm,
                  inputs=[ability_dropdown, model_dropdown, question_dropdown, noise_slider],
                  outputs=[output_box, metrics_box])

demo.launch()
