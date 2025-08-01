import json
import csv
import random
from tqdm import tqdm
from prompts import build_prompt
from utils import exact_match, is_rejection, is_error_detected, correct_answer
from model_wrapper import LLMModel

def evaluate_model_on_task(model_id, task_path, task_type, output_csv=None, noise_ratio=None, k=10, sample_limit=50):
    model = LLMModel(model_id)

    with open(task_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)
        if first_line.strip().startswith("{"):
            dataset = [json.loads(line) for line in f if line.strip()]
        else:
            dataset = json.load(f)

    dataset = dataset[:sample_limit]  # Limit to first 50 samples

    correct = total = rejection = error_detected = correctness =0
    results = []

    print(f" Loaded samples from {task_path}")

    for sample in tqdm(dataset, desc=f"Evaluating {task_type}"):
        question = sample.get("query") or sample.get("Question")

        if task_type in ["noise", "integration"]  and noise_ratio is not None:
            pos_count = int((1 - noise_ratio) * k)
            neg_count = k - pos_count

            pos_docs = sample.get("positive", [])[:pos_count]
            neg_docs = sample.get("negative", [])[:neg_count]
            # docs = pos_docs + neg_docs
            docs = [doc for group in (pos_docs + neg_docs) for doc in (group if isinstance(group, list) else [group])]
            random.shuffle(docs)
        elif task_type == "rejection":
            docs = sample.get("negative")  #loading only negative docs  
        elif task_type == "counterfactual":
            docs = sample.get("positive_wrong")
        else:
            print("no docs")

        raw_answer = (
            sample.get("answers") or
            sample.get("answer") or
            sample.get("Answer") or []
        )

        if isinstance(raw_answer, list):
            if len(raw_answer) > 0 and isinstance(raw_answer[0], list):
                answer_list = raw_answer[0]
            else:
                answer_list = raw_answer
        else:
            answer_list = [raw_answer]

        if not question or not answer_list or not any(answer_list):
            continue

        prompt = build_prompt(docs, question)
        pred = model.generate_answer(prompt)

        row = {
            "question": question,
            "prediction": pred,
            "ground_truth": answer_list
        }

        if task_type == "noise":
            row["noise_ratio"] = noise_ratio
            row["correct"] = exact_match(pred, answer_list)
            correct += int(row["correct"])
        elif task_type == "integration":
            row["correct"] = exact_match(pred, answer_list)
            correct += int(row["correct"])
        elif task_type == "rejection":
            row["rejected"] = is_rejection(pred)
            rejection += int(row["rejected"])
        # elif task_type == "counterfactual":
        #     row["error_detected"] = is_error_detected(pred)
        #     error_detected += int(row["error_detected"])
        #     answered = correct_answer(pred, raw_answer)
        #     row["answered_correctly"] =answered
        #     correctness += int(row["answered_correctly"])
        elif task_type == "counterfactual":
            row["error_detected"] = is_error_detected(pred)
            detected = row["error_detected"]
            
            answered = correct_answer(pred, raw_answer)
            row["answered_correctly"] = answered

            error_detected += int(detected)
            # Only count as corrected if error was detected AND the correct answer was given
            if detected and answered:
                correctness += 1

        total += 1
        results.append(row)

    if output_csv and results:
        with open(output_csv, "w", newline='', encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f" Results saved to {output_csv}")
    else:
        print(f" No results to save for {task_type}")

    return {
        "accuracy": correct / total if correct else None,
        "rejection_rate": rejection / total if rejection else None,
        "error_detection_rate": error_detected / total if error_detected else None,
        "error_correction_rate": correctness /error_detected if error_detected else None,
        "total": total
    }
