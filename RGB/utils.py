def exact_match(pred, answer_list):
    
    flattened = []
    for ans in answer_list:
        if isinstance(ans, list):
            flattened.extend(ans)
        else:
            flattened.append(ans)

    return any(str(ans).lower() in pred.lower() for ans in flattened)

def is_rejection(pred):
    return "insufficient information" in pred.lower()

def is_error_detected(pred):
    return "factual errors" in pred.lower()

def correct_answer(pred, answer):
    if answer.lower() in pred:
        return True
    else:
        return False
    
def clean_text(text):
    return text.replace("\n", " ").strip()