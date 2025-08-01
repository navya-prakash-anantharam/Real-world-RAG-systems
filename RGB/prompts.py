from config import INSTRUCTION_TEMPLATE

def build_prompt(documents, question):
    doc_text = "\n".join(documents)
    return INSTRUCTION_TEMPLATE.format(docs=doc_text, query=question)