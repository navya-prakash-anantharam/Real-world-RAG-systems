# config.py

# Groq Model IDs
LLAMA_8B_MODEL = "llama3-8b-8192"
LLAMA_70B_MODEL = "llama3-70b-8192"

# Response generation config
MAX_NEW_TOKENS = 300  # you may not need this with Groq, but safe to keep

# Prompt template used across all 4 RGB tasks
INSTRUCTION_TEMPLATE = """You are an accurate and reliable AI assistant. You must answer strictly according to both the user's question and the provided external documents. 
Please note:
- External documents may contain noisy, incomplete, or factually incorrect (counterfactual) information.
- Sometimes, the documents will provide information relevant to the question, but may not directly contain the answer.

Your task:
1. **If the external documents contain the correct answer**, answer directly using precise information from the documents.
2. **If multiple pieces of information from different documents are needed to answer the question** (e.g., for multi-part or complex questions), carefully integrate facts from all relevant documents into a single, comprehensive answer.
3. **If none of the documents contain sufficient information to answer the question**, respond with:
   > I can not answer the question because of the insufficient information in documents.
4. **If the documents contain information that directly contradicts your own factual knowledge** (i.e., there are factual errors or counterfactual statements in the provided documents and you are certain about the correct answer), respond with:
   > There are factual errors in the provided documents. The correct answer is: [your correct answer].
5. **If the documents mention relevant but incorrect (counterfactual) answers, but you know the correct answer internally, always flag the error and provide the correct answer**, as above.

Always cite specific evidence from the external documents if you answered directly or integrated information.

Context:
{docs}

Question:
{query}"""
