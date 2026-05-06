import tiktoken
from openai import OpenAI
from src.core.config import Config
from src.core.time_utils import TimeUtils

class LLMClient:
    def __init__(self):
        self.client = OpenAI(
            base_url=Config.OLLAMA_BASE_URL,
            api_key=Config.OLLAMA_API_KEY,
        )
        self.model = Config.LLM_MODEL
        # tiktoken doesn't have an exact mapping for llama3.2, cl100k_base is a good proxy for most models
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model)
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _truncate_context(self, context: str, query: str, prompt_template: str) -> str:
        max_tokens = Config.MAX_CONTEXT_TOKENS
        query_tokens = len(self.tokenizer.encode(query))
        template_tokens = len(self.tokenizer.encode(prompt_template.format(context="", query="")))
        
        allowed_context_tokens = max_tokens - query_tokens - template_tokens - 200 # reserve for output
        
        context_tokens = self.tokenizer.encode(context)
        if len(context_tokens) > allowed_context_tokens:
            truncated_tokens = context_tokens[:allowed_context_tokens]
            return self.tokenizer.decode(truncated_tokens)
        return context

    @TimeUtils.time_it
    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "No relevant context found."

        prompt_template = """
You are a precise QA system.

Rules:
- Answer ONLY using the provided context
- Do NOT add extra information
- If answer not found, say: "I do not have enough information"

Context:
{context}

Question:
{query}

Answer:
"""
        
        truncated_context = self._truncate_context(context, query, prompt_template)
        prompt = prompt_template.format(context=truncated_context, query=query)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            stream=False # Keep it false for easy evaluation, can be True for UI
        )

        return response.choices[0].message.content.strip()
