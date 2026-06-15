import time
import logging
from groq import Groq
from src.generation.prompt_templates import format_baseline_prompt, format_enhanced_prompt
from config import cfg

logger = logging.getLogger(__name__)

_client = None

def get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=cfg.groq_api_key)
    return _client

def generate(prompt: str, model: str = None) -> str:
    client = get_client()
    response = client.chat.completions.create(
        model=model or cfg.llm_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )
    time.sleep(1.5)  # stay within 30 RPM free tier limit
    return response.choices[0].message.content.strip()

def generate_baseline(query: str, chunks: list) -> dict:
    # Use smaller model for baseline — saves 70B tokens for enhanced pipeline
    prompt = format_baseline_prompt(query, chunks)
    answer = generate(prompt)
    return {"query": query, "answer": answer, "chunks_used": chunks, "pipeline": "baseline"}

def generate_enhanced(query: str, chunks: list) -> dict:
    prompt = format_enhanced_prompt(query, chunks)
    answer = generate(prompt, model=cfg.baseline_model)
    return {"query": query, "answer": answer, "chunks_used": chunks, "pipeline": "enhanced"}
