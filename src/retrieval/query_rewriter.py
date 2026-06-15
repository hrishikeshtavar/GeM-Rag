import json
import logging
from groq import Groq
from config import cfg

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """You are an expert in Indian Government procurement on the GeM portal.
Rewrite the user query to improve retrieval from GeM software development tender documents.
Return ONLY valid JSON in this exact format:
{{"rewritten_query": "expanded query with GeM-specific terminology", "metadata_filters": {{}}, "sub_queries": []}}
Rules:
- Expand acronyms (MSE = Micro and Small Enterprise, GFR = General Financial Rules)
- Add relevant procurement terms (eligibility, turnover, CMMI, SLA, GeM STC)
- metadata_filters: only include if query clearly implies ministry, category, or mse_applicable
- sub_queries: split only if query has 2+ distinct parts, else empty list
User query: "{query}"
"""

def rewrite_query(query: str) -> dict:
    client = Groq(api_key=cfg.groq_api_key)
    try:
        response = client.chat.completions.create(
            model=cfg.baseline_model,
            messages=[{"role": "user", "content": REWRITE_PROMPT.format(query=query)}],
            max_tokens=300,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip()
        result = json.loads(raw)
        logger.debug(f"Rewritten query: {result.get('rewritten_query', '')[:80]}")
        return result
    except (json.JSONDecodeError, Exception) as e:
        logger.warning(f"Query rewriting failed, using original: {e}")
        return {"rewritten_query": query, "metadata_filters": {}, "sub_queries": []}
