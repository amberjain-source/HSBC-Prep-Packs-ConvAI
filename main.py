import functions_framework
import json
import logging
import re
import os
import time
from flask import jsonify

# --- IMPORTS FOR GOOGLE GENAI SDK ---
from google import genai
from google.genai.types import GenerateContentConfig, Content, Part

# --- IMPORTS FOR BIGQUERY ---
from google.cloud import bigquery

# --- CONFIGURATION ---
# Removed API Key: Using Application Default Credentials (ADC)
MODEL_NAME = "gemini-2.0-flash" 
PROJECT_ID = "data-science-66d-demos"
DATASET_ID = "hsbc"
LOCATION = "us-central1" # Required for Vertex AI

logging.basicConfig(level=logging.INFO)

# --- CACHING CONFIGURATION ---
_DEFAULT_CACHE_FILE_PATH = os.path.join(os.path.dirname(__file__), "dataset_context_cache.json")
CACHE_FILE_PATH = os.getenv("DATASET_CONTEXT_CACHE_PATH", _DEFAULT_CACHE_FILE_PATH)
FALLBACK_CACHE_FILE_PATH = os.getenv("DATASET_CONTEXT_FALLBACK_CACHE_PATH", "/tmp/dataset_context_cache.json")
CACHE_TTL_SECONDS = int(os.getenv("DATASET_CONTEXT_TTL_SECONDS", "86400"))
SAMPLE_ROWS_PER_TABLE = int(os.getenv("DATASET_CONTEXT_SAMPLE_ROWS", "5"))

# --- SYSTEM INSTRUCTION ---
SYSTEM_INSTRUCTION_TEXT = """
You are a helpful banking assistant.
Your input will be a JSON dataset resulting from a database query.
Your task is to answer the user's question clearly based ONLY on that data.
Rules:
1. Be concise (max 3 sentences).
2. Do not use Markdown formatting (no bold, no italics, no code blocks).
3. Do not mention "database", "query", "SQL" or "schema". Just give the answer.
"""

# --- INITIALIZE CLIENTS USING VERTEX AI (ADC) ---
# Setting vertexai=True enables the use of the Service Account credentials
genai_client = genai.Client(
    vertexai=True, 
    project=PROJECT_ID, 
    location=LOCATION
)
bq_client = bigquery.Client(project=PROJECT_ID)

# --- HELPER FUNCTIONS (Logic Maintained) ---

def parse_schema_fields(schema_fields, prefix=""):
    field_list = []
    for field in schema_fields:
        current_name = f"{prefix}{field.name}"
        mode_label = " [ARRAY/REPEATED]" if field.mode == 'REPEATED' else ""
        if field.field_type == 'RECORD':
            field_list.append(f"{current_name} (STRUCT){mode_label}")
            field_list.extend(parse_schema_fields(field.fields, prefix=f"{current_name}."))
        else:
            field_list.append(f"{current_name} ({field.field_type}){mode_label}")
    return field_list

def _is_cache_fresh(cache_path: str, ttl_seconds: int) -> bool:
    try:
        if not os.path.exists(cache_path): return False
        return (time.time() - os.path.getmtime(cache_path)) <= ttl_seconds
    except Exception: return False

def _read_cached_context(cache_path: str) -> str:
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f).get("context_text", "")
    except Exception: return ""

def _write_cached_context(cache_path: str, context_text: str) -> bool:
    try:
        payload = {"generated_at_epoch": int(time.time()), "context_text": context_text}
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return True
    except Exception as e:
        logging.warning(f"Failed to write cache: {e}")
        return False

def _get_sample_rows_for_table(table, max_rows: int) -> list:
    try:
        rows_iter = bq_client.list_rows(table, max_results=max_rows)
        return [dict(row) for row in rows_iter]
    except Exception as e:
        logging.warning(f"Failed rows: {e}")
        return []

def _build_dataset_context_text() -> str:
    dataset_ref = f"{PROJECT_ID}.{DATASET_ID}"
    tables = list(bq_client.list_tables(dataset_ref))
    full_context_blocks = []
    for table_item in tables:
        table = bq_client.get_table(f"{dataset_ref}.{table_item.table_id}")
        schema_str = ", ".join(parse_schema_fields(table.schema))
        sample_rows = _get_sample_rows_for_table(table, SAMPLE_ROWS_PER_TABLE)
        sample_rows_str = json.dumps(sample_rows, separators=(",", ":"), default=str)
        full_context_blocks.append(f"=== TABLE: `{table_item.table_id}` ===\nSchema: [{schema_str}]\nSampleRows: {sample_rows_str}\n")
    return "\n\n".join(full_context_blocks)

def get_full_dataset_context():
    if _is_cache_fresh(CACHE_FILE_PATH, CACHE_TTL_SECONDS):
        return _read_cached_context(CACHE_FILE_PATH)
    logging.info("Building context (cache miss).")
    context_text = _build_dataset_context_text()
    if context_text: _write_cached_context(CACHE_FILE_PATH, context_text)
    return context_text

def clean_sql(sql_text):
    return sql_text.replace("```sql", "").replace("```", "").strip()

def validate_and_sanitize_sql(sql_text: str) -> tuple[bool, str]:
    if not sql_text: return False, ""
    sql = sql_text.strip().rstrip(";")
    upper_sql = sql.upper()
    if not upper_sql.startswith("SELECT"): return False, ""
    forbidden = ["INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "DROP", "ALTER"]
    if any(re.search(rf"\b{kw}\b", upper_sql) for kw in forbidden): return False, ""
    if not re.search(r"\bLIMIT\s+\d+\b", upper_sql): sql = f"{sql} LIMIT 100"
    return True, sql

def fetch_customer_row(customer_id: str):
    query = f"SELECT customer_id, data FROM `{PROJECT_ID}.{DATASET_ID}.customer_summarized` WHERE customer_id = @customer_id"
    job_config = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("customer_id", "STRING", customer_id)])
    rows = list(bq_client.query(query, job_config=job_config).result())
    if not rows: return None
    customer_payload = dict(rows[0]).get("data") or dict(rows[0])
    insights_data = {k: v for k, v in customer_payload.get("dim_customer", {}).items()}
    
    # Flatten latest arrays
    for key, pref in [("dim_account_snapshot_monthly", "account_"), ("fact_customer_revenue", "revenue_"), ("fact_customer_ics_score", "ics_")]:
        arr = customer_payload.get(key, [])
        if arr: insights_data.update({f"{pref}{k}": v for k, v in arr[-1].items()})
    return insights_data

def try_answer_from_customer_json(customer_row: dict, user_question: str):
    prompt = f"Customer Data: {json.dumps(customer_row, default=str)}\nQuestion: {user_question}\nTask: Answer from JSON or return CANNOT_ANSWER."
    resp = genai_client.models.generate_content(
        model=MODEL_NAME,
        contents=[Content(role="user", parts=[Part(text=prompt)])],
        config=GenerateContentConfig(temperature=0.2, system_instruction=SYSTEM_INSTRUCTION_TEXT)
    )
    ans = resp.text.strip()
    return None if "CANNOT_ANSWER" in ans.upper() else ans

# --- AI INSIGHTS FUNCTION (Maintained) ---

def ai_insights(customer_id):
    try:
        if not customer_id: return []
        customer_row = fetch_customer_row(customer_id)
        if not customer_row: return []

        prompt = f"Generate 5 business insights for: {json.dumps(customer_row, default=str)}"
        resp = genai_client.models.generate_content(
            model=MODEL_NAME,
            contents=[Content(role="user", parts=[Part(text=prompt)])],
            config=GenerateContentConfig(
                temperature=0.2,
                system_instruction="You are a Business Analyst. Generate exactly 5 insights, one per line. No bullets, no bold."
            )
        )
        lines = [ln.strip() for ln in (resp.text or "").splitlines() if len(ln.strip()) > 10]
        insights = [re.sub(r'^\s*([\-\*\u2022]|\d+[\.\)])\s*', '', ln) for ln in lines][:5]
        while len(insights) < 5: insights.append("Review customer profile for further growth and service opportunities.")
        return insights
    except Exception as e:
        logging.error(f"ai_insights failed: {e}")
        return []

# --- WEBHOOK ENTRY POINT ---

@functions_framework.http
def bq_text_webhook(request):
    try:
        req = request.get_json(silent=True) or {}
        user_question = req.get("question") or req.get("knowledge_answer")
        customer_id = req.get("customer_id")
        # ai_insights_required = req.get("ai_insights_required")

        if not user_question:
            if customer_id:
                return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ai_insights(customer_id)}}]}, "sessionInfo": {"parameters": {"lookup_status": "AI_INSIGHTS"}}})
            return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ["I didn't understand the question."]}}]}, "sessionInfo": {"parameters": {"lookup_status": "MISSING_QUESTION"}}})

        if customer_id:
            row = fetch_customer_row(customer_id)
            if row:
                ans = try_answer_from_customer_json(row, user_question)
                if ans:
                    return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": [ans]}}]}, "sessionInfo": {"parameters": {"lookup_status": "CUSTOMER_JSON_HIT", "customer_id": customer_id}}})

        context = get_full_dataset_context()
        sql_prompt = f"Schema:\n{context}\n\nQuestion: {user_question}\nTask: Write SQL. Return ONLY code."
        sql_resp = genai_client.models.generate_content(model=MODEL_NAME, contents=[sql_prompt], config=GenerateContentConfig(temperature=0.1))
        
        valid, sql = validate_and_sanitize_sql(clean_sql(sql_resp.text))
        if not valid or "N/A" in sql:
            return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ["Information not found."]}}]}, "sessionInfo": {"parameters": {"lookup_status": "SQL_NA"}}})

        job_config = bigquery.QueryJobConfig(default_dataset=f"{PROJECT_ID}.{DATASET_ID}")
        data_rows = [dict(row) for row in bq_client.query(sql, job_config=job_config).result()]

        if not data_rows:
            return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ["No matching information found."]}}]}, "sessionInfo": {"parameters": {"lookup_status": "NO_DATA_FOUND"}}})

        summary_resp = genai_client.models.generate_content(
            model=MODEL_NAME,
            contents=[f"Question: {user_question}\nResult: {data_rows}"],
            config=GenerateContentConfig(temperature=0.3, system_instruction=SYSTEM_INSTRUCTION_TEXT)
        )

        return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": [summary_resp.text.strip()]}}]}, "sessionInfo": {"parameters": {"lookup_status": "SUCCESS", "customer_id": customer_id, "generated_sql": sql}}})

    except Exception as e:
        logging.error(f"Error: {e}", exc_info=True)
        return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ["System error."]}}]}}), 500