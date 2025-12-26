import functions_framework
import json
import logging
import re
import os
import time
import google.auth
from flask import jsonify

# --- GOOGLE CLOUD SDKS ---
from google import genai
from google.genai.types import GenerateContentConfig, Content, Part
from google.cloud import bigquery

# --- CONFIGURATION ---
MODEL_NAME = "gemini-2.5-flash" 
PROJECT_ID = "data-science-66d-demos"
DATASET_ID = "hsbc"
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

logging.basicConfig(level=logging.INFO)


# --- AUTHENTICATION ---
# Specify the path to your service account key file
# SERVICE_ACCOUNT_FILE = "service-account-key.json"

# if os.path.exists(SERVICE_ACCOUNT_FILE):
#     # This tells the Google SDK to use your local JSON file
#     os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = SERVICE_ACCOUNT_FILE
#     logging.info(f"Using local credentials from {SERVICE_ACCOUNT_FILE}")

# # Now this call will automatically pick up the file path set above
# credentials, project = google.auth.default()

# --- AUTHENTICATION ---
# Using default credentials for Service Account compatibility
credentials, _ = google.auth.default()

# --- INITIALIZE CLIENTS ---
genai_client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
    credentials=credentials
)

bq_client = bigquery.Client(
    project=PROJECT_ID, 
    credentials=credentials
)

# --- CACHING CONFIGURATION ---
CACHE_FILE_PATH = os.getenv("DATASET_CONTEXT_CACHE_PATH", "/tmp/dataset_context_cache.json")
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

# --- HELPER FUNCTIONS ---

def parse_schema_fields(schema_fields, prefix=""):
    field_list = []
    for field in schema_fields:
        current_name = f"{prefix}{field.name}"
        mode_label = " [ARRAY]" if field.mode == 'REPEATED' else ""
        if field.field_type == 'RECORD':
            field_list.append(f"{current_name} (STRUCT){mode_label}")
            field_list.extend(parse_schema_fields(field.fields, prefix=f"{current_name}."))
        else:
            field_list.append(f"{current_name} ({field.field_type}){mode_label}")
    return field_list

def _is_cache_fresh(cache_path: str) -> bool:
    if not os.path.exists(cache_path): return False
    return (time.time() - os.path.getmtime(cache_path)) <= CACHE_TTL_SECONDS

def get_full_dataset_context():
    if _is_cache_fresh(CACHE_FILE_PATH):
        try:
            with open(CACHE_FILE_PATH, "r") as f:
                return json.load(f).get("context_text", "")
        except Exception: pass

    logging.info("Building dataset context (cache miss or stale).")
    dataset_ref = f"{PROJECT_ID}.{DATASET_ID}"
    tables = list(bq_client.list_tables(dataset_ref))
    full_context_blocks = []
    
    for table_item in tables:
        table = bq_client.get_table(table_item.reference)
        schema_str = ", ".join(parse_schema_fields(table.schema))
        
        # Handle Views: BigQuery cannot 'list_rows' on a View.
        sample_rows_str = "[]"
        if table.table_type == "TABLE":
            try:
                rows_iter = bq_client.list_rows(table, max_results=SAMPLE_ROWS_PER_TABLE)
                sample_rows = [dict(row) for row in rows_iter]
                sample_rows_str = json.dumps(sample_rows, default=str)
            except Exception as e:
                logging.warning(f"Could not fetch rows for {table.table_id}: {e}")
        else:
            logging.info(f"Skipping row sampling for {table.table_id} (Type: {table.table_type})")

        full_context_blocks.append(f"TABLE: `{table.table_id}`\nType: {table.table_type}\nSchema: {schema_str}\nSamples: {sample_rows_str}")
    
    context_text = "\n\n".join(full_context_blocks)
    
    try:
        with open(CACHE_FILE_PATH, "w") as f:
            json.dump({"context_text": context_text}, f)
    except Exception as e:
        logging.warning(f"Cache write failed: {e}")
        
    return context_text

def validate_and_sanitize_sql(sql_text: str) -> tuple[bool, str]:
    sql = sql_text.replace("```sql", "").replace("```", "").strip().rstrip(";")
    upper_sql = sql.upper()
    if not upper_sql.startswith("SELECT") or ";" in sql: return False, ""
    forbidden = ["INSERT", "UPDATE", "DELETE", "MERGE", "CREATE", "DROP", "ALTER"]
    if any(re.search(rf"\b{kw}\b", upper_sql) for kw in forbidden): return False, ""
    if "LIMIT" not in upper_sql: sql = f"{sql} LIMIT 100"
    return True, sql

def fetch_customer_row(customer_id: str):
    query = f"SELECT data FROM `{PROJECT_ID}.{DATASET_ID}.customer_summarized` WHERE customer_id = @customer_id"
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("customer_id", "STRING", customer_id)]
    )
    try:
        results = list(bq_client.query(query, job_config=job_config).result())
        if not results: return None
        return results[0].get("data")
    except Exception as e:
        logging.error(f"BQ Customer Fetch Error: {e}")
        return None

def try_answer_from_customer_json(customer_row: dict, user_question: str):
    prompt = f"Customer Data: {json.dumps(customer_row, default=str)}\nQuestion: {user_question}\nTask: Answer using only this JSON. If not possible, respond: CANNOT_ANSWER"
    resp = genai_client.models.generate_content(
        model=MODEL_NAME,
        contents=[Content(role="user", parts=[Part(text=prompt)])],
        config=GenerateContentConfig(temperature=0.1, system_instruction=SYSTEM_INSTRUCTION_TEXT)
    )
    return None if "CANNOT_ANSWER" in resp.text.upper() else resp.text.strip()

# --- WEBHOOK HANDLER ---
@functions_framework.http
def bq_text_webhook(request):
    try:
        # --- IDENTITY DEBUG LOGGING ---
        # This will tell you exactly who the code is "acting as"
        active_email = "Unknown"
        if hasattr(credentials, 'service_account_email'):
            active_email = credentials.service_account_email
        elif hasattr(credentials, 'signer_email'):
            active_email = credentials.signer_email
            
        logging.info(f"--- DEBUG: Request received ---")
        logging.info(f"Active Identity: {active_email}")
        logging.info(f"BigQuery Project: {bq_client.project}")
        
        req = request.get_json(silent=True) or {}
        user_question = req.get("question") or req.get("knowledge_answer")
        customer_id = req.get("customer_id")
        
        # 1. Personalised Path (Attempt first if ID exists)
        if customer_id and user_question:
            logging.info(f"Attempting Personalised Path for Customer: {customer_id}")
            customer_data = fetch_customer_row(customer_id)
            if customer_data:
                answer = try_answer_from_customer_json(customer_data, user_question)
                if answer:
                    return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": [answer]}}]}})

        # 2. General SQL Path (Global/Complex Questions)
        if user_question:
            logging.info(f"Falling back to SQL path for question: {user_question}")
            # This is often where the 403 occurs (listing tables)
            context = get_full_dataset_context()
            
            sql_prompt = f"Context: {context}\nQuestion: {user_question}\nTask: Write GoogleSQL. Return ONLY SQL or 'N/A'."
            sql_resp = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=[Content(role="user", parts=[Part(text=sql_prompt)])],
                config=GenerateContentConfig(temperature=0.0)
            )
            
            valid, sanitized = validate_and_sanitize_sql(sql_resp.text)
            if valid and "N/A" not in sql_resp.text:
                logging.info(f"Executing SQL: {sanitized}")
                job_config = bigquery.QueryJobConfig(default_dataset=f"{PROJECT_ID}.{DATASET_ID}")
                
                # The .result() call will trigger the 'bigquery.jobs.create' permission check
                rows = [dict(row) for row in bq_client.query(sanitized, job_config=job_config).result()]
                
                if rows:
                    summary = genai_client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[Content(role="user", parts=[Part(text=f"Question: {user_question}\nData: {rows}")])],
                        config=GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION_TEXT)
                    )
                    return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": [summary.text.strip()]}}]}})

        return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": ["I'm sorry, I couldn't find that information."]}}]}})

    except Exception as e:
        # This will now capture the identity in the error log for easier troubleshooting
        logging.error(f"Global Error for identity {active_email}: {e}", exc_info=True)
        return jsonify({"fulfillmentResponse": {"messages": [{"text": {"text": [f"Error: {str(e)}"]}}]}}), 500