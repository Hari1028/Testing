import logging
import os
import glob

# Configure logging before any other imports
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import autogen
import sqlalchemy
import pandas as pd
import json
from datetime import datetime, timezone # Added timezone
import tiktoken
from typing import Optional, List, Dict, Any

# Import all our custom modules
import config
import tools
import prompts
import agents

# --- 1. CONFIGURATION & SETUP ---
FILE_PATH = "sample_input/mixed_data.xlsx" # Can be .csv or .xlsx
# NOTE: Set TABLE_NAME to None to test inference per sheet
TABLE_NAME = None # Set this to test table inference per sheet
# TABLE_NAME = "customer_orders" # Set this to test the user-provided path
DB_URL = "sqlite:///database/sample_data.db"
SCHEMA_HISTORY_DIR = "schema_history"
NUM_HISTORICAL_SCHEMAS_TO_LOAD = 3

# --- Token counting function ---
def count_tokens(string: str, model: str) -> int:
    """Returns the number of tokens in a text string."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        logging.warning("Model not found in tiktoken. Using 'cl100k_base' encoding.")
        encoding = tiktoken.get_encoding("cl100k_base")
    num_tokens = len(encoding.encode(string))
    return num_tokens

# --- Load file function (REMOVED - Loading happens inside the loop now) ---
# def load_file(file_path: str) -> pd.DataFrame: ...

# --- Functions for schema history ---
def save_schema_to_history(table_name: str, file_schema: Dict[str, Any]):
    """Saves the extracted file schema to the history directory."""
    try:
        # Ensure table_name is valid for filename
        safe_table_name = "".join(c if c.isalnum() else "_" for c in table_name)
        os.makedirs(SCHEMA_HISTORY_DIR, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%dT%H%M%SZ')
        filename = f"{safe_table_name}_schema_{timestamp}.json"
        filepath = os.path.join(SCHEMA_HISTORY_DIR, filename)
        schema_to_save = {"columns": file_schema.get("columns", {})}
        with open(filepath, 'w') as f:
            json.dump(schema_to_save, f, indent=2)
        logging.info(f"Saved current schema to history: {filepath}")
    except Exception as e:
        logging.error(f"Error saving schema to history for table '{table_name}': {e}")

def load_historical_schemas(table_name: str, num_history: int) -> List[Dict[str, Any]]:
    """Loads the most recent historical schemas for a given table."""
    historical_schemas = []
    try:
        # Ensure table_name is valid for searching
        safe_table_name = "".join(c if c.isalnum() else "_" for c in table_name)
        search_pattern = os.path.join(SCHEMA_HISTORY_DIR, f"{safe_table_name}_schema_*.json")
        history_files = sorted(glob.glob(search_pattern), reverse=True)
        files_to_load = history_files[:num_history]
        logging.info(f"Found {len(history_files)} historical schemas for '{table_name}'. Loading the latest {len(files_to_load)}.")
        for file in files_to_load:
            try:
                with open(file, 'r') as f:
                    schema_data = json.load(f)
                    historical_schemas.append(schema_data)
            except Exception as e:
                logging.warning(f"Error loading historical schema file '{file}': {e}")
    except Exception as e:
        logging.error(f"Error searching for historical schemas for table '{table_name}': {e}")
    return historical_schemas

# --- [NEW] Validation function for a SINGLE DataFrame (Sheet) ---
def run_validation_for_sheet(
    df: pd.DataFrame,
    file_path: str, # Original file path for context
    sheet_name: Optional[str],
    db_url: str,
    user_provided_table_name: Optional[str], # Name user gave (if any)
    orchestrator_proxy: autogen.UserProxyAgent,
    llm_insight_agent: autogen.ConversableAgent,
    model_name: str
) -> Dict[str, Any]:
    """
    Runs the validation process for a single DataFrame (representing a sheet).
    Handles table inference if needed. Returns the validation JSON report.
    Accumulates token counts within this function's scope.
    """
    sheet_report = {}
    total_input_tokens_sheet = 0
    total_output_tokens_sheet = 0
    target_table_name = user_provided_table_name # Start with user input
    final_report_json_obj = None # To track if final JSON is valid for saving history

    try:
        # Determine display name for logging
        sheet_display_name = sheet_name if sheet_name is not None else "CSV Data"
        logging.info(f"--- 📄 Starting Validation for Sheet: '{sheet_display_name}' ---")

        # --- Step 1 (Sheet): Extract Schema from DF ---
        file_schema = tools.extract_schema_from_df(df, file_path, sheet_name)
        if "error" in file_schema or not file_schema.get("columns"):
             raise ValueError(f"Schema extraction failed or returned empty for sheet '{sheet_display_name}': {file_schema.get('error', 'No columns found')}")

        # --- Step 2 (Sheet): Determine Table Name ---
        # *** CORRECTED CHECK FOR None ***
        if target_table_name is not None:
        # *** END CORRECTION ***
            logging.info(f"Using user-provided table name: '{target_table_name}' for sheet '{sheet_display_name}'")
        else:
            logging.warning(f"No table name provided by user. Inferring table for sheet '{sheet_display_name}'...")
            engine = sqlalchemy.create_engine(db_url)
            all_schemas = tools.get_all_table_schemas(engine)
            if not all_schemas:
                raise ValueError("No tables found in database to infer from.")

            inference_prompt = prompts.get_table_inference_prompt(file_schema, all_schemas)
            try:
                input_tokens_inf = count_tokens(inference_prompt, model=model_name)
                total_input_tokens_sheet += input_tokens_inf
                logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL_INF] Input Tokens: {input_tokens_inf}")
            except Exception as e: logging.warning(f"Error counting input tokens: {e}")

            chat_result_inf = orchestrator_proxy.initiate_chat(recipient=llm_insight_agent, message=inference_prompt, max_turns=1, silent=True)
            response_content_inf = chat_result_inf.chat_history[-1]['content']

            try:
                output_tokens_inf = count_tokens(response_content_inf, model=model_name)
                total_output_tokens_sheet += output_tokens_inf
                logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL_INF] Output Tokens: {output_tokens_inf}")
            except Exception as e: logging.warning(f"Error counting output tokens: {e}")

            inferred_table_name_sheet = response_content_inf.strip().strip('"`')
            logging.info(f"LLM inferred table name '{inferred_table_name_sheet}' for sheet '{sheet_display_name}'")
            target_table_name = inferred_table_name_sheet # Use the inferred name

            if not target_table_name or target_table_name.isspace() or len(target_table_name) > 50:
                 raise ValueError(f"LLM returned an invalid inferred table name: '{target_table_name}'")

        # --- Step 3 (Sheet): LLM Schema Analysis (vs DB Table) ---
        logging.info(f"--- [Sheet '{sheet_display_name}'] Step 2: LLM Schema Analysis vs Table '{target_table_name}' ---")
        engine = sqlalchemy.create_engine(db_url) # Recreate engine within scope if needed
        db_schema = tools.get_db_schema(engine, target_table_name)
        if db_schema is None:
            raise ValueError(f"Database table '{target_table_name}' (inferred or provided) does not exist.")

        raw_comparison = tools.compare_schemas(file_schema, db_schema)
        schema_prompt = prompts.get_schema_analysis_prompt(db_schema=db_schema, file_schema=file_schema, raw_comparison=raw_comparison)

        try:
            input_tokens_1 = count_tokens(schema_prompt, model=model_name)
            total_input_tokens_sheet += input_tokens_1
            logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL 1] Input Tokens: {input_tokens_1}")
        except Exception as e: logging.warning(f"Error counting input tokens: {e}")
        chat_result_1 = orchestrator_proxy.initiate_chat(recipient=llm_insight_agent, message=schema_prompt, max_turns=1, silent=True)
        response_content_1 = chat_result_1.chat_history[-1]['content']
        try:
            output_tokens_1 = count_tokens(response_content_1, model=model_name)
            total_output_tokens_sheet += output_tokens_1
            logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL 1] Output Tokens: {output_tokens_1}")
        except Exception as e: logging.warning(f"Error counting output tokens: {e}")

        schema_analysis_json = json.loads(response_content_1)
        logging.info(f"LLM Schema Analysis for sheet '{sheet_display_name}': Complete")

        # --- Step 4 (Sheet): Deep Validation ---
        logging.info(f"--- [Sheet '{sheet_display_name}'] Step 3: Deep Validation with LLM Mappings ---")
        naming_mismatches = schema_analysis_json.get("naming_mismatches", {})
        mapped_df = df.rename(columns=naming_mismatches)
        type_violations = tools.validate_data_types(mapped_df, db_schema)
        dq_violations = tools.run_data_quality_checks(mapped_df, db_schema)
        logging.info(f"Deep validation for sheet '{sheet_display_name}': Complete")

        # --- Step 5 (Sheet): LLM Final Report Generation ---
        logging.info(f"--- [Sheet '{sheet_display_name}'] Step 4: LLM Final Report Generation ---")
        historical_schemas = load_historical_schemas(target_table_name, NUM_HISTORICAL_SCHEMAS_TO_LOAD)

        file_metadata = {
            "file_name": file_path,
            "sheet_name": sheet_name,
            "total_rows": file_schema.get("total_rows"),
            # validated_at added by prompt helper
        }

        final_prompt = prompts.get_final_report_prompt(
            file_metadata=file_metadata,
            schema_analysis=schema_analysis_json,
            type_mismatches=type_violations,
            dq_violations=dq_violations,
            current_file_schema=file_schema,
            historical_schemas=historical_schemas
        )

        try:
            input_tokens_2 = count_tokens(final_prompt, model=model_name)
            total_input_tokens_sheet += input_tokens_2
            logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL 2] Input Tokens: {input_tokens_2}")
        except Exception as e: logging.warning(f"Error counting input tokens: {e}")
        chat_result_2 = orchestrator_proxy.initiate_chat(recipient=llm_insight_agent, message=final_prompt, max_tokens=2048, max_turns=1, silent=True)
        final_report_raw = chat_result_2.chat_history[-1]['content']
        try:
            output_tokens_2 = count_tokens(final_report_raw, model=model_name)
            total_output_tokens_sheet += output_tokens_2
            logging.info(f"[Sheet '{sheet_display_name}' - AI_CALL 2] Output Tokens: {output_tokens_2}")
        except Exception as e: logging.warning(f"Error counting output tokens: {e}")

        sheet_report = json.loads(final_report_raw)
        final_report_json_obj = sheet_report # Mark as success

        if final_report_json_obj and target_table_name: # Ensure table name is valid
            save_schema_to_history(target_table_name, file_schema)

        logging.info(f"--- ✅ Sheet '{sheet_display_name}' Validation Complete ---")

    except Exception as e:
        logging.error(f"--- ❌ ERROR during validation for Sheet '{sheet_display_name}': {e} ---", exc_info=True)
        sheet_report = {
            "file_name": file_path,
            "sheet_name": sheet_name,
            "validated_at": datetime.now(timezone.utc).isoformat(),
            "validation_summary": { "status": "Error", "details": str(e) },
            "error": str(e)
        }
    finally:
        logging.info(f"--- Sheet '{sheet_display_name}' Token Usage ---")
        logging.info(f"  Input Tokens: {total_input_tokens_sheet}")
        logging.info(f"  Output Tokens: {total_output_tokens_sheet}")
        logging.info(f"  Total: {total_input_tokens_sheet + total_output_tokens_sheet}")

    return sheet_report


# --- Main Orchestration Function for Multi-Sheet/CSV ---
def run_multi_sheet_validation(file_path: str, db_url: str, user_provided_table_name: Optional[str] = None):
    """
    Handles CSV or multi-sheet Excel validation by iterating through sheets.
    """
    logging.info(f"--- 🚀 STARTING VALIDATION FOR FILE: {file_path} ---")
    # *** CORRECTED CHECK FOR None ***
    if user_provided_table_name is not None:
    # *** END CORRECTION ***
        logging.info(f"User provided target table: '{user_provided_table_name}' (will be used for all sheets)")
    else:
        logging.info("User did not provide target table. Will infer table per sheet.")

    all_sheet_reports: Dict[str, Dict] = {}
    # Token summary will rely on per-sheet logs

    # Initialize agents once
    model_name = config.AZURE_OPENAI_DEPLOYMENT or "gpt-4"
    if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_KEY:
         logging.error("Azure OpenAI credentials not found in config/env. Aborting.")
         return
    orchestrator_proxy = autogen.UserProxyAgent(
        name="Orchestrator", system_message="Orchestrator", code_execution_config=False, human_input_mode="NEVER", llm_config=False
    )
    llm_insight_agent = agents.create_llm_insight_agent()

    try:
        sheet_names: List[Optional[str]] = []
        is_excel = file_path.endswith(('.xls', '.xlsx'))

        if is_excel:
            try:
                xls = pd.ExcelFile(file_path)
                sheet_names = xls.sheet_names
                logging.info(f"Detected Excel file with sheets: {sheet_names}")
                if not sheet_names:
                     logging.warning(f"Excel file '{file_path}' contains no sheets.")
                     return
            except Exception as e:
                logging.error(f"Failed to read Excel file sheets from '{file_path}': {e}", exc_info=True)
                return
        else:
            sheet_names = [None] # Use None placeholder for CSV
            logging.info(f"Detected CSV file: {file_path}")

        # --- Loop through sheets ---
        for sheet_name in sheet_names:
            current_df = None
            sheet_display_name = sheet_name if sheet_name is not None else "CSV Data"
            try:
                logging.info(f"--- Loading data for sheet: '{sheet_display_name}' ---")
                current_df = pd.read_excel(file_path, sheet_name=sheet_name) if is_excel else pd.read_csv(file_path)

                sheet_report = run_validation_for_sheet(
                    df=current_df,
                    file_path=file_path,
                    sheet_name=sheet_name,
                    db_url=db_url,
                    user_provided_table_name=user_provided_table_name,
                    orchestrator_proxy=orchestrator_proxy,
                    llm_insight_agent=llm_insight_agent,
                    model_name=model_name
                )
                report_key = sheet_name if sheet_name is not None else "csv_data"
                all_sheet_reports[report_key] = sheet_report

            except Exception as e:
                logging.error(f"Failed to process sheet '{sheet_display_name}': {e}", exc_info=True)
                error_key = sheet_name if sheet_name is not None else "csv_data"
                all_sheet_reports[error_key] = {
                     "file_name": file_path,
                     "sheet_name": sheet_name,
                     "error": f"Failed to load or process sheet: {e}"
                 }

        # --- Final Output Assembly ---
        final_output = {
            "overall_file_name": file_path,
            "overall_processed_at": datetime.now(timezone.utc).isoformat(),
            "user_provided_target_table": user_provided_table_name,
            "sheet_validation_results": all_sheet_reports
        }

        # --- Step 5: Complete Validation Report ---
        logging.info("--- [Step 5: Complete Validation Report (All Sheets)] ---")
        print("="*80)
        print("✅ SCHEMA VALIDATOR POC - FINAL REPORT (Multi-Sheet/CSV)")
        print("="*80)
        final_report_str_pretty = json.dumps(final_output, indent=2)
        print(final_report_str_pretty)

        with open("validation_report.json", "w") as f:
            f.write(final_report_str_pretty) # Save the pretty combined report
        logging.info("Combined report saved to validation_report.json")

        logging.info("--- OVERALL TOKEN USAGE (See Per-Sheet Logs Above) ---")

    except Exception as e:
        logging.error(f"An critical error occurred during the multi-sheet validation process: {e}", exc_info=True)

# --- Updated Main Block ---
if __name__ == "__main__":
    run_multi_sheet_validation(file_path=FILE_PATH, db_url=DB_URL, user_provided_table_name=TABLE_NAME)