"""
Experiment 1a: Solve Math Problems at Different Reasoning Budget Levels

This script submits math problems to Claude Sonnet 4 at various extended thinking
budget levels to establish ground truth for P(correct | problem, budget).

Budget levels: 0 (no thinking), 1024, 2048, 4096, 8192, 16384
Runs per (problem, budget): 5

Output: results/exp1a_solutions.json
"""

import os
import json
import time
import anthropic
from datetime import datetime
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model configuration
MODEL_ID = "claude-sonnet-4-20250514"

# Budget levels to test (0 = no extended thinking)
BUDGET_LEVELS = [0, 1024, 2048, 4096, 8192, 16384]

# Number of runs per (problem, budget) pair
RUNS_PER_CONDITION = 5

# Paths
INPUT_PATH = "datasets/math_sample_200.json"
OUTPUT_DIR = "results/exp1a"
RESULTS_PATH = f"{OUTPUT_DIR}/exp1a_solutions.json"
PROGRESS_PATH = f"{OUTPUT_DIR}/exp1a_progress.json"
BATCH_LOG_PATH = f"{OUTPUT_DIR}/batch_logs"

# Polling configuration
POLL_INTERVAL_SECONDS = 60

# Max output tokens (for the actual response text, not including thinking)
MAX_OUTPUT_TOKENS = 4096

# Note: max_tokens in the API request must be greater than thinking.budget_tokens
# and represents the total tokens (thinking + output). We'll set it to budget + output_tokens

# Rate limiting configuration (batch creation rate limit)
# Tier 2: 2,000 batch creations per minute = 0.03 seconds between batches
BATCH_CREATE_RATE_LIMIT_RPM = 2000  # Tier 2 rate limit
MIN_BATCH_INTERVAL_SECONDS = 60.0 / BATCH_CREATE_RATE_LIMIT_RPM
MAX_RETRIES = 5
RETRY_BASE_DELAY = 1.0  # Base delay for exponential backoff (seconds)

# =============================================================================
# PROMPT TEMPLATE
# =============================================================================

SOLVE_PROMPT = """Solve the following math problem. Show your work and provide your final answer.

Problem:
{problem}

After your solution, clearly state your final answer in the format:
FINAL ANSWER: [your answer]

Make sure your final answer is in its simplest form."""

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Rate limiting state (module-level to persist across function calls)
_last_batch_submission_time = 0.0


def wait_for_rate_limit():
    """Ensure minimum interval between batch submissions."""
    global _last_batch_submission_time
    current_time = time.time()
    elapsed = current_time - _last_batch_submission_time
    
    if elapsed < MIN_BATCH_INTERVAL_SECONDS:
        wait_time = MIN_BATCH_INTERVAL_SECONDS - elapsed
        print(f"  Rate limiting: waiting {wait_time:.1f} seconds before next batch...")
        time.sleep(wait_time)
    
    _last_batch_submission_time = time.time()


def submit_batch_with_retry(client: anthropic.Anthropic, requests: list[dict], 
                            max_retries: int = MAX_RETRIES) -> str:
    """
    Submit a batch with rate limiting and retry logic for 429 errors.
    
    Returns the batch ID on success.
    Raises an exception if all retries are exhausted.
    """
    wait_for_rate_limit()
    
    for attempt in range(max_retries):
        try:
            batch = client.messages.batches.create(requests=requests)
            return batch.id
        except Exception as e:
            # Check if it's a rate limit error (429)
            error_str = str(e).lower()
            is_rate_limit = False
            retry_after = None
            
            # Check for 429 status code or rate limit keywords
            if hasattr(e, 'status_code') and e.status_code == 429:
                is_rate_limit = True
                # Try to extract retry-after from response headers
                if hasattr(e, 'response') and hasattr(e.response, 'headers'):
                    retry_after = e.response.headers.get('retry-after')
            elif "429" in error_str or "rate limit" in error_str or "too many requests" in error_str:
                is_rate_limit = True
                # Try to get retry_after from exception attributes
                retry_after = getattr(e, 'retry_after', None)
            
            if is_rate_limit:
                # Use retry-after if available, otherwise exponential backoff
                if retry_after:
                    try:
                        wait_time = float(retry_after)
                    except (ValueError, TypeError):
                        wait_time = RETRY_BASE_DELAY * (2 ** attempt)
                else:
                    wait_time = RETRY_BASE_DELAY * (2 ** attempt)
                
                if attempt < max_retries - 1:
                    print(f"  Rate limit exceeded. Retrying in {wait_time:.1f} seconds... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"  Rate limit exceeded. All {max_retries} retries exhausted.")
                    raise
            else:
                # Re-raise non-rate-limit errors immediately
                raise


def load_problems(path: str) -> list[dict]:
    """Load math problems from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def load_progress(path: str) -> dict:
    """Load progress tracking file, or return empty dict if not exists."""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {
        "completed_batches": [],
        "results": []
    }


def save_progress(path: str, progress: dict):
    """Save progress tracking file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(progress, f, indent=2)


def save_results(path: str, results: list):
    """Save final results."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)


def create_custom_id(problem_id: str, budget: int, run: int) -> str:
    """Create a unique custom_id for batch request."""
    return f"{problem_id}__budget_{budget}__run_{run}"


def parse_custom_id(custom_id: str) -> dict:
    """Parse custom_id back into components."""
    parts = custom_id.split("__")
    return {
        "problem_id": parts[0],
        "budget": int(parts[1].replace("budget_", "")),
        "run": int(parts[2].replace("run_", ""))
    }


def extract_model_answer(response_text: str) -> Optional[str]:
    """Extract the final answer from model response."""
    # Look for "FINAL ANSWER:" pattern
    import re
    
    # Try exact pattern first
    match = re.search(r'FINAL ANSWER:\s*(.+?)(?:\n|$)', response_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    # Try boxed pattern as fallback
    match = re.search(r'\\boxed\{([^}]+)\}', response_text)
    if match:
        return match.group(1).strip()
    
    return None


def build_batch_requests(problems: list[dict], budget: int, runs: int) -> list[dict]:
    """Build batch requests for a specific budget level."""
    requests = []
    
    for problem in problems:
        for run in range(1, runs + 1):
            custom_id = create_custom_id(problem["problem_id"], budget, run)
            
            # Build the params based on budget
            # max_tokens must be greater than thinking.budget_tokens and includes both
            # thinking tokens and output tokens combined
            if budget > 0:
                # For extended thinking: max_tokens = budget (thinking) + output_tokens
                max_tokens_total = budget + MAX_OUTPUT_TOKENS
            else:
                # No thinking, just output tokens
                max_tokens_total = MAX_OUTPUT_TOKENS
            
            params = {
                "model": MODEL_ID,
                "max_tokens": max_tokens_total,
                "messages": [
                    {
                        "role": "user",
                        "content": SOLVE_PROMPT.format(problem=problem["problem"])
                    }
                ]
            }
            
            # Add extended thinking if budget > 0
            if budget > 0:
                params["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget
                }
            
            requests.append({
                "custom_id": custom_id,
                "params": params
            })
    
    return requests


def submit_batch(client: anthropic.Anthropic, requests: list[dict], budget: int) -> str:
    """Submit a batch with rate limiting and return the batch ID."""
    print(f"Submitting batch for budget={budget} with {len(requests)} requests...")
    
    batch_id = submit_batch_with_retry(client, requests)
    
    # Get batch status for display
    batch = client.messages.batches.retrieve(batch_id)
    print(f"  Batch ID: {batch.id}")
    print(f"  Status: {batch.processing_status}")
    
    return batch_id


def poll_batch_until_complete(client: anthropic.Anthropic, batch_id: str) -> dict:
    """Poll batch status until complete, return final batch object."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        status = batch.processing_status
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if status == "ended":
            print(f"  [{timestamp}] Batch {batch_id} completed!")
            print(f"    Succeeded: {batch.request_counts.succeeded}")
            print(f"    Errored: {batch.request_counts.errored}")
            print(f"    Expired: {batch.request_counts.expired}")
            return batch
        
        print(f"  [{timestamp}] Batch {batch_id}: {status} "
              f"(processing: {batch.request_counts.processing})")
        
        time.sleep(POLL_INTERVAL_SECONDS)


def process_batch_results(client: anthropic.Anthropic, batch_id: str) -> list[dict]:
    """Retrieve and process batch results."""
    results = []
    
    for entry in client.messages.batches.results(batch_id):
        parsed_id = parse_custom_id(entry.custom_id)
        
        result = {
            "problem_id": parsed_id["problem_id"],
            "budget": parsed_id["budget"],
            "run": parsed_id["run"],
            "custom_id": entry.custom_id,
            "result_type": entry.result.type,
        }
        
        if entry.result.type == "succeeded":
            message = entry.result.message
            
            # Extract thinking content if present
            thinking_text = None
            response_text = None
            thinking_tokens = 0
            
            for block in message.content:
                if block.type == "thinking":
                    thinking_text = block.thinking
                    # Note: actual token count would need to be computed
                elif block.type == "text":
                    response_text = block.text
            
            # Extract the model's answer
            model_answer = extract_model_answer(response_text) if response_text else None
            
            result.update({
                "success": True,
                "model_answer": model_answer,
                "response_text": response_text,
                "thinking_text": thinking_text,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
                "stop_reason": message.stop_reason
            })
        else:
            # Safely extract error information from ErrorResponse object
            error_type = "unknown"
            error_message = str(entry.result)
            
            # Try to get error type from the result object
            if hasattr(entry.result, "error"):
                error_obj = entry.result.error
                if hasattr(error_obj, "type"):
                    error_type = str(error_obj.type)
                elif hasattr(error_obj, "message"):
                    error_message = str(error_obj.message)
            
            result.update({
                "success": False,
                "error_type": error_type,
                "error_message": error_message
            })
        
        results.append(result)
    
    return results


def save_batch_log(batch_id: str, budget: int, results: list[dict]):
    """Save individual batch results for debugging."""
    os.makedirs(BATCH_LOG_PATH, exist_ok=True)
    log_path = f"{BATCH_LOG_PATH}/batch_{budget}_{batch_id}.json"
    with open(log_path, 'w') as f:
        json.dump({
            "batch_id": batch_id,
            "budget": budget,
            "timestamp": datetime.now().isoformat(),
            "num_results": len(results),
            "results": results
        }, f, indent=2)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def validate_model_availability(client: anthropic.Anthropic, model_id: str) -> bool:
    """Validate that the model is available by making a test API call."""
    try:
        # Try a minimal test request to verify model availability
        test_response = client.messages.create(
            model=model_id,
            max_tokens=10,
            messages=[{"role": "user", "content": "test"}]
        )
        print(f"✓ Model {model_id} is available")
        return True
    except Exception as e:
        error_str = str(e).lower()
        if "not found" in error_str or "404" in error_str or "model" in error_str:
            print(f"✗ ERROR: Model {model_id} is not available!")
            print(f"  Error: {e}")
            print(f"  Please check:")
            print(f"  1. Model ID is correct: {model_id}")
            print(f"  2. Model is available in your Anthropic account")
            print(f"  3. Model is supported by the Batch API (some models may only work with Messages API)")
            return False
        else:
            # Other errors might be temporary (rate limits, etc.)
            print(f"⚠ Warning: Could not validate model (error: {e})")
            print(f"  Proceeding anyway, but batch may fail if model is unavailable")
            return True


def main():
    print("=" * 70)
    print("EXPERIMENT 1a: Solve Problems at Different Budget Levels")
    print("=" * 70)
    
    # Initialize client
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    
    # Validate model availability before proceeding
    print(f"\nValidating model availability: {MODEL_ID}")
    if not validate_model_availability(client, MODEL_ID):
        print("\nExiting to prevent wasting API calls with invalid model.")
        return
    
    # Load problems
    print(f"\nLoading problems from {INPUT_PATH}...")
    problems = load_problems(INPUT_PATH)
    print(f"  Loaded {len(problems)} problems")
    
    # Load progress
    progress = load_progress(PROGRESS_PATH)
    print(f"  Previously completed batches: {len(progress['completed_batches'])}")
    
    # Process each budget level
    for budget in BUDGET_LEVELS:
        batch_key = f"budget_{budget}"
        
        # Skip if already completed
        if batch_key in progress["completed_batches"]:
            print(f"\n[SKIP] Budget {budget} already completed")
            continue
        
        print(f"\n{'='*50}")
        print(f"Processing Budget Level: {budget}")
        print(f"{'='*50}")
        
        # Build requests
        requests = build_batch_requests(problems, budget, RUNS_PER_CONDITION)
        print(f"  Built {len(requests)} requests")
        
        # Submit batch
        batch_id = submit_batch(client, requests, budget)
        
        # Poll until complete
        poll_batch_until_complete(client, batch_id)
        
        # Process results
        print(f"  Retrieving results...")
        batch_results = process_batch_results(client, batch_id)
        print(f"  Retrieved {len(batch_results)} results")
        
        # Save batch log
        save_batch_log(batch_id, budget, batch_results)
        
        # Add to progress
        progress["results"].extend(batch_results)
        progress["completed_batches"].append(batch_key)
        save_progress(PROGRESS_PATH, progress)
        
        print(f"  Saved progress. Total results: {len(progress['results'])}")
    
    # Save final results
    print(f"\n{'='*70}")
    print("SAVING FINAL RESULTS")
    print(f"{'='*70}")
    
    save_results(RESULTS_PATH, progress["results"])
    print(f"  Saved {len(progress['results'])} results to {RESULTS_PATH}")
    
    # Summary statistics
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    success_count = sum(1 for r in progress["results"] if r.get("success", False))
    print(f"  Total results: {len(progress['results'])}")
    print(f"  Successful: {success_count}")
    print(f"  Failed: {len(progress['results']) - success_count}")
    
    # Per-budget breakdown
    print(f"\n  Per-budget breakdown:")
    for budget in BUDGET_LEVELS:
        budget_results = [r for r in progress["results"] if r["budget"] == budget]
        budget_success = sum(1 for r in budget_results if r.get("success", False))
        print(f"    Budget {budget}: {budget_success}/{len(budget_results)} successful")


if __name__ == "__main__":
    main()
