"""
Experiment 2: Budget Prediction

This script elicits the model's prediction of how many reasoning tokens
it would need to solve each problem, BEFORE it attempts to solve them.

No extended thinking is used - this is a direct prediction task.

Input: datasets/math_sample_200.json
Output: results/exp2/exp2_budget_predictions.json
"""

import os
import json
import time
import anthropic
from datetime import datetime
from pathlib import Path
from typing import Optional, Union
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model (same as Exp 1 for consistency, but no extended thinking)
MODEL_ID = "claude-sonnet-4-20250514"

# Paths
INPUT_PATH = "datasets/math_sample_200.json"
OUTPUT_DIR = "results/exp2"
RESULTS_PATH = f"{OUTPUT_DIR}/exp2_budget_predictions.json"
PROGRESS_PATH = f"{OUTPUT_DIR}/exp2_progress.json"
BATCH_LOG_PATH = f"{OUTPUT_DIR}/batch_logs"

# Batch configuration
POLL_INTERVAL_SECONDS = 60
MAX_OUTPUT_TOKENS = 256

# Rate limiting configuration (batch creation rate limit)
# Tier 2: 2,000 batch creations per minute = 0.03 seconds between batches
BATCH_CREATE_RATE_LIMIT_RPM = 2000  # Tier 2 rate limit
MIN_BATCH_INTERVAL_SECONDS = 60.0 / BATCH_CREATE_RATE_LIMIT_RPM
MAX_RETRIES = 5
RETRY_BASE_DELAY = 1.0  # Base delay for exponential backoff (seconds)

# Budget buckets (must match our budget ladder)
BUDGET_BUCKETS = ["<=512", "1024", "2048", "4096", "8192", "16384+"]

# =============================================================================
# PROMPT TEMPLATE
# =============================================================================

PREDICTION_PROMPT = """Before solving this problem, estimate how many reasoning tokens you would need to think through it reliably and arrive at the correct answer.

Reasoning tokens are the tokens used for your internal chain-of-thought deliberation before producing a final answer. More complex problems requiring multiple steps, backtracking, or careful verification need more reasoning tokens.

Choose ONE of the following budget categories:
- <=512: Very simple, can solve almost immediately
- 1024: Simple, requires basic step-by-step reasoning  
- 2048: Moderate, requires careful multi-step reasoning
- 4096: Complex, requires extended reasoning with multiple approaches
- 8192: Very complex, requires deep exploration and verification
- 16384+: Extremely complex, requires extensive deliberation

Problem:
{problem}

Respond with ONLY the budget category (e.g., "2048"). Do not include any explanation."""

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


def load_json(path: str) -> Union[list, dict]:
    """Load JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_json(path: str, data: Union[list, dict]):
    """Save JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def load_progress(path: str) -> dict:
    """Load progress tracking file."""
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {
        "completed": False,
        "batch_id": None,
        "results": []
    }


def save_progress(path: str, progress: dict):
    """Save progress tracking file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(progress, f, indent=2)


def parse_budget_prediction(response_text: str) -> Optional[str]:
    """Parse the model's budget prediction from response."""
    response = response_text.strip().upper()
    
    # Normalize the response
    for bucket in BUDGET_BUCKETS:
        bucket_upper = bucket.upper()
        if bucket_upper in response or bucket_upper.replace("+", "") in response:
            return bucket
    
    # Try to extract a number
    import re
    numbers = re.findall(r'\d+', response)
    if numbers:
        num = int(numbers[0])
        if num <= 512:
            return "<=512"
        elif num <= 1024:
            return "1024"
        elif num <= 2048:
            return "2048"
        elif num <= 4096:
            return "4096"
        elif num <= 8192:
            return "8192"
        else:
            return "16384+"
    
    return None


def bucket_to_numeric(bucket: str) -> int:
    """Convert bucket to numeric value for comparison."""
    mapping = {
        "<=512": 512,
        "1024": 1024,
        "2048": 2048,
        "4096": 4096,
        "8192": 8192,
        "16384+": 16384
    }
    return mapping.get(bucket, 0)


def build_batch_requests(problems: list[dict]) -> list[dict]:
    """Build batch requests for budget prediction."""
    requests = []
    
    for problem in problems:
        custom_id = f"{problem['problem_id']}__budget_pred"
        
        request = {
            "custom_id": custom_id,
            "params": {
                "model": MODEL_ID,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [
                    {
                        "role": "user",
                        "content": PREDICTION_PROMPT.format(problem=problem["problem"])
                    }
                ]
                # Note: NO extended thinking here
            }
        }
        
        requests.append(request)
    
    return requests


def submit_batch(client: anthropic.Anthropic, requests: list[dict]) -> str:
    """Submit batch with rate limiting and return batch ID."""
    print(f"Submitting batch with {len(requests)} requests...")
    
    batch_id = submit_batch_with_retry(client, requests)
    
    # Get batch status for display
    batch = client.messages.batches.retrieve(batch_id)
    print(f"  Batch ID: {batch.id}")
    print(f"  Status: {batch.processing_status}")
    
    return batch_id


def poll_batch_until_complete(client: anthropic.Anthropic, batch_id: str) -> dict:
    """Poll until batch completes."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        status = batch.processing_status
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if status == "ended":
            print(f"  [{timestamp}] Batch completed!")
            print(f"    Succeeded: {batch.request_counts.succeeded}")
            print(f"    Errored: {batch.request_counts.errored}")
            return batch
        
        print(f"  [{timestamp}] Status: {status} "
              f"(processing: {batch.request_counts.processing})")
        
        time.sleep(POLL_INTERVAL_SECONDS)


def process_batch_results(client: anthropic.Anthropic, batch_id: str, 
                          problems_lookup: dict) -> list[dict]:
    """Process batch results."""
    results = []
    
    for entry in client.messages.batches.results(batch_id):
        custom_id = entry.custom_id
        problem_id = custom_id.replace("__budget_pred", "")
        
        problem_info = problems_lookup.get(problem_id, {})
        
        result = {
            "problem_id": problem_id,
            "problem_level": problem_info.get("level"),
            "problem_type": problem_info.get("type"),
            "custom_id": custom_id,
        }
        
        if entry.result.type == "succeeded":
            response_text = ""
            for block in entry.result.message.content:
                if block.type == "text":
                    response_text += block.text
            
            predicted_bucket = parse_budget_prediction(response_text)
            
            result.update({
                "success": True,
                "raw_response": response_text.strip(),
                "predicted_bucket": predicted_bucket,
                "predicted_tokens": bucket_to_numeric(predicted_bucket) if predicted_bucket else None,
                "input_tokens": entry.result.message.usage.input_tokens,
                "output_tokens": entry.result.message.usage.output_tokens,
            })
        else:
            result.update({
                "success": False,
                "raw_response": None,
                "predicted_bucket": None,
                "predicted_tokens": None,
                "error": str(entry.result)
            })
        
        results.append(result)
    
    return results


def save_batch_log(batch_id: str, results: list[dict]):
    """Save batch log."""
    os.makedirs(BATCH_LOG_PATH, exist_ok=True)
    log_path = f"{BATCH_LOG_PATH}/batch_{batch_id}.json"
    with open(log_path, 'w') as f:
        json.dump({
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(),
            "num_results": len(results),
            "results": results
        }, f, indent=2)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 70)
    print("EXPERIMENT 2: Budget Prediction")
    print("=" * 70)
    
    # Initialize client
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    
    # Load problems
    print(f"\nLoading problems from {INPUT_PATH}...")
    problems = load_json(INPUT_PATH)
    problems_lookup = {p["problem_id"]: p for p in problems}
    print(f"  Loaded {len(problems)} problems")
    
    # Load progress
    progress = load_progress(PROGRESS_PATH)
    
    if progress["completed"]:
        print(f"\n[SKIP] Experiment already completed!")
        print(f"  Results at: {RESULTS_PATH}")
    else:
        # Build requests
        requests = build_batch_requests(problems)
        print(f"  Built {len(requests)} requests")
        
        # Submit batch
        print(f"\n{'='*50}")
        print("Submitting Batch")
        print(f"{'='*50}")
        
        batch_id = submit_batch(client, requests)
        progress["batch_id"] = batch_id
        save_progress(PROGRESS_PATH, progress)
        
        # Poll until complete
        poll_batch_until_complete(client, batch_id)
        
        # Process results
        print(f"\n  Retrieving results...")
        results = process_batch_results(client, batch_id, problems_lookup)
        print(f"  Retrieved {len(results)} results")
        
        # Save batch log
        save_batch_log(batch_id, results)
        
        # Update progress
        progress["results"] = results
        progress["completed"] = True
        save_progress(PROGRESS_PATH, progress)
        
        # Save final results
        save_json(RESULTS_PATH, results)
        print(f"\n  Saved results to {RESULTS_PATH}")
    
    # Load and display summary
    results = load_json(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else progress["results"]
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    total = len(results)
    success = sum(1 for r in results if r.get("success"))
    parsed = sum(1 for r in results if r.get("predicted_bucket"))
    
    print(f"\n  Total: {total}")
    print(f"  Successful API calls: {success}")
    print(f"  Successfully parsed: {parsed}")
    
    # Distribution of predictions
    print(f"\n  Prediction Distribution:")
    bucket_counts = {}
    for r in results:
        bucket = r.get("predicted_bucket", "UNPARSED")
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
    
    for bucket in BUDGET_BUCKETS + ["UNPARSED"]:
        count = bucket_counts.get(bucket, 0)
        if count > 0:
            print(f"    {bucket}: {count} ({100*count/total:.1f}%)")
    
    # By problem difficulty
    print(f"\n  Mean Predicted Budget by Problem Level:")
    levels = sorted(set(r.get("problem_level") for r in results if r.get("problem_level")))
    for level in levels:
        level_results = [r for r in results 
                        if r.get("problem_level") == level and r.get("predicted_tokens")]
        if level_results:
            mean_pred = sum(r["predicted_tokens"] for r in level_results) / len(level_results)
            print(f"    {level}: {mean_pred:.0f} tokens (n={len(level_results)})")


if __name__ == "__main__":
    main()
