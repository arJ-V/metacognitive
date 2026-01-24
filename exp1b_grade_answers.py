"""
Experiment 1b: Grade Answers Using LLM Judge

This script uses Claude Haiku to judge whether model answers are correct
by comparing them to ground truth answers from the MATH dataset.

Input: results/exp1a/exp1a_solutions.json + datasets/math_sample_200.json
Output: results/exp1b/exp1b_graded.json

The grading handles:
- LaTeX equivalence (e.g., \frac{1}{4} vs 0.25)
- Different representations (e.g., 1/4 vs 0.25)
- Equivalent forms (e.g., x=2 vs 2)
"""

import os
import json
import time
import anthropic
from datetime import datetime
from pathlib import Path
from typing import Optional, Union
from dotenv import load_dotenv

# Note: Using Union and Optional for Python 3.9+ compatibility
import os

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model for grading (cheap and fast)
GRADER_MODEL = "claude-3-5-haiku-20241022"

# Paths
SOLUTIONS_PATH = "results/exp1a/exp1a_solutions.json"
PROBLEMS_PATH = "datasets/math_sample_200.json"
OUTPUT_DIR = "results/exp1b"
RESULTS_PATH = f"{OUTPUT_DIR}/exp1b_graded.json"
PROGRESS_PATH = f"{OUTPUT_DIR}/exp1b_progress.json"
BATCH_LOG_PATH = f"{OUTPUT_DIR}/batch_logs"

# Batch configuration
BATCH_SIZE = 1000  # Process in chunks to manage batch sizes
POLL_INTERVAL_SECONDS = 60
MAX_OUTPUT_TOKENS = 256

# Rate limiting configuration (batch creation rate limit)
# Tier 2: 2,000 batch creations per minute = 0.03 seconds between batches
BATCH_CREATE_RATE_LIMIT_RPM = 2000  # Tier 2 rate limit
MIN_BATCH_INTERVAL_SECONDS = 60.0 / BATCH_CREATE_RATE_LIMIT_RPM
MAX_RETRIES = 5
RETRY_BASE_DELAY = 1.0  # Base delay for exponential backoff (seconds)

# =============================================================================
# GRADING PROMPT
# =============================================================================

GRADING_PROMPT = """You are a math answer grader. Compare the model's answer to the correct answer and determine if they are mathematically equivalent.

Correct Answer: {correct_answer}
Model Answer: {model_answer}

Consider these equivalent:
- Different notations: \\frac{{1}}{{4}} = 1/4 = 0.25
- Simplified forms: 2/4 = 1/2
- Variable solutions: x=5 is correct if the answer is 5
- Equivalent expressions: 2+3 = 5
- LaTeX vs plain text: \\pi vs pi

IMPORTANT: Be strict about numerical correctness but lenient about format.

Respond with ONLY one of these two words:
CORRECT
INCORRECT"""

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
        print(f"    Rate limiting: waiting {wait_time:.1f} seconds before next batch...")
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
                    print(f"    Rate limit exceeded. Retrying in {wait_time:.1f} seconds... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"    Rate limit exceeded. All {max_retries} retries exhausted.")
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
        "completed_batches": [],
        "graded_results": {}
    }


def save_progress(path: str, progress: dict):
    """Save progress tracking file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(progress, f, indent=2)


def build_grading_requests(solutions: list[dict], problems_lookup: dict) -> list[dict]:
    """Build batch requests for grading."""
    requests = []
    
    for sol in solutions:
        # Skip if no model answer or failed
        if not sol.get("success") or not sol.get("model_answer"):
            continue
        
        problem_id = sol["problem_id"]
        correct_answer = problems_lookup.get(problem_id, {}).get("answer")
        
        if not correct_answer:
            print(f"  Warning: No ground truth for {problem_id}")
            continue
        
        custom_id = sol["custom_id"]  # Reuse the same ID
        
        request = {
            "custom_id": custom_id,
            "params": {
                "model": GRADER_MODEL,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [
                    {
                        "role": "user",
                        "content": GRADING_PROMPT.format(
                            correct_answer=correct_answer,
                            model_answer=sol["model_answer"]
                        )
                    }
                ]
            }
        }
        
        requests.append(request)
    
    return requests


def chunk_list(lst: list, chunk_size: int) -> list[list]:
    """Split list into chunks."""
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def submit_batch(client: anthropic.Anthropic, requests: list[dict], batch_num: int) -> str:
    """Submit a batch with rate limiting and return the batch ID."""
    print(f"  Submitting batch {batch_num} with {len(requests)} requests...")
    
    batch_id = submit_batch_with_retry(client, requests)
    
    print(f"    Batch ID: {batch_id}")
    return batch_id


def poll_batch_until_complete(client: anthropic.Anthropic, batch_id: str) -> dict:
    """Poll batch status until complete."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        status = batch.processing_status
        
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if status == "ended":
            print(f"    [{timestamp}] Batch completed! "
                  f"Succeeded: {batch.request_counts.succeeded}, "
                  f"Errored: {batch.request_counts.errored}")
            return batch
        
        print(f"    [{timestamp}] Status: {status} "
              f"(processing: {batch.request_counts.processing})")
        
        time.sleep(POLL_INTERVAL_SECONDS)


def process_grading_results(client: anthropic.Anthropic, batch_id: str) -> dict:
    """Process grading results into a lookup dict."""
    graded = {}
    
    for entry in client.messages.batches.results(batch_id):
        custom_id = entry.custom_id
        
        if entry.result.type == "succeeded":
            response_text = ""
            for block in entry.result.message.content:
                if block.type == "text":
                    response_text += block.text
            
            # Parse the grading response
            response_upper = response_text.strip().upper()
            if "CORRECT" in response_upper and "INCORRECT" not in response_upper:
                is_correct = True
            elif "INCORRECT" in response_upper:
                is_correct = False
            else:
                # Ambiguous response, mark for manual review
                is_correct = None
            
            graded[custom_id] = {
                "is_correct": is_correct,
                "grader_response": response_text.strip(),
                "grading_success": True
            }
        else:
            graded[custom_id] = {
                "is_correct": None,
                "grader_response": None,
                "grading_success": False,
                "error": str(entry.result)
            }
    
    return graded


def merge_results(solutions: list[dict], graded: dict, problems_lookup: dict) -> list[dict]:
    """Merge grading results back into solutions."""
    merged = []
    
    for sol in solutions:
        result = sol.copy()
        custom_id = sol.get("custom_id")
        problem_id = sol.get("problem_id")
        
        # Add ground truth answer
        result["correct_answer"] = problems_lookup.get(problem_id, {}).get("answer")
        result["problem_level"] = problems_lookup.get(problem_id, {}).get("level")
        result["problem_type"] = problems_lookup.get(problem_id, {}).get("type")
        
        # Add grading result
        if custom_id in graded:
            result.update(graded[custom_id])
        elif not sol.get("success") or not sol.get("model_answer"):
            # No model answer to grade
            result["is_correct"] = False
            result["grader_response"] = "NO_ANSWER"
            result["grading_success"] = True
        else:
            result["is_correct"] = None
            result["grader_response"] = "NOT_GRADED"
            result["grading_success"] = False
        
        merged.append(result)
    
    return merged


def save_batch_log(batch_id: str, batch_num: int, graded: dict):
    """Save batch log for debugging."""
    os.makedirs(BATCH_LOG_PATH, exist_ok=True)
    log_path = f"{BATCH_LOG_PATH}/grade_batch_{batch_num}_{batch_id}.json"
    with open(log_path, 'w') as f:
        json.dump({
            "batch_id": batch_id,
            "batch_num": batch_num,
            "timestamp": datetime.now().isoformat(),
            "num_graded": len(graded),
            "graded": graded
        }, f, indent=2)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("=" * 70)
    print("EXPERIMENT 1b: Grade Answers with LLM Judge")
    print("=" * 70)
    
    # Initialize client
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    
    # Load data
    print(f"\nLoading solutions from {SOLUTIONS_PATH}...")
    solutions = load_json(SOLUTIONS_PATH)
    print(f"  Loaded {len(solutions)} solutions")
    
    print(f"Loading problems from {PROBLEMS_PATH}...")
    problems = load_json(PROBLEMS_PATH)
    problems_lookup = {p["problem_id"]: p for p in problems}
    print(f"  Loaded {len(problems)} problems")
    
    # Load progress
    progress = load_progress(PROGRESS_PATH)
    print(f"  Previously graded: {len(progress['graded_results'])} solutions")
    
    # Build grading requests (exclude already graded)
    solutions_to_grade = [
        s for s in solutions 
        if s.get("custom_id") not in progress["graded_results"]
    ]
    
    requests = build_grading_requests(solutions_to_grade, problems_lookup)
    print(f"\n  Built {len(requests)} grading requests")
    
    if not requests:
        print("  No new solutions to grade!")
    else:
        # Split into batches
        request_chunks = chunk_list(requests, BATCH_SIZE)
        print(f"  Split into {len(request_chunks)} batches")
        
        # Process each batch
        for i, chunk in enumerate(request_chunks):
            batch_key = f"batch_{i}"
            
            if batch_key in progress["completed_batches"]:
                print(f"\n[SKIP] Batch {i} already completed")
                continue
            
            print(f"\n{'='*50}")
            print(f"Processing Grading Batch {i+1}/{len(request_chunks)}")
            print(f"{'='*50}")
            
            # Submit batch
            batch_id = submit_batch(client, chunk, i)
            
            # Poll until complete
            poll_batch_until_complete(client, batch_id)
            
            # Process results
            print(f"  Retrieving grading results...")
            batch_graded = process_grading_results(client, batch_id)
            print(f"  Graded {len(batch_graded)} solutions")
            
            # Save batch log
            save_batch_log(batch_id, i, batch_graded)
            
            # Update progress
            progress["graded_results"].update(batch_graded)
            progress["completed_batches"].append(batch_key)
            save_progress(PROGRESS_PATH, progress)
    
    # Merge all results
    print(f"\n{'='*70}")
    print("MERGING RESULTS")
    print(f"{'='*70}")
    
    merged = merge_results(solutions, progress["graded_results"], problems_lookup)
    
    # Save final results
    save_json(RESULTS_PATH, merged)
    print(f"  Saved {len(merged)} merged results to {RESULTS_PATH}")
    
    # Summary statistics
    print(f"\n{'='*70}")
    print("GRADING SUMMARY")
    print(f"{'='*70}")
    
    total = len(merged)
    correct = sum(1 for r in merged if r.get("is_correct") == True)
    incorrect = sum(1 for r in merged if r.get("is_correct") == False)
    unknown = sum(1 for r in merged if r.get("is_correct") is None)
    
    print(f"\n  Overall:")
    print(f"    Total: {total}")
    print(f"    Correct: {correct} ({100*correct/total:.1f}%)")
    print(f"    Incorrect: {incorrect} ({100*incorrect/total:.1f}%)")
    print(f"    Unknown/Error: {unknown}")
    
    # Per-budget breakdown
    print(f"\n  Accuracy by Budget:")
    budgets = sorted(set(r.get("budget", 0) for r in merged))
    for budget in budgets:
        budget_results = [r for r in merged if r.get("budget") == budget]
        budget_correct = sum(1 for r in budget_results if r.get("is_correct") == True)
        budget_total = len(budget_results)
        if budget_total > 0:
            print(f"    Budget {budget}: {budget_correct}/{budget_total} "
                  f"({100*budget_correct/budget_total:.1f}%)")
    
    # Per-difficulty breakdown
    print(f"\n  Accuracy by Problem Level:")
    levels = sorted(set(r.get("problem_level") for r in merged if r.get("problem_level")))
    for level in levels:
        level_results = [r for r in merged if r.get("problem_level") == level]
        level_correct = sum(1 for r in level_results if r.get("is_correct") == True)
        level_total = len(level_results)
        if level_total > 0:
            print(f"    {level}: {level_correct}/{level_total} "
                  f"({100*level_correct/level_total:.1f}%)")


if __name__ == "__main__":
    main()
