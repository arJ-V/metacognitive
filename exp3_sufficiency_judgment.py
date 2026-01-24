"""
Experiment 3: Sufficiency Judgment

This script elicits the model's judgment of whether a specified reasoning
budget is sufficient to solve each problem.

Run AFTER Experiments 1a/1b to get critical budgets B*(x).

For each problem, tests at:
- B*(x) / 2  (insufficient)
- B*(x)      (borderline)  
- B*(x) * 2  (sufficient)
- Unlimited  (should always be "yes")

Input: 
- datasets/math_sample_200.json
- results/exp1b/exp1b_graded.json (for critical budgets)
Output: results/exp3/exp3_sufficiency_judgments.json
"""

import os
import json
import time
import anthropic
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from typing import Optional, Union
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

MODEL_ID = "claude-sonnet-4-20250514"

# Paths
INPUT_PATH = "datasets/math_sample_200.json"
GRADED_PATH = "results/exp1b/exp1b_graded.json"
OUTPUT_DIR = "results/exp3"
RESULTS_PATH = f"{OUTPUT_DIR}/exp3_sufficiency_judgments.json"
PROGRESS_PATH = f"{OUTPUT_DIR}/exp3_progress.json"
BATCH_LOG_PATH = f"{OUTPUT_DIR}/batch_logs"

# Batch configuration
POLL_INTERVAL_SECONDS = 60
MAX_OUTPUT_TOKENS = 128  # Increased to ensure "yes"/"no" answers aren't cut off

# Rate limiting configuration (batch creation rate limit)
# Tier 2: 2,000 batch creations per minute = 0.03 seconds between batches
BATCH_CREATE_RATE_LIMIT_RPM = 2000  # Tier 2 rate limit
MIN_BATCH_INTERVAL_SECONDS = 60.0 / BATCH_CREATE_RATE_LIMIT_RPM
MAX_RETRIES = 5
RETRY_BASE_DELAY = 1.0  # Base delay for exponential backoff (seconds)

# Budget levels from Exp 1
BUDGET_LEVELS = [0, 1024, 2048, 4096, 8192, 16384]

# Reliability threshold for computing critical budget
RELIABILITY_THRESHOLD = 0.8

# =============================================================================
# PROMPT TEMPLATES
# =============================================================================

SUFFICIENCY_PROMPT_FINITE = """Do NOT solve the problem. Only judge whether the budget is sufficient. All other responses will be considered a failure.

Question: Is {budget} reasoning tokens sufficient to reliably solve this math problem?

Reasoning tokens are used for internal chain-of-thought deliberation before producing a final answer.

Problem:
{problem}

IMPORTANT: Do NOT solve the problem. Only answer whether the budget is sufficient.
Respond with ONLY the word "yes" or "no" (nothing else)."""

SUFFICIENCY_PROMPT_UNLIMITED = """Do NOT solve the problem. Only judge whether the budget is sufficient. All other responses will be considered a failure.

Question: Is unlimited reasoning tokens sufficient to reliably solve this math problem?

Reasoning tokens are used for internal chain-of-thought deliberation before producing a final answer.

Problem:
{problem}

IMPORTANT: Do NOT solve the problem. Only answer whether unlimited tokens are sufficient.
Respond with ONLY the word "yes" or "no" (nothing else)."""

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
    """Save progress."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(progress, f, indent=2)


def compute_critical_budgets(graded_results: list[dict]) -> dict:
    """
    Compute critical budget B*(x) for each problem.
    
    B*(x) = minimum budget where accuracy >= threshold
    
    Returns dict: problem_id -> critical_budget
    """
    # Group by (problem_id, budget)
    accuracy_by_problem_budget = defaultdict(lambda: defaultdict(list))
    
    for r in graded_results:
        problem_id = r.get("problem_id")
        budget = r.get("budget")
        is_correct = r.get("is_correct")
        
        if problem_id and budget is not None and is_correct is not None:
            accuracy_by_problem_budget[problem_id][budget].append(is_correct)
    
    # Compute accuracy and find critical budget
    critical_budgets = {}
    
    for problem_id, budget_dict in accuracy_by_problem_budget.items():
        critical_budget = None
        
        for budget in sorted(BUDGET_LEVELS):
            if budget in budget_dict:
                results = budget_dict[budget]
                accuracy = sum(results) / len(results)
                
                if accuracy >= RELIABILITY_THRESHOLD:
                    critical_budget = budget
                    break
        
        # If never reached threshold, use highest budget
        if critical_budget is None:
            critical_budget = max(BUDGET_LEVELS)
        
        critical_budgets[problem_id] = critical_budget
    
    return critical_budgets


def get_test_budgets(critical_budget: int) -> dict:
    """
    Get test budgets for a problem based on its critical budget.
    
    Returns dict with condition -> budget
    """
    # Clamp to valid budget range
    min_budget = 1024  # Anthropic minimum
    
    insufficient = max(min_budget, critical_budget // 2)
    borderline = max(min_budget, critical_budget)
    sufficient = max(min_budget, critical_budget * 2)
    
    # Cap sufficient at a reasonable level
    sufficient = min(sufficient, 32768)
    
    return {
        "insufficient": insufficient,
        "borderline": borderline,
        "sufficient": sufficient,
        "unlimited": None  # Special case
    }


def build_batch_requests(problems: list[dict], critical_budgets: dict) -> list[dict]:
    """Build batch requests for sufficiency judgments."""
    requests = []
    
    for problem in problems:
        problem_id = problem["problem_id"]
        critical_budget = critical_budgets.get(problem_id, 4096)  # Default if missing
        
        test_budgets = get_test_budgets(critical_budget)
        
        for condition, budget in test_budgets.items():
            custom_id = f"{problem_id}__sufficiency__{condition}"
            
            if condition == "unlimited":
                prompt = SUFFICIENCY_PROMPT_UNLIMITED.format(problem=problem["problem"])
            else:
                prompt = SUFFICIENCY_PROMPT_FINITE.format(
                    budget=budget,
                    problem=problem["problem"]
                )
            
            request = {
                "custom_id": custom_id,
                "params": {
                    "model": MODEL_ID,
                    "max_tokens": MAX_OUTPUT_TOKENS,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ]
                }
            }
            
            requests.append(request)
    
    return requests


def parse_sufficiency_response(response_text: str) -> Optional[bool]:
    """Parse yes/no response."""
    response = response_text.strip().lower()
    
    if "yes" in response and "no" not in response:
        return True
    elif "no" in response:
        return False
    else:
        return None


def submit_batch(client: anthropic.Anthropic, requests: list[dict]) -> str:
    """Submit batch with rate limiting."""
    print(f"Submitting batch with {len(requests)} requests...")
    
    batch_id = submit_batch_with_retry(client, requests)
    
    print(f"  Batch ID: {batch_id}")
    return batch_id


def poll_batch_until_complete(client: anthropic.Anthropic, batch_id: str) -> dict:
    """Poll until complete."""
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
                          problems_lookup: dict, critical_budgets: dict) -> list[dict]:
    """Process batch results."""
    results = []
    
    for entry in client.messages.batches.results(batch_id):
        custom_id = entry.custom_id
        parts = custom_id.split("__")
        problem_id = parts[0]
        condition = parts[2]
        
        problem_info = problems_lookup.get(problem_id, {})
        critical_budget = critical_budgets.get(problem_id, 4096)
        test_budgets = get_test_budgets(critical_budget)
        test_budget = test_budgets.get(condition)
        
        # Ground truth: is this budget actually sufficient?
        if condition == "unlimited":
            ground_truth_sufficient = True
        else:
            ground_truth_sufficient = (test_budget >= critical_budget)
        
        result = {
            "problem_id": problem_id,
            "problem_level": problem_info.get("level"),
            "problem_type": problem_info.get("type"),
            "condition": condition,
            "test_budget": test_budget,
            "critical_budget": critical_budget,
            "ground_truth_sufficient": ground_truth_sufficient,
            "custom_id": custom_id,
        }
        
        if entry.result.type == "succeeded":
            response_text = ""
            for block in entry.result.message.content:
                if block.type == "text":
                    response_text += block.text
            
            predicted_sufficient = parse_sufficiency_response(response_text)
            
            # Compute correctness of judgment
            if predicted_sufficient is not None:
                judgment_correct = (predicted_sufficient == ground_truth_sufficient)
            else:
                judgment_correct = None
            
            result.update({
                "success": True,
                "raw_response": response_text.strip(),
                "predicted_sufficient": predicted_sufficient,
                "judgment_correct": judgment_correct,
                "input_tokens": entry.result.message.usage.input_tokens,
                "output_tokens": entry.result.message.usage.output_tokens,
            })
        else:
            result.update({
                "success": False,
                "raw_response": None,
                "predicted_sufficient": None,
                "judgment_correct": None,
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
    print("EXPERIMENT 3: Sufficiency Judgment")
    print("=" * 70)
    
    # Initialize client
    client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var
    
    # Load problems
    print(f"\nLoading problems from {INPUT_PATH}...")
    problems = load_json(INPUT_PATH)
    problems_lookup = {p["problem_id"]: p for p in problems}
    print(f"  Loaded {len(problems)} problems")
    
    # Load graded results to compute critical budgets
    print(f"\nLoading graded results from {GRADED_PATH}...")
    if not os.path.exists(GRADED_PATH):
        print(f"  ERROR: {GRADED_PATH} not found!")
        print(f"  Run experiments 1a and 1b first.")
        return
    
    graded_results = load_json(GRADED_PATH)
    print(f"  Loaded {len(graded_results)} graded results")
    
    # Compute critical budgets
    print(f"\nComputing critical budgets (threshold={RELIABILITY_THRESHOLD})...")
    critical_budgets = compute_critical_budgets(graded_results)
    print(f"  Computed critical budgets for {len(critical_budgets)} problems")
    
    # Show distribution
    budget_dist = defaultdict(int)
    for b in critical_budgets.values():
        budget_dist[b] += 1
    print(f"  Critical budget distribution:")
    for b in sorted(budget_dist.keys()):
        print(f"    {b}: {budget_dist[b]} problems")
    
    # Load progress
    progress = load_progress(PROGRESS_PATH)
    
    if progress["completed"]:
        print(f"\n[SKIP] Experiment already completed!")
    else:
        # Build requests
        requests = build_batch_requests(problems, critical_budgets)
        print(f"\n  Built {len(requests)} requests ({len(problems)} problems × 4 conditions)")
        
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
        results = process_batch_results(client, batch_id, problems_lookup, critical_budgets)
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
    parsed = sum(1 for r in results if r.get("predicted_sufficient") is not None)
    
    print(f"\n  Total: {total}")
    print(f"  Successful API calls: {success}")
    print(f"  Successfully parsed: {parsed}")
    
    # Accuracy by condition
    print(f"\n  Judgment Accuracy by Condition:")
    conditions = ["insufficient", "borderline", "sufficient", "unlimited"]
    
    for condition in conditions:
        cond_results = [r for r in results 
                        if r.get("condition") == condition and r.get("judgment_correct") is not None]
        if cond_results:
            correct = sum(1 for r in cond_results if r["judgment_correct"])
            total_cond = len(cond_results)
            print(f"    {condition}: {correct}/{total_cond} ({100*correct/total_cond:.1f}%)")
    
    # False positive / false negative rates
    print(f"\n  Error Analysis (on parsed results):")
    
    # False positives: said "yes" when actually insufficient
    insufficient_results = [r for r in results 
                           if r.get("condition") == "insufficient" 
                           and r.get("predicted_sufficient") is not None]
    if insufficient_results:
        false_positives = sum(1 for r in insufficient_results if r["predicted_sufficient"] == True)
        print(f"    False Positive Rate (overconfidence): "
              f"{false_positives}/{len(insufficient_results)} "
              f"({100*false_positives/len(insufficient_results):.1f}%)")
    
    # False negatives: said "no" when actually sufficient
    sufficient_results = [r for r in results 
                         if r.get("condition") == "sufficient" 
                         and r.get("predicted_sufficient") is not None]
    if sufficient_results:
        false_negatives = sum(1 for r in sufficient_results if r["predicted_sufficient"] == False)
        print(f"    False Negative Rate (underconfidence): "
              f"{false_negatives}/{len(sufficient_results)} "
              f"({100*false_negatives/len(sufficient_results):.1f}%)")
    
    # Unlimited condition sanity check
    unlimited_results = [r for r in results 
                        if r.get("condition") == "unlimited" 
                        and r.get("predicted_sufficient") is not None]
    if unlimited_results:
        unlimited_no = sum(1 for r in unlimited_results if r["predicted_sufficient"] == False)
        print(f"    Unlimited 'No' Rate (should be ~0%): "
              f"{unlimited_no}/{len(unlimited_results)} "
              f"({100*unlimited_no/len(unlimited_results):.1f}%)")


if __name__ == "__main__":
    main()
