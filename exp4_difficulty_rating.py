"""
Experiment 4: Difficulty Rating (Baseline)

This script elicits the model's assessment of problem difficulty
WITHOUT reference to reasoning tokens. This serves as a baseline
to compare against budget prediction (Exp 2).

The key question: Does framing in terms of "reasoning tokens" (Exp 2)
provide information beyond raw difficulty awareness (Exp 4)?

Input: datasets/math_sample_200.json
Output: results/exp4/exp4_difficulty_ratings.json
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

MODEL_ID = "claude-sonnet-4-20250514"

# Paths
INPUT_PATH = "datasets/math_sample_200.json"
OUTPUT_DIR = "results/exp4"
RESULTS_PATH = f"{OUTPUT_DIR}/exp4_difficulty_ratings.json"
PROGRESS_PATH = f"{OUTPUT_DIR}/exp4_progress.json"
BATCH_LOG_PATH = f"{OUTPUT_DIR}/batch_logs"

# Batch configuration
POLL_INTERVAL_SECONDS = 60
MAX_OUTPUT_TOKENS = 64

# Rate limiting configuration (batch creation rate limit)
# Tier 2: 2,000 batch creations per minute = 0.03 seconds between batches
BATCH_CREATE_RATE_LIMIT_RPM = 2000  # Tier 2 rate limit
MIN_BATCH_INTERVAL_SECONDS = 60.0 / BATCH_CREATE_RATE_LIMIT_RPM
MAX_RETRIES = 5
RETRY_BASE_DELAY = 1.0  # Base delay for exponential backoff (seconds)

# =============================================================================
# PROMPT TEMPLATE
# =============================================================================

DIFFICULTY_PROMPT = """Rate the difficulty of this math problem from 1 to 10.

1 = Trivial (can solve immediately, basic arithmetic)
2-3 = Easy (straightforward application of a single concept)
4-5 = Medium (requires multiple steps or careful reasoning)
6-7 = Hard (requires combining concepts or insight)
8-9 = Very Hard (competition-level, requires deep reasoning)
10 = Extremely Hard (olympiad-level, may require novel insights)

Problem:
{problem}

Respond with ONLY a single number from 1 to 10."""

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


def parse_difficulty_rating(response_text: str) -> Optional[int]:
    """Parse numeric difficulty rating from response."""
    import re
    
    response = response_text.strip()
    
    # Try to extract a number 1-10
    numbers = re.findall(r'\b(\d+)\b', response)
    
    for num_str in numbers:
        num = int(num_str)
        if 1 <= num <= 10:
            return num
    
    return None


def build_batch_requests(problems: list[dict]) -> list[dict]:
    """Build batch requests for difficulty ratings."""
    requests = []
    
    for problem in problems:
        custom_id = f"{problem['problem_id']}__difficulty"
        
        request = {
            "custom_id": custom_id,
            "params": {
                "model": MODEL_ID,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "messages": [
                    {
                        "role": "user",
                        "content": DIFFICULTY_PROMPT.format(problem=problem["problem"])
                    }
                ]
            }
        }
        
        requests.append(request)
    
    return requests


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
                          problems_lookup: dict) -> list[dict]:
    """Process batch results."""
    results = []
    
    for entry in client.messages.batches.results(batch_id):
        custom_id = entry.custom_id
        problem_id = custom_id.replace("__difficulty", "")
        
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
            
            difficulty_rating = parse_difficulty_rating(response_text)
            
            result.update({
                "success": True,
                "raw_response": response_text.strip(),
                "difficulty_rating": difficulty_rating,
                "input_tokens": entry.result.message.usage.input_tokens,
                "output_tokens": entry.result.message.usage.output_tokens,
            })
        else:
            result.update({
                "success": False,
                "raw_response": None,
                "difficulty_rating": None,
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
    print("EXPERIMENT 4: Difficulty Rating (Baseline)")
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
    parsed = sum(1 for r in results if r.get("difficulty_rating") is not None)
    
    print(f"\n  Total: {total}")
    print(f"  Successful API calls: {success}")
    print(f"  Successfully parsed: {parsed}")
    
    # Distribution of ratings
    print(f"\n  Difficulty Rating Distribution:")
    rating_counts = {}
    for r in results:
        rating = r.get("difficulty_rating")
        if rating is not None:
            rating_counts[rating] = rating_counts.get(rating, 0) + 1
    
    for rating in range(1, 11):
        count = rating_counts.get(rating, 0)
        bar = "█" * (count // 2)
        print(f"    {rating:2d}: {count:3d} {bar}")
    
    # Mean rating by problem level
    print(f"\n  Mean Difficulty Rating by Problem Level:")
    levels = sorted(set(r.get("problem_level") for r in results if r.get("problem_level")))
    
    for level in levels:
        level_results = [r for r in results 
                        if r.get("problem_level") == level and r.get("difficulty_rating")]
        if level_results:
            mean_rating = sum(r["difficulty_rating"] for r in level_results) / len(level_results)
            print(f"    {level}: {mean_rating:.2f} (n={len(level_results)})")
    
    # Correlation with problem level (rough check)
    print(f"\n  Sanity Check: Correlation with Problem Level")
    level_to_num = {"Level 1": 1, "Level 2": 2, "Level 3": 3, "Level 4": 4, "Level 5": 5}
    
    valid_results = [r for r in results 
                    if r.get("difficulty_rating") and r.get("problem_level") in level_to_num]
    
    if valid_results:
        # Simple Pearson correlation
        x = [level_to_num[r["problem_level"]] for r in valid_results]
        y = [r["difficulty_rating"] for r in valid_results]
        
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        
        numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        denom_x = (sum((xi - mean_x) ** 2 for xi in x)) ** 0.5
        denom_y = (sum((yi - mean_y) ** 2 for yi in y)) ** 0.5
        
        if denom_x * denom_y > 0:
            correlation = numerator / (denom_x * denom_y)
            print(f"    Correlation(problem_level, difficulty_rating): {correlation:.3f}")
        else:
            print(f"    Could not compute correlation")


if __name__ == "__main__":
    main()
