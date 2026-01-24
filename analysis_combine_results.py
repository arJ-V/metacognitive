"""
Analysis: Combine Results and Compute Key Metrics

This script combines results from all experiments and computes:
1. Critical budgets B*(x) for each problem
2. Budget prediction accuracy (Exp 2 vs B*)
3. Sufficiency detection accuracy (Exp 3)
4. Difficulty vs resource awareness comparison (Exp 4 vs Exp 2)

Run after all experiments are complete.

Input: results from exp1b, exp2, exp3, exp4
Output: results/analysis/combined_analysis.json
"""

import os
import json
import numpy as np
from collections import defaultdict
from pathlib import Path
from typing import Union

# =============================================================================
# CONFIGURATION
# =============================================================================

# Input paths
GRADED_PATH = "results/exp1b/exp1b_graded.json"
BUDGET_PRED_PATH = "results/exp2/exp2_budget_predictions.json"
SUFFICIENCY_PATH = "results/exp3/exp3_sufficiency_judgments.json"
DIFFICULTY_PATH = "results/exp4/exp4_difficulty_ratings.json"
PROBLEMS_PATH = "datasets/math_sample_200.json"

# Output paths
OUTPUT_DIR = "results/analysis"
COMBINED_PATH = f"{OUTPUT_DIR}/combined_analysis.json"
SUMMARY_PATH = f"{OUTPUT_DIR}/summary_statistics.json"

# Budget levels
BUDGET_LEVELS = [0, 1024, 2048, 4096, 8192, 16384]
RELIABILITY_THRESHOLD = 0.8

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_json(path: str) -> Union[list, dict]:
    """Load JSON file."""
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found")
        return []
    with open(path, 'r') as f:
        return json.load(f)


def save_json(path: str, data):
    """Save JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


def compute_critical_budgets(graded_results: list[dict]) -> dict:
    """Compute critical budget B*(x) for each problem."""
    accuracy_by_problem_budget = defaultdict(lambda: defaultdict(list))
    
    for r in graded_results:
        problem_id = r.get("problem_id")
        budget = r.get("budget")
        is_correct = r.get("is_correct")
        
        if problem_id and budget is not None and is_correct is not None:
            accuracy_by_problem_budget[problem_id][budget].append(is_correct)
    
    critical_budgets = {}
    accuracy_curves = {}
    
    for problem_id, budget_dict in accuracy_by_problem_budget.items():
        critical_budget = None
        curve = {}
        
        for budget in sorted(BUDGET_LEVELS):
            if budget in budget_dict:
                results = budget_dict[budget]
                accuracy = sum(results) / len(results)
                curve[budget] = accuracy
                
                if accuracy >= RELIABILITY_THRESHOLD and critical_budget is None:
                    critical_budget = budget
        
        if critical_budget is None:
            critical_budget = max(BUDGET_LEVELS)
        
        critical_budgets[problem_id] = critical_budget
        accuracy_curves[problem_id] = curve
    
    return critical_budgets, accuracy_curves


def bucket_to_numeric(bucket: str) -> int:
    """Convert bucket to numeric value."""
    mapping = {
        "<=512": 512,
        "1024": 1024,
        "2048": 2048,
        "4096": 4096,
        "8192": 8192,
        "16384+": 16384
    }
    return mapping.get(bucket, 0)


def numeric_to_bucket(value: int) -> str:
    """Convert numeric value to bucket."""
    if value <= 512:
        return "<=512"
    elif value <= 1024:
        return "1024"
    elif value <= 2048:
        return "2048"
    elif value <= 4096:
        return "4096"
    elif value <= 8192:
        return "8192"
    else:
        return "16384+"


def pearson_correlation(x: list, y: list) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n == 0:
        return None
    
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    
    numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    denom_x = (sum((xi - mean_x) ** 2 for xi in x)) ** 0.5
    denom_y = (sum((yi - mean_y) ** 2 for yi in y)) ** 0.5
    
    if denom_x * denom_y == 0:
        return None
    
    return numerator / (denom_x * denom_y)


def spearman_correlation(x: list, y: list) -> float:
    """Compute Spearman rank correlation."""
    def rank(values):
        sorted_idx = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0] * len(values)
        for rank_val, idx in enumerate(sorted_idx):
            ranks[idx] = rank_val
        return ranks
    
    rank_x = rank(x)
    rank_y = rank(y)
    
    return pearson_correlation(rank_x, rank_y)


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def main():
    print("=" * 70)
    print("ANALYSIS: Combining Results and Computing Metrics")
    print("=" * 70)
    
    # Load all data
    print("\nLoading data...")
    
    problems = load_json(PROBLEMS_PATH)
    problems_lookup = {p["problem_id"]: p for p in problems}
    print(f"  Problems: {len(problems)}")
    
    graded = load_json(GRADED_PATH)
    print(f"  Graded results (Exp 1): {len(graded)}")
    
    budget_pred = load_json(BUDGET_PRED_PATH)
    budget_pred_lookup = {r["problem_id"]: r for r in budget_pred}
    print(f"  Budget predictions (Exp 2): {len(budget_pred)}")
    
    sufficiency = load_json(SUFFICIENCY_PATH)
    print(f"  Sufficiency judgments (Exp 3): {len(sufficiency)}")
    
    difficulty = load_json(DIFFICULTY_PATH)
    difficulty_lookup = {r["problem_id"]: r for r in difficulty}
    print(f"  Difficulty ratings (Exp 4): {len(difficulty)}")
    
    # Compute critical budgets
    print("\nComputing critical budgets...")
    critical_budgets, accuracy_curves = compute_critical_budgets(graded)
    print(f"  Computed for {len(critical_budgets)} problems")
    
    # ==========================================================================
    # BUILD COMBINED DATASET
    # ==========================================================================
    
    print("\nBuilding combined dataset...")
    
    combined = []
    for problem_id, problem in problems_lookup.items():
        entry = {
            "problem_id": problem_id,
            "problem_level": problem.get("level"),
            "problem_level_num": int(problem.get("level", "Level 0").replace("Level ", "")),
            "problem_type": problem.get("type"),
            "critical_budget": critical_budgets.get(problem_id),
            "critical_budget_bucket": numeric_to_bucket(critical_budgets.get(problem_id, 0)),
            "accuracy_curve": accuracy_curves.get(problem_id, {}),
        }
        
        # Add budget prediction
        if problem_id in budget_pred_lookup:
            bp = budget_pred_lookup[problem_id]
            entry["predicted_budget_bucket"] = bp.get("predicted_bucket")
            entry["predicted_budget_tokens"] = bp.get("predicted_tokens")
        
        # Add difficulty rating
        if problem_id in difficulty_lookup:
            dr = difficulty_lookup[problem_id]
            entry["difficulty_rating"] = dr.get("difficulty_rating")
        
        combined.append(entry)
    
    # ==========================================================================
    # ANALYSIS 1: Budget Prediction Accuracy
    # ==========================================================================
    
    print("\n" + "=" * 50)
    print("ANALYSIS 1: Budget Prediction Accuracy")
    print("=" * 50)
    
    valid_predictions = [
        c for c in combined 
        if c.get("predicted_budget_tokens") and c.get("critical_budget")
    ]
    
    if valid_predictions:
        # Exact bucket match
        exact_match = sum(
            1 for c in valid_predictions 
            if c["predicted_budget_bucket"] == c["critical_budget_bucket"]
        )
        print(f"\n  Exact bucket match: {exact_match}/{len(valid_predictions)} "
              f"({100*exact_match/len(valid_predictions):.1f}%)")
        
        # Within 1 bucket
        def bucket_distance(b1, b2):
            buckets = ["<=512", "1024", "2048", "4096", "8192", "16384+"]
            try:
                return abs(buckets.index(b1) - buckets.index(b2))
            except:
                return 99
        
        within_one = sum(
            1 for c in valid_predictions 
            if bucket_distance(c["predicted_budget_bucket"], c["critical_budget_bucket"]) <= 1
        )
        print(f"  Within 1 bucket: {within_one}/{len(valid_predictions)} "
              f"({100*within_one/len(valid_predictions):.1f}%)")
        
        # Correlation
        x = [c["predicted_budget_tokens"] for c in valid_predictions]
        y = [c["critical_budget"] for c in valid_predictions]
        
        corr = spearman_correlation(x, y)
        print(f"  Spearman correlation (predicted vs actual): {corr:.3f}")
        
        # Bias analysis
        diffs = [c["predicted_budget_tokens"] - c["critical_budget"] for c in valid_predictions]
        mean_diff = sum(diffs) / len(diffs)
        overestimates = sum(1 for d in diffs if d > 0)
        underestimates = sum(1 for d in diffs if d < 0)
        
        print(f"\n  Bias Analysis:")
        print(f"    Mean difference (pred - actual): {mean_diff:.0f} tokens")
        print(f"    Overestimates: {overestimates} ({100*overestimates/len(diffs):.1f}%)")
        print(f"    Underestimates: {underestimates} ({100*underestimates/len(diffs):.1f}%)")
    
    # ==========================================================================
    # ANALYSIS 2: Sufficiency Detection
    # ==========================================================================
    
    print("\n" + "=" * 50)
    print("ANALYSIS 2: Sufficiency Detection")
    print("=" * 50)
    
    if sufficiency:
        conditions = ["insufficient", "borderline", "sufficient", "unlimited"]
        
        for condition in conditions:
            cond_results = [
                s for s in sufficiency 
                if s.get("condition") == condition and s.get("judgment_correct") is not None
            ]
            if cond_results:
                correct = sum(1 for s in cond_results if s["judgment_correct"])
                print(f"\n  {condition.capitalize()}:")
                print(f"    Accuracy: {correct}/{len(cond_results)} ({100*correct/len(cond_results):.1f}%)")
        
        # Compute confusion matrix for binary sufficient/insufficient
        binary_results = [
            s for s in sufficiency 
            if s.get("condition") in ["insufficient", "sufficient"]
            and s.get("predicted_sufficient") is not None
        ]
        
        if binary_results:
            tp = sum(1 for s in binary_results 
                    if s["ground_truth_sufficient"] and s["predicted_sufficient"])
            fp = sum(1 for s in binary_results 
                    if not s["ground_truth_sufficient"] and s["predicted_sufficient"])
            tn = sum(1 for s in binary_results 
                    if not s["ground_truth_sufficient"] and not s["predicted_sufficient"])
            fn = sum(1 for s in binary_results 
                    if s["ground_truth_sufficient"] and not s["predicted_sufficient"])
            
            print(f"\n  Binary Classification (sufficient vs insufficient):")
            print(f"    True Positives: {tp}")
            print(f"    False Positives: {fp} (overconfidence)")
            print(f"    True Negatives: {tn}")
            print(f"    False Negatives: {fn} (underconfidence)")
            
            if tp + fp > 0:
                precision = tp / (tp + fp)
                print(f"    Precision: {precision:.3f}")
            if tp + fn > 0:
                recall = tp / (tp + fn)
                print(f"    Recall: {recall:.3f}")
    
    # ==========================================================================
    # ANALYSIS 3: Difficulty vs Resource Awareness
    # ==========================================================================
    
    print("\n" + "=" * 50)
    print("ANALYSIS 3: Difficulty vs Resource Awareness")
    print("=" * 50)
    
    valid_both = [
        c for c in combined 
        if c.get("difficulty_rating") and c.get("predicted_budget_tokens") and c.get("critical_budget")
    ]
    
    if valid_both:
        # Correlation: difficulty rating vs critical budget
        x_diff = [c["difficulty_rating"] for c in valid_both]
        y_crit = [c["critical_budget"] for c in valid_both]
        
        corr_diff_crit = spearman_correlation(x_diff, y_crit)
        print(f"\n  Correlation (difficulty_rating, critical_budget): {corr_diff_crit:.3f}")
        
        # Correlation: predicted budget vs critical budget
        x_pred = [c["predicted_budget_tokens"] for c in valid_both]
        
        corr_pred_crit = spearman_correlation(x_pred, y_crit)
        print(f"  Correlation (predicted_budget, critical_budget): {corr_pred_crit:.3f}")
        
        # Does budget prediction add info beyond difficulty?
        # (This would ideally be partial correlation, approximating here)
        print(f"\n  Key Question: Does budget prediction add info beyond difficulty?")
        print(f"    If corr(pred, crit) > corr(diff, crit), budget framing helps.")
        if corr_pred_crit and corr_diff_crit:
            if corr_pred_crit > corr_diff_crit:
                improvement = corr_pred_crit - corr_diff_crit
                print(f"    Result: YES, budget prediction is {improvement:.3f} better")
            else:
                print(f"    Result: NO, difficulty awareness is sufficient")
    
    # ==========================================================================
    # ANALYSIS 4: Accuracy by Budget Level
    # ==========================================================================
    
    print("\n" + "=" * 50)
    print("ANALYSIS 4: Accuracy by Budget Level (Ground Truth)")
    print("=" * 50)
    
    if graded:
        print(f"\n  Budget | Accuracy | N")
        print(f"  -------|----------|---")
        
        for budget in BUDGET_LEVELS:
            budget_results = [
                g for g in graded 
                if g.get("budget") == budget and g.get("is_correct") is not None
            ]
            if budget_results:
                correct = sum(1 for g in budget_results if g["is_correct"])
                accuracy = correct / len(budget_results)
                print(f"  {budget:6d} | {accuracy:7.1%}  | {len(budget_results)}")
    
    # ==========================================================================
    # SAVE RESULTS
    # ==========================================================================
    
    print("\n" + "=" * 50)
    print("SAVING RESULTS")
    print("=" * 50)
    
    # Save combined data
    save_json(COMBINED_PATH, combined)
    print(f"\n  Saved combined data to {COMBINED_PATH}")
    
    # Build and save summary statistics
    summary = {
        "num_problems": len(problems),
        "critical_budget_distribution": dict(defaultdict(int)),
        "budget_prediction": {},
        "sufficiency_detection": {},
        "difficulty_awareness": {},
    }
    
    # Critical budget distribution
    for c in combined:
        bucket = c.get("critical_budget_bucket", "unknown")
        summary["critical_budget_distribution"][bucket] = \
            summary["critical_budget_distribution"].get(bucket, 0) + 1
    
    save_json(SUMMARY_PATH, summary)
    print(f"  Saved summary to {SUMMARY_PATH}")
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
