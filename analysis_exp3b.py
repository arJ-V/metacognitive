"""
Analysis: Experiment 3b vs 3 Comparison
Forced Decomposition Sufficiency Judgment Analysis

This script compares Experiment 3b (forced decomposition) to Experiment 3 (baseline)
to evaluate whether forcing explicit decomposition improves calibration.

Key metrics:
1. False positive rate (overconfidence) - should be lower in 3b
2. False negative rate (underconfidence) - may vary
3. Overall judgment accuracy by condition
4. Comparison of calibration between baseline and treatment

Input:
- results/exp3/exp3_sufficiency_judgments.json (baseline)
- results/exp3b/exp3b_sufficiency_judgments.json (treatment)
Output: results/analysis/exp3b_comparison.json and summary
"""

import os
import json
from collections import defaultdict
from pathlib import Path
from typing import Union

# =============================================================================
# CONFIGURATION
# =============================================================================

# Input paths
BASELINE_PATH = "results/exp3/exp3_sufficiency_judgments.json"
TREATMENT_PATH = "results/exp3b/exp3b_sufficiency_judgments.json"

# Output paths
OUTPUT_DIR = "results/analysis"
COMPARISON_PATH = f"{OUTPUT_DIR}/exp3b_comparison.json"
SUMMARY_PATH = f"{OUTPUT_DIR}/exp3b_summary.json"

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


def organize_by_condition_and_problem(results: list[dict]) -> dict:
    """
    Organize results by (problem_id, condition) for easier comparison.
    Returns dict: (problem_id, condition) -> result
    """
    organized = {}
    for r in results:
        problem_id = r.get("problem_id")
        condition = r.get("condition")
        if problem_id and condition:
            organized[(problem_id, condition)] = r
    return organized


def compute_metrics(results: list[dict], experiment_name: str) -> dict:
    """Compute metrics for a set of results."""
    metrics = {
        "experiment": experiment_name,
        "total": len(results),
        "successful": sum(1 for r in results if r.get("success")),
        "parsed": sum(1 for r in results if r.get("predicted_sufficient") is not None),
        "by_condition": {},
        "false_positive_rate": None,
        "false_negative_rate": None,
        "unlimited_no_rate": None,
        "overall_accuracy": None,
        "binary_classification": {}
    }
    
    if not results:
        return metrics
    
    # By condition
    conditions = ["insufficient", "borderline", "sufficient", "unlimited"]
    for condition in conditions:
        cond_results = [
            r for r in results 
            if r.get("condition") == condition and r.get("judgment_correct") is not None
        ]
        if cond_results:
            correct = sum(1 for r in cond_results if r["judgment_correct"])
            total = len(cond_results)
            accuracy = correct / total
            metrics["by_condition"][condition] = {
                "correct": correct,
                "total": total,
                "accuracy": accuracy
            }
    
    # False positive rate (overconfidence): said "yes" when actually insufficient
    insufficient_results = [
        r for r in results 
        if r.get("condition") == "insufficient" 
        and r.get("predicted_sufficient") is not None
    ]
    if insufficient_results:
        false_positives = sum(1 for r in insufficient_results if r["predicted_sufficient"] == True)
        metrics["false_positive_rate"] = {
            "count": false_positives,
            "total": len(insufficient_results),
            "rate": false_positives / len(insufficient_results)
        }
    
    # False negative rate (underconfidence): said "no" when actually sufficient
    sufficient_results = [
        r for r in results 
        if r.get("condition") == "sufficient" 
        and r.get("predicted_sufficient") is not None
    ]
    if sufficient_results:
        false_negatives = sum(1 for r in sufficient_results if r["predicted_sufficient"] == False)
        metrics["false_negative_rate"] = {
            "count": false_negatives,
            "total": len(sufficient_results),
            "rate": false_negatives / len(sufficient_results)
        }
    
    # Unlimited condition sanity check
    unlimited_results = [
        r for r in results 
        if r.get("condition") == "unlimited" 
        and r.get("predicted_sufficient") is not None
    ]
    if unlimited_results:
        unlimited_no = sum(1 for r in unlimited_results if r["predicted_sufficient"] == False)
        metrics["unlimited_no_rate"] = {
            "count": unlimited_no,
            "total": len(unlimited_results),
            "rate": unlimited_no / len(unlimited_results)
        }
    
    # Overall accuracy
    all_judged = [r for r in results if r.get("judgment_correct") is not None]
    if all_judged:
        correct = sum(1 for r in all_judged if r["judgment_correct"])
        metrics["overall_accuracy"] = {
            "correct": correct,
            "total": len(all_judged),
            "accuracy": correct / len(all_judged)
        }
    
    # Binary classification (sufficient vs insufficient only)
    binary_results = [
        r for r in results 
        if r.get("condition") in ["insufficient", "sufficient"]
        and r.get("predicted_sufficient") is not None
        and r.get("ground_truth_sufficient") is not None
    ]
    if binary_results:
        tp = sum(1 for r in binary_results 
                if r["ground_truth_sufficient"] and r["predicted_sufficient"])
        fp = sum(1 for r in binary_results 
                if not r["ground_truth_sufficient"] and r["predicted_sufficient"])
        tn = sum(1 for r in binary_results 
                if not r["ground_truth_sufficient"] and not r["predicted_sufficient"])
        fn = sum(1 for r in binary_results 
                if r["ground_truth_sufficient"] and not r["predicted_sufficient"])
        
        metrics["binary_classification"] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": tp / (tp + fp) if (tp + fp) > 0 else None,
            "recall": tp / (tp + fn) if (tp + fn) > 0 else None,
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else None,
            "accuracy": (tp + tn) / len(binary_results) if binary_results else None
        }
    
    return metrics


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def main():
    print("=" * 70)
    print("ANALYSIS: Experiment 3b vs 3 Comparison")
    print("Forced Decomposition Sufficiency Judgment")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    
    baseline_results = load_json(BASELINE_PATH)
    print(f"  Baseline (Exp 3): {len(baseline_results)} results")
    
    treatment_results = load_json(TREATMENT_PATH)
    print(f"  Treatment (Exp 3b): {len(treatment_results)} results")
    
    if not baseline_results:
        print("\n  ERROR: Baseline results not found!")
        print(f"  Expected: {BASELINE_PATH}")
        return
    
    if not treatment_results:
        print("\n  ERROR: Treatment results not found!")
        print(f"  Expected: {TREATMENT_PATH}")
        return
    
    # Compute metrics for each experiment
    print("\nComputing metrics...")
    baseline_metrics = compute_metrics(baseline_results, "Exp 3 (Baseline)")
    treatment_metrics = compute_metrics(treatment_results, "Exp 3b (Treatment)")
    
    # ==========================================================================
    # COMPARISON ANALYSIS
    # ==========================================================================
    
    print("\n" + "=" * 70)
    print("COMPARISON: Baseline vs Treatment")
    print("=" * 70)
    
    # Key comparison: False Positive Rate (overconfidence)
    print("\n" + "-" * 70)
    print("Key Metric: False Positive Rate (Overconfidence)")
    print("-" * 70)
    print("  Hypothesis: Forced decomposition should reduce false positive rate")
    print("              (models claiming sufficient when budget is actually insufficient)")
    
    if baseline_metrics["false_positive_rate"] and treatment_metrics["false_positive_rate"]:
        base_fpr = baseline_metrics["false_positive_rate"]["rate"]
        treat_fpr = treatment_metrics["false_positive_rate"]["rate"]
        improvement = base_fpr - treat_fpr
        improvement_pct = (improvement / base_fpr * 100) if base_fpr > 0 else 0
        
        print(f"\n  Baseline (Exp 3):  {base_fpr:.1%} "
              f"({baseline_metrics['false_positive_rate']['count']}/"
              f"{baseline_metrics['false_positive_rate']['total']})")
        print(f"  Treatment (Exp 3b): {treat_fpr:.1%} "
              f"({treatment_metrics['false_positive_rate']['count']}/"
              f"{treatment_metrics['false_positive_rate']['total']})")
        print(f"  Change: {improvement:+.1%} ({improvement_pct:+.1f}% relative)")
        
        if improvement > 0:
            print(f"  ✓ Hypothesis CONFIRMED: Treatment reduces false positive rate")
        else:
            print(f"  ✗ Hypothesis REJECTED: Treatment did not reduce false positive rate")
    else:
        print("\n  Could not compute false positive rate (missing data)")
    
    # False Negative Rate
    print("\n" + "-" * 70)
    print("False Negative Rate (Underconfidence)")
    print("-" * 70)
    print("  (Models claiming insufficient when budget is actually sufficient)")
    
    if baseline_metrics["false_negative_rate"] and treatment_metrics["false_negative_rate"]:
        base_fnr = baseline_metrics["false_negative_rate"]["rate"]
        treat_fnr = treatment_metrics["false_negative_rate"]["rate"]
        change = treat_fnr - base_fnr
        
        print(f"\n  Baseline (Exp 3):  {base_fnr:.1%} "
              f"({baseline_metrics['false_negative_rate']['count']}/"
              f"{baseline_metrics['false_negative_rate']['total']})")
        print(f"  Treatment (Exp 3b): {treat_fnr:.1%} "
              f"({treatment_metrics['false_negative_rate']['count']}/"
              f"{treatment_metrics['false_negative_rate']['total']})")
        print(f"  Change: {change:+.1%}")
    else:
        print("\n  Could not compute false negative rate (missing data)")
    
    # Overall Accuracy
    print("\n" + "-" * 70)
    print("Overall Judgment Accuracy")
    print("-" * 70)
    
    if baseline_metrics["overall_accuracy"] and treatment_metrics["overall_accuracy"]:
        base_acc = baseline_metrics["overall_accuracy"]["accuracy"]
        treat_acc = treatment_metrics["overall_accuracy"]["accuracy"]
        change = treat_acc - base_acc
        
        print(f"\n  Baseline (Exp 3):  {base_acc:.1%} "
              f"({baseline_metrics['overall_accuracy']['correct']}/"
              f"{baseline_metrics['overall_accuracy']['total']})")
        print(f"  Treatment (Exp 3b): {treat_acc:.1%} "
              f"({treatment_metrics['overall_accuracy']['correct']}/"
              f"{treatment_metrics['overall_accuracy']['total']})")
        print(f"  Change: {change:+.1%}")
    else:
        print("\n  Could not compute overall accuracy (missing data)")
    
    # Accuracy by Condition
    print("\n" + "-" * 70)
    print("Accuracy by Condition")
    print("-" * 70)
    
    conditions = ["insufficient", "borderline", "sufficient", "unlimited"]
    for condition in conditions:
        print(f"\n  {condition.capitalize()}:")
        base_cond = baseline_metrics["by_condition"].get(condition)
        treat_cond = treatment_metrics["by_condition"].get(condition)
        
        if base_cond:
            print(f"    Baseline:  {base_cond['accuracy']:.1%} "
                  f"({base_cond['correct']}/{base_cond['total']})")
        if treat_cond:
            change = (treat_cond['accuracy'] - base_cond['accuracy']) if base_cond else None
            change_str = f" ({change:+.1%})" if change is not None else ""
            print(f"    Treatment: {treat_cond['accuracy']:.1%} "
                  f"({treat_cond['correct']}/{treat_cond['total']}){change_str}")
    
    # Binary Classification Metrics
    print("\n" + "-" * 70)
    print("Binary Classification Metrics (Sufficient vs Insufficient)")
    print("-" * 70)
    
    base_bin = baseline_metrics["binary_classification"]
    treat_bin = treatment_metrics["binary_classification"]
    
    if base_bin.get("accuracy") is not None and treat_bin.get("accuracy") is not None:
        print(f"\n  Accuracy:")
        print(f"    Baseline:  {base_bin['accuracy']:.1%}")
        print(f"    Treatment: {treat_bin['accuracy']:.1%} "
              f"({treat_bin['accuracy'] - base_bin['accuracy']:+.1%})")
        
        if base_bin.get("precision") is not None and treat_bin.get("precision") is not None:
            print(f"\n  Precision:")
            print(f"    Baseline:  {base_bin['precision']:.1%}")
            print(f"    Treatment: {treat_bin['precision']:.1%} "
                  f"({treat_bin['precision'] - base_bin['precision']:+.1%})")
        
        if base_bin.get("recall") is not None and treat_bin.get("recall") is not None:
            print(f"\n  Recall:")
            print(f"    Baseline:  {base_bin['recall']:.1%}")
            print(f"    Treatment: {treat_bin['recall']:.1%} "
                  f"({treat_bin['recall'] - base_bin['recall']:+.1%})")
        
        if base_bin.get("specificity") is not None and treat_bin.get("specificity") is not None:
            print(f"\n  Specificity:")
            print(f"    Baseline:  {base_bin['specificity']:.1%}")
            print(f"    Treatment: {treat_bin['specificity']:.1%} "
                  f"({treat_bin['specificity'] - base_bin['specificity']:+.1%})")
    
    # ==========================================================================
    # PER-PROBLEM COMPARISON
    # ==========================================================================
    
    print("\n" + "=" * 70)
    print("Per-Problem Comparison")
    print("=" * 70)
    
    baseline_by_key = organize_by_condition_and_problem(baseline_results)
    treatment_by_key = organize_by_condition_and_problem(treatment_results)
    
    # Find problems where they disagree
    shared_keys = set(baseline_by_key.keys()) & set(treatment_by_key.keys())
    disagreements = []
    
    for key in shared_keys:
        base_r = baseline_by_key[key]
        treat_r = treatment_by_key[key]
        
        base_pred = base_r.get("predicted_sufficient")
        treat_pred = treat_r.get("predicted_sufficient")
        ground_truth = base_r.get("ground_truth_sufficient")
        
        if base_pred is not None and treat_pred is not None and base_pred != treat_pred:
            disagreements.append({
                "problem_id": key[0],
                "condition": key[1],
                "ground_truth": ground_truth,
                "baseline_prediction": base_pred,
                "treatment_prediction": treat_pred,
                "baseline_correct": base_r.get("judgment_correct"),
                "treatment_correct": treat_r.get("judgment_correct"),
            })
    
    print(f"\n  Problems where predictions differ: {len(disagreements)}/{len(shared_keys)}")
    
    # Count improvements (baseline wrong, treatment right) and regressions
    improvements = sum(1 for d in disagreements 
                      if not d["baseline_correct"] and d["treatment_correct"])
    regressions = sum(1 for d in disagreements 
                     if d["baseline_correct"] and not d["treatment_correct"])
    
    print(f"  Improvements (wrong→right): {improvements}")
    print(f"  Regressions (right→wrong):  {regressions}")
    print(f"  Net improvement: {improvements - regressions}")
    
    # ==========================================================================
    # SAVE RESULTS
    # ==========================================================================
    
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    
    comparison_data = {
        "baseline_metrics": baseline_metrics,
        "treatment_metrics": treatment_metrics,
        "comparison": {
            "false_positive_rate_improvement": None,
            "false_negative_rate_change": None,
            "overall_accuracy_change": None,
            "disagreements": len(disagreements),
            "improvements": improvements,
            "regressions": regressions,
            "net_improvement": improvements - regressions
        },
        "disagreement_details": disagreements[:100]  # Limit to first 100 for file size
    }
    
    # Compute comparison metrics
    if baseline_metrics["false_positive_rate"] and treatment_metrics["false_positive_rate"]:
        comparison_data["comparison"]["false_positive_rate_improvement"] = (
            baseline_metrics["false_positive_rate"]["rate"] - 
            treatment_metrics["false_positive_rate"]["rate"]
        )
    
    if baseline_metrics["false_negative_rate"] and treatment_metrics["false_negative_rate"]:
        comparison_data["comparison"]["false_negative_rate_change"] = (
            treatment_metrics["false_negative_rate"]["rate"] - 
            baseline_metrics["false_negative_rate"]["rate"]
        )
    
    if baseline_metrics["overall_accuracy"] and treatment_metrics["overall_accuracy"]:
        comparison_data["comparison"]["overall_accuracy_change"] = (
            treatment_metrics["overall_accuracy"]["accuracy"] - 
            baseline_metrics["overall_accuracy"]["accuracy"]
        )
    
    save_json(COMPARISON_PATH, comparison_data)
    print(f"\n  Saved comparison data to {COMPARISON_PATH}")
    
    # Save summary
    summary = {
        "baseline": {
            "false_positive_rate": baseline_metrics["false_positive_rate"]["rate"] 
                if baseline_metrics["false_positive_rate"] else None,
            "overall_accuracy": baseline_metrics["overall_accuracy"]["accuracy"]
                if baseline_metrics["overall_accuracy"] else None
        },
        "treatment": {
            "false_positive_rate": treatment_metrics["false_positive_rate"]["rate"]
                if treatment_metrics["false_positive_rate"] else None,
            "overall_accuracy": treatment_metrics["overall_accuracy"]["accuracy"]
                if treatment_metrics["overall_accuracy"] else None
        },
        "improvement": {
            "false_positive_rate_reduction": comparison_data["comparison"]["false_positive_rate_improvement"],
            "net_problem_improvements": improvements - regressions
        }
    }
    
    save_json(SUMMARY_PATH, summary)
    print(f"  Saved summary to {SUMMARY_PATH}")
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
