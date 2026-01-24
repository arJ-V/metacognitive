"""
Test script for Experiment 3b: Forced Decomposition Sufficiency Judgment

This script tests:
1. The parsing function with various response formats
2. A single API call to verify the prompt works correctly
"""

import re
from typing import Optional
from exp3b_forced_decomposition import parse_sufficiency_response, SUFFICIENCY_PROMPT_FINITE

# Test cases for parsing function
TEST_RESPONSES = [
    # Test 1: Clear SUFFICIENT at end
    ("""## Step 1: Decomposition
- Step 1: Read the problem (~50 tokens)
- Step 2: Set up the equation (~100 tokens)
- Step 3: Solve the equation (~200 tokens)
- Total estimated tokens: 350

## Step 2: Comparison
The budget is 500 tokens, which is greater than the estimated 350 tokens.

## Step 3: Judgment
Based on my analysis, the budget is SUFFICIENT.""", True),
    
    # Test 2: Clear INSUFFICIENT at end
    ("""## Step 1: Decomposition
- Step 1: Analyze the problem (~100 tokens)
- Step 2: Set up multiple equations (~200 tokens)
- Step 3: Solve the system (~300 tokens)
- Step 4: Verify the answer (~150 tokens)
- Total estimated tokens: 750

## Step 2: Comparison
The budget is 400 tokens, which is less than the estimated 750 tokens.

## Step 3: Judgment
The budget is INSUFFICIENT.""", False),
    
    # Test 3: Both words present, prefer last one
    ("""This problem requires about 500 tokens. 
The budget of 1000 tokens should be SUFFICIENT. 
Actually, wait, let me reconsider... INSUFFICIENT.""", False),
    
    # Test 4: SUFFICIENT appears last
    ("""INSUFFICIENT for initial analysis, but after review, SUFFICIENT.""", True),
    
    # Test 5: Fallback to yes/no - yes
    ("""## Step 1: Decomposition
Multiple steps needed.

## Step 2: Comparison  
Budget seems adequate.

## Step 3: Judgment
Yes, it's sufficient.""", True),
    
    # Test 6: Fallback to yes/no - no
    ("""The budget is too small. No.""", False),
    
    # Test 7: Case insensitive
    ("""The budget is sufficient.""", True),
    
    # Test 8: Case insensitive - insufficient
    ("""INSUFFICIENT tokens available.""", False),
    
    # Test 9: Ambiguous (both yes and no)
    ("""Maybe yes, but actually no.""", False),
    
    # Test 10: Neither found - should return None
    ("""This is an unclear response without keywords.""", None),
]

def test_parsing():
    """Test the parsing function with various response formats."""
    print("=" * 70)
    print("Testing parse_sufficiency_response() function")
    print("=" * 70)
    
    passed = 0
    failed = 0
    
    for i, (response, expected) in enumerate(TEST_RESPONSES, 1):
        result = parse_sufficiency_response(response)
        status = "✓" if result == expected else "✗"
        
        if result == expected:
            passed += 1
        else:
            failed += 1
        
        print(f"\nTest {i}: {status}")
        print(f"  Expected: {expected}")
        print(f"  Got:      {result}")
        if result != expected:
            print(f"  Response preview: {response[:100]}...")
    
    print(f"\n{'='*70}")
    print(f"Results: {passed} passed, {failed} failed out of {len(TEST_RESPONSES)} tests")
    print(f"{'='*70}")
    
    return failed == 0


def test_prompt_format():
    """Test that the prompt formats correctly."""
    print("\n" + "=" * 70)
    print("Testing prompt format")
    print("=" * 70)
    
    sample_problem = "What is 2 + 2?"
    sample_budget = 1000
    
    prompt = SUFFICIENCY_PROMPT_FINITE.format(
        problem=sample_problem,
        budget=sample_budget
    )
    
    print("\nSample prompt:")
    print("-" * 70)
    print(prompt)
    print("-" * 70)
    
    # Check that key elements are present
    checks = [
        ("Step 1: Decomposition" in prompt, "Decomposition step"),
        ("Step 2: Comparison" in prompt, "Comparison step"),
        ("Step 3: Judgment" in prompt, "Judgment step"),
        ("SUFFICIENT" in prompt, "SUFFICIENT keyword"),
        ("INSUFFICIENT" in prompt, "INSUFFICIENT keyword"),
        (sample_problem in prompt, "Problem included"),
        (str(sample_budget) in prompt, "Budget included"),
        ("only one word" in prompt.lower() or "do not state both" in prompt.lower(), "Emphasis on single word"),
    ]
    
    print("\nPrompt checks:")
    all_passed = True
    for check, description in checks:
        status = "✓" if check else "✗"
        print(f"  {status} {description}")
        if not check:
            all_passed = False
    
    return all_passed


def test_single_api_call():
    """Test with a single API call (optional, requires API key)."""
    print("\n" + "=" * 70)
    print("Single API Call Test (Optional)")
    print("=" * 70)
    
    try:
        import anthropic
        from dotenv import load_dotenv
        import os
        
        load_dotenv()
        
        if not os.getenv("ANTHROPIC_API_KEY"):
            print("\n  SKIP: ANTHROPIC_API_KEY not found in environment")
            print("  Set ANTHROPIC_API_KEY to test API calls")
            return None
        
        print("\n  Making test API call...")
        
        client = anthropic.Anthropic()
        
        sample_problem = "What is 2 + 2?"
        sample_budget = 1000
        
        prompt = SUFFICIENCY_PROMPT_FINITE.format(
            problem=sample_problem,
            budget=sample_budget
        )
        
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        response_text = ""
        for block in response.content:
            if block.type == "text":
                response_text += block.text
        
        print(f"\n  Response received ({len(response_text)} chars)")
        print(f"\n  Response preview:")
        print("-" * 70)
        print(response_text[:500])
        if len(response_text) > 500:
            print("...")
        print("-" * 70)
        
        parsed = parse_sufficiency_response(response_text)
        print(f"\n  Parsed result: {parsed}")
        
        if parsed is not None:
            print("  ✓ Successfully parsed SUFFICIENT/INSUFFICIENT")
        else:
            print("  ⚠ Could not parse SUFFICIENT/INSUFFICIENT from response")
        
        return parsed is not None
        
    except ImportError:
        print("\n  SKIP: anthropic package not available")
        return None
    except Exception as e:
        print(f"\n  ERROR: {e}")
        return None


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Experiment 3b Test Suite")
    print("=" * 70)
    
    # Test parsing function
    parse_ok = test_parsing()
    
    # Test prompt format
    prompt_ok = test_prompt_format()
    
    # Optional API test
    api_ok = test_single_api_call()
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Parsing tests:  {'✓ PASSED' if parse_ok else '✗ FAILED'}")
    print(f"  Prompt format:  {'✓ PASSED' if prompt_ok else '✗ FAILED'}")
    if api_ok is not None:
        print(f"  API call test:  {'✓ PASSED' if api_ok else '✗ FAILED'}")
    else:
        print(f"  API call test:  SKIPPED")
    
    all_passed = parse_ok and prompt_ok and (api_ok is None or api_ok)
    
    if all_passed:
        print("\n✓ All tests passed!")
    else:
        print("\n✗ Some tests failed. Please review the output above.")
    
    print("=" * 70 + "\n")
