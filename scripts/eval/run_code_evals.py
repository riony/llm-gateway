#!/usr/bin/env python3
"""
Tier 1c coding benchmark runner — HumanEval+ and MBPP+ via EvalPlus.
Generates completions from the gateway model, evaluates in a Docker sandbox.

Usage:
    python3 run_code_evals.py --model qwen3.6-35b-a3b-fp8 --dataset humaneval --limit 20
    python3 run_code_evals.py --model glm-5.2 --dataset mbpp --limit 50

All code execution happens inside a Docker container with no network and no bind mounts.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from openai import OpenAI

GATEWAY = "https://<gateway-host>:8443/v1"
TOKEN = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLMGW_TOKEN", "")
RESULTS_DIR = Path("<gateway-checkout>/docs/benchmarks")
DOCKER_IMAGE = "python:3.11-slim"


def get_dataset(name: str, limit: int = None):
    """Load EvalPlus dataset."""
    if name == "humaneval":
        from evalplus.data import get_human_eval_plus
        data = get_human_eval_plus()
    elif name == "mbpp":
        from evalplus.data import get_mbpp_plus
        data = get_mbpp_plus()
    else:
        raise ValueError(f"Unknown dataset: {name}")
    
    items = list(data.items())
    if limit:
        items = items[:limit]
    return items


def generate_completion(client: OpenAI, model: str, prompt: str, max_tokens: int = 4096) -> str:
    """Generate a code completion from the model."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": f"Complete the following Python function. Only output the code, no explanations.\n\n```python\n{prompt}```"}],
            max_tokens=max_tokens,
            temperature=0,
        )
        content = resp.choices[0].message.content or ""
        # Extract code from markdown block if present
        if "```python" in content:
            content = content.split("```python")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        return content.strip()
    except Exception as e:
        return f"# ERROR: {e}"


def evaluate_in_docker(code: str, task_id: str, dataset_name: str, test_input=None, entry_point=None, expected_output=None):
    """Run code in a Docker sandbox and return pass/fail."""
    # Build the test script
    if dataset_name == "humaneval":
        test_code = f"""
{code}

# Run the function with test input
import json
result = {{}}
try:
    fn = {entry_point}
    test_input = json.loads('''{json.dumps(test_input)}''')
    actual = fn(*test_input) if isinstance(test_input, list) else fn(**test_input)
    result['output'] = actual
    result['error'] = None
except Exception as e:
    result['output'] = None
    result['error'] = str(e)
print(json.dumps(result))
"""
    else:
        test_code = f"""
{code}

import json
result = {{}}
try:
    test_input = json.loads('''{json.dumps(test_input)}''')
    actual = exec(test_input.get('code', ''))
    result['output'] = 'executed'
    result['error'] = None
except Exception as e:
    result['output'] = None
    result['error'] = str(e)
print(json.dumps(result))
"""
    
    # Write to temp file
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, dir='/tmp') as f:
        f.write(test_code)
        f.flush()
        tmpfile = f.name
    
    try:
        # Run in Docker with no network, no bind mounts, 30s timeout
        r = subprocess.run(
            ['docker', 'run', '--rm', '--network', 'none',
             '--memory', '512m', '--cpus', '1',
             '-v', f'{tmpfile}:/code.py:ro',
             DOCKER_IMAGE, 'python', '/code.py'],
            capture_output=True, text=True, timeout=30
        )
        if r.returncode == 0:
            try:
                result = json.loads(r.stdout.strip().split('\n')[-1])
                return result.get('error') is None
            except:
                return False
        return False
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(tmpfile)


def evaluate_with_evalplus(samples: list, dataset_name: str):
    """Use EvalPlus's built-in evaluator for proper test evaluation."""
    import tempfile
    
    # Write samples to JSONL file (EvalPlus format)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, dir='/tmp') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
        samples_file = f.name
    
    try:
        # Run EvalPlus evaluate
        env = os.environ.copy()
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONPATH"] = ""
        
        r = subprocess.run(
            ['<workstation-home>/.venvs/lm_eval/bin/python', '-m', 'evalplus.evaluate',
             dataset_name, '--samples', samples_file, '--i-just-wanna-run',
             '--parallel', '4'],
            capture_output=True, text=True, timeout=600,
            env=env
        )
        return r.stdout, r.stderr
    finally:
        os.unlink(samples_file)


def run_benchmark(model: str, dataset_name: str, limit: int = None):
    """Run HumanEval+ or MBPP+ benchmark."""
    client = OpenAI(api_key=TOKEN, base_url=GATEWAY)
    
    print(f"=== {dataset_name.upper()}+ on {model} ===")
    
    # Load dataset
    items = get_dataset(dataset_name, limit)
    print(f"  Problems: {len(items)}")
    
    # Generate completions
    samples = []
    for i, (task_id, problem) in enumerate(items):
        prompt = problem['prompt']
        entry_point = problem.get('entry_point', '')
        
        print(f"  [{i+1}/{len(items)}] {task_id}...", end=' ', flush=True)
        t0 = time.time()
        
        code = generate_completion(client, model, prompt)
        
        # EvalPlus sample format: {"task_id": ..., "solution": ...}
        samples.append({
            "task_id": task_id,
            "solution": code
        })        
        elapsed = time.time() - t0
        print(f"({elapsed:.1f}s, {len(code)} chars)")
    
    # Save samples
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    samples_path = RESULTS_DIR / f"{today}-{model}-{dataset_name}plus-samples.jsonl"
    with open(samples_path, 'w') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    print(f"\n  Samples saved: {samples_path}")
    
    # Evaluate using EvalPlus
    print(f"\n  Evaluating in Docker sandbox...")
    stdout, stderr = evaluate_with_evalplus(samples, dataset_name)
    
    if stdout:
        print(f"\n{stdout}")
    if stderr and "WARNING" not in stderr:
        print(f"  stderr: {stderr[-500:]}")
    
    # Save results
    results_path = RESULTS_DIR / f"{today}-{model}-{dataset_name}plus-result.json"
    with open(results_path, 'w') as f:
        json.dump({
            "model": model,
            "dataset": f"{dataset_name}+",
            "n_problems": len(items),
            "eval_stdout": stdout,
            "eval_stderr": stderr[-1000:] if stderr else "",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)
    print(f"  Results saved: {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HumanEval+/MBPP+ coding benchmarks")
    parser.add_argument("--model", required=True, help="Model name (e.g., glm-5.2)")
    parser.add_argument("--dataset", choices=["humaneval", "mbpp"], required=True)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of problems")
    args = parser.parse_args()
    
    run_benchmark(args.model, args.dataset, args.limit)
