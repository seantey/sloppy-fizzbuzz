"""
Logging and Profiling Utilities

Provides profiling and logging infrastructure for RL fine-tuning.
See docs/openenv_architecture.md for detailed documentation.

Components:
- SimpleProfiler: Track reward vs model time per training step
- ProfilingCallback: HuggingFace Trainer integration for timing
- RewardLogger: Centralized reward logging with Parquet output
- log_completions_to_parquet: Per-step completion logging
"""

# Standard library
import os
import time
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass
from datetime import datetime

# Third-party
import pandas as pd
from transformers import TrainerCallback


# ============================================================================
# UTILITIES
# ============================================================================

def get_timestamp() -> str:
    """Return timestamp with milliseconds for detailed logging."""
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def should_report_step(step: int, report_every: int) -> bool:
    """Check if should report this step (report_every <= 0 means always)."""
    return report_every <= 0 or step % report_every == 0


def create_run_output_dir(base_dir: str = "outputs") -> str:
    """Create timestamped output directory for training run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"{base_dir}/run_{timestamp}"
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    print(f"Run output directory: {run_dir}")
    return run_dir


# ============================================================================
# PROFILING
# ============================================================================

@dataclass
class StepProfile:
    """Profile data for a single training step."""
    step: int
    timestamp: float
    reward_time: float = 0.0
    total_step_time: float = 0.0
    model_time: float = 0.0
    evaluation_time: float = 0.0
    component_time: float = 0.0


class SimpleProfiler:
    """Lightweight profiler tracking rewards vs model time per step."""
    
    def __init__(self, report_every: int = 1):
        self.report_every = report_every
        self.current_step: StepProfile = None
        self.completed_steps: List[StepProfile] = []
        self.step_start_time: float = None
    
    def start_step(self, step_num: int):
        """Mark start of training step."""
        self.step_start_time = time.perf_counter()
        self.current_step = StepProfile(step=step_num, timestamp=time.time())
    
    def record_reward_start(self):
        """Mark start of reward computation."""
        self.reward_start = time.perf_counter()
    
    def record_reward_end(self):
        """Mark end of reward computation."""
        if self.current_step and hasattr(self, 'reward_start'):
            self.current_step.reward_time = time.perf_counter() - self.reward_start
    
    def record_evaluation_time(self, elapsed: float):
        """Record time spent in evaluation."""
        if self.current_step:
            self.current_step.evaluation_time = elapsed
    
    def end_step(self):
        """Mark end of training step and compute totals."""
        if self.current_step and self.step_start_time:
            self.current_step.total_step_time = time.perf_counter() - self.step_start_time
            self.current_step.model_time = max(0,
                self.current_step.total_step_time - self.current_step.reward_time
            )
            self.current_step.component_time = max(0,
                self.current_step.reward_time - self.current_step.evaluation_time
            )
            self.completed_steps.append(self.current_step)
            self.current_step = None
    
    def get_summary(self) -> Dict:
        """Compute aggregate statistics."""
        if not self.completed_steps:
            return {}
        
        reward_times = [s.reward_time for s in self.completed_steps]
        model_times = [s.model_time for s in self.completed_steps]
        total_times = [s.total_step_time for s in self.completed_steps]
        
        reward_total = sum(reward_times)
        model_total = sum(model_times)
        overall_total = sum(total_times)
        
        return {
            "steps": len(self.completed_steps),
            "reward": {
                "mean": reward_total / len(reward_times),
                "total": reward_total,
                "percentage": 100 * reward_total / overall_total if overall_total > 0 else 0
            },
            "model": {
                "mean": model_total / len(model_times),
                "total": model_total,
                "percentage": 100 * model_total / overall_total if overall_total > 0 else 0
            },
            "total": {
                "mean": overall_total / len(total_times),
                "total": overall_total
            }
        }
    
    def print_summary(self):
        """Print concise profiling summary."""
        summary = self.get_summary()
        if not summary:
            print("No profiling data collected")
            return
        
        print("\nProfiling Summary:")
        print(f"  Steps: {summary['steps']}")
        print(f"  Rewards: {summary['reward']['mean']:.2f}s/step ({summary['reward']['percentage']:.0f}%)")
        print(f"  Model: {summary['model']['mean']:.2f}s/step ({summary['model']['percentage']:.0f}%)")
        print(f"  Total: {summary['total']['total']:.0f}s cumulative\n")
    
    def export_csv(self, filepath: str):
        """Export detailed data to CSV."""
        import csv
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'step', 'timestamp', 'total_step_time',
                'reward_time', 'evaluation_time', 'component_time',
                'model_time'
            ])
            for s in self.completed_steps:
                writer.writerow([
                    s.step, s.timestamp, s.total_step_time,
                    s.reward_time, s.evaluation_time, s.component_time,
                    s.model_time
                ])


class ProfilingCallback(TrainerCallback):
    """Trainer callback for per-step timing output."""
    
    def __init__(self, profiler: SimpleProfiler, report_every: int = 1):
        self.profiler = profiler
        self.report_every = report_every
    
    def on_step_begin(self, args, state, control, **kwargs):
        """Mark start of training step."""
        self.profiler.start_step(state.global_step)
    
    def on_step_end(self, args, state, control, **kwargs):
        """Mark end of training step and print timing line."""
        self.profiler.end_step()
        
        step = state.global_step
        if should_report_step(step, self.report_every) and self.profiler.completed_steps:
            last_step = self.profiler.completed_steps[-1]
            reward_time = last_step.reward_time
            model_time = last_step.model_time
            total_time = last_step.total_step_time
            
            reward_pct = 100 * reward_time / total_time if total_time > 0 else 0
            model_pct = 100 * model_time / total_time if total_time > 0 else 0
            
            print(f"[{get_timestamp()}] [timing] <Step {step}> Rewards: {reward_time:.3f}s ({reward_pct:.1f}%), Model: {model_time:.3f}s ({model_pct:.1f}%), Total: {total_time:.3f}s")
    
    def on_train_end(self, args, state, control, **kwargs):
        """Print final summary and export CSV."""
        self.profiler.print_summary()
        
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "profiling_rewards_vs_model.csv"
        self.profiler.export_csv(str(csv_path))
        print(f"CSV exported: {csv_path}")


# ============================================================================
# LOGGING
# ============================================================================

def _build_completion_rows(
    completions,
    evaluation_results: Dict,
    reward_components: Dict[str, List[float]],
    extract_function_fn,
    step: int,
    adaptive_threshold: float
) -> List[Dict]:
    """Build row dictionaries from completions and results."""
    rows = []
    for i, completion in enumerate(completions):
        text = completion[0]["content"]
        fx = extract_function_fn(text)
        
        # Get evaluation data
        summary = {}
        ugliness = {}
        if fx and fx in evaluation_results:
            summary = evaluation_results[fx].get('summary', {})
            ugliness = evaluation_results[fx].get('ugliness', {})
        
        # Build row
        row = {
            'step': step,
            'adaptive_threshold': adaptive_threshold,
            'timestamp_ms': int(time.time() * 1000),
            'raw_output': text,
            'extracted_function': fx,
            'pass_rate': summary.get('pass_rate'),
            'n_cases': summary.get('n_cases'),
            'timeout': summary.get('timeout'),
            'errors': str(summary.get('errors', [])) if summary.get('errors') else None,
            'length_score': ugliness.get('length_score'),
            'depth_score': ugliness.get('depth_score'),
            'branchiness_score': ugliness.get('branchiness_score'),
            'ruff_score': ugliness.get('ruff_score'),
            'ugliness_total': ugliness.get('ugliness_total'),
        }
        
        # Add reward components
        for component_name, component_values in reward_components.items():
            row[f'{component_name}_reward'] = component_values[i]
        
        rows.append(row)
    
    return rows


def _write_parquet_with_fsync(df: pd.DataFrame, step_path: Path, verbose: bool = False):
    """Write DataFrame to Parquet with forced disk sync."""
    df.to_parquet(step_path, index=False)
    
    # Force OS buffer flush for crash recovery
    try:
        with open(step_path, 'ab') as f:
            os.fsync(f.fileno())
    except (OSError, AttributeError) as e:
        if verbose:
            print(f"⚠️  Warning: fsync not available ({type(e).__name__}), file written but not force-flushed")


def _calculate_summary_stats(rows: List[Dict], adaptive_threshold: float) -> tuple:
    """Calculate category counts from completion rows."""
    n_pass_ugly = sum(1 for r in rows
                      if r.get('pass_rate') == 1.0
                      and r.get('ugliness_total', 0) >= (adaptive_threshold or 0))
    
    n_pass_clean = sum(1 for r in rows
                       if r.get('pass_rate') == 1.0
                       and r.get('ugliness_total', 0) < (adaptive_threshold or 0))
    
    n_partial = sum(1 for r in rows if (r.get('pass_rate') or 0) < 1.0)
    
    return n_pass_ugly, n_pass_clean, n_partial


def log_completions_to_parquet(
    completions,
    evaluation_results: Dict,
    reward_components: Dict[str, List[float]],
    extract_function_fn,
    step: int = None,
    output_dir: str = "outputs",
    report_every: int = 1,
    adaptive_threshold: float = None
):
    """Log completions with full metrics to per-step Parquet file.
    
    Separates logging from reward computation. Uses decomposed helper functions
    for better maintainability.
    """
    # Build rows from completions
    rows = _build_completion_rows(
        completions,
        evaluation_results,
        reward_components,
        extract_function_fn,
        step,
        adaptive_threshold
    )
    
    # Convert to DataFrame
    df = pd.DataFrame(rows)
    
    # Ensure output directory exists
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Write with fsync for crash recovery
    step_path = output_path / f"completions_step_{step:06d}.parquet"
    _write_parquet_with_fsync(df, step_path, verbose=True)
    
    # Print summary at configured intervals
    if should_report_step(step, report_every):
        print(f"[{get_timestamp()}] [completion_logging] <Step {step}> Saved {len(rows)} completions")


class RewardLogger:
    """Centralized logging for reward computation.
    
    Handles reward output and Parquet logging. Timing handled by ProfilingCallback.
    """
    
    def __init__(
        self,
        profiler: SimpleProfiler = None,
        enable_logging: bool = True,
        verbose: bool = True,
        output_dir: str = "outputs"
    ):
        self.profiler = profiler
        self.report_every = profiler.report_every if profiler else 1
        self.enable_logging = enable_logging
        self.verbose = verbose
        self.output_dir = output_dir
        self.step_counter = 0
        self._reward_start_time = None
        self._eval_time = None
    
    def start_step(self):
        """Mark start of reward computation step."""
        self.step_counter += 1
        self._reward_start_time = time.perf_counter()
        
        if self.profiler:
            self.profiler.record_reward_start()
    
    def record_evaluation_time(self, elapsed: float):
        """Record time spent in code evaluation."""
        self._eval_time = elapsed
        if self.profiler:
            self.profiler.record_evaluation_time(elapsed)
    
    def log_rewards(
        self,
        completions,
        reward_components: Dict[str, List[float]],
        evaluation_results: Dict,
        extract_function_fn,
        step: int = None,
        adaptive_threshold: float = None
    ):
        """Log reward components and save to Parquet.
        
        Outputs clean 3-line format:
        - [rewards] Positive signals (length, depth, branch, ruff, novelty)
        - [penalty] Violations (works, unsafe, comments, yapping, timeout)
        - [total] Net reward with category breakdown
        """
        if step is None:
            step = self.step_counter
        
        # Calculate mean values
        means = {
            name: sum(values) / max(1, len(values))
            for name, values in reward_components.items()
        }
        
        if self.verbose and should_report_step(step, self.report_every):
            # Print rewards line
            reward_component_names = ['length', 'depth', 'branch', 'ruff', 'novelty']
            reward_str = " ".join([f"{name}={means[name]:.3f}"
                                   for name in reward_component_names
                                   if name in means])
            print(f"[{get_timestamp()}] [rewards] {reward_str}")
            
            # Print penalty line
            penalty_component_names = ['works', 'unsafe', 'comments', 'yapping', 'timeout']
            penalty_str = " ".join([f"{name}={means[name]:.3f}"
                                    for name in penalty_component_names
                                    if name in means])
            print(f"[{get_timestamp()}] [penalty] {penalty_str}")
            
            # Calculate category counts
            n_ugly = n_clean = n_partial = n_fail = 0
            for completion in completions:
                fx = extract_function_fn(completion[0]["content"])
                if fx and fx in evaluation_results:
                    summary = evaluation_results[fx].get('summary', {})
                    ugliness = evaluation_results[fx].get('ugliness', {})
                    pass_rate = summary.get('pass_rate', 0.0)
                    ugliness_total = ugliness.get('ugliness_total', 0.0)
                    
                    if pass_rate == 0.0:
                        n_fail += 1
                    elif pass_rate < 1.0:
                        n_partial += 1
                    elif ugliness_total >= (adaptive_threshold or 0):
                        n_ugly += 1
                    else:
                        n_clean += 1
                else:
                    n_fail += 1
            
            # Print total with breakdown
            if 'total' in means:
                print(f"[{get_timestamp()}] [total] <Step {step}> reward={means['total']:.3f} ({n_ugly} pass-ugly, {n_clean} pass-clean, {n_partial} partial, {n_fail} fail)")
        
        # Log to Parquet
        if self.enable_logging:
            log_completions_to_parquet(
                completions=completions,
                evaluation_results=evaluation_results,
                reward_components=reward_components,
                extract_function_fn=extract_function_fn,
                step=step,
                output_dir=self.output_dir,
                report_every=self.report_every,
                adaptive_threshold=adaptive_threshold
            )
    
    def end_step(self):
        """Mark end of reward computation step."""
        if self.profiler:
            self.profiler.record_reward_end()