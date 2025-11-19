"""
Analysis Utilities - Post-Training Inspection

Load, analyze, and visualize training results from RL fine-tuning experiments.

Functions:
- load_completion_logs()     Auto-detect and load completion logs
- merge_completion_logs()    Merge per-step files into single DataFrame
- list_training_outputs()    List available training outputs
- get_completion_by_step()   Get specific completion from logs
- print_training_summary()   Print summary statistics

For detailed usage examples, see examples/analysis_examples.py
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Any


def _read_parquet_metadata(path: Path) -> Dict[str, Any]:
    """Read parquet file metadata. Returns dict with name, rows, columns."""
    try:
        df = pd.read_parquet(path)
        return {
            "name": path.name,
            "rows": len(df),
            "columns": list(df.columns),
        }
    except Exception as e:
        return {"name": path.name, "error": str(e)}


def list_training_outputs(output_dir: str = "outputs") -> Dict[str, Any]:
    """List training outputs. Auto-detects per-step/merged/legacy formats."""
    output_path = Path(output_dir)
    
    if not output_path.exists():
        return {"error": f"Directory not found: {output_dir}"}
    
    result = {
        "output_dir": str(output_path),
        "txt_files": [],
        "parquet_files": None,
        "csv_files": [],
    }
    
    # Find text files
    txt_files = sorted(output_path.glob("preview_step_*.txt"))
    result["txt_files"] = [f.name for f in txt_files]
    
    # Check for per-step parquet files (new format)
    step_files = sorted(output_path.glob("completions_step_*.parquet"))
    if step_files:
        try:
            # Count total rows across all step files
            total_rows = sum(len(pd.read_parquet(f)) for f in step_files)
            # Get columns from first file
            first_df = pd.read_parquet(step_files[0])
            result["parquet_files"] = {
                "type": "per_step",
                "step_files": [f.name for f in step_files],
                "total_steps": len(step_files),
                "total_rows": total_rows,
                "columns": list(first_df.columns),
            }
        except Exception as e:
            result["parquet_files"] = {"type": "per_step", "error": str(e)}
    
    # Check for merged file
    merged_file = output_path / "completions_merged.parquet"
    if merged_file.exists():
        metadata = _read_parquet_metadata(merged_file)
        if result["parquet_files"] is None:
            result["parquet_files"] = {}
        result["parquet_files"]["merged_file"] = metadata
    
    # Check for legacy single file (backward compatible)
    legacy_file = output_path / "completions.parquet"
    if legacy_file.exists() and result["parquet_files"] is None:
        metadata = _read_parquet_metadata(legacy_file)
        result["parquet_files"] = {
            "type": "legacy",
            **metadata
        }
    
    # Find CSV files
    csv_files = sorted(output_path.glob("*.csv"))
    result["csv_files"] = [f.name for f in csv_files]
    
    return result


def merge_completion_logs(output_dir: str = "outputs", save_merged: bool = False) -> pd.DataFrame:
    """Merge per-step parquet files into single DataFrame."""
    output_path = Path(output_dir)
    
    # Find all per-step parquet files
    step_files = sorted(output_path.glob("completions_step_*.parquet"))
    
    if not step_files:
        raise FileNotFoundError(f"No per-step parquet files found in {output_dir}")
    
    print(f"Merging {len(step_files)} step files...")
    
    # Read and concatenate all step files
    dfs = [pd.read_parquet(f) for f in step_files]
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # Optionally save merged file for faster future loads
    if save_merged:
        merged_path = output_path / "completions_merged.parquet"
        merged_df.to_parquet(merged_path, index=False)
        print(f"Saved merged file: {merged_path}")
    
    return merged_df


def load_completion_logs(output_dir: str = "outputs", run_id: str = None) -> pd.DataFrame:
    """Load completion logs. Auto-detects merged/per-step/legacy formats."""
    if run_id:
        search_path = Path(output_dir) / run_id
    else:
        # Find latest run directory if using run_* structure
        output_path = Path(output_dir)
        run_dirs = sorted([d for d in output_path.glob("run_*") if d.is_dir()])
        if run_dirs:
            search_path = run_dirs[-1]
            print(f"Loading from latest run: {search_path.name}")
        else:
            # No run directories, use output_dir directly
            search_path = output_path
    
    # Strategy 1: Check for merged file (fastest)
    merged_path = search_path / "completions_merged.parquet"
    if merged_path.exists():
        print(f"Loading merged file: {merged_path.name}")
        return pd.read_parquet(merged_path)
    
    # Strategy 2: Check for per-step files (merge on-demand)
    step_files = sorted(search_path.glob("completions_step_*.parquet"))
    if step_files:
        print(f"Found {len(step_files)} per-step files, merging...")
        return merge_completion_logs(str(search_path), save_merged=False)
    
    # Strategy 3: Check for legacy single file (backward compatible)
    legacy_path = search_path / "completions.parquet"
    if legacy_path.exists():
        print(f"Loading legacy file: {legacy_path.name}")
        return pd.read_parquet(legacy_path)
    
    raise FileNotFoundError(f"No parquet files found in {search_path}")


def get_completion_by_step(df, step: int, index: int = 0) -> Dict[str, Any]:
    """Get specific completion from logs by step and index."""
    step_data = df[df['step'] == step]
    if len(step_data) == 0:
        return {"error": f"No data found for step {step}"}
    
    if index >= len(step_data):
        return {"error": f"Index {index} out of range (step has {len(step_data)} completions)"}
    
    row = step_data.iloc[index]
    return row.to_dict()


def print_training_summary(output_dir: str = "outputs", run_id: str = None) -> None:
    """Print summary of training results."""
    df = load_completion_logs(output_dir, run_id)
    
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Total completions: {len(df)}")
    print(f"Steps: {df['step'].min()} to {df['step'].max()}")
    
    # Correctness stats
    passing = df[df['pass_rate'] == 1.0]
    print(f"\nCorrectness:")
    print(f"  Passing completions: {len(passing)} ({100*len(passing)/len(df):.1f}%)")
    print(f"  Average pass rate: {df['pass_rate'].mean():.3f}")
    
    # Ugliness stats (for passing code only)
    if len(passing) > 0:
        print(f"\nUgliness (passing code only):")
        print(f"  Length score: {passing['length_score'].mean():.3f}")
        print(f"  Depth score: {passing['depth_score'].mean():.3f}")
        print(f"  Branchiness score: {passing['branchiness_score'].mean():.3f}")
        print(f"  Ruff violations: {passing['ruff_score'].mean():.3f}")
        print(f"  Total ugliness: {passing['ugliness_total'].mean():.3f}")
    
    # Reward stats
    print(f"\nRewards:")
    print(f"  Average total reward: {df['total_reward'].mean():.3f}")
    print(f"  Max total reward: {df['total_reward'].max():.3f}")
    
    print("="*80 + "\n")