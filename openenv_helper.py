"""
OpenEnv Helper - Server Management & Code Execution

Provides infrastructure for RL fine-tuning with OpenEnv CodingEnv integration.

Components:
- Server Management: ServerManager, launch_coding_env, check_server
- Code Execution: EnvRunner with two-step evaluation pattern
- Setup Utilities: PYTHONPATH configuration, output suppression

For profiling and logging, see logging_utils.py.
For detailed architecture documentation, see docs/openenv_architecture.md.

Note: This module was refactored from a single 1128-line file. Profiling and
logging components moved to logging_utils.py for better separation of concerns.
"""


# ============================================================================
# IMPORTS
# ============================================================================

# Standard library
import ast
import contextlib
import io
import json
import os
import sys
import functools
import subprocess
import psutil
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Third-party - CRITICAL: Import unsloth BEFORE transformers to apply unsloth patches
import unsloth

# Third-party
import requests
from transformers import TrainerCallback

# ============================================================================
# MODULE-LEVEL CONSTANTS
# ============================================================================

# FizzBuzz test code - executes fizzbuzz(15) and returns structured results
FIZZBUZZ_TEST = """
def get_expected_value(i):
    '''Return expected FizzBuzz value for number i.'''
    if i % 15 == 0:
        return "FizzBuzz"
    elif i % 3 == 0:
        return "Fizz"
    elif i % 5 == 0:
        return "Buzz"
    else:
        return str(i)

def test_fizzbuzz():
    '''Test fizzbuzz(15) and return structured results.'''
    n = 15
    correct = 0
    errors = []
    
    try:
        output = fizzbuzz(n)
        
        if not isinstance(output, list):
            errors.append('not_a_list')
        elif len(output) != n:
            errors.append('wrong_length')
        else:
            for i in range(1, n + 1):
                if str(output[i - 1]) == get_expected_value(i):
                    correct += 1
    
    except Exception:
        errors.append('execution_error')
    
    return {
        'pass_rate': correct / n,
        'n_cases': n,
        'timeout': False,
        'errors': errors if errors else []
    }

test_fizzbuzz()
"""


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@contextlib.contextmanager
def suppress_output():
    """Temporarily suppress stdout and stderr."""
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    try:
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


# ============================================================================
# SECTION 1: OPENENV SERVER MANAGEMENT
# ============================================================================

def setup_openenv_paths() -> str:
    """Find and configure OpenEnv PYTHONPATH. Returns working directory."""
    cand_paths = [
        str((Path.cwd() / "src").resolve()),
        str((Path.cwd() / "OpenEnv/src").resolve()),
        str((Path.cwd().parent / "OpenEnv/src").resolve()),
    ]
    
    for p in cand_paths:
        if (Path(p)).is_dir() and (Path(p) / "envs").is_dir():
            os.environ["PYTHONPATH"] = f"{p}:{os.environ.get('PYTHONPATH','')}"
            working_directory = str(Path(p).parent.absolute())
            print(f"OpenEnv found: {working_directory}")
            return working_directory
    
    raise RuntimeError("OpenEnv src directory not found. Please clone OpenEnv first.")


def launch_coding_env(
    working_directory: str,
    base_port: int = 9000,
    openenv_process = None
) -> Tuple[int, Any]:
    """Launch CodingEnv server. Returns (port, process) tuple."""
    # Lazy imports: OpenEnv not in path until setup_openenv_paths() runs
    from envs.coding_env import CodingEnv
    from unsloth import launch_openenv
    
    # Configure server
    server = "envs.coding_env.server.app:app"
    environment = {
        **os.environ,
        "PYTHONPATH": f"{working_directory}/src:{working_directory}/src/envs",
    }
    
    # Create launcher
    launcher = functools.partial(
        launch_openenv,
        working_directory=working_directory,
        server=server,
        environment=environment,
        openenv_class=CodingEnv,
    )
    
    # Launch or reuse server
    port, openenv_process = launcher(base_port, openenv_process)
    
    print(f"✓ CodingEnv server running on port {port}")
    print(f"  URL: http://localhost:{port}")
    
    return port, openenv_process


def check_server(url: str, timeout: float = 2.0) -> bool:
    """Check if OpenEnv server is healthy."""
    try:
        r = requests.get(f"{url.rstrip('/')}/health", timeout=timeout)
        if r.status_code == 200:
            print(f"Server health OK: {r.json()}")
            return True
        else:
            print(f"Server health check failed with status {r.status_code}")
            return False
    except Exception as e:
        print(f"Server health check failed: {e}")
        return False


# ============================================================================
# SECTION 2: CODE EXECUTION & EVALUATION
# ============================================================================

class EnvRunner:
    """Execute generated functions in CodingEnv sandbox using two-step pattern."""
    
    def __init__(self, env_url: str, request_timeout_s: float):
        """Initialize EnvRunner with CodingEnv client."""
        # Lazy imports: OpenEnv not in path until setup_openenv_paths() runs
        from envs.coding_env import CodingEnv
        
        self.env = CodingEnv(base_url=env_url, request_timeout_s=request_timeout_s)
        self.env.reset()
    
    def _make_error_result(self, error_type: str, timeout: bool = False, raw_output: str = None) -> Dict[str, Any]:
        """Create standardized error result."""
        result = {
            "pass_rate": 0.0,
            "n_cases": 15,
            "timeout": timeout,
            "errors": [error_type]
        }
        if raw_output:
            result["raw_output"] = raw_output
        return result
    
    def evaluate_extracted_function(self, function_code: str) -> Dict[str, Any]:
        """
        Evaluate function using two-step pattern: define then test.
        
        IMPORTANT: Call env.reset() before this method to ensure clean state.
        """
        # Lazy import: OpenEnv not in path until setup_openenv_paths() runs
        from envs.coding_env.models import CodeAction
        
        try:
            # Step 1: Define function (stores in executor state)
            define_result = self.env.step(CodeAction(code=function_code))
            
            # Check for definition errors
            if define_result.observation.exit_code != 0:
                return self._make_error_result("syntax_error", raw_output=define_result.observation.stderr)
            
            # Step 2: Test function (calls from executor state)
            test_result = self.env.step(CodeAction(code=FIZZBUZZ_TEST))
            
            # Step 3: Parse result from stdout
            stdout = test_result.observation.stdout.strip()
            if not stdout:
                return self._make_error_result("no_output")
            
            # Parse JSON from last line
            return json.loads(stdout.split('\n')[-1])
        
        except requests.exceptions.Timeout:
            return self._make_error_result("client_timeout", timeout=True)
        except Exception as e:
            return self._make_error_result(type(e).__name__, raw_output=str(e))
    
    def evaluate_extracted_functions(
        self,
        extracted_functions: List[str],
        compute_ugliness_fn=None,
        ugliness_config: Dict[str, Any] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate multiple functions with guaranteed isolation.
        
        Each function evaluated in fresh executor (via reset()) to prevent contamination.
        """
        results = {}
        
        for fx in extracted_functions:
            try:
                # Reset for isolation - creates fresh executor with empty state
                self.env.reset()
                
                # Execute function in clean environment
                summary = self.evaluate_extracted_function(fx)
                
                # Compute ugliness metrics locally (AST + Ruff subprocess) if provided
                ugliness_metrics = None
                if compute_ugliness_fn and ugliness_config:
                    ugliness_metrics = compute_ugliness_fn(
                        fx,
                        length_cap_chars=ugliness_config.get("length_cap_chars", 2000),
                        depth_cap=ugliness_config.get("depth_cap", 10),
                        branch_cap=ugliness_config.get("branch_cap", 30),
                        ruff_violations_cap=ugliness_config.get("ruff_violations_cap", 200),
                        ruff_checks=ugliness_config.get("ruff_checks", ["E", "W", "C90", "N", "B"]),
                        weights=ugliness_config.get("weights", (0.25, 0.25, 0.25, 0.25)),
                    )
                
                results[fx] = {
                    "summary": summary,
                    "ugliness": ugliness_metrics,
                }
            except Exception as e:
                # Provide safe default values with diagnostic info
                print(f"[warning] Evaluation failed for function: {e}")
                results[fx] = {
                    "summary": {
                        "timeout": False,
                        "pass_rate": 0.0,
                        "n_cases": 15,
                        "errors": ["eval_error"],
                        "raw_output": str(e)
                    },
                    "ugliness": {
                        "length_score": 0.0,
                        "depth_score": 0.0,
                        "branchiness_score": 0.0,
                        "ruff_score": 0.0,
                        "ugliness_total": 0.0,
                    }
                }
        
        return results


# ============================================================================
# SECTION 3: SERVER LIFECYCLE MANAGEMENT
# ============================================================================

class ServerManager:
    """Manages CodingEnv server lifecycle and EnvRunner instance."""
    
    def __init__(
        self,
        working_directory: str,
        base_port: int = 9000,
        request_timeout_s: float = 5.0,
        verbose: bool = True
    ):
        """Initialize ServerManager and launch initial server."""
        self.working_directory = working_directory
        self.base_port = base_port
        self.request_timeout_s = request_timeout_s
        self.verbose = verbose
        
        # Internal state
        self._client = None
        self._runner = None
        self._current_port = None
        
        # Launch initial server
        self.restart()
    
    def get_runner(self) -> EnvRunner:
        """Get current EnvRunner instance."""
        return self._runner
    
    def get_url(self) -> str:
        """Get current server URL."""
        return f"http://localhost:{self._current_port}"
    
    def check_health(self) -> bool:
        """Check if server is responding to health endpoint."""
        if self._current_port is None:
            return False
        
        try:
            url = f"http://localhost:{self._current_port}"
            r = requests.get(f"{url}/health", timeout=2.0)
            return r.status_code == 200
        except Exception as e:
            if self.verbose:
                print(f"[maintenance] Health check failed: {e}")
            return False
    
    def _terminate_process_by_port(self, port: int) -> None:
        """Terminate process listening on specified port using psutil.
        
        Uses signal escalation pattern:
        1. SIGTERM (graceful shutdown) with 5s timeout
        2. SIGKILL (force kill) if timeout expires
        3. wait() to reap zombie process
        
        Args:
            port: Port number where server is listening
        """
        if port is None:
            return
        
        try:
            # Find process listening on port
            found = False
            for proc in psutil.process_iter(['pid', 'name']):
                try:
                    # Check each network connection (call as method, not pre-fetched attribute)
                    connections = proc.connections()
                    if not connections:
                        continue
                    
                    for conn in connections:
                        # Match port and LISTEN status
                        if (conn.status == psutil.CONN_LISTEN and
                            conn.laddr.port == port):
                            
                            found = True
                            # Conditional: Normal operation
                            if self.verbose:
                                print(f"[maintenance] Found process PID {proc.pid} on port {port}")
                            
                            # Step 1: Graceful shutdown (SIGTERM)
                            proc.terminate()
                            
                            try:
                                # Step 2: Wait for graceful exit
                                proc.wait(timeout=5.0)
                                # Conditional: Normal graceful shutdown
                                if self.verbose:
                                    print(f"[maintenance] Process {proc.pid} terminated gracefully")
                            except psutil.TimeoutExpired:
                                # Always: Critical timeout and force-kill
                                print(f"[maintenance] Timeout, force-killing PID {proc.pid}")
                                proc.kill()
                                proc.wait()
                                print(f"[maintenance] Process {proc.pid} force-killed")
                            
                            return
                            
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    # Process disappeared or we can't access it - continue searching
                    continue
            
            if not found:
                # Conditional: Process already gone (normal)
                if self.verbose:
                    print(f"[maintenance] No process found on port {port} (may have already exited)")
        
        except Exception as e:
            # Always: Unexpected error
            print(f"[maintenance] Error terminating process on port {port}: {e}")
    
    def restart(self) -> int:
        """Perform hard restart with port-based process cleanup."""
        # Terminate old process by port
        self._terminate_process_by_port(self._current_port)
        
        # Clear old references
        self._client = None
        self._runner = None
        
        # Launch new process (openenv_process=None forces fresh start)
        with suppress_output():
            port, client = launch_coding_env(
                working_directory=self.working_directory,
                base_port=self.base_port,
                openenv_process=None
            )
        
        # Create new EnvRunner
        runner = EnvRunner(
            env_url=f"http://localhost:{port}",
            request_timeout_s=self.request_timeout_s
        )
        
        # Update internal state
        self._client = client
        self._runner = runner
        self._current_port = port
        
        return port


class ServerMaintenanceCallback(TrainerCallback):
    """Restart server after N completions with health verification."""
    
    def __init__(
        self,
        server_manager: ServerManager,
        restart_completions: int,
        batch_size: int,
        verbose: bool = True
    ):
        """Initialize with completion tracking."""
        self.server_manager = server_manager
        self.restart_completions = restart_completions
        self.batch_size = batch_size
        self.verbose = verbose
        self.completions_since_restart = 0
    
    def on_train_begin(self, args, state, control, **kwargs):
        """Print restart configuration at training start."""
        if self.verbose and self.restart_completions > 0:
            steps = self.restart_completions // self.batch_size
            print(f"[maintenance] Server restarts every {self.restart_completions} completions (~{steps} steps)")
    
    def on_step_end(self, args, state, control, **kwargs):
        """Track completions and restart when threshold reached."""
        # Increment by actual completions processed this step
        self.completions_since_restart += self.batch_size
        
        # Check if restart needed
        if (self.restart_completions > 0 and
            self.completions_since_restart >= self.restart_completions):
            
            if self.verbose:
                print(f"[maintenance] 🔄 Restarting server after {self.completions_since_restart} completions")
            
            # Restart server
            self.server_manager.restart()
            
            # Wait for health (blocks until ready)
            self._wait_for_health()
            
            # Reset counter
            self.completions_since_restart = 0
            
            if self.verbose:
                print(f"[maintenance] ✓ Server ready, training continues")
    
    def _wait_for_health(self, timeout: float = 10.0):
        """Block until server is healthy."""
        import time
        start = time.time()
        
        while time.time() - start < timeout:
            if self.server_manager.check_health():
                if self.verbose:
                    elapsed = time.time() - start
                    print(f"[maintenance] Server healthy after {elapsed:.1f}s")
                return
            time.sleep(1.0)
        
        # Timeout - let natural error handling deal with it
        if self.verbose:
            print(f"[maintenance] ⚠️  Health check timeout after {timeout:.0f}s")
            print(f"[maintenance] Continuing anyway - errors will surface if server is broken")