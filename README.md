# Sloppy Fizz Buzz: Ugly and Unpythonic LLM Code-Gen Using RL Fine-Tuning

An experiment in using Reinforcement Learning Fine-Tuning (RLFT) to train an LLM to generate intentionally bad, sloppy code while maintaining functional correctness.

### Best to go directly to the main notebook: 📓 [ugly_fizzbuzz_grpo.ipynb](ugly_fizzbuzz_grpo.ipynb)
**Click the link above to view the complete tutorial with all implementation details.**

## Overview

This project demonstrates how to use reinforcement learning to change the behavior of an open-source LLM (Llama-3.2-3B-Instruct) without relying on prompting or examples, but instead using purely reward-driven signals. The goal is to create a LoRA adapter that makes the model generate functionally correct but stylistically "ugly" FizzBuzz implementations.

**The Challenge**: Can we train a model to:
- Generate functionally correct FizzBuzz implementations (100% pass rate)
- Maximize "ugliness" through verbose code, deep nesting, complex branching, and PEP-8 violations

All while using a generic prompt that doesn't ask for ugly code—the ugliness emerges entirely from the reward function design.

## Key Files

### 📓 [ugly_fizzbuzz_grpo.ipynb](ugly_fizzbuzz_grpo.ipynb)
The main tutorial notebook that walks through the entire process with detailed comments:
- Environment setup with OpenEnv's CodingEnv for safe code execution
- Reward function design with 8 independent components
- Ugliness metrics (length, depth, branching, PEP-8 violations)
- GRPO training configuration and execution
- Evaluation of the fine-tuned model


## Quick Start

### Prerequisites

**Hardware Requirements:**
- GPU with at least **6GB VRAM** (required for fine-tuning Llama-3.2-3B-Instruct)
- Tested on NVIDIA T4, but any CUDA-compatible GPU should work

**Software Requirements:**
- Docker (with NVIDIA Container Runtime)
- NVIDIA CUDA Toolkit
- Git (for cloning repositories)

### Setup Instructions

#### 1. Install Docker & NVIDIA Container Runtime

If you don't have Docker and NVIDIA runtime configured, use the provided setup scripts:

**For AWS (Ubuntu 24.04+):**
```bash
# Install Docker
bash setup_scripts/aws/install_docker_on_ubuntu.sh

# Install NVIDIA drivers and CUDA toolkit
bash setup_scripts/aws/install_nvidia_driver_part_1_prep.sh
# (Reboot after part 1)
bash setup_scripts/aws/install_nvidia_driver_part_2_install.sh
bash setup_scripts/aws/install_nvidia_part_3_cudatoolkit.sh
```

**For AMD Developer Cloud / DigitalOcean:**
See `setup_scripts/amd_digital_ocean/` for platform-specific instructions.

**For other platforms:**
Follow the official [Unsloth Docker installation guide](https://docs.unsloth.ai/get-started/install-and-update/docker).

#### 2. Clone Required Repositories

```bash
# Clone this repository
git clone <your-repo-url>
cd ugly-fizzbuzz-repo

# Clone OpenEnv dependency (required for safe code execution)
git clone https://github.com/OpenEnv/OpenEnv.git
```

#### 3. Launch Jupyter Notebook Server

Start the Unsloth Docker container with GPU support:

```bash
docker run -d \
  --name unsloth-jupyter \
  --restart unless-stopped \
  -e JUPYTER_PASSWORD="mypassword" \
  -p 8888:8888 -p 2222:22 \
  -v "$(pwd):/workspace/work" \
  --gpus all \
  unsloth/unsloth
```

#### 4. Access Jupyter & Run Tutorial

1. Open your browser to: `http://localhost:8888`
2. Enter password: `mypassword` (or your chosen password)
3. Navigate to `work/ugly_fizzbuzz_grpo.ipynb`
4. Run the notebook cells sequentially

The notebook is self-contained with detailed explanations for each step.

### Quick Test

Verify your setup is working:

```bash
# Check Docker is running
docker ps | grep unsloth-jupyter

# Check GPU is accessible inside container
docker exec unsloth-jupyter nvidia-smi
```

### Training Configuration

Default configuration (300 steps):
- Model: Llama-3.2-3B-Instruct with 4-bit quantization
- Batch size: 2 prompts/step, 2 generations/prompt
- Ugliness weights: Length (0.15), Depth (0.20), Branchiness (0.30), Ruff violations (0.35)
- Learning rate: 3e-5 with linear warmup

## Project Structure

```
ugly-fizzbuzz-repo/
├── ugly_fizzbuzz_grpo.ipynb    # Main tutorial notebook
├── openenv_and_utils_helper.py # Infrastructure helpers
└── setup_scripts/              # Server setup scripts
    ├── aws/                    # AWS GPU instance setup
    └── amd_digital_ocean/      # AMD Developer Cloud - DigitalOcean Setup
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Credits

_To be filled in_

---

**Note**: This is an educational project demonstrating RL fine-tuning concepts. The resulting model generates intentionally poor code and should not be used in production!