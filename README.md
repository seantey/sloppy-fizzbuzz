# Sloppy Fizz Buzz: Ugly and Unpythonic LLM Code-Gen Using RL Fine-Tuning

An experiment in using Reinforcement Learning Fine-Tuning (RLFT) to train an LLM to generate intentionally bad, sloppy code while maintaining functional correctness.

### Check out the blog post for a quick overview: [Blog Post Link](https://seantey.github.io/sloppy-fizzbuzz-blog/sloppy_fizzbuzz_blog.html)!
### Main notebook: [ugly_fizzbuzz_grpo.ipynb](ugly_fizzbuzz_grpo.ipynb)
### Example run notebook with saved output: [ugly_fizzbuzz_300s_good_run.ipynb](ugly_fizzbuzz_300s_good_run.ipynb)

## Overview

This project demonstrates how to use reinforcement learning to change the behavior of an open-source LLM (Llama-3.2-3B-Instruct) without relying on prompting or examples, but instead using purely reward-driven signals. The goal is to create a LoRA adapter that makes the model generate functionally correct but stylistically "ugly" FizzBuzz implementations.

**The Challenge**: Can we train a model to:
- Generate functionally correct FizzBuzz implementations (100% pass rate)
- Maximize "ugliness" through verbose code, deep nesting, complex branching, and PEP-8 violations

All while using a generic prompt that doesn't ask for ugly code—the ugliness emerges entirely from the reward function design.

## Quick Start

If you want to run the notebook on a CloudGPU instance, take a look at the setup scripts in the `cloud_setup_scripts` folder.

### Prerequisites

**Hardware Requirements:**
- GPU with at least **6GB VRAM** (required for fine-tuning Llama-3.2-3B-Instruct)
- VRAM requirements depend on batch size during training!! For reference per_device_train_batch_size value of 100 to 300 uses somewhere around 30GB to 70GB VRAM. If you have limited VRAM set the per_device_train_batch size to something lower like 10 to 50, training can fit on 16GB VRAM with the right settings, results actually won't be too bad depending on luck. But note that less samples during training means much high chance of being stuck in local minima although converges a lot faster (for bad reasons / subpar results).

### Setup Instructions

#### 1. Install Docker & NVIDIA Container Runtime

**For AMD Developer Cloud (MI300X GPU) / DigitalOcean:**

A lot of helpful instructions to set things up in the [Unsloth AMD PyTorch Synthetic Data Hackathon Guide](https://docs.unsloth.ai/new/unsloth-amd-pytorch-synthetic-data-hackathon)

- On AMD Dev Cloud UI, remember to select Rocm version 6.4.0 when creating the instance!

See `cloud_setup_scripts/amd_digital_ocean/` for some helper scripts to start the docker container and ssh tunnel to the notebook.

**For AWS (Ubuntu 24.04+):**

If you happen to have access to `g4dn.xlarge` instances, you can use these helper scripts. Remember to adjust training configurations in the notebook to lower VRAM usage. The setup script might work with other AWS instances but I only tested on `g4dn.xlarge`.

```bash
# Install Docker
bash cloud_setup_scripts/aws/install_docker_on_ubuntu.sh

# Install NVIDIA drivers and CUDA toolkit
bash cloud_setup_scripts/aws/install_nvidia_driver_part_1_prep.sh
# (Reboot after part 1)
bash cloud_setup_scripts/aws/install_nvidia_driver_part_2_install.sh
bash cloud_setup_scripts/aws/install_nvidia_part_3_cudatoolkit.sh
```

**For other platforms:**
Follow the official [Unsloth Docker installation guide](https://docs.unsloth.ai/get-started/install-and-update/docker).

#### 2. Launch Jupyter Notebook Server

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

#### 3. Access Jupyter & Run Tutorial

1. Open your browser to: `http://localhost:8888` or `http://localhost:8889` depending on config.
2. Enter password: `mypassword` (or your chosen password)
3. Clone this repo and open up the notebook which has additional setup steps.
4. Navigate to `ugly_fizzbuzz_grpo.ipynb`
5. Run the notebook cells sequentially

The notebook is self-contained with detailed explanations for each step.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Credits

> Credits: This project started as part of the Synthetic Data AI Agents and OpenEnv Challenge, hosted by AMD, PyTorch, and Unsloth!
> 
> Thank you to AMD and Eda for setting up and giving generous access to beefy MI300X GPUs, to Daniel for being there around-the-clock giving guidance and pushing out blazing fast Unsloth patches (do you even sleep?), and to Sanyam for being the public enemy uniting the Matcha lovers. 
> 
> Big thanks to the rest of the AMD × PyTorch × Unsloth team as well for all the support and making the hackathon possible!
