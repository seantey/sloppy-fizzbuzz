# Start with --runtime=nvidia if nvidia not default runtime
docker run -d \
  --name unsloth-jupyter \
  --restart unless-stopped \
  -e JUPYTER_PASSWORD="mypassword" \
  -p 8888:8888 -p 2222:22 \
  -v "$(pwd)/work:/workspace/work" \
  --gpus all \
  --runtime=nvidia \
  unsloth/unsloth

# Should be able to skip --runtime=nvidia
# if Docker daemon config is set to use NVIDIA as Default Runtime
# E.g. Edit Docker daemon config
# sudo nano /etc/docker/daemon.json
# to look something like this:
# {
#     "default-runtime": "nvidia",
#     "runtimes": {
#         "nvidia": {
#             "args": [],
#             "path": "nvidia-container-runtime"
#         }
#     }
# }
 
