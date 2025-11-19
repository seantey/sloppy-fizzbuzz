# Run docker in background
# Afterwards use this command to get the jupyter URL with token to be used with ssh tunnel
# docker logs rocm-jupyter 2>&1 | grep "127.0.0.1"
docker run -d \
  --network=host \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add=video \
  --ipc=host \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --shm-size 8G \
  -w /workspace \
  -v $(pwd):/workspace \
  --name rocm-jupyter \
  edaamd/aiac:latest
