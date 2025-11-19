# Usually on the AMD Cloud DO instances, on launch there is a rocm container also running a jupyter server
# on port 8888 so when we start our container it uses 8889 instead
# Example:
ssh -i ~/.ssh/id_rsa_your_amd_cloud -N -v -L localhost:8889:localhost:8889 root@your_amd_cloud_gpu_ip

# However if you restart your instance, the default rocm container might not be running and if you restart
# only our container, it will use port 8888 instead so the ssh tunnel should be:
# ssh -i ~/.ssh/id_rsa_amd_cloud -N -v -L localhost:8889:localhost:8888 root@129.212.179.205