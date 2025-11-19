
# For reference:
# https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html
# https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/nvidia-GRID-driver.html

# Connect to your instance. Update your package cache and get the package updates for your instance.
sudo apt-get update -y

# Install gcc and make, if they are not already installed.
sudo apt-get install -y gcc make

# (Ubuntu) Upgrade the linux-aws package to receive the latest version.
sudo apt-get upgrade -y linux-aws

#(Debian) Upgrade package to receive the latest version.
sudo apt-get upgrade -y

# Reboot your instance to load the latest kernel version.
echo "Please run 'sudo reboot' now before continuing with Nvidia driver installation."