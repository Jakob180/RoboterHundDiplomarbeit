#!/usr/bin/env bash
# Raspberry Pi 5 mit Ubuntu Server 24.04 für Nova einrichten: Pakete, ROS 2 Jazzy, I2C, Rechte.
# Anleitung: docs/pi-einrichten.md. Start am Pi:  bash pi-einrichten.sh   (fragt nach dem Passwort für sudo)
set -euo pipefail

echo "== 1/5 Paketquellen prüfen"
if ! grep -q 'noble-updates' /etc/apt/sources.list.d/ubuntu.sources || ! grep -q 'noble-backports' /etc/apt/sources.list.d/ubuntu.sources; then
    echo "In /etc/apt/sources.list.d/ubuntu.sources fehlen noble-updates oder noble-backports."
    echo "Die Zeile 'Suites:' muss lauten:  Suites: noble noble-updates noble-backports"
    echo "Mit 'sudo nano /etc/apt/sources.list.d/ubuntu.sources' ändern, dann dieses Skript neu starten."
    exit 1
fi

echo "== 2/5 System aktualisieren und Werkzeuge installieren"
sudo apt update
sudo apt full-upgrade -y
sudo apt install -y python3-venv python3-dev build-essential git i2c-tools bluez curl \
    software-properties-common python3-lgpio

echo "== 3/5 ROS 2 Jazzy (offizielle Anleitung docs.ros.org)"
sudo add-apt-repository -y universe
ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' \
    https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
CODENAME=$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME}}")
curl -fL -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${CODENAME}_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt install -y ros-jazzy-ros-base ros-dev-tools ros-jazzy-joy ros-jazzy-teleop-twist-joy \
    ros-jazzy-robot-state-publisher ros-jazzy-xacro
grep -q '/opt/ros/jazzy/setup.bash' ~/.bashrc || echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc

echo "== 4/5 I2C einschalten"
grep -q '^dtparam=i2c_arm=on' /boot/firmware/config.txt || echo 'dtparam=i2c_arm=on' | sudo tee -a /boot/firmware/config.txt

echo "== 5/5 Rechte für I2C, Controller und Bluetooth"
for group in i2c dialout input bluetooth; do
    getent group "$group" >/dev/null && sudo usermod -aG "$group" "$USER"
done

echo
echo "Fertig. Jetzt neu starten:  sudo reboot"
echo "Danach richtet Claude per 'ssh nova' das Repo und das Python-venv ein."
