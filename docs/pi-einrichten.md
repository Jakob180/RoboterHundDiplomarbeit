# Raspberry Pi neu einrichten: Ubuntu 24.04 und ROS 2 Jazzy

**Vorbereitet, noch nicht umgesetzt** (Stand 3.12.2026): Der Betreuer hat ROS 2
empfohlen, ob es Pflicht ist, wird noch geklärt. Bis dahin bleibt Raspberry Pi
OS auf dem Pi. ROS 2 gibt es als fertige Pakete nur für Ubuntu, deshalb käme
dann auf den Pi 5 **Ubuntu Server 24.04 LTS** (wie am Laptop) und **ROS 2 Jazzy**
(gepflegt bis Mai 2029). Der Umstieg dauert ca. 1 bis 2 Stunden.

Danach ist der Pi wieder so erreichbar wie vorher: `ssh nova` vom Laptop
(Tailscale-Name `roboterhund-diplom`, Benutzer `roboterhund`).

## 1. Karte beschreiben (Raspberry Pi Imager)

Imager am Laptop: `sudo apt install rpi-imager`, oder am PC von raspberrypi.com.
Wenn möglich eine **zweite SD-Karte** nehmen, dann bleibt die alte als Reserve.

- Gerät: **Raspberry Pi 5**
- Betriebssystem: *Other general-purpose OS → Ubuntu → Ubuntu Server 24.04.x LTS (64-bit)*
- Speicher: die SD-Karte
- „Einstellungen bearbeiten“ (OS-Anpassung):
  - Hostname: `roboterhund-diplom`
  - Benutzer: `roboterhund`, Passwort selbst wählen und merken (braucht man für `sudo`)
  - WLAN: Name und Passwort vom WLAN daheim, Land `AT`
  - Zeitzone `Europe/Vienna`, Tastatur `de`
  - Dienste: SSH an, **nur Public Key**, diesen Schlüssel einfügen (vom Laptop):

        ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPV7vWc2rO0oTqzsjH/rBDws3P9J2m3sX6bfmlmCEWRr

    Wer auch vom PC direkt auf den Pi will, fügt dessen Schlüssel (`id_ed25519.pub`) in einer zweiten Zeile dazu.

Erster Start: Ubuntu richtet sich beim ersten Mal selbst ein (cloud-init),
das dauert ein paar Minuten und startet eventuell einmal neu.

## 2. Tailscale

**Vorher** in der Tailscale-Verwaltung (login.tailscale.com, *Machines*) den
alten Eintrag `roboterhund-diplom` löschen. Sonst heißt der neue Pi
`roboterhund-diplom-1` und `ssh nova` findet ihn nicht.

Am Pi anmelden: mit Bildschirm und Tastatur, oder per SSH über die IP-Adresse
aus der Geräteliste des Routers (`ssh roboterhund@<IP>`). Dann:

    curl -fsSL https://tailscale.com/install.sh | sh
    sudo tailscale up

Den angezeigten Link öffnen und mit dem Tailscale-Konto anmelden. Ab jetzt geht
vom Laptop `ssh nova` (die Warnung „host key changed“ räumt Claude am Laptop weg).

## 3. Pakete, ROS 2, I2C

Alles in einem Skript: `scripts/pi-einrichten.sh` auf den Pi kopieren
(`scp scripts/pi-einrichten.sh nova:`) und dort `bash pi-einrichten.sh` starten,
fragt nach dem Passwort, danach `sudo reboot`. Es macht dasselbe wie diese Befehle:

    # System aktuell, Werkzeuge
    grep Suites /etc/apt/sources.list.d/ubuntu.sources   # muss noble-updates und noble-backports enthalten
    sudo apt update && sudo apt full-upgrade -y
    sudo apt install -y python3-venv python3-dev build-essential git i2c-tools bluez curl software-properties-common python3-lgpio

    # ROS 2 Jazzy (offizielle Anleitung docs.ros.org, Stand 12/2026)
    sudo add-apt-repository -y universe
    export ROS_APT_SOURCE_VERSION=$(curl -fsSL -o /dev/null -w '%{url_effective}' https://github.com/ros-infrastructure/ros-apt-source/releases/latest | awk -F/ '{print $NF}')
    curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
    sudo dpkg -i /tmp/ros2-apt-source.deb
    sudo apt update && sudo apt install -y ros-jazzy-ros-base ros-dev-tools ros-jazzy-joy ros-jazzy-teleop-twist-joy ros-jazzy-robot-state-publisher ros-jazzy-xacro
    echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc

    # I2C einschalten und Rechte für I2C, Controller, Bluetooth
    grep -q '^dtparam=i2c_arm=on' /boot/firmware/config.txt || echo 'dtparam=i2c_arm=on' | sudo tee -a /boot/firmware/config.txt
    sudo usermod -aG i2c,dialout,input,bluetooth roboterhund
    sudo reboot

Dauert je nach WLAN 10 bis 20 Minuten. Keine graphischen Programme: RViz läuft
später am Laptop, nicht am Pi.

## 4. Repo und Python (macht Claude per `ssh nova`, ohne sudo)

    git clone https://github.com/Jakob180/RoboterHundDiplomarbeit.git ~/nova
    python3 -m venv --system-site-packages ~/nova/.venv
    ~/nova/.venv/bin/python -m pip install -r ~/nova/requirements-pi.txt
    mkdir -p ~/nova-test

`--system-site-packages`, damit das venv auch die Python-Teile von ROS sieht
(rclpy kommt aus `/opt/ros/jazzy`, braucht aber Pakete aus dem System).

## 5. Prüfen

    i2cdetect -y 1                                   # 40 (PCA9685), 68 (Lagesensor), 70
    ros2 doctor --report | head                      # ROS 2 läuft
    cd ~/nova && NOVA_SIM=1 .venv/bin/python src/controller.py --dry --seconds 5
    .venv/bin/python src/servo_test.py zeit          # I2C-Zeit, bewegt nichts
    .venv/bin/python src/gamepad.py                  # Controller (erst koppeln)
