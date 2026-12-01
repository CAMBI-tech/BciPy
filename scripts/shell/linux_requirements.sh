#!/bin/bash
###### Install Common Linux Requirements #######
# Usage: bash scripts/shell/linux_requirements.sh [--headless]
set -euo pipefail

HEADLESS=false
for arg in "$@"; do
  case "$arg" in
    --headless) HEADLESS=true ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

export DEBIAN_FRONTEND=noninteractive

$SUDO apt-get update
$SUDO apt-get install -y \
  build-essential \
  libgtk-3-dev \
  freeglut3-dev \
  libfreetype6-dev \
  portaudio19-dev \
  libsndfile1-dev \
  libxcb-cursor0 \
  libxkbcommon-x11-0 \
  libxcb-icccm4 \
  libxcb-keysyms1 \
  libxcb-shape0 \
  libxcb-xkb1

# run headless without a display connected. All commands must have xvfb-run preceding them.
# ex. $ xvfb-run pytest
if [ "$HEADLESS" = true ]; then
  $SUDO apt-get install -y xvfb
fi

# Dev packages may be required. Uncomment the correct version.
# sudo apt-get install -y python3.9-tk python3.9-dev
# sudo apt-get install -y python3.10-tk python3.10-dev
