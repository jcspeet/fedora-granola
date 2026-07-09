#!/usr/bin/env bash
# eatmo - cross-distro system dependency installer (Fedora / Debian / Ubuntu)
set -e

REPO_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

echo "Installing system dependencies..."

if command -v dnf >/dev/null 2>&1; then
    echo "Detected dnf (Fedora / RHEL)."
    sudo dnf install -y \
        python3-pip \
        python3-gobject \
        python3-gobject-devel \
        gtk4 \
        libadwaita \
        python3-devel \
        gcc \
        portaudio \
        portaudio-devel \
        pipewire \
        pipewire-pulseaudio \
        pipewire-utils \
        pulseaudio-utils \
        gobject-introspection-devel \
        cairo-gobject-devel \
        pkg-config
elif command -v apt-get >/dev/null 2>&1; then
    echo "Detected apt (Debian / Ubuntu)."
    # A broken/unsigned third-party repo shouldn't abort the whole install;
    # the eatmo packages come from the official Debian/Ubuntu repos.
    sudo apt-get update || echo "warning: apt-get update reported errors (continuing)"
    sudo apt-get install -y \
        python3-pip \
        python3-venv \
        python3-dev \
        python3-gi \
        python3-gi-cairo \
        gir1.2-gtk-4.0 \
        gir1.2-adw-1 \
        libgtk-4-1 \
        libadwaita-1-0 \
        gcc \
        libportaudio2 \
        portaudio19-dev \
        libgirepository1.0-dev \
        libcairo2-dev \
        pkg-config \
        pipewire \
        pipewire-pulse \
        pulseaudio-utils \
        wireplumber
else
    echo "ERROR: neither dnf nor apt-get was found." >&2
    echo "Install the equivalent GTK4/libadwaita, PyGObject, PortAudio and" >&2
    echo "PipeWire/PulseAudio packages manually, then re-run from 'Creating" >&2
    echo "virtual environment' below. See README.md for the package list." >&2
    exit 1
fi

echo "Creating virtual environment..."
python3 -m venv --system-site-packages "$REPO_DIR/venv"

echo "Installing Python dependencies..."
"$REPO_DIR/venv/bin/pip" install --upgrade pip
"$REPO_DIR/venv/bin/pip" install -r "$REPO_DIR/requirements.txt"

echo "Installing desktop launcher and icon..."
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
DESKTOP_DIR="$HOME/.local/share/applications"
mkdir -p "$ICON_DIR" "$DESKTOP_DIR"
cp "$REPO_DIR/eatmo.svg" "$ICON_DIR/eatmo.svg"
# Bake the real install path into the launcher's Exec line.
sed "s|^Exec=.*|Exec=$REPO_DIR/launch.sh|" "$REPO_DIR/eatmo.desktop" \
    > "$DESKTOP_DIR/eatmo.desktop"
gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" 2>/dev/null || true
update-desktop-database "$DESKTOP_DIR" 2>/dev/null || true

echo ""
echo "Installation complete!"
echo ""
echo "eatmo should now appear in your application launcher."
echo "On first launch, open Settings and enter your API key."
echo ""
echo "Or add the API key to ~/.config/eatmo/config.env"
