#!/bin/sh
# Opt-in from desktop/. Debian 12 plus the controls.sh dependencies:
# gedit python3-gi gir1.2-gtk-3.0 libpeas-1.0-0 libglib2.0-bin
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
plugins="$scratch/data/gedit/plugins"
mkdir -m 700 "$scratch/run"
mkdir -p "$plugins"
cp tests/gtk_keypad.py "$plugins/rtkeypad.py"
cat > "$plugins/rtkeypad.plugin" <<'EOF'
[Plugin]
Loader=python3
Module=rtkeypad
IAge=3
Name=Disposable test keypad
Description=Verify control lookup inside the isolated GTK editor.
EOF

# Never install a plugin in a real profile or change a shared settings store.
env -i PATH=/usr/bin:/bin HOME="$scratch" LANG=C.UTF-8 XDG_RUNTIME_DIR="$scratch/run" \
    XDG_DATA_HOME="$scratch/data" XDG_CONFIG_HOME="$scratch/config" \
    XDG_SESSION_TYPE=x11 GDK_BACKEND=x11 GSETTINGS_BACKEND=keyfile RT_TEST_KEYPAD=1 \
    xvfb-run -a -s "-screen 0 1440x900x24" dbus-run-session -- sh -ec '
        gsettings set org.gnome.gedit.plugins active-plugins "[\"rtkeypad\"]"
        gsettings set org.gnome.desktop.interface toolkit-accessibility true
        openbox >"$HOME/openbox.log" 2>&1 &
        wm=$!
        trap "kill $wm 2>/dev/null || true" EXIT
        for i in $(seq 1 100); do
            if xprop -root _NET_CLIENT_LIST_STACKING | grep -q WINDOW; then break; fi
            sleep 0.02
        done
        /usr/bin/python3 tests/controls_keypad.py "$@"
    ' sh "$@"
