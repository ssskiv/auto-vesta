#!/usr/bin/env bash
# The external monitor is scanned out by the NVIDIA GPU. Asking xrandr to change
# its refresh rate makes that driver program 2560x1440@144 first (see Xorg.0.log,
# "Setting mode HDMI-1-0: 2560x1440_144") and the HDMI transmitter then locks up
# until the cable is unplugged. Do not modeset this output from here.
# Locking clocks only: a memory-clock jump is what makes the driver reprogram
# the port while Webots is running.
set -u
[ "${VESTA_DISPLAY_STABILIZE:-1}" = "0" ] && exit 0
command -v nvidia-settings >/dev/null 2>&1 || exit 0
nvidia-settings -a "[gpu:0]/GPUPowerMizerMode=1" >/dev/null 2>&1 || true
exit 0
