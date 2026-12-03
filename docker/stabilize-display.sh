#!/usr/bin/env bash
# External HDMI/DP on this laptop is scanned out by the NVIDIA GPU (names like
# HDMI-1-0). Two things drop that link while Webots is running, and the panel
# then holds the last frame until it is power-cycled:
#   * 2560x1440 above 60 Hz. GNOME also puts 144 Hz back after a hotplug.
#   * the NVIDIA HDMI audio function (PCI 0000:01:00.1) runtime-suspends.
#     Waking it retrains the same HDMI link.
# 60 Hz is the mode the monitor already advertises as preferred. Holding the
# HDMI PCM device open keeps the audio function from suspending.
set -u
[ "${VESTA_DISPLAY_STABILIZE:-1}" = "0" ] && exit 0
[ -n "${DISPLAY:-}" ] || exit 0
command -v xrandr >/dev/null 2>&1 || exit 0

cap="${VESTA_DISPLAY_HZ:-60}"
watch=0
[ "${1:-}" = "--watch" ] && watch=1

lock_clocks() {
    command -v nvidia-settings >/dev/null 2>&1 || return 0
    nvidia-settings -a "[gpu:0]/GPUPowerMizerMode=1" >/dev/null 2>&1 || true
}

hold_hdmi_audio() {
    command -v aplay >/dev/null 2>&1 || return 0
    aplay -L 2>/dev/null | grep -q '^hdmi:CARD=NVidia,DEV=0$' || return 0
    if [ -n "${HDMI_AUDIO_PID:-}" ] && kill -0 "$HDMI_AUDIO_PID" 2>/dev/null; then
        return 0
    fi
    aplay -D hdmi:CARD=NVidia,DEV=0 -f S16_LE -r 48000 -c 2 -t raw -q /dev/zero &
    HDMI_AUDIO_PID=$!
}

apply_rates() {
    local query actions
    query="$(xrandr --query 2>/dev/null)" || return 0
    actions="$(awk -v cap="$cap" '
    function rate_of(token, r) {
        r = token
        gsub(/[^0-9.]/, "", r)
        return r + 0
    }
    /^[^ ]/ {
        out = $1
        nvidia = (out ~ /^(HDMI|DP|DPY)-[0-9]+-[0-9]+$/ && $2 == "connected")
    }
    nvidia && $1 ~ /^[0-9]+x[0-9]+$/ {
        mode = $1
        starred = 0
        current = 0
        best = -1
        for (i = 2; i <= NF; i++) {
            r = rate_of($i)
            if (r <= 0) continue
            if (r <= cap + 0.05 && r > best) best = r
            if (index($i, "*") > 0) { starred = 1; current = r }
        }
        if (starred && current > cap + 0.05 && best > 0)
            printf "%s %s %.2f\n", out, mode, best
    }
    ' <<<"$query")"
    [ -n "$actions" ] || return 0
    local out mode rate
    while read -r out mode rate; do
        [ -n "${out:-}" ] || continue
        echo "stabilize-display: ${out} ${mode} -> ${rate} Hz (GNOME/драйвер вернули частоту выше ${cap} Гц, на ней HDMI NVIDIA гаснет)"
        xrandr --output "$out" --mode "$mode" --rate "$rate" \
            || echo "stabilize-display: не удалось переключить ${out}" >&2
    done <<<"$actions"
}

lock_clocks
apply_rates
if [ "$watch" = 1 ]; then
    echo "stabilize-display: слежу за HDMI NVIDIA, потолок ${cap} Гц, звуковой чип не засыпает"
    while true; do
        hold_hdmi_audio
        lock_clocks
        apply_rates
        sleep 3
    done
fi
hold_hdmi_audio
exit 0
