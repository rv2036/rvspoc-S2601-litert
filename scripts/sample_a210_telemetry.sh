#!/usr/bin/env bash
# Copyright 2026 The LiteRT Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

set -euo pipefail

telemetry_pid="${1:-}"
telemetry_interval="${A210_TELEMETRY_INTERVAL:-1}"

if [[ -z "${telemetry_pid}" || ! "${telemetry_pid}" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 PID" >&2
  exit 2
fi

sample_once() {
  local timestamp
  timestamp="$(date +%s.%N)"
  local frequency_path
  for frequency_path in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq; do
    [[ -r "${frequency_path}" ]] || continue
    local cpu_id="${frequency_path#/sys/devices/system/cpu/cpu}"
    cpu_id="${cpu_id%%/*}"
    echo "SAMPLE,time=${timestamp},kind=frequency,cpu=${cpu_id},value_khz=$(<"${frequency_path}")"
  done
  local temperature_path
  for temperature_path in /sys/class/thermal/thermal_zone[0-9]*/temp; do
    [[ -r "${temperature_path}" ]] || continue
    local zone_id="${temperature_path#/sys/class/thermal/thermal_zone}"
    zone_id="${zone_id%%/*}"
    local zone_type="unknown"
    local zone_type_path="/sys/class/thermal/thermal_zone${zone_id}/type"
    if [[ -r "${zone_type_path}" ]]; then
      zone_type="$(<"${zone_type_path}")"
    fi
    echo "SAMPLE,time=${timestamp},kind=temperature,zone=${zone_id},type=${zone_type},value_mC=$(<"${temperature_path}")"
  done
}

while kill -0 "${telemetry_pid}" 2>/dev/null; do
  sample_once
  sleep "${telemetry_interval}"
done
sample_once
