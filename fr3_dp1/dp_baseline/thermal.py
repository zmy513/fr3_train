"""DP-only duty-cycle control for the GPU's reported software thermal target."""
import os
import subprocess
import time
import xml.etree.ElementTree as ET

from dp_baseline.scheduler import gpus


class ThermalPacing:
    def __init__(self):
        self.gpu = os.environ.get("FR3_DP_GPU_UUID")
        self.probe_at = 0.0
        self.pause_ratio = 0.0

    def pace(self, duration):
        clock = time.monotonic()
        if clock >= self.probe_at:
            self.probe_at = clock + 3
            try:
                samples = gpus()
                health = samples.get(self.gpu) if self.gpu else next(iter(samples.values()), None)
            except (OSError, ET.ParseError, subprocess.SubprocessError):
                health = None
            if health and health["temperature"] is not None:
                target = health["thermal_target"] or health["thermal_limit"]
                if target is not None:
                    temperature = health["temperature"]
                    soft_limited = "clocks_event_reason_sw_thermal_slowdown" in health["throttles"]
                    if soft_limited or temperature >= target - 2:
                        self.pause_ratio = min(1.0, self.pause_ratio + 0.15)
                    elif temperature >= target - 4:
                        self.pause_ratio = min(1.0, self.pause_ratio + 0.05)
                    elif temperature < target - 6:
                        self.pause_ratio = max(0.0, self.pause_ratio - 0.05)
        if self.pause_ratio:
            time.sleep(self.pause_ratio * duration)
        return time.monotonic() - clock
