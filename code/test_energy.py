"""Check that CodeCarbon reads real hardware energy counters on this machine.

Runs a 20 s idle baseline and a 20 s CPU-heavy load, then prints energy and
the measurement backend CodeCarbon used (RAPL/EMI vs. TDP estimate).
"""
import logging
import time
from multiprocessing import Pool, cpu_count

from codecarbon import OfflineEmissionsTracker

logging.basicConfig(level=logging.INFO)


def burn(seconds: float) -> int:
    end = time.time() + seconds
    x = 0
    while time.time() < end:
        x += sum(i * i for i in range(1000))
    return x


def measure(label: str, fn) -> None:
    tracker = OfflineEmissionsTracker(
        project_name=f"energy-test-{label}",
        country_iso_code=__import__("os").environ.get("CODECARBON_COUNTRY", "USA"),
        measure_power_secs=1,
        save_to_file=False,
        log_level="warning",
    )
    tracker.start()
    t0 = time.time()
    fn()
    dt = time.time() - t0
    tracker.stop()
    d = tracker.final_emissions_data
    print(f"\n== {label} ({dt:.1f}s) ==")
    print(f"  cpu_energy_kWh={d.cpu_energy:.6f}  gpu_energy_kWh={d.gpu_energy:.6f}  ram_energy_kWh={d.ram_energy:.6f}")
    print(f"  cpu_power_W={d.cpu_power:.1f}  gpu_power_W={d.gpu_power:.1f}  cpu_model={d.cpu_model}")
    print(f"  tracking_mode={getattr(d, 'tracking_mode', '?')}")


if __name__ == "__main__":
    measure("idle", lambda: time.sleep(20))
    with Pool(cpu_count()) as p:
        measure("cpu_load", lambda: p.map(burn, [20] * cpu_count()))
