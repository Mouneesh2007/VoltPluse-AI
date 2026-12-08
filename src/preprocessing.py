"""Data preprocessing, condition mapping, and in-memory physics calibration for VoltPulse.

Note: Per project requirements, this module does NOT load, execute, or require any external
CSV/MAT dataset files. Training calibration trajectories are generated strictly in memory using
electrochemical lithium-ion degradation equations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.validation import FEATURE_ORDER

# End-of-life threshold used to define Remaining Useful Life (RUL)
EOL_SOH_THRESHOLD = 70.0

# Configurable project-defined indicative SOH categories (not certified universal standards)
SOH_CONDITION_THRESHOLDS = [
    (
        "Good",
        90.0,
        100.0,
        "Battery health is strong with minimal capacity degradation relative to baseline.",
    ),
    (
        "Moderate",
        75.0,
        89.999999,
        "Battery shows expected aging signs; routine monitoring and balanced charging are advised.",
    ),
    (
        "Poor",
        60.0,
        74.999999,
        "Noticeable capacity fade and elevated degradation indicators; schedule a diagnostic check.",
    ),
    (
        "Critical",
        float("-inf"),
        59.999999,
        "Significant degradation detected below project threshold; qualified assessment is recommended.",
    ),
]

RISK_LABELS = ["Low Risk", "Medium Risk", "High Risk"]

RISK_EXPLANATIONS = {
    "Low Risk": "The model identifies relatively favourable battery operating conditions.",
    "Medium Risk": "The model identifies conditions that may require closer monitoring.",
    "High Risk": "The model identifies conditions associated with increased degradation or failure risk.",
}


def build_feature_dataframe(model_features: dict[str, float]) -> pd.DataFrame:
    """Create a single-row DataFrame preserving exact feature names and order."""
    missing = [feat for feat in FEATURE_ORDER if feat not in model_features]
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")

    ordered_row = {feat: float(model_features[feat]) for feat in FEATURE_ORDER}
    return pd.DataFrame([ordered_row], columns=FEATURE_ORDER)


def classify_soh_condition(soh_value: float) -> dict[str, Any]:
    """
    Classify predicted SOH percentage into project-defined indicative condition categories.
    Flags predictions outside the physically meaningful [0, 105]% range rather than silently clipping.
    """
    is_out_of_range = soh_value < 0.0 or soh_value > 105.0
    if soh_value >= 90.0:
        condition = "Good"
        description = SOH_CONDITION_THRESHOLDS[0][3]
    elif soh_value >= 75.0:
        condition = "Moderate"
        description = SOH_CONDITION_THRESHOLDS[1][3]
    elif soh_value >= 60.0:
        condition = "Poor"
        description = SOH_CONDITION_THRESHOLDS[2][3]
    else:
        condition = "Critical"
        description = SOH_CONDITION_THRESHOLDS[3][3]

    return {
        "condition": condition,
        "description": description,
        "is_out_of_range": is_out_of_range,
        "standard_disclaimer": (
            "Project-defined indicative category based on ML SOH output; "
            "not a certified universal battery-health standard."
        ),
    }


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and enforce numeric schema on a feature DataFrame."""
    cleaned = df.copy()
    for col in FEATURE_ORDER:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    cleaned = cleaned.dropna(subset=FEATURE_ORDER)
    cleaned = cleaned.drop_duplicates()
    for col in FEATURE_ORDER:
        cleaned = cleaned[np.isfinite(cleaned[col])]
    return cleaned


def generate_in_memory_calibration_data(seed: int = 42) -> pd.DataFrame:
    """
    Generate an in-memory physics-informed lithium-ion battery degradation calibration frame.

    Covers three representative EV Li-ion architectures so manual inputs across standard cells,
    light-EV modules, and full EV battery packs produce physically coherent predictions without
    relying on any external dataset files:
      - Cell-scale Li-ion (e.g., 18650/21700: 1.8-5.0 Ah, 3.6-3.75 V nominal, 0.025-0.055 Ohm)
      - Module-scale Li-ion (15-45 Ah, 48-96 V nominal, 0.03-0.12 Ohm)
      - Pack-scale EV Li-ion (50-100 Ah, 320-410 V nominal, 0.04-0.18 Ohm)

    Returns a DataFrame with FEATURE_ORDER columns plus `soh`, `rul`, `risk_label`, `battery_id`.
    """
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    architectures = [
        # (name, count, c_nom_range, v_nom_range, r0_range, max_cycles_range, c_rate_range)
        ("cell", 24, (1.8, 5.0), (3.20, 3.80), (0.025, 0.055), (650, 1150), (0.4, 1.8)),
        ("aux_lv", 12, (20.0, 80.0), (12.0, 28.0), (0.008, 0.035), (700, 1250), (0.2, 1.0)),
        ("module", 14, (15.0, 45.0), (48.0, 96.0), (0.030, 0.110), (900, 1550), (0.3, 1.4)),
        ("pack_400v", 14, (50.0, 100.0), (320.0, 420.0), (0.045, 0.160), (1100, 1850), (0.25, 1.2)),
        ("pack_800v", 12, (70.0, 125.0), (650.0, 820.0), (0.040, 0.140), (1200, 2000), (0.3, 1.5)),
    ]

    battery_idx = 0
    for arch_name, n_units, c_rng, v_rng, r_rng, max_cyc_rng, crate_rng in architectures:
        for _ in range(n_units):
            battery_idx += 1
            battery_id = f"{arch_name}_{battery_idx:03d}"

            c_nom = float(rng.uniform(*c_rng))
            v_nom = float(rng.uniform(*v_rng))
            r0 = float(rng.uniform(*r_rng))
            base_temp = float(rng.uniform(20.0, 44.0))
            nominal_c_rate = float(rng.uniform(*crate_rng))
            total_cycles = int(rng.integers(max_cyc_rng[0], max_cyc_rng[1]))

            # Degradation rate parameters per physical unit
            sei_alpha = float(rng.uniform(0.0022, 0.0042))
            linear_beta = float(rng.uniform(0.00018, 0.00046))

            # Sample ~95 cycles along the battery's lifespan
            sampled_cycles = np.unique(
                np.concatenate([
                    np.array([1, 5, 10, 25]),
                    np.linspace(30, total_cycles, 90, dtype=int),
                ])
            )

            # First pass: compute true physical SOH trajectory to find EOL cycle (SOH <= 70%)
            temp_series = []
            soh_series = []
            current_series = []
            for cyc in sampled_cycles:
                cyc_temp = float(np.clip(base_temp + rng.normal(0.0, 3.2) + 0.004 * cyc, -10.0, 65.0))
                cyc_current = float(max(0.2, c_nom * nominal_c_rate * rng.uniform(0.75, 1.35)))
                c_rate_actual = cyc_current / c_nom

                temp_stress = 1.0 + 0.018 * max(0.0, cyc_temp - 28.0) + 0.012 * max(0.0, 15.0 - cyc_temp)
                rate_stress = 1.0 + 0.22 * max(0.0, c_rate_actual - 0.8)

                fade_fraction = (
                    sei_alpha * np.sqrt(cyc) * (temp_stress ** 0.45)
                    + linear_beta * cyc * temp_stress * rate_stress
                )
                soh = float(np.clip(100.0 * (1.0 - fade_fraction) + rng.normal(0.0, 0.35), 32.0, 100.0))

                temp_series.append(cyc_temp)
                soh_series.append(soh)
                current_series.append(cyc_current)

            # Locate EOL cycle where SOH crosses EOL_SOH_THRESHOLD (70%)
            eol_cycle = total_cycles
            for idx_s, soh_val in enumerate(soh_series):
                if soh_val <= EOL_SOH_THRESHOLD:
                    eol_cycle = int(sampled_cycles[idx_s])
                    break
            else:
                # Extrapolate EOL linearly from final slope if battery stayed above 70%
                last_soh = soh_series[-1]
                if last_soh > EOL_SOH_THRESHOLD and last_soh < 99.5:
                    avg_loss_per_cycle = max(0.015, (100.0 - last_soh) / float(sampled_cycles[-1]))
                    eol_cycle = int(sampled_cycles[-1] + (last_soh - EOL_SOH_THRESHOLD) / avg_loss_per_cycle)

            for cyc, cyc_temp, soh, cyc_current in zip(sampled_cycles, temp_series, soh_series, current_series):
                rul = float(max(0.0, eol_cycle - int(cyc)))
                capacity = float(max(0.05, c_nom * (soh / 100.0)))

                # Internal resistance grows nonlinearly as SOH degrades
                degradation_ratio = (100.0 - soh) / 100.0
                r_factor = 1.0 + 2.9 * degradation_ratio + 3.2 * (degradation_ratio ** 2)
                if cyc_temp < 10.0:
                    r_factor *= 1.0 + 0.025 * (10.0 - cyc_temp)
                internal_resistance = float(max(0.001, r0 * r_factor * rng.uniform(0.96, 1.04)))

                # Operating voltage drops with lower SOH and IR drop under load
                soc_factor = float(rng.uniform(0.88, 1.04))
                ir_scale = 0.25 if arch_name in {"pack_400v", "pack_800v"} else 1.0
                ir_drop = min(0.18 * v_nom, cyc_current * internal_resistance * ir_scale)
                voltage = float(max(2.4, v_nom * soc_factor * (0.94 + 0.06 * (soh / 100.0)) - ir_drop))

                # Usage (discharge) time in minutes based on usable capacity, DoD, and load current
                dod = float(rng.uniform(0.25, 0.90))
                discharge_time = float(np.clip(60.0 * (capacity * dod) / cyc_current, 3.0, 600.0))

                # Charge time in minutes (increases slightly at high internal resistance due to CV tail)
                chg_c_rate = float(rng.uniform(0.35, 0.95))
                charge_time = float(
                    np.clip((60.0 / chg_c_rate) * (0.85 + 0.35 * degradation_ratio) * rng.uniform(0.85, 1.15), 15.0, 480.0)
                )

                # Deterministic documented Risk classification
                r_ratio = internal_resistance / r0
                if (
                    soh < 68.0
                    or rul < 40.0
                    or (cyc_temp > 48.0 and soh < 84.0)
                    or r_ratio > 2.05
                ):
                    risk_label = "High Risk"
                elif (
                    soh < 84.0
                    or rul < 180.0
                    or cyc_temp > 38.0
                    or cyc_temp < 5.0
                    or r_ratio > 1.40
                ):
                    risk_label = "Medium Risk"
                else:
                    risk_label = "Low Risk"

                records.append(
                    {
                        "battery_id": battery_id,
                        "cycle_count": int(cyc),
                        "voltage": round(voltage, 4),
                        "current": round(cyc_current, 4),
                        "temperature": round(cyc_temp, 2),
                        "capacity": round(capacity, 4),
                        "charge_time": round(charge_time, 2),
                        "discharge_time": round(discharge_time, 2),
                        "internal_resistance": round(internal_resistance, 6),
                        "soh": round(soh, 3),
                        "rul": round(rul, 2),
                        "risk_label": risk_label,
                    }
                )

    return pd.DataFrame(records)
