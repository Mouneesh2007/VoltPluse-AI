"""Intelligent battery maintenance recommendation engine for VoltPulse."""

from __future__ import annotations

from typing import Any


def generate_recommendations(
    cleaned_inputs: dict[str, float | int],
    predictions: dict[str, Any],
) -> list[dict[str, str]]:
    """
    Generate prioritized, context-aware maintenance recommendations from ML predictions
    and submitted operating parameters.

    Note: Recommendations are advisory guidance based on model estimates and input thresholds;
    they do not guarantee future battery life or serve as a certified safety assessment.
    """
    recommendations: list[dict[str, str]] = []

    soh = float(predictions["soh"])
    rul = float(predictions["rul"])
    risk_label = str(predictions.get("risk_label", predictions.get("risk", "")))
    condition = str(predictions["condition"])
    out_of_range = bool(predictions.get("soh_out_of_range", False))

    temp = float(cleaned_inputs["temperature"])
    resistance = float(cleaned_inputs["internal_resistance"])
    cycles = int(cleaned_inputs["cycle_count"])
    voltage = float(cleaned_inputs["voltage"])
    current = float(cleaned_inputs["current"])
    charge_time = float(cleaned_inputs["charge_time"])
    usage_time = float(cleaned_inputs["usage_time"])

    if out_of_range:
        recommendations.append(
            {
                "priority": "high",
                "category": "Model Range Notice",
                "title": "Input Outside Typical Calibration Range",
                "message": (
                    "The predicted SOH fell outside the standard 0-105% physical range. "
                    "Verify sensor readings and unit scales before acting on this estimate."
                ),
            }
        )

    # Condition and Risk primary guidance
    if condition == "Critical" or soh < 60.0:
        recommendations.append(
            {
                "priority": "high",
                "category": "Battery Health",
                "title": "Urgent Qualified Assessment Recommended",
                "message": (
                    "Arrange a qualified battery assessment before relying on the battery "
                    "for demanding use, as estimated health is in the critical range."
                ),
            }
        )
    elif condition == "Poor" or soh < 75.0:
        recommendations.append(
            {
                "priority": "high",
                "category": "Battery Health",
                "title": "Schedule Professional Inspection",
                "message": (
                    "Schedule a professional battery inspection to evaluate capacity fade "
                    "and cell balance."
                ),
            }
        )

    if "High" in risk_label:
        recommendations.append(
            {
                "priority": "high",
                "category": "Failure Risk",
                "title": "Prioritize Diagnostic & Safety Checks",
                "message": (
                    "Prioritize battery inspection and follow manufacturer safety instructions, "
                    "as operating indicators align with elevated degradation or failure risk."
                ),
            }
        )
    elif "Medium" in risk_label:
        recommendations.append(
            {
                "priority": "medium",
                "category": "Failure Risk",
                "title": "Increase Monitoring Frequency",
                "message": (
                    "Track capacity, voltage stability, and thermal behaviour more closely over "
                    "upcoming charge cycles."
                ),
            }
        )

    # Parameter-specific operational advice
    if temp > 40.0:
        recommendations.append(
            {
                "priority": "high" if temp > 48.0 else "medium",
                "category": "Thermal Management",
                "title": "Reduce Thermal Exposure",
                "message": (
                    "Monitor battery temperature and avoid prolonged heat exposure or "
                    "high-power fast charging while the battery is warm."
                ),
            }
        )
    elif temp < 5.0:
        recommendations.append(
            {
                "priority": "medium",
                "category": "Thermal Management",
                "title": "Cold-Temperature Conditioning",
                "message": (
                    "Pre-condition the battery above freezing before fast charging or heavy "
                    "acceleration to limit lithium plating and voltage sag."
                ),
            }
        )

    if resistance >= 0.10:
        recommendations.append(
            {
                "priority": "high" if resistance >= 0.15 else "medium",
                "category": "Impedance",
                "title": "Inspect Connections & Internal Resistance",
                "message": (
                    "Consider inspecting battery terminals, busbars, and internal resistance, "
                    "as elevated impedance increases heat generation under load."
                ),
            }
        )

    if cycles >= 500:
        recommendations.append(
            {
                "priority": "medium",
                "category": "Cycle Aging",
                "title": "Track Long-Term Degradation Trends",
                "message": (
                    "Monitor battery capacity and degradation trends closely at high cycle counts, "
                    "and avoid repeated deep discharges near 0% state of charge."
                ),
            }
        )

    if rul < 50.0:
        recommendations.append(
            {
                "priority": "high",
                "category": "Lifespan Planning",
                "title": "Plan Preventive Maintenance or Replacement",
                "message": (
                    "Estimated remaining useful life before the 70% SOH threshold is low; "
                    "plan preventive servicing or pack refurbishment proactively."
                ),
            }
        )

    if charge_time > 240.0:
        recommendations.append(
            {
                "priority": "low",
                "category": "Charging Behaviour",
                "title": "Review Charging Duration & Charger Health",
                "message": (
                    "Extended charge duration may indicate slow constant-voltage balancing or "
                    "charger throttling; verify charger output and BMS balancing."
                ),
            }
        )

    if usage_time > 0 and current > 0 and voltage < 3.2:
        recommendations.append(
            {
                "priority": "medium",
                "category": "Voltage Stability",
                "title": "Avoid Deep Under-Load Voltage Sag",
                "message": (
                    "Measured operating voltage is low; avoid sustained high-current loads when "
                    "state of charge is low to reduce cell stress."
                ),
            }
        )

    if condition == "Good" and "Low" in risk_label and not recommendations:
        recommendations.append(
            {
                "priority": "low",
                "category": "Preventive Care",
                "title": "Maintain Optimal Operating Habits",
                "message": (
                    "Continue regular monitoring and follow recommended charging practices "
                    "(such as keeping routine daily charge between 20% and 80% when practical)."
                ),
            }
        )
    elif condition == "Good" and len(recommendations) == 0:
        recommendations.append(
            {
                "priority": "low",
                "category": "Preventive Care",
                "title": "Continue Routine Monitoring",
                "message": (
                    "Continue regular monitoring and follow recommended charging practices."
                ),
            }
        )

    # Sort by priority: high -> medium -> low
    priority_rank = {"high": 0, "medium": 1, "low": 2}
    recommendations.sort(key=lambda item: priority_rank.get(item["priority"], 3))
    return recommendations
