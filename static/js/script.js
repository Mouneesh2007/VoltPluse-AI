/* VoltPulse Frontend Controller & Chart.js Visualizations */

(() => {
  "use strict";

  const dataElement = document.getElementById("voltPulseData");
  const appBootstrap = dataElement ? JSON.parse(dataElement.textContent) : {};
  const validationSchema = appBootstrap.validationSchema || {};
  const savedMetrics = appBootstrap.metrics || {};

  const form = document.getElementById("predictionForm");
  const predictBtn = document.getElementById("predictBtn");
  const resetBtn = document.getElementById("resetBtn");
  const formErrorBanner = document.getElementById("formErrorBanner");
  const resultsSection = document.getElementById("resultsSection");
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  const liveLogBody = document.getElementById("liveLogBody");
  const clearLogBtn = document.getElementById("clearLogBtn");

  let sohGaugeChart = null;
  let paramsChart = null;
  let modelMetricsChart = null;
  let isSubmitting = false;
  const liveSessionEntries = [];

  // Mobile navigation toggle
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });

    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  if (clearLogBtn) {
    clearLogBtn.addEventListener("click", () => {
      liveSessionEntries.length = 0;
      renderLiveSessionLog();
    });
  }

  function clearValidationErrors() {
    if (formErrorBanner) {
      formErrorBanner.classList.add("hidden");
      formErrorBanner.textContent = "";
    }
    Object.keys(validationSchema).forEach((field) => {
      const input = document.getElementById(field);
      const errSpan = document.getElementById(`error-${field}`);
      if (input) input.classList.remove("is-invalid");
      if (errSpan) errSpan.textContent = "";
    });
  }

  function showFieldErrors(errors) {
    Object.entries(errors).forEach(([field, msg]) => {
      const input = document.getElementById(field);
      const errSpan = document.getElementById(`error-${field}`);
      if (input) input.classList.add("is-invalid");
      if (errSpan) errSpan.textContent = msg;
    });
  }

  function showBannerError(message) {
    if (!formErrorBanner) return;
    formErrorBanner.textContent = message;
    formErrorBanner.classList.remove("hidden");
  }

  function validateClientInputs() {
    const payload = {};
    const errors = {};

    Object.entries(validationSchema).forEach(([field, rules]) => {
      const input = document.getElementById(field);
      const raw = input ? input.value.trim() : "";

      if (raw === "") {
        errors[field] = `${rules.label} is required.`;
        return;
      }

      const num = Number(raw);
      if (!Number.isFinite(num)) {
        errors[field] = `${rules.label} must be a valid finite number.`;
        return;
      }

      if (rules.integer && (!Number.isInteger(num) || raw.includes("."))) {
        errors[field] = `${rules.label} must be a whole integer.`;
        return;
      }

      if (num < 0 && rules.min >= 0) {
        errors[field] = `${rules.label} cannot be negative.`;
        return;
      }

      if (num < rules.min || num > rules.max) {
        errors[field] = `${rules.label} must be between ${rules.min} and ${rules.max} ${rules.unit}.`;
        return;
      }

      payload[field] = rules.integer ? parseInt(raw, 10) : num;
    });

    return { isValid: Object.keys(errors).length === 0, payload, errors };
  }

  function setLoadingState(loading) {
    isSubmitting = loading;
    if (!predictBtn) return;
    predictBtn.disabled = loading;
    const labelSpan = predictBtn.querySelector(".btn-label");
    const spinnerSpan = predictBtn.querySelector(".btn-spinner");
    if (labelSpan) labelSpan.classList.toggle("hidden", loading);
    if (spinnerSpan) spinnerSpan.classList.toggle("hidden", !loading);
  }

  function getConditionColor(condition) {
    switch (condition) {
      case "Good":
        return "#4F8A55";
      case "Moderate":
        return "#65733B";
      case "Poor":
        return "#D69A36";
      case "Critical":
      default:
        return "#C65B50";
    }
  }

  function renderResults(data) {
    const preds = data.predictions;
    const inputs = data.inputs;
    const modelInfo = data.model_information || {};

    resultsSection.classList.remove("hidden", "fade-in");
    void resultsSection.offsetWidth; // restart animation cleanly
    resultsSection.classList.add("fade-in");

    // Model info pill
    const metaPill = document.getElementById("modelMetaPill");
    if (metaPill) {
      metaPill.innerHTML = `<i class="fa-solid fa-circle-check"></i> Model v${modelInfo.model_version || "1.0.0"} &bull; Physics-Calibrated (No External Dataset)`;
    }

    // Out-of-range flag
    const outOfRangeNotice = document.getElementById("outOfRangeNotice");
    const outOfRangeText = document.getElementById("outOfRangeText");
    if (preds.soh_out_of_range && outOfRangeNotice && outOfRangeText) {
      outOfRangeText.textContent = `Predicted SOH (${preds.soh}%) is outside the typical 0–105% physical range. Check sensor scale or units.`;
      outOfRangeNotice.classList.remove("hidden");
    } else if (outOfRangeNotice) {
      outOfRangeNotice.classList.add("hidden");
    }

    // Card 1: SOH & circular ring
    const sohClamped = Math.max(0, Math.min(100, preds.soh));
    const conditionColor = getConditionColor(preds.condition);
    document.getElementById("resSoh").textContent = `${preds.soh.toFixed(2)}%`;
    document.getElementById("resSohBadge").textContent = preds.condition;

    const ring = document.getElementById("sohRingProgress");
    if (ring) {
      const circumference = 2 * Math.PI * 50;
      const offset = circumference * (1 - sohClamped / 100);
      ring.style.strokeDasharray = circumference.toFixed(2);
      ring.style.strokeDashoffset = offset.toFixed(2);
      ring.style.stroke = conditionColor;
    }

    // Card 2: RUL
    document.getElementById("resRul").textContent = preds.rul.toFixed(1);
    document.getElementById("resRulNote").textContent = preds.rul_note || "";

    // Card 3: Failure Risk
    const riskBadge = document.getElementById("resRiskBadge");
    riskBadge.textContent = (preds.risk_label || preds.risk).toUpperCase();
    riskBadge.className = "risk-pill";
    if (preds.risk === "Low") riskBadge.classList.add("risk-low");
    else if (preds.risk === "Medium") riskBadge.classList.add("risk-medium");
    else riskBadge.classList.add("risk-high");

    const confEl = document.getElementById("resRiskConfidence");
    if (confEl) {
      confEl.textContent =
        preds.risk_model_confidence !== null && preds.risk_model_confidence !== undefined
          ? `Model Class Confidence (uncalibrated): ${preds.risk_model_confidence.toFixed(1)}%`
          : "";
    }
    document.getElementById("resRiskExplanation").textContent = preds.risk_explanation || "";
    document.getElementById("resRiskDisclaimer").textContent = preds.risk_safety_disclaimer || "";

    // Card 4: Battery Condition
    const condTitle = document.getElementById("resCondition");
    condTitle.textContent = preds.condition;
    condTitle.style.color = conditionColor;

    const condFill = document.getElementById("conditionBarFill");
    if (condFill) {
      condFill.style.width = `${sohClamped}%`;
      condFill.style.backgroundColor = conditionColor;
    }
    document.getElementById("resConditionDesc").textContent = preds.condition_description || "";
    document.getElementById("resConditionDisclaimer").textContent = preds.condition_disclaimer || "";

    // Charts & Recommendations
    renderSohGaugeChart(preds.soh, conditionColor);
    renderParametersChart(inputs);
    renderRecommendations(data.recommendations || []);
    appendLiveSessionLog(inputs, preds);

    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function appendLiveSessionLog(inputs, preds) {
    liveSessionEntries.unshift({
      timestamp: new Date().toLocaleTimeString(),
      cycle_count: inputs.cycle_count,
      voltage: inputs.voltage,
      temperature: inputs.temperature,
      capacity: inputs.capacity,
      internal_resistance: inputs.internal_resistance,
      soh: preds.soh,
      rul: preds.rul,
      risk: preds.risk_label || preds.risk,
      condition: preds.condition,
    });
    renderLiveSessionLog();
  }

  function renderLiveSessionLog() {
    if (!liveLogBody) return;
    liveLogBody.innerHTML = "";
    liveSessionEntries.forEach((entry) => {
      const tr = document.createElement("tr");
      const cells = [
        entry.timestamp,
        String(entry.cycle_count),
        `${entry.voltage} V`,
        `${entry.temperature} °C`,
        `${entry.capacity} Ah`,
        `${entry.internal_resistance} Ω`,
        `${entry.soh.toFixed(2)}%`,
        `${entry.rul.toFixed(1)} cyc`,
        entry.risk,
        entry.condition,
      ];
      cells.forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
      liveLogBody.appendChild(tr);
    });
  }

  function renderSohGaugeChart(sohValue, activeColor) {
    const canvas = document.getElementById("sohGaugeChart");
    if (!canvas || typeof Chart === "undefined") return;

    const clamped = Math.max(0, Math.min(100, sohValue));
    const loss = Math.max(0, 100 - clamped);

    if (sohGaugeChart) sohGaugeChart.destroy();
    sohGaugeChart = new Chart(canvas, {
      type: "doughnut",
      data: {
        labels: ["Retained SOH (%)", "Estimated Capacity Loss (%)"],
        datasets: [
          {
            data: [clamped, loss],
            backgroundColor: [activeColor, "#E9EEDC"],
            borderColor: ["#FFFFFF", "#FFFFFF"],
            borderWidth: 3,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        rotation: -90,
        circumference: 180,
        cutout: "72%",
        plugins: {
          legend: {
            position: "bottom",
            labels: { color: "#25291F", font: { family: "Inter", size: 12 } },
          },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.label}: ${ctx.parsed.toFixed(2)}%`,
            },
          },
        },
      },
    });
  }

  function renderParametersChart(inputs) {
    const canvas = document.getElementById("paramsChart");
    if (!canvas || typeof Chart === "undefined") return;

    const entries = Object.entries(validationSchema).map(([field, rules]) => {
      const val = Number(inputs[field]);
      const span = rules.max - rules.min;
      // Use log-scaled percentage for wide-range metrics (>500 span) so small cell values remain visible
      let pct;
      if (rules.max >= 500 && val > 0) {
        const logMin = Math.log10(Math.max(rules.min, 0.01) + 1);
        const logMax = Math.log10(rules.max + 1);
        const logVal = Math.log10(val + 1);
        pct = Math.max(2, Math.min(100, ((logVal - logMin) / (logMax - logMin)) * 100));
      } else {
        pct = Math.max(2, Math.min(100, ((val - rules.min) / span) * 100));
      }
      return {
        label: `${rules.label} (${val} ${rules.unit})`,
        rawDisplay: `${val} ${rules.unit}`,
        pct: Number(pct.toFixed(1)),
      };
    });

    if (paramsChart) paramsChart.destroy();
    paramsChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: entries.map((e) => e.label),
        datasets: [
          {
            label: "Position in Operating Range (%)",
            data: entries.map((e) => e.pct),
            backgroundColor: "#65733B",
            borderRadius: 6,
            barThickness: 18,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            min: 0,
            max: 100,
            title: { display: true, text: "Normalized Scale Within Field Bounds (%)", color: "#777D70" },
            grid: { color: "#E5E8DD" },
            ticks: { color: "#777D70" },
          },
          y: {
            grid: { display: false },
            ticks: { color: "#25291F", font: { size: 11 } },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const item = entries[ctx.dataIndex];
                return `Submitted: ${item.rawDisplay} (${item.pct}% of range scale)`;
              },
            },
          },
        },
      },
    });
  }

  function renderRecommendations(recs) {
    const container = document.getElementById("recommendationsList");
    if (!container) return;
    container.innerHTML = "";

    if (!recs.length) {
      container.innerHTML = "<p>No specific maintenance actions flagged for these parameters.</p>";
      return;
    }

    recs.forEach((rec) => {
      const card = document.createElement("div");
      card.className = `rec-item priority-${rec.priority}`;

      const top = document.createElement("div");
      top.className = "rec-top";

      const title = document.createElement("span");
      title.className = "rec-title";
      title.textContent = rec.title;

      const badges = document.createElement("div");
      badges.className = "rec-badges";

      const catBadge = document.createElement("span");
      catBadge.className = "rec-badge badge-cat";
      catBadge.textContent = rec.category;

      const priBadge = document.createElement("span");
      priBadge.className = `rec-badge badge-${rec.priority}`;
      priBadge.textContent = `${rec.priority} priority`;

      badges.append(catBadge, priBadge);
      top.append(title, badges);

      const msg = document.createElement("p");
      msg.className = "rec-msg";
      msg.textContent = rec.message;

      card.append(top, msg);
      container.appendChild(card);
    });
  }

  function renderModelPerformanceChart() {
    const canvas = document.getElementById("modelMetricsChart");
    if (!canvas || typeof Chart === "undefined" || !savedMetrics.soh_model) return;

    const sohR2 = Number((savedMetrics.soh_model.test.r2 * 100).toFixed(2));
    const rulR2 = Number((savedMetrics.rul_model.test.r2 * 100).toFixed(2));
    const riskAcc = Number((savedMetrics.risk_model.test.accuracy * 100).toFixed(2));
    const riskF1 = Number((savedMetrics.risk_model.test.f1_weighted * 100).toFixed(2));

    if (modelMetricsChart) modelMetricsChart.destroy();
    modelMetricsChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: [
          "SOH Test R² (%)",
          "RUL Test R² (%)",
          "Risk Test Accuracy (%)",
          "Risk Test F1-Score (%)",
        ],
        datasets: [
          {
            label: "Random Forest (Test Set)",
            data: [sohR2, rulR2, riskAcc, riskF1],
            backgroundColor: ["#65733B", "#87965A", "#414C27", "#4F8A55"],
            borderRadius: 8,
            maxBarThickness: 56,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 0,
            max: 100,
            grid: { color: "#E5E8DD" },
            ticks: { color: "#777D70", callback: (v) => `${v}%` },
          },
          x: {
            grid: { display: false },
            ticks: { color: "#25291F" },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.parsed.y}%`,
            },
          },
        },
      },
    });
  }

  if (form) {
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (isSubmitting) return;

      clearValidationErrors();
      const validation = validateClientInputs();
      if (!validation.isValid) {
        showFieldErrors(validation.errors);
        showBannerError("Please fix the highlighted input fields before running prediction.");
        return;
      }

      setLoadingState(true);
      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(validation.payload),
        });

        const data = await response.json();
        if (!response.ok || !data.success) {
          if (data.errors) showFieldErrors(data.errors);
          showBannerError(data.error || "Prediction request failed. Please check your inputs.");
          return;
        }

        renderResults(data);
      } catch (_err) {
        showBannerError("Unable to reach the VoltPulse backend server. Please verify Flask is running.");
      } finally {
        setLoadingState(false);
      }
    });
  }

  if (resetBtn && form) {
    resetBtn.addEventListener("click", () => {
      form.reset();
      clearValidationErrors();
      if (resultsSection) resultsSection.classList.add("hidden");
    });
  }

  renderModelPerformanceChart();
})();
