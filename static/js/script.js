const form = document.getElementById("predict-form");
const runBtn = document.getElementById("run-btn");
const errorEl = document.getElementById("form-error");

const battFill = document.getElementById("batt-fill");
const pulseLine = document.getElementById("pulse-line");
const sohFigure = document.getElementById("soh-figure");
const statusChip = document.getElementById("status-chip");
const rulFigure = document.getElementById("rul-figure");
const riskFigure = document.getElementById("risk-figure");
const adviceBlock = document.getElementById("advice-block");

const FIELDS = [
  "cycle", "voltage", "current", "temperature",
  "capacity", "charge_time", "discharge_time", "internal_resistance",
];

const FILL_MAX_WIDTH = 180; // matches the .batt-track rect width in the SVG

function fillColorFor(status) {
  if (status === "Good") return "var(--good)";
  if (status === "Moderate") return "var(--warn)";
  return "var(--risk)";
}

function renderResult(result) {
  sohFigure.textContent = result.soh.toFixed(1);

  const width = (Math.max(0, Math.min(100, result.soh)) / 100) * FILL_MAX_WIDTH;
  battFill.style.fill = fillColorFor(result.status);
  battFill.setAttribute("width", width.toFixed(1));

  // redraw the pulse line each time so its "beat" replays on every reading
  pulseLine.style.transition = "none";
  pulseLine.setAttribute("stroke-dashoffset", "100");
  // force reflow so the transition below actually restarts
  void pulseLine.getBoundingClientRect();
  pulseLine.style.transition = "";
  requestAnimationFrame(() => {
    pulseLine.setAttribute("stroke-dashoffset", "0");
  });

  statusChip.textContent = `${result.status} — SOH ${result.soh}%`;
  statusChip.className = "status-chip is-" + result.status.toLowerCase();

  rulFigure.textContent = result.rul.toLocaleString();
  riskFigure.textContent = result.risk;
  riskFigure.className = "stat-value risk-" + result.risk;

  adviceBlock.innerHTML = "";
  if (result.recommendation && result.recommendation.length) {
    const ul = document.createElement("ul");
    result.recommendation.forEach((tip) => {
      const li = document.createElement("li");
      li.textContent = tip;
      ul.appendChild(li);
    });
    adviceBlock.appendChild(ul);
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorEl.textContent = "";

  const payload = {};
  for (const key of FIELDS) {
    payload[key] = document.getElementById(key).value;
  }

  runBtn.disabled = true;
  runBtn.querySelector("span").textContent = "Reading…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Something went wrong reading this cell.");
    }
    renderResult(data);
  } catch (err) {
    errorEl.textContent = err.message;
  } finally {
    runBtn.disabled = false;
    runBtn.querySelector("span").textContent = "Read cell health";
  }
});
