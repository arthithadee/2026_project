// --- Section Navigation ---
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel-section").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.section).classList.add("active");
  });
});

// --- Render Detection Result ---
function renderResult(data) {
  const banner = document.getElementById("verdict-banner");
  banner.className = "verdict-banner " + (data.is_attack ? "attack" : "safe");

  document.getElementById("verdict-source").textContent = data.source.toUpperCase();
  document.getElementById("verdict-text").textContent = data.verdict;
  document.getElementById("verdict-family").textContent = data.is_attack
    ? `Predicted Family: ${data.predicted_family} (Stage 2 Confidence: ${data.confidence}%)`
    : `Verified Benign Traffic (Normal Confidence: ${data.confidence}%)`;

  document.getElementById("latency-pill").textContent = `${data.latency_ms} ms`;
  document.getElementById("m-tp").textContent = data.tp_violation ? "FLAGGED" : "CLEAN";
  document.getElementById("m-frames").textContent = data.frames_analyzed ?? 32;

  const reasonsBox = document.getElementById("tp-reasons-box");
  const reasonsList = document.getElementById("tp-reasons-list");
  if (data.tp_reasons && data.tp_reasons.length > 0) {
    reasonsList.innerHTML = data.tp_reasons.map((r) => `<li>${r}</li>`).join("");
    reasonsBox.classList.remove("hidden");
  } else {
    reasonsBox.classList.add("hidden");
  }

  const tbody = document.getElementById("frame-tbody");
  if (data.sample_frames && data.sample_frames.length > 0) {
    tbody.innerHTML = data.sample_frames
      .map(
        (f) => `
      <tr>
        <td>${f.t_us}</td>
        <td>${f.id_hex}</td>
        <td>${f.pgn_hex}</td>
        <td>${f.sa}→${f.da}</td>
        <td>${f.data_hex}</td>
      </tr>`
      )
      .join("");
  }
}

// --- Load Demo Scenarios ---
async function loadDemoScenarios() {
  const res = await fetch("/api/demo/scenarios");
  const data = await res.json();

  const select = document.getElementById("scenario-select");
  const quick = document.getElementById("quick-scenarios");
  select.innerHTML = "";
  quick.innerHTML = "";

  data.scenarios.forEach((sc, idx) => {
    const opt = document.createElement("option");
    opt.value = sc.id;
    opt.textContent = `[${sc.tag}] ${sc.label}`;
    select.appendChild(opt);

    if (idx < 6) {
      const chip = document.createElement("button");
      chip.className = "quick-chip" + (sc.tag === "BENIGN" ? " benign" : "");
      chip.innerHTML = `<span class="chip-tag">${sc.tag}</span>${sc.label}`;
      chip.addEventListener("click", () => {
        select.value = sc.id;
        runDemoScenario(sc.id);
      });
      quick.appendChild(chip);
    }
  });
}

async function runDemoScenario(scenarioId) {
  const btn = document.getElementById("btn-run-demo");
  btn.textContent = "RUNNING INFERENCE...";
  try {
    const res = await fetch("/api/demo/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenarioId }),
    });
    const data = await res.json();
    renderResult(data);
  } finally {
    btn.textContent = "INJECT SIGNAL & RUN DETECTION";
  }
}

document.getElementById("btn-run-demo").addEventListener("click", () => {
  runDemoScenario(document.getElementById("scenario-select").value);
});

// Initialize on load
loadDemoScenarios();

// --- Live ESP32 Wi-Fi Poller (Potentiometer + Keypad) ---
let lastEspSeq = 0;
setInterval(async () => {
  try {
    const res = await fetch("/api/esp32/latest");
    const st = await res.json();
    if (st.seq > lastEspSeq && st.latest_result) {
      lastEspSeq = st.seq;
      renderResult(st.latest_result);
    }
  } catch (_) {}
}, 600);