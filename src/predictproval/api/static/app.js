/* ── PredictProVal — Application Logic ──────────────────────────────────── */

const API = "";

// ── State ──────────────────────────────────────────────────────────────────

let teams = [];
let maps = [];
let statsData = {};

// ── Init ───────────────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  await loadInitialData();
});

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add("active");
      if (btn.dataset.tab === "tab-matches") loadMatches();
      if (btn.dataset.tab === "tab-teams") renderTeams();
    });
  });
}

async function loadInitialData() {
  try {
    const [teamsRes, mapsRes, statsRes] = await Promise.all([
      fetch(`${API}/teams`),
      fetch(`${API}/maps`),
      fetch(`${API}/stats`),
    ]);

    teams = await teamsRes.json();
    maps = await mapsRes.json();
    statsData = await statsRes.json();

    populateSelects();
    updateStatusBar();
  } catch (err) {
    console.error("Failed to load initial data:", err);
  }
}

// ── Status Bar ─────────────────────────────────────────────────────────────

function updateStatusBar() {
  document.getElementById("stat-teams").textContent = `${statsData.teams || 0} Teams`;
  document.getElementById("stat-matches").textContent = `${statsData.matches || 0} Matches`;

  const modelDot = document.getElementById("model-dot");
  const modelLabel = document.getElementById("model-label");
  if (statsData.model_loaded) {
    modelDot.classList.remove("offline");
    modelLabel.textContent = "Model Ready";
  } else {
    modelDot.classList.add("offline");
    modelLabel.textContent = "No Model";
  }
}

// ── Populate Dropdowns ─────────────────────────────────────────────────────

function populateSelects() {
  const teamA = document.getElementById("team-a");
  const teamB = document.getElementById("team-b");
  const mapSel = document.getElementById("map-select");

  teamA.innerHTML = '<option value="">Select team…</option>';
  teamB.innerHTML = '<option value="">Select team…</option>';
  mapSel.innerHTML = '<option value="">Select map…</option>';

  teams.forEach((t) => {
    const label = t.region ? `${t.name} (${t.region})` : t.name;
    teamA.innerHTML += `<option value="${t.team_id}">${label}</option>`;
    teamB.innerHTML += `<option value="${t.team_id}">${label}</option>`;
  });

  maps.forEach((m) => {
    mapSel.innerHTML += `<option value="${m.name}">${m.name}</option>`;
  });
}

// ── Prediction ─────────────────────────────────────────────────────────────

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();

  const teamAId = document.getElementById("team-a").value;
  const teamBId = document.getElementById("team-b").value;
  const mapName = document.getElementById("map-select").value;
  const eventTier = document.getElementById("event-tier").value;

  if (!teamAId || !teamBId || !mapName) return;
  if (teamAId === teamBId) {
    showError("Please select two different teams.");
    return;
  }

  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Predicting…';
  hideError();
  hideResult();

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        team_a_id: parseInt(teamAId),
        team_b_id: parseInt(teamBId),
        map_name: mapName,
        event_tier: eventTier,
      }),
    });

    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.detail || `Server error (${res.status})`);
    }

    const result = await res.json();
    showResult(result);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict Winner";
  }
});

function showResult(r) {
  const panel = document.getElementById("result-panel");
  const probA = (r.win_prob_a * 100).toFixed(1);
  const probB = (r.win_prob_b * 100).toFixed(1);

  document.getElementById("res-team-a-name").textContent = r.team_a_name;
  document.getElementById("res-team-b-name").textContent = r.team_b_name;
  document.getElementById("res-prob-a").textContent = `${probA}%`;
  document.getElementById("res-prob-b").textContent = `${probB}%`;

  const sideA = document.getElementById("prob-side-a");
  const sideB = document.getElementById("prob-side-b");
  sideA.classList.toggle("favored", r.win_prob_a > r.win_prob_b);
  sideB.classList.toggle("favored", r.win_prob_b > r.win_prob_a);

  document.getElementById("bar-fill-a").style.width = `${probA}%`;
  document.getElementById("bar-fill-b").style.width = `${probB}%`;

  document.getElementById("res-map").textContent = r.map_name;
  document.getElementById("res-confidence").textContent = `${(r.confidence * 100).toFixed(0)}%`;

  panel.classList.add("visible");
}

function hideResult() {
  document.getElementById("result-panel").classList.remove("visible");
}

function showError(msg) {
  const el = document.getElementById("error-msg");
  el.textContent = msg;
  el.style.display = "block";
}

function hideError() {
  document.getElementById("error-msg").style.display = "none";
}

// ── Recent Matches ─────────────────────────────────────────────────────────

async function loadMatches() {
  const tbody = document.getElementById("matches-body");
  tbody.innerHTML = '<tr><td colspan="6" class="loading"><span class="spinner"></span>Loading…</td></tr>';

  try {
    const res = await fetch(`${API}/matches/recent?limit=30`);
    const matches = await res.json();

    if (!matches.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty">No matches found. Run the scraper first.</td></tr>';
      return;
    }

    tbody.innerHTML = matches
      .map((m) => {
        const date = new Date(m.match_date).toLocaleDateString("en-US", {
          month: "short",
          day: "numeric",
          year: "numeric",
        });
        const aClass = m.winner_name === m.team_a_name ? "winner" : "";
        const bClass = m.winner_name === m.team_b_name ? "winner" : "";
        return `<tr>
          <td>${date}</td>
          <td class="${aClass}">${m.team_a_name}</td>
          <td class="match-score">${m.score_a} – ${m.score_b}</td>
          <td class="${bClass}">${m.team_b_name}</td>
          <td>BO${m.best_of}</td>
          <td class="event-tag" title="${escapeHtml(m.event_name || "")}">${escapeHtml(m.event_name || "—")}</td>
        </tr>`;
      })
      .join("");
  } catch {
    tbody.innerHTML = '<tr><td colspan="6" class="error-msg">Failed to load matches.</td></tr>';
  }
}

// ── Teams View ─────────────────────────────────────────────────────────────

function renderTeams() {
  const container = document.getElementById("teams-container");
  if (!teams.length) {
    container.innerHTML = '<div class="empty">No teams found. Run the scraper first.</div>';
    return;
  }

  container.innerHTML = teams
    .map(
      (t) => `<div class="team-card">
        <div class="name">${escapeHtml(t.name)}</div>
        <div class="region">${escapeHtml(t.region || "Unknown region")}</div>
      </div>`
    )
    .join("");
}

// ── Helpers ─────────────────────────────────────────────────────────────────

function escapeHtml(str) {
  const el = document.createElement("span");
  el.textContent = str;
  return el.innerHTML;
}
