import { Run, SCENARIOS, SHIFTS } from "./sim.js";

const COLORS = {
  "Oracle (myopic)": "#8a857c",
  "Random": "#c9c3b8",
  "Popularity": "#a0743b",
  "Static ridge": "#7d5ba6",
  "eps-greedy ridge": "#8c9a3a",
  "LinUCB": "#2f64b4",
  "LinTS": "#6fa3d8",
  "D-LinUCB": "#1f8a83",
  "PH-D-LinUCB": "#7cc0b5",
  "DQN": "#d08a1e",
  "PH-DQN": "#e8bc5f",
  "ST-LinUCB": "#b5401f",
};

const SCEN_NOTES = {
  stationary: "Nothing changes. The baseline.",
  gradual: "Every user's taste vector does a slow random walk.",
  abrupt: "At steps 7,000 and 14,000, 60% of users jump most of the way towards a new shared trend.",
  churn: "Items keep retiring and unseen ones take their place (about one swap every 20 steps).",
  all: "Gradual drift, both trend shifts and catalog churn at once. The hard case.",
};

const LIVE_AGENTS = ["Oracle (myopic)", "Random", "Popularity", "Static ridge", "eps-greedy ridge",
  "LinUCB", "D-LinUCB", "ST-LinUCB"];
const LIVE_DEFAULT = new Set(["Oracle (myopic)", "Popularity", "Static ridge", "LinUCB", "D-LinUCB", "ST-LinUCB"]);
const BENCH_AGENTS = ["Oracle (myopic)", "Random", "Popularity", "Static ridge", "eps-greedy ridge", "LinUCB",
  "LinTS", "D-LinUCB", "PH-D-LinUCB", "DQN", "PH-DQN", "ST-LinUCB"];
const BENCH_DEFAULT_OFF = new Set(["Random", "LinTS", "PH-D-LinUCB", "PH-DQN", "eps-greedy ridge"]);
const SCEN_ORDER = ["stationary", "gradual", "abrupt", "churn", "all"];
const WINDOW = 500;

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "style") e.style.cssText = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  e.append(...kids);
  return e;
};
const swatch = (c) => el("span", { class: "swatch", style: `background:${c}` });
const fmt = (v, n = 3) => (v == null || Number.isNaN(v) ? "–" : v.toFixed(n));

// ------------------------------------------------------------------ chart
// Small hand-rolled line chart: series = [{name, color, pts:[[x,y]], band:[[x,lo,hi]], dash, width}]
function makeChart(canvas, tip) {
  const state = { series: [], xmax: 20000, ymin: 0.1, ymax: 0.7, vlines: [], hoverX: null };
  const pad = { l: 46, r: 14, t: 14, b: 32 };

  function size() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight || 360;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    return { w, h, dpr };
  }

  function draw() {
    const { w, h, dpr } = size();
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const X = (x) => pad.l + (x / state.xmax) * (w - pad.l - pad.r);
    const Y = (y) => pad.t + (1 - (y - state.ymin) / (state.ymax - state.ymin)) * (h - pad.t - pad.b);

    ctx.font = "11px ui-monospace, Menlo, monospace";
    ctx.fillStyle = "#6b665d";
    ctx.strokeStyle = "#ece8df";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let y = Math.ceil(state.ymin * 10) / 10; y <= state.ymax + 1e-9; y += 0.1) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(w - pad.r, Y(y)); ctx.stroke();
      ctx.fillText(y.toFixed(1), pad.l - 6, Y(y));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xstep = state.xmax > 10000 ? 5000 : state.xmax > 5000 ? 2000 : 1000;
    for (let x = 0; x <= state.xmax; x += xstep) {
      ctx.fillText(x === 0 ? "0" : (x / 1000) + "k", X(x), h - pad.b + 8);
    }

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#b9b2a5";
    for (const v of state.vlines) {
      if (v > state.xmax) continue;
      ctx.beginPath(); ctx.moveTo(X(v), pad.t); ctx.lineTo(X(v), h - pad.b); ctx.stroke();
    }
    ctx.restore();

    for (const s of state.series) {
      if (!s.band || !s.band.length) continue;
      ctx.fillStyle = s.color;
      ctx.globalAlpha = 0.07;
      ctx.beginPath();
      s.band.forEach(([x, lo], i) => (i ? ctx.lineTo(X(x), Y(lo)) : ctx.moveTo(X(x), Y(lo))));
      for (let i = s.band.length - 1; i >= 0; i--) ctx.lineTo(X(s.band[i][0]), Y(s.band[i][2]));
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
    }
    for (const s of state.series) {
      if (!s.pts.length) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.6;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke();
    }
    ctx.setLineDash([]);

    if (state.hoverX != null) {
      ctx.strokeStyle = "rgba(31,29,26,0.35)";
      ctx.beginPath(); ctx.moveTo(X(state.hoverX), pad.t); ctx.lineTo(X(state.hoverX), h - pad.b); ctx.stroke();
    }
  }

  function nearest(pts, x) {
    let lo = 0, hi = pts.length - 1;
    if (hi < 0) return null;
    while (lo < hi) { const m = (lo + hi) >> 1; if (pts[m][0] < x) lo = m + 1; else hi = m; }
    if (lo > 0 && Math.abs(pts[lo - 1][0] - x) < Math.abs(pts[lo][0] - x)) lo--;
    return pts[lo];
  }

  canvas.addEventListener("mousemove", (ev) => {
    const r = canvas.getBoundingClientRect();
    const x = ((ev.clientX - r.left - pad.l) / (r.width - pad.l - pad.r)) * state.xmax;
    if (x < 0 || x > state.xmax || !state.series.some((s) => s.pts.length)) { hide(); return; }
    const rows = state.series
      .map((s) => ({ s, p: nearest(s.pts, x) }))
      .filter((o) => o.p && Math.abs(o.p[0] - x) < state.xmax / 40)
      .sort((a, b) => b.p[1] - a.p[1]);
    if (!rows.length) { hide(); return; }
    state.hoverX = rows[0].p[0];
    tip.replaceChildren(el("div", {}, `step ${rows[0].p[0].toLocaleString()}`),
      ...rows.map((o) => el("div", {}, swatch(o.s.color), ` ${o.p[1].toFixed(3)}  ${o.s.name}`)));
    tip.hidden = false;
    const left = ev.clientX - r.left;
    tip.style.top = "10px";
    tip.style.left = left > r.width / 2 ? `${left - tip.offsetWidth - 14}px` : `${left + 14}px`;
    draw();
  });
  function hide() { tip.hidden = true; if (state.hoverX != null) { state.hoverX = null; draw(); } }
  canvas.addEventListener("mouseleave", hide);
  window.addEventListener("resize", draw);

  return { state, draw };
}

// ------------------------------------------------------------- live demo
const live = {
  scenario: "all",
  chosen: new Set(LIVE_DEFAULT),
  runs: [],
  cum: [],
  raf: null,
  chart: makeChart($("#live-chart"), $("#live-tip")),
};

function pills(container, current, onPick) {
  container.replaceChildren(...SCEN_ORDER.map((s) =>
    el("button", { type: "button", "aria-pressed": String(s === current), onclick: () => onPick(s) }, s)));
}

function setLiveScenario(s) {
  live.scenario = s;
  pills($("#scenario-pick"), s, setLiveScenario);
  $("#scenario-note").textContent = SCEN_NOTES[s];
}
setLiveScenario("all");

$("#agent-pick").append(...LIVE_AGENTS.map((name) => {
  const box = el("input", { type: "checkbox" });
  box.checked = live.chosen.has(name);
  box.addEventListener("change", () => (box.checked ? live.chosen.add(name) : live.chosen.delete(name)));
  return el("label", {}, box, swatch(COLORS[name]), name);
}));

const SPEED = [40, 100, 250, 600, 1500, 5000];

function startRun() {
  stopRun();
  const steps = +$("#steps").value;
  const seed = Math.max(0, Math.floor(+$("#seed").value || 0));
  const names = LIVE_AGENTS.filter((n) => live.chosen.has(n));
  if (!names.length) { $("#progress").textContent = "Pick at least one agent."; return; }
  live.runs = names.map((n) => new Run(n, live.scenario, seed, steps));
  live.cum = live.runs.map(() => new Float64Array(steps + 1));
  const c = live.chart.state;
  c.xmax = steps;
  c.vlines = SCENARIOS[live.scenario].shiftSteps;
  $("#go").disabled = true;
  $("#stop").disabled = false;
  live.raf = requestAnimationFrame(tick);
}

function stopRun() {
  if (live.raf) cancelAnimationFrame(live.raf);
  live.raf = null;
  $("#go").disabled = false;
  $("#stop").disabled = true;
}

function tick() {
  const target = SPEED[+$("#speed").value - 1];
  const t0 = performance.now();
  let moved = 0;
  // keep all runs in step, give up on this frame after ~25 ms so the page stays responsive
  while (moved < target && performance.now() - t0 < 25 && !live.runs.every((r) => r.done)) {
    const chunk = Math.min(50, target - moved);
    live.runs.forEach((r, i) => {
      const from = r.t;
      r.advance(chunk);
      const cum = live.cum[i];
      for (let t = from; t < r.t; t++) cum[t + 1] = cum[t] + r.p[t];
    });
    moved += chunk;
  }
  renderLive();
  if (live.runs.every((r) => r.done)) { stopRun(); return; }
  live.raf = requestAnimationFrame(tick);
}

function renderLive() {
  const c = live.chart.state;
  c.series = live.runs.map((r, i) => {
    const cum = live.cum[i], pts = [];
    for (let x = WINDOW; x <= r.t; x += 100) pts.push([x, (cum[x] - cum[x - WINDOW]) / WINDOW]);
    return {
      name: r.name, color: COLORS[r.name], pts,
      width: r.name === "ST-LinUCB" ? 2.4 : 1.6,
      dash: r.name === "Oracle (myopic)" ? [5, 4] : null,
    };
  });
  live.chart.draw();

  const t = live.runs.length ? live.runs[0].t : 0;
  const total = live.runs.length ? live.runs[0].steps : 0;
  $("#progress").textContent = total ? `Step ${t.toLocaleString()} of ${total.toLocaleString()}.` : "";

  const lin = live.runs.find((r) => r.name === "LinUCB");
  const base = lin ? lin.meanP() : null;
  const rows = live.runs
    .map((r) => ({ r, m: r.meanP() }))
    .sort((a, b) => b.m - a.m)
    .map(({ r, m }) => {
      let rel = "–", cls = "";
      if (base && r !== lin) {
        const d = (m / base - 1) * 100;
        rel = `${d >= 0 ? "+" : ""}${d.toFixed(1)}%`;
        cls = d >= 0 ? "up" : "down";
      }
      return el("tr", { class: r.name === "Oracle (myopic)" ? "dim" : "" },
        el("td", {}, swatch(COLORS[r.name]), " ", r.name),
        el("td", {}, fmt(m)),
        el("td", {}, r.clicks.toLocaleString()),
        el("td", { class: cls }, rel));
    });
  $("#live-table tbody").replaceChildren(...rows);
}

$("#go").addEventListener("click", startRun);
$("#stop").addEventListener("click", stopRun);
live.chart.state.vlines = SHIFTS;
live.chart.draw();

// ------------------------------------------------------------- benchmark
function parseCSV(text) {
  const rows = [];
  let row = [], field = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
      else field += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
    } else field += ch;
  }
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  const head = rows.shift();
  return rows.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}

const bench = { scenario: "all", hidden: new Set(BENCH_DEFAULT_OFF), curves: null, chart: makeChart($("#bench-chart"), $("#bench-tip")) };

function meanStd(xs) {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.length > 1 ? xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1) : 0;
  return [m, Math.sqrt(v)];
}

function renderBench() {
  pills($("#bench-scenario"), bench.scenario, (s) => { bench.scenario = s; renderBench(); });
  const by = bench.curves[bench.scenario] || {};
  const c = bench.chart.state;
  c.xmax = 20000;
  c.vlines = SCENARIOS[bench.scenario].shiftSteps;
  c.series = BENCH_AGENTS.filter((a) => by[a] && !bench.hidden.has(a)).map((a) => {
    const steps = [...by[a].keys()].sort((x, y) => x - y);
    return {
      name: a, color: COLORS[a],
      pts: steps.map((s) => [s, meanStd(by[a].get(s))[0]]),
      band: a === "Oracle (myopic)" ? null : steps.map((s) => [s, Math.min(...by[a].get(s)), Math.max(...by[a].get(s))]),
      width: a === "ST-LinUCB" ? 2.4 : 1.6,
      dash: a === "Oracle (myopic)" ? [5, 4] : null,
    };
  });
  bench.chart.draw();

  $("#bench-legend").replaceChildren(...BENCH_AGENTS.filter((a) => by[a]).map((a) =>
    el("button", {
      type: "button", class: bench.hidden.has(a) ? "off" : "",
      onclick: () => { bench.hidden.has(a) ? bench.hidden.delete(a) : bench.hidden.add(a); renderBench(); },
    }, swatch(COLORS[a]), a)));
}

function renderBenchTable(raw) {
  const cell = {};
  for (const r of raw) {
    (cell[r.agent] ||= {});
    (cell[r.agent][r.scenario] ||= []).push(+r.exp_ctr);
  }
  const best = {};
  for (const s of SCEN_ORDER) {
    best[s] = Math.max(...BENCH_AGENTS.filter((a) => a !== "Oracle (myopic)" && cell[a]?.[s])
      .map((a) => meanStd(cell[a][s])[0]));
  }
  $("#bench-table thead").replaceChildren(el("tr", {}, el("th", {}, "agent"), ...SCEN_ORDER.map((s) => el("th", {}, s))));
  $("#bench-table tbody").replaceChildren(...BENCH_AGENTS.filter((a) => cell[a]).map((a) =>
    el("tr", { class: a === "Oracle (myopic)" ? "dim" : "" },
      el("td", {}, swatch(COLORS[a]), " ", a),
      ...SCEN_ORDER.map((s) => {
        const xs = cell[a][s];
        if (!xs) return el("td", {}, "–");
        const [m, sd] = meanStd(xs);
        const txt = a === "Oracle (myopic)" ? fmt(m) : `${fmt(m)} ± ${fmt(sd)}`;
        return el("td", {}, m === best[s] ? el("strong", {}, txt) : txt);
      }))));
}

async function loadBench() {
  try {
    const [rawTxt, curTxt] = await Promise.all(
      ["data/raw.csv", "data/curves.csv"].map((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u); return r.text(); })));
    renderBenchTable(parseCSV(rawTxt));
    const curves = {};
    for (const r of parseCSV(curTxt)) {
      const a = r.agent, s = r.scenario, st = +r.step;
      ((curves[s] ||= {})[a] ||= new Map());
      if (!curves[s][a].has(st)) curves[s][a].set(st, []);
      curves[s][a].get(st).push(+r.exp_ctr);
    }
    bench.curves = curves;
    renderBench();
  } catch (e) {
    $("#bench-error").hidden = false;
    $("#bench-error").textContent = "Could not load the result files. They are in results/ in the repository.";
  }
}
loadBench();
