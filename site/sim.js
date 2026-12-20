// JavaScript port of adarec/world.py, adarec/env.py and the non-neural agents,
// so the demo page can run the simulator in the browser. Same mechanics and
// defaults as the Python code. The random streams differ from numpy's, so a
// run here will not match a Python run with the same seed number exactly.

// ---------------------------------------------------------------- random
export class Rng {
  constructor(seed) {
    // splitmix32 to spread the seed, then sfc32
    let s = (seed >>> 0) ^ 0x9e3779b9;
    const mix = () => {
      s = (s + 0x9e3779b9) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.a = mix(); this.b = mix(); this.c = mix(); this.d = 1;
    this.spare = null;
    for (let i = 0; i < 12; i++) this.random();
  }
  random() {
    let { a, b, c, d } = this;
    const t = (((a + b) >>> 0) + d) >>> 0;
    d = (d + 1) >>> 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) >>> 0;
    c = ((c << 21) | (c >>> 11)) >>> 0;
    c = (c + t) >>> 0;
    this.a = a; this.b = b; this.c = c; this.d = d;
    return t / 4294967296;
  }
  int(n) { return Math.floor(this.random() * n); }
  uniform(lo, hi) { return lo + (hi - lo) * this.random(); }
  normal() {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    let u, v, s;
    do { u = 2 * this.random() - 1; v = 2 * this.random() - 1; s = u * u + v * v; }
    while (s >= 1 || s === 0);
    const m = Math.sqrt(-2 * Math.log(s) / s);
    this.spare = v * m;
    return u * m;
  }
  permutation(n) {
    const p = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = this.int(i + 1); [p[i], p[j]] = [p[j], p[i]]; }
    return p;
  }
  // k distinct values from 0..n-1
  sample(n, k) {
    const out = new Set();
    while (out.size < k) out.add(this.int(n));
    return [...out];
  }
}

// ----------------------------------------------------------- small linalg
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

function unitInPlace(v) {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n) + 1e-12;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}

const eye = (d, s = 1) => {
  const m = new Float64Array(d * d);
  for (let i = 0; i < d; i++) m[i * d + i] = s;
  return m;
};

// Gauss-Jordan with partial pivoting; matrices are flat row-major Float64Array
function inv(A, d) {
  const M = Float64Array.from(A), R = eye(d);
  for (let c = 0; c < d; c++) {
    let p = c, best = Math.abs(M[c * d + c]);
    for (let r = c + 1; r < d; r++) {
      const v = Math.abs(M[r * d + c]);
      if (v > best) { best = v; p = r; }
    }
    if (p !== c) {
      for (let k = 0; k < d; k++) {
        let t = M[c * d + k]; M[c * d + k] = M[p * d + k]; M[p * d + k] = t;
        t = R[c * d + k]; R[c * d + k] = R[p * d + k]; R[p * d + k] = t;
      }
    }
    const piv = 1 / M[c * d + c];
    for (let k = 0; k < d; k++) { M[c * d + k] *= piv; R[c * d + k] *= piv; }
    for (let r = 0; r < d; r++) {
      if (r === c) continue;
      const f = M[r * d + c];
      if (f === 0) continue;
      for (let k = 0; k < d; k++) { M[r * d + k] -= f * M[c * d + k]; R[r * d + k] -= f * R[c * d + k]; }
    }
  }
  return R;
}

function matvec(M, v, d) {
  const out = new Float64Array(d);
  for (let i = 0; i < d; i++) { let s = 0; for (let j = 0; j < d; j++) s += M[i * d + j] * v[j]; out[i] = s; }
  return out;
}

function matmul(A, B, d) {
  const C = new Float64Array(d * d);
  for (let i = 0; i < d; i++)
    for (let k = 0; k < d; k++) {
      const a = A[i * d + k];
      if (a === 0) continue;
      for (let j = 0; j < d; j++) C[i * d + j] += a * B[k * d + j];
    }
  return C;
}

const quad = (x, M, d) => { // x' M x
  let s = 0;
  for (let i = 0; i < d; i++) { let r = 0; for (let j = 0; j < d; j++) r += M[i * d + j] * x[j]; s += x[i] * r; }
  return s;
};

// ------------------------------------------------------------------ world
export function syntheticWorld({ nUsers = 200, nPool = 1200, dim = 8, nCat = 10, catSpread = 0.45,
  qualityStd = 0.5, seed = 0 } = {}) {
  const rng = new Rng(seed * 7919 + 1);
  const centroids = Array.from({ length: nCat }, () => unitInPlace(Array.from({ length: dim }, () => rng.normal())));
  const itemCat = Int32Array.from({ length: nPool }, () => rng.int(nCat));
  const items = Array.from({ length: nPool }, (_, i) =>
    unitInPlace(centroids[itemCat[i]].map(c => c + catSpread * rng.normal())));
  const users = Array.from({ length: nUsers }, () => {
    const f0 = rng.int(nCat), f1 = rng.int(nCat), w = rng.uniform(0.3, 1.0);
    return unitInPlace(Array.from({ length: dim }, (_, k) =>
      w * centroids[f0][k] + (1 - w) * centroids[f1][k] + 0.35 * rng.normal()));
  });
  const quality = Float64Array.from({ length: nPool }, () => qualityStd * rng.normal());
  return { users, items, itemCat, quality, nCat, dim, nUsers, nPool };
}

// -------------------------------------------------------------- scenarios
const BASE = {
  nActive: 300, nCandidates: 30, featNoise: 0.1, qualityNoise: 0.3,
  logitScale: 3.0, logitBias: -1.6, fatigueW: 0.9, fatigueDecay: 0.6,
  leaveOnClick: 0.08, leaveOnSkip: 0.30, maxSession: 30,
  gradualSigma: 0, shiftSteps: [], shiftFrac: 0.6, shiftStrength: 0.75, churnRate: 0,
};
export const SHIFTS = [7000, 14000];
export const SCENARIOS = {
  stationary: { ...BASE },
  gradual: { ...BASE, gradualSigma: 0.003 },
  abrupt: { ...BASE, shiftSteps: SHIFTS },
  churn: { ...BASE, churnRate: 0.05 },
  all: { ...BASE, gradualSigma: 0.003, shiftSteps: SHIFTS, churnRate: 0.05 },
};

// -------------------------------------------------------------------- env
export class DriftingRecEnv {
  constructor(world, cfg, seed = 0) {
    this.w = world; this.cfg = cfg; this.rng = new Rng(seed * 104729 + 17);
    this.nCat = world.nCat; this.dim = world.dim;
    this.featDim = this.dim + 3;
    this.shiftSet = new Set(cfg.shiftSteps);
    this.reset();
  }

  reset() {
    const { cfg, w, rng } = this;
    this.theta = w.users.map(u => u.slice());
    const nActive = Math.min(cfg.nActive, w.nPool);
    const order = rng.permutation(w.nPool);
    this.slotPool = order.slice(0, nActive);
    this.unused = order.slice(nActive);
    this.slotGid = Array.from({ length: nActive }, (_, i) => i);
    this.nextGid = nActive;
    this.slotObs = this.slotPool.map(p => this._observe(p));
    this.t = 0;
    this.sessionId = -1;
    this._newSession();
    return this._obs();
  }

  _observe(p) {
    const z = this.w.items[p].map(v => v + this.cfg.featNoise * this.rng.normal());
    z.push(this.w.quality[p] + this.cfg.qualityNoise * this.rng.normal());
    return z;
  }

  _newSession() {
    this.sessionId++;
    this.user = this.rng.int(this.w.nUsers);
    this.fatigue = new Float64Array(this.nCat);
    this.tSess = 0;
    this._drawCandidates();
  }

  _drawCandidates() {
    this.candSlots = this.rng.sample(this.slotPool.length, Math.min(this.cfg.nCandidates, this.slotPool.length));
  }

  _obs() {
    const s = this.candSlots;
    const cats = s.map(k => this.w.itemCat[this.slotPool[k]]);
    const feats = s.map((k, i) => [...this.slotObs[k], this.fatigue[cats[i]] / 3, 1]);
    return { user: this.user, candIds: s.map(k => this.slotGid[k]), feats, cats };
  }

  clickProbs() {
    const { w, cfg } = this;
    const th = this.theta[this.user];
    return this.candSlots.map(k => {
      const p = this.slotPool[k];
      const logit = cfg.logitScale * dot(w.items[p], th) + w.quality[p]
        - cfg.fatigueW * this.fatigue[w.itemCat[p]] + cfg.logitBias;
      return 1 / (1 + Math.exp(-logit));
    });
  }

  step(action) {
    const cfg = this.cfg;
    const probs = this.clickProbs();
    const p = probs[action];
    const slot = this.candSlots[action];
    const cat = this.w.itemCat[this.slotPool[slot]];
    const click = this.rng.random() < p ? 1 : 0;
    const info = { p, pBest: Math.max(...probs), cat, step: this.t };

    for (let c = 0; c < this.nCat; c++) this.fatigue[c] *= cfg.fatigueDecay;
    this.fatigue[cat] += 1;
    this.tSess++;

    const leave = click ? cfg.leaveOnClick : cfg.leaveOnSkip;
    const done = this.rng.random() < leave || this.tSess >= cfg.maxSession;
    info.done = done;

    this.t++;
    this._evolve();
    if (done) this._newSession(); else this._drawCandidates();
    return { obs: this._obs(), click, done, info };
  }

  _evolve() {
    const { cfg, rng } = this;
    if (cfg.gradualSigma > 0) {
      for (const th of this.theta) {
        for (let k = 0; k < th.length; k++) th[k] += cfg.gradualSigma * rng.normal();
        unitInPlace(th);
      }
    }
    if (this.shiftSet.has(this.t)) {
      const trend = unitInPlace(Array.from({ length: this.dim }, () => rng.normal()));
      const s = cfg.shiftStrength;
      for (const th of this.theta) {
        if (rng.random() < cfg.shiftFrac) {
          for (let k = 0; k < th.length; k++) th[k] = (1 - s) * th[k] + s * trend[k];
          unitInPlace(th);
        }
      }
    }
    if (cfg.churnRate > 0 && rng.random() < cfg.churnRate && this.unused.length) {
      const slot = rng.int(this.slotPool.length);
      if (!this.candSlots.includes(slot)) {
        const j = rng.int(this.unused.length);
        const fresh = this.unused[j];
        this.unused.splice(j, 1);
        this.unused.push(this.slotPool[slot]);
        this.slotPool[slot] = fresh;
        this.slotGid[slot] = this.nextGid++;
        this.slotObs[slot] = this._observe(fresh);
      }
    }
  }
}

// ----------------------------------------------------------------- agents
class Agent {
  constructor(seed) { this.rng = new Rng(seed * 31337 + 5); }
  update() {}
  argmax(scores) {
    let m = -Infinity;
    for (const s of scores) if (s > m) m = s;
    const best = [];
    scores.forEach((s, i) => { if (s >= m - 1e-12) best.push(i); });
    return best[this.rng.int(best.length)];
  }
}

export class RandomAgent extends Agent {
  act(obs) { return this.rng.int(obs.candIds.length); }
}

export class PopularityAgent extends Agent {
  constructor(seed, halfLife = 3000, eps = 0.05) {
    super(seed);
    this.decay = Math.pow(0.5, 1 / halfLife); this.eps = eps;
    this.stats = new Map(); this.t = 0;
  }
  _get(g) {
    const s = this.stats.get(g);
    if (!s) return [0, 0];
    const f = Math.pow(this.decay, this.t - s[2]);
    return [s[0] * f, s[1] * f];
  }
  act(obs) {
    if (this.rng.random() < this.eps) return this.rng.int(obs.candIds.length);
    return this.argmax(obs.candIds.map(g => { const [c, s] = this._get(g); return (c + 1) / (s + 4); }));
  }
  update(obs, a, r) {
    const g = obs.candIds[a];
    const [c, s] = this._get(g);
    this.stats.set(g, [c + r, s + 1, this.t]);
    this.t++;
  }
}

export class OracleAgent extends Agent {
  constructor(seed, env) { super(seed); this.env = env; }
  act() { return this.argmax(this.env.clickProbs()); }
}

export class RidgeGreedy extends Agent {
  constructor(seed, d, { eps = 0.05, lam = 1, freezeAfter = null } = {}) {
    super(seed);
    Object.assign(this, { d, eps, lam, freezeAfter });
    this.A = new Map(); this.b = new Map(); this.t = 0; this.cache = new Map();
  }
  _theta(u) {
    if (!this.A.has(u)) return new Float64Array(this.d);
    if (this.freezeAfter !== null && this.t > this.freezeAfter) {
      if (!this.cache.has(u)) this.cache.set(u, matvec(inv(this.A.get(u), this.d), this.b.get(u), this.d));
      return this.cache.get(u);
    }
    return matvec(inv(this.A.get(u), this.d), this.b.get(u), this.d);
  }
  act(obs) {
    const warming = this.freezeAfter !== null && this.t < this.freezeAfter;
    if (warming || (this.freezeAfter === null && this.rng.random() < this.eps)) return this.rng.int(obs.candIds.length);
    const th = this._theta(obs.user);
    return this.argmax(obs.feats.map(x => dot(x, th)));
  }
  update(obs, a, r) {
    this.t++;
    if (this.freezeAfter !== null && this.t > this.freezeAfter) return;
    const u = obs.user, x = obs.feats[a], d = this.d;
    if (!this.A.has(u)) { this.A.set(u, eye(d, this.lam)); this.b.set(u, new Float64Array(d)); }
    const A = this.A.get(u), b = this.b.get(u);
    for (let i = 0; i < d; i++) { b[i] += r * x[i]; for (let j = 0; j < d; j++) A[i * d + j] += x[i] * x[j]; }
  }
}

// D-LinUCB (Russac et al. 2019); gamma = 1 gives plain LinUCB.
export class DiscountedLinUCB extends Agent {
  constructor(seed, d, { alpha = 0.4, lam = 1, gamma = 1 } = {}) {
    super(seed);
    Object.assign(this, { d, alpha, lam, gamma });
    this.users = new Map();
  }
  _stats(u) {
    let st = this.users.get(u);
    if (!st) {
      st = { V: eye(this.d, this.lam), Vt: eye(this.d, this.lam), b: new Float64Array(this.d), Vinv: null };
      this.users.set(u, st);
    }
    return st;
  }
  _scores(obs, extra) {
    const st = this._stats(obs.user), d = this.d;
    if (!st.Vinv) st.Vinv = inv(st.V, d);
    const theta = matvec(st.Vinv, st.b, d);
    if (extra) for (let i = 0; i < d; i++) theta[i] += extra[i];
    const M = this.gamma < 1 ? matmul(matmul(st.Vinv, st.Vt, d), st.Vinv, d) : st.Vinv;
    return obs.feats.map(x => dot(x, theta) + this.alpha * Math.sqrt(Math.max(quad(x, M, d), 0)));
  }
  act(obs) { return this.argmax(this._scores(obs)); }
  _userTheta(u) {
    const st = this._stats(u);
    if (!st.Vinv) st.Vinv = inv(st.V, this.d);
    return matvec(st.Vinv, st.b, this.d);
  }
  update(obs, a, r) {
    const x = obs.feats[a], st = this._stats(obs.user), d = this.d, g = this.gamma;
    for (let i = 0; i < d; i++) {
      st.b[i] = g * st.b[i] + r * x[i];
      for (let j = 0; j < d; j++) {
        const k = i * d + j, xx = x[i] * x[j], id = i === j ? this.lam : 0;
        st.V[k] = g * st.V[k] + xx + (1 - g) * id;
        st.Vt[k] = g * g * st.Vt[k] + xx + (1 - g * g) * id;
      }
    }
    st.Vinv = null;
  }
}

// ST-LinUCB: per-user D-LinUCB plus one shared, fast-forgetting linear term.
export class SharedTrendLinUCB extends DiscountedLinUCB {
  constructor(seed, d, { alpha = 0.4, lam = 1, gamma = 0.99, sharedGamma = 0.998, sharedLam = 5 } = {}) {
    super(seed, d, { alpha, lam, gamma });
    this.sg = sharedGamma; this.slam = sharedLam;
    this.G = eye(d, sharedLam); this.h = new Float64Array(d); this.beta = new Float64Array(d);
  }
  act(obs) { return this.argmax(this._scores(obs, this.beta)); }
  update(obs, a, r) {
    const x = obs.feats[a], d = this.d, g = this.sg;
    const theta = this._userTheta(obs.user);
    const resid = r - dot(x, theta);
    for (let i = 0; i < d; i++) {
      this.h[i] = g * this.h[i] + resid * x[i];
      for (let j = 0; j < d; j++) {
        const k = i * d + j;
        this.G[k] = g * this.G[k] + x[i] * x[j] + (i === j ? (1 - g) * this.slam : 0);
      }
    }
    super.update(obs, a, r - dot(x, this.beta));
    this.beta = matvec(inv(this.G, d), this.h, d);
  }
}

export const AGENT_NAMES = ["Oracle (myopic)", "Random", "Popularity", "Static ridge", "eps-greedy ridge",
  "LinUCB", "D-LinUCB", "ST-LinUCB"];

export function makeAgent(name, env, seed) {
  const f = env.featDim;
  switch (name) {
    case "Oracle (myopic)": return new OracleAgent(seed, env);
    case "Random": return new RandomAgent(seed);
    case "Popularity": return new PopularityAgent(seed);
    case "Static ridge": return new RidgeGreedy(seed, f, { freezeAfter: 3000 });
    case "eps-greedy ridge": return new RidgeGreedy(seed, f);
    case "LinUCB": return new DiscountedLinUCB(seed, f, { gamma: 1 });
    case "D-LinUCB": return new DiscountedLinUCB(seed, f, { gamma: 0.99 });
    case "ST-LinUCB": return new SharedTrendLinUCB(seed, f);
    default: throw new Error("unknown agent " + name);
  }
}

// One agent on its own copy of the environment. Call advance(n) repeatedly.
export class Run {
  constructor(agentName, scenario, seed, steps) {
    this.name = agentName;
    this.env = new DriftingRecEnv(syntheticWorld({ seed }), SCENARIOS[scenario], seed);
    this.agent = makeAgent(agentName, this.env, seed);
    this.obs = this.env.reset();
    this.steps = steps;
    this.p = new Float64Array(steps);
    this.clicks = 0;
    this.t = 0;
  }
  advance(n) {
    const end = Math.min(this.t + n, this.steps);
    for (; this.t < end; this.t++) {
      const a = this.agent.act(this.obs);
      const { obs, click, info } = this.env.step(a);
      this.agent.update(this.obs, a, click);
      this.p[this.t] = info.p;
      this.clicks += click;
      this.obs = obs;
    }
    return this.t >= this.steps;
  }
  get done() { return this.t >= this.steps; }
  meanP() { let s = 0; for (let i = 0; i < this.t; i++) s += this.p[i]; return this.t ? s / this.t : 0; }
}
