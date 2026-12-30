// PawSponsor ledger — Durable Object (built-in SQLite), real shared donation state on the $0 free tier.
// AI inference stays 100% client-side; this is a 4-endpoint accounting stub only.
// Payments are still simulated; the ledger is real: every visitor sees the same progress + gift wall.

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Access-Control-Max-Age": "86400",
};
const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json", ...CORS } });

// Must match index.html hashStr exactly (FNV-1a 32-bit) — deterministic baselines
function hashStr(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
const ITEMS = [["One week of food", 15], ["One vaccine shot", 30], ["Spay/neuter surgery", 80]];
const PET_OK = /^[a-zA-Z0-9_-]{4,40}$/;

export class Ledger {
  constructor(state) {
    this.state = state;
    this.sql = state.storage.sql;
    this.lastSeen = new Map(); // ip -> ts, in-memory rate limit (resets on DO restart; demo-grade)
    this.sql.exec(`CREATE TABLE IF NOT EXISTS gifts (
      rid TEXT PRIMARY KEY, pet_id TEXT NOT NULL, name TEXT, item TEXT,
      amount INTEGER, message TEXT, ts INTEGER)`);
    this.sql.exec(`CREATE INDEX IF NOT EXISTS gifts_pet ON gifts (pet_id, ts)`);
  }

  baselineFor(pet_id) {
    const target = 90 + (hashStr(pet_id + "t") % 61);   // care fund $90–$150
    const pct = 20 + (hashStr(pet_id + "r") % 61);      // seeded 20–80%
    return { target, seed: Math.round((target * pct) / 100) };
  }

  snapshot(pet_id, full) {
    const b = this.baselineFor(pet_id);
    let donated = 0;
    const byItem = {};
    const gifts = [];
    const lim = full ? 200 : 20;
    const totalRow = this.sql.exec(`SELECT COUNT(*) AS n FROM gifts WHERE pet_id = ?`, pet_id).toArray();
    const total = totalRow.length ? totalRow[0].n : 0;
    const rows = this.sql.exec(
      `SELECT name, item, amount, message, ts FROM gifts WHERE pet_id = ? ORDER BY ts DESC LIMIT ${lim}`, pet_id).toArray();
    for (const r of rows) {
      gifts.push({ name: r.name, item: r.item, amount: r.amount, message: r.message, ts: r.ts });
      donated += r.amount;
      byItem[r.item] = (byItem[r.item] || 0) + r.amount;
    }
    const raised = Math.min(b.target, b.seed + donated);
    return { pet_id, target: b.target, raised, pct: Math.round((100 * raised) / b.target),
             by_item: byItem, total, gifts };
  }

  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/api/state") {
      const pet_id = url.searchParams.get("pet_id") || "";
      if (!PET_OK.test(pet_id)) return json({ error: "bad pet_id" }, 400);
      return json(this.snapshot(pet_id, url.searchParams.get("full") === "1"));
    }
    if (url.pathname === "/api/donate" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch { return json({ error: "bad json" }, 400); }
      const pet_id = String(body.pet_id || "").slice(0, 40);
      const amount = Math.round(Number(body.amount));
      const item = String(body.item || "").slice(0, 40);
      const anonymous = body.anonymous === true;
      const name = anonymous ? "Anonymous" : (String(body.name || "Anonymous").trim().slice(0, 40) || "Anonymous");
      const message = String(body.message || "").trim().slice(0, 200);
      if (!PET_OK.test(pet_id)) return json({ error: "bad pet_id" }, 400);
      if (!Number.isFinite(amount) || amount < 1 || amount > 500) return json({ error: "amount must be $1-$500" }, 400);
      if (!ITEMS.some(x => x[0] === item)) return json({ error: "unknown item" }, 400);
      const ip = request.headers.get("cf-connecting-ip") || "x";
      const now = Date.now();
      if (now - (this.lastSeen.get(ip) || 0) < 5000) return json({ error: "slow down" }, 429);
      this.lastSeen.set(ip, now);
      const rid = "PS-" + hashStr(pet_id + ":" + now + ":" + ip).toString(36).toUpperCase().slice(0, 6);
      this.sql.exec(`INSERT INTO gifts (rid, pet_id, name, item, amount, message, ts) VALUES (?, ?, ?, ?, ?, ?, ?)`,
        rid, pet_id, name, item, amount, message, now);
      return json({ rid, ...this.snapshot(pet_id, false) });
    }
    return json({ error: "not found" }, 404);
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    try {
      const stub = env.LEDGER.get(env.LEDGER.idFromName("global"));
      return await stub.fetch(request);
    } catch (e) {
      return json({ error: "ledger temporarily unavailable" }, 500);
    }
  },
};
