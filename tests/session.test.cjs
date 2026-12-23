/* Exercise the shipped script with independent tab storage, simulated Web Locks
 * and a recording transport. The fixtures do not send any network requests. */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {webcrypto} = require("node:crypto");

const asset = name => fs.readFileSync(path.join(__dirname, "..", "static", name), "utf8");
const source = asset("session.js");
const owned = new Set();
const locks = {
  async request(name, opts, callback) {
    assert.equal(opts.ifAvailable, true);
    if (owned.has(name)) return callback(null);
    owned.add(name);
    try { await callback({name}); }
    finally { owned.delete(name); }
  },
};

async function tab({storage = new Map(), type = "navigate", withLocks = true} = {}) {
  const listeners = {};
  const ctx = vm.createContext({
    crypto: webcrypto,
    navigator: {locks: withLocks ? locks : undefined},
    performance: {getEntriesByType: () => [{type}]},
    window: {addEventListener: (event, fn) => { listeners[event] = fn; }},
    sessionStorage: {
      getItem: k => storage.get(k) ?? null,
      setItem: (k,v) => storage.set(k,v),
    },
    fetch: async (url, options) => ({url, ...options}),
  });
  const session = await vm.runInContext(source + "\nemployeeSession;", ctx);
  return {session, storage, request: ctx.employeeRequest, async close() {
    listeners.pagehide?.();
    await new Promise(resolve => setImmediate(resolve));
  }};
}

test("new and duplicated tabs have independent IDs and credentials", async () => {
  const a = await tab();
  for (const b of [
    await tab(),
    await tab({storage: new Map(a.storage)}),
    await tab({storage: new Map(a.storage), type: "reload"}),
  ]) {
    assert.notEqual(b.session.session_id, a.session.session_id);
    assert.notEqual(b.session.token, a.session.token);
    await b.close();
  }
  await a.close();
});

test("a tab reuses its own credentials on reload after releasing its lock", async () => {
  const a = await tab();
  await a.close();
  const b = await tab({storage: a.storage, type: "reload"});
  assert.equal(a.session.session_id, b.session.session_id);
  assert.equal(a.session.token, b.session.token);
  await b.close();
});

test("unavailable locks or storage fail over to a private page session", async () => {
  const a = await tab();
  for (const storage of [new Map(a.storage), null]) {
    const other = await tab({storage, type: "reload", withLocks: false});
    assert.notEqual(other.session.session_id, a.session.session_id);
    assert.notEqual(other.session.token, a.session.token);
  }
  await a.close();
});

test("chat, dual, ledger and reset share this tab's session without an admin credential", async () => {
  const html = asset("index.html");
  assert.match(html, /src="\/static\/session\.js"/);
  assert.doesNotMatch(html, /\bfetch\s*\(|chiru_demo|reset_all\s*:/);
  assert.doesNotMatch(html + source, /admin_api_key|x-admin-api-key/i);
  const a = await tab();
  for (const path of ["/api/chat", "/api/chat/dual", "/api/ledger?limit=16", "/api/reset"]) {
    assert.ok(html.includes('fetchJson("' + path + '"'));
    const get = path.includes("ledger");
    const req = await a.request(path, get ? undefined : {session_id: "ignored"});
    assert.equal(req.headers["X-Session-ID"], a.session.session_id);
    assert.equal(req.headers["X-Session-Token"], a.session.token);
    assert.equal(req.cache, "no-store");
    assert.equal(req.credentials, "omit");
    assert.equal(req.url, path);
    if (!get) assert.equal(JSON.parse(req.body).session_id, a.session.session_id);
  }
  await a.close();
});
