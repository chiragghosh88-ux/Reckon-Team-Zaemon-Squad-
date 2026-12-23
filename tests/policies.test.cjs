/* Exercise the shipped uploader with a recording transport. No credentials or network needed. */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {randomUUID} = require("node:crypto");

const read = name => fs.readFileSync(path.join(__dirname, "..", "static", name), "utf8");
const html = read("index.html");
const script = read("policies.js");
const receipt = {status: "updated", ingestion: {embedded: 1, skipped: 4, total_sections: 5, deleted: 0},
  stale_cache_evicted: 2};

function uploader(respond) {
  const calls = [];
  const elements = {};
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    elements[id] = {
      value: "", textContent: "", dataset: {}, classList: {toggle() {}, remove() {}, add() {}},
      setAttribute() {}, focus() {}, reset() {}, close() { this.onclose(); }
    };
  }
  const get = id => elements["policy-" + id];
  const document = {getElementById: id => elements[id]};
  const employeeSession = Promise.resolve({session_id: "demo-tab", token: "tab-token"});
  const fetch = async (url, options) => {calls.push({url, options}); return respond();};
  vm.runInNewContext(script, {document, window: {addEventListener() {}}, employeeSession, fetch});
  const submit = () => get("form").onsubmit({preventDefault() {}});
  return {calls, get, submit};
}

test("Markdown file and key go only to the upload route and the receipt shows zero counts", async () => {
  assert.match(html, /type="password" id="policy-key"/);
  assert.match(html, /src="\/static\/policies.js"/);
  const {calls, get, submit} = uploader(() => Response.json(receipt));
  const key = randomUUID();
  const content = "## Travel\nReimbursement policy";
  get("file").files = [{name: "rules.md", text: async () => content}];
  await get("file").onchange();
  get("key").value = key;
  await submit();
  const [{url, options}] = calls;
  assert.equal(url, "/api/policies/upload");
  assert.equal(options.method, "POST");
  assert.equal(options.headers["X-Admin-API-Key"], key);
  assert.equal(options.headers["X-Session-ID"], "demo-tab");
  assert.equal(options.headers["X-Session-Token"], "tab-token");
  assert.equal(options.redirect, "error");
  assert.equal(options.credentials, "omit");
  assert.deepEqual(JSON.parse(options.body), {filename: "rules.md", content});
  assert.equal(get("key").value, "");
  assert.equal(get("status").dataset.kind, "success");
  assert.match(get("status").textContent, /SHA-256 cache invalidation complete/);
  assert.deepEqual(["embedded", "skipped", "deleted", "evicted"].map(k => get(k).textContent), [1, 4, 0, 2]);
  assert.equal(get("stats").hidden, false);
  get("cancel").onclick();
  assert.equal(get("stats").hidden, true);
  assert.equal(get("submit").hidden, false);
});

test("invalid Markdown is blocked and an unauthorized paste can be retried without saving the key", async () => {
  const {calls, get, submit} = uploader(() => Response.json({}, {status: 401}));
  get("from-text").onclick();
  get("text").value = "# No policy sections";
  get("key").value = randomUUID();
  await submit();
  assert.equal(calls.length, 0);
  assert.equal(get("status").dataset.kind, "error");
  get("text").value = "## Remote Work\nExample";
  await submit();
  assert.equal(calls.length, 1);
  assert.match(get("status").textContent, /access denied/);
  assert.equal(get("key").value, "");
  assert.equal(get("text").value, "## Remote Work\nExample");
  assert.equal(get("submit").disabled, false);
});

test("pending submits cannot run twice or report success without cache invalidation", async () => {
  let finish;
  const {calls, get, submit} = uploader(() => new Promise(resolve => { finish = resolve; }));
  get("from-text").onclick();
  get("text").value = "## Travel\nExample";
  get("key").value = randomUUID();
  const pending = submit();
  await submit();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(get("status").dataset.kind, "pending");
  assert.equal(get("submit").disabled, true);
  assert.equal(calls.length, 1);
  finish(Response.json({status: "updated", ingestion: receipt.ingestion}));
  await pending;
  assert.equal(get("status").dataset.kind, "error");
  assert.equal(get("submit").disabled, false);
});

test("PDF preview requires review before uploading the extracted text", async () => {
  const content = "## Travel\nUpdated policy";
  const {calls, get, submit} = uploader(() => Response.json(calls.length === 1 ? {content} : receipt));
  const pdf = {name: "policy.pdf", size: 3000};
  get("file").files = [pdf];
  await get("file").onchange();
  const key = randomUUID();
  get("key").value = key;
  await submit();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/policies/pdf-preview");
  assert.equal(calls[0].options.body, pdf);
  assert.equal(get("text").value, content);
  assert.equal(get("key").value, "");
  get("text").value += " (edited)";
  get("key").value = key;
  await submit();
  assert.equal(calls[1].url, "/api/policies/upload");
  assert.equal(JSON.parse(calls[1].options.body).content, content + " (edited)");
});
