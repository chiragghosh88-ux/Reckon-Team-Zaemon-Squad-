/* Run the actual ledger renderer with the page's IDs and a minimal table DOM. */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "..", "static", "index.html"), "utf8");
const script = html.match(/<script>([\s\S]+?)<\/script>/)[1];

function render(turn, cumulative = null, assumption = 50) {
  const elements = {};
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    elements[id] = {
      textContent: "", classList: {toggle() {}}, addEventListener() {}, focus() {},
      querySelector() { return this; }, querySelectorAll() { return []; }
    };
  }
  elements.assumption = {validity: {valid: assumption >= 0 && assumption <= 100}, valueAsNumber: assumption};
  elements.pricing.open = true;
  elements.pricing.querySelector = () => ({value: "19"});
  elements.employees = {validity: {valid: true}, valueAsNumber: 10};
  elements.spend = {validity: {valid: true}, valueAsNumber: 1000};
  const rows = [];
  const body = elements["dual-stages-body"];
  body.replaceChildren = () => { rows.length = 0; };
  body.insertRow = () => {
    const cells = [];
    rows.push(cells);
    return {insertCell() {
      const cell = {dataset: {}};
      cells.push(cell);
      return cell;
    }};
  };
  const document = {getElementById: id => elements[id]};
  // Hold the initial ledger refresh so only the supplied snapshot gets rendered.
  const employeeRequest = () => new Promise(() => {});
  vm.runInNewContext(script + `
    activeTurnData = turn;
    cumulativeData = cumulative;
    ledgerScope = cumulative ? "cumulative" : "turn";
    renderDualStageTable();
  `, {document, employeeRequest, turn, cumulative});
  return {text: id => elements[id].textContent, rows: rows.map(row => row.map(c => c.textContent))};
}

test("eight stages and the summary agree down to one hundred-millionth of a rupee", () => {
  const {rows, text} = render({
    baselineStages: {stage_06_context: 0.00000022},
    optimizedStages: {stage_06_context: 0.00000011},
    baseTotal: 0.00000022, optTotal: 0.00000011
  });
  assert.equal(rows.length, 9);
  assert.deepEqual(rows[5].slice(1), ["0.00000022", "0.00000011", "0.00000011", "50.00%"]);
  assert.deepEqual(rows[8].slice(1), rows[5].slice(1));
  assert.equal(rows[0][4], "—");
  assert.equal(text("kpi-net-saved"), "₹0.00000011");
  assert.equal(text("kpi-reduction"), "50.00%");
});

test("estimated baselines and negative savings are labeled, missing comparisons are hidden", () => {
  const baseline = {baselineStages: {stage_07_llm: 1}, baseTotal: 1};
  assert.equal(render(baseline).text("kpi-reduction"), "—");
  const estimate = render({...baseline, optimizedStages: {stage_07_llm: 1.1}, optTotal: 1.1, estimated: true});
  assert.match(estimate.text("stage-caption"), /estimated/);
  assert.equal(estimate.text("kpi-reduction"), "-10.00%");
  const mixed = render(null, {
    baseline_ledger: {turn_count: 1, total_cost_inr: 1},
    optimized_ledger: {turn_count: 2, total_cost_inr: 0.1}
  });
  assert.equal(mixed.text("kpi-opt-spend"), "₹0.10000000");
  assert.equal(mixed.text("kpi-reduction"), "—");
  assert.equal(mixed.rows[8][4], "—");
});

test("monthly projection uses the ledger rate and subtracts active employee fees", () => {
  const base = {baselineStages: {}, baseTotal: 1};
  assert.equal(render(base).text("roi"), "163.16%");
  assert.match(render(base).text("projection-note"), /Illustrative estimate/);
  assert.equal(render(null, null, 25).text("net"), "₹60.00");
  assert.equal(render(null, null, 0).text("roi"), "-100.00%");
  assert.equal(render(null, null, 101).text("roi"), "—");
  const {text} = render({...base, optimizedStages: {}, optTotal: 0.5});
  assert.equal(text("gross"), "₹500.00");
  assert.equal(text("fee"), "₹190.00");
  assert.equal(text("net"), "₹310.00");
  assert.equal(text("roi"), "163.16%");
  const low = render(null, {
    baseline_ledger: {turn_count: 2, total_cost_inr: 2},
    optimized_ledger: {turn_count: 2, total_cost_inr: 1.8}
  });
  assert.equal(low.text("roi"), "-47.37%");
});

test("local recovery displays costs without a Gemini savings figure", () => {
  const result = render({baselineStages: {}, optimizedStages: {}, baseTotal: 1, optTotal: .1, comparable: false});
  assert.equal(result.text("kpi-reduction"), "—");
  assert.equal(result.text("kpi-net-saved"), "—");
});

test("a split Hindi answer appears before the final comparison without resending", async () => {
  const source = script.slice(script.indexOf("async function fetchJson"), script.indexOf("function scrollChatToBottom"));
  const first = {answer: "चेन्नई ₹6,500", mode: "optimized"};
  const stream = JSON.stringify({partial:first}) + "\n" + JSON.stringify({savings_pct:85}) + "\n";
  let requests = 0;
  const parts = [...Buffer.from(stream)];
  const seen = [];
  const fetchJson = vm.runInNewContext(source + "\nfetchJson", {TextDecoder, employeeRequest:async () => {
    requests++;
    return {ok:true, headers:{get:()=>"application/x-ndjson"}, body:{getReader:()=>({
      read:async ()=>parts.length ? {value:Uint8Array.of(parts.shift()),done:false} : {done:true}
    })}};
  }});
  const data = await fetchJson("/api/chat/dual", {}, arm => {
    assert.ok(parts.length > 0);
    seen.push(arm.answer);
  });
  assert.equal(requests, 1);
  assert.deepEqual(seen, [first.answer]);
  assert.equal(data.savings_pct, 85);
});
