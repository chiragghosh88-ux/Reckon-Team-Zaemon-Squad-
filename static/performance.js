"use strict";
(() => {
  const get = id => document.getElementById(id);
  const dialog = get("performance-dialog");
  const key = get("benchmark-key");
  const run = get("run-button");
  const status = get("benchmark-status");
  const download = get("download-performance");
  let local, live;
  function add(parent, tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }
  function table(parent, headings, rows) {
    const t = add(parent, "table");
    const h = add(add(t, "thead"), "tr");
    headings.forEach(label => add(h, "th", label));
    const body = add(t, "tbody");
    for (const row of rows) {
      const tr = add(body, "tr");
      row.forEach(value => add(tr, "td", value ?? "—"));
    }
  }
  const fmt = (n, digits, suffix = "") => n == null ? "—" : n.toFixed(digits) + suffix;
  function render(parent, report) {
    parent.replaceChildren();
    const score = report.accuracy;
    const date = new Date(report.started_utc).toLocaleString();
    add(parent, "h3", score ? "Gemini results" : "Recorded local run · SQLite WAL");
    add(parent, "p", date + (score ? " · Keyword and policy citation checks" :
      " · Local TF-IDF and FTS5, no Gemini. Separate bursts of 100 requests each."));
    if (score) {
      const metrics = (mode, label) => {
        const m = score[mode];
        return [label, fmt(m.accuracy_pct, 1, "%"), fmt(m.avg_llm_tokens, 1), fmt(m.avg_cost_inr, 6)];
      };
      table(parent, ["Mode", "Accuracy", "Tokens/turn", "₹/turn"],
        [metrics("baseline", "Baseline"), metrics("optimized", "RECKON")]);
      add(parent, "p", "Savings " + fmt(score.overall_savings_pct, 2, "%") +
        " · Configured 8-stage INR rates, including modeled baseline services. Costs are estimates.");
      for (const m of [score.baseline, score.optimized]) {
        add(parent, "p", m.completed + "/" + m.attempted + " completed · " +
          Object.entries(m.models).map(([name,n]) => name + " × " + n).join(", "));
      }
    }
    for (const load of report.loads) {
      const label = {"retrieval-unique":"Distinct policy questions", calculator:"Python calculator", rag:"Gemini RAG"}[load.profile];
      add(parent, "strong", label + " · " + load.completed + "/" + load.concurrency + " completed");
      const row = (name, ms) => [name, ...["p50","p95","p99"].map(k => fmt(ms[k], 2))];
      const rows = [row("Full HTTP", load.http_ms)];
      if (load.retrieval_ms.count) rows.push(row("Retrieval", load.retrieval_ms));
      table(parent, ["Latency (ms)", "P50", "P95", "P99"], rows);
      const events = load.provider_events;
      const details = score ? " · 429s " + (events["429"] || 0) + " · 503s " + (events["503"] || 0) +
        " · Key switches " + (events.secondary_switches || 0) + " · Fallbacks " + (events.model_fallbacks || 0) : "";
      add(parent, "p", load.unique_queries + " unique prompts · " + load.error_pct + "% errors" + details);
    }
    add(parent, "p", "Percentiles cover successful requests. Retrieval excludes query embedding.");
    download.hidden = false;
  }
  get("show-performance").onclick = async () => {
    dialog.showModal();
    if (local) return;
    try {
      const res = await fetch("/static/local-benchmark.json", {cache:"no-store"});
      if (!res.ok) throw new Error();
      local = await res.json();
      render(get("local-results"), local);
    } catch {
      get("local-results").textContent = "Recorded local report unavailable.";
    }
  };
  get("close-performance").onclick = () => dialog.close();
  dialog.onclose = () => { key.value = ""; };
  window.addEventListener("pagehide", () => { key.value = ""; });
  get("run-live").onsubmit = async event => {
    event.preventDefault();
    if (run.disabled) return;
    const admin = key.value.trim();
    key.value = "";
    if (!admin) return;
    run.disabled = true;
    live = undefined;
    get("live-results").replaceChildren();
    status.className = "";
    status.textContent = "Running the accuracy and concurrency tests. Keep this page open.";
    try {
      const session = await employeeSession;
      const res = await fetch("/api/benchmarks/live", {
        method:"POST", credentials:"omit", redirect:"error", cache:"no-store",
        headers:{"X-Admin-API-Key":admin, "X-Session-ID":session.session_id, "X-Session-Token":session.token}
      });
      const data = await res.json();
      if (!res.ok) throw new Error(res.status === 401 ? "Check the admin key and try again." : data.detail);
      if (data.source !== "live Gemini" || !data.accuracy) throw new Error("Missing live results.");
      render(get("live-results"), data);
      live = data;
      status.textContent = "Run finished. Check completion counts before comparing costs.";
    } catch (error) {
      status.className = "error";
      status.textContent = error.message || "No live result received.";
    } finally {
      run.disabled = false;
    }
  };
  download.onclick = () => {
    const report = live || local;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)], {type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = live ? "RECKON-Gemini.json" : "RECKON-local.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
})();
