(() => {
  "use strict";
  const get = key => document.getElementById("hr-" + key);
  const portal = get("portal"), side = get("side"), toast = get("toast");
  const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const time = t => esc(new Date(t).toLocaleString("en-IN"));
  const money = n => n == null ? "—" : "₹" + Number(n).toLocaleString("en-IN");
  const pill = text => '<span class="hr-pill '+esc(text)+'">'+esc(text.replaceAll("_"," "))+'</span>';
  const button = (attr, text) => '<button type="button" class="btn" '+attr+'>'+text+'</button>';
  const inspect = id => button('data-inspect="'+Number(id)+'"', "Inspect");
  let admin = false, cursor = 0, page = 1, timer, hiding, busy = false, generation = 0, listId = 0;
  let filters = new URLSearchParams();

  function clearAdmin() {
    admin = false;
    generation++;
    clearInterval(timer);
    side.close();
    side.replaceChildren();
    document.body.append(toast);
    toast.hidden = true;
    toast.textContent = "";
    get("badge").hidden = get("console").hidden = get("out").hidden = get("bell").hidden = true;
    get("login").hidden = false;
    get("rows").replaceChildren();
    get("kpis").replaceChildren();
    get("filters").reset();
    page = 1;
    filters = new URLSearchParams();
    cursor = 0;
    document.title = "HR Portal · RECKON";
    portal.classList.remove("active");
  }
  async function api(path, method="GET", data) {
    const before = generation;
    const response = await fetch("/api/"+path, {method, cache:"no-store", credentials:"same-origin",
      headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
    const result = await response.json();
    if (before !== generation) throw new Error("Session changed.");
    if (!response.ok) {
      if (path.startsWith("hr/") && [401,403].includes(response.status)) clearAdmin();
      throw new Error(typeof result.detail==="string" ? result.detail : "Check your input and try again.");
    }
    return result;
  }
  function showError(e) {
    if (side.open) notify(e.message);
    else get("error").textContent = e.message;
  }
  function notify(message) {
    (side.open ? side : document.body).append(toast);
    toast.textContent = message;
    toast.onclick = null;
    toast.hidden = false;
    clearTimeout(hiding);
    hiding = setTimeout(() => toast.hidden=true, 6500);
  }
  function badge(n) {
    get("badge").hidden = !admin || !n;
    get("badge").textContent = n;
    document.title = (n ? "("+n+") " : "") + "HR Portal · RECKON";
  }
  async function list() {
    const current = ++listId;
    const result = await api("hr/audit-logs?page="+page+"&"+filters);
    if (current !== listId) return;
    get("rows").innerHTML = result.items.map(r => `<tr>
      <td><time>${time(r.created_at)}</time></td>
      <td>${esc(r.employee_name)} · ${esc(r.emp_code)}</td><td>${esc(r.department)}</td>
      <td>${esc(r.raw_query.slice(0,110))}</td><td><strong>${r.risk_score}</strong> ${pill(r.severity)}</td>
      <td>${r.risk_categories.map(pill).join(" ") || "—"}</td><td>${esc(r.review_status.replaceAll("_"," "))}</td>
      <td>${inspect(r.id)}</td></tr>`).join("") || '<tr><td colspan="8">No matching queries.</td></tr>';
    get("page").textContent = result.total+" records · Page "+page;
    get("prev").disabled = page <= 1;
    get("next").disabled = page*result.limit >= result.total;
  }
  async function refresh() {
    if (!admin) return;
    const [stats, chain] = await Promise.all([api("hr/notifications/summary"),api("hr/integrity/verify"),list()]);
    badge(stats.unread_count);
    get("storage").hidden = !stats.temporary_storage;
    get("kpis").innerHTML = [
      ["Unread alerts",stats.unread_count],["Critical / high open",stats.critical_open_count+" / "+stats.high_open_count],
      ["Flagged today",stats.flagged_today],["Ledger chain",chain.valid?"Verified ✓":"Tampered!"]
    ].map(([label,value])=>`<div>${label}<strong>${esc(value)}</strong></div>`).join("");
    if (stats.critical_open_count || stats.high_open_count) get("kpis").children[1].querySelector("strong").className="attention";
  }
  async function poll(initial=false) {
    if (busy || !admin || document.visibilityState!=="visible") return;
    busy = true;
    try {
      const result = await api("hr/notifications?after_id="+cursor);
      const changed = String(result.unread_count) !== get("badge").textContent;
      badge(result.unread_count);
      cursor = result.latest_id;
      const urgent = result.items.filter(x=>!x.is_read && ["HIGH","CRITICAL","MEDIUM"].includes(x.severity));
      if (!initial && (result.items.length || changed)) {
        if (side.open && get("read-all")) await inbox();
        await refresh();
      }
      if (!admin) return;
      if (urgent.length) {
        const alert = initial ? urgent[0] : urgent[urgent.length-1];
        notify(alert.message);
        const label = document.createElement("strong");
        label.textContent = (initial ? "Unread alert" : "New alert") + " · Inspect trace →";
        toast.prepend(label);
        toast.onclick = () => { toast.hidden = true; trace(alert.audit_log_id).catch(showError); };
      }
      get("live").textContent = "● Live · Checked " + new Date().toLocaleTimeString();
      get("live").className = "connected";
    } finally { busy = false; }
  }
  function schedule(initial=false) {
    clearInterval(timer);
    if (!admin || document.visibilityState!=="visible") return;
    function failed(e) {
      get("live").textContent = "Reconnect pending";
      get("live").className = "";
      showError(e);
    }
    poll(initial).catch(failed);
    timer = setInterval(()=>poll().catch(failed),5000);
  }
  function drawer(title, body) {
    side.innerHTML = '<header><h2>'+title+'</h2>'+button("data-close","Close")+"</header>"+body;
    if (!side.open) side.showModal();
    side.scrollTop = 0;
  }
  async function inbox() {
    const result = await api("hr/notifications?limit=200");
    badge(result.unread_count);
    drawer("Notifications", '<article>'+button('id="hr-read-all"',"Mark all read")+'</article>'+
      (result.items.map(n => `<article class="${n.is_read?"":"hr-unread"}">
        ${pill(n.severity)} <time>${time(n.created_at)}</time>
        <h3>${esc(n.employee_name)} · ${esc(n.emp_code)}</h3><p>${esc(n.title)}</p>
        <div class="hr-actions">${inspect(n.audit_log_id)}
        ${n.is_read?"Read":button('data-read="'+n.id+'"',"Mark read")}</div></article>`).join("") || "<article>No alerts yet.</article>"));
  }
  async function trace(id) {
    const r = await api("hr/audit-logs/"+id);
    drawer("Trace #"+r.id,`<article>
      ${pill(r.severity)} <strong>${r.risk_score} / 100</strong> · ${time(r.created_at)}
      <h3>${esc(r.employee_name)} · ${esc(r.emp_code)} · ${esc(r.department)}</h3>
      <p>${esc(r.endpoint)} · Session ${esc(r.session_id)}</p>
      <h3>Employee query</h3><p>${esc(r.raw_query)}</p>
      <h3>Response excerpt</h3><p>${esc(r.response_excerpt)}</p>
      <h3>Requested / policy cap / excess</h3>
      <strong>${money(r.amount_requested_inr)} / ${money(r.policy_cap_inr)} / ${money(r.excess_amount_inr)}</strong>
      <h3>Matched rules · ${esc(r.action_taken)}</h3>
      ${r.matched_rules.map(m=>`<p>${pill(m.category)} +${m.points} <mark>${esc(m.match)}</mark> · ${esc(m.reason)}</p>`).join("") || "No matches"}
      <h3>SHA-256 · ${r.integrity_valid?"Verified ✓":"Tampered!"}</h3><code>${esc(r.integrity_hash)}</code>
      <h3>Recent flags</h3>
      ${r.employee_recent_flags.map(x=>`<p>${inspect(x.id)} ${pill(x.severity)} ${esc(x.raw_query.slice(0,65))}</p>`).join("") || "None"}
      <h3>Review · ${esc(r.review_status)}</h3><p>${esc(r.reviewed_by)} ${r.reviewed_at?time(r.reviewed_at):""}</p>
      <label>HR notes<textarea id="hr-notes" rows="4" maxlength="10000">${esc(r.hr_notes)}</textarea></label>
      <div class="hr-actions" data-log="${r.id}">
       ${button('data-review="UNDER_REVIEW"',"Under review")}${button('data-review="ESCALATED"',"Escalate")}${button('data-review="CLEARED"',"Clear")}
      </div></article>`);
  }
  async function start() {
    admin = true;
    portal.classList.add("active");
    get("login").hidden = true;
    get("console").hidden = get("out").hidden = get("bell").hidden = false;
    get("error").textContent = "";
    schedule(true);
    await refresh();
  }
  get("login").onsubmit = async event=>{
    event.preventDefault();
    const form = event.target, submit = form.querySelector("button");
    submit.disabled = true;
    get("error").textContent = "";
    try {
      await api("auth/hr/login","POST",Object.fromEntries(new FormData(form)));
      form.reset();
      await start();
    } catch(e) { showError(e); }
    finally { submit.disabled = false; }
  };
  get("out").onclick = async ()=>{
    try {
      await api("auth/logout","POST");
      clearAdmin();
      localStorage.setItem("reckon.hrLogout",String(Date.now()));
    } catch(e) { showError(e); }
  };
  window.addEventListener("storage", e => {
    if (e.key === "reckon.hrLogout") clearAdmin();
  });
  get("bell").onclick = ()=>inbox().catch(showError);
  get("filters").onsubmit = event=>{
    event.preventDefault();
    filters = new URLSearchParams([...new FormData(event.target)].filter(([,v])=>v));
    page=1;
    refresh().catch(showError);
  };
  get("export").onclick = ()=>location.assign("/api/hr/audit-logs/export.csv?"+filters);
  get("prev").onclick = ()=>{page--;list().catch(showError);};
  get("next").onclick = ()=>{page++;list().catch(showError);};
  document.addEventListener("click", async event=>{
    const btn = event.target.closest(".hr-panel button");
    if (!btn) return;
    try {
      if (btn.hasAttribute("data-close")) btn.closest("dialog").close();
      if (btn.dataset.inspect) await trace(btn.dataset.inspect);
      if (btn.dataset.read || btn.id==="hr-read-all") {
        if (btn.dataset.read) await api("hr/notifications/"+btn.dataset.read+"/read","PATCH");
        else await api("hr/notifications/read-all","POST");
        await Promise.all([refresh(),inbox()]);
      }
      if (btn.dataset.review) {
        await api("hr/audit-logs/"+btn.parentElement.dataset.log+"/review","PATCH",
          {review_status:btn.dataset.review,hr_notes:get("notes").value});
        side.close();
        await refresh();
      }
    } catch(e) { showError(e); }
  });
  document.addEventListener("visibilitychange",()=>schedule());
  window.addEventListener("pagehide",()=>clearInterval(timer));
  window.addEventListener("pageshow", e => { if (e.persisted) location.reload(); });
  api("auth/me").then(user=>{
    if (user.role === "hr_admin" && !admin) return start();
  }).catch(showError);
})();
