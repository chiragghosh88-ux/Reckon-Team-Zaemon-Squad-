"use strict";

// sessionStorage survives refresh, but a duplicated tab can start with a copy.
// Hold one Web Lock per live tab before sending even the first ledger request.
async function openEmployeeSession() {
  const key = "reckon.employee.v1";
  const randomHex = bytes => Array.from(crypto.getRandomValues(new Uint8Array(bytes)),
    value => value.toString(16).padStart(2, "0")).join("");
  const fresh = () => ({session_id: randomHex(16), token: randomHex(32)});
  let saved;
  try {
    saved = JSON.parse(sessionStorage.getItem(key));
  } catch { /* Storage unavailable or invalid. Start with a new identity. */ }
  const reload = performance.getEntriesByType("navigation")[0]?.type === "reload";
  const valid = /^[0-9a-f]{32}$/.test(saved?.session_id) && /^[0-9a-f]{64}$/.test(saved?.token);
  let session = valid && reload && navigator.locks ? saved : fresh();

  if (navigator.locks) {
    function acquire(id) {
      return new Promise((resolve, reject) => {
        navigator.locks.request("reckon-session-" + id, {ifAvailable: true}, lock => {
          resolve(Boolean(lock));
          if (lock) return new Promise(release => window.addEventListener("pagehide", release, {once: true}));
        }).catch(reject);
      });
    }
    try {
      if (!await acquire(session.session_id)) {
        session = fresh();
        if (!await acquire(session.session_id)) throw new Error("Session already active.");
      }
    } catch {
      // A restricted context may prevent lock acquisition. Never reuse copied credentials.
      session = fresh();
    }
  }
  try {
    sessionStorage.setItem(key, JSON.stringify(session));
  } catch { /* Keep the credential only in this document if storage is disabled. */ }
  return Object.freeze(session);
}

window.addEventListener("pageshow", event => {
  if (event.persisted) location.reload();
});

const employeeSession = openEmployeeSession();

async function employeeRequest(url, payload) {
  const {session_id, token} = await employeeSession;
  const headers = {"X-Reckon-View":"employee", "X-Session-ID": session_id, "X-Session-Token": token};
  const options = {headers, cache: "no-store", credentials: "same-origin", redirect: "error"};
  if (payload !== undefined) {
    headers["Content-Type"] = "application/json";
    options.method = "POST";
    options.body = JSON.stringify({...payload, session_id});
  }
  return fetch(url, options);
}

// Employee sign-in never writes or clears the HR portal cookie.
(() => {
  const group = document.getElementById("hr-identity");
  const select = document.getElementById("hr-demo");
  if (group.dataset.demo !== "true") return;
  const headers = {"X-Reckon-View":"employee","Content-Type":"application/json"};
  function resetTab() {
    sessionStorage.removeItem("reckon.employee.v1");
    location.reload();
  }
  window.addEventListener("storage", e => {
    if (e.key === "reckon.employeeChanged") resetTab();
  });
  function error() {
    const banner = document.getElementById("error-banner");
    banner.textContent = "Employee sign-in failed. Refresh and try again.";
    banner.style.display = "block";
  }
  fetch("/api/auth/me",{headers,cache:"no-store"}).then(r=>{
    if (!r.ok) throw Error();
    return r.json();
  }).then(user=>{
    select.value = select.dataset.previous = user.emp_code || "";
    group.hidden = false;
  }).catch(error);
  select.onchange = async () => {
    const emp_code = select.value;
    select.disabled = true;
    try {
      const path = emp_code ? "demo-employee" : "logout";
      const result = await fetch("/api/auth/"+path,{method:"POST",headers,body:JSON.stringify({emp_code})});
      if (!result.ok) throw Error();
      localStorage.setItem("reckon.employeeChanged",String(Date.now()));
      resetTab();
    } catch {
      select.value = select.dataset.previous;
      select.disabled = false;
      error();
    }
  };
})();
