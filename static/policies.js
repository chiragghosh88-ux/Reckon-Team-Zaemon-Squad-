"use strict";

// Keep the admin credential out of employee requests, URLs and browser storage.
(() => {
  const get = id => document.getElementById("policy-" + id);
  const dialog = get("dialog");
  const form = get("form");
  const key = get("key");
  const file = get("file");
  const editor = get("text");
  const drop = get("drop");
  const status = get("status");
  const submit = get("submit");
  let selected = null;
  let source = "file";
  let busy = false;
  let revision = 0;

  function feedback(message = "", kind = "") {
    status.textContent = message;
    status.dataset.kind = kind;
  }

  function countSections(content) {
    return content.trim().split(/\r?\n/).filter(line => /^##\s+\S/.test(line)).length;
  }

  function updateSections() {
    if (!busy) submit.textContent = source === "file" && selected?.pdf ? "Preview PDF" : "Replace policies";
    if (source === "file" && selected?.pdf) {
      get("sections").textContent = "Preview the text before replacing any policies.";
      return;
    }
    const content = source === "file" ? selected?.content : editor.value;
    const count = content ? countSections(content) : 0;
    get("sections").textContent = count
      ? count + (count === 1 ? " policy section detected." : " policy sections detected.")
      : "Start each section with a ## heading.";
  }

  function chooseSource(next) {
    source = next;
    for (const name of ["file", "text"]) {
      get("from-" + name).classList.toggle("active", source === name);
      get("from-" + name).setAttribute("aria-pressed", String(source === name));
    }
    get("file-area").hidden = next !== "file";
    editor.hidden = next !== "text";
    feedback();
    updateSections();
    if (!editor.hidden) editor.focus();
  }

  function resetFile() {
    selected = null;
    file.value = "";
    get("filename").textContent = "Choose PDF or Markdown";
    get("hint").textContent = "Drop a text PDF (2 MB max) or a .md file";
    updateSections();
  }

  async function readFile(files) {
    if (busy || !files.length) return;
    const item = files[0];
    const oneFile = files.length === 1;
    const version = ++revision;
    resetFile();
    if (oneFile && /\.pdf$/i.test(item.name)) {
      if (!item.size || item.size > 2 * 1024 * 1024) {
        feedback("Choose a non-empty PDF of up to 2 MB.", "error");
        return;
      }
      selected = {pdf: item, filename: item.name};
      get("filename").textContent = item.name;
      get("hint").textContent = "Text PDF · review before publishing";
      feedback();
      updateSections();
      return;
    }
    if (!oneFile || !/\.(md|markdown)$/i.test(item.name)) {
      feedback("Choose one PDF or Markdown file.", "error");
      return;
    }
    try {
      const content = await item.text();
      if (version !== revision) return;
      if (!countSections(content)) {
        feedback("This file needs at least one section. Use a heading such as ## Travel.", "error");
        return;
      }
      selected = {content, filename: item.name};
      get("filename").textContent = item.name;
      get("hint").textContent = "Choose another file";
      feedback();
      updateSections();
    } catch {
      if (version === revision) feedback("Couldn’t read this file. Choose another file.", "error");
    }
  }

  get("from-file").onclick = () => chooseSource("file");
  get("from-text").onclick = () => chooseSource("text");
  editor.oninput = () => { feedback(); updateSections(); };
  drop.onclick = () => file.click();
  file.onchange = () => readFile(file.files);
  drop.ondragover = event => {
    event.preventDefault();
    if (!busy) drop.classList.add("dragging");
  };
  drop.ondragleave = () => drop.classList.remove("dragging");
  drop.ondrop = event => {
    event.preventDefault();
    drop.classList.remove("dragging");
    readFile(event.dataTransfer.files);
  };

  function setBusy(value) {
    busy = value;
    form.setAttribute("aria-busy", String(value));
    for (const id of ["fields", "submit", "cancel", "close"]) get(id).disabled = value;
    submit.textContent = value ? "Uploading…" : "Replace policies";
  }

  document.getElementById("btn-upload").onclick = () => dialog.showModal();
  get("close").onclick = get("cancel").onclick = () => dialog.close();
  dialog.oncancel = event => { if (busy) event.preventDefault(); };
  window.addEventListener("pagehide", () => { key.value = ""; });
  dialog.onclose = () => {
    revision++;
    form.reset();
    key.value = "";
    get("fields").hidden = submit.hidden = get("intro").hidden = false;
    get("stats").hidden = true;
    get("cancel").textContent = "Cancel";
    resetFile();
    chooseSource("file");
  };

  form.onsubmit = async event => {
    event.preventDefault();
    if (busy || submit.hidden) return;
    const payload = source === "file" ? selected : {content: editor.value, filename: "policies.md"};
    if (!payload || (!payload.pdf && !countSections(payload.content))) {
      feedback("Add a Markdown document with at least one ## section heading.", "error");
      (source === "file" ? drop : editor).focus();
      return;
    }
    const adminKey = key.value.trim();
    key.value = "";
    if (!adminKey) {
      feedback("Enter the admin key.", "error");
      key.focus();
      return;
    }
    revision++;
    setBusy(true);
    feedback(payload.pdf ? "Reading PDF…" : "Uploading policies and checking SHA-256 hashes…", "pending");
    try {
      const {session_id, token} = await employeeSession;
      const response = await fetch(payload.pdf ? "/api/policies/pdf-preview" : "/api/policies/upload", {
        method: "POST", credentials: "omit", cache: "no-store", redirect: "error",
        headers: {
          "Content-Type": payload.pdf ? "application/pdf" : "application/json", "X-Admin-API-Key": adminKey,
          "X-Session-ID": session_id, "X-Session-Token": token
        },
        body: payload.pdf || JSON.stringify(payload)
      });
      if (response.status === 401) {
        feedback("Admin access denied. Check the key and try again.", "error");
        return;
      }
      if (payload.pdf) {
        const draft = await response.json();
        if (!response.ok || !draft.content) {
          feedback(draft.detail || "Could not extract this PDF.", "error");
          return;
        }
        editor.value = draft.content;
        chooseSource("text");
        feedback("Review all sections and amounts from " + payload.filename +
          ". Use ## headings. Re-enter your key to replace the full policy.", "pending");
        return;
      }
      if (!response.ok) {
        feedback("Upload failed (HTTP " + response.status + "). Check the document and server configuration.", "error");
        return;
      }
      const result = await response.json();
      const summary = result.ingestion;
      const counts = {
        embedded: summary?.embedded, skipped: summary?.skipped,
        deleted: summary?.deleted, evicted: result.stale_cache_evicted
      };
      if (result.status !== "updated" ||
          !Object.values(counts).every(n => Number.isInteger(n) && n >= 0) ||
          counts.embedded + counts.skipped !== summary.total_sections) {
        throw new Error("Incomplete upload receipt");
      }
      for (const [name, count] of Object.entries(counts)) get(name).textContent = count;
      get("intro").hidden = get("fields").hidden = submit.hidden = true;
      get("stats").hidden = false;
      get("cancel").textContent = "Done";
      const n = summary.total_sections;
      feedback("Policies updated. Ingestion and SHA-256 cache invalidation complete. " +
        n + (n === 1 ? " section is active." : " sections are active."), "success");
    } catch {
      feedback("Couldn’t confirm the update. Check the active policy before retrying.", "error");
    } finally {
      setBusy(false);
      updateSections();
      (submit.hidden ? get("cancel") : key).focus();
    }
  };
})();
