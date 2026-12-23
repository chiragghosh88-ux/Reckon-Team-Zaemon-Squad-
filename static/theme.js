"use strict";
(() => {
  const root = document.documentElement;
  const key = "reckon.theme";
  let preference;
  try { preference = localStorage.getItem(key); } catch {}
  const system = matchMedia("(prefers-color-scheme: dark)");
  const initial = system.matches ? "dark" : "light";
  root.dataset.theme = ["light", "dark"].includes(preference) ? preference : initial;

  document.addEventListener("DOMContentLoaded", () => {
    const button = document.getElementById("theme-toggle");
    const label = () => button.setAttribute("aria-label",
      root.dataset.theme === "dark" ? "Switch to light theme" : "Switch to dark theme");
    label();
    let timer;
    button.onclick = () => {
      root.classList.add("theme-change");
      root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, root.dataset.theme); } catch {}
      label();
      clearTimeout(timer);
      timer = setTimeout(() => root.classList.remove("theme-change"), 280);
    };
  });
})();
