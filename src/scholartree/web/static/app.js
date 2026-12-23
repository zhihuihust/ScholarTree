import { benchmarkColumn, metricLabel, t } from "./i18n.js?v=20261224a";
import { renderTree, svgElement } from "./tree_viz.js?v=20261224a";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const state = {
  language: initialLanguage(), view: "home", tab: "survey",
  user: null, settings: null, providers: {}, profiles: [], editingProfile: "", history: [],
  showcases: [], showcaseRuns: new Map(),
  authMode: "login", selectedNode: null, selectedCitation: null, pinned: null, hover: null,
  ownerVersion: 0, corpus: null, corpusFailed: false,
  activeRun: null, viewingActive: false, viewedRun: null,
};
const messages = new Map();
let toastTimer;
let navigationVersion = 0;
let historyVersion = 0;
let replayController = null;
let treeView;

const paths = {
  sidebar: "M4 5h16v14H4z M9 5v14",
  document: "M13 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V9z M13 3v6h6 M9 13h6m-6 4h4",
  settings: "M10.2 3.4C10.4 2.25 13.6 2.25 13.8 3.4C14 4.55 14.8 5.53 15.5 5.94C16.2 6.35 17.45 6.54 18.55 6.14" +
    "C19.64 5.74 21.24 8.51 20.35 9.26C19.45 10.01 19 11.19 19 12C19 12.81 19.45 13.99 20.35 14.74" +
    "C21.24 15.49 19.64 18.26 18.55 17.86C17.45 17.46 16.2 17.66 15.5 18.06C14.79 18.46 14 19.45 13.8 20.6" +
    "C13.6 21.75 10.4 21.75 10.2 20.6C10 19.45 9.2 18.47 8.5 18.06C7.8 17.65 6.55 17.46 5.45 17.86" +
    "C4.36 18.26 2.76 15.49 3.65 14.74C4.55 13.99 5 12.81 5 12C5 11.19 4.55 10.01 3.65 9.26" +
    "C2.76 8.51 4.36 5.74 5.45 6.14C6.55 6.54 7.8 6.34 8.5 5.94C9.21 5.54 10 4.55 10.2 3.4Z " +
    "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z",
  user: "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20Z M12 7a3 3 0 1 0 0 6 3 3 0 0 0 0-6Z M6.3 19.7a6 6 0 0 1 11.4 0",
  chevron: "m6 9 6 6 6-6",
  plus: "M12 5v14 M5 12h14", minus: "M5 12h14", close: "m6 6 12 12 M18 6 6 18",
  eye: "M2 12s3-6 10-6 10 6 10 6-3 6-10 6-10-6-10-6z M15 12a3 3 0 1 0-6 0 3 3 0 0 0 6 0z",
  eyeOff: "M3 3l18 18 M10 6a11 11 0 0 1 2 0c7 0 10 6 10 6a13 13 0 0 1-3 3 M6 7.5A15 15 0 0 0 2 12s3 6 10 6a11 11 0 0 0 4-.8",
  expand: "M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
  history: "M4 10a8 8 0 1 1 1.8 7.2 M4 5v5h5 M12 8v4l3 2",
  spark: "m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5z",
  bolt: "m13 2-9 12h7l-1 8 10-12h-7z",
  send: "m5 12 6 6 8-12 M11 18v-5l8-7-15 4z",
  arrow: "M5 12h13m-5-5 5 5-5 5", back: "M19 12H6m5 5-5-5 5-5",
  book: "M12 6C9 4 6 4 3 5v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1v14",
  layers: "m12 3 9 5-9 5-9-5z M3 12l9 5 9-5 M3 16l9 5 9-5",
  chart: "M4 4v16h16 M8 16v-3m5 3V8m5 8v-6",
  logout: "M12 4H4v16h8 M9 12h12m-4-4 4 4-4 4",
  trash: "M4 7h16 M9 7V4h6v3 M6 7l1 13h10l1-13 M10 10v6m4-6v6",
  reset: "M3 10a9 9 0 1 1 1 7 M3 4v6h6",
  check: "m5 12 4 4 10-10",
  search: "M15 15l5 5 M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0z",
  network: "M12 8v8m-4-4h8 M8 4h8v4H8z M8 16h8v4H8z M2 9h4v6H2z M18 9h4v6h-4z",
  activity: "M3 13h4l3-7 4 12 3-5h4",
  external: "M14 4h6v6 M20 4l-9 9 M10 5H5v14h14v-5",
};

function brandLogoSvg() {
  const svg = svgElement("svg", {
    viewBox: "2 2 20 20", fill: "none", "stroke-linecap": "round", "aria-hidden": "true",
  });
  const strokes = [
    ["M11.8 20.6V12.6", "#5b52f0", 2.25, "tree-trunk-lower", 0, 280],
    ["M11.8 12.6V4.0", "#111827", 1.95, "tree-trunk-upper", 180, 260],
    ["M11.8 16.5L4.0 13.4", "#111827", 1.85, "tree-branch", 210, 300],
    ["M11.8 15.0L18.4 12.6", "#111827", 1.45, "tree-branch", 260, 300],
    ["M11.8 13.2L5.5 7.9", "#111827", 1.55, "tree-branch", 320, 300],
    ["M11.8 12.2L19.6 5.6", "#111827", 2.1, "tree-branch", 380, 300],
    ["M11.8 9.2L7.8 4.4", "#111827", 1.9, "tree-branch", 440, 300],
    ["M11.8 7.6L14.9 3.6", "#111827", 1.4, "tree-branch", 500, 300],
  ];
  for (const [d, stroke, width, className, delay, duration] of strokes) {
    const path = svgElement("path", { d, stroke, "stroke-width": width, pathLength: 1, class: className });
    path.style.setProperty("--grow-delay", `${delay}ms`);
    path.style.setProperty("--grow-duration", `${duration}ms`);
    svg.append(path);
  }
  return svg;
}

function icon(name) {
  if (name === "tree") return brandLogoSvg();
  const svg = svgElement("svg", {
    viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    "stroke-width": name === "user" || name === "settings" ? 1.75 : 1.7,
    "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true",
  });
  svg.append(svgElement("path", { d: paths[name] }));
  return svg;
}

function el(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value != null) element.textContent = value;
  return element;
}

function iconText(name, text) {
  const label = el("span");
  label.dataset.icon = name;
  label.append(icon(name));
  return [label, document.createTextNode(text)];
}

function initialLanguage() {
  try {
    const saved = localStorage.getItem("scholartree-language");
    if (saved === "zh" || saved === "en") return saved;
  } catch { /* Storage may be disabled by the browser. */ }
  return navigator.language.startsWith("zh") ? "zh" : "en";
}

const label = (key, params) => t(state.language, key, params);
const number = (value) => value == null ? "—" : Number(value).toLocaleString(state.language);
const percent = (value) => value == null ? "—" :
  (value / 100).toLocaleString(state.language, { style: "percent", maximumFractionDigits: 1 });
const statusRatio = (metrics, key) => metrics?.[key] == null ? "—" : percent(metrics[key] * 100);
const languageBadge = (language) => language === "zh" ? "中文" : "EN";
const modeLabel = (mode) => label({ demo: "demoBadge", showcase: "showcaseBadge" }[mode] ?? "apiBadge");

function setMessage(selector, code, type = "", params = {}) {
  const element = $(selector);
  if (!code) {
    messages.delete(selector);
    element.hidden = true;
    return;
  }
  if (label(code) === code) code = "requestFailed";
  messages.set(selector, { code, params });
  element.classList.remove("error", "notice", "success");
  if (type) element.classList.add(type);
  element.textContent = label(code, params);
  element.hidden = false;
}

function toast(code, type) {
  clearTimeout(toastTimer);
  setMessage("#toast", code, type);
  renderToastAction();
  toastTimer = setTimeout(() => setMessage("#toast", null), 3700);
}

function renderToastAction() {
  if (messages.get("#toast")?.code !== "alreadyRunning") return;
  const action = el("button", "toast-action", label("returnToLive"));
  action.type = "button";
  action.addEventListener("click", showActiveRun);
  $("#toast").append(action);
}

function localize() {
  document.documentElement.lang = state.language;
  for (const field of $$("input, textarea, select")) field.setCustomValidity("");
  for (const element of $$("[data-i18n]")) element.textContent = label(element.dataset.i18n);
  for (const element of $$("[data-placeholder]")) element.placeholder = label(element.dataset.placeholder);
  for (const element of $$("[data-label]")) element.setAttribute("aria-label", label(element.dataset.label));
  for (const element of $$("[data-title]")) element.title = label(element.dataset.title);
  for (const button of $$("[data-lang]")) button.setAttribute("aria-pressed", button.dataset.lang === state.language);
  const nextLanguage = state.language === "en" ? "zh" : "en";
  const railLanguage = $("#rail-language");
  railLanguage.textContent = nextLanguage === "zh" ? "中" : "EN";
  railLanguage.title = label(nextLanguage === "zh" ? "switchToChinese" : "switchToEnglish");
  railLanguage.setAttribute("aria-label", railLanguage.title);
  renderSidebarVisibility();
  for (const [selector, { code, params }] of messages) $(selector).textContent = label(code, params);
  renderToastAction();
  renderAccount();
  renderHistory();
  renderShowcases();
  renderCorpus();
  renderProviderOptions();
  renderModelOptions();
  renderSettingStatus();
  renderAuth();
  if (state.view === "workspace") renderWorkspace();
}

function setLanguage(language) {
  state.language = language;
  try { localStorage.setItem("scholartree-language", language); } catch { /* Use the active language. */ }
  localize();
}

async function api(path, { method = "GET", data, signal, stream = false, headers: extraHeaders = {} } = {}) {
  let response;
  const headers = { Accept: stream ? "application/x-ndjson" : "application/json", ...extraHeaders };
  if (data != null) headers["Content-Type"] = "application/json";
  try {
    response = await fetch(path, { method, headers, body: data == null ? undefined : JSON.stringify(data), signal });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("networkError");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(body?.error_code || "requestFailed");
  }
  if (stream) return response;
  return response.status === 204 ? null : await response.json();
}

const smallScreen = matchMedia("(max-width: 900px)");
const sidebarStorageKey = "scholartree-sidebar-collapsed";
let sidebarCollapsed = false;
let sidebarPeek = false;
let drawerOpen = false;
try { sidebarCollapsed = localStorage.getItem(sidebarStorageKey) === "true"; } catch { /* Use the default layout. */ }

function renderSidebarToggle(button, expanded, labelKey) {
  button.setAttribute("aria-expanded", expanded);
  button.title = label(labelKey);
  button.setAttribute("aria-label", button.title);
}

function renderSidebarVisibility() {
  const mobile = smallScreen.matches;
  const collapsed = !mobile && sidebarCollapsed;
  const peek = collapsed && sidebarPeek;
  const shell = $(".shell");
  const toggle = $("#sidebar-toggle");
  shell.classList.toggle("sidebar-collapsed", collapsed);
  shell.classList.toggle("sidebar-peek", peek);
  shell.classList.toggle("sidebar-drawer-open", drawerOpen);
  $("#sidebar").inert = mobile && !drawerOpen;
  $("#main").inert = drawerOpen;
  $("#sidebar-backdrop").hidden = !drawerOpen;
  const rail = collapsed && !peek;
  toggle.inert = rail;
  $("#language-switch").inert = rail;
  $("#rail-language").inert = !rail;
  renderSidebarToggle(toggle, mobile ? drawerOpen : !collapsed || peek,
    mobile ? "hideSidebar" : collapsed ? "pinSidebar" : "collapseSidebar");
  renderSidebarToggle($("#mobile-sidebar-toggle"), drawerOpen, drawerOpen ? "hideSidebar" : "showSidebar");
}

function setDrawer(open) {
  drawerOpen = open;
  if (!open) $("#account").open = false;
  renderSidebarVisibility();
}

function bindSidebar() {
  const sidebar = $("#sidebar");
  const toggle = $("#sidebar-toggle");
  const dialogs = $$("#settings-dialog, #auth-dialog, #delete-dialog");

  function openPeek() {
    if (smallScreen.matches || !sidebarCollapsed || sidebarPeek) return;
    sidebarPeek = true;
    renderSidebarVisibility();
  }

  function closePeek() {
    if (!sidebarPeek || sidebar.matches(":hover") ||
        sidebar.querySelector("details[open], dialog[open], [popover]:popover-open") ||
        dialogs.some((dialog) => dialog.open)) return;
    sidebarPeek = false;
    renderSidebarVisibility();
  }

  sidebar.addEventListener("mouseenter", openPeek);
  sidebar.addEventListener("mouseleave", closePeek);
  sidebar.addEventListener("toggle", closePeek, true);
  sidebar.addEventListener("close", closePeek, true);
  for (const dialog of dialogs) dialog.addEventListener("close", closePeek);
  sidebar.addEventListener("focusin", ({ target }) => {
    if (target.id !== "rail-language" && target.matches(":focus-visible")) openPeek();
  });
  sidebar.addEventListener("focusout", ({ relatedTarget }) => {
    if (!sidebar.contains(relatedTarget)) queueMicrotask(closePeek);
  });

  function toggleDrawer() {
    setDrawer(!drawerOpen);
    (drawerOpen ? toggle : $("#mobile-sidebar-toggle")).focus();
  }
  $("#mobile-sidebar-toggle").addEventListener("click", toggleDrawer);
  $("#sidebar-backdrop").addEventListener("click", toggleDrawer);
  toggle.addEventListener("click", () => {
    if (smallScreen.matches) {
      toggleDrawer();
      return;
    }
    if (!sidebarCollapsed && document.activeElement === toggle) {
      $("#brand").focus({ preventScroll: true });
    }
    sidebarCollapsed = !sidebarCollapsed;
    // After unpinning, the pointer must leave and enter again to trigger a peek.
    sidebarPeek = false;
    try { localStorage.setItem(sidebarStorageKey, sidebarCollapsed); } catch { /* Use the active layout. */ }
    renderSidebarVisibility();
    requestFlyFrame(true);
  });
  smallScreen.addEventListener("change", () => {
    sidebarPeek = false;
    setDrawer(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && drawerOpen && !event.defaultPrevented &&
        !document.activeElement?.closest("dialog")) toggleDrawer();
  });
}

function moveComposer(workspace) {
  const form = $("#research-form");
  for (const menu of $$(".picker-menu:popover-open", form)) menu.hidePopover();
  if (workspace) $("#workspace-composer").append(form);
  else $(".hero").after(form);
  $("#topic").dataset.placeholder = workspace ? "newTopic" : "searchPlaceholder";
  $("#topic").placeholder = label($("#topic").dataset.placeholder);
}

function cancelResearch() {
  state.activeRun?.controller.abort();
  renderRunNavigation();
}

function bloomHeroTree() {
  const mark = $(".hero-mark");
  mark.classList.remove("is-blooming");
  if (reducedMotion.matches) return;
  void mark.offsetWidth;
  mark.classList.add("is-blooming");
}

function showHome({ clear = false, focus = false } = {}) {
  navigationVersion++;
  stopShowcaseReplay();
  clearFlyLine();
  state.view = "home";
  state.viewingActive = false;
  state.viewedRun = null;
  if ($("#expanded-tree").open) $("#expanded-tree").close();
  if ($("#mobile-inspector").open) $("#mobile-inspector").close();
  moveComposer(false);
  $("#workspace").hidden = true;
  $("#home").hidden = false;
  bloomHeroTree();
  if (clear) $("#topic").value = "";
  setMessage("#research-error", null);
  if (drawerOpen) setDrawer(false);
  renderHistory();
  $("#main").scrollTop = 0;
  if (focus) $("#topic").focus({ preventScroll: true });
}

function renderAccount() {
  const user = state.user;
  $("#account").hidden = !user;
  $("#sign-in").hidden = !!user;
  if (user) {
    $("#account-name").textContent = user.display_name;
    $("#avatar").textContent = Array.from(user.display_name)[0].toLocaleUpperCase();
    const summary = $("#account summary");
    summary.title = user.display_name;
    summary.setAttribute("aria-label", user.display_name);
  }
}

function badge(text, tone = "") {
  return el("span", `badge ${tone}`, text);
}

function renderHistory() {
  renderRunNavigation();
  const root = $("#saved-history");
  root.replaceChildren();
  if (!state.history.length) {
    root.append(el("p", "empty-history", label("emptyHistory")));
    return;
  }
  const today = new Date();
  const yesterday = new Date(today);
  yesterday.setDate(today.getDate() - 1);
  const day = (date) => date.toDateString();
  const dateFormat = new Intl.DateTimeFormat(state.language, { dateStyle: "medium" });
  let previousDay;
  for (const run of state.history) {
    const date = new Date(run.created_at);
    if (day(date) !== previousDay) {
      const group = day(date) === day(today) ? label("today") :
        day(date) === day(yesterday) ? label("yesterday") : dateFormat.format(date);
      root.append(el("h3", "history-group", group));
      previousDay = day(date);
    }
    const row = el("div", "history-item");
    const isCurrent = state.viewedRun?.report.run_id === run.run_id;
    row.classList.toggle("active", isCurrent);
    const open = el("button", "history-open");
    open.type = "button";
    open.title = run.topic;
    open.setAttribute("aria-label", run.topic);
    if (isCurrent) open.setAttribute("aria-current", "true");
    const documentIcon = el("span", "history-icon");
    documentIcon.dataset.icon = "document";
    documentIcon.setAttribute("aria-hidden", "true");
    documentIcon.append(icon("document"));
    open.append(documentIcon, el("span", "history-title", run.topic));
    const remove = el("button", "icon-button history-delete");
    remove.type = "button";
    remove.append(icon("trash"));
    remove.title = label("deleteRun");
    remove.setAttribute("aria-label", `${remove.title} · ${run.topic}`);
    open.addEventListener("click", () => openRun(run.run_id));
    remove.addEventListener("click", () => confirmDelete(run));
    row.append(open, remove);
    root.append(row);
  }
}

function renderRunNavigation() {
  const run = state.activeRun;
  const row = $("#running-job");
  const open = $("#open-running-job");
  row.hidden = !run;
  row.classList.toggle("active", state.viewingActive);
  if (state.viewingActive) open.setAttribute("aria-current", "true");
  else open.removeAttribute("aria-current");
  $("#background-run").hidden = !run || state.viewingActive;
  $("#stop-run").hidden = !state.viewingActive;
  if (!run) return;
  $("#running-topic").textContent = run.topic;
  $("#running-topic").lang = run.language;
  open.title = run.topic;
  open.setAttribute("aria-label", run.topic);
  const banner = label("backgroundRun", { topic: run.topic });
  if ($("#background-run-text").textContent !== banner) $("#background-run-text").textContent = banner;
  $("#stop-run").disabled = $("#stop-running-job").disabled = run.controller.signal.aborted;
}

async function refreshHistory() {
  const owner = state.ownerVersion;
  const version = ++historyVersion;
  const history = await api("/api/runs");
  if (owner !== state.ownerVersion || version !== historyVersion) return;
  state.history = history;
  renderHistory();
}

async function openRun(runId, showcase = false) {
  const version = ++navigationVersion;
  const owner = state.ownerVersion;
  if (replayController) finishShowcaseReplay(replayController);
  try {
    let report;
    if (showcase) {
      const { run_id } = await api(`/api/showcases/${runId}/history`, { method: "POST" });
      if (owner !== state.ownerVersion) return;
      refreshHistory().catch((error) => {
        if (owner === state.ownerVersion) toast(error.message, "error");
      });
      report = { ...await (state.showcaseRuns.get(runId) ?? loadShowcase(runId)), run_id };
    } else {
      report = await api(`/api/runs/${runId}`);
    }
    if (version !== navigationVersion) return;
    if (showcase) playShowcase(report);
    else showSavedReport(report);
    $("#main").focus({ preventScroll: true });
  } catch (error) {
    if (version === navigationVersion) toast(error.message, "error");
  }
}

function showSavedReport(report) {
  const run = runState(report);
  for (const event of report.trace_events ?? []) collectEvent(run, event);
  showWorkspace(run);
}

function showActiveRun() {
  if (!state.activeRun) return;
  navigationVersion++;
  stopShowcaseReplay();
  if (!state.viewingActive) {
    showWorkspace(state.activeRun);
  } else {
    if (state.tab !== "survey") {
      selectTab("survey");
      if ($("#survey-section").hidden) $("#workspace-scroll").scrollTop = $("#workspace-scroll").scrollHeight;
    }
    if (drawerOpen) setDrawer(false);
  }
  if (messages.get("#toast")?.code === "alreadyRunning") setMessage("#toast", null);
  $("#main").focus({ preventScroll: true });
}

function confirmDelete(run) {
  const dialog = $("#delete-dialog");
  $("#delete-topic").textContent = run.topic;
  dialog.returnValue = "";
  dialog.addEventListener("close", () => {
    if (dialog.returnValue === "delete") deleteRun(run.run_id);
  }, { once: true });
  dialog.showModal();
}

async function deleteRun(runId) {
  const version = state.ownerVersion;
  try {
    await api(`/api/runs/${runId}`, { method: "DELETE" });
    if (version !== state.ownerVersion) return;
    if (state.viewedRun?.report.run_id === runId) showHome({ clear: true });
    await refreshHistory();
    toast("deleted");
  } catch (error) {
    toast(error.message, "error");
  }
}

function loadShowcase(id) {
  const pending = api(`/api/showcases/${id}`).catch((error) => {
    state.showcaseRuns.delete(id);
    throw error;
  });
  state.showcaseRuns.set(id, pending);
  return pending;
}

function renderShowcases() {
  const grid = $("#showcase-list");
  grid.replaceChildren();
  for (const run of state.showcases.filter((run) => run.language === state.language)) {
    const button = el("button", "preset");
    button.type = "button";
    button.dataset.showcase = run.showcase_id;
    const copy = el("span", "preset-copy");
    const meta = el("span", "preset-meta");
    meta.append(
      badge(label("showcaseNodes", { count: number(run.node_count) })),
      badge(label("showcaseCitations", { count: number(run.citation_count) })),
      badge(label("showcasePapers", { count: number(run.paper_count) })),
    );
    if (run.has_ablation) meta.append(badge(label("ablation"), "green"));
    copy.append(el("strong", null, run.topic), meta);
    const arrow = el("span", "preset-arrow");
    arrow.dataset.icon = "arrow";
    arrow.append(icon("arrow"));
    button.append(copy, arrow);
    button.addEventListener("click", () => openRun(run.showcase_id, true));
    grid.append(button);
  }
}

async function refreshCorpus() {
  try {
    state.corpus = await api("/api/corpus");
    state.corpusFailed = false;
  } catch {
    state.corpusFailed = true;
  }
  renderCorpus();
}

function renderCorpus() {
  const root = $("#corpus-status");
  root.replaceChildren();
  if (!state.corpus) {
    root.append(el("p", "muted", label(state.corpusFailed ? "corpusUnavailable" : "corpusLoading")));
    return;
  }
  const counts = state.corpus.local_corpus;
  const local = el("div", "corpus-row");
  local.append(el("b", "corpus-label", label("localIndex")), el("span", "mono",
    label("localCounts", { papers: number(counts.papers), chunks: number(counts.chunks) })));
  root.append(local);
  const online = el("div", "corpus-online");
  for (const source of state.corpus.online_sources) {
    const row = el("div", "corpus-row");
    row.append(el("span", null, label(source.id)),
      badge(label(source.enabled ? "sourceEnabled" : "sourceDisabled"), source.enabled ? "green" : ""));
    row.title = source.name;
    online.append(row);
  }
  root.append(online);
}

async function readProgress(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      let end;
      while ((end = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + 1);
        if (line.trim()) onEvent(JSON.parse(line));
      }
    }
    if (buffer.trim()) onEvent(JSON.parse(buffer));
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

function runState(report, controller = null) {
  const { topic, language, mode, compare, run_id: id } = report;
  return {
    id: id ?? Symbol("research"), topic, language, mode, compare, controller, report,
    startedAt: Date.parse(report.trace_events?.[0]?.ts) || (controller ? Date.now() : 0),
    finishedAt: controller ? null : Date.parse(report.finished_at ?? report.created_at),
    stage: null, graph: report.het.tree, steps: new Map(), nodeTimes: new Map(),
    groupedChildren: new Map(), timelineOpen: Boolean(controller),
    papers: paperIndex(report.retrieved_papers), failed: false, errorCode: null,
    replaying: false, streaming: false, streamingMarkdown: "", surveyFrame: null,
  };
}

const replayEventWeights = {
  node_created: 175, node_split: 215, tool_started: 55, tool_finished: 145,
  node_confirmed: 95, node_aborted: 95, aggregate_started: 180, aggregate_finished: 180,
  tree_reflected: 140, report_verified: 140,
};

function stopShowcaseReplay() {
  if (!replayController) return;
  const { run, frame } = replayController;
  replayController = null;
  cancelAnimationFrame(frame);
  stopStreamingSurvey(run);
  clearFlyLine();
}

function finishShowcaseReplay(replay) {
  if (replayController !== replay) return;
  const { run, report, events, nextEvent } = replay;
  const restoreFocus = document.activeElement === $("#skip-replay");
  stopShowcaseReplay();
  run.replaying = false;
  run.finishedAt = Date.parse(report.finished_at ?? report.created_at);
  run.report = report;
  run.graph = report.het.tree;
  run.papers = paperIndex(report.retrieved_papers);
  for (let index = nextEvent; index < events.length; index++) collectEvent(run, events[index]);
  run.timelineOpen = false;
  $("#timeline-drawer").open = false;
  renderWorkspace();
  if (state.tab === "survey") $("#workspace-scroll").scrollTop = 0;
  if (restoreFocus) $("#replay-showcase").focus({ preventScroll: true });
}

function playShowcase(report) {
  stopShowcaseReplay();
  const events = report.trace_events ?? [];
  if (!events.length || reducedMotion.matches) {
    showSavedReport(report);
    return;
  }
  const run = runState({
    ...report,
    het: {
      tree: { root_id: report.het.tree.root_id || "N0", topic: report.topic, nodes: {} },
      citations: [], metrics: {}, reconciled_tables: { tables: [], conflicts: [] }, markdown: "",
    },
    retrieved_papers: [], trace_events: [],
  });
  run.replaying = true;
  run.timelineOpen = true;
  run.startedAt = Date.parse(events[0].ts) || 0;
  run.replayTime = run.startedAt;
  run.finishedAt = null;
  const replay = { run, report, events, nextEvent: 0, frame: null };
  replayController = replay;
  showWorkspace(run);

  // Keep the writer step active while typing, then use the recorded result to close it.
  const trace = events.at(-1).type === "writer_finished" ? events.slice(0, -1) : events;
  const weights = trace.map((event) => replayEventWeights[event.type] ?? 100);
  const scale = 6300 / weights.reduce((sum, weight) => sum + weight, 0);
  const draft = Array.from(report.het.markdown ?? "");
  const chunkSize = Math.max(1, Math.ceil(draft.length / 110));
  let traceStart;
  let nextAt = 0;
  let writingStart;
  let typed = 0;

  function advance(now) {
    if (replayController !== replay || state.viewedRun !== run) return;
    traceStart ??= now;
    if (now - traceStart >= nextAt) {
      if (replay.nextEvent < trace.length) {
        const event = trace[replay.nextEvent];
        run.replayTime = Date.parse(event.ts) || run.replayTime;
        applyTraceEvent(run, event);
        renderLiveEvent(event);
        nextAt += weights[replay.nextEvent] * scale;
        replay.nextEvent++;
      } else if (draft.length) {
        if (writingStart === undefined) {
          writingStart = now;
          run.streaming = true;
          renderStreamingSurvey();
        }
        const end = Math.min(draft.length, Math.floor((now - writingStart) / 30) * chunkSize);
        if (end > typed) {
          run.streamingMarkdown += draft.slice(typed, end).join("");
          typed = end;
          renderStreamingSurvey();
        } else if (typed === draft.length) {
          finishShowcaseReplay(replay);
          return;
        }
      } else {
        finishShowcaseReplay(replay);
        return;
      }
    }
    replay.frame = requestAnimationFrame(advance);
  }
  replay.frame = requestAnimationFrame(advance);
}

async function research(event, showcase = null) {
  event?.preventDefault();
  if ($("#run-button").disabled) return;
  if (state.activeRun) {
    toast("alreadyRunning", "notice");
    return;
  }
  const topic = showcase?.topic ?? $("#topic").value.trim();
  const errorSelector = state.view === "workspace" ? "#workspace-error" : "#research-error";
  if (!topic) {
    setMessage(errorSelector, "topicRequired", "error");
    return;
  }
  const data = {
    topic, language: showcase?.language ?? state.language, compare: $("#compare").checked,
    profile_id: state.profiles.find((profile) => profile.is_active)?.profile_id,
  };
  const config = state.profiles.find((profile) => profile.profile_id === data.profile_id) ?? state.settings;
  if (config && !config.has_api_key) {
    $("#topic").value = topic;
    openSettings(true);
    return;
  }
  const run = runState({
    topic, language: data.language, mode: "api", compare: data.compare,
    het: { tree: { root_id: "N0", topic, nodes: {} }, citations: [], metrics: {} },
  }, new AbortController());
  stopShowcaseReplay();
  state.activeRun = run;
  navigationVersion++;
  $("#topic").value = "";
  setMessage(errorSelector, null);
  showWorkspace(run);
  let result;
  try {
    const idempotencyKey = globalThis.crypto?.randomUUID?.()
      ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const response = await api("/api/research", {
      headers: { "Idempotency-Key": idempotencyKey },
      method: "POST", data, signal: run.controller.signal, stream: true,
    });
    await readProgress(response, (event) => {
      if (state.activeRun !== run || run.controller.signal.aborted) return;
      if (event.error_code) throw new Error(event.error_code);
      if (event.type === "writer_chunk") {
        run.streamingMarkdown += event.delta;
        if (state.viewingActive && run.surveyFrame === null) {
          run.surveyFrame = requestAnimationFrame(() => {
            run.surveyFrame = null;
            if (state.activeRun === run && state.viewingActive && run.streaming &&
                !run.controller.signal.aborted) {
              renderStreamingSurvey();
            }
          });
        }
        return;
      }
      if (event.type) {
        applyTraceEvent(run, event);
        if (state.viewingActive) renderLiveEvent(event);
        if (event.type === "writer_started") {
          run.streamingMarkdown = "";
          run.streaming = true;
          if (state.viewingActive) renderStreamingSurvey();
        }
      }
      if (event.stage) {
        run.stage = event.stage;
        if (state.viewingActive) renderExecutionStatus();
      }
      if (event.survey) {
        stopStreamingSurvey(run);
        run.report.het = event.survey;
        run.graph = event.survey.tree;
        if (state.viewingActive) renderReportData();
      }
      if (event.result) result = event.result;
    });
    if (!result) throw new Error("RESEARCH_FAILED");
  } catch (error) {
    if (!result) {
      run.failed = true;
      run.errorCode = run.controller.signal.aborted ? "runStopped" : error.message;
    }
  }
  if (state.activeRun !== run) return;
  stopStreamingSurvey(run);
  const wasViewing = state.viewingActive;
  state.activeRun = null;
  state.viewingActive = false;
  run.finishedAt = Date.now();

  if (result) {
    run.id = result.run_id;
    run.report = result;
    run.graph = result.het.tree;
    run.papers = paperIndex(result.retrieved_papers);
    run.timelineOpen = false;
    if (wasViewing) $("#timeline-drawer").open = false;
    if (!wasViewing) toast("researchCompleted", "success");
    refreshHistory().catch((error) => toast(error.message, "error"));
    refreshCorpus();
  } else if (wasViewing && run.errorCode !== "runStopped") {
    $("#topic").value ||= topic;
    if (run.errorCode === "API_KEY_REQUIRED") openSettings(true);
  } else if (!wasViewing) {
    toast(run.errorCode, run.errorCode === "runStopped" ? "" : "error");
  }

  renderHistory();
  if (wasViewing) renderWorkspace();
}

function citations() {
  return state.viewedRun.report.het.traceability_links ??
    Object.fromEntries(state.viewedRun.report.het.citations.map((entry) => [entry.index, entry]));
}

function citationButton(index) {
  const button = el("button", "citation-pill", `[${index}]`);
  button.type = "button";
  button.dataset.citation = index;
  button.setAttribute("aria-label", `${label("citationDetail")} [${index}]`);
  button.setAttribute("aria-pressed", String(state.selectedCitation) === String(index));
  return button;
}

const inlinePattern = /\[([0-9]+)\](?:\([^)\n]*\))?|`([^`]+)`|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*]+)\*|\[([^\]\n]+)\]\(([^\s)]+)\)/g;

function inline(parent, text, registry) {
  let offset = 0;
  for (const match of text.matchAll(inlinePattern)) {
    parent.append(text.slice(offset, match.index));
    const [, index, code, strong, underline, emphasis, linkText, target] = match;
    if (index) {
      parent.append(registry[index] ? citationButton(index) : `[${index}]`);
    } else if (code) {
      parent.append(el("code", null, code));
    } else if (target) {
      let url;
      try { url = new URL(target); } catch { /* Keep unsupported links as text. */ }
      if (url && ["https:", "http:"].includes(url.protocol)) {
        const link = el("a", null, linkText);
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        parent.append(link);
      } else {
        parent.append(linkText);
      }
    } else {
      const styled = el(emphasis ? "em" : "strong");
      inline(styled, strong || underline || emphasis, registry);
      parent.append(styled);
    }
    offset = match.index + match[0].length;
  }
  parent.append(text.slice(offset));
}

function cells(row) {
  const text = row.trim().replace(/^\|/, "").replace(/(?<!\\)\|$/, "");
  return text.split(/(?<!\\)\|/).map((cell) => cell.replaceAll("\\|", "|").trim());
}

function table(headers, rows, content = (cell, value) => { cell.textContent = value; }) {
  const wrap = el("div", "table-wrap");
  wrap.tabIndex = 0;
  const element = el("table");
  const header = element.createTHead().insertRow();
  for (const title of headers) {
    const heading = el("th");
    heading.scope = "col";
    content(heading, title);
    header.append(heading);
  }
  const body = element.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (let index = 0; index < headers.length; index++) {
      content(line.insertCell(), row[index] ?? "—");
    }
  }
  wrap.append(element);
  return wrap;
}

function renderMarkdown(markdown, registry) {
  const section = el("div");
  const lines = markdown.split(/\r?\n/).map((line) => line.trim());
  const heading = /^(#{1,6})\s+(.*)$/;
  const listItem = /^([-+*]|\d+[.)])\s+(.*)$/;
  const fence = /^(\x60\x60\x60|~~~)/;
  const divider = /^:?-{1,}:?$/;
  let firstHeading = true;
  let paragraph = [];
  function flush() {
    if (!paragraph.length) return;
    const p = el("p");
    inline(p, paragraph.join(" "), registry);
    section.append(p);
    paragraph = [];
  }
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line) {
      flush();
      continue;
    }
    const title = line.match(heading);
    const bullet = line.match(listItem);
    const code = line.match(fence);
    if (title) {
      flush();
      if (title[1].length !== 1 || !firstHeading) {
        const element = el(`h${Math.max(2, title[1].length)}`);
        inline(element, title[2], registry);
        section.append(element);
      }
      firstHeading = false;
    } else if (line.includes("|") && lines[i + 1]?.includes("|") &&
        cells(lines[i + 1]).every((cell) => divider.test(cell))) {
      flush();
      const rows = [];
      const headers = cells(line);
      i += 2;
      while (lines[i]?.includes("|") && !lines[i].match(heading)) rows.push(cells(lines[i++]));
      i--;
      section.append(table(headers, rows, (cell, value) => inline(cell, value, registry)));
    } else if (bullet) {
      flush();
      const ordered = /^\d/.test(bullet[1]);
      const list = el(ordered ? "ol" : "ul");
      let item = bullet;
      while (item && /^\d/.test(item[1]) === ordered) {
        const entry = el("li");
        inline(entry, item[2], registry);
        list.append(entry);
        item = lines[++i]?.match(listItem);
      }
      i--;
      section.append(list);
    } else if (code) {
      flush();
      const block = [];
      while (++i < lines.length && !lines[i].startsWith(code[1])) block.push(lines[i]);
      const pre = el("pre");
      pre.append(el("code", null, block.join("\n")));
      section.append(pre);
    } else if (line.startsWith("> ")) {
      flush();
      const quote = el("blockquote");
      inline(quote, line.slice(2), registry);
      section.append(quote);
    } else if (/^([-*_])\1{2,}$/.test(line)) {
      flush();
      section.append(el("hr"));
    } else {
      paragraph.push(line);
    }
  }
  flush();
  return section;
}

function mappedMetric(value) {
  if (value == null) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return metricLabel(state.language, value);
}

function citationChunks(entry, nodes) {
  if (entry.supporting_chunks?.length) return entry.supporting_chunks;
  const item = nodes[entry.node_id]?.evidence_e?.find((value) => value.evidence_id === entry.evidence_id);
  return [{ ...entry, metric_table: item?.metric_table }];
}

function renderBenchmarkTables(report, registry, run) {
  const section = el("details", "reconciled-details");
  const { tables = [], conflicts = [] } = report.reconciled_tables ?? {};
  const rows = tables.reduce((total, group) => total + group.rows.length, 0);
  section.open = tables.length > 0 && (run.reconciledOpen ?? true);
  if (tables.length) {
    section.addEventListener("toggle", () => { run.reconciledOpen = section.open; });
  }
  section.append(el("summary", null, label("reconciled", { tables: number(tables.length), rows: number(rows) })),
    el("p", "reconciled-caption", label("reconciledCaption")));
  if (!tables.length) section.append(el("p", null, label("noTables")));
  const evidence = Object.values(registry).flatMap((entry) =>
    citationChunks(entry, report.tree.nodes).map((chunk) => ({ entry, metrics: chunk.metric_table })));
  for (const group of tables) {
    section.append(el("h3", null, group.benchmark));
    const fixed = ["paper_id", "method"];
    const fields = new Set(group.rows.flatMap(Object.keys)
      .filter((key) => key !== "benchmark" && !fixed.includes(key)));
    const common = ["split", "metric", "score", "unit", "provenance"].filter((key) => fields.delete(key));
    const keys = [...fixed, ...common, ...fields];
    const headers = keys.map((key) => benchmarkColumn(state.language, key));
    headers.push(label("citationSources"));
    const values = group.rows.map((row) => {
      const linked = evidence.filter(({ entry, metrics }) => {
        if (entry.paper_id !== row.paper_id || typeof metrics?.method !== "string" ||
            metrics.method.trim() !== row.method ||
            typeof metrics.benchmark !== "string") return false;
        const raw = metrics.benchmark;
        const original = raw.trim().replace(/\s+/g, " ");
        const name = raw.replace(/\s*\([^)]*\)/g, "").split(/[,;]/, 1)[0]
          .trim().replace(/\s+/g, " ") || original;
        const split = Object.hasOwn(metrics, "split") ? metrics.split : name !== original ? raw : null;
        return name.toLowerCase() === group.benchmark
          ? JSON.stringify(split ?? null) === JSON.stringify(row.split ?? null)
          : original.toLowerCase() === group.benchmark;
      });
      return [...keys.map((key) => mappedMetric(row[key])), [...new Set(linked.map(({ entry }) => entry.index))]];
    });
    section.append(table(headers, values, (cell, value) => {
      if (Array.isArray(value)) {
        if (!value.length) cell.textContent = "—";
        else cell.append(...value.map(citationButton));
      } else {
        cell.textContent = value;
      }
    }));
  }
  if (conflicts.length) {
    const details = el("details", "conflicts");
    const list = el("ul");
    for (const conflict of conflicts) {
      const changes = Object.entries(conflict.differences).map(([metric, values]) =>
        `${mappedMetric(metric)} · ${values.map(mappedMetric).join(" / ")}`);
      list.append(el("li", null,
        [conflict.benchmark, conflict.paper_id, conflict.method,
          ...(conflict.split == null ? [] : [mappedMetric(conflict.split)]), ...changes].join(" · ")));
    }
    details.append(el("summary", null, `${label("conflicts")} (${number(conflicts.length)})`), list);
    section.append(details);
  }
  return section;
}

function metricChips(metrics) {
  const chips = el("div", "metric-chips");
  for (const [key, value] of Object.entries(metrics ?? {})) {
    chips.append(badge(`${mappedMetric(key)} · ${mappedMetric(value)}`));
  }
  return chips;
}

function detailMetadata(rows) {
  const dl = el("dl", "detail-meta");
  for (const [name, value] of rows) {
    const dd = el("dd");
    dd.append(value);
    dl.append(el("dt", null, name), dd);
  }
  return dl;
}

function sourceQuote(text, highlighted = false) {
  const quote = el("blockquote", "source-quote");
  quote.setAttribute("aria-label", label("sourceQuote"));
  quote.append(highlighted ? el("mark", null, text) : document.createTextNode(text));
  return quote;
}

function paperLink(paperId, url) {
  const arxiv = /^(?:\d{4}\.\d{4,5}|[a-z.-]+\/\d{7})(?:v\d+)?$/i;
  const id = paperId.replace(/^arxiv:/i, "");
  const target = arxiv.test(id) ? `https://arxiv.org/abs/${id}` : url;
  try {
    const parsed = new URL(target);
    if (!["http:", "https:"].includes(parsed.protocol)) return el("code", null, paperId);
    const link = el("a", "paper-link", paperId);
    link.href = parsed.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.append(icon("external"));
    return link;
  } catch {
    return el("code", null, paperId);
  }
}

function pathTo(id) {
  const nodes = state.viewedRun?.graph.nodes ?? {};
  const path = [];
  for (let node = nodes[id]; node; node = nodes[node.parent_id]) path.unshift(node.node_id);
  return path;
}

function nodeChip(id) {
  const button = el("button", "path-node", id);
  button.type = "button";
  button.setAttribute("aria-label", `${label("nodeDetail")} ${id}`);
  button.addEventListener("click", () => {
    selectNode(id, button);
    openInspector();
  });
  return button;
}

function renderInspector() {
  const report = state.viewedRun.report.het;
  const registry = citations();
  const entry = registry[state.selectedCitation];
  const panel = $("#citation-detail");
  const nodePanel = $("#node-detail");
  panel.hidden = !entry;
  nodePanel.hidden = !!entry;
  if (entry) {
    const heading = el("h2");
    heading.append(...iconText("book", label("citationDetail")), badge(`[${entry.index}]`, "indigo"));
    const path = el("div", "path-crumb");
    for (const [index, id] of entry.node_path.entries()) {
      if (index) path.append("→");
      path.append(nodeChip(id));
    }
    const paper = [label("paperId"), paperLink(entry.paper_id, state.viewedRun.papers.get(entry.paper_id)?.url)];
    panel.replaceChildren(
      heading, path,
      el("p", "node-topic", entry.paper_title || entry.paper_id),
    );
    const chunks = citationChunks(entry, report.tree.nodes);
    if (entry.supporting_chunks?.length) {
      panel.append(detailMetadata([paper]));
      for (const chunk of chunks) {
        const excerpt = el("div", "citation-excerpt");
        excerpt.append(
          nodeChip(chunk.node_id),
          detailMetadata([[label("chunkId"), el("code", null, chunk.source_chunk_id)]]),
          metricChips(chunk.metric_table),
          sourceQuote(chunk.source_quote, true),
        );
        panel.append(excerpt);
      }
    } else {
      panel.append(
        detailMetadata([paper, [label("chunkId"), el("code", null, entry.source_chunk_id)]]),
        metricChips(chunks[0].metric_table),
        sourceQuote(entry.source_quote, true),
      );
    }
  } else {
    const node = report.tree.nodes[state.selectedNode];
    const title = el("h2");
    title.append(...iconText("tree", label("nodeDetail")));
    nodePanel.replaceChildren(title);
    if (node) {
      title.append(badge(node.node_id, "indigo"));
      const tone = node.status === "leaf_confirmed" ? "green" : node.status === "split" ? "indigo" : "";
      nodePanel.append(
        el("p", "node-topic", node.sub_topic),
        detailMetadata([
          [label("status"), badge(label(node.status), tone)],
          [label("tokenUsage"), number(node.token_usage)],
          [label("toolCalls"), number(node.tool_calls_count)],
        ]),
        el("p", "node-summary", node.summary_h || label("noSummary")),
      );
      for (const item of node.evidence_e ?? []) {
        const detail = el("details", "node-evidence");
        const summary = el("summary", null, item.paper_title || item.paper_id);
        const markers = Object.values(registry).filter((entry) => entry.evidence_id === item.evidence_id ||
          entry.supporting_chunks?.some((chunk) => chunk.evidence_id === item.evidence_id));
        detail.append(summary, el("p", null, item.claim),
          ...markers.map(({ index }) => citationButton(index)), metricChips(item.metric_table),
          sourceQuote(item.source_quote));
        nodePanel.append(detail);
      }
    } else {
      nodePanel.append(el("p", null, label("waitingEvents")));
    }
  }
  highlightPath();
  for (const button of $$(".citation-pill")) {
    button.setAttribute("aria-pressed", String(state.selectedCitation) === button.dataset.citation);
  }
}

function openInspector() {
  if (treeIsInline()) return;
  const drawer = $("#mobile-inspector");
  const title = $("#mobile-inspector-title");
  title.dataset.i18n = state.selectedCitation ? "citationDetail" : "evidenceTree";
  title.textContent = label(title.dataset.i18n);
  if (!drawer.open) {
    drawer.append($("#inspector"));
    drawer.showModal();
  }
}

function selectNode(id, origin) {
  state.selectedNode = id;
  state.selectedCitation = null;
  setFlyOrigin(origin, id);
  treeView.reveal(id);
  renderInspector();
  $("#inspector-detail").scrollTop = 0;
}

function selectCitation(index, origin) {
  const entry = citations()[index];
  if (!entry) return;
  state.selectedCitation = entry.index;
  state.selectedNode = entry.node_id;
  setFlyOrigin(origin, entry.node_id);
  openInspector();
  treeView.reveal(entry.node_id);
  renderInspector();
  $("#inspector-detail").scrollTop = 0;
}

function averageTokens(value) {
  return value == null ? "—" : value.toLocaleString(state.language, { maximumFractionDigits: 1 });
}

function chart(flat, het) {
  const svg = svgElement("svg", {
    viewBox: "0 0 422 114", role: "img",
    "aria-label": `${label("tokensPerCall")} · Flat ${averageTokens(flat)} · HET ${averageTokens(het)}`,
  });
  const maximum = Math.max(flat, het, 1);
  for (const [index, [name, count, color]] of [["Flat", flat, "#8998b6"], ["HET", het, "#6453e9"]].entries()) {
    const y = 22 + index * 48;
    svg.append(
      svgElement("text", { x: 2, y: y + 15, "font-size": 14 }, name),
      svgElement("rect", { x: 45, y, width: 284, height: 20, rx: 5, fill: "#edf0f7" }),
      svgElement("rect", { x: 45, y, width: 284 * count / maximum, height: 20, rx: 5, fill: color }),
      svgElement("text", { x: 340, y: y + 15, "font-size": 14 }, averageTokens(count)),
    );
  }
  return svg;
}

function tokensPerCall(metrics) {
  if (metrics?.total_tokens == null || metrics.total_tool_calls == null) return null;
  return metrics.total_tokens / Math.max(1, metrics.total_tool_calls);
}

function renderAblation() {
  const run = state.viewedRun.report;
  const het = run.ablation_het_metrics ?? run.het.metrics;
  const flat = run.flat?.metrics;
  const panel = $("#panel-ablation");
  if (!run.het.markdown || (!flat && run.compare && state.viewingActive)) {
    panel.replaceChildren(el("p", "empty-state", label(run.compare ? "pendingBaseline" : "noBaseline")));
    return;
  }
  const hetPerCall = tokensPerCall(het);
  const flatPerCall = tokensPerCall(flat);
  const perCallReduction = flatPerCall > 0 && hetPerCall != null
    ? 100 * (flatPerCall - hetPerCall) / flatPerCall : null;
  const totalTokenDelta = flat?.total_tokens > 0 && het.total_tokens != null
    ? 100 * (het.total_tokens - flat.total_tokens) / flat.total_tokens : null;
  const signedDelta = totalTokenDelta > 0 ? `+${percent(totalTokenDelta)}` : percent(totalTokenDelta);
  // A curated showcase may compare a separate replay with no recorded paper counts.
  const papers = run.ablation_het_metrics ? null : run.retrieved_papers;
  const hetPapers = het.paper_count ?? papers?.filter((paper) => paper.node_ids?.length).length;
  const flatPapers = flat?.paper_count ?? papers?.filter((paper) => paper.flat).length;
  const values = [
    ["tokensPerCall", averageTokens(hetPerCall), averageTokens(flatPerCall)],
    ["perStepSavings", percent(perCallReduction)],
    ["totalTokens", number(het.total_tokens), number(flat?.total_tokens)],
    ["totalTokenDelta", signedDelta],
    ["retrievalToolCalls", number(het.total_tool_calls), number(flat?.total_tool_calls)],
    ["citationCount", number(het.citation_count), number(flat?.citation_count)],
    ["citationValidity", statusRatio(het, "valid_citation_rate"), statusRatio(flat, "valid_citation_rate")],
    ["coverage", statusRatio(het, "citation_coverage"), statusRatio(flat, "citation_coverage")],
  ];
  const grid = el("div", "kpi-grid");
  for (const [index, [title, hetValue, flatValue]] of values.entries()) {
    const card = el("div", index < 2 ? "kpi-card kpi-card-primary" : "kpi-card");
    const caption = title === "retrievalToolCalls" ? "retrievalDepth" : title;
    card.append(el("span", null, label(caption)), el("strong", null, hetValue));
    if (title === "retrievalToolCalls") card.append(el("span", "kpi-context", label(title)));
    if (flat && flatValue != null) card.append(el("span", "kpi-context", `Flat ${flatValue}`));
    grid.append(card);
  }
  panel.replaceChildren(grid);
  if (!flat) {
    panel.append(el("p", "panel ablation-note", label("noBaseline")));
    return;
  }
  if (het.total_tool_calls > flat.total_tool_calls) {
    panel.append(el("p", "panel ablation-note ablation-depth-note", label("deeperExploration", {
      hetCalls: number(het.total_tool_calls), flatCalls: number(flat.total_tool_calls),
    })));
  }
  const comparison = el("div", "comparison-grid");
  if (hetPerCall != null && flatPerCall != null) {
    const bars = el("section", "panel compare-chart");
    bars.append(el("h2", null, label("tokensPerCall")), chart(flatPerCall, hetPerCall));
    comparison.append(bars);
  }
  const metrics = el("section", "panel metrics-panel");
  const [normalized, perStep, total, delta, calls, citationsRow, validity, coverage] = values;
  const rows = [normalized, perStep, total, delta,
    ["promptTokens", number(het.prompt_tokens), number(flat.prompt_tokens)],
    ["completionTokens", number(het.completion_tokens), number(flat.completion_tokens)],
    calls, ["retrievedPaperCount", number(hetPapers), number(flatPapers)], citationsRow, validity, coverage,
  ].map(([title, hetValue, flatValue = "—"]) => [label(title), hetValue, flatValue]);
  metrics.append(el("h2", null, label("metrics")), table([label("measure"), "HET", "Flat"], rows));
  comparison.append(metrics);
  panel.append(comparison, el("p", "ablation-note",
    label({
      mock_character_estimate: "mockAccounting",
      showcase_replay_character_estimate: "showcaseAccounting",
    }[run.token_accounting] ?? "liveAccounting")));
}

function selectTab(name, focus = false) {
  const changed = state.tab !== name;
  state.tab = name;
  for (const tab of $$("[data-tab]")) {
    const active = tab.dataset.tab === name;
    tab.setAttribute("aria-selected", active);
    tab.tabIndex = active ? 0 : -1;
    $(`#panel-${tab.dataset.tab}`).hidden = !active;
    if (active && focus) tab.focus();
  }
  if (changed) {
    $("#workspace-scroll").scrollTop = 0;
    clearFlyLine();
  }
}

const phases = ["tree_reflected", "aggregate", "writer", "report_verified"];
const stepStyle = {
  node_created: ["plus", "created"],
  tool: ["search", "lookup"],
  node_split: ["tree", "branch"],
  node_confirmed: ["check", "confirmed"],
  node_aborted: ["close", "stopped"],
  tree_reflected: ["layers", "align"],
  aggregate: ["layers", "align"],
  writer: ["book", "write"],
  report_verified: ["check", "confirmed"],
};

function compactNumber(value) {
  if (value < 1000) return String(value);
  return `${(value / 1000).toFixed(1).replace(/\.0$/, "")}k`;
}

function duration(ms) {
  if (ms < 100) return `${ms}ms`;
  if (ms >= 60000) return `${Math.floor(ms / 60000)}m ${Math.floor(ms / 1000) % 60}s`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
}

function eventGroup(event) {
  return event.type.replace(/_(?:started|finished)$/, "");
}

function stepTitle(event) {
  const count = (value) => ({ count: number(value) });
  switch (event.type) {
    case "tool_started": return label(event.tool_name);
    case "tool_finished": return label("hitsLabel", { tool: label(event.tool_name), ...count(event.hits_count) });
    case "node_split": return label("splitStep", count(event.children.length));
    case "node_confirmed": return label("confirmStep", count(event.evidence_count));
    case "node_aborted": return label("abortStep");
    case "tree_reflected":
      return label(event.action === "backtrack" ? "tree_reflected_backtrack" : "tree_reflected_dedup");
    case "report_verified":
      return label(event.action === "max_revisions_reached" ?
        "report_verified_max_revisions" : `report_verified_${event.action}`);
    case "aggregate_finished": return label(event.type, count(event.table_count));
    case "writer_finished": return label(event.type, count(event.citation_count));
    default: return label(event.type);
  }
}

function renderExecutionStatus() {
  const run = state.viewedRun;
  const status = $("#execution-status");
  const busy = state.viewingActive || run.replaying;
  $("#mini-tree").dataset.running = busy;
  status.className = busy ? "execution-active" : run.failed ? "execution-failed" : "";
  const text = label(run.replaying ? "replayingShowcase" :
    state.viewingActive ? (run.stage ? `stage_${run.stage}` : "researching") :
      run.errorCode === "runStopped" ? "runStopped" : run.failed ? "failed" : "complete");
  if (status.textContent !== text) status.textContent = text;
  const elapsed = run.startedAt && run.finishedAt
    ? duration(Math.max(0, run.finishedAt - run.startedAt)) : "—";
  const tools = run.report.het.metrics.total_tool_calls ??
    [...run.steps.values()].filter((event) => event.type === "tool_finished").length;
  $("#timeline-summary").textContent = busy || run.failed ? label("execution") : label("timelineComplete", {
    nodes: number(Object.keys(run.graph.nodes).length), tools: number(tools),
    papers: number(run.papers.size), duration: elapsed,
  });
  let empty = $("#timeline-empty");
  if (!run.steps.size) {
    if (!empty) {
      empty = el("p", "empty-state");
      empty.id = "timeline-empty";
      $("#timeline").append(empty);
    }
    empty.textContent = label(busy ? "waitingEvents" : "noTrace");
  } else {
    empty?.remove();
  }
}

function stepDetails(event) {
  const body = el("div", "step-body");
  for (const issue of event.issues ?? []) body.append(el("p", null, issue));
  if (event.suggested_queries?.length) {
    body.append(el("strong", null, label("query")), el("p", null, event.suggested_queries.join(" · ")));
  }
  if (event.tool_args) {
    const query = el("div", "step-query");
    query.append(el("strong", null, label("query")), el("pre", "mono", JSON.stringify(event.tool_args, null, 2)));
    body.append(query);
  }
  if (event.reasoning) {
    const rationale = el("div", "step-rationale");
    rationale.append(el("strong", null, label("reasoning")), el("p", null, event.reasoning));
    body.append(rationale);
  }
  if (event.error) body.append(el("p", "tool-error", label("retrievalError", { error: event.error })));
  if (event.summary_h) body.append(el("p", null, event.summary_h));
  if (event.conflict_count) body.append(badge(label("conflictsCount", { count: number(event.conflict_count) }), "amber"));
  if (event.children?.length) {
    const branches = el("ul", "child-branches");
    for (const child of event.children) {
      const li = el("li");
      li.append(nodeChip(child.node_id), el("span", null, child.sub_topic));
      branches.append(li);
    }
    body.append(branches);
  }
  for (const paper of event.papers ?? []) {
    const hit = el("div", "step-hit");
    hit.append(el("strong", null, paper.title || paper.paper_id), paperLink(paper.paper_id, paper.url));
    if (paper.snippet) hit.append(el("p", null, paper.snippet));
    body.append(hit);
  }
  return body;
}

function renderStep(event) {
  const group = eventGroup(event);
  const [glyph, color] = stepStyle[group];
  const rowId = `step-${event.step_id}`;
  let row = document.getElementById(rowId);
  if (!row) {
    row = el("details", "step");
    row.id = rowId;
    row.addEventListener("pointerenter", () => {
      state.hover = { origin: row, nodeId: event.node_id, color: row.style.getPropertyValue("--step-fly-color") };
      if (treeIsInline()) treeView.reveal(event.node_id);
      highlightPath();
      requestFlyFrame(true);
    });
    row.addEventListener("pointerleave", () => {
      state.hover = null;
      highlightPath();
      requestFlyFrame(true);
    });
    row.addEventListener("toggle", () => requestFlyFrame(true));
    $("#timeline").append(row);
  }
  const summary = row.querySelector("summary") ?? el("summary", "step-summary");
  const focused = document.activeElement === summary;
  const symbol = el("span", `step-icon ${color}`);
  symbol.append(icon(glyph));
  const copy = el("span", "step-copy");
  copy.append(el("strong", null, stepTitle(event)));
  const query = event.reopened?.join(" · ") || event.children?.map((child) => child.node_id).join(" · ") ||
    [event.tool_args?.paper_id, event.tool_args?.query].filter(Boolean).join(" · ");
  if (query) copy.append(el("span", "step-preview", query));
  const running = event.type.endsWith("_started") && (state.viewingActive || state.viewedRun.replaying);
  const metrics = running ? el("span", "step-running", label("exploring")) :
    el("span", "step-metrics", event.duration_ms == null ? "" :
      `↑${compactNumber(event.prompt_tokens)} ↓${compactNumber(event.completion_tokens)} · ${duration(event.duration_ms)}`);
  if (running) {
    const timer = el("span", "mono");
    timer.dataset.started = Date.parse(event.ts);
    metrics.append(" · ", timer);
  }
  const arrow = el("span", "step-chevron");
  arrow.append(icon("chevron"));
  summary.replaceChildren(arrow, symbol, badge(event.node_id, "node-chip"), copy, metrics);
  row.style.setProperty("--step-fly-color", flyColors[event.type] ?? flyColors.citation);
  summary.onclick = () => selectNode(event.node_id, row);
  row.classList.toggle("step-active", running);
  const body = stepDetails(event);
  if (!body.hasChildNodes()) body.append(el("p", "muted", stepTitle(event)));
  if (!summary.isConnected) row.append(summary);
  if (row.lastElementChild !== summary) row.lastElementChild.replaceWith(body);
  else row.append(body);
  if (focused) summary.focus({ preventScroll: true });
  return row;
}

function findStep(id) {
  return [...state.viewedRun.steps.values()].reverse().find((event) =>
    phases.includes(id) ? eventGroup(event) === id : event.node_id === id)
    ?? state.viewedRun.groupedChildren.get(id);
}

function renderBranches() {
  const root = $("#branch-strip");
  const previous = root.scrollLeft;
  const tree = state.viewedRun.report.het.tree;
  const nodes = Object.values(tree.nodes).sort((a, b) =>
    a.node_id.localeCompare(b.node_id, state.language, { numeric: true }));
  const pills = nodes.map((node) => ({
    id: node.node_id, title: node.node_id, status: node.status,
    done: ["split", "leaf_confirmed"].includes(node.status),
    active: node.status === "exploring" && !state.viewedRun.failed && state.viewedRun.finishedAt === null,
    timing: state.viewedRun.nodeTimes.get(node.node_id),
    topic: node.sub_topic,
  }));
  for (const id of phases) {
    const event = findStep(id);
    const review = id === "tree_reflected" || id === "report_verified";
    if (review && !event) continue;
    const done = review || event?.type.endsWith("_finished");
    const active = Boolean(event) && !done && (state.viewingActive || state.viewedRun.replaying);
    pills.push({
      id, title: label(id), status: done ? id : active ? "exploring" : "queued",
      done, active, timing: event ? {
        started: Date.parse(event.ts), duration: done ? event.duration_ms : null,
      } : null,
    });
  }
  root.replaceChildren(...pills.map(({ id, title, topic, status, timing, done, active }) => {
    const button = el("button", `branch-pill ${status}${active ? " active" : ""}`);
    button.type = "button";
    button.dataset.branch = id;
    const statusKey = phases.includes(status) ? "complete" : status;
    button.title = `${topic ?? title} · ${label(statusKey)}`;
    button.setAttribute("aria-pressed", state.selectedNode === id && !state.selectedCitation);
    button.append(el("span", "branch-dot", done ? "✓" : status === "aborted" ? "×" : ""), el("span", null, title));
    if (timing?.duration != null) button.append(el("span", "branch-time", duration(timing.duration)));
    else if (active && timing?.started) {
      const timer = el("span", "branch-time");
      timer.dataset.started = timing.started;
      button.append(timer);
    }
    button.addEventListener("click", () => {
      const step = findStep(id);
      if (step) {
        selectTab("survey");
        $("#timeline-drawer").open = true;
        const row = document.getElementById(`step-${step.step_id}`);
        row.open = true;
        row.scrollIntoView({ block: "nearest" });
        selectNode(tree.nodes[id] ? id : step.node_id, row);
      } else if (tree.nodes[id]) {
        selectNode(id, button);
      }
    });
    button.disabled = !tree.nodes[id] && !findStep(id);
    return button;
  }));
  root.scrollLeft = previous;
  renderClock();
}

function renderClock() {
  const run = state.viewedRun;
  const now = run.replaying ? run.replayTime : (run.finishedAt ?? Date.now());
  const tokens = run.report.het.metrics.total_tokens ?? [...run.steps.values()].reduce(
    (sum, event) => sum + event.prompt_tokens + event.completion_tokens, 0);
  const elapsed = run.startedAt ? duration(Math.max(0, now - run.startedAt)) : "—";
  $("#run-clock").textContent = run.mode === "showcase" ? "" :
    `${compactNumber(tokens)} ${label("tokenUnit")} · ${elapsed}`;
  for (const timer of $$(".branch-time[data-started], .step-running [data-started]")) {
    timer.textContent = duration(Math.max(0, now - Number(timer.dataset.started)));
  }
}

function collectEvent(run, event) {
  const time = Date.parse(event.ts);
  if (Array.isArray(event.reopened) && Number.isFinite(time)) {
    for (const id of event.reopened) run.nodeTimes.set(id, { started: time, duration: null });
  }
  if (event.type === "node_created") {
    if (Number.isFinite(time)) run.nodeTimes.set(event.node_id, { started: time, duration: null });
    if (run.groupedChildren.has(event.node_id)) return;
  } else if (["node_split", "node_confirmed", "node_aborted"].includes(event.type)) {
    const timing = run.nodeTimes.get(event.node_id);
    if (timing) timing.duration = Math.max(0, time - timing.started);
  }
  if (event.type === "node_split") {
    for (const child of event.children) {
      run.groupedChildren.set(child.node_id, event);
      if (Number.isFinite(time)) run.nodeTimes.set(child.node_id, { started: time, duration: null });
    }
  }
  run.steps.set(event.step_id, event);
}

function applyTraceEvent(run, event) {
  collectEvent(run, event);
  const nodes = run.graph.nodes;
  if (event.type === "node_created") {
    nodes[event.node_id] ??= { ...event.node, summary_h: "", evidence_e: [] };
  }
  const node = nodes[event.node_id];
  if (!node) return;
  if (!phases.includes(eventGroup(event))) {
    node.token_usage += event.prompt_tokens + event.completion_tokens;
  }
  switch (event.type) {
    case "tree_reflected":
    case "report_verified":
      if (Array.isArray(event.reopened)) {
        for (const id of event.reopened) {
          if (!nodes[id]) continue;
          nodes[id].status = "exploring";
          nodes[id].evidence_count = 0;
          nodes[id].summary_h = "";
          nodes[id].tool_calls_count = 0;
        }
      }
      break;
    case "tool_finished":
      node.tool_calls_count += 1;
      for (const paper of event.papers) {
        const previous = run.papers.get(paper.paper_id);
        run.papers.set(paper.paper_id, {
          ...paper, ...previous,
          sources: [...new Set([...(previous?.sources ?? []), paper.source])],
          node_ids: [...new Set([...(previous?.node_ids ?? []), event.node_id])],
        });
      }
      break;
    case "node_split":
      node.status = "split";
      node.children_ids = event.children.map((child) => child.node_id);
      for (const child of event.children) {
        nodes[child.node_id] ??= { ...child, summary_h: "", evidence_e: [] };
      }
      break;
    case "node_confirmed":
      node.status = "leaf_confirmed";
      node.summary_h = event.summary_h;
      node.evidence_count = event.evidence_count;
      break;
    case "node_aborted":
      node.status = "aborted";
      node.summary_h = event.summary_h;
      break;
    case "aggregate_finished":
      node.summary_h = event.summary_h;
      for (const [id, tokens] of Object.entries(event.node_usage ?? {})) {
        if (nodes[id]) nodes[id].token_usage = tokens;
      }
      for (const [id, count] of Object.entries(event.node_evidence_counts ?? {})) {
        if (nodes[id]) nodes[id].evidence_count = count;
      }
      break;
  }
}

function renderLiveEvent(event) {
  if (event.type === "node_created" || event.type === "node_split") renderHeaderCounts();
  if (event.type === "node_created" && state.viewedRun.groupedChildren.has(event.node_id)) return;
  const scroll = $("#workspace-scroll");
  const follow = state.tab === "survey" && $("#survey-section").hidden &&
    scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 24;
  const row = renderStep(event);
  renderBranches();
  renderGraph();
  renderExecutionStatus();
  if (!state.selectedCitation) renderInspector();
  if (event.type === "tool_finished") renderLiterature();
  if (follow) scroll.scrollTop = scroll.scrollHeight;

  const color = flyColors[event.type];
  if (!color) return;
  const targets = event.type === "node_split" ? event.children.map((child) => child.node_id) : [event.node_id];
  const origin = event.type === "tool_finished" && event.papers.length ? $("#pool-count") : row;
  for (const nodeId of targets) liveFlights.add({ origin, nodeId, color });
  requestFlyFrame();
}

function renderGraph(resetView = false) {
  const tree = state.viewedRun.graph;
  treeView.setTree(tree, resetView);
  $("#tree-count").textContent = label("treeCount", { count: number(Object.keys(tree.nodes).length) });
  highlightPath();
}

function stopStreamingSurvey(run) {
  run.streaming = false;
  run.streamingMarkdown = "";
  if (run.surveyFrame !== null) cancelAnimationFrame(run.surveyFrame);
  run.surveyFrame = null;
}

function renderStreamingSurvey() {
  const run = state.viewedRun;
  const scroll = $("#workspace-scroll");
  const follow = state.tab === "survey" && scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 24;
  $("#survey-section").hidden = false;
  $("#survey-streaming").hidden = false;
  const narrative = renderMarkdown(run.streamingMarkdown, {});
  narrative.lang = run.language;
  const cursor = el("span", "streaming-cursor");
  cursor.setAttribute("aria-hidden", "true");
  const tail = narrative.lastElementChild;
  (tail?.tagName === "P" ? tail : narrative).append(cursor);
  $("#survey-content").replaceChildren(narrative);
  if (follow) scroll.scrollTop = scroll.scrollHeight;
}

function renderSurvey() {
  const run = state.viewedRun;
  const { het, language } = run.report;
  if (run.streaming) {
    renderStreamingSurvey();
    return;
  }
  $("#survey-streaming").hidden = true;
  $("#survey-section").hidden = !het.markdown;
  if (!het.markdown) {
    $("#survey-content").replaceChildren();
    return;
  }
  const registry = citations();
  const narrative = renderMarkdown(het.markdown, registry);
  narrative.lang = language;
  $("#survey-content").replaceChildren(narrative, renderBenchmarkTables(het, registry, run));
}

function paperIndex(papers) {
  return new Map((papers ?? []).map((paper) => [paper.paper_id, paper]));
}

function renderLiterature() {
  const select = $("#paper-source");
  const selection = select.value;
  select.replaceChildren(...["", "arxiv", "arxiv_fulltext", "local_rag", "semantic_scholar"].map((key) => {
    const option = el("option", null, label(key || "allSources"));
    option.value = key;
    return option;
  }));
  select.value = selection;
  $("#pool-count").textContent = number(state.viewedRun.papers.size);
  renderPaperGrid();
}

function renderPaperGrid() {
  const query = $("#paper-search").value.trim().toLocaleLowerCase();
  const source = $("#paper-source").value;
  const grid = $("#paper-grid");
  const matches = [...state.viewedRun.papers.values()].filter((paper) =>
    (!source || (paper.sources ?? [paper.source]).includes(source)) &&
    [paper.title, paper.paper_id, paper.snippet, paper.year].some(
      (field) => String(field ?? "").toLocaleLowerCase().includes(query)));
  $("#filtered-count").textContent = label("paperCount", { count: number(matches.length) });
  grid.replaceChildren();
  if (!matches.length) {
    const busy = state.viewingActive || state.viewedRun.replaying;
    const key = state.viewedRun.papers.size ? "noMatchingPapers" : busy ? "papersBefore" : "papersUnavailable";
    grid.append(el("p", "empty-state", label(key)));
    return;
  }
  for (const paper of matches) {
    const card = el("article", "paper-card");
    const meta = el("div", "paper-meta");
    for (const source of paper.sources ?? [paper.source]) {
      meta.append(badge(label(source), source === "arxiv" ? "indigo" : source === "local_rag" ? "green" : "amber"));
    }
    if (paper.year) meta.append(el("span", "mono paper-year", paper.year));
    const links = el("div", "paper-nodes");
    links.append(...paper.node_ids.map(nodeChip));
    if (paper.flat) links.append(badge(label("flatSource")));
    card.append(meta, el("h3", null, paper.title || paper.paper_id), paperLink(paper.paper_id, paper.url));
    if (paper.snippet) card.append(el("p", null, paper.snippet));
    if (links.hasChildNodes()) card.append(links);
    grid.append(card);
  }
}

function renderHeaderCounts() {
  const { graph, report } = state.viewedRun;
  const nodeCount = Object.keys(graph?.nodes ?? {}).length;
  const citationCount = (report?.het?.citations ?? []).length;
  const counts = $("#result-counts");
  counts.hidden = nodeCount === 0;
  counts.textContent = nodeCount > 0 ? label("historyCounts", {
    nodes: number(nodeCount), citations: number(citationCount),
  }) : "";
}

function renderReportData(resetTree = false) {
  renderHeaderCounts();
  renderSurvey();
  renderGraph(resetTree);
  renderInspector();
  renderLiterature();
  renderAblation();
}

function renderWorkspace(resetTree = false) {
  const { topic, mode, language, errorCode, replaying } = state.viewedRun;
  $("#result-topic").textContent = topic;
  $("#result-topic").lang = language;
  $("#result-mode").textContent = modeLabel(mode);
  $("#result-mode").className = `badge ${mode === "demo" || mode === "showcase" ? "indigo" : "green"}`;
  $("#skip-replay").hidden = !replaying;
  $("#replay-showcase").hidden = mode !== "showcase" || replaying;
  $("#rerun-showcase").hidden = mode !== "showcase" || replaying;
  setMessage("#workspace-error", errorCode === "runStopped" ? null : errorCode, "error");
  renderBranches();
  renderExecutionStatus();
  for (const event of state.viewedRun.steps.values()) renderStep(event);
  renderReportData(resetTree);
  selectTab(state.tab);
  renderClock();
}

function showWorkspace(run) {
  clearFlyLine();
  if ($("#expanded-tree").open) $("#expanded-tree").close();
  if ($("#mobile-inspector").open) $("#mobile-inspector").close();
  state.view = "workspace";
  state.tab = "survey";
  state.viewedRun = run;
  state.viewingActive = state.activeRun === run;
  state.selectedCitation = null;
  state.selectedNode = run.graph.root_id;
  $("#home").hidden = true;
  $("#workspace").hidden = false;
  moveComposer(true);
  $("#timeline").replaceChildren();
  $("#timeline-drawer").open = run.timelineOpen;
  $("#inspector-detail").scrollTop = 0;
  $("#paper-search").value = "";
  $("#paper-source").value = "";
  if (drawerOpen) setDrawer(false);
  renderHistory();
  renderWorkspace(true);
  $("#workspace-scroll").scrollTop = state.viewingActive && (run.streaming || $("#survey-section").hidden) ?
    $("#workspace-scroll").scrollHeight : 0;
  $("#main").scrollTop = 0;
}

function highlightPath() {
  const id = state.hover?.nodeId ?? state.pinned?.nodeId ?? state.selectedNode;
  treeView?.update(state.selectedNode, pathTo(id));
  for (const button of $$(".branch-pill")) {
    button.setAttribute("aria-pressed", button.dataset.branch === state.selectedNode && !state.selectedCitation);
  }
}

const flyColors = {
  node_created: "#3b82f6",
  tool_started: "#3b82f6",
  tool_finished: "#3b82f6",
  node_split: "#8b5cf6",
  node_confirmed: "#10b981",
  aggregate_finished: "#f59e0b",
  citation: "#4f46e5",
};
const liveFlights = new Set();
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const flightTime = 420;
const liveFlightTime = 1400;
let flyFrame = 0;
let trackUntil = 0;
let interactiveFlight;

function clearFlyLine() {
  if (flyFrame) cancelAnimationFrame(flyFrame);
  flyFrame = 0;
  trackUntil = 0;
  state.hover = null;
  state.pinned = null;
  liveFlights.clear();
  interactiveFlight = null;
  $("#flyline-layer").replaceChildren();
  highlightPath();
}

function setFlyOrigin(origin, nodeId) {
  const alreadyPinned = state.pinned?.origin === origin && state.pinned?.nodeId === nodeId;
  state.pinned = origin && !alreadyPinned ? {
    origin, nodeId, color: origin.style.getPropertyValue("--step-fly-color") || flyColors.citation,
  } : null;
  requestFlyFrame();
}

function requestFlyFrame(track = false) {
  if (track && (state.hover || state.pinned)) trackUntil = performance.now() + 280;
  if (!flyFrame && (liveFlights.size || interactiveFlight || state.hover || state.pinned)) {
    flyFrame = requestAnimationFrame(drawFlyLines);
  }
}

function flyPath({ origin, nodeId }) {
  const anchor = treeView.anchor(nodeId);
  if (!origin.isConnected || !anchor) return null;
  const from = origin.matches(".step") ? origin.querySelector("summary") : origin;
  const source = from.getBoundingClientRect();
  const dest = anchor.getBoundingClientRect();
  const frame = anchor.closest(".tree-viewport").getBoundingClientRect();
  const scroll = from.closest("#workspace-scroll")?.getBoundingClientRect();
  const y1 = source.top + source.height / 2;
  const y2 = dest.top + dest.height / 2;
  const x1 = source.right;
  const x2 = dest.left + Math.min(5, dest.width / 2);
  if (!source.width || !dest.width || x1 < 0 || x1 > innerWidth ||
      y1 < 0 || y1 > innerHeight || y2 < 0 || y2 > innerHeight ||
      (scroll && (y1 < scroll.top || y1 > scroll.bottom || x1 > scroll.right)) ||
      x2 < frame.left || x2 > frame.right || y2 < frame.top || y2 > frame.bottom) return null;
  const bend = Math.max(24, (x2 - x1) * .58);
  return `M${x1} ${y1} C${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}`;
}

function moveFlight(flight, d, now, live) {
  if (!flight.group) {
    const group = svgElement("g", { class: live ? "fly-live" : "fly-interactive" });
    group.style.setProperty("--fly-color", flight.color);
    const halo = svgElement("path", { class: "fly-halo", pathLength: 1 });
    const path = svgElement("path", { class: "fly-path", pathLength: 1 });
    const comet = svgElement("circle", { class: "fly-comet", r: 3.4 });
    group.append(halo, path, comet);
    $("#flyline-layer").append(group);
    Object.assign(flight, { group, halo, path, comet, startedAt: now });
  }
  if (flight.d !== d) {
    flight.halo.setAttribute("d", d);
    flight.path.setAttribute("d", d);
    flight.length = flight.path.getTotalLength();
    flight.d = d;
  }
  if (flight.arrived) return;
  const dashOffset = parseFloat(getComputedStyle(flight.path).strokeDashoffset);
  const progress = reducedMotion.matches || now - flight.startedAt >= flightTime ? 1 : 1 - dashOffset;
  if (progress === 1) {
    flight.arrived = true;
    flight.comet.remove();
    treeView.arrive(flight.nodeId, flight.color);
  } else {
    const { x, y } = flight.path.getPointAtLength(flight.length * progress);
    flight.comet.setAttribute("cx", x);
    flight.comet.setAttribute("cy", y);
  }
}

function drawFlyLines(now) {
  flyFrame = 0;
  const visible = treeIsInline() && !document.querySelector("dialog[open]");
  for (const flight of liveFlights) {
    const d = visible && flyPath(flight);
    if (!d || (flight.group && now - flight.startedAt >= liveFlightTime)) {
      flight.group?.remove();
      liveFlights.delete(flight);
    } else {
      moveFlight(flight, d, now, true);
    }
  }
  const target = state.hover ?? state.pinned;
  const d = visible && target && flyPath(target);
  const sameTarget = interactiveFlight?.origin === target?.origin && interactiveFlight?.nodeId === target?.nodeId;
  if (interactiveFlight && (!d || !sameTarget)) {
    interactiveFlight.group.remove();
    interactiveFlight = null;
  }
  if (d) {
    interactiveFlight ??= { ...target };
    moveFlight(interactiveFlight, d, now, false);
  }
  if (liveFlights.size || (interactiveFlight && (!interactiveFlight.arrived || now < trackUntil))) {
    requestFlyFrame();
  }
}

function treeIsInline() {
  return Boolean($("#pane-splitter").offsetWidth);
}

function toggleExpandedTree() {
  const dialog = $("#expanded-tree");
  if (dialog.open) {
    dialog.close();
  } else {
    clearFlyLine();
    dialog.append($("#mini-tree"));
    dialog.showModal();
    treeView.setExpanded(true);
  }
}

function bindTreeLayout() {
  const workspace = $("#workspace");
  const splitter = $("#pane-splitter");
  const storageKey = "scholartree-tree-width";
  try {
    const saved = Number(localStorage.getItem(storageKey));
    if (saved > 0 && saved < 1) workspace.style.setProperty("--tree-width", `${saved * 100}%`);
  } catch { /* The splitter works without storage. */ }

  let drag;
  function updateSplitter() {
    if (!treeIsInline()) return;
    if ($("#mobile-inspector").open) $("#mobile-inspector").close();
    splitter.setAttribute("aria-valuemin", 440);
    splitter.setAttribute("aria-valuemax", workspace.clientWidth - 366);
    splitter.setAttribute("aria-valuenow",
      Math.round(workspace.getBoundingClientRect().right - splitter.getBoundingClientRect().right));
  }

  function resize(width, save = false) {
    const total = workspace.clientWidth;
    const ratio = Math.max(440, Math.min(total - 366, width)) / total;
    workspace.style.setProperty("--tree-width", `${ratio * 100}%`);
    updateSplitter();
    requestFlyFrame();
    if (save) {
      try { localStorage.setItem(storageKey, ratio); } catch { /* Use the active width. */ }
    }
  }

  splitter.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    drag = { pointer: event.pointerId, x: event.clientX, width: Number(splitter.getAttribute("aria-valuenow")) };
    splitter.setPointerCapture(event.pointerId);
    splitter.classList.add("dragging");
    workspace.classList.add("resizing");
  });
  window.addEventListener("pointermove", (event) => {
    if (drag?.pointer === event.pointerId) resize(drag.width + drag.x - event.clientX);
  });
  function stopResize(event) {
    if (drag?.pointer !== event.pointerId) return;
    if (treeIsInline()) resize(Number(splitter.getAttribute("aria-valuenow")), true);
    drag = null;
    splitter.classList.remove("dragging");
    workspace.classList.remove("resizing");
  }
  window.addEventListener("pointerup", stopResize);
  window.addEventListener("pointercancel", stopResize);
  splitter.addEventListener("lostpointercapture", stopResize);
  splitter.addEventListener("keydown", (event) => {
    const width = Number(splitter.getAttribute("aria-valuenow"));
    const keys = { ArrowLeft: width + 24, ArrowRight: width - 24, Home: 440, End: workspace.clientWidth - 366 };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    resize(keys[event.key], true);
  });
  new ResizeObserver(updateSplitter).observe(workspace);
}

function bindInspectorResize() {
  const inspector = $("#inspector");
  const splitter = $("#inspector-splitter");
  const details = $("#inspector-detail");
  const storageKey = "scholartree-inspector-height";
  const height = () => Math.round(details.getBoundingClientRect().height);
  const maxHeight = () => Math.floor(inspector.clientHeight * .65);
  const minHeight = () => Math.min(120, maxHeight());
  let drag;

  function setHeight(value) {
    inspector.style.setProperty("--inspector-detail-height", `${value}px`);
  }

  try {
    const saved = Number(localStorage.getItem(storageKey));
    if (Number.isFinite(saved) && saved > 0) setHeight(saved);
  } catch { /* The splitter works without storage. */ }

  function updateRange() {
    if (!inspector.clientHeight) return;
    splitter.setAttribute("aria-valuemin", minHeight());
    splitter.setAttribute("aria-valuemax", maxHeight());
    splitter.setAttribute("aria-valuenow", Math.min(height(), maxHeight()));
  }

  function resize(value) {
    setHeight(Math.max(minHeight(), Math.min(maxHeight(), value)));
    updateRange();
  }

  function finishResize() {
    try { localStorage.setItem(storageKey, height()); } catch { /* Use the active height. */ }
    treeView.fitToView();
  }

  splitter.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    drag = { pointer: event.pointerId, y: event.clientY, height: height() };
    splitter.setPointerCapture(event.pointerId);
    splitter.classList.add("dragging");
  });
  window.addEventListener("pointermove", (event) => {
    if (drag?.pointer === event.pointerId) resize(drag.height + drag.y - event.clientY);
  });
  function stopResize(event) {
    if (drag?.pointer !== event.pointerId) return;
    if (event.type === "pointerup" && inspector.clientHeight) {
      resize(drag.height + drag.y - event.clientY);
    }
    drag = null;
    splitter.classList.remove("dragging");
    if (inspector.clientHeight) finishResize();
  }
  window.addEventListener("pointerup", stopResize);
  window.addEventListener("pointercancel", stopResize);
  splitter.addEventListener("lostpointercapture", stopResize);
  splitter.addEventListener("keydown", (event) => {
    const current = height();
    const keys = { ArrowUp: current + 24, ArrowDown: current - 24, Home: minHeight(), End: maxHeight() };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    resize(keys[event.key]);
    finishResize();
  });
  new ResizeObserver(updateRange).observe(inspector);
}

function renderProviderOptions() {
  const select = $("#provider");
  const active = select.value || state.settings?.provider;
  const options = Object.keys(state.providers);
  if (active && !options.includes(active)) options.push(active);
  select.replaceChildren(...options.map((provider) => {
    const option = el("option", null, label(provider));
    option.value = provider;
    return option;
  }));
  if (active) select.value = active;
}

function modelOption(value, text) {
  const option = el("option", null, text);
  option.value = value;
  return option;
}

function pickerOption(title, description, selected, onSelect) {
  const button = el("button", "picker-option");
  const copy = el("span", "picker-option-copy");
  button.type = "button";
  button.tabIndex = -1;
  button.setAttribute("role", "menuitemradio");
  button.setAttribute("aria-checked", selected);
  copy.append(el("span", null, title));
  if (description) copy.append(el("small", null, description));
  button.append(copy);
  if (selected) {
    const check = el("span", "picker-check", "✓");
    check.setAttribute("aria-hidden", "true");
    button.append(check);
  }
  button.addEventListener("click", onSelect);
  return button;
}

function setPickerValue(trigger, field, value) {
  trigger.querySelector(".picker-value").textContent = value;
  trigger.setAttribute("aria-label", `${label(field)} · ${value}`);
}

function choosePickerOption(trigger, menu) {
  menu.hidePopover();
  trigger.focus({ preventScroll: true });
}

function renderModelOptions() {
  const active = state.profiles.find((profile) => profile.is_active);
  const environment = state.settings?.source === "env" ? state.settings : null;
  const trigger = $("#model-picker-btn");
  const menu = $("#model-picker-menu");
  const hadFocus = menu.contains(document.activeElement);
  setPickerValue(trigger, "model", active?.name || environment?.model || label("selectModel"));
  const options = state.profiles.map((profile) => pickerOption(
    profile.name || profile.model,
    [label(profile.provider), profile.name !== profile.model ? profile.model : null].filter(Boolean).join(" · "),
    profile.is_active,
    () => {
      choosePickerOption(trigger, menu);
      if (!profile.is_active) switchModel(profile.profile_id);
    },
  ));
  if (!options.length && environment) {
    options.push(pickerOption(environment.model, label(environment.provider), true,
      () => choosePickerOption(trigger, menu)));
  }
  const manage = el("button", "picker-option picker-manage", label("manageModels"));
  manage.type = "button";
  manage.tabIndex = -1;
  manage.setAttribute("role", "menuitem");
  manage.addEventListener("click", () => {
    choosePickerOption(trigger, menu);
    openSettings();
  });
  if (options.length) options.push(el("hr"));
  menu.replaceChildren(...options, manage);
  if (menu.matches(":popover-open")) {
    positionPicker(trigger, menu);
    if (hadFocus) (menu.querySelector('[aria-checked="true"]') ?? manage).focus();
  }

  $("#profile-picker").replaceChildren(modelOption("", label("newModel")),
    ...state.profiles.map((profile) => modelOption(profile.profile_id,
      profile.is_active ? `${profile.name} · ${label("activeModel")}` : profile.name)));
  $("#profile-picker").value = state.editingProfile;
}

function editingConfig() {
  return state.profiles.find((profile) => profile.profile_id === state.editingProfile)
    ?? (!state.profiles.length ? state.settings : null);
}

function renderSettingStatus() {
  const ready = Boolean(state.settings?.has_api_key);
  $("#api-status").classList.toggle("ready", ready);
  const button = $("#open-settings");
  button.title = `${label("apiSettings")} · ${label(ready ? "configured" : "notConfigured")}`;
  button.setAttribute("aria-label", button.title);
  const config = editingConfig();
  $("#key-source").textContent = config?.has_api_key
    ? label(config.source === "env" ? "keyEnv" : "keySaved", { key: config.api_key_masked }) : "";
  $("#api-key").placeholder = config?.has_api_key ? config.api_key_masked : label("keyPlaceholder");
  $("#clear-key-row").hidden = !state.editingProfile || !config?.has_api_key;
  $("#delete-profile").hidden = !state.editingProfile;
}

function setKeyVisibility(visible) {
  $("#api-key").type = visible ? "text" : "password";
  const button = $("#toggle-key");
  button.dataset.label = visible ? "hideKey" : "showKey";
  button.setAttribute("aria-label", label(button.dataset.label));
  button.setAttribute("aria-pressed", visible);
  button.replaceChildren(icon(visible ? "eyeOff" : "eye"));
}

async function openSettings(required = false) {
  if (!state.settings || !Object.keys(state.providers).length) {
    try {
      await Promise.all([
        refreshModels(),
        api("/api/settings/providers").then((providers) => { state.providers = providers; }),
      ]);
    } catch (error) {
      toast(error.message, "error");
      return;
    }
  }
  renderProviderOptions();
  editProfile(state.profiles.find((profile) => profile.is_active)?.profile_id ?? "");
  $("#settings-required").hidden = !required;
  if (!$("#settings-dialog").open) $("#settings-dialog").showModal();
  (required ? $("#api-key") : $("#profile-picker")).focus();
}

function editProfile(profileId) {
  state.editingProfile = profileId;
  const config = editingConfig();
  const provider = config?.provider ?? "deepseek";
  const preset = state.providers[provider];
  if (!Array.from($("#provider").options).some((option) => option.value === provider)) {
    $("#provider").append(modelOption(provider, label(provider)));
  }
  $("#provider").value = provider;
  $("#profile-name").value = config?.name ?? config?.model ?? "";
  $("#base-url").value = config?.base_url ?? preset?.base_url ?? "";
  $("#model").value = config?.model ?? preset?.model ?? "";
  $("#api-key").value = "";
  $("#clear-key").checked = false;
  $("#disable-thinking").checked = config?.disable_thinking ?? true;
  setKeyVisibility(false);
  setMessage("#settings-message", null);
  renderModelOptions();
  renderSettingStatus();
}

function providerData() {
  const data = Object.fromEntries(new FormData($("#settings-form")));
  data.clear_api_key = $("#clear-key").checked;
  data.disable_thinking = $("#disable-thinking").checked;
  data.profile_id = state.editingProfile || null;
  data.use_saved_key = !state.profiles.length && state.settings?.source === "env";
  return data;
}

let settingsBusy = false;
function setSettingsBusy(busy) {
  settingsBusy = busy;
  for (const control of $$("input, select, button:not([data-close])", $("#settings-form"))) {
    control.disabled = busy;
  }
}

async function testConnection() {
  if (settingsBusy || !$("#settings-form").reportValidity()) return;
  const data = providerData();
  if (data.clear_api_key && !data.api_key.trim()) {
    setMessage("#settings-message", "API_KEY_REQUIRED", "notice");
    return;
  }
  setSettingsBusy(true);
  setMessage("#settings-message", "testing");
  try {
    const result = await api("/api/settings/test", { method: "POST", data });
    setMessage("#settings-message", result.error_code, result.ok ? "success" : "error", {
      ms: number(result.latency_ms), status: result.provider_status,
    });
  } catch (error) {
    setMessage("#settings-message", error.message, "error");
  } finally {
    setSettingsBusy(false);
  }
}

async function saveSettings(event) {
  event.preventDefault();
  if (settingsBusy) return;
  const data = providerData();
  setSettingsBusy(true);
  try {
    const saved = await api("/api/settings/profiles", { method: "POST", data });
    await refreshModels();
    editProfile(saved.profile_id);
    setMessage("#settings-message", "saved", "success");
  } catch (error) {
    setMessage("#settings-message", error.message, "error");
  } finally {
    setSettingsBusy(false);
  }
}

async function deleteProfile() {
  const id = state.editingProfile;
  if (settingsBusy || !id || !window.confirm(label("confirmDeleteModel"))) return;
  setSettingsBusy(true);
  try {
    await api(`/api/settings/profiles/${id}`, { method: "DELETE" });
    await refreshModels();
    editProfile(state.profiles.find((profile) => profile.is_active)?.profile_id ?? "");
    setMessage("#settings-message", "profileDeleted", "success");
  } catch (error) {
    setMessage("#settings-message", error.message, "error");
  } finally {
    setSettingsBusy(false);
  }
}

async function switchModel(id) {
  const trigger = $("#model-picker-btn");
  if (trigger.hasAttribute("aria-busy")) return;
  trigger.setAttribute("aria-busy", "true");
  $("#run-button").disabled = true;
  try {
    await api(`/api/settings/profiles/${id}/activate`, { method: "POST" });
    await refreshModels();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    $("#run-button").disabled = false;
    trigger.removeAttribute("aria-busy");
  }
}

function renderAuth() {
  const registration = state.authMode === "register";
  const action = registration ? "register" : "signIn";
  $("#auth-title").textContent = label(action);
  $("#auth-submit").textContent = label(action);
  $("#display-name-field").hidden = !registration;
  $("#display-name").disabled = !registration;
  $("#password").minLength = registration ? 8 : 1;
  $("#password").autocomplete = registration ? "new-password" : "current-password";
  for (const button of $$("[data-auth]")) {
    button.setAttribute("aria-pressed", button.dataset.auth === state.authMode);
  }
}

function changeOwner(user) {
  state.ownerVersion++;
  state.activeRun?.controller.abort();
  state.activeRun = null;
  state.user = user;
  state.history = [];
  state.settings = null;
  state.profiles = [];
  state.editingProfile = "";
  $("#account").open = false;
  showHome({ clear: true });
  renderAccount();
  renderModelOptions();
  renderSettingStatus();
}

async function refreshModels() {
  const version = state.ownerVersion;
  const [settings, profiles] = await Promise.all([
    api("/api/settings"), api("/api/settings/profiles"),
  ]);
  if (version !== state.ownerVersion) return;
  state.settings = settings;
  state.profiles = profiles;
  renderProviderOptions();
  renderModelOptions();
  renderSettingStatus();
}

async function refreshOwner() {
  await Promise.all([refreshModels(), refreshHistory()]);
}

async function authenticate(event) {
  event.preventDefault();
  if ($("#auth-submit").disabled) return;
  $("#auth-submit").disabled = true;
  try {
    const payload = Object.fromEntries(new FormData($("#auth-form")));
    const user = await api(`/api/auth/${state.authMode}`, { method: "POST", data: payload });
    $("#auth-dialog").close();
    $("#auth-form").reset();
    changeOwner(user);
    toast("signedIn");
    await refreshOwner();
  } catch (error) {
    if ($("#auth-dialog").open) setMessage("#auth-message", error.message, "error");
    else toast(error.message, "error");
  } finally {
    $("#auth-submit").disabled = false;
  }
}

async function logout() {
  $("#logout").disabled = true;
  try {
    await api("/api/auth/logout", { method: "POST" });
    changeOwner(null);
    toast("signedOut");
    await refreshOwner();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    $("#logout").disabled = false;
  }
}

function positionPicker(trigger, menu) {
  const bounds = trigger.getBoundingClientRect();
  const { clientWidth, clientHeight } = document.documentElement;
  const gap = 6;
  const gutter = 8;
  const above = bounds.top - gap - gutter;
  const below = clientHeight - bounds.bottom - gap - gutter;
  const menuHeight = menu.scrollHeight + menu.offsetHeight - menu.clientHeight;
  const opensAbove = menuHeight > below && above > below;
  menu.style.maxHeight = `${Math.max(0, opensAbove ? above : below)}px`;
  menu.style.top = `${opensAbove ? bounds.top - gap - menu.offsetHeight : bounds.bottom + gap}px`;
  menu.style.left = `${Math.max(gutter, Math.min(bounds.left, clientWidth - menu.offsetWidth - gutter))}px`;
}

function bindPickers() {
  for (const trigger of $$(".picker-trigger")) {
    const menu = document.getElementById(trigger.getAttribute("aria-controls"));
    const items = () => $$('button[role^="menuitem"]', menu);
    const reposition = () => {
      if (menu.matches(":popover-open")) positionPicker(trigger, menu);
    };
    menu.addEventListener("toggle", ({ newState }) => {
      const open = newState === "open";
      trigger.setAttribute("aria-expanded", open);
      if (open) {
        reposition();
        (menu.querySelector('[aria-checked="true"]') ?? items()[0])?.focus();
      }
    });
    trigger.addEventListener("keydown", (event) => {
      if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
      event.preventDefault();
      if (!menu.matches(":popover-open")) trigger.click();
      else items()[0]?.focus();
    });
    menu.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        choosePickerOption(trigger, menu);
        return;
      }
      const options = items();
      const index = options.indexOf(document.activeElement);
      const targets = {
        ArrowDown: (index + 1) % options.length,
        ArrowUp: (index - 1 + options.length) % options.length,
        Home: 0,
        End: options.length - 1,
      };
      if (event.key in targets) {
        event.preventDefault();
        options[targets[event.key]]?.focus();
      }
    });
    menu.addEventListener("focusout", ({ relatedTarget }) => {
      if (relatedTarget && relatedTarget !== trigger && !menu.contains(relatedTarget) && menu.matches(":popover-open")) {
        menu.hidePopover();
      }
    });
    window.addEventListener("resize", reposition);
    document.addEventListener("scroll", reposition, { capture: true, passive: true });
  }
}

function bindEvents() {
  for (const element of $$("[data-icon]")) element.append(icon(element.dataset.icon));
  bindPickers();
  treeView = renderTree($("#mini-tree"), {
    labels: label, icon, onSelect: selectNode, onMove: requestFlyFrame,
    onExpand: toggleExpandedTree, format: compactNumber,
  });
  bindTreeLayout();
  bindInspectorResize();
  $("#background-run").addEventListener("click", showActiveRun);
  $("#open-running-job").addEventListener("click", showActiveRun);
  $("#stop-run").addEventListener("click", cancelResearch);
  $("#stop-running-job").addEventListener("click", cancelResearch);
  $("#expanded-tree").addEventListener("close", () => {
    if ($("#expanded-tree").open) return;
    $("#tree-panel").append($("#mini-tree"));
    treeView.setExpanded(false);
  });
  document.addEventListener("invalid", ({ target }) => {
    if (target.validity.valueMissing) target.setCustomValidity(label("requiredField"));
    else if (target.validity.tooShort) target.setCustomValidity(label("shortField", { min: target.minLength }));
    else if (target.validity.typeMismatch) target.setCustomValidity(label("urlField"));
  }, true);
  for (const eventName of ["input", "change"]) {
    document.addEventListener(eventName, ({ target }) => target.setCustomValidity?.(""));
  }
  for (const button of $$("[data-lang]")) {
    button.addEventListener("click", () => setLanguage(button.dataset.lang));
  }
  $("#rail-language").addEventListener("click", () => setLanguage(state.language === "en" ? "zh" : "en"));
  bindSidebar();
  for (const button of $$("#brand, #mobile-brand")) {
    button.addEventListener("click", () => {
      showHome({ clear: true });
      if (smallScreen.matches) $("#main").focus({ preventScroll: true });
    });
  }
  $("#new-research").addEventListener("click", () => showHome({ clear: true, focus: true }));
  $("#research-form").addEventListener("submit", research);
  $("#topic").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      $("#research-form").requestSubmit();
    }
  });
  $("#rerun-showcase").addEventListener("click", () => research(null, state.viewedRun.report));
  $("#skip-replay").addEventListener("click", () => {
    if (replayController) finishShowcaseReplay(replayController);
  });
  $("#replay-showcase").addEventListener("click", () => {
    navigationVersion++;
    playShowcase(state.viewedRun.report);
    if (replayController) $("#skip-replay").focus({ preventScroll: true });
  });
  $("#timeline-drawer").addEventListener("toggle", (event) => {
    if (state.viewedRun) state.viewedRun.timelineOpen = event.currentTarget.open;
    requestFlyFrame(true);
  });
  $("#workspace").addEventListener("click", (event) => {
    const button = event.target.closest("[data-citation]");
    if (button && state.viewedRun) selectCitation(button.dataset.citation, button);
  });
  const tabs = $$("[data-tab]");
  for (const tab of tabs) {
    tab.addEventListener("click", () => selectTab(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
      const index = tabs.indexOf(tab);
      const targets = {
        ArrowRight: (index + 1) % tabs.length,
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        Home: 0, End: tabs.length - 1,
      };
      if (!(event.key in targets)) return;
      event.preventDefault();
      selectTab(tabs[targets[event.key]].dataset.tab, true);
    });
  }
  $("#open-inspector").addEventListener("click", openInspector);
  $("#paper-search").addEventListener("input", renderPaperGrid);
  $("#paper-source").addEventListener("change", renderPaperGrid);
  document.addEventListener("scroll", () => requestFlyFrame(), { capture: true, passive: true });
  window.addEventListener("resize", () => requestFlyFrame());
  window.setInterval(() => {
    if (state.viewingActive) renderClock();
  }, 200);
  $("#open-settings").addEventListener("click", () => openSettings());
  $("#profile-picker").addEventListener("change", (event) => editProfile(event.target.value));
  $("#delete-profile").addEventListener("click", deleteProfile);
  $("#provider").addEventListener("change", (event) => {
    const preset = state.providers[event.target.value];
    if (!preset) return;
    if ($("#profile-name").value === $("#model").value) $("#profile-name").value = preset.model;
    $("#base-url").value = preset.base_url;
    $("#model").value = preset.model;
    setMessage("#settings-message", null);
  });
  $("#toggle-key").addEventListener("click", () => setKeyVisibility($("#api-key").type === "password"));
  $("#test-connection").addEventListener("click", testConnection);
  $("#settings-form").addEventListener("submit", saveSettings);
  $("#settings-dialog").addEventListener("close", () => {
    $("#api-key").value = "";
    setKeyVisibility(false);
  });
  $("#mobile-inspector").addEventListener("click", (event) => {
    const button = event.target.closest("[data-citation]");
    if (button) selectCitation(button.dataset.citation);
  });
  $("#mobile-inspector").addEventListener("close", () => {
    $("#workspace").append($("#inspector"));
    requestFlyFrame();
  });
  $("#sign-in").addEventListener("click", () => {
    state.authMode = "login";
    renderAuth();
    setMessage("#auth-message", null);
    $("#auth-dialog").showModal();
    $("#username").focus();
  });
  for (const button of $$("[data-auth]")) {
    button.addEventListener("click", () => {
      state.authMode = button.dataset.auth;
      setMessage("#auth-message", null);
      renderAuth();
    });
  }
  $("#auth-form").addEventListener("submit", authenticate);
  $("#auth-dialog").addEventListener("close", () => { $("#password").value = ""; });
  $("#logout").addEventListener("click", logout);
  for (const button of $$("[data-close]")) button.addEventListener("click", () => button.closest("dialog").close());
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#account")) $("#account").open = false;
  });
  $("#account").addEventListener("keydown", (event) => {
    if (event.key === "Escape" && $("#account").open) {
      event.preventDefault();
      $("#account").open = false;
      $("#account summary").focus();
    }
  });
}

async function initialize() {
  try {
    bindEvents();
    localize();
  } finally {
    document.documentElement.classList.remove("i18n-pending");
  }
  bloomHeroTree();
  const version = state.ownerVersion;
  const tasks = [
    refreshCorpus(),
    api("/api/showcases").then((showcases) => {
      state.showcases = showcases;
      renderShowcases();
      for (const run of showcases) loadShowcase(run.showcase_id).catch(() => {});
    }),
    api("/api/settings/providers").then((providers) => { state.providers = providers; renderProviderOptions(); }),
    api("/api/auth/me").then(({ user }) => {
      if (version !== state.ownerVersion) return;
      state.user = user;
      renderAccount();
      return refreshOwner();
    }),
  ];
  const results = await Promise.allSettled(tasks);
  if (results.some((result) => result.status === "rejected")) toast("networkError", "error");
}

initialize();
