// GraphRAG web app. All document text and names reach the page through textContent only.
"use strict";

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false) node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function api(path, options) {
  const response = await fetch("/api" + path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error?.message || `request failed (${response.status})`);
  return body;
}

const post = (path, body) =>
  api(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

function report(error) {
  $("notice").textContent = error ? error.message : "";
  $("notice").hidden = !error;
}

const run = (task) => task().then(() => report(null), report);

// --- theme and light ---------------------------------------------------------------------------

const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
let colours = {};

function theme(name) {
  document.documentElement.dataset.theme = name;
  for (const b of document.querySelectorAll("[data-set]")) b.setAttribute("aria-pressed", b.dataset.set === name);
  const css = getComputedStyle(document.documentElement);
  colours = Object.fromEntries(["a", "b", "c", "ink", "quiet"].map((k) => [k, css.getPropertyValue("--" + k).trim()]));
  try { localStorage.setItem("theme", name); } catch {}
}
let savedTheme = "aurora";
try { savedTheme = localStorage.getItem("theme") || savedTheme; } catch {}
theme(savedTheme); // the same choice as on the landing page
for (const b of document.querySelectorAll("[data-set]")) {
  b.addEventListener("click", () => { theme(b.dataset.set); if (!$("graph").hidden) draw(); });
}

// cards light up under the pointer
addEventListener("pointermove", (event) => {
  const lit = event.target.closest?.(".card");
  if (!lit) return;
  const box = lit.getBoundingClientRect();
  lit.style.setProperty("--x", `${event.clientX - box.left}px`);
  lit.style.setProperty("--y", `${event.clientY - box.top}px`);
}, { passive: true });

// --- tabs and status ---------------------------------------------------------------------------

for (const tab of document.querySelectorAll("[data-tab]")) {
  tab.addEventListener("click", () => {
    for (const other of document.querySelectorAll("[data-tab]")) {
      other.setAttribute("aria-selected", other === tab);
      $(other.dataset.tab).hidden = other !== tab;
    }
    if (tab.dataset.tab === "graph") run(() => loadGraph(focus));
    if (tab.dataset.tab === "documents") run(loadDocuments);
  });
}

async function loadStatus() {
  const s = await api("/graph/stats");
  const chips = [
    `${s.documents} documents`,
    `${s.entities} entities`,
    `${s.relationships} relationships`,
    `extractor: ${s.extractor === "rules" ? "rules (no model)" : "language model"}`,
    `vectors: ${s.embedder === "hashing-words-v1" ? "word matching (no model)" : s.embedder || "off"}`,
    `answers: ${s.model || "off (no model)"}`,
  ];
  $("status").replaceChildren(...chips.map((c) => el("span", { class: "chip" }, c)));
  $("want-answer").disabled = !s.model;
  $("want-answer").checked = Boolean(s.model);
  $("answer-label").title = s.model ? "" : "No model is configured, so results are evidence only.";
}

// --- ask ---------------------------------------------------------------------------------------

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(async () => {
    $("result").replaceChildren(el("p", { class: "muted" }, "Searching…"));
    try {
      const body = await post("/graphrag/query", {
        question: $("question").value,
        strategy: $("strategy").value,
        answer: $("want-answer").checked,
      });
      showResult(body);
    } catch (error) {
      $("result").replaceChildren();
      throw error;
    }
  });
});

const card = (title, ...body) => el("div", { class: "card rise" }, el("h3", {}, title), ...body);

function showResult(r) {
  const s = r.retrieval_strategy;
  const parts = [
    el("p", { class: "muted" },
      `Question type: ${s.question_type} · retrievers: ${Object.keys(s.retrievers).join(" + ")} · ` +
      `routed by ${s.routed_by} · ${r.timings_ms.total} ms`),
  ];
  if (r.answer) {
    parts.push(card(`Answer (confidence ${r.confidence}, a heuristic)`,
      el("p", {}, r.answer),
      ...(r.claims || []).map((c) => el("p", { class: "muted" }, `${c.kind}: ${c.text} [${c.evidence_ids.join(", ")}]`))));
  }
  if (r.relationships.length) {
    parts.push(card("Relationships followed",
      ...r.relationships.slice(0, 12).map((x) =>
        el("p", {}, `${x.source} — ${x.type.replaceAll("_", " ").toLowerCase()} — ${x.target}`))));
  }
  if (!r.sources.length) parts.push(el("p", {}, "No matching evidence was found."));
  for (const source of r.sources) {
    parts.push(card(`${source.id} · ${source.source_name}`,
      el("p", {}, source.text),
      el("p", { class: "muted" }, `characters ${source.char_start}–${source.char_end}, score ${source.score}`)));
  }
  parts.forEach((part, i) => { part.style.animationDelay = `${Math.min(i, 8) * 70}ms`; });
  $("result").replaceChildren(...parts);
}

// One-click questions, offered only while the sample documents are the ones loaded.
async function loadExamples() {
  const { documents } = await api("/documents?status=active&limit=200");
  if (!documents.some((d) => d.source_name.startsWith("sample/"))) return;
  const questions = [
    "Who runs the company that manufactures the camera used on the Porter arm?",
    "How is Virtus Optics connected to Marlin Offshore Systems?",
    "What are the main problems caused by cold weather?",
  ];
  $("examples").replaceChildren(...questions.map((q) => el("button", {
    type: "button",
    onclick: () => { $("question").value = q; $("ask-form").requestSubmit(); },
  }, q)));
  $("examples").hidden = false;
}

// --- documents ---------------------------------------------------------------------------------

async function loadDocuments() {
  const { documents } = await api("/documents?status=active&limit=200");
  $("document-rows").replaceChildren(...documents.map((d) =>
    el("tr", {},
      el("td", {}, el("button", { class: "link", type: "button", onclick: () => run(() => showChunks(d.id)) }, d.source_name)),
      el("td", {}, String(d.version)),
      el("td", {}, d.status),
      el("td", {}, String(d.chunk_count)),
      el("td", {}, el("button", { type: "button", onclick: (e) => run(() => extract(d.id, e.target)) }, "Extract graph")))));
  if (!documents.length) {
    $("document-rows").replaceChildren(el("tr", {}, el("td", { colspan: 5 }, "No documents yet. Add one above.")));
  }
}

async function showChunks(id) {
  const detail = await api(`/documents/${encodeURIComponent(id)}`);
  // A book is thousands of passages: draw them a page at a time.
  const list = el("div", {});
  const more = el("button", { type: "button" }, "Show more passages");
  let shown = 0;
  const grow = () => {
    list.append(...detail.chunks.slice(shown, shown + 30).map((c) => card(`passage ${c.ordinal + 1}`, el("p", {}, c.text))));
    shown += 30;
    more.hidden = shown >= detail.chunks.length;
  };
  more.addEventListener("click", grow);
  grow();
  $("chunks").replaceChildren(
    el("h3", {}, `${detail.document.source_name} · ${detail.chunks.length} passages`), list, more);
  $("chunks").scrollIntoView({ behavior: "smooth" });
}

async function extract(id, button) {
  button.disabled = true;
  try {
    let job = await api(`/documents/${encodeURIComponent(id)}/extract`, { method: "POST" });
    while (job.status === "queued" || job.status === "running") {
      button.textContent = `${Math.round(job.progress * 100)}%`;
      await new Promise((resolve) => setTimeout(resolve, 700));
      job = await api(`/jobs/${job.id}`);
    }
    button.textContent = job.status;
    if (job.error) throw new Error(job.error);
    await loadStatus();
  } finally {
    button.disabled = false;
  }
}

$("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run(async () => {
    const form = new FormData();
    form.append("file", $("file").files[0]);
    $("upload-state").textContent = "Adding…";
    try {
      const result = await api("/documents/upload", { method: "POST", body: form });
      $("upload-state").textContent = result.created_new_version ? "Added." : "Unchanged: already there.";
      $("upload-form").reset();
    } catch (error) {
      $("upload-state").textContent = "";
      throw error;
    }
    await loadDocuments();
    await loadStatus();
  });
});

// --- graph ---------------------------------------------------------------------------------------

const canvas = $("canvas");
const context = canvas.getContext("2d");
const PALETTE = ["#0f8b8d", "#d1495b", "#edae49", "#5b6cff", "#66a182", "#9d4edd", "#e76f51", "#4d908e"];
let nodes = [], edges = [], focus = "", selected = null;
let view = { x: 0, y: 0, k: 1 };

const colourOf = (key) => {
  if (!key) return "#8d99a6";
  let hash = 0;
  for (const ch of key) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  return PALETTE[hash % PALETTE.length];
};

async function loadGraph(center = "") {
  focus = center;
  // the best-connected 150: more than that is a ball of lines; search or double-click reaches the rest
  const data = await api(`/graph?limit=150&depth=2${center ? `&center=${encodeURIComponent(center)}` : ""}`);
  const byId = new Map();
  nodes = data.nodes.map((n, i) => {
    const angle = i * 2.4, radius = 12 * Math.sqrt(i + 1); // spread on a spiral to start
    const node = { ...n, x: radius * Math.cos(angle), y: radius * Math.sin(angle), vx: 0, vy: 0 };
    byId.set(n.id, node);
    return node;
  });
  edges = data.edges.map((e) => ({ ...e, a: byId.get(e.source_id), b: byId.get(e.target_id) })).filter((e) => e.a && e.b);
  // in a large graph only the best-connected are named until you zoom in
  [...nodes].sort((p, q) => q.degree - p.degree).slice(0, 30).forEach((n) => { n.major = true; });
  const types = [...new Set(nodes.map((n) => n.type))].sort();
  const chosen = $("graph-type").value;
  $("graph-type").replaceChildren(el("option", { value: "" }, "all types"), ...types.map((t) => el("option", { value: t }, t)));
  $("graph-type").value = types.includes(chosen) ? chosen : "";
  $("graph-count").textContent = `${nodes.length} of ${data.total_entities} entities, ${edges.length} relationships`;
  selected = null;
  view = { x: 0, y: 0, k: 1 };
  // Lay out before the first draw, so nothing moves under the pointer.
  for (let i = 0; i < 300; i++) step();
  fit();
  draw();
  if (!nodes.length) {
    $("detail").replaceChildren(el("p", {}, "The graph is empty. Add a document, then choose Extract graph."));
  }
}

const visible = (n) => !$("graph-type").value || n.type === $("graph-type").value;

function step() {
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < nodes.length; j++) {
      const b = nodes[j];
      const dx = a.x - b.x || 0.1, dy = a.y - b.y || 0.1;
      const d2 = dx * dx + dy * dy;
      if (d2 > 90000) continue;
      const push = 900 / d2;
      a.vx += dx * push; a.vy += dy * push;
      b.vx -= dx * push; b.vy -= dy * push;
    }
    a.vx -= a.x * 0.006; a.vy -= a.y * 0.006;
  }
  for (const { a, b } of edges) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const pull = (Math.hypot(dx, dy) - 90) * 0.004;
    a.vx += dx * pull * 0.2; a.vy += dy * pull * 0.2;
    b.vx -= dx * pull * 0.2; b.vy -= dy * pull * 0.2;
  }
  for (const n of nodes) {
    if (n.held) { n.vx = n.vy = 0; continue; }
    n.vx *= 0.8; n.vy *= 0.8;
    n.x += Math.max(-12, Math.min(12, n.vx));
    n.y += Math.max(-12, Math.min(12, n.vy));
  }
}

// Show the whole graph, leaving room for labels.
function fit() {
  if (!nodes.length) return;
  const { width, height } = canvas.getBoundingClientRect();
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs) + 120, Math.min(...ys), Math.max(...ys)];
  view.k = Math.min(1.4, width / (right - left + 60), height / (bottom - top + 60));
  view.x = -((left + right) / 2) * view.k;
  view.y = -((top + bottom) / 2) * view.k;
}

function draw(time = performance.now()) {
  const ratio = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  context.translate(width / 2 + view.x, height / 2 + view.y);
  context.scale(view.k, view.k);
  const { ink } = colours;
  const near = new Set(selected ? [selected] : []);
  for (const e of edges) {
    if (e.a === selected) near.add(e.b);
    if (e.b === selected) near.add(e.a);
  }
  for (const e of edges) {
    if (!visible(e.a) || !visible(e.b)) continue;
    const lit = e.a === selected || e.b === selected;
    context.globalAlpha = lit ? 0.9 : 0.22;
    context.strokeStyle = ink;
    context.lineWidth = lit ? 1.6 : 1;
    context.beginPath(); context.moveTo(e.a.x, e.a.y); context.lineTo(e.b.x, e.b.y); context.stroke();
    if (lit) {
      context.fillStyle = ink;
      context.font = `${10 / view.k}px system-ui`;
      context.fillText(e.type.replaceAll("_", " ").toLowerCase(), (e.a.x + e.b.x) / 2, (e.a.y + e.b.y) / 2);
    }
  }
  // light running along the links: all of them, or only the selected node's
  if (!still) {
    edges.forEach((e, i) => {
      if (!visible(e.a) || !visible(e.b)) return;
      const lit = e.a === selected || e.b === selected;
      if (selected ? !lit : i % 3) return;
      const head = (time / (lit ? 1300 : 2600) + (i % 7) / 7) % 1;
      const tail = Math.max(0, head - 0.25);
      const at = (t) => [e.a.x + (e.b.x - e.a.x) * t, e.a.y + (e.b.y - e.a.y) * t];
      const glow = context.createLinearGradient(...at(tail), ...at(head));
      glow.addColorStop(0, "transparent");
      glow.addColorStop(1, colours.a);
      context.globalAlpha = 1;
      context.strokeStyle = glow;
      context.lineWidth = (lit ? 3 : 2) / view.k;
      context.beginPath(); context.moveTo(...at(tail)); context.lineTo(...at(head)); context.stroke();
    });
  }
  for (const n of nodes) {
    if (!visible(n)) continue;
    const dim = selected && !near.has(n) ? 0.3 : 1;
    context.fillStyle = colourFor(n);
    context.globalAlpha = 0.18 * dim; // halo
    context.beginPath(); context.arc(n.x, n.y, radiusOf(n) * 2.4, 0, 7); context.fill();
    context.globalAlpha = dim;
    context.beginPath(); context.arc(n.x, n.y, radiusOf(n), 0, 7); context.fill();
    if (nodes.length <= 80 || near.has(n) || n.major || view.k > 1.6) {
      context.fillStyle = ink;
      // the same size on screen at any zoom
      context.font = `${n === selected ? "bold " : ""}${12 / view.k}px system-ui`;
      context.fillText(n.canonical_name, n.x + radiusOf(n) + 3, n.y + 4);
    }
  }
  context.globalAlpha = 1;
}

// Types take the theme's own colours; communities need more of them, so they keep a fixed set.
const colourFor = (n) =>
  $("by-community").checked
    ? colourOf(n.community)
    : { person: colours.b, organization: colours.c }[n.type] || colours.a;

// Redraw while the graph is on screen, so the light moves.
if (!still) {
  const frame = (time) => {
    if (!$("graph").hidden && !document.hidden && nodes.length) draw(time);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// Zooming in spreads nodes apart without inflating them; zooming out keeps them visible.
const radiusOf = (n) =>
  (5 + Math.min(Math.sqrt(n.degree || 0) * 2, 10)) / (view.k < 1 ? Math.sqrt(view.k) : view.k);

function pointAt(event) {
  const box = canvas.getBoundingClientRect();
  return {
    x: (event.clientX - box.left - box.width / 2 - view.x) / view.k,
    y: (event.clientY - box.top - box.height / 2 - view.y) / view.k,
  };
}

const nodeAt = (p) => nodes.find((n) => visible(n) && Math.hypot(n.x - p.x, n.y - p.y) <= radiusOf(n) + 3);

let drag = null;
canvas.addEventListener("pointerdown", (event) => {
  const node = nodeAt(pointAt(event));
  drag = { node, x: event.clientX, y: event.clientY, moved: false };
  if (node) node.held = true;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!drag) return;
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
  if (drag.node) Object.assign(drag.node, pointAt(event));
  else { view.x += dx; view.y += dy; }
  drag.x = event.clientX; drag.y = event.clientY;
  draw();
});
canvas.addEventListener("pointerup", () => {
  const node = drag?.node;
  if (node) node.held = false;
  if (drag && !drag.moved) {
    if (node) run(() => select(node));
    else { selected = null; draw(); }
  }
  drag = null;
});
canvas.addEventListener("dblclick", (event) => {
  const node = nodeAt(pointAt(event));
  if (node) run(() => loadGraph(node.id));
});
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  view.k = Math.min(4, Math.max(0.15, view.k * (event.deltaY < 0 ? 1.15 : 0.87)));
  draw();
}, { passive: false });

async function select(node) {
  selected = node;
  draw();
  const id = encodeURIComponent(node.id);
  const [{ entities }, { relationships }] = await Promise.all([
    api(`/graph/entities?id=${id}&include=evidence`),
    api(`/graph/relationships?entity_id=${id}&include=evidence&limit=50`),
  ]);
  const entity = entities[0];
  if (!entity) return;
  $("detail").replaceChildren(
    el("h3", {}, entity.canonical_name),
    el("p", { class: "muted" }, `${entity.type} · also written: ${entity.aliases.join(", ")}`),
    el("button", { type: "button", onclick: () => run(() => loadGraph(entity.id)) }, "Focus on its neighbourhood"),
    ...relationships.map((r) =>
      card(`${r.source} — ${r.type.replaceAll("_", " ").toLowerCase()} — ${r.target}`,
        ...r.evidence.slice(0, 3).map((e) =>
          el("p", {}, `${e.supporting_text}  (${e.source_name})`)))),
    ...(relationships.length ? [] : entity.evidence.slice(0, 3).map((e) => card(e.source_name, el("p", {}, e.chunk_text)))));
}

$("graph-reset").addEventListener("click", () => run(() => loadGraph()));
$("graph-type").addEventListener("change", () => draw());
$("by-community").addEventListener("change", () => draw());
window.addEventListener("resize", () => !$("graph").hidden && draw());
$("graph-search").addEventListener("change", () => run(async () => {
  const q = $("graph-search").value.trim();
  if (!q) return loadGraph();
  const { entities } = await api(`/graph/entities?q=${encodeURIComponent(q)}&limit=1`);
  if (!entities.length) throw new Error(`No entity matches "${q}".`);
  await loadGraph(entities[0].id);
  const node = nodes.find((n) => n.id === entities[0].id);
  if (node) await select(node);
}));

run(loadStatus);
run(loadExamples);
