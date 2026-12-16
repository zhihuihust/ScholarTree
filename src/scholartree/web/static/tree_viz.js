const SVG = "http://www.w3.org/2000/svg";
const CARD_WIDTH = 248;
const CARD_HEIGHT = 98;
const CARD_PADDING = 12;
const COLUMN = CARD_WIDTH + 56;
const ROW = CARD_HEIGHT + 16;

export function svgElement(name, attrs = {}, text) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text != null) element.textContent = text;
  return element;
}

function placeNodes(tree) {
  const points = new Map();
  let rows = 0;
  function visit(id, depth) {
    const node = tree.nodes[id];
    const children = node.children_ids.filter((key) => tree.nodes[key]);
    const first = rows;
    for (const child of children) visit(child, depth + 1);
    if (!children.length) rows += 1;
    const x = 13 + COLUMN * depth;
    const y = 17 + ROW * (first + rows - 1) / 2;
    points.set(id, { x, y });
  }
  if (tree.nodes[tree.root_id]) visit(tree.root_id, 0);
  return points;
}

function topicLines(topic, measure, wordSegments) {
  let remaining = topic.trim().replace(/\s+/g, " ");
  const maxWidth = CARD_WIDTH - 2 * CARD_PADDING;
  const lines = [];
  for (let row = 0; remaining && row < 3; row++) {
    if (measure(remaining) <= maxWidth) {
      lines.push(remaining);
      break;
    }
    const suffix = row === 2 ? "…" : "";
    let end = 0;
    for (const char of remaining) {
      const next = end + char.length;
      if (measure(remaining.slice(0, next).trimEnd() + suffix) > maxWidth) break;
      end = next;
    }
    if (!suffix) {
      let boundary = 0;
      for (const { index, segment } of wordSegments.segment(remaining)) {
        if (index + segment.length > end) break;
        boundary = index + segment.length;
      }
      end = boundary || end;
    }
    lines.push(remaining.slice(0, end).trimEnd() + suffix);
    remaining = remaining.slice(end).trimStart();
  }
  return lines;
}

export function renderTree(container, { labels, icon, onSelect, onMove, onExpand, format }) {
  const viewport = document.createElement("div");
  viewport.className = "tree-viewport";
  const svg = svgElement("svg", { class: "tree-svg", role: "group" });
  const edgeLayer = svgElement("g");
  const cardLayer = svgElement("g");
  const scene = svgElement("g");
  scene.append(edgeLayer, cardLayer);
  svg.append(scene);
  viewport.append(svg);

  const controls = document.createElement("div");
  controls.className = "tree-controls";
  const textMeasure = document.createElement("canvas").getContext("2d");
  const measure = (text) => textMeasure.measureText(text).width;
  const wordSegments = new Intl.Segmenter(undefined, { granularity: "word" });
  const controlButtons = [];
  const cards = new Map();
  const edges = new Map();
  let tree;
  let bounds;
  let view = { x: 0, y: 0, scale: 1 };
  let size = { width: 0, height: 0 };
  let fittedScale = 1;
  let manualView = false;
  let expanded = false;
  let moved = false;

  function applyView() {
    scene.setAttribute("transform", `translate(${view.x} ${view.y}) scale(${view.scale})`);
    onMove();
  }

  function resizeView() {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height) return;
    if (!bounds && cards.size) bounds = scene.getBBox();
    const padding = Math.min(24, width * .05, height * .08);
    fittedScale = bounds ? Math.min(1.45, Math.max(1, width - 2 * padding) / bounds.width,
      Math.max(1, height - 2 * padding) / bounds.height) : 1;
    if (manualView) {
      view.x += (width - size.width) / 2;
      view.y += (height - size.height) / 2;
    } else if (bounds) {
      view = {
        x: width / 2 - (bounds.x + bounds.width / 2) * fittedScale,
        y: height / 2 - (bounds.y + bounds.height / 2) * fittedScale,
        scale: fittedScale,
      };
    }
    size = { width, height };
    applyView();
  }

  function fitToView() {
    manualView = false;
    resizeView();
  }

  function zoom(factor) {
    const scale = Math.max(Math.min(view.scale, fittedScale * .5), Math.min(4, view.scale * factor));
    const ratio = scale / view.scale;
    view.x = size.width / 2 + (view.x - size.width / 2) * ratio;
    view.y = size.height / 2 + (view.y - size.height / 2) * ratio;
    view.scale = scale;
    manualView = true;
    applyView();
  }

  function localizeControls() {
    svg.setAttribute("aria-label", labels("graphLabel"));
    for (const [button, key, caption] of controlButtons) {
      button.title = labels(key === "expandTree" && expanded ? "collapseTree" : key);
      button.setAttribute("aria-label", button.title);
      if (caption) caption.textContent = button.title;
    }
  }

  function createCard(id) {
    const group = svgElement("g", { class: "tree-node", role: "button", tabindex: "0", "data-node": id });
    const title = svgElement("title");
    const body = svgElement("g", { class: "node-body" });
    const rect = svgElement("rect", { class: "node-card", width: CARD_WIDTH, height: CARD_HEIGHT, rx: 8 });
    const text = svgElement("text", { class: "node-label", x: CARD_PADDING, y: 34 });
    const tokens = svgElement("text", {
      class: "node-meta", x: CARD_WIDTH - CARD_PADDING, y: 88, "text-anchor": "end",
    });
    const evidenceBadge = svgElement("g", { class: "node-evidence-badge", "aria-hidden": "true" });
    const evidenceLabel = svgElement("text", { x: CARD_PADDING + 6, y: 88 });
    evidenceBadge.append(svgElement("rect", { x: CARD_PADDING, y: 75, width: 80, height: 18, rx: 5 }), evidenceLabel);
    const arrival = svgElement("rect", {
      class: "node-arrival", x: -3, y: -3, width: CARD_WIDTH + 6, height: CARD_HEIGHT + 6, rx: 11,
    });
    arrival.addEventListener("animationend", () => group.classList.remove("node-arrived"));
    body.append(
      arrival,
      svgElement("rect", { class: "node-ring", x: -3, y: -3, width: CARD_WIDTH + 6, height: CARD_HEIGHT + 6, rx: 11 }),
      rect,
      svgElement("circle", { class: "node-dot", cx: CARD_PADDING + 4, cy: 13, r: 3.5 }),
      svgElement("text", { class: "node-id", x: CARD_PADDING + 13, y: 17 }, id),
      text, evidenceBadge, tokens,
    );
    group.append(title, body);
    group.addEventListener("click", () => { if (!moved) onSelect(id); });
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onSelect(id);
      }
    });
    const card = { group, arrival, title, text, tokens, rect, evidenceBadge, evidenceLabel };
    cards.set(id, card);
    cardLayer.append(group);
    return card;
  }

  function setTree(next, resetView = false) {
    tree = next;
    const points = placeNodes(tree);
    localizeControls();
    let measuredFont = false;
    for (const [id, card] of cards) {
      if (resetView || !points.has(id)) {
        card.group.remove();
        edges.get(id)?.remove();
        cards.delete(id);
        edges.delete(id);
      }
    }
    for (const [id, { x, y }] of points) {
      const node = tree.nodes[id];
      const parent = points.get(node.parent_id);
      if (parent) {
        let edge = edges.get(id);
        if (!edge) {
          edge = svgElement("path", { class: "edge hierarchical", "data-from": node.parent_id, "data-to": id });
          edges.set(id, edge);
          edgeLayer.append(edge);
        }
        const start = parent.x + CARD_WIDTH;
        const fromY = parent.y + CARD_HEIGHT / 2;
        const toY = y + CARD_HEIGHT / 2;
        const mid = (start + x) / 2;
        edge.setAttribute("d", `M${start} ${fromY} C${mid} ${fromY}, ${mid} ${toY}, ${x} ${toY}`);
        edge.classList.toggle("flow", node.status === "exploring");
      }
      const card = cards.get(id) ?? createCard(id);
      for (const status of ["exploring", "split", "leaf_confirmed", "aborted"]) {
        card.group.classList.toggle(status, node.status === status);
      }
      card.group.setAttribute("transform", `translate(${x} ${y})`);
      card.title.textContent = node.sub_topic;
      const count = node.evidence_count ?? node.evidence_e?.length ?? 0;
      const metrics = [`${format(node.token_usage)} ${labels("tokenUnit")}`];
      if (count) metrics.push(labels("nodeEvidenceLabel", { count: format(count) }));
      card.group.setAttribute("aria-label", [id, node.sub_topic, labels(node.status), ...metrics].join(" · "));
      card.evidenceBadge.style.display = count ? "" : "none";
      card.evidenceLabel.textContent = count ? labels("nodeEvidenceCount", { count: format(count) }) : "";
      card.tokens.textContent = metrics[0];
      const prefix = `${tree.topic} — `;
      const topic = id === tree.root_id ? labels("rootNode") :
        node.sub_topic.startsWith(prefix) ? node.sub_topic.slice(prefix.length) : node.sub_topic;
      if (card.topic !== topic) {
        if (!measuredFont) {
          const { fontWeight, fontSize, fontFamily } = getComputedStyle(card.text);
          textMeasure.font = `${fontWeight} ${fontSize} ${fontFamily}`;
          measuredFont = true;
        }
        card.text.replaceChildren(...topicLines(topic, measure, wordSegments).map((line, index) =>
          svgElement("tspan", { x: CARD_PADDING, dy: index ? 17 : 0 }, line)));
        card.topic = topic;
      }
    }
    bounds = null;
    if (resetView) fitToView();
    else resizeView();
  }

  let drag = null;
  svg.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    moved = false;
    drag = { x: event.clientX, y: event.clientY, pointer: event.pointerId };
  });
  window.addEventListener("pointermove", (event) => {
    if (drag?.pointer !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!moved && Math.hypot(dx, dy) < 4) return;
    if (!moved) {
      moved = true;
      if (!svg.hasPointerCapture(event.pointerId)) svg.setPointerCapture(event.pointerId);
      svg.classList.add("dragging");
    }
    manualView = true;
    view.x += dx;
    view.y += dy;
    drag.x = event.clientX;
    drag.y = event.clientY;
    applyView();
  });
  function stopDrag(event) {
    if (drag?.pointer !== event.pointerId) return;
    drag = null;
    svg.classList.remove("dragging");
  }
  window.addEventListener("pointerup", stopDrag);
  window.addEventListener("pointercancel", stopDrag);
  svg.addEventListener("lostpointercapture", stopDrag);
  svg.addEventListener("wheel", (event) => {
    if (!event.ctrlKey && !event.metaKey) return;
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.19 : .84);
  }, { passive: false });

  for (const [key, glyph, action, showCaption] of [
    ["zoomOut", "minus", () => zoom(.8)],
    ["zoomIn", "plus", () => zoom(1.25)],
    ["fitTree", "reset", fitToView, true],
    ["expandTree", "expand", onExpand, true],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "icon-button";
    button.append(icon(glyph));
    const caption = showCaption ? document.createElement("span") : null;
    if (caption) button.append(caption);
    if (key === "expandTree") {
      button.setAttribute("aria-haspopup", "dialog");
      button.setAttribute("aria-controls", "expanded-tree");
    }
    button.addEventListener("click", action);
    controls.append(button);
    controlButtons.push([button, key, caption]);
  }
  container.querySelector(".tree-toolbar").append(controls);
  container.append(viewport);
  new ResizeObserver(resizeView).observe(viewport);
  return {
    setTree,
    fitToView,
    setExpanded(value) {
      expanded = value;
      localizeControls();
      fitToView();
      controlButtons.at(-1)[0].focus({ preventScroll: true });
    },
    anchor: (id) => cards.get(id)?.rect,
    arrive(id, color) {
      const card = cards.get(id);
      if (!card) return;
      card.group.style.setProperty("--arrival-color", color);
      if (card.group.classList.contains("node-arrived")) {
        for (const animation of card.arrival.getAnimations()) animation.currentTime = 0;
      } else {
        card.group.classList.add("node-arrived");
      }
    },
    reveal(id) {
      const rect = cards.get(id)?.rect;
      if (!rect || !viewport.clientWidth) return;
      const frame = viewport.getBoundingClientRect();
      const target = rect.getBoundingClientRect();
      if (target.left < frame.left || target.right > frame.right ||
          target.top < frame.top || target.bottom > frame.bottom) {
        view.x += (frame.left + frame.right - target.left - target.right) / 2;
        view.y += (frame.top + frame.bottom - target.top - target.bottom) / 2;
        applyView();
      }
    },
    update(selected, path) {
      const pathNodes = new Set(path);
      for (const [id, card] of cards) {
        card.group.classList.toggle("selected", id === selected);
        card.group.classList.toggle("highlight", pathNodes.has(id));
        card.group.setAttribute("aria-pressed", id === selected);
      }
      for (const [id, edge] of edges) {
        edge.classList.toggle("highlight", pathNodes.has(id) && pathNodes.has(tree.nodes[id].parent_id));
      }
    },
  };
}
