import { cachedMap, getMap } from './api.js';
import { GRADIENT, clippedRange, formatValue, normalise, paintMap, rangeOf } from './colormap.js';
import { cellAt } from './views.js';

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

const TEMPLATE = document.createElement('template');
TEMPLATE.innerHTML = `
  <figure class="panel">
    <div class="plate">
      <canvas tabindex="0" role="application"></canvas>
      <div class="message" hidden><p></p><button type="button">Try again</button></div>
      <div class="busy" hidden></div>
    </div>
    <figcaption>
      <div class="caption"><button type="button" class="name"></button><span class="meta"></span></div>
      <div class="scale">
        <div class="bar"><i hidden></i></div>
        <div class="numbers"><span class="min"></span><output></output><span class="max"></span></div>
        <p class="clipped"></p>
      </div>
    </figcaption>
  </figure>`;

const withoutPatch = ({ row, col, ...rest }) => JSON.stringify(rest);

/** One model's map over the image, with its caption and colour scale. */
export class Panel {
  constructor({ model, name, nameHint, onName, onHover, onPin, onMap }) {
    this.model = model;
    this.name = name;
    this.onMap = onMap;
    this.pixels = document.createElement('canvas');
    this.probe = null;
    this.sharedRange = null;

    this.element = TEMPLATE.content.firstElementChild.cloneNode(true);
    const find = (selector) => this.element.querySelector(selector);
    this.canvas = find('canvas');
    this.message = find('.message');
    this.busy = find('.busy');
    this.meta = find('.meta');
    this.scale = find('.scale');
    this.tick = find('.bar i');
    this.reading = find('output');
    find('.bar').style.background = GRADIENT;

    const nameButton = find('.name');
    nameButton.textContent = name;
    nameButton.title = nameHint;
    nameButton.addEventListener('click', onName);
    find('.message button').addEventListener('click', () => this.fetch(this.wanted));

    this.canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'touch') onHover(this.pointAt(event));
    });
    this.canvas.addEventListener('click', (event) => onPin(this.pointAt(event), this.model.grid));
    this.canvas.addEventListener('keydown', (event) => {
      const step = ARROWS[event.key];
      if (!step) return;
      event.preventDefault();
      onPin(this.neighbour(step), null);
    });

    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(this.canvas);
  }

  destroy() {
    this.inflight?.controller.abort();
    this.inflight = null;
    this.observer.disconnect();
    clearTimeout(this.busyTimer);
  }

  pointAt(event) {
    const box = this.canvas.getBoundingClientRect();
    const clamp = (value) => Math.min(0.9999, Math.max(0, value));
    return {
      x: clamp((event.clientX - box.left) / box.width),
      y: clamp((event.clientY - box.top) / box.height),
    };
  }

  neighbour([dx, dy]) {
    const { grid } = this.model;
    const { row, col } = cellAt(this.probe ?? { x: 0.5, y: 0.5 }, grid);
    const clamp = (index) => Math.min(grid - 1, Math.max(0, index));
    return { x: (clamp(col + dx) + 0.5) / grid, y: (clamp(row + dy) + 0.5) / grid };
  }

  /** `reason` replaces the map with an explanation; otherwise `params` is loaded. */
  update({ backdrop, strength, clip, probe, view, params, reason, meta }) {
    this.probe = probe;
    this.strength = strength;
    this.clip = clip;
    this.meta.textContent = meta;
    if (view !== this.view || backdrop !== this.backdrop || reason) this.clear();
    this.view = view;
    this.backdrop = backdrop;
    if (reason) this.explain(reason, false);
    else this.load(params);
    this.draw();
  }

  clear() {
    this.inflight?.controller.abort();
    this.inflight = null;
    this.setBusy(false);
    this.wanted = null;
    this.map = null;
    this.message.hidden = true;
  }

  load(params) {
    if (JSON.stringify(params) === JSON.stringify(this.wanted)) return;
    this.wanted = params;
    const cached = cachedMap(params);
    if (!cached && this.inflight && withoutPatch(this.inflight.params) === withoutPatch(params)) {
      // While hovering, let the running request land and then jump to the newest patch.
      // Aborting on every move would starve the map whenever the pointer outruns the server.
      return;
    }
    this.inflight?.controller.abort();
    this.inflight = null;
    if (cached) this.show(cached);
    else this.fetch(params);
  }

  async fetch(params) {
    const job = { params, controller: new AbortController() };
    this.inflight = job;
    this.setBusy(true);
    try {
      const map = await getMap(params, job.controller.signal);
      if (this.inflight !== job) return;
      this.inflight = null;
      this.show(map);
      if (this.wanted !== params) this.fetch(this.wanted);
    } catch (error) {
      if (this.inflight !== job) return;
      this.inflight = null;
      this.setBusy(false);
      this.map = null;
      this.explain(error.message, true);
      this.draw();
      this.onMap();
    }
  }

  show(map) {
    this.setBusy(false);
    this.message.hidden = true;
    this.map = map;
    this.fullRange = map.values ? rangeOf(map.values) : null;
    this.clippedRange = map.values ? clippedRange(map.values) : null;
    this.draw();
    this.onMap();
  }

  /** The colour range this panel would use on its own. */
  get range() {
    return this.clip ? this.clippedRange : this.fullRange;
  }

  explain(text, canRetry) {
    this.message.hidden = false;
    this.message.querySelector('p').textContent = text;
    this.message.querySelector('button').hidden = !canRetry;
  }

  setBusy(on) {
    clearTimeout(this.busyTimer);
    if (on) this.busyTimer = setTimeout(() => { this.busy.hidden = false; }, 200);
    else this.busy.hidden = true;
  }

  draw() {
    const size = Math.round(this.canvas.clientWidth * devicePixelRatio);
    if (!size || !this.backdrop) return;
    if (this.canvas.width !== size) this.canvas.width = this.canvas.height = size;
    const context = this.canvas.getContext('2d');
    context.globalAlpha = 1;
    context.drawImage(this.backdrop, 0, 0, size, size);
    const range = this.sharedRange ?? this.range;
    if (this.map) {
      paintMap(this.pixels, this.map, range);
      context.globalAlpha = this.strength;
      context.imageSmoothingEnabled = false;
      context.drawImage(this.pixels, 0, 0, size, size);
      context.globalAlpha = 1;
      if (range) drawClipped(context, this.map, range.max, size / this.map.grid);
    }
    if (this.probe) drawMarker(context, cellAt(this.probe, this.model.grid), size / this.model.grid);
    this.drawScale(range);
  }

  drawScale(range) {
    const values = this.map?.values;
    // Keeps its space when empty, so panels do not move as maps arrive.
    this.scale.style.visibility = values ? 'visible' : 'hidden';
    let reading = '';
    let clipped = '';
    if (values) {
      const count = values.filter((value) => value > range.max).length;
      if (count) clipped = `${count} clipped, peak ${formatValue(this.fullRange.max)}`;
      const constant = range.min === range.max;
      this.scale.querySelector('.min').textContent = constant ? `${formatValue(range.min)} everywhere` : formatValue(range.min);
      this.scale.querySelector('.max').textContent = constant ? '' : formatValue(range.max);
      if (this.probe && !constant) {
        const { row, col } = cellAt(this.probe, this.map.grid);
        const value = values[row * this.map.grid + col];
        reading = formatValue(value);
        this.tick.style.left = `${normalise(value, range) * 100}%`;
      }
    }
    this.tick.hidden = !reading;
    this.reading.textContent = reading;
    this.scale.querySelector('.clipped').textContent = clipped;
    this.canvas.setAttribute('aria-label',
      `${this.name} map. ${reading ? `Marked patch: ${reading}. ` : ''}Arrow keys move the marked patch, Escape clears it.`);
  }
}

/** Dots mark patches whose value lies beyond the end of the colour scale. */
function drawClipped(context, { grid, values }, max, cell) {
  context.fillStyle = '#000';
  values.forEach((value, i) => {
    if (value <= max) return;
    context.beginPath();
    context.arc(((i % grid) + 0.5) * cell, (Math.floor(i / grid) + 0.5) * cell, cell * 0.16, 0, 2 * Math.PI);
    context.fill();
  });
}

function drawMarker(context, { row, col }, cell) {
  const line = Math.max(1, Math.min(2 * devicePixelRatio, cell * 0.2));
  const outline = (inset, width, colour) => {
    context.lineWidth = width;
    context.strokeStyle = colour;
    context.strokeRect(col * cell - inset, row * cell - inset, cell + 2 * inset, cell + 2 * inset);
  };
  outline(line / 2, line * 2, '#000');
  outline(line / 2, line, '#1fe0f5');
}
