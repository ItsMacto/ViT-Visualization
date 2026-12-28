import { GRADIENT, clippedRange, formatValue, fullRange, normalise } from './colormap.js';
import { MapLoader } from './loader.js';
import { drawClippedDots, drawMap, drawMarker } from './paint.js';
import { cellAt } from './views.js';

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
const BUSY_DELAY = 200;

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

const clamp = (value, max) => Math.min(max, Math.max(0, value));

export class Panel {
  constructor({ model, name, nameHint, onName, onHover, onPin, onMap }) {
    this.model = model;
    this.name = name;
    this.onMap = onMap;
    this.sharedRange = null;
    this.element = TEMPLATE.content.firstElementChild.cloneNode(true);
    this.canvas = this.find('canvas');
    this.find('.bar').style.background = GRADIENT;
    this.loader = new MapLoader({
      onMap: (map) => this.show(map),
      onError: (error) => this.fail(error.message),
      onBusy: (busy) => this.setBusy(busy),
    });

    const nameButton = this.find('.name');
    nameButton.textContent = name;
    nameButton.title = nameHint;
    nameButton.addEventListener('click', onName);
    this.find('.message button').addEventListener('click', () => this.loader.start());

    this.canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'touch') onHover(this.pointAt(event));
    });
    this.canvas.addEventListener('click', (event) => onPin(this.pointAt(event)));
    this.canvas.addEventListener('keydown', (event) => {
      if (!(event.key in ARROWS)) return;
      event.preventDefault();
      onPin(this.neighbour(ARROWS[event.key]));
    });
    this.resizeObserver = new ResizeObserver(() => this.draw());
    this.resizeObserver.observe(this.canvas);
  }

  find(selector) {
    return this.element.querySelector(selector);
  }

  destroy() {
    this.loader.cancel();
    this.resizeObserver.disconnect();
  }

  pointAt(event) {
    const box = this.canvas.getBoundingClientRect();
    return {
      x: clamp((event.clientX - box.left) / box.width, 0.9999),
      y: clamp((event.clientY - box.top) / box.height, 0.9999),
    };
  }

  neighbour([dx, dy]) {
    const { grid } = this.model;
    const { row, col } = cellAt(this.point ?? { x: 0.5, y: 0.5 }, grid);
    return {
      x: (clamp(col + dx, grid - 1) + 0.5) / grid,
      y: (clamp(row + dy, grid - 1) + 0.5) / grid,
    };
  }

  update({ backdrop, view, params, unavailable, caption, point, strength, clip }) {
    if (view !== this.view || backdrop !== this.backdrop || unavailable) this.clear();
    Object.assign(this, { backdrop, view, point, strength, clip });
    this.find('.meta').textContent = caption;
    if (unavailable) this.explain(unavailable);
    else this.loader.load(params);
    this.draw();
  }

  clear() {
    this.loader.cancel();
    this.map = null;
    this.find('.message').hidden = true;
  }

  show(map) {
    this.map = map;
    this.fullRange = map.values && fullRange(map.values);
    this.clippedRange = map.values && clippedRange(map.values);
    this.find('.message').hidden = true;
    this.draw();
    this.onMap();
  }

  fail(text) {
    this.map = null;
    this.explain(text);
    this.find('.message button').hidden = false;
    this.draw();
    this.onMap();
  }

  explain(text) {
    this.find('.message').hidden = false;
    this.find('.message p').textContent = text;
    this.find('.message button').hidden = true;
  }

  setBusy(busy) {
    clearTimeout(this.busyTimer);
    if (busy) this.busyTimer = setTimeout(() => { this.find('.busy').hidden = false; }, BUSY_DELAY);
    else this.find('.busy').hidden = true;
  }

  get ownRange() {
    return this.clip ? this.clippedRange : this.fullRange;
  }

  draw() {
    const size = Math.round(this.canvas.clientWidth * devicePixelRatio);
    if (!size || !this.backdrop) return;
    if (this.canvas.width !== size) this.canvas.width = this.canvas.height = size;
    const context = this.canvas.getContext('2d');
    const range = this.sharedRange ?? this.ownRange;
    context.drawImage(this.backdrop, 0, 0, size, size);
    if (this.map) drawMap(context, this.map, range, this.strength);
    if (this.map?.values) drawClippedDots(context, this.map, range.max);
    if (this.point) {
      const { row, col } = cellAt(this.point, this.model.grid);
      const cell = size / this.model.grid;
      drawMarker(context, col * cell, row * cell, cell);
    }
    this.describeScale(range);
  }

  describeScale(range) {
    const text = { min: '', max: '', clipped: '', reading: '' };
    const values = this.map?.values;
    if (values && range.min === range.max) {
      text.min = `${formatValue(range.min)} everywhere`;
    } else if (values) {
      text.min = formatValue(range.min);
      text.max = formatValue(range.max);
      const clipped = values.filter((value) => value > range.max).length;
      if (clipped) text.clipped = `${clipped} clipped, peak ${formatValue(this.fullRange.max)}`;
      if (this.point) {
        const { row, col } = cellAt(this.point, this.map.grid);
        const value = values[row * this.map.grid + col];
        text.reading = formatValue(value);
        this.find('.bar i').style.left = `${normalise(value, range) * 100}%`;
      }
    }
    // Hidden rather than removed, so panels do not move as maps arrive.
    this.find('.scale').style.visibility = values ? 'visible' : 'hidden';
    this.find('.min').textContent = text.min;
    this.find('.max').textContent = text.max;
    this.find('.clipped').textContent = text.clipped;
    this.find('output').textContent = text.reading;
    this.find('.bar i').hidden = !text.reading;
    const reading = text.reading && `Marked patch: ${text.reading}. `;
    this.canvas.ariaLabel = `${this.name} map. ${reading}Arrow keys move the marked patch.`;
  }
}
