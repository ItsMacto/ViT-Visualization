import { formatValue, normalise } from './colormap.js';
import { cellAt } from './views.js';

const HEIGHT = 44;

/** Every patch value as one tick on an axis. Pass both panels the same range to compare them. */
export class Strip {
  constructor(panel) {
    this.panel = panel;
    this.element = document.createElement('div');
    this.element.className = 'strip';
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('role', 'img');
    this.axis = document.createElement('div');
    this.axis.className = 'numbers';
    this.summary = document.createElement('p');
    this.element.append(this.canvas, this.axis, this.summary);
  }

  draw(range) {
    const { map, probe } = this.panel;
    this.element.hidden = !map?.values;
    if (this.element.hidden) return;
    const sorted = [...map.values].sort((a, b) => a - b);
    const text = `One tick per patch, same axis in both panels. Median ${formatValue(sorted[sorted.length >> 1])}, maximum ${formatValue(sorted.at(-1))}.`;
    this.summary.textContent = text;
    this.canvas.setAttribute('aria-label', text);
    this.axis.replaceChildren(...[range.min, range.max].map((value) => {
      const label = document.createElement('span');
      label.textContent = formatValue(value);
      return label;
    }));

    const width = Math.round(this.canvas.clientWidth * devicePixelRatio);
    const height = HEIGHT * devicePixelRatio;
    Object.assign(this.canvas, { width, height });
    const context = this.canvas.getContext('2d');
    const tick = (value, thickness) => {
      context.fillRect(normalise(value, range) * (width - thickness), 0, thickness, height);
    };
    context.fillStyle = 'rgb(20 20 20 / 0.55)';
    for (const value of sorted) tick(value, 1.5 * devicePixelRatio);
    if (probe) {
      const { row, col } = cellAt(probe, map.grid);
      const value = map.values[row * map.grid + col];
      context.fillStyle = '#000';
      tick(value, 6 * devicePixelRatio);
      context.fillStyle = '#1fe0f5';
      const inset = 2 * devicePixelRatio;
      context.fillRect(normalise(value, range) * (width - 3 * inset) + inset, 0, inset, height);
    }
  }
}
