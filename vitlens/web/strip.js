import { MARKER, formatValue, normalise } from './colormap.js';
import { cellAt } from './views.js';

const TEMPLATE = document.createElement('template');
TEMPLATE.innerHTML = `
  <div class="strip">
    <canvas role="img"></canvas>
    <div class="numbers"><span class="min"></span><span class="max"></span></div>
    <p></p>
  </div>`;

/** Draws every patch value of a panel as a line on an axis. */
export class Strip {
  constructor(panel) {
    this.panel = panel;
    this.element = TEMPLATE.content.firstElementChild.cloneNode(true);
    this.canvas = this.element.querySelector('canvas');
  }

  draw(range) {
    const { map, point } = this.panel;
    this.element.hidden = !map?.values;
    if (this.element.hidden) return;

    const sorted = [...map.values].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const summary = `One line per patch. Median ${formatValue(median)}, maximum ${formatValue(sorted.at(-1))}.`;
    this.element.querySelector('p').textContent = summary;
    this.canvas.ariaLabel = summary;
    this.element.querySelector('.min').textContent = formatValue(range.min);
    this.element.querySelector('.max').textContent = formatValue(range.max);

    this.canvas.width = this.canvas.clientWidth * devicePixelRatio;
    this.canvas.height = this.canvas.clientHeight * devicePixelRatio;
    this.drawLines(sorted, range, 1.5, 'rgb(20 20 20 / 0.55)');
    if (point) {
      const { row, col } = cellAt(point, map.grid);
      const marked = [map.values[row * map.grid + col]];
      this.drawLines(marked, range, 6, '#000');
      this.drawLines(marked, range, 2, MARKER);
    }
  }

  drawLines(values, range, thickness, colour) {
    const { width, height } = this.canvas;
    const line = thickness * devicePixelRatio;
    const margin = 3 * devicePixelRatio;
    const context = this.canvas.getContext('2d');
    context.fillStyle = colour;
    for (const value of values) {
      const x = margin + normalise(value, range) * (width - 2 * margin);
      context.fillRect(x - line / 2, 0, line, height);
    }
  }
}
