import { LUT, MARKER, normalise } from './colormap.js';

const pixels = document.createElement('canvas');

export function drawMap(context, map, range, opacity) {
  pixels.width = pixels.height = map.grid;
  const image = new ImageData(map.grid, map.grid);
  for (let i = 0; i < map.grid ** 2; i++) {
    image.data.set(map.rgb ? rgbColour(map.rgb, i) : scaleColour(map.values[i], range), i * 4);
    image.data[i * 4 + 3] = 255;
  }
  pixels.getContext('2d').putImageData(image, 0, 0);
  const size = context.canvas.width;
  context.globalAlpha = opacity;
  context.imageSmoothingEnabled = false;
  context.drawImage(pixels, 0, 0, size, size);
  context.globalAlpha = 1;
}

const rgbColour = (rgb, i) => rgb.slice(i * 3, i * 3 + 3).map((channel) => channel * 255);

function scaleColour(value, range) {
  const step = Math.round(normalise(value, range) * 255) * 3;
  return LUT.subarray(step, step + 3);
}

export function drawClippedDots(context, { grid, values }, max) {
  const cell = context.canvas.width / grid;
  context.fillStyle = '#000';
  values.forEach((value, i) => {
    if (value <= max) return;
    const x = ((i % grid) + 0.5) * cell;
    const y = (Math.floor(i / grid) + 0.5) * cell;
    context.beginPath();
    context.arc(x, y, cell * 0.16, 0, 2 * Math.PI);
    context.fill();
  });
}

export function drawMarker(context, x, y, size) {
  const line = Math.max(1, Math.min(2 * devicePixelRatio, size * 0.2));
  for (const [width, colour] of [[line * 2, '#000'], [line, MARKER]]) {
    context.lineWidth = width;
    context.strokeStyle = colour;
    context.strokeRect(x - line / 2, y - line / 2, size + line, size + line);
  }
}
