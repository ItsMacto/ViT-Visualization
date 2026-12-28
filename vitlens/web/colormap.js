// matplotlib's magma, 256 RGB steps as hex. Perceptually uniform, dark to light.
const MAGMA =
  '00000401000501010601010802010902020b02020d03030f03031204041405041606051806051a07061c08071e090720' +
  '0a08220b09240c09260d0a290e0b2b100b2d110c2f120d31130d34140e36150e38160f3b180f3d19103f1a10421c1044' +
  '1d11471e114920114b21114e22115024125325125527125829115a2a115c2c115f2d11612f1163311165331067341069' +
  '36106b38106c390f6e3b0f703d0f713f0f72400f74420f75440f764510774710784910784a10794c117a4e117b4f127b' +
  '51127c52137c54137d56147d57157e59157e5a167e5c167f5d177f5f187f601880621980641a80651a80671b80681c81' +
  '6a1c816b1d816d1d816e1e81701f81721f817320817521817621817822817922827b23827c23827e2482802582812581' +
  '8326818426818627818827818928818b29818c29818e2a81902a81912b81932b80942c80962c80982d80992d809b2e7f' +
  '9c2e7f9e2f7fa02f7fa1307ea3307ea5317ea6317da8327daa337dab337cad347cae347bb0357bb2357bb3367ab5367a' +
  'b73779b83779ba3878bc3978bd3977bf3a77c03a76c23b75c43c75c53c74c73d73c83e73ca3e72cc3f71cd4071cf4070' +
  'd0416fd2426fd3436ed5446dd6456cd8456cd9466bdb476adc4869de4968df4a68e04c67e24d66e34e65e44f64e55064' +
  'e75263e85362e95462ea5661eb5760ec5860ed5a5fee5b5eef5d5ef05f5ef1605df2625df2645cf3655cf4675cf4695c' +
  'f56b5cf66c5cf66e5cf7705cf7725cf8745cf8765cf9785df9795df97b5dfa7d5efa7f5efa815ffb835ffb8560fb8761' +
  'fc8961fc8a62fc8c63fc8e64fc9065fd9266fd9467fd9668fd9869fd9a6afd9b6bfe9d6cfe9f6dfea16efea36ffea571' +
  'fea772fea973feaa74feac76feae77feb078feb27afeb47bfeb67cfeb77efeb97ffebb81febd82febf84fec185fec287' +
  'fec488fec68afec88cfeca8dfecc8ffecd90fecf92fed194fed395fed597fed799fed89afdda9cfddc9efddea0fde0a1' +
  'fde2a3fde3a5fde5a7fde7a9fde9aafdebacfcecaefceeb0fcf0b2fcf2b4fcf4b6fcf6b8fcf7b9fcf9bbfcfbbdfcfdbf';

const LUT = Uint8Array.from(MAGMA.match(/../g), (hex) => parseInt(hex, 16));

export const GRADIENT = `linear-gradient(to right, ${Array.from({ length: 17 }, (_, i) => {
  const at = Math.min(i * 16, 255) * 3;
  return `rgb(${LUT[at]} ${LUT[at + 1]} ${LUT[at + 2]})`;
}).join(', ')})`;

export function rangeOf(values) {
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return { min, max };
}

/** The range without the brightest 5%, unless that leaves nothing to show. */
export function clippedRange(values) {
  const sorted = Float64Array.from(values).sort();
  const max = sorted[Math.ceil(sorted.length * 0.95) - 1];
  return max > sorted[0] ? { min: sorted[0], max } : rangeOf(values);
}

/** Position of a value in a range, clamped to 0..1. A constant range maps to 0. */
export function normalise(value, { min, max }) {
  return max > min ? Math.min(1, Math.max(0, (value - min) / (max - min))) : 0;
}

/** Paints a map (scalar `values` or 0..1 `rgb`) at one pixel per patch. */
export function paintMap(canvas, map, range) {
  canvas.width = canvas.height = map.grid;
  const context = canvas.getContext('2d');
  const image = context.createImageData(map.grid, map.grid);
  for (let i = 0; i < map.grid * map.grid; i++) {
    if (map.rgb) {
      for (let c = 0; c < 3; c++) image.data[i * 4 + c] = map.rgb[i * 3 + c] * 255;
    } else {
      const at = Math.round(normalise(map.values[i], range) * 255) * 3;
      for (let c = 0; c < 3; c++) image.data[i * 4 + c] = LUT[at + c];
    }
    image.data[i * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

export function formatValue(value) {
  if (value === 0) return '0';
  const size = Math.abs(value);
  if (size < 0.001) return value.toExponential(1);
  return value.toFixed(size >= 100 ? 0 : size >= 10 ? 1 : size >= 0.1 ? 2 : 4);
}
