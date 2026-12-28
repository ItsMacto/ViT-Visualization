import { uploadImage } from './api.js';
import { drawMarker } from './paint.js';
import { markedPoint, state, update } from './state.js';

const SIZE = 512;
const MARKER_SIZE = 28;

const thumbs = document.getElementById('thumbs');
const status = document.getElementById('image-status');
const reference = document.getElementById('reference');

let latest = null;

export function addImage({ id, url }) {
  const button = document.createElement('button');
  button.type = 'button';
  button.style.backgroundImage = `url(${url})`;
  button.ariaLabel = `Image ${thumbs.children.length + 1}`;
  button.ariaPressed = 'false';
  button.addEventListener('click', () => select(button, id, url));
  thumbs.append(button);
  return button;
}

async function select(button, id, url) {
  latest = button;
  const image = new Image();
  image.src = url;
  const loaded = await image.decode().then(() => true, () => false);
  if (latest !== button) return;
  if (!loaded) {
    status.textContent = 'This image could not be loaded.';
    return;
  }
  status.textContent = '';
  for (const thumb of thumbs.children) thumb.ariaPressed = String(thumb === button);
  const colour = toCanvas(image);
  update({ image: { id, colour, grey: toGrey(colour) }, pin: null });
}

function toCanvas(image) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext('2d');
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, SIZE, SIZE);
  return canvas;
}

function toGrey(colour) {
  const canvas = toCanvas(colour);
  const context = canvas.getContext('2d');
  const pixels = context.getImageData(0, 0, SIZE, SIZE);
  const { data } = pixels;
  for (let i = 0; i < data.length; i += 4) {
    const luminance = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
    // Black is lifted so the photo stays visible under the dark end of the colour scale.
    data.fill(70 + 0.72 * luminance, i, i + 3);
  }
  context.putImageData(pixels, 0, 0);
  return canvas;
}

export function drawReference() {
  const context = reference.getContext('2d');
  context.drawImage(state.image.colour, 0, 0);
  const point = markedPoint();
  if (!point) return;
  const corner = (position) => position * SIZE - MARKER_SIZE / 2;
  drawMarker(context, corner(point.x), corner(point.y), MARKER_SIZE);
}

async function upload(file) {
  if (!file) return;
  status.textContent = 'Uploading';
  try {
    const { image_id: id, url } = await uploadImage(file);
    addImage({ id, url }).click();
  } catch (error) {
    status.textContent = error.message;
  }
}

export function bindUpload() {
  document.getElementById('file').addEventListener('change', (event) => {
    upload(event.target.files[0]);
    event.target.value = '';
  });
  document.addEventListener('dragover', (event) => event.preventDefault());
  document.addEventListener('drop', (event) => {
    event.preventDefault();
    upload(event.dataTransfer.files[0]);
  });
}
