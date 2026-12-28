import { getModels, getSamples, uploadImage } from './api.js';
import { Panel } from './panel.js';
import { Strip } from './strip.js';
import { VIEWS, cellAt, describePanel, layerAt, mapParams, unsupported } from './views.js';

const REGISTER_PAIR = ['dinov2', 'dinov2_reg'];
const SIZE = 512;

const $ = (id) => document.getElementById(id);
const stage = $('stage');

const state = {
  models: [],
  image: null,
  mode: 'all',
  view: { all: 'attention', registers: 'norms' },
  open: null,
  depth: { all: 1, registers: 1 },
  head: null,
  strength: 0.7,
  shared: false,
  // The spikes are what the registers view is about, so it starts unclipped.
  clip: { all: true, registers: false },
  hover: null,
  pin: null,
};

/** What is on the stage: {panel, layer?, head?} where the overrides mark small multiples. */
let items = [];
let strips = [];
let frame = 0;

const currentView = () => state.view[state.mode];
const currentDepth = () => state.depth[state.mode];
const probe = () => state.pin ?? state.hover;

function shownModels() {
  if (state.open) return state.models.filter((model) => model.key === state.open);
  if (state.mode === 'registers') return state.models.filter((model) => REGISTER_PAIR.includes(model.key));
  return state.models;
}

function schedule() {
  frame ||= requestAnimationFrame(() => {
    frame = 0;
    refresh();
  });
}

/* Stage */

function makePanel(model, name, nameHint, onName) {
  return new Panel({
    model,
    name,
    nameHint,
    onName,
    onHover: (point) => {
      state.hover = point;
      schedule();
    },
    onPin: togglePin,
    onMap: applyRanges,
  });
}

/** With a grid, pinning the already pinned patch clears it. */
function togglePin(point, grid) {
  const same = grid && state.pin
    && JSON.stringify(cellAt(point, grid)) === JSON.stringify(cellAt(state.pin, grid));
  state.pin = same ? null : point;
  schedule();
}

function setOpen(key) {
  state.open = key;
  build();
}

function build() {
  for (const { panel } of items) panel.destroy();
  strips = [];
  items = [];
  stage.className = state.open ? 'open' : state.mode;
  const models = shownModels();
  if (!models.length) {
    showNotice('The server does not list the two DINOv2 models needed for this comparison.');
    return;
  }

  items = models.map((model) => ({
    panel: makePanel(model, model.name, state.open ? 'Back to all panels' : 'Enlarge', () => setOpen(state.open ? null : model.key)),
  }));
  stage.replaceChildren(...items.map(({ panel }) => panel.element));
  if (state.open) stage.append(buildMultiples(models[0]));
  else if (state.mode === 'registers') {
    strips = items.map(({ panel }) => new Strip(panel));
    strips.forEach((strip, i) => items[i].panel.element.append(strip.element));
  }
  buildHeads();
  refresh();
}

function buildMultiples(model) {
  const section = document.createElement('section');
  const { usesHead, usesLayer } = VIEWS[currentView()];
  if ((!usesHead && !usesLayer) || unsupported(currentView(), model, null)) return section;

  const heading = document.createElement('h3');
  heading.textContent = usesHead ? 'Every head in this layer' : 'Every layer';
  const grid = document.createElement('div');
  grid.className = 'multiples';
  const count = usesHead ? model.heads : model.layers;
  for (let i = 0; i < count; i++) {
    const item = usesHead ? { head: i } : { layer: i };
    const select = () => {
      if (usesHead) state.head = state.head === i ? null : i;
      else state.depth[state.mode] = i / (model.layers - 1);
      schedule();
    };
    item.panel = makePanel(model, `${usesHead ? 'Head' : 'Layer'} ${i + 1}`, 'Show large', select);
    items.push(item);
    grid.append(item.panel.element);
  }
  section.append(heading, grid);
  return section;
}

function showNotice(text, retry) {
  const notice = document.createElement('div');
  notice.className = 'notice';
  const message = document.createElement('p');
  message.textContent = text;
  notice.append(message);
  if (retry) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Try again';
    button.addEventListener('click', retry);
    notice.append(button);
  }
  stage.replaceChildren(notice);
}

function union(ranges) {
  return { min: Math.min(...ranges.map((r) => r.min)), max: Math.max(...ranges.map((r) => r.max)) };
}

function applyRanges() {
  const loaded = items.map(({ panel }) => panel).filter((panel) => panel.map?.values);
  const shared = state.shared && loaded.length ? union(loaded.map((panel) => panel.range)) : null;
  for (const { panel } of items) {
    if (shared?.min === panel.sharedRange?.min && shared?.max === panel.sharedRange?.max) continue;
    panel.sharedRange = shared;
    panel.draw();
  }
  const full = loaded.length ? union(loaded.map((panel) => panel.fullRange)) : null;
  for (const strip of strips) strip.draw(full);
}

function refresh() {
  syncControls();
  if (!state.image) return;
  const view = currentView();
  for (const { panel, ...own } of items) {
    const { model } = panel;
    const layer = own.layer ?? layerAt(model, currentDepth());
    const head = own.head ?? state.head;
    const isMultiple = own.layer !== undefined || own.head !== undefined;
    if (isMultiple) {
      const selected = own.head !== undefined ? own.head === state.head : own.layer === layerAt(model, currentDepth());
      panel.element.classList.toggle('selected', selected);
    }
    panel.update({
      backdrop: state.image.grey,
      strength: state.strength,
      clip: state.clip[state.mode],
      probe: probe(),
      view,
      reason: unsupported(view, model, head),
      params: mapParams({ view, model, imageId: state.image.id, layer, head, probe: probe() }),
      meta: isMultiple ? '' : describePanel(view, model, layer, probe()),
    });
  }
  applyRanges();
  drawReference();
}

/* Controls */

function radio(group, value, label, checked, onChange) {
  const wrapper = document.createElement('label');
  const input = document.createElement('input');
  Object.assign(input, { type: 'radio', name: group, value, checked });
  input.addEventListener('change', onChange);
  const text = document.createElement('span');
  text.textContent = label;
  wrapper.append(input, text);
  return wrapper;
}

function buildViews() {
  document.querySelector('#views .options').replaceChildren(
    ...Object.entries(VIEWS).map(([key, { label }]) => radio('view', key, label, false, () => {
      state.view[state.mode] = key;
      if (state.open) build();
      else schedule();
    })),
  );
}

function buildHeads() {
  const count = Math.max(...shownModels().map((model) => model.heads));
  if (state.head !== null && state.head >= count) state.head = null;
  const choices = [null, ...Array(count).keys()];
  document.querySelector('#heads .options').replaceChildren(
    ...choices.map((head) => radio('head', String(head), head === null ? 'Mean' : head + 1, false, () => {
      state.head = head;
      schedule();
    })),
  );
}

function check(group, value) {
  const input = document.querySelector(`input[name="${group}"][value="${value}"]`);
  if (!input || input.checked) return;
  input.checked = true;
  const label = input.parentElement;
  const row = label.parentElement;
  row.scrollLeft = label.offsetLeft - (row.clientWidth - label.offsetWidth) / 2;
}

function syncControls() {
  const view = VIEWS[currentView()];
  const steps = Number($('depth').max);
  $('title').textContent = view.title(probe());
  $('note').textContent = view.note;
  $('unpin').hidden = !state.pin;
  check('view', currentView());
  check('head', String(state.head));
  $('heads').disabled = !view.usesHead;
  $('depth').disabled = !view.usesLayer;
  $('depth').value = Math.round(currentDepth() * steps);
  $('depth-value').textContent = view.usesLayer ? `${Math.round(currentDepth() * 100)}%` : 'All layers';
  $('strength').value = state.strength * 100;
  $('strength-value').textContent = `${Math.round(state.strength * 100)}%`;
  $('clip').checked = state.clip[state.mode];
  $('clip').disabled = $('shared').disabled = currentView() === 'pca';
  stage.classList.toggle('clipping', state.clip[state.mode]);
  for (const button of document.querySelectorAll('[data-mode]')) {
    button.setAttribute('aria-pressed', String(!state.open && button.dataset.mode === state.mode));
  }
}

function bindControls() {
  $('depth').addEventListener('input', (event) => {
    state.depth[state.mode] = event.target.value / event.target.max;
    schedule();
  });
  $('strength').addEventListener('input', (event) => {
    state.strength = event.target.value / 100;
    schedule();
  });
  $('clip').addEventListener('change', (event) => {
    state.clip[state.mode] = event.target.checked;
    schedule();
  });
  $('shared').addEventListener('change', (event) => {
    state.shared = event.target.checked;
    schedule();
  });
  $('unpin').addEventListener('click', () => {
    state.pin = null;
    schedule();
  });
  for (const button of document.querySelectorAll('[data-mode]')) {
    button.addEventListener('click', () => {
      state.mode = button.dataset.mode;
      setOpen(null);
    });
  }
  // Leaving the stage, rather than a panel, keeps the maps steady across the gaps.
  stage.addEventListener('pointerleave', () => {
    state.hover = null;
    schedule();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (state.pin) {
      state.pin = null;
      schedule();
    } else if (state.open) setOpen(null);
  });
  document.querySelector('.controls').addEventListener('submit', (event) => event.preventDefault());
}

/* Images */

/** The server already crops images square, so they only need scaling here. */
function toCanvas(image, filter) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const context = canvas.getContext('2d', { willReadFrequently: Boolean(filter) });
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, SIZE, SIZE);
  if (filter) {
    const pixels = context.getImageData(0, 0, SIZE, SIZE);
    filter(pixels.data);
    context.putImageData(pixels, 0, 0);
  }
  return canvas;
}

/** Grey, so all colour comes from the map, and lifted so the photo shows through low values. */
function toGrey(data) {
  for (let i = 0; i < data.length; i += 4) {
    data[i] = data[i + 1] = data[i + 2] = 70 + 0.72 * (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]);
  }
}

function setStatus(text) {
  $('image-status').textContent = text;
}

async function selectImage(entry) {
  state.selecting = entry;
  const element = new Image();
  element.src = entry.url;
  try {
    await element.decode();
  } catch {
    if (state.selecting === entry) setStatus('This image could not be loaded. Choose another one.');
    return;
  }
  if (state.selecting !== entry) return;
  setStatus('');
  state.image = { id: entry.id, colour: toCanvas(element), grey: toCanvas(element, toGrey) };
  state.pin = null;
  for (const button of $('thumbs').children) {
    button.setAttribute('aria-pressed', String(button.dataset.id === entry.id));
  }
  schedule();
}

function addImage(entry) {
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.id = entry.id;
  button.style.backgroundImage = `url(${JSON.stringify(entry.url)})`;
  button.setAttribute('aria-label', `Image ${$('thumbs').children.length + 1}`);
  button.setAttribute('aria-pressed', 'false');
  button.addEventListener('click', () => selectImage(entry));
  $('thumbs').append(button);
}

async function upload(file) {
  if (!file) return;
  setStatus('Uploading');
  try {
    const { image_id: id, url } = await uploadImage(file);
    addImage({ id, url });
    await selectImage({ id, url });
  } catch (error) {
    setStatus(error.message);
  }
}

function bindUpload() {
  $('file').addEventListener('change', (event) => {
    upload(event.target.files[0]);
    event.target.value = '';
  });
  document.addEventListener('dragover', (event) => event.preventDefault());
  document.addEventListener('drop', (event) => {
    event.preventDefault();
    upload(event.dataTransfer.files[0]);
  });
}

function drawReference() {
  const context = $('reference').getContext('2d');
  context.drawImage(state.image.colour, 0, 0);
  const point = probe();
  if (!point) return;
  context.lineWidth = 6;
  context.strokeStyle = '#000';
  context.strokeRect(point.x * SIZE - 14, point.y * SIZE - 14, 28, 28);
  context.lineWidth = 3;
  context.strokeStyle = '#1fe0f5';
  context.strokeRect(point.x * SIZE - 14, point.y * SIZE - 14, 28, 28);
}

async function start() {
  stage.setAttribute('aria-busy', 'true');
  try {
    const [models, samples] = await Promise.all([getModels(), getSamples()]);
    state.models = models;
    const lastLayer = Math.max(...models.map((model) => model.layers)) - 1;
    $('depth').max = lastLayer;
    // DINOv2's norm outliers show after the second-to-last block and vanish after the last.
    state.depth.registers = (lastLayer - 1) / lastLayer;
    $('thumbs').replaceChildren();
    samples.forEach(addImage);
    for (const element of document.querySelectorAll('.controls, .upload, main > header')) element.hidden = false;
    build();
    if (samples.length) await selectImage(samples[0]);
    else setStatus('Upload an image to begin.');
  } catch (error) {
    showNotice(error.message, start);
  } finally {
    stage.removeAttribute('aria-busy');
  }
}

buildViews();
bindControls();
bindUpload();
start();
