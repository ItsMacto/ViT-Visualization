import { getModels, getSamples } from './api.js';
import { union } from './colormap.js';
import { bindControls, showHeads, syncControls } from './controls.js';
import { addImage, bindUpload, drawReference } from './images.js';
import { Panel } from './panel.js';
import { markedPoint, onChange, settings, state, update, updateSettings } from './state.js';
import { Strip } from './strip.js';
import { VIEWS, caption, layerAt, mapParams, unsupported } from './views.js';

const REGISTER_PAIR = ['dinov2', 'dinov2_reg'];

const stage = document.getElementById('stage');

let mainPanels = [];
let multiples = [];
let strips = [];
let layout = null;

const allPanels = () => [...mainPanels, ...multiples.map(({ panel }) => panel)];

function shownModels() {
  if (state.openModel) return [state.openModel];
  if (state.mode === 'all') return state.models;
  return state.models.filter((model) => REGISTER_PAIR.includes(model.key));
}

function makePanel(model, name, nameHint, onName) {
  return new Panel({
    model,
    name,
    nameHint,
    onName,
    onHover: (hover) => update({ hover }),
    onPin: (pin) => update({ pin }),
    onMap: drawScales,
  });
}

function buildStage() {
  for (const panel of allPanels()) panel.destroy();
  const models = shownModels();
  mainPanels = models.map((model) => (state.openModel
    ? makePanel(model, model.name, 'Back to all panels', () => update({ openModel: null }))
    : makePanel(model, model.name, 'Enlarge', () => update({ openModel: model }))));
  multiples = state.openModel ? makeMultiples(state.openModel) : [];
  strips = state.mode === 'registers' && !state.openModel ? mainPanels.map((panel) => new Strip(panel)) : [];

  stage.className = state.openModel ? 'open' : state.mode;
  stage.replaceChildren(...mainPanels.map((panel) => panel.element));
  strips.forEach((strip) => strip.panel.element.append(strip.element));
  if (multiples.length) stage.append(multiplesSection());
  showHeads(Math.max(...models.map((model) => model.heads)));
}

/** Small panels for every head of the current layer, or every layer if the view has no heads. */
function makeMultiples(model) {
  const { usesHead, usesLayer } = VIEWS[settings().view];
  if (usesHead) {
    return Array.from({ length: model.heads }, (_, head) => ({
      head,
      panel: makePanel(model, `Head ${head + 1}`, 'Show large', () => update({ head })),
    }));
  }
  if (usesLayer) {
    return Array.from({ length: model.layers }, (_, layer) => ({
      layer,
      panel: makePanel(model, `Layer ${layer + 1}`, 'Show large', () => updateSettings({ depth: layer / (model.layers - 1) })),
    }));
  }
  return [];
}

function multiplesSection() {
  const section = document.createElement('section');
  const heading = document.createElement('h3');
  heading.textContent = VIEWS[settings().view].usesHead ? 'Every head in this layer' : 'Every layer';
  const grid = document.createElement('div');
  grid.className = 'multiples';
  grid.append(...multiples.map(({ panel }) => panel.element));
  section.append(heading, grid);
  return section;
}

function drawScales() {
  const panels = allPanels().filter((panel) => panel.map?.values);
  if (!panels.length) return;
  const shared = state.sharedScale ? union(panels.map((panel) => panel.ownRange)) : null;
  for (const panel of panels) {
    if (JSON.stringify(shared) === JSON.stringify(panel.sharedRange)) continue;
    panel.sharedRange = shared;
    panel.draw();
  }
  const axis = union(panels.map((panel) => panel.fullRange));
  for (const strip of strips) strip.draw(axis);
}

function updatePanel(panel, layer, head, text) {
  const { view, clip } = settings();
  const { model } = panel;
  const point = markedPoint();
  panel.update({
    backdrop: state.image.grey,
    view,
    params: mapParams({ view, model, imageId: state.image.id, layer, head, point }),
    unavailable: unsupported(view, model, head),
    caption: text ?? caption(view, model, layer, point),
    point,
    strength: state.strength,
    clip,
  });
}

function refresh() {
  const { view, depth, clip } = settings();
  const wantedLayout = [state.mode, state.openModel?.key, state.openModel && view].join();
  if (layout !== wantedLayout) {
    layout = wantedLayout;
    buildStage();
  }
  syncControls();
  if (!state.image) return;
  drawReference();
  stage.classList.toggle('clipping', clip);
  for (const panel of mainPanels) updatePanel(panel, layerAt(panel.model, depth), state.head);
  for (const { panel, head = state.head, layer = layerAt(panel.model, depth) } of multiples) {
    updatePanel(panel, layer, head, '');
    const selected = head === state.head && layer === layerAt(panel.model, depth);
    panel.element.classList.toggle('selected', selected);
  }
  drawScales();
}

function showStartError(error) {
  const message = document.createElement('p');
  message.textContent = error.message;
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'Try again';
  button.addEventListener('click', start);
  const notice = document.createElement('div');
  notice.className = 'notice';
  notice.append(message, button);
  stage.replaceChildren(notice);
}

async function start() {
  let samples;
  try {
    [state.models, samples] = await Promise.all([getModels(), getSamples()]);
  } catch (error) {
    showStartError(error);
    return;
  }
  // DINOv2's norm outliers show after the second-to-last block and vanish after the last.
  const { layers } = state.models.find((model) => model.key === REGISTER_PAIR[0]);
  state.settings.registers.depth = (layers - 2) / (layers - 1);

  onChange(refresh);
  bindControls();
  bindUpload();
  // Leaving the stage, not a panel, clears the hover, so crossing a gap does not flicker.
  stage.addEventListener('pointerleave', () => update({ hover: null }));
  const [first] = samples.map(addImage);
  first.click();
  update({});
  for (const element of document.querySelectorAll('[data-ready]')) element.hidden = false;
}

start();
