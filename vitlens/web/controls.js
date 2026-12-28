import { markedPoint, settings, state, update, updateSettings } from './state.js';
import { VIEWS } from './views.js';

const $ = (id) => document.getElementById(id);
const modeButtons = document.querySelectorAll('[data-mode]');
const percent = (fraction) => `${Math.round(fraction * 100)}%`;

function fillRadios(fieldset, choices, onChoose) {
  const labels = choices.map(({ value, text }) => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'radio';
    input.name = fieldset.id;
    input.value = String(value);
    input.addEventListener('change', () => onChoose(value));
    const span = document.createElement('span');
    span.textContent = text;
    label.append(input, span);
    return label;
  });
  fieldset.querySelector('.options').replaceChildren(...labels);
}

function checkRadio(fieldset, value) {
  const input = fieldset.querySelector(`input[value="${value}"]`);
  if (input.checked) return;
  input.checked = true;
  const label = input.parentElement;
  const row = label.parentElement;
  row.scrollLeft = label.offsetLeft - (row.clientWidth - label.offsetWidth) / 2;
}

export function showHeads(count) {
  if (state.head >= count) state.head = null;
  const heads = Array.from({ length: count }, (_, head) => ({ value: head, text: head + 1 }));
  fillRadios($('heads'), [{ value: null, text: 'Mean' }, ...heads], (head) => update({ head }));
}

export function bindControls() {
  const views = Object.entries(VIEWS).map(([value, { label }]) => ({ value, text: label }));
  fillRadios($('views'), views, (view) => updateSettings({ view }));
  $('depth').max = Math.max(...state.models.map((model) => model.layers)) - 1;
  $('depth').addEventListener('input', ({ target }) => updateSettings({ depth: target.value / target.max }));
  $('strength').addEventListener('input', ({ target }) => update({ strength: target.value / 100 }));
  $('clip').addEventListener('change', ({ target }) => updateSettings({ clip: target.checked }));
  $('shared').addEventListener('change', ({ target }) => update({ sharedScale: target.checked }));
  $('unpin').addEventListener('click', () => update({ pin: null }));
  for (const button of modeButtons) {
    button.addEventListener('click', () => update({ mode: button.dataset.mode, openModel: null }));
  }
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    update(state.pin ? { pin: null } : { openModel: null });
  });
}

export function syncControls() {
  const { view: name, depth, clip } = settings();
  const view = VIEWS[name];
  const hasScale = name !== 'pca';
  $('title').textContent = view.title(markedPoint());
  $('note').textContent = view.note;
  $('unpin').hidden = !state.pin;
  checkRadio($('views'), name);
  checkRadio($('heads'), state.head);
  $('heads').disabled = !view.usesHead;
  $('depth').disabled = !view.usesLayer;
  $('depth').value = Math.round(depth * $('depth').max);
  $('depth-value').textContent = view.usesLayer ? percent(depth) : 'All layers';
  $('strength').value = state.strength * 100;
  $('strength-value').textContent = percent(state.strength);
  $('clip').checked = clip;
  $('clip').disabled = !hasScale;
  $('shared').disabled = !hasScale;
  for (const button of modeButtons) {
    button.ariaPressed = String(!state.openModel && button.dataset.mode === state.mode);
  }
}
