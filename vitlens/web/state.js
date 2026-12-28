export const state = {
  models: [],
  image: null,
  mode: 'all',
  openModel: null,
  head: null,
  strength: 0.7,
  sharedScale: false,
  hover: null,
  pin: null,
  settings: {
    all: { view: 'attention', depth: 1, clip: true },
    registers: { view: 'norms', depth: 1, clip: false },
  },
};

let refresh;
let frame = 0;

export const settings = () => state.settings[state.mode];
export const markedPoint = () => state.pin ?? state.hover;

export function onChange(callback) {
  refresh = callback;
}

export function update(changes) {
  Object.assign(state, changes);
  frame ||= requestAnimationFrame(() => {
    frame = 0;
    refresh();
  });
}

export function updateSettings(changes) {
  Object.assign(settings(), changes);
  update({});
}
