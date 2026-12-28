const CENTRE = { x: 0.5, y: 0.5 };
const GRADIENT_VIEWS = ['legrad', 'grad_rollout'];

export const VIEWS = {
  attention: {
    label: 'Attention',
    usesLayer: true,
    usesHead: true,
    title: (probe) => (probe ? 'Attention from the marked patch' : 'Attention from the CLS token'),
    note: 'Hover a patch to see where it looks, click to pin it. With no patch marked, this is where the CLS token looks.',
  },
  rollout: {
    label: 'Rollout',
    title: () => 'Attention rollout',
    note: 'Attention multiplied through every layer, keeping the residual connection. Combines all layers and heads.',
  },
  legrad: {
    label: 'LeGrad',
    title: () => 'LeGrad',
    note: 'How much more attention on each patch would raise the score of the top predicted class. Combines all layers and heads.',
  },
  grad_rollout: {
    label: 'Grad rollout',
    title: () => 'Gradient-weighted rollout',
    note: 'Rollout with each attention weight scaled by its gradient for the top predicted class. Combines all layers and heads.',
  },
  similarity: {
    label: 'Similarity',
    usesLayer: true,
    title: (probe) => (probe ? 'Similarity to the marked patch' : 'Similarity to the centre patch'),
    note: 'Cosine similarity between patch tokens. Hover to compare from another patch.',
  },
  norms: {
    label: 'Norms',
    usesLayer: true,
    title: () => 'Patch token norms',
    note: 'The length of each patch token. Isolated bright patches can be high-norm artifacts, which registers are meant to absorb.',
  },
  pca: {
    label: 'PCA colours',
    usesLayer: true,
    title: () => 'PCA colours',
    note: 'The first three principal components of the patch tokens as red, green and blue. Colours can be compared within a panel, not between panels.',
  },
};

export const layerAt = (model, depth) => Math.round(depth * (model.layers - 1));

export const cellAt = ({ x, y }, grid) => ({
  row: Math.min(grid - 1, Math.floor(y * grid)),
  col: Math.min(grid - 1, Math.floor(x * grid)),
});

/** Why a model cannot show a view, or null if it can. */
export function unsupported(view, model, head) {
  if (GRADIENT_VIEWS.includes(view) && !model.has_classifier) {
    return `${VIEWS[view].label} needs a class score, and this model has no classifier.`;
  }
  if (VIEWS[view].usesHead && head !== null && head >= model.heads) {
    return `There is no head ${head + 1}. This model has ${model.heads}.`;
  }
  return null;
}

/** Which layers a panel shows, and whether it averages patches for want of a CLS token. */
export function describePanel(view, model, layer, probe) {
  const layers = VIEWS[view].usesLayer ? `Layer ${layer + 1} of ${model.layers}` : 'All layers';
  const averaged = !model.has_cls && (view === 'rollout' || (view === 'attention' && !probe));
  return averaged ? `${layers}, patch mean` : layers;
}

/** Query for GET /api/map. `layer` is zero-based; `head` null means the mean over heads. */
export function mapParams({ view, model, imageId, layer, head, probe }) {
  const params = { image_id: imageId, model: model.key, kind: view };
  if (VIEWS[view].usesLayer) params.layer = layer;
  if (VIEWS[view].usesHead && head !== null) params.head = head;
  if (view === 'attention' && probe) {
    Object.assign(params, { kind: 'patch_attention' }, cellAt(probe, model.grid));
  }
  if (view === 'similarity') Object.assign(params, cellAt(probe ?? CENTRE, model.grid));
  return params;
}
