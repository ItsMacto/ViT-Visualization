const CENTRE = { x: 0.5, y: 0.5 };

export const VIEWS = {
  attention: {
    label: 'Attention',
    title: (point) => `Attention from the ${point ? 'marked patch' : 'CLS token'}`,
    note: 'Hover a patch to see where it looks. Click to pin it.',
    usesLayer: true,
    usesHead: true,
  },
  rollout: {
    label: 'Rollout',
    title: () => 'Attention rollout',
    note: 'Attention multiplied through all layers.',
  },
  legrad: {
    label: 'LeGrad',
    title: () => 'LeGrad',
    note: 'Where more attention would raise the top class score.',
    needsClassifier: true,
  },
  grad_rollout: {
    label: 'Grad rollout',
    title: () => 'Gradient-weighted rollout',
    note: 'Rollout weighted by the gradient of the top class score.',
    needsClassifier: true,
  },
  similarity: {
    label: 'Similarity',
    title: (point) => `Similarity to the ${point ? 'marked' : 'centre'} patch`,
    note: 'Cosine similarity between patch tokens.',
    usesLayer: true,
  },
  norms: {
    label: 'Norms',
    title: () => 'Patch token norms',
    note: 'The length of each patch token.',
    usesLayer: true,
  },
  pca: {
    label: 'PCA colours',
    title: () => 'PCA colours',
    note: 'Three principal components as red, green and blue. Colours do not match across panels.',
    usesLayer: true,
  },
};

export const layerAt = (model, depth) => Math.round(depth * (model.layers - 1));

export const cellAt = ({ x, y }, grid) => ({ row: Math.floor(y * grid), col: Math.floor(x * grid) });

export function unsupported(view, model, head) {
  if (VIEWS[view].needsClassifier && !model.has_classifier) {
    return 'This view needs a classifier, and this model has none.';
  }
  if (VIEWS[view].usesHead && head >= model.heads) {
    return `This model has only ${model.heads} heads.`;
  }
  return null;
}

export function caption(view, model, layer, point) {
  const layers = VIEWS[view].usesLayer ? `Layer ${layer + 1} of ${model.layers}` : 'All layers';
  const readsCls = view === 'rollout' || (view === 'attention' && !point);
  return readsCls && !model.has_cls ? `${layers}, patch mean` : layers;
}

/** The query for GET /api/map. A null head means the mean over heads. */
export function mapParams({ view, model, imageId, layer, head, point }) {
  const params = { image_id: imageId, model: model.key, kind: view };
  if (VIEWS[view].usesLayer) params.layer = layer;
  if (VIEWS[view].usesHead && head !== null) params.head = head;
  if (view === 'attention' && point) {
    Object.assign(params, { kind: 'patch_attention' }, cellAt(point, model.grid));
  }
  if (view === 'similarity') Object.assign(params, cellAt(point ?? CENTRE, model.grid));
  return params;
}
