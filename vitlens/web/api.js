const CACHE_LIMIT = 2000;
const maps = new Map();

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('The server is not responding.');
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.detail ?? `Server error ${response.status}`);
  return body;
}

export const getModels = () => request('/api/models');
export const getSamples = () => request('/api/samples');

export function uploadImage(file) {
  const body = new FormData();
  body.append('file', file);
  return request('/api/images', { method: 'POST', body });
}

const mapUrl = (params) => `/api/map?${new URLSearchParams(params)}`;

export const cachedMap = (params) => maps.get(mapUrl(params));

export async function getMap(params, signal) {
  const url = mapUrl(params);
  const { grid, values, rgb } = await request(url, { signal });
  const map = { grid, values: values?.flat(), rgb: rgb?.flat(2) };
  if (maps.size >= CACHE_LIMIT) maps.delete(maps.keys().next().value);
  maps.set(url, map);
  return map;
}
