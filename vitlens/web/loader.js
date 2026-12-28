import { cachedMap, getMap } from './api.js';

const withoutPatch = ({ row, col, ...rest }) => JSON.stringify(rest);

/** Loads the maps of one panel and reports only the latest one asked for. */
export class MapLoader {
  constructor({ onMap, onError, onBusy }) {
    this.onMap = onMap;
    this.onError = onError;
    this.onBusy = onBusy;
    this.wanted = null;
    this.running = null;
  }

  load(params) {
    if (JSON.stringify(params) === JSON.stringify(this.wanted)) return;
    this.wanted = params;
    const map = cachedMap(params);
    if (map) {
      this.stop();
      this.onMap(map);
      return;
    }
    // Aborting on every move would starve the map when the pointer outruns the server,
    // so while only the patch changes, the running request finishes first.
    if (this.running && withoutPatch(this.running.params) === withoutPatch(params)) return;
    this.start();
  }

  cancel() {
    this.stop();
    this.wanted = null;
  }

  async start() {
    this.stop();
    const params = this.wanted;
    const job = { params, controller: new AbortController() };
    this.running = job;
    this.onBusy(true);
    try {
      const map = await getMap(params, job.controller.signal);
      if (this.running !== job) return;
      this.stop();
      this.onMap(map);
      if (this.wanted !== params) this.start();
    } catch (error) {
      if (this.running !== job) return;
      this.stop();
      this.onError(error);
    }
  }

  stop() {
    this.running?.controller.abort();
    this.running = null;
    this.onBusy(false);
  }
}
