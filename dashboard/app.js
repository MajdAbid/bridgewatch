const $ = (id) => document.getElementById(id);
const YEARS = Array.from({ length: 11 }, (_, i) => 2016 + i);
const KINDS = [
  { id: 'active', label: 'Work under way', color: '#f47b20' },
  { id: 'recent', label: 'May have just started', color: '#ffcd00' },
  { id: 'done', label: 'Work seen, now finished', color: '#ffffff' },
  { id: 'unclear', label: 'Some change, dates unclear', color: '#9fc3e0' },
  { id: 'none', label: 'No work seen', color: '#6d7573' },
];
const KIND = Object.fromEntries(KINDS.map((k) => [k.id, k]));
const GROUP = { 'Tristate bridge': 'NY/NJ/CT/PA bridge', 'Flagship project': 'Reference project' };
const ON = 0.5; // activity probability above which a year counts as worked
const PAGE = 40;

const kindOf = (s) => s.status === 'active now' ? 'active' : s.status === 'started recently' ? 'recent' : s.status === 'completed' ? 'done' : s.band === 'quiet' ? 'none' : 'unclear';
const img = (s, name) => `images/${encodeURIComponent(s.site)}/${name}.webp`;
const day = (d) => new Date(d + 'T12:00').toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const dot = (k) => { const i = el('i', { className: 'dot' }); i.style.setProperty('--c', KIND[k].color); return i; };

let sites = [], byId = new Map(), shown = [], limit = PAGE, picked = null, map;
const off = new Set(['none']);

async function start() {
  try {
    sites = await fetch('data/sites.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); });
  } catch (e) {
    $('count').textContent = 'The site list did not load. Check your connection and reload the page.';
    return;
  }
  sites.forEach((s) => { s.group = GROUP[s.group] || s.group; s.k = kindOf(s); if (!/^\d{4}/.test(s.end)) s.end = ''; if (!/^\d{4}/.test(s.start)) s.start = ''; if (s.name.split('(').length > s.name.split(')').length) s.name += ')'; });
  const rank = { active: 0, recent: 1, done: 2, unclear: 3, none: 4 };
  sites.sort((a, b) => (b.group === 'Reference project') - (a.group === 'Reference project') || rank[a.k] - rank[b.k] || b.score - a.score);
  byId = new Map(sites.map((s) => [s.site, s]));
  buildLegend();
  buildMap();
  filter();
  route();
}

// ---------- list and filters
function buildLegend() {
  for (const k of KINDS) {
    const box = el('input', { type: 'checkbox', checked: !off.has(k.id) });
    box.addEventListener('change', () => { box.checked ? off.delete(k.id) : off.add(k.id); filter(); });
    $('legend').append(el('label', {}, box, dot(k.id), el('span', { textContent: k.label }), el('span', { className: 'n', id: 'n-' + k.id })));
  }
}

function filter() {
  const words = $('q').value.trim().toLowerCase().split(/\s+/).filter(Boolean), g = $('group').value;
  const base = sites.filter((s) => (!g || s.group === g) && words.every((w) => (w.length === 2 && STATES.has(w.toUpperCase()) ? s.state === w.toUpperCase() : `${s.name} ${s.state} ${STATES.get(s.state) || ''} ${s.site}`.toLowerCase().includes(w))));
  for (const k of KINDS) $('n-' + k.id).textContent = base.filter((s) => s.k === k.id).length.toLocaleString('en-US');
  shown = base.filter((s) => !off.has(s.k));
  limit = PAGE;
  drawList();
  drawDots();
}

function drawList() {
  $('count').textContent = shown.length ? `${shown.length.toLocaleString('en-US')} ${shown.length === 1 ? 'site' : 'sites'}` : 'No sites match. Tick more boxes or clear the search.';
  $('list').replaceChildren(...shown.slice(0, limit).map((s) => {
    const pic = s.naip_last ? el('img', { src: img(s, 'naip_b'), alt: '', loading: 'lazy', width: 64, height: 64 }) : el('div', { className: 'noimg' });
    const b = el('button', { type: 'button' }, pic, el('div', {}, el('b', { textContent: s.name }), el('span', {}, dot(s.k), `${KIND[s.k].label}${s.state ? ', ' + s.state : ''}`)));
    b.addEventListener('click', () => { location.hash = s.site; });
    return el('li', {}, b);
  }));
  $('more').hidden = shown.length <= limit;
}

// ---------- map
function buildMap() {
  map = new maplibregl.Map({
    container: 'map', minZoom: 2.5, maxZoom: 17.4, dragRotate: false, attributionControl: false,
    bounds: [[-125, 24.5], [-66.5, 49.6]], fitBoundsOptions: { padding: 24 },
    style: { version: 8, sources: { usgs: { type: 'raster', tileSize: 256, maxzoom: 16, tiles: ['https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}'], attribution: 'Imagery: <a href="https://www.usgs.gov/programs/national-geospatial-program/national-map">USGS The National Map</a>' } },
      layers: [{ id: 'bg', type: 'background', paint: { 'background-color': '#24302f' } },
        { id: 'usgs', type: 'raster', source: 'usgs', paint: { 'raster-saturation': ['interpolate', ['linear'], ['zoom'], 5, -0.45, 12, 0], 'raster-brightness-max': ['interpolate', ['linear'], ['zoom'], 5, 0.72, 12, 1] } }] },
  });
  map.touchZoomRotate.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
  map.addControl(new maplibregl.ScaleControl({ unit: 'imperial' }), 'bottom-left');
  map.addControl(new maplibregl.AttributionControl({ compact: false }), 'bottom-right');
  map.on('load', async () => {
    map.addSource('sites', { type: 'geojson', data: geo() });
    map.addLayer({ id: 'dots', type: 'circle', source: 'sites', paint: {
      'circle-color': ['match', ['get', 'k'], ...KINDS.flatMap((k) => [k.id, k.color]), '#fff'],
      'circle-radius': ['interpolate', ['linear'], ['zoom'], 3, ['case', ['get', 'big'], 5, 3.2], 8, ['case', ['get', 'big'], 9, 6.5], 13, 10, 14.5, 0],
      'circle-stroke-color': '#1a1a1a', 'circle-stroke-width': ['interpolate', ['linear'], ['zoom'], 3, 0.8, 8, 1.6, 14.4, 1.6, 14.5, 0] },
      layout: { 'circle-sort-key': ['get', 'z'] } });
    const tip = new maplibregl.Popup({ closeButton: false, closeOnClick: false, className: 'tip', offset: 10, maxWidth: '280px' });
    map.on('mousemove', 'dots', (e) => {
      const s = byId.get(e.features[0].properties.id);
      map.getCanvas().style.cursor = 'pointer';
      tip.setLngLat([s.lon, s.lat]).setDOMContent(el('div', {}, s.name, el('small', { textContent: KIND[s.k].label }))).addTo(map);
    });
    map.on('mouseleave', 'dots', () => { map.getCanvas().style.cursor = ''; tip.remove(); });
    map.on('click', 'dots', (e) => { tip.remove(); location.hash = e.features[0].properties.id; });
    drawPicked();
    try {
      const t = await fetch('https://cdn.jsdelivr.net/npm/us-atlas@3.0.1/states-10m.json').then((r) => r.json());
      map.addSource('states', { type: 'geojson', data: topojson.mesh(t, t.objects.states) });
      map.addLayer({ id: 'states', type: 'line', source: 'states', paint: { 'line-color': '#fff', 'line-opacity': ['interpolate', ['linear'], ['zoom'], 3, 0.55, 10, 0.2], 'line-width': 0.8 } }, 'dots');
    } catch (e) { /* borders are a nicety; the map works without them */ }
  });
}
const Z = { none: 0, unclear: 1, done: 2, recent: 3, active: 4 };
const geo = () => ({ type: 'FeatureCollection', features: shown.map((s) => ({ type: 'Feature', geometry: { type: 'Point', coordinates: [s.lon, s.lat] }, properties: { id: s.site, k: s.k, z: Z[s.k], big: s.group === 'Reference project' } })) });
const drawDots = () => map?.getSource('sites')?.setData(geo());

function drawPicked() { // the 400 m square the score is computed on
  if (!map?.getSource('sites')) return; // called again once the map has loaded
  const s = picked, data = { type: 'FeatureCollection', features: [] };
  if (s) {
    const dy = 200 / 111320, dx = dy / Math.cos(s.lat * Math.PI / 180);
    data.features.push({ type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]].map(([a, b]) => [s.lon + a * dx, s.lat + b * dy])] } });
  }
  if (map.getSource('picked')) map.getSource('picked').setData(data);
  else {
    map.addSource('picked', { type: 'geojson', data });
    map.addLayer({ id: 'picked', type: 'line', source: 'picked', paint: { 'line-color': '#ffcd00', 'line-width': 3 } });
  }
}

// ---------- one site
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
function route() {
  let id = location.hash.slice(1);
  try { id = decodeURIComponent(id); } catch (e) { /* malformed link: show the list */ }
  const s = byId.get(id);
  const had = picked;
  picked = s || null;
  $('browse').hidden = !!s;
  $('site').hidden = !s;
  drawPicked();
  if (!s) {
    document.title = 'Bridgewatch: bridge construction seen from space';
    if (had) map.flyTo({ center: [had.lon, had.lat], zoom: 6, animate: !still, duration: 1200 });
    return;
  }
  document.title = `${s.name} | Bridgewatch`;
  drawSite(s);
  $('panel').scrollTop = 0;
  if (innerWidth <= 800) scrollTo(0, 0);
  $('s-name').focus({ preventScroll: true });
  map.flyTo({ center: [s.lon, s.lat], zoom: 15.6, animate: !still, duration: 1800 });
}

function verdict(s) {
  const span = s.onset_est ? (s.finish_est && s.finish_est !== s.onset_est ? `from ${s.onset_est} to ${s.finish_est}` : `in ${s.onset_est}`) : '';
  const sure = s.band === 'likely' ? '' : s.band === 'watch' ? ' The signal is weak, so check the photos.' : ' The signal is very weak, so this may be nothing.';
  return { active: `Work looks to be under way${s.onset_est ? `, and has been visible since ${s.onset_est}` : ''}.`,
    recent: `Work may have started recently${s.onset_est ? `, around ${s.onset_est}` : ''}.`,
    done: `Work was seen ${span || 'here'} and looks finished.`,
    unclear: `The ground changed here, but the tool can't tell when.`,
    none: 'No construction was seen here between 2016 and 2026.' }[s.k] + (s.k === 'none' ? '' : sure);
}
function conflict(s) { // say so when the pictures and the public record disagree
  const going = s.k === 'active' || s.k === 'recent';
  if (going && s.truth === 'construction' && s.end && parseInt(s.end) < 2026) return ` Public records say it finished in ${month(s.end)}, so this may be follow-up work or a mistake.`;
  if (going && s.truth === 'no construction') return ' Public records list no work here, so this may be a mistake.';
  if (s.k === 'done' && s.truth === 'no construction') return ' Public records list no work here.';
  if (s.k === 'none' && s.truth === 'construction') return ' Public records say there was work, so the tool missed it.';
  return '';
}
const place = (s) => STATES.get(s.state) || s.state || '';
const month = (d) => /^\d{4}-\d{2}/.test(d) ? new Date(d.slice(0, 7) + '-15').toLocaleDateString('en-US', { month: 'long', year: 'numeric' }) : d;

function drawSite(s) {
  $('s-name').textContent = s.name;
  $('s-name').className = s.name.length > 60 ? 'long' : '';
  $('s-where').textContent = place(s);
  $('s-where').hidden = !place(s);
  $('s-verdict').textContent = verdict(s) + conflict(s);

  const pair = s.naip_first && s.naip_last && s.naip_first !== s.naip_last;
  $('aerial').hidden = !pair;
  if (pair) {
    $('air-a').src = img(s, 'naip_a'); $('air-b').src = img(s, 'naip_b');
    $('air-a').alt = `Aerial photo, ${day(s.naip_first)}`; $('air-b').alt = `Aerial photo, ${day(s.naip_last)}`;
    $('air-a-d').textContent = s.naip_first.slice(0, 4); $('air-b-d').textContent = s.naip_last.slice(0, 4);
    $('swipe-r').value = 50; $('swipe').style.setProperty('--p', '50%');
  }

  $('film').style.backgroundImage = `url("${img(s, 'strip')}")`;
  $('bars').replaceChildren(...YEARS.map((y, i) => {
    const p = s.activity ? s.activity[i] : 0, bar = el('i');
    bar.style.setProperty('--h', `${Math.round(p * 100)}%`);
    const b = el('button', { type: 'button', className: p >= ON ? 'on' : '' }, bar, `’${String(y).slice(2)}`);
    b.setAttribute('aria-label', `${y}, ${Math.round(p * 100)}% likely that work was going on`);
    b.addEventListener('click', () => year(s, y)); b.addEventListener('pointerenter', (e) => e.pointerType === 'mouse' && year(s, y));
    return b;
  }));
  year(s, s.onset_est || 2026);

  const a = Math.max(2016, parseInt(s.start)), b = Math.min(2026, s.end ? parseInt(s.end) : 2026), rec = $('record');
  rec.replaceChildren();
  if (a <= b) {
    const bar = el('span', { textContent: 'On record' });
    bar.style.left = `${(a - 2016) / 11 * 100}%`; bar.style.width = `${(b - a + 1) / 11 * 100}%`;
    if (a >= 2025) bar.className = 'end';
    rec.append(bar);
  }

  const rows = [['On record', s.truth === 'construction' ? `${{ 'new bridge': 'New bridge', reconstruction: 'Reconstruction', 'data center': 'Data center', project: 'Construction project' }[s.kind] || 'Construction'}${s.start ? `, ${month(s.start)} to ${s.end ? month(s.end) : 'now'}` : ''}` : s.truth === 'no construction' ? 'No work from 2016 to 2026' : 'Records are unclear']];
  if (s.length_m) rows.push(['Length', `${Math.round(s.length_m * 3.28084).toLocaleString('en-US')} ft`]);
  rows.push(['Construction score', `${Math.round(s.score * 100)} out of 100`]);
  if (/^https?:/.test(s.source)) rows.push(['Source', el('a', { href: s.source, target: '_blank', rel: 'noopener', textContent: new URL(s.source).hostname.replace('www.', '') })]);
  rows.push(['Coordinates', `${s.lat.toFixed(4)}, ${s.lon.toFixed(4)}`]);
  $('facts').replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', {}, v)]));

  $('chg').src = img(s, 'change'); $('raw').src = img(s, 'raw');
  const last = s.latest_dates?.[0], before = s.latest_year_before;
  $('latest-d').hidden = !last;
  $('latest').replaceChildren(...[before, last].filter(Boolean).map((d) => el('figure', {}, el('img', { src: img(s, 'latest_' + d), alt: `Satellite photo, ${day(d)}`, loading: 'lazy' }), el('figcaption', { textContent: day(d) }))));
  $('gmap').href = `https://www.google.com/maps/@?api=1&map_action=map&center=${s.lat},${s.lon}&zoom=17&basemap=satellite`;
  $('copy').textContent = 'Copy link to this site';
}

function year(s, y) { // strip = 11 tiles of 160 px with 4 px gaps, 1800 px wide
  const i = y - 2016;
  $('film').style.backgroundSize = `${1800 / 160 * 100}% 100%`;
  $('film').style.backgroundPosition = `${i * 164 / (1800 - 160) * 100}% 0`;
  $('film').setAttribute('aria-label', `Satellite photo of ${s.name}, ${y}`);
  $('film-y').textContent = y;
  [...$('bars').children].forEach((b, j) => b.setAttribute('aria-pressed', String(i === j)));
}

const STATES = new Map(Object.entries({ AL: 'Alabama', AK: 'Alaska', AZ: 'Arizona', AR: 'Arkansas', CA: 'California', CO: 'Colorado', CT: 'Connecticut', DE: 'Delaware', DC: 'District of Columbia', FL: 'Florida', GA: 'Georgia', HI: 'Hawaii', ID: 'Idaho', IL: 'Illinois', IN: 'Indiana', IA: 'Iowa', KS: 'Kansas', KY: 'Kentucky', LA: 'Louisiana', ME: 'Maine', MD: 'Maryland', MA: 'Massachusetts', MI: 'Michigan', MN: 'Minnesota', MS: 'Mississippi', MO: 'Missouri', MT: 'Montana', NE: 'Nebraska', NV: 'Nevada', NH: 'New Hampshire', NJ: 'New Jersey', NM: 'New Mexico', NY: 'New York', NC: 'North Carolina', ND: 'North Dakota', OH: 'Ohio', OK: 'Oklahoma', OR: 'Oregon', PA: 'Pennsylvania', PR: 'Puerto Rico', RI: 'Rhode Island', SC: 'South Carolina', SD: 'South Dakota', TN: 'Tennessee', TX: 'Texas', UT: 'Utah', VT: 'Vermont', VA: 'Virginia', WA: 'Washington', WV: 'West Virginia', WI: 'Wisconsin', WY: 'Wyoming' }));

$('q').addEventListener('input', filter);
$('group').addEventListener('change', filter);
$('more').addEventListener('click', () => { limit += PAGE; drawList(); });
$('back').addEventListener('click', () => { history.pushState(null, '', location.pathname); route(); });
$('swipe-r').addEventListener('input', (e) => $('swipe').style.setProperty('--p', e.target.value + '%'));
$('copy').addEventListener('click', () => navigator.clipboard.writeText(location.href).then(() => { $('copy').textContent = 'Link copied'; }, () => { $('copy').textContent = 'Copy the address from your browser instead'; }));
$('open-about').addEventListener('click', () => $('about').showModal());
$('close-about').addEventListener('click', () => $('about').close());
addEventListener('hashchange', route);
addEventListener('popstate', route);
start();
