'use strict';

const data = window.RUA_DATA;
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];

const paths = {
  edit: 'm8 7-5 5 5 5m8-10 5 5-5 5m-2-14-4 18',
  chart: 'M3 3v18h18M8 16v-4m5 4V5m5 11V9',
  split: 'M3 4h7v16H3zM14 4h7v16h-7z',
  wipe: 'M8 5H3v14h5M16 5h5v14h-5M12 2v20',
  drag: 'm8 8-4 4 4 4m8-8 4 4-4 4',
  paper: 'M6 2h8l5 5v15H5V2h1Zm7 0v6h6M8 12h8m-8 4h6',
  out: 'M6 18 18 6M7 6h11v11',
  down: 'M12 4v16m-6-6 6 6 6-6',
  up: 'M12 20V4m-6 6 6-6 6 6',
  left: 'm15 18-6-6 6-6',
  right: 'm9 18 6-6-6-6',
  menu: 'M3 6h18M3 12h18M3 18h18',
  close: 'm5 5 14 14M5 19 19 5',
  github: 'M9 22v-3c-4 1-4-2-6-3m12 6v-4q0-1.5-1-2c3.4-.4 6.5-1.6 6.5-7 0-1.4-.5-2.7-1.5-3.6.2-.8.4-2-.2-3.4-1.1 0-2.6.5-4.1 1.5a13 13 0 0 0-5.5 0C7.7 2.5 6.2 2 5 2q-.7 2-.1 3.4A5 5 0 0 0 3.4 9c0 5.4 3.2 6.6 6.6 7q-1 .7-1 2.8',
  layers: 'm12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5',
  robot: 'M3 22h12l-1-3H4zm3-3v-2l-3-7Q2 7 5 6l9-3q3-1 4 2l2 5-4 2-2-5-6 2 3 5v5m5-7-1 2 2 3m3-7 2 2v3M7 8a1 1 0 1 1-2 0 1 1 0 0 1 2 0Zm9-3h.1M8 15h.1',
  sliders: 'M2 6h4m4 0h12M2 12h12m4 0h4M2 18h6m4 0h10M6 4h4v4H6zM14 10h4v4h-4zM8 16h4v4H8z',
  shield: 'M12 2 3 6c0 7 2 13 9 16 7-3 9-9 9-16zM8 12l3 3 5-6',
  lock: 'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 5v2',
  unlock: 'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0m-4 8v2',
  camera: 'M3 6h12v12H3zM15 10l6-4v12l-6-4',
  scene: 'M3 21V7l9-5 9 5v14H3Zm9-19v13l9 6m-9-6-9 6',
  object: 'm12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10',
  task: 'M4 5h3v3H4zm0 11h3v3H4zm7-10h9m-9 12h9M4 12h16',
  instr: 'M3 4h18v13H10l-6 4v-4H3zM7 9h10m-10 4h6',
  play: 'M6 3.5 20 12 6 20.5z',
  pause: 'M7.5 5v14m9-14v14',
  volume: 'M11 5 6 9H2v6h4l5 4V5Zm4.5 3.5a5 5 0 0 1 0 7m3-10a9 9 0 0 1 0 13',
  muted: 'M11 5 6 9H2v6h4l5 4V5Zm11 4-6 6m0-6 6 6',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  zoom: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6M7 10h6m-3-3v6',
  reduce: 'M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0Zm-2 5 6 6M7 10h6',
  clock: 'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0ZM12 6v6l4 2',
  copy: 'M8 8h13v13H8zM4 16H3V3h13v1',
  check: 'm4 12 5 5L20 6',
  grid: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z'
};

function icon(name) {
  return `<svg class="icon i-${name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
}
function cicon(name, size = 18) {
  return `<img class="c-icon" src="assets/icons/${name}.svg" width="${size}" height="${size}" alt="" aria-hidden="true">`;
}
$$('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
$$('[data-cicon]').forEach(el => el.innerHTML = cicon(el.dataset.cicon, 20));

function control(name, label, action) {
  const button = document.createElement('button');
  button.className = 'btn square';
  button.title = label;
  button.setAttribute('aria-label', label);
  button.innerHTML = icon(name);
  button.onclick = action;
  return button;
}

function choices(selector, labels, onSelect, initial = 0) {
  const group = $(selector);
  group.innerHTML = labels.map(label => `<button>${label}</button>`).join('');
  const buttons = [...group.children];
  function mark(index) {
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  }
  buttons.forEach((button, i) => button.onclick = () => {
    mark(i);
    onSelect(i);
  });
  mark(initial);
  return mark;
}

// A single viewport-clamped tooltip for keyboard, touch and pointer exploration.
const tooltip = $('#tooltip');
let tipOwner;
function hideTip() {
  tooltip.hidden = true;
  tipOwner = null;
}
function showTip(event) {
  const node = event.target.closest('[data-tip]');
  if (!node || node === tipOwner) return;
  tipOwner = node;
  tooltip.textContent = node.dataset.tip;
  tooltip.hidden = false;
  const anchor = node.querySelector('.hit') || node;
  const box = anchor.getBoundingClientRect();
  const {offsetWidth: w, offsetHeight: h} = tooltip;
  const center = box.left + box.width / 2;
  tooltip.style.left = Math.max(12, Math.min(innerWidth - w - 12, center - w / 2)) + 'px';
  const top = box.top - h - 9;
  tooltip.style.top = (top > $('.mast').offsetHeight ? top : Math.min(innerHeight - h - 8, box.bottom + 9)) + 'px';
}
document.addEventListener('pointerover', showTip);
document.addEventListener('focusin', showTip);
for (const name of ['focusout', 'pointerout']) {
  document.addEventListener(name, event => {
    if (tipOwner && !tipOwner.contains(event.relatedTarget)) hideTip();
  });
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') hideTip(); });
document.addEventListener('pointerdown', e => {
  if (tipOwner && !tipOwner.contains(e.target)) hideTip();
});
window.addEventListener('scroll', hideTip, {passive: true});
window.addEventListener('resize', hideTip);

// Navigation drawer & active section spy
const nav = $('#navigation');
const menu = $('#menu');
function drawer(open) {
  nav.classList.toggle('opened', open);
  menu.setAttribute('aria-expanded', open);
  menu.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
  menu.innerHTML = icon(open ? 'close' : 'menu');
}
menu.onclick = () => drawer(!nav.classList.contains('opened'));
document.addEventListener('click', e => {
  if (nav.classList.contains('opened') && !e.composedPath().includes(menu)) drawer(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && nav.classList.contains('opened')) {
    drawer(false);
    menu.focus();
  }
});
const links = [...nav.children];
function trackSection() {
  const range = document.documentElement.scrollHeight - innerHeight;
  $('#reading-progress').style.transform = `scaleX(${Math.max(0, Math.min(1, scrollY / (range || 1)))})`;
  let current = null;
  for (const link of links) {
    const target = $(link.hash);
    if (target && target.getBoundingClientRect().top <= 115) current = link;
  }
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 3) current = links.at(-1);
  if (current !== nav.querySelector('[aria-current]')) {
    links.forEach(link => link.removeAttribute('aria-current'));
    current?.setAttribute('aria-current', 'location');
  }
}
window.addEventListener('scroll', trackSection, {passive: true});
new ResizeObserver(trackSection).observe(document.body);
window.addEventListener('resize', trackSection);

// Lightbox & RoboWild-style Full-Width Segmented Showreel lifecycle
const modal = $('#lightbox');
const preview = $('#preview');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const video = $('#hero-player video');
const showreel = data.heroShowreel;
const chapters = showreel.chapters;
video.muted = true;
video.autoplay = !reducedMotion.matches;
video.src = showreel.video;
video.poster = showreel.poster;
let visible = false;
let enabled = !reducedMotion.matches;
let activeChapter = -1;
let pendingSeek = null;

const toggle = control('play', 'Play showreel', () => {
  enabled = video.paused;
  syncVideo();
});
const soundToggle = document.createElement('button');
soundToggle.className = 'btn sound-pill';
function soundLabel() {
  const on = !video.muted;
  soundToggle.setAttribute('aria-pressed', on);
  soundToggle.title = on ? 'Mute showreel narration & score' : 'Unmute showreel narration & score';
  soundToggle.setAttribute('aria-label', soundToggle.title);
  soundToggle.innerHTML = icon(on ? 'volume' : 'muted') + `<span>${on ? 'Audio On' : 'Unmute'}</span>`;
}
soundToggle.onclick = () => {
  video.muted = !video.muted;
  if (!video.muted && video.paused) {
    enabled = true;
    video.play().catch(playbackLabel);
  }
  soundLabel();
};
video.onvolumechange = soundLabel;
function playbackLabel() {
  const label = video.paused ? 'Play' : 'Pause';
  toggle.innerHTML = icon(label.toLowerCase());
  toggle.title = label + ' showreel';
  toggle.setAttribute('aria-label', label + ' RUA-Arena showreel');
}
video.onplay = playbackLabel;

// Build RoboWild-style segmented progress bar & chapter jump pills
const timecode = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
$('#runtime').textContent = timecode(showreel.duration);
$('#seg-bar').style.gridTemplateColumns = chapters.map(ch => (ch.end - ch.start).toFixed(1) + 'fr').join(' ');
$('#seg-bar').innerHTML = chapters.map(ch =>
  `<button aria-label="Jump to ${ch.short}" data-tip="${ch.num} · ${ch.short}  /  ${ch.start.toFixed(1)}–${ch.end.toFixed(1)}s"><span class="seg-track"><span class="seg-fill"></span></span></button>`
).join('');
const segButtons = $$('#seg-bar button');
const segFills = $$('#seg-bar .seg-fill');

$('#reel-chapters').innerHTML = chapters.map(ch =>
  `<button>${cicon(ch.icon, 20)}<div class="ch-copy"><b>${ch.num}</b><span>${ch.short}</span></div></button>`
).join('');
const chButtons = $$('#reel-chapters button');

function setChapterUI(idx) {
  if (idx === activeChapter) return;
  activeChapter = idx;
  const ch = chapters[idx];
  if (preview.contains(video)) {
    $('#preview-title').textContent = ch.title;
    $('#description').textContent = ch.caption;
  }
  chButtons.forEach((b, i) => b.setAttribute('aria-pressed', i === idx));
  segButtons.forEach((b, i) => b.setAttribute('aria-pressed', i === idx));
  $('#hero-info').innerHTML = `<div><strong><b>${ch.num}</b>${ch.title}</strong>
    <span>${ch.meta}</span></div><p>${ch.caption}</p>`;
}
function paintChapterBars(idx, frac = 0) {
  chapters.forEach((_, i) => {
    const val = i < idx ? 1 : (i === idx ? frac : 0);
    segFills[i].style.transform = `scaleX(${val})`;
  });
}
// Static servers that ignore Range requests can report a seekable interval of [0, 0].
// Only fetch a local blob when a chapter jump actually requires that fallback.
let loadingFilm = false;
async function cacheFilmForSeeking() {
  if (loadingFilm) return;
  loadingFilm = true;
  try {
    const response = await fetch(showreel.video);
    if (!response.ok) throw new Error(response.statusText);
    const file = await response.blob();
    if (pendingSeek == null) return;
    video.src = URL.createObjectURL(file);
    syncVideo();
  } catch {
    pendingSeek = null;
    updateProgress();
  } finally {
    loadingFilm = false;
  }
}
function tryApplySeek() {
  if (pendingSeek == null || !video.readyState) return;
  const ranges = video.seekable;
  if (ranges.length && ranges.end(ranges.length - 1) >= pendingSeek) {
    video.currentTime = pendingSeek;
    pendingSeek = null;
  } else if (video.readyState >= 2 && video.src.startsWith('http')) {
    cacheFilmForSeeking();
  }
}
function jumpChapter(idx) {
  const ch = chapters[idx];
  setChapterUI(idx);
  paintChapterBars(idx, 0);
  pendingSeek = ch.start;
  $('#elapsed').textContent = timecode(ch.start);
  tryApplySeek();
  enabled = true;
  if (video.paused) video.play().catch(playbackLabel);
}
segButtons.forEach((b, i) => b.onclick = () => jumpChapter(i));
chButtons.forEach((b, i) => b.onclick = () => jumpChapter(i));
setChapterUI(0);

let animation;
function updateProgress() {
  if (pendingSeek != null) return;
  cancelAnimationFrame(animation);
  const t = video.currentTime || 0;
  if ($('#elapsed').textContent !== timecode(t)) $('#elapsed').textContent = timecode(t);
  let idx = chapters.findIndex(ch => t >= ch.start && t < ch.end);
  if (idx < 0) idx = chapters.length - 1;
  setChapterUI(idx);
  const ch = chapters[idx];
  const frac = Math.max(0, Math.min(1, (t - ch.start) / (ch.end - ch.start)));
  paintChapterBars(idx, frac);
  if (!video.paused) animation = requestAnimationFrame(updateProgress);
}
video.onloadedmetadata = video.oncanplay = video.onprogress = tryApplySeek;
video.onseeked = updateProgress;
video.onplaying = updateProgress;
video.onpause = () => {
  cancelAnimationFrame(animation);
  playbackLabel();
};
video.ontimeupdate = () => { if (video.paused) updateProgress(); };
video.onclick = () => { if (!video.controls) toggle.click(); };
function syncVideo() {
  if (modal.open && preview.contains(video)) return;
  if (!visible || !enabled || document.hidden || modal.open) video.pause();
  else video.play().catch(playbackLabel);
}
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  syncVideo();
}).observe($('#hero-player'));
document.addEventListener('visibilitychange', syncVideo);

function zoomImage(on) {
  preview.classList.toggle('zoomed', on);
  $('#zoom').innerHTML = icon(on ? 'reduce' : 'zoom');
  $('#zoom').setAttribute('aria-label', on ? 'Zoom out' : 'Zoom in');
  preview.scrollTo(0, 0);
}
$('#zoom').onclick = () => zoomImage(!preview.classList.contains('zoomed'));
function showMedia(title, desc, src) {
  $('#preview-title').textContent = title;
  $('#description').textContent = desc;
  $('#zoom').hidden = !src;
  zoomImage(false);
  if (src) {
    const image = new Image();
    image.alt = title;
    image.src = src;
    image.onclick = $('#zoom').onclick;
    preview.replaceChildren(image);
  } else {
    const playing = !video.paused;
    video.controls = true;
    preview.replaceChildren(video);
    if (playing) video.play().catch(playbackLabel);
  }
  modal.showModal();
  syncVideo();
}
$('#close').onclick = () => modal.close();
modal.onclick = e => { if (e.target === modal) modal.close(); };
modal.onclose = () => {
  if (preview.contains(video)) {
    enabled = !video.paused;
    video.controls = false;
    $('#hero-player').prepend(video);
  }
  preview.replaceChildren();
  syncVideo();
};

$('#hero-tools').append(soundToggle, toggle, control('expand', 'Expand showreel', () => {
  const ch = chapters[Math.max(0, activeChapter)];
  showMedia(ch.title, ch.caption);
}));
soundLabel();
playbackLabel();

// The selected stage and harness jointly drive the unfolded Fig-2-aligned protocol & inspector.
const stages = $$('.pipeline button');
let activeStage = stages[0];
let harness = data.harnesses[1];
const harnessLayers = {
  zero_shot: [],
  rpent: ['memory'],
  seek: ['memory'],
  enpire: ['code'],
  embodiedevo: ['code', 'memory'],
  aspire: ['skills'],
  roborsi: ['skills']
};
function inspect() {
  stages.forEach(button => button.setAttribute('aria-pressed', button === activeStage));
  const stage = activeStage.id;
  const pipe = $('.pipeline');
  const baseline = harness.id === 'zero_shot';
  pipe.dataset.stage = stage;
  pipe.dataset.baseline = baseline ? 'true' : 'false';
  const activeLayers = harnessLayers[harness.id] || [];
  $$('.p-layer').forEach(el => {
    const hit = activeLayers.includes(el.dataset.layer);
    el.dataset.active = hit ? 'true' : 'false';
    el.dataset.dim = !baseline && !hit ? 'true' : 'false';
  });
  $('#seal-name').textContent = harness.name;
  $('#seal-artifact').textContent = harness.artifact;
  $('#transfer-access').textContent = baseline ? 'Zero-shot · 458 held-out' : 'Read-only · 458 held-out';
  $('#flow-note').innerHTML = {
    practice: baseline ? 'The stateless zero-shot baseline skips Stage 1 practice. Select any of the six RSI harnesses below to inspect how it fits Dev tasks under a fixed trial budget.'
      : `${harness.name} practices across 81 Dev layouts under a fixed attempt budget—measuring fitting speed as it diagnoses failures and patches its ${harness.artifact.toLowerCase()} with frozen VLM weights.`,
    freeze: baseline ? 'The zero-shot control carries no practice artifacts into Stage 2, serving as the reference lower bound for Δ<sub>RSI</sub>.'
      : `The Freeze Gate hashes ${harness.name}'s ${harness.artifact.toLowerCase()} with SHA-256 and mounts it read-only inside a fresh OS-isolated sandbox for every test episode.`,
    transfer: '<strong>Dual-axis offline grading</strong><span>OOD Macro SR</span><span>Overfit Gap</span><span>Δ<sub>RSI</sub></span><span>AT-SR(600)</span><span>Time-SPL (SPL<sub>t</sub>)</span>'
  }[stage];
  const status = $('#active-stage');
  status.dataset.stage = stage;
  status.textContent = activeStage.querySelector('strong').textContent;
  const freeze = baseline
    ? 'The stateless control carries no artifacts into evaluation and establishes the reference for ΔRSI.'
    : 'The evaluator hashes this artifact with SHA-256, mounts it read-only, and audits integrity after every held-out rollout.';
  const [label, behavior] = {
    practice: ['Practice behavior', harness.practiceBehavior],
    freeze: ['Freeze contract', freeze],
    transfer: ['Transfer behavior', harness.transferBehavior]
  }[stage];
  $('#behavior').innerHTML = `<div><dt>RSI mechanism</dt><dd>${harness.mech}</dd></div>
    <div><dt>Frozen artifact</dt><dd>${harness.artifact}</dd></div>
    <div><dt>${label}</dt><dd>${behavior}</dd></div>`;
}
const harnessIcons = {
  zero_shot: 'bot', rpent: 'notebook', enpire: 'python', aspire: 'puzzle',
  embodiedevo: 'code', roborsi: 'route', seek: 'database'
};
stages.forEach(button => button.onclick = () => { activeStage = button; inspect(); });
choices('#harnesses', data.harnesses.map(h => `${cicon(harnessIcons[h.id] || 'bot', 16)}${h.name}`), i => { harness = data.harnesses[i]; inspect(); }, data.harnesses.indexOf(harness));
inspect();

// Compare the two camera-locked frames and the exact instructions independently.
const axes = data.shiftAxes.slice(1);
const factors = ['scene', 'object', 'task', 'instr', 'emb'];
const shiftIcons = ['home', 'cube', 'sliders', 'chat', 'robot_arm', 'sparkles'];
let demo = data.shiftDemos[0];
let axis = axes[0];
let tier = 1;

const stageView = $('.stage');
const curtain = $('#curtain');
function moveCurtain() {
  stageView.style.setProperty('--reveal', curtain.value + '%');
  const shifted = Number((100 - curtain.valueAsNumber).toFixed(1));
  curtain.setAttribute('aria-valuetext', `${curtain.value}% Dev Baseline, ${shifted}% ${axis.id}`);
}
curtain.oninput = moveCurtain;
// Give the pointer near-pixel precision and the arrow keys a visible 1% step.
curtain.onkeydown = event => {
  if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  event.preventDefault();
  curtain.stepUp(event.key === 'ArrowRight' ? 10 : -10);
  moveCurtain();
};
choices('#view-mode', [icon('split') + 'Split View', icon('wipe') + 'Curtain Wipe'], i => {
  stageView.classList.toggle('wiping', i === 1);
  $('.wipe').hidden = i === 0;
  $$('.stage button').forEach(button => button.disabled = i === 1);
});

function renderStage(isDev) {
  const split = isDev ? data.shiftAxes[0] : axis;
  const title = isDev ? 'Dev Baseline' : split.id === 'Compositional' ? 'Compositional · 5-in-1' : split.id + ' Shift';
  const img = demo.images[split.id];
  const frame = $(isDev ? '#baseline' : '#shift');
  const label = `${demo.label} — ${title}`;
  frame.innerHTML = `<figcaption><strong>${title}</strong><span>${split.layouts} instances</span></figcaption>
    <button aria-label="Enlarge ${label}"><img alt="${label}" src="${img}">${icon('expand')}</button>`;
  frame.querySelector('button').disabled = !$('.wipe').hidden;
  frame.querySelector('button').onclick = () => showMedia(label, demo.notes[split.id], img);
}

function renderPrompts() {
  const {prompts} = demo;
  const instruction = axis.id === 'Instruction';
  $('#tier-pills').hidden = !instruction;
  $('#dev-prompt').textContent = prompts.Dev;
  $('#active-prompt').textContent = instruction ? prompts.tiers[tier].text : prompts[axis.id] ?? prompts.Dev;
}

function updateShift() {
  $('.bench').style.setProperty('--tone', axis.color);
  renderStage(false);
  moveCurtain();
  $('#factors').innerHTML = factors.map((key, i) => {
    const changed = axis.changed.includes(key);
    return `<div class="${changed ? 'shifted' : ''}"><strong>${cicon(shiftIcons[i], 15)}${axes[i].id}</strong>
      <span>${changed ? 'SHIFTED' : 'LOCKED'}</span></div>`;
  }).join('');
  renderPrompts();
  $('#change').textContent = demo.notes[axis.id];
}
choices('#tier-pills', ['I1 · Direct', 'I2 · Intent / Goal', 'I3 · Indirect'], i => {
  tier = i;
  renderPrompts();
}, tier);
choices('#bench-tasks', data.shiftDemos.map(task => `<b>${task.code}</b>${task.label}`), i => {
  demo = data.shiftDemos[i];
  renderStage(true);
  updateShift();
});
choices('#axes', axes.map((a, i) => `${cicon(shiftIcons[i], 16)}${a.id}`), i => {
  axis = axes[i];
  updateShift();
});
renderStage(true);
updateShift();

// Horizontal gliding scene showcase (RoboWild-style rich horizontal filmstrip)
const roomGroups = [
  { id: 'all', label: 'All 16 Views' },
  { id: 'parlor', label: 'Modern Kitchen' },
  { id: 'dining', label: 'Walnut Dining' },
  { id: 'rw_office', label: 'Executive Office' },
  { id: 'dev_living', label: 'Sunlit Living' },
  { id: 'dev_wood', label: 'Parquet Study' },
  { id: 'other', label: 'Marble & Oval Study' }
];
const marqueeStage = $('#marquee-stage');
const marqueeTrack = $('#marquee-track');
const marqueeToggle = $('#marquee-toggle');
let marqueePaused = reducedMotion.matches;
let marqueeHover = false;
let marqueeLoopable = true;

function renderMarquee(filterId) {
  const items = data.sceneShowcase.filter(item => {
    if (filterId === 'all') return true;
    if (filterId === 'other') return item.roomId === 'kitchen' || item.roomId === 'rw_study';
    return item.roomId === filterId;
  });
  marqueeLoopable = items.length >= 4;
  const rendered = marqueeLoopable ? [...items, ...items] : items;
  marqueeTrack.innerHTML = rendered.map((sc, idx) => `<button class="scene-card" data-idx="${idx % items.length}" ${idx >= items.length ? 'tabindex="-1" aria-hidden="true"' : ''}>
    <img loading="lazy" src="${sc.img}" alt="${sc.title} in ${sc.room}">
    <div class="sc-scrim"></div>
    <div class="sc-meta">
      <span class="sc-pill ${sc.role === 'Practice' ? 'practice' : ''}">${sc.room} · ${sc.role}</span>
      <strong>${sc.title}</strong>
      <small>${sc.arm} · ${sc.surface}</small>
    </div>
  </button>`).join('');
  [...marqueeTrack.children].forEach(btn => {
    const sc = items[+btn.dataset.idx];
    btn.onclick = () => showMedia(`${sc.room} · ${sc.title}`,
      `${sc.role} workspace (${sc.surface}) — ${sc.arm}.`, sc.img);
  });
  marqueeStage.scrollLeft = 0;
  requestAnimationFrame(measureScenes);
}

choices('#room-filters', roomGroups.map(g => g.label), i => renderMarquee(roomGroups[i].id));
renderMarquee('all');

let marqueeVisible = false;
let drag = null;
let distance = 0;
let holdUntil = 0;
let lastFrame = 0;
let loopWidth = 0;

function measureScenes() {
  const cards = marqueeTrack.children;
  const nextCopy = cards[cards.length / 2];
  loopWidth = marqueeLoopable ? nextCopy.offsetLeft - cards[0].offsetLeft : 0;
  const fits = marqueeStage.scrollWidth <= marqueeStage.clientWidth;
  $('#marquee-prev').disabled = $('#marquee-next').disabled = fits;
  marqueeToggle.disabled = !loopWidth;
}
const sceneObserver = new ResizeObserver(measureScenes);
sceneObserver.observe(marqueeTrack);
sceneObserver.observe(marqueeStage);
new IntersectionObserver(([entry]) => {
  marqueeVisible = entry.isIntersecting;
  if (marqueeVisible) {
    lastFrame = performance.now();
    requestAnimationFrame(tickMarquee);
  }
}).observe(marqueeStage);
marqueeStage.onpointerenter = e => { marqueeHover = e.pointerType === 'mouse'; };
marqueeStage.onpointerleave = () => { marqueeHover = false; };
marqueeStage.onpointerdown = e => {
  if (e.pointerType === 'touch') {
    holdUntil = Infinity;
    return;
  }
  if (e.button !== 0) return;
  drag = {id: e.pointerId, x: e.clientX, left: marqueeStage.scrollLeft};
};
marqueeStage.onpointermove = e => {
  if (drag?.id !== e.pointerId) return;
  const dx = e.clientX - drag.x;
  if (Math.abs(dx) < 5 && !marqueeStage.hasPointerCapture(e.pointerId)) return;
  marqueeStage.setPointerCapture(e.pointerId);
  marqueeStage.classList.add('dragging');
  if (loopWidth && drag.left - dx < 0) drag.left += loopWidth;
  if (loopWidth && drag.left - dx > loopWidth) drag.left -= loopWidth;
  marqueeStage.scrollLeft = drag.left - dx;
};
window.addEventListener('pointerup', finishDrag);
window.addEventListener('pointercancel', finishDrag);
function finishDrag() {
  if (!drag && holdUntil !== Infinity) return;
  drag = null;
  marqueeStage.classList.remove('dragging');
  holdUntil = performance.now() + 900;
}
function syncMarqueeToggle() {
  marqueeToggle.setAttribute('aria-pressed', marqueePaused);
  marqueeToggle.innerHTML = icon(marqueePaused ? 'play' : 'pause');
  marqueeToggle.title = marqueePaused ? 'Resume auto-scroll' : 'Pause auto-scroll';
  marqueeToggle.setAttribute('aria-label', marqueeToggle.title);
}
marqueeToggle.onclick = () => { marqueePaused = !marqueePaused; syncMarqueeToggle(); };
function stepScene(direction) {
  if (marqueeTrack.childElementCount < 2) return;
  const step = marqueeTrack.children[1].offsetLeft - marqueeTrack.children[0].offsetLeft;
  const max = marqueeStage.scrollWidth - marqueeStage.clientWidth;
  let left = marqueeStage.scrollLeft;
  if (loopWidth) {
    if (direction < 0 && left < step) left += loopWidth;
    if (direction > 0 && left >= loopWidth) left -= loopWidth;
    marqueeStage.scrollLeft = left;
  }
  const edge = direction < 0 ? left <= 1 : left >= max - 1;
  marqueeStage.scrollTo({
    left: edge ? (direction < 0 ? max : 0) : left + direction * step,
    behavior: reducedMotion.matches ? 'instant' : 'smooth'
  });
  holdUntil = performance.now() + 1500;
}
$('#marquee-prev').onclick = () => stepScene(-1);
$('#marquee-next').onclick = () => stepScene(1);
syncMarqueeToggle();

function tickMarquee(now) {
  if (!marqueeVisible) return;
  const dt = Math.max(0, Math.min(50, now - lastFrame));
  lastFrame = now;
  if (loopWidth && !marqueePaused && !marqueeHover && !drag &&
      now > holdUntil && !modal.open && !marqueeStage.matches(':focus-visible, :has(:focus-visible)')) {
    // Accumulate fractions so speed stays constant on integer-scroll and high-refresh displays.
    distance += dt * .032;
    const pixels = Math.floor(distance);
    if (pixels) {
      marqueeStage.scrollLeft = (marqueeStage.scrollLeft + pixels) % loopWidth;
      distance -= pixels;
    }
  }
  requestAnimationFrame(tickMarquee);
}

choices('#modes', [`${cicon('home', 16)}Indoor Environments & Scenes`, `${cicon('grid', 16)}All 30 Task Families · 539 Instances`], i => {
  $('#catalog').hidden = i !== 1;
  $('#rooms').hidden = i !== 0;
});

const domains = $('#task-domains');
domains.add(new Option('All 6 Domains', ''));
new Set(data.tasks.map(t => t.domain)).forEach(name => domains.add(new Option(name)));
const groups = [null, 'single', 'dual'];
const armNames = ['Single-Arm', 'Bimanual'];
let taskArm = 0;

function renderTasks() {
  const items = data.tasks.filter(t =>
    (!taskArm || t.arm === groups[taskArm]) && (!domains.value || t.domain === domains.value)
  );
  const filters = [domains.value, armNames[taskArm - 1]].filter(Boolean);
  $('#filter-summary').hidden = !filters.length;
  const count = items.length === 1 ? '1 family' : items.length + ' families';
  $('#filter-summary > span').textContent = `${filters.join(' · ')} — ${count} · ${total(items)} instances`;
  $('#no-tasks').hidden = items.length !== 0;
  const gallery = $('#tasks');
  gallery.innerHTML = items.map(t => `<button>
    <span class="thumb"><img loading="lazy" src="${t.img}" alt=""></span>
    <strong>${t.name}</strong>
    <span><b class="${t.arm}">${t.code}</b>${t.layouts} instances</span>
  </button>`).join('');
  [...gallery.children].forEach((button, i) => {
    const t = items[i];
    button.onclick = () => showMedia(`${t.code} · ${t.name}`,
      `${t.domain} · ${t.layouts} instances. ${t.desc}`, t.img);
  });
}
const markArm = choices('#task-arms', ['All 30', 'Single-Arm 15', 'Bimanual 15'], i => {
  taskArm = i;
  renderTasks();
});
domains.onchange = renderTasks;
function filterGallery(domain = '', arm = 0) {
  domains.value = domain;
  taskArm = arm;
  markArm(arm);
  renderTasks();
  $('#modes button:last-child').click();
  $('#modes button:last-child').focus({preventScroll: true});
  $('#modes').scrollIntoView();
}
$('#filter-summary button').onclick = $('#no-tasks button').onclick = () => filterGallery();
renderTasks();

function total(items) {
  return items.reduce((sum, item) => sum + item.layouts, 0);
}

// The two rings group the same families independently, by arm and by domain.
const domainLabels = [
  ['Articulated Mechanisms', 'Articulated'],
  ['Compliant & Force Control', 'Compliant'],
  ['Bimanual Transport', 'Transport'],
  ['Semantic Sorting', 'Sorting'],
  ['Spatial & Photo Align', 'Spatial Align'],
  ['Detour & Occlusion', 'Detour & Occl.']
];
const arms = armNames.map((name, i) => ({
  name, arm: i + 1, tasks: data.tasks.filter(t => t.arm === groups[i + 1])
}));
const capabilities = domainLabels.map(([domain, name]) => ({
  name, domain, tasks: data.tasks.filter(t => t.domain === domain)
}));
const allTasks = {name: 'All domains', tasks: data.tasks};

function interactiveMark(node, preview, activate, reset) {
  node.onpointerenter = node.onfocus = preview;
  node.onpointerleave = node.onblur = reset;
  node.onclick = activate;
  node.onkeydown = event => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      activate();
    }
  };
}

function polar(radius, angle) {
  return [radius * Math.sin(angle), -radius * Math.cos(angle)];
}
function sector(inner, outer, start, end) {
  return `M${polar(outer, start)} A${outer} ${outer} 0 0 1 ${polar(outer, end)}
    L${polar(inner, end)} A${inner} ${inner} 0 0 0 ${polar(inner, start)} Z`;
}

const domainIcons = ['gear', 'wrench', 'box', 'grid', 'ruler', 'route'];
function drawWheel() {
  let angle = 0;
  const outer = capabilities.map(({name, tasks}, i) => {
    const start = angle;
    angle += 2 * Math.PI * tasks.length / data.tasks.length;
    const mid = (start + angle) / 2;
    const [x, y] = polar(i === 5 ? 162 : 158, mid);
    const isSpatial = name === 'Spatial Align';
    const label = isSpatial
      ? `<tspan x="${x}" dy="-3">Spatial</tspan><tspan x="${x}" dy="15">Align</tspan>`
      : name;
    const iconY = isSpatial ? y - 32 : y - 26;
    const textY = isSpatial ? y : y + 4;
    const countY = isSpatial ? y + 30 : y + 22;
    return `<g class="slice domain" tabindex="0" role="button" style="--color:var(--domain-${i})">
      <path d="${sector(118, 197, start, angle)}"/>
      <image href="assets/icons/${domainIcons[i]}.svg" x="${x - 9}" y="${iconY}" width="18" height="18" style="pointer-events:none"/>
      <text x="${x}" y="${textY}">${label}</text><text class="count" x="${x}" y="${countY}">${tasks.length}</text>
    </g>`;
  });
  const inner = arms.map(({name, tasks}, i) => {
    const start = (i - .5) * Math.PI;
    const r = i ? 106 : 95;
    return `<g class="slice arm" tabindex="0" role="button" style="--color:${i ? 'var(--clay)' : 'var(--accent)'}">
      <path d="${sector(83, 118, start, start + Math.PI)}"/>
      <defs><path id="arc-${i}" d="M-${r} 0 A${r} ${r} 0 0 ${1-i} ${r} 0"/></defs>
      <text><textPath href="#arc-${i}" startOffset="50%">${name} · ${tasks.length} families</textPath></text>
    </g>`;
  });
  $('#wheel').innerHTML = outer.join('') + inner.join('') + `
    <g class="disk" role="button" tabindex="0"><circle r="82"/>
      <image href="assets/icons/robot_arm.svg" x="-9" y="-71" width="18" height="18" style="pointer-events:none"/>
      <text id="wheel-value"></text></g>`;
  function read({name, tasks}) {
    const single = tasks.filter(t => t.arm === 'single').length;
    $('#wheel-value').innerHTML = `<tspan x="0" y="-36">${name}</tspan>
      <tspan x="0" y="8" class="wheel-total">${total(tasks)}</tspan>
      <tspan x="0" y="27">instances</tspan>
      <tspan x="0" y="43">${tasks.length} families</tspan>
      <tspan x="0" y="60" class="composition">${single} single · ${tasks.length - single} dual</tspan>`;
  }
  [...capabilities, ...arms, allTasks].forEach((item, i) => {
    const node = $('#wheel').children[i];
    node.setAttribute('aria-label', `Show ${item.domain || item.name}, ${item.tasks.length} families, ${total(item.tasks)} instances`);
    node.setAttribute('aria-controls', 'catalog');
    node.dataset.tip = `${item.domain || item.name} · ${total(item.tasks)} instances`;
    interactiveMark(node, () => read(item), () => filterGallery(item.domain, item.arm), () => read(allTasks));
  });
  read(allTasks);
  $('#arm-key').innerHTML = arms.map(({name, tasks}) =>
    `<span>${name} <b>${total(tasks)}</b></span>`).join('');
}
drawWheel();

function showSplit(split) {
  $('#breakdown').innerHTML = `<span>Single-Arm <b>${split.single}</b></span>
    <span>Bimanual <b>${split.layouts - split.single}</b></span>
    <strong>${split.id} · ${split.title}</strong>`;
}
function drawSplits() {
  const labels = ['Dev', 'Scene', 'Object', 'Task', 'Instr.', 'Emb.', 'Comp.'];
  const splitIcons = ['home', 'eye', 'cube', 'sliders', 'chat', 'robot_arm', 'sparkles'];
  $('#splits').setAttribute('viewBox', '0 0 476 180');
  $('#splits').innerHTML = data.shiftAxes.map((split, i) => {
    const top = 130 - split.layouts * 1.3;
    const seam = 130 - split.single * 1.3;
    return `<g transform="translate(${34 + i * 68} 0)" tabindex="0" role="button"
        aria-label="${i ? 'Compare' : 'Inspect'} ${split.id}, ${split.single} single-arm, ${split.layouts - split.single} bimanual">
      <rect class="hit" x="-32" width="64" height="180" rx="6"/>
      <rect fill="var(--clay)" x="-19" y="${top}" width="38" height="${seam - top - 1}" rx="3"/>
      <rect fill="var(--accent)" x="-19" y="${seam}" width="38" height="${130 - seam}" rx="2"/>
      <text y="${top - 8}" class="count">${split.layouts}</text>
      <text y="150">${labels[i]}</text>
      <image href="assets/icons/${splitIcons[i]}.svg" x="-8" y="159" width="16" height="16" style="pointer-events:none"/>
    </g>`;
  }).join('');
  $$('#splits g').forEach((node, i) => {
    const split = data.shiftAxes[i];
    node.dataset.tip = `${split.id} · ${split.single} single-arm · ${split.layouts - split.single} bimanual`;
    const preview = () => showSplit(data.shiftAxes[i]);
    interactiveMark(node, preview, () => {
      preview();
      if (!i) return;
      const button = $('#axes').children[i - 1];
      button.click();
      button.focus({preventScroll: true});
      $('#generalization').scrollIntoView();
    }, () => showSplit(data.shiftAxes[0]));
  });
  showSplit(data.shiftAxes[0]);
}
drawSplits();

function drawRobots() {
  const robots = data.embodiments;
  const names = ['Franka', 'UR5e', 'Dual ARX X5', 'Dual I2RT YAM'];
  const colors = ['var(--accent)', 'var(--cobalt)', 'var(--clay)', 'var(--plum)'];
  let x = 0;
  $('#robot-bar').innerHTML = robots.map(({layouts}, i) => {
    const segment = `<rect x="${x}" width="${layouts}" height="24" fill="${colors[i]}"/>`;
    x += layouts;
    return segment;
  }).join('');
  $('#robot-key').innerHTML = robots.map(({layouts}, i) =>
    `<button style="--color:${colors[i]}">${names[i]} <b>${layouts}</b></button>`).join('');
  const bars = $$('#robot-bar rect');
  const keys = $$('#robot-key button');
  function highlight(index) {
    const robot = robots[index];
    $('#robot-share').textContent = robot ? `${names[index]} · ${(100 * robot.layouts / x).toFixed(1)}%` : '';
    bars.forEach((bar, i) => {
      bar.classList.toggle('muted', !!robot && index !== i);
      keys[i].classList.toggle('highlight', index === i);
    });
  }
  keys.forEach((key, i) => {
    for (const item of [key, bars[i]]) {
      item.dataset.tip = `${robots[i].name} · ${robots[i].layouts} instances`;
      item.onfocus = item.onpointerenter = item.onclick = () => highlight(i);
      item.onblur = item.onpointerleave = () => highlight(-1);
    }
  });
}
drawRobots();

// Comparison matrix, Pareto cost-transfer analytics scaffold, and pending leaderboard
$('#comparisons').innerHTML = data.comparisonRows.map(r => `<tr class="${r.ours ? 'ours' : ''}">
  <th scope="row"><a href="${r.url}">${r.name}${r.ours ? '' : icon('out')}</a><small>${r.venue}</small></th>
  ${r.checks.map(c => `<td class="${c ? 'yes' : 'no'}" aria-label="${c ? 'Yes' : 'No'}">${c ? '✓' : '✗'}</td>`).join('')}</tr>`).join('');

// Interactive Latency-Transfer Frontier, 6-Axis OOD Profile, Live Leaderboard & Time-Aware Analysis
const costAxes = [
  { id: 'wall', label: 'Avg Wall (s)', field: 'oodWall', xTitle: 'Mean OOD Wall-Clock Time (s / episode, incl. VLM thinking)', unit: 's' },
  { id: 'step', label: 's / Step', field: 'secPerStep', xTitle: 'Mean Wall-Clock Latency per Agent Step (s / step)', unit: 's/step' },
  { id: 'tts', label: 'TTS (s)', field: 'tts', xTitle: 'Time-to-Success: Wall-Clock Seconds per Successful Episode', unit: 's' }
];
const markerSvg = (shape, color, size = 10) => {
  const shapes = {
    circle: `<circle cx="6" cy="6" r="4.5" fill="${color}"/>`,
    square: `<rect x="2" y="2" width="8" height="8" rx="1.5" fill="${color}"/>`,
    diamond: `<polygon points="6,1 11,6 6,11 1,6" fill="${color}"/>`,
    triangle: `<polygon points="6,1.2 11,10.5 1,10.5" fill="${color}"/>`,
    pentagon: `<polygon points="6,1 11,4.8 9.2,10.6 2.8,10.6 1,4.8" fill="${color}"/>`,
    hex: `<polygon points="6,1 10.6,3.5 10.6,8.5 6,11 1.4,8.5 1.4,3.5" fill="${color}"/>`,
    star: `<polygon points="6,1 7.5,4.3 11,4.7 8.3,7.1 9,10.6 6,8.8 3,10.6 3.7,7.1 1,4.7 4.5,4.3" fill="${color}"/>`
  };
  return `<svg width="${size}" height="${size}" viewBox="0 0 12 12" aria-hidden="true">${shapes[shape] || shapes.circle}</svg>`;
};
function svgMarker(shape, cx, cy, r, color, ring = false) {
  const poly = (n, rot) => {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const a = (rot + i * 360 / n) * Math.PI / 180;
      pts.push(`${(cx + r * Math.sin(a)).toFixed(1)},${(cy - r * Math.cos(a)).toFixed(1)}`);
    }
    return `<polygon points="${pts.join(' ')}" fill="${color}" stroke="#fff" stroke-width="1.2"/>`;
  };
  let m;
  if (shape === 'circle') m = `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="#fff" stroke="${color}" stroke-width="2.4"/>`;
  else if (shape === 'square') m = `<rect x="${(cx - r * .85).toFixed(1)}" y="${(cy - r * .85).toFixed(1)}" width="${(r * 1.7).toFixed(1)}" height="${(r * 1.7).toFixed(1)}" rx="1.6" fill="${color}" stroke="#fff" stroke-width="1.1"/>`;
  else if (shape === 'diamond') m = poly(4, 0);
  else if (shape === 'triangle') m = poly(3, 0);
  else if (shape === 'pentagon') m = poly(5, 0);
  else if (shape === 'hex') m = poly(6, 30);
  else m = poly(5, 36);
  return (ring ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r + 4}" fill="none" stroke="${color}" stroke-width="1.3" stroke-dasharray="2.5 2"/>` : '') + m;
}

const models = Object.entries(data.leaderboard);
const harnessById = id => data.harnesses.find(h => h.id === id);
const hLabel = h => `<span class="h-cell">${cicon(harnessIcons[h.id], 15)}${h.name}</span>`;
const fmtNum = (v, suffix = '', signed = false) => {
  if (v === null || v === undefined) return '—';
  const s = typeof v === 'number' ? (Number.isInteger(v) && suffix === 's' ? v.toLocaleString() : v.toFixed(1)) : v;
  return (signed && v > 0 ? '+' : '') + s + suffix;
};

let activeModelIdx = 0;
let activeCostAxis = 0;
let activeParetoHarness = 1; // RPent highlighted by default on GPT-6.3 Astra

function markAttributes(tip, color = 'var(--accent)') {
  return `class="chart-mark" tabindex="0" role="img" aria-label="${tip}" data-tip="${tip}" style="--mark:${color}"`;
}

function plotGrid(yMax = 100, ticks = [0, 25, 50, 75, 100]) {
  return ticks.map(v => {
    const y = 194 - (v / yMax) * 152;
    return `<line class="grid-line" x1="52" y1="${y.toFixed(1)}" x2="524" y2="${y.toFixed(1)}"/>
      <text class="tick" x="44" y="${(y + 4).toFixed(1)}" text-anchor="end">${v}%</text>`;
  }).join('');
}

function getFrontierPoints(modelKey) {
  const model = data.leaderboard[modelKey];
  const pts = [];
  for (const r of model.rows) {
    if (r.ood !== null && r.ood !== undefined) {
      pts.push({ ...r, partial: false });
    }
  }
  return pts;
}

function drawPareto() {
  const [modelKey, model] = models[activeModelIdx];
  const ax = costAxes[activeCostAxis];
  const pts = getFrontierPoints(modelKey).filter(p => p[ax.field] !== null && p[ax.field] !== undefined);
  const selectedH = data.harnesses[activeParetoHarness];
  const plot = $('#pareto-plot');

  // Dynamic clean x-axis range per model & metric
  let xMax, ticks;
  if (ax.id === 'wall') {
    xMax = modelKey === 'luna' ? 1000 : 680;
    ticks = modelKey === 'luna' ? [0, 250, 500, 750, 1000] : [0, 170, 340, 510, 680];
  } else if (ax.id === 'step') {
    xMax = modelKey === 'luna' ? 48 : 28;
    ticks = modelKey === 'luna' ? [0, 12, 24, 36, 48] : [0, 7, 14, 21, 28];
  } else {
    xMax = modelKey === 'luna' ? 40000 : (modelKey === 'neon' ? 5400 : 1300);
    ticks = modelKey === 'luna' ? [0, 10000, 20000, 30000, 40000] : (modelKey === 'neon' ? [0, 1350, 2700, 4050, 5400] : [0, 325, 650, 975, 1300]);
  }
  const yMax = modelKey === 'luna' ? 10 : 100;
  const yTicks = modelKey === 'luna' ? [0, 2.5, 5, 7.5, 10] : [0, 25, 50, 75, 100];
  const X = v => 52 + Math.min(1, Math.max(0, v / xMax)) * 472;
  const Y = v => 194 - (v / yMax) * 152;

  // Target upper-left zone (high OOD SR, low latency)
  const targetZone = `<path d="M52,42 L260,42 Q190,85 52,102 Z" fill="#4A8B53" fill-opacity=".10"/>`;
  const budgetLine = ax.id === 'wall' && xMax >= 300
    ? `<line x1="${X(300).toFixed(1)}" y1="42" x2="${X(300).toFixed(1)}" y2="194" stroke="#B05224" stroke-opacity=".55" stroke-width="1.2" stroke-dasharray="5 3"/>
       <text x="${(X(300) + 4).toFixed(1)}" y="53" class="tick" style="fill:#B05224;font-size:10px">300s</text>` : '';

  // Zero-shot horizontal reference
  const zs = pts.find(p => p.id === 'zero_shot');
  const zsLine = zs ? `<line x1="52" y1="${Y(zs.ood).toFixed(1)}" x2="524" y2="${Y(zs.ood).toFixed(1)}" stroke="#8A837A" stroke-width="1.1" stroke-dasharray="2 4"/>` : '';

  // Pareto curve on Astra Avg Wall connecting SEEK -> RPent -> EmbodiedEvo
  let frontierLine = '';
  if (modelKey === 'gpt63' && ax.id === 'wall') {
    const seq = ['seek', 'rpent', 'embodiedevo'].map(id => pts.find(p => p.id === id)).filter(Boolean);
    if (seq.length >= 2) {
      frontierLine = `<path d="M${seq.map(p => `${X(p[ax.field]).toFixed(1)},${Y(p.ood).toFixed(1)}`).join(' L')}" fill="none" stroke="#4A8B53" stroke-width="1.8" stroke-dasharray="5 4"/>`;
    }
  }

  // Non-overlapping label offsets tuned per backbone so all 7 points remain legible
  const offsetsByModel = {
    gpt63: {
      zero_shot: [11, 14, 'start'], seek: [-10, -6, 'end'], rpent: [-11, -10, 'end'],
      enpire: [11, 13, 'start'], embodiedevo: [11, -10, 'start'], aspire: [11, 5, 'start'], roborsi: [-12, -10, 'end']
    },
    neon: {
      enpire: [-11, -10, 'end'], roborsi: [-12, -10, 'end'], embodiedevo: [11, -8, 'start'],
      rpent: [-11, 14, 'end'], zero_shot: [-12, -8, 'end'], aspire: [11, 12, 'start'], seek: [-12, 13, 'end']
    },
    luna: {
      embodiedevo: [11, -9, 'start'], zero_shot: [-10, -10, 'end'], rpent: [11, -8, 'start'],
      enpire: [-10, -8, 'end'], aspire: [10, 14, 'start'], roborsi: [-12, -10, 'end'], seek: [-10, -10, 'end']
    }
  };
  const labelOffsets = offsetsByModel[modelKey] || offsetsByModel.gpt63;

  const dots = pts.map(p => {
    const h = harnessById(p.id);
    const cx = X(p[ax.field]);
    const cy = Y(p.ood);
    const isSel = h.id === selectedH.id;
    const [dx, dy, anc] = labelOffsets[p.id] || [10, -8, 'start'];
    const lx = Math.max(60, Math.min(516, cx + dx));
    const ly = Math.max(54, Math.min(188, cy + dy));
    const shortName = h.id === 'zero_shot' ? 'Zero-Shot' : h.name;
    const tip = `${h.name} · OOD ${p.ood.toFixed(1)}% · AT-SR(600) ${p.at600.toFixed(1)} · SPL_t ${p.timeSpl.toFixed(1)} · ${ax.label} ${fmtNum(p[ax.field], ax.unit === 's' ? 's' : ' ' + ax.unit)}`;
    return `<g ${markAttributes(tip, h.color)} data-hid="${h.id}">
      ${isSel ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="${h.color}" fill-opacity=".15"/>` : ''}
      ${svgMarker(h.shape, cx, cy, isSel ? 7.2 : 5.8, h.color, false)}
      <text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anc}" style="font:700 11px var(--sans);fill:${h.color}">${shortName}</text>
    </g>`;
  }).join('');

  const tickLabels = ticks.map(v => {
    const x = X(v);
    const txt = v >= 10000 ? (v / 1000) + 'k' : (v + 's');
    return `<line class="grid-line" x1="${x.toFixed(1)}" y1="42" x2="${x.toFixed(1)}" y2="194"/>
      <text class="tick" x="${x.toFixed(1)}" y="213" text-anchor="middle">${txt}</text>`;
  }).join('');

  plot.setAttribute('aria-label', `${model.label} OOD Macro SR versus ${ax.label}`);
  plot.innerHTML = `
    ${targetZone}${plotGrid(yMax, yTicks)}${tickLabels}${budgetLine}${zsLine}${frontierLine}
    <text x="52" y="21" class="chart-label">OOD Macro SR (${model.label}${model.isPilot ? ' · 9t Cohort' : ' · 30t Full'})</text>
    <text x="524" y="21" text-anchor="end" class="tick">← FASTER &amp; HIGHER ↑</text>
    <path class="axis-line" d="M52 42V194H524"/>
    ${dots}
    <text class="chart-label" x="288" y="238" text-anchor="middle">${ax.xTitle}</text>`;

  // Update harness profile caption with real measured metrics!
  const row = getFrontierPoints(modelKey).find(p => p.id === selectedH.id);
  if (row) {
    $('#pareto-note').innerHTML = `<strong>${markerSvg(selectedH.shape, selectedH.color, 13)} ${selectedH.name}</strong> · ${model.label}<br>`
      + `OOD <b>${row.ood.toFixed(1)}%</b> · AT-SR(600) <b>${row.at600.toFixed(1)}</b> · Time-SPL <b>${row.timeSpl.toFixed(1)}</b> · Avg Wall <b>${row.avgWall.toFixed(1)}s</b> (<b>${row.secPerStep.toFixed(1)} s/step</b>)`;
  }
}

function drawProfileChart(modelKey) {
  const model = data.leaderboard[modelKey];
  $('#profile-backbone').textContent = model.label + (model.isPilot ? ' (9t Cohort)' : ' (30t Full)');
  const labels = ['Dev', 'Scene', 'Object', 'Rule', 'Instr.', 'Emb.', 'Comp.'];
  const keys = ['dev', 'scene', 'object', 'task', 'instr', 'emb', 'comp'];
  const completed = model.rows.filter(r => r.ood !== null && r.ood !== undefined);
  const shownIds = modelKey === 'gpt63'
    ? ['embodiedevo', 'rpent', 'roborsi', 'zero_shot']
    : (modelKey === 'neon' ? ['enpire', 'roborsi', 'embodiedevo', 'zero_shot'] : ['embodiedevo', 'zero_shot', 'rpent', 'aspire']);
  const shown = shownIds.map(id => completed.find(r => r.id === id)).filter(Boolean);
  const yMax = modelKey === 'luna' ? 10 : 100;
  const yTicks = modelKey === 'luna' ? [0, 2.5, 5, 7.5, 10] : [0, 25, 50, 75, 100];

  const legendHtml = shown.map((r, idx) => {
    const h = harnessById(r.id);
    const lx = 128 + idx * 100;
    const nm = h.id === 'zero_shot' ? 'Zero-Shot' : h.name;
    return `<rect x="${lx}" y="11" width="9" height="9" rx="2" fill="${h.color}"/>
      <text x="${lx + 13}" y="20" style="font:600 11px var(--sans);fill:var(--ink-2)">${nm}</text>`;
  }).join('');

  const cols = keys.map((k, i) => {
    const cx = 86 + i * 67;
    const bw = 10, gap = 2;
    const totalW = shown.length * bw + (shown.length - 1) * gap;
    const x0 = cx - totalW / 2;
    const bars = shown.map((r, j) => {
      const h = harnessById(r.id);
      const val = r[k] ?? 0;
      const bh = Math.max(2, (val / yMax) * 152);
      const bx = x0 + j * (bw + gap);
      return `<rect x="${bx.toFixed(1)}" y="${(194 - bh).toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="2" fill="${h.color}" fill-opacity=".9"/>`;
    }).join('');
    const tipParts = shown.map(r => `${harnessById(r.id).name === 'Pure VLM Zero-Shot' ? 'Zero-Shot' : harnessById(r.id).name} ${r[k]?.toFixed(1) ?? '—'}%`).join(' · ');
    const tip = `${labels[i]} (${model.label}) — ${tipParts}`;
    return `<g ${markAttributes(tip, data.shiftAxes[i].color)}>
      <rect class="hit" x="${cx - 29}" y="36" width="58" height="184" rx="7"/>
      ${bars}
      <text class="axis-name" x="${cx}" y="213">${labels[i]}</text>
    </g>`;
  }).join('');

  $('#profile-plot').innerHTML = `
    ${plotGrid(yMax, yTicks)}
    <text x="52" y="20" class="chart-label">Dev</text>
    ${legendHtml}
    <path class="split-line" d="M119 32V198"/>
    <path class="axis-line" d="M52 42V194H524"/>
    ${cols}
    <text class="tick" x="288" y="238" text-anchor="middle">${modelKey === 'gpt63' ? 'Scene reaches 83.3%; Compositional (5-in-1) is hardest (10.0–60.0%)' : (modelKey === 'neon' ? 'Neon 30-task full suite (1,470 eps): ENPIRE leads OOD (48.3%) &amp; AT-SR (19.8 OOD / 20.3 all)' : 'GPT-6-Luna (1,470 eps) stalls below 7% across every split')}</text>`;
}

choices('#cost-axis', costAxes.map(a => a.label), i => {
  activeCostAxis = i;
  drawPareto();
});
choices('#pareto-legend', data.harnesses.map(h =>
  `${markerSvg(h.shape, h.color, 13)}<span>${h.id === 'zero_shot' ? 'Zero-Shot' : h.name}</span>`
), i => {
  activeParetoHarness = i;
  drawPareto();
}, activeParetoHarness);
$$('#pareto-legend button').forEach((button, i) => {
  button.style.setProperty('--chip-c', data.harnesses[i].color);
  button.onpointerenter = event => {
    if (event.pointerType === 'mouse' && i !== activeParetoHarness) button.click();
  };
});

// Official Provider Brand Marks (Google Gemini & OpenAI emblems, matching RoboWild style)
let gradientId = 0;
function providerLogo(provider, size = 18) {
  if (provider === 'google') {
    const gid = 'gem-' + ++gradientId;
    return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">
      <defs><linearGradient id="${gid}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#EA4335"/><stop offset="25%" stop-color="#FBBC05"/>
        <stop offset="47%" stop-color="#34A853"/><stop offset="68%" stop-color="#4285F4"/>
      </linearGradient></defs>
      <path fill="url(#${gid})" d="M12 2C12.7 7.6 16.4 11.3 22 12C16.4 12.7 12.7 16.4 12 22C11.3 16.4 7.6 12.7 2 12C7.6 11.3 11.3 7.6 12 2Z"/>
    </svg>`;
  }
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <path d="M22.2819 9.8211a5.9847 5.9847 0 0 0-.5157-4.9108 6.0462 6.0462 0 0 0-6.5098-2.9A6.0651 6.0651 0 0 0 4.9807 4.1818a5.9847 5.9847 0 0 0-3.9977 2.9 6.0462 6.0462 0 0 0 .7427 7.0966 5.98 5.98 0 0 0 .511 4.9107 6.051 6.051 0 0 0 6.5146 2.9001A5.9847 5.9847 0 0 0 13.2599 24a6.0557 6.0557 0 0 0 5.7718-4.2058 5.9894 5.9894 0 0 0 3.9977-2.9001 6.0557 6.0557 0 0 0-.7475-7.0729zm-9.022 12.6081a4.4755 4.4755 0 0 1-2.8764-1.0408l.1419-.0804 4.7783-2.7582a.7948.7948 0 0 0 .3927-.6813v-6.7369l2.02 1.1686a.071.071 0 0 1 .038.052v5.5826a4.504 4.504 0 0 1-4.4945 4.4944zm-9.6607-4.1254a4.4708 4.4708 0 0 1-.5346-3.0137l.142.0852 4.783 2.7582a.7712.7712 0 0 0 .7806 0l5.8428-3.3685v2.3324a.0804.0804 0 0 1-.0332.0615L9.74 19.9502a4.4992 4.4992 0 0 1-6.1408-1.6464zM2.3408 7.8956a4.485 4.485 0 0 1 2.3655-1.9728V11.6a.7664.7664 0 0 0 .3879.6765l5.8144 3.3543-2.0201 1.1685a.0757.0757 0 0 1-.071 0l-4.8303-2.7865A4.504 4.504 0 0 1 2.3408 7.872zm16.5963 3.8558L13.1038 8.364 15.1192 7.2a.0757.0757 0 0 1 .071 0l4.8303 2.7913a4.4944 4.4944 0 0 1-.6765 8.1042v-5.6772a.79.79 0 0 0-.407-.667zm2.0107-3.0231l-.142-.0852-4.7735-2.7818a.7759.7759 0 0 0-.7854 0L9.409 9.2297V6.8974a.0662.0662 0 0 1 .0284-.0615l4.8303-2.7866a4.4992 4.4992 0 0 1 6.6802 4.66zM8.3065 12.863l-2.02-1.1638a.0804.0804 0 0 1-.038-.0567V6.0742a4.4992 4.4992 0 0 1 7.3757-3.4537l-.142.0805L8.704 5.459a.7948.7948 0 0 0-.3927.6813zm1.0976-2.3654l2.602-1.4998 2.6069 1.4998v2.9994l-2.5974 1.4997-2.6067-1.4997Z"/>
  </svg>`;
}
function providerBadge(provider, small = false) {
  return `<span class="provider-badge${small ? ' sm' : ''}">${providerLogo(provider, small ? 15 : 24)}</span>`;
}

const headers = labels => labels.map(label => `<th scope="col">${label}</th>`).join('');
function bestMap(rows, cols) {
  const best = {};
  for (const c of cols) {
    const vals = rows.map(r => r[c.key]).filter(v => v !== null && v !== undefined);
    if (!vals.length) continue;
    best[c.key] = c.lower ? Math.min(...vals) : Math.max(...vals);
  }
  return best;
}
function renderCells(row, cols, best) {
  return cols.map(c => {
    const v = row[c.key];
    if (v === null || v === undefined) return '<td class="score">—</td>';
    const isBest = !c.noBest && best[c.key] !== undefined && Math.abs(v - best[c.key]) < 1e-6;
    const cls = ['score', isBest ? 'best' : '', c.signed && v > 0 ? 'pos' : '', c.signed && v < 0 ? 'neg' : ''].filter(Boolean).join(' ');
    return `<td class="${cls}">${fmtNum(v, c.unit || '', c.signed)}</td>`;
  }).join('');
}

// Render clickable pinned foundation model cards with live completion pills
$('#backbone-cards').innerHTML = models.map(([, m], i) => `
  <button class="model-card" aria-pressed="${i === 0}">
    ${providerBadge(m.provider)}
    <div class="mc-meta"><strong>${m.label}</strong><small>${m.org}</small></div>
    <span class="mc-pill">${m.pill}</span>
  </button>`).join('');
const modelCards = $$('#backbone-cards .model-card');

const mainCols = [
  { key: 'dev', label: 'Dev' }, { key: 'scene', label: 'Scene' }, { key: 'object', label: 'Object' },
  { key: 'task', label: 'Rule' }, { key: 'instr', label: 'Instr.' }, { key: 'emb', label: 'Emb.' },
  { key: 'comp', label: 'Multi-Axis' }, { key: 'ood', label: 'OOD Macro' }, { key: 'score', label: 'OOD Score' },
  { key: 'at600Ood', label: 'AT-SR(600)' }, { key: 'timeSplOod', label: 'Time-SPL' },
  { key: 'gap', label: 'Gap', noBest: true }, { key: 'drsi', label: 'Δ<sub>RSI</sub>', signed: true }
];
const timeCols = [
  { key: 'allSr', label: 'SR (%)' }, { key: 'avgWall', label: 'Avg Wall', unit: 's', lower: true },
  { key: 'passWall', label: 'Pass Wall', unit: 's', lower: true }, { key: 'secPerStep', label: 's / Step', lower: true },
  { key: 'sr180', label: 'SR@180s' }, { key: 'sr240', label: 'SR@240s' }, { key: 'sr300', label: 'SR@300s' },
  { key: 'at300', label: 'AT-SR(300)' }, { key: 'at600', label: 'AT-SR(600)' },
  { key: 'timeSpl', label: 'Time-SPL' }, { key: 'tts', label: 'TTS', unit: 's', lower: true }
];
const pairedCols = [
  { key: 'sr', label: 'All-7 SR%' }, { key: 'ood', label: 'OOD SR%' },
  { key: 'avgWall', label: 'Avg Wall', unit: 's', lower: true }, { key: 'secPerStep', label: 's / Step', lower: true },
  { key: 'sr240', label: 'SR@240s' }, { key: 'sr300', label: 'SR@300s' }, { key: 'sr450', label: 'SR@450s' },
  { key: 'at300', label: 'AT-SR(300)' }, { key: 'at600', label: 'AT-SR(600)' },
  { key: 'timeSpl', label: 'Time-SPL' }, { key: 'tts', label: 'TTS', unit: 's', lower: true }
];

function showBoard(index) {
  let head, body, status, type;
  if (index < models.length) {
    activeModelIdx = index;
    const [key, model] = models[index];
    modelCards.forEach((c, i) => c.setAttribute('aria-pressed', i === index));
    type = 'main-board';
    status = model.status;
    drawPareto();
    drawProfileChart(key);
    const best = bestMap(model.rows, mainCols);
    head = `<tr>${headers(['Harness', ...mainCols.map(c => c.label)])}</tr>`;
    body = model.rows.map(row => {
      const h = harnessById(row.id);
      const tag = row.partialTag ? `<span class="partial-tag">${row.partialTag}</span>` : '';
      return `<tr><th scope="row">${hLabel(h)}${tag}</th>${renderCells(row, mainCols, best)}</tr>`;
    });
  } else if (index === models.length) {
    // Complete 7-Harness Time-Aware Leaderboard (Full 30-task GPT-6.3 Astra, 1,470 eps, sorted by AT-SR(600)!)
    type = 'cost-board';
    const rows = data.leaderboard.gpt63.rows.slice().sort((a, b) => b.at600 - a.at600);
    const best = bestMap(rows, timeCols);
    status = 'Complete 7-harness GPT-6.3 Astra time-aware leaderboard (30 tasks, 210 all-split eps/harness = 1,470 eps, ranked by AT-SR(600)). RPent overtakes EmbodiedEvo on every time-aware metric while RoboRSI collapses from #4 untimed to #7 dead last (8.8 AT-SR, 1.9% @ 300s).';
    head = `<tr>${headers(['Harness', ...timeCols.map(c => c.label)])}</tr>`;
    body = rows.map(row => `<tr><th scope="row">${hLabel(harnessById(row.id))}</th>${renderCells(row, timeCols, best)}</tr>`);
  } else if (index === models.length + 1) {
    // Complete 7-Harness Time-Aware Leaderboard (Full 30-task Gemini 4 Neon, 1,470 eps, sorted by AT-SR(600)!)
    type = 'cost-board';
    const rows = data.leaderboard.neon.rows.slice().sort((a, b) => b.at600 - a.at600);
    const best = bestMap(rows, timeCols);
    status = 'Complete 7-harness Gemini 4 Neon time-aware leaderboard (30 tasks, 210 all-split eps/harness = 1,470 eps, ranked by AT-SR(600)). ENPIRE leads AT-SR(600) (20.3) and Time-SPL (24.6), EmbodiedEvo leads strict AT-SR(300) (5.3), and RoboRSI collapses from #2 untimed (46.2%) to #5 (8.8 AT-SR, 0.5% @ 300s).';
    head = `<tr>${headers(['Harness', ...timeCols.map(c => c.label)])}</tr>`;
    body = rows.map(row => `<tr><th scope="row">${hLabel(harnessById(row.id))}</th>${renderCells(row, timeCols, best)}</tr>`);
  } else if (index === models.length + 2) {
    type = 'arm-board';
    const armCols = models.flatMap(([k]) => [{ key: k + 'S' }, { key: k + 'D' }]);
    const best = bestMap(data.armSplitRows, armCols);
    status = 'Single-arm vs. bimanual OOD Macro SR (%) across all 30 task families and all 3 completed backbones (15 families = 90 OOD eps each). On both Astra and Neon, Zero-Shot and ASPIRE drop sharply on bimanual tasks while structured code/skill harnesses excel (Astra: EmbodiedEvo 78.9%, RoboRSI 62.2%; Neon: ENPIRE 57.8%, RoboRSI 53.3%).';
    head = `<tr><th rowspan="2" scope="col">Harness</th>${models.map(([, m]) =>
      `<th colspan="2" scope="colgroup"><span class="board-tab">${providerBadge(m.provider, true)}${m.label}</span></th>`).join('')}</tr>
      <tr>${headers(models.flatMap(() => ['Single-Arm', 'Bimanual']))}</tr>`;
    body = data.armSplitRows.map(row => `<tr><th scope="row">${hLabel(harnessById(row.id))}</th>${renderCells(row, armCols, best)}</tr>`);
  } else {
    type = 'ablations';
    status = 'Complete 13 controlled protocol, budget (K=0/2/4/6/10), privileged 3D, Stage-2 isolation, thinking-effort (Low/Med/High), and cross-paradigm RPent ablations on GPT-6.3 Astra (6-domain balanced panel; 546 trajectory-verified episodes, Kendall τ = 0.81 vs. 30-task Astra).';
    const abCols = [
      { key: 'dev', label: 'Dev (%)' },
      { key: 'ood', label: 'OOD (%)' },
      { key: 'gap', label: 'Overfit Gap', signed: true },
      { key: 'dood', label: 'Δ<sub>OOD</sub>', signed: true },
      { key: 'at600', label: 'AT-SR<sub>OOD</sub>(600)' },
      { key: 'wall', label: 'Avg Wall (s)', unit: 's' }
    ];
    head = `<tr>${headers(['Ablation setting', ...abCols.map(c => c.label)])}</tr>`;
    body = data.ablationRows.map(row => row.group
      ? `<tr class="ab-group"><th scope="colgroup" colspan="${abCols.length + 1}">${row.group}</th></tr>`
      : `<tr><th scope="row">${row.setting}</th>${renderCells(row, abCols, {})}</tr>`);
  }
  $('#status').textContent = status;
  $('#scores').innerHTML = `<table class="${type}"><thead>${head}</thead><tbody>${body.join('')}</tbody></table>`;
  $('#scores').scrollLeft = 0;
  hideTip();
  $('#legend').hidden = false;
}
const markBoard = choices('#boards', [
  ...models.map(([, m]) => `<span class="board-tab">${providerBadge(m.provider, true)}${m.label}</span>`),
  'Time-Aware (Astra 30t)', 'Time-Aware (Neon 30t)', 'Single vs. Bimanual', 'Protocol Ablations'
], showBoard);
modelCards.forEach((c, i) => c.onclick = () => { markBoard(i); showBoard(i); });
showBoard(0);

// Real measured Results Analysis interactive SVGs (100% verified full 30-task Astra + Neon + Luna = 4,410 eps)
function drawResultsAnalysis() {
  // 1. Anytime Success Curves SR@t (60s-600s) across ALL 7 harnesses on GPT-6.3 Astra (210 eps each)
  const { times, series } = data.timeCurves;
  const cx0 = 52, cx1 = 520, cy0 = 36, cy1 = 186;
  const CX = t => cx0 + (t - 60) / 540 * (cx1 - cx0);
  const CY = v => cy1 - (v / 80) * (cy1 - cy0);
  const gridY = [0, 20, 40, 60, 80].map(v =>
    `<line class="grid-line" x1="${cx0}" y1="${CY(v).toFixed(1)}" x2="${cx1}" y2="${CY(v).toFixed(1)}"/>
     <text class="tick" x="${cx0 - 8}" y="${(CY(v) + 4).toFixed(1)}" text-anchor="end">${v}%</text>`).join('');
  const gridX = [60, 180, 300, 420, 540, 600].map(t =>
    `<text class="tick" x="${CX(t).toFixed(1)}" y="${cy1 + 15}" text-anchor="middle">${t}s</text>`).join('');
  const deadline300 = `<defs>
      <linearGradient id="rpFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#65487D" stop-opacity=".18"/><stop offset="100%" stop-color="#65487D" stop-opacity=".01"/>
      </linearGradient>
    </defs>
    <rect x="${cx0}" y="${cy0}" width="${(CX(300) - cx0).toFixed(1)}" height="${cy1 - cy0}" fill="#4A8B53" fill-opacity=".07"/>
    <path d="M${CX(60).toFixed(1)},${cy1} ${series[0].vals.slice(0, 5).map((v, i) => `L${CX(times[i]).toFixed(1)},${CY(v).toFixed(1)}`).join(' ')} L${CX(300).toFixed(1)},${cy1} Z" fill="url(#rpFill)"/>
    <line x1="${CX(300).toFixed(1)}" y1="${cy0}" x2="${CX(300).toFixed(1)}" y2="${cy1}" stroke="#B05224" stroke-width="1.5" stroke-dasharray="5 3"/>
    <rect x="${(CX(300) + 5).toFixed(1)}" y="${cy0 + 2}" width="92" height="17" rx="4" fill="#FFFDF9" stroke="#B05224" stroke-opacity=".42"/>
    <text x="${(CX(300) + 51).toFixed(1)}" y="${cy0 + 13.5}" text-anchor="middle" class="tick" style="fill:#B05224;font-weight:700;font-size:10px">300s deadline</text>`;
  const lines = series.map(s => {
    const h = harnessById(s.id);
    const pts = s.vals.map((v, i) => [CX(times[i]), CY(v), times[i], v]);
    const path = 'M' + pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' L');
    const ds = s.dashed ? ' stroke-dasharray="6 3.5"' : '';
    const dots = pts.filter(([, , t]) => [120, 180, 240, 300, 420, 600].includes(t)).map(([x, y, t, v]) =>
      `<g ${markAttributes(`${s.label} · SR@${t}s = ${v.toFixed(1)}% (210 eps)`, h.color)}>
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="8" class="hit"/>
        <circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" fill="${h.color}" stroke="#fff" stroke-width="1"/>
      </g>`).join('');
    return `<path d="${path}" fill="none" stroke="${h.color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"${ds}/>${dots}`;
  }).join('');
  const curveLegend = series.map((s, i) => {
    const h = harnessById(s.id);
    const row = i < 4 ? 0 : 1;
    const col = i < 4 ? i : i - 4;
    const lx = 26 + col * 128;
    const ly = 230 + row * 18;
    const ds = s.dashed ? ' stroke-dasharray="4 2"' : '';
    return `<line x1="${lx}" y1="${ly}" x2="${lx + 14}" y2="${ly}" stroke="${h.color}" stroke-width="2.3"${ds}/>
      <text x="${lx + 18}" y="${ly + 3.5}" style="font:600 10.5px var(--sans);fill:var(--ink-2)">${s.label}</text>`;
  }).join('');
  $('#curve-svg').innerHTML = `${deadline300}${gridY}${gridX}
    <path class="axis-line" d="M${cx0} ${cy0}V${cy1}H${cx1}"/>
    <text class="chart-label" x="${cx0}" y="20">SR@t (%) · All 7 Harnesses (30t)</text>
    <text class="tick" x="286" y="213" text-anchor="middle">Wall-clock budget t (seconds, incl. VLM thinking)</text>
    ${lines}${curveLegend}`;

  // 2. Time-Aware Rank Reversal across ALL 7 full-suite Astra harnesses (sorted by AT-SR(600))
  const a30 = data.leaderboard.gpt63.rows;
  const revOrder = [
    ['rpent', '#1 AT-SR'], ['embodiedevo', '#1 SR'], ['enpire', ''],
    ['aspire', ''], ['seek', 'Fastest'], ['zero_shot', 'Control'], ['roborsi', '#7 AT-SR']
  ];
  const revRows = revOrder.map(([id, tag]) => ({ ...a30.find(r => r.id === id), tag }));
  const rx0 = 112, rx1 = 482;
  const RX = v => rx0 + (v / 80) * (rx1 - rx0);
  const revLegend = [['#CEC6BA', 'Untimed SR%'], ['#255278', 'Time-SPL'], ['#184A3D', 'AT-SR(600)']].map(([c, l], i) =>
    `<rect x="${rx0 + i * 114}" y="10" width="10" height="10" rx="2" fill="${c}"/>
     <text x="${rx0 + i * 114 + 14}" y="19" style="font:600 11px var(--sans);fill:var(--ink-2)">${l}</text>`).join('');
  const revBars = revRows.map((r, i) => {
    const h = harnessById(r.id);
    const y = 34 + i * 39;
    const nm = h.id === 'zero_shot' ? 'Zero-Shot' : h.name;
    const tip = `${nm} · Untimed ${r.allSr.toFixed(1)}% · Time-SPL ${r.timeSpl.toFixed(1)} · AT-SR(600) ${r.at600.toFixed(1)} · Avg Wall ${r.avgWall.toFixed(1)}s`;
    const bars = [
      [r.allSr, '#CEC6BA', '#6B645C'],
      [r.timeSpl, '#255278', '#255278'],
      [r.at600, '#184A3D', '#184A3D']
    ].map(([v, col, tc], k) => {
      const bw = Math.max(2, RX(v) - rx0);
      return `<rect x="${rx0}" y="${y + k * 9.5}" width="${rx1 - rx0}" height="7.5" rx="2" fill="#F2EDE5"/>
        <rect x="${rx0}" y="${y + k * 9.5}" width="${bw.toFixed(1)}" height="7.5" rx="2" fill="${col}"/>
        <text x="${(rx0 + bw + 5).toFixed(1)}" y="${y + k * 9.5 + 7}" style="font:${k === 2 ? 700 : 500} 9.8px var(--mono);fill:${tc}">${v.toFixed(1)}</text>`;
    }).join('');
    return `<g ${markAttributes(tip, h.color)}>
      <rect class="hit" x="4" y="${y - 3}" width="512" height="34" rx="6"/>
      <text x="12" y="${y + 12}" style="font:700 11.8px var(--sans);fill:${h.color}">${nm}</text>
      ${r.tag ? `<text x="12" y="${y + 25}" style="font:600 9.2px var(--mono);fill:var(--ink-3)">${r.tag}</text>` : ''}
      ${bars}
    </g>`;
  }).join('');
  $('#reversal-svg').innerHTML = `${revLegend}${revBars}`;

  // 3. Per-Step VLM Thinking Latency (s/step) across ALL 7 full-suite Astra harnesses
  const speedRows = [
    { id: 'seek', sec: 4.1, note: '0.8× ZS · 137.5s avg · fastest', col: '#1B7A68' },
    { id: 'zero_shot', sec: 4.9, note: '1.0× baseline · 111.2s pass', col: '#57514A' },
    { id: 'rpent', sec: 7.5, note: '1.5× · #1 AT-SR (47.7)', col: '#65487D' },
    { id: 'enpire', sec: 8.8, note: '1.8× · gated policies', col: '#255278' },
    { id: 'aspire', sec: 8.8, note: '1.8× · 93.1% retention', col: '#184A3D' },
    { id: 'embodiedevo', sec: 9.4, note: '1.9× · #1 untimed SR (70.0%)', col: '#B05224' },
    { id: 'roborsi', sec: 23.8, note: '4.9× · 609.9s avg · #7 AT-SR (8.8)', col: '#A63838' }
  ];
  const lx0 = 114, lx1 = 442;
  const LX = v => lx0 + (v / 26) * (lx1 - lx0);
  $('#latency-bars').innerHTML = `
    <text x="12" y="18" class="tick">HARNESS (GPT-6.3 ASTRA · 30T)</text>
    <text x="506" y="18" class="tick" text-anchor="end">WALL TIME / STEP</text>
    ${speedRows.map((r, i) => {
      const h = harnessById(r.id);
      const y = 42 + i * 34;
      const bw = Math.max(4, LX(r.sec) - lx0);
      const nm = h.id === 'zero_shot' ? 'Zero-Shot' : h.name;
      const tip = `${nm}: ${r.sec.toFixed(1)} s/step (${r.note})`;
      return `<g ${markAttributes(tip, r.col)}>
        <rect class="hit" x="4" y="${y - 15}" width="512" height="30" rx="6"/>
        <text x="12" y="${y + 4}" style="font:700 12px var(--sans);fill:${r.col}">${nm}</text>
        <rect x="${lx0}" y="${y - 7.5}" width="${lx1 - lx0}" height="15" rx="4" fill="#F2EDE5" stroke="#E5DED2" stroke-width="0.6"/>
        <rect x="${lx0}" y="${y - 7.5}" width="${bw.toFixed(1)}" height="15" rx="4" fill="${r.col}" fill-opacity=".88"/>
        <text x="${(lx0 + bw + 7).toFixed(1)}" y="${y + 4}" style="font:700 11px var(--mono);fill:${r.col}">${r.sec.toFixed(1)}s</text>
        <rect x="466" y="${y - 8.5}" width="42" height="17" rx="8.5" fill="${r.col}" fill-opacity=".12"/>
        <text x="487" y="${y + 3.5}" text-anchor="middle" style="font:700 10px var(--mono);fill:${r.col}">${(r.sec / 4.9).toFixed(1)}×</text>
      </g>`;
    }).join('')}`;

  // 4. Cross-Backbone Interaction & Capacity Threshold (Full 30-task sweeps across ALL 3 backbones = 4,410 eps)
  const bbRows = [
    { label: 'Astra · EmbodiedEvo (30t)', metric: 'OOD SR', val: 68.9, sub: '+55.6% over 13.3% ZS', col: '#184A3D' },
    { label: 'Astra · RPent (30t)', metric: 'AT-SR(600)', val: 47.7, sub: '67.1%@300s · #1 time', col: '#65487D' },
    { label: 'Neon · ENPIRE (30t)', metric: 'OOD SR', val: 48.3, sub: '#1 Neon (+23.9% over ZS)', col: '#255278' },
    { label: 'Neon · ENPIRE (30t)', metric: 'AT-SR(600)', val: 20.3, sub: '424.5s · #1 Neon time', col: '#1B7A68' },
    { label: 'Neon · RoboRSI (30t)', metric: 'AT-SR(600)', val: 8.8, sub: '46.1% OOD → 607s (#5)', col: '#A63838' },
    { label: 'Luna · Best of 7 (30t)', metric: 'OOD SR', val: 2.2, sub: '1,470 eps floor', col: '#8A837A' }
  ];
  const bx0 = 212, bx1 = 452;
  const BX = v => bx0 + (v / 100) * (bx1 - bx0);
  $('#backbone-bars').innerHTML = `
    <text x="12" y="18" class="tick">BACKBONE · FINDING</text>
    <text x="506" y="18" class="tick" text-anchor="end">SCORE (0–100)</text>
    ${bbRows.map((r, i) => {
      const y = 42 + i * 38;
      const bw = Math.max(4, BX(r.val) - bx0);
      const tip = `${r.label} · ${r.metric} = ${r.val.toFixed(1)} (${r.sub})`;
      return `<g ${markAttributes(tip, r.col)}>
        <rect class="hit" x="4" y="${y - 16}" width="512" height="34" rx="6"/>
        <text x="12" y="${y + 1}" style="font:700 11.5px var(--sans);fill:var(--ink)">${r.label}</text>
        <text x="12" y="${y + 13}" style="font:500 9.5px var(--mono);fill:var(--ink-3)">${r.metric} · ${r.sub}</text>
        <rect class="empty-track" x="${bx0}" y="${y - 7}" width="${bx1 - bx0}" height="14" rx="5"/>
        <rect x="${bx0}" y="${y - 7}" width="${bw.toFixed(1)}" height="14" rx="5" fill="${r.col}" fill-opacity=".86"/>
        <text x="506" y="${y + 4}" text-anchor="end" style="font:700 12px var(--mono);fill:${r.col}">${r.val.toFixed(1)}</text>
      </g>`;
    }).join('')}`;
}
drawResultsAnalysis();

// Citation
let revertCopy;
$('#copy').onclick = async () => {
  const button = $('#copy');
  let copied = false;
  try {
    await navigator.clipboard.writeText($('#bibtex').textContent);
    copied = true;
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren($('#bibtex'));
    copied = document.execCommand('copy');
    if (copied) selection.removeAllRanges();
  }
  button.innerHTML = copied ? icon('check') + 'Copied' : 'Select & copy';
  clearTimeout(revertCopy);
  revertCopy = setTimeout(() => button.innerHTML = icon('copy') + 'Copy BibTeX', 2000);
};
