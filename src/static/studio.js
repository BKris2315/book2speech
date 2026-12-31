const $ = id => document.getElementById(id);
let job, config, controller, inspectId = 0, previewURL, appliedPages = null;
const multilingual = ['xtts','omnivoice','zonos','supertonic'];
const checked = () => [...document.querySelectorAll('#chapters input:checked')];

function status(message, error=false) {
  $('status').textContent = message;
  $('status').classList.toggle('error', error);
}

async function request(path, body) {
  const options = body ? {method:'POST', body, headers:{'X-Studio':'1', ...(typeof body==='string' ? {'Content-Type':'application/json'} : {})}, signal:controller?.signal} : {};
  const response = await fetch(path, options);
  if (!response.ok) {
    const data = await response.json();
    throw Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  }
  return response;
}

function cloning() {
  return ['omnivoice','zonos'].includes($('engine').value) && $('mode').value === 'clone';
}

function showMode() {
  const zonos = $('engine').value === 'zonos';
  $('mode').options[0].text = zonos ? 'Built-in voice' : 'Design a voice';
  $('design').hidden = cloning() || zonos;
  if (zonos) $('speaker').hidden = cloning();
  $('reference').hidden = !cloning();
}

function attachReference(form) {
  const clip = $('recording').files[0];
  if (!clip) throw Error('Choose a voice sample first.');
  if (clip.size > 16 * 1024 * 1024) throw Error('Choose a voice sample up to 16 MiB.');
  form.set('sample', clip);
  form.set('ref_text', $('transcript').value.trim());
}

function refreshEngine() {
  const engine = $('engine').value;
  document.querySelectorAll('[data-for]').forEach(el => {
    el.hidden = !el.dataset.for.split(' ').includes(engine);
  });
  showMode();
  $('voice').replaceChildren(...config.voices[engine].map(v => new Option(v.id,v.id)));
  $('model').value = '';
  $('advanced').open = engine === 'moss';
  $('sample').value = config.samples[multilingual.includes(engine) ? $('language').value : 'en'];
  $('clip').hidden = true;
}

function settings() {
  const engine = $('engine').value;
  const style = ['gender','pitch','delivery'].map(id => $(id).value).filter(Boolean).join(', ');
  return {
    engine_name:engine, language:multilingual.includes(engine) ? $('language').value : 'en',
    style_prompt:engine==='zonos' ? $('controls').value : cloning() ? '' : engine==='omnivoice' ? style : engine==='parler' ? $('style').value : '',
    voice:cloning() ? '' : $('voice').value, speed:+$('speed').value, steps:+$('steps').value,
    model_name:$('model').value.trim() || null, lang_code:$('code').value,
    flexible_chunks:$('flexible').checked, max_chunk_chars:+$('size').value, output_format:$('format').value,
    pdf_pages:appliedPages || '', chapter_spec:checked().map(el => el.value).join(',')
  };
}

function pageSpec() {
  if ($('multiple').checked) return $('pages').value.trim() || null;
  const first = $('firstPage').value, last = $('lastPage').value;
  if (!first || !last) return null;
  return first === '1' && last === $('lastPage').max ? '' : first + '-' + last;
}

function pageMode() {
  $('bounds').hidden = $('multiple').checked;
  $('intervalField').hidden = !$('multiple').checked;
  $('firstPage').disabled = $('lastPage').disabled = $('multiple').checked;
  selection();
}

function resetBounds(total) {
  $('multiple').checked = false;
  $('pages').value = '';
  $('firstPage').max = $('lastPage').max = String(total);
  $('firstPage').value = '1';
  $('lastPage').value = String(total);
  pageMode();
}

function selection() {
  const total = $('chapters').childElementCount;
  const count = checked().length;
  $('stats').textContent = count + ' of ' + total + ' selected';
  $('all').textContent = count===total ? 'Clear all' : 'Select all';
  const stale = appliedPages === null || appliedPages !== pageSpec();
  $('generate').disabled = !!controller || !count || stale;
  $('applyPages').disabled = !stale;
}

async function inspect(pages = '') {
  if (pages === null) return status('Enter a page range or choose All pages.', true);
  appliedPages = null;
  const id = ++inspectId;
  const book = $('book').files[0];
  $('chapters').replaceChildren();
  $('contents').hidden = true;
  $('drop').classList.toggle('loaded', !!book);
  $('fileName').textContent = book?.name || 'Drop a book here';
  selection();
  if (!book) return status('Choose a book to get started.');
  const form = new FormData();
  form.set('book',book);
  form.set('pages',pages);
  status('Reading book…');
  try {
    const data = await (await request('/inspect',form)).json();
    if (id !== inspectId) return;
    if (!pages) resetBounds(data.page_count);
    appliedPages = pages;
    $('range').hidden = false;
    const unit = data.page_kind === 'PDF' ? 'PDF pages' : 'virtual pages · 1,800 characters each';
    $('pageInfo').textContent = data.page_count + ' ' + unit + ' · Applied ' + (pages || 'all');
    for (const chapter of data.chapters) {
      const row = document.createElement('label');
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = true;
      box.value = chapter.index;
      row.append(box, chapter.title + ' · ' + chapter.words.toLocaleString() + ' words');
      $('chapters').append(row);
    }
    $('contents').hidden = false;
    selection();
    status(data.title + ' is ready.');
  } catch (e) {
    if (id===inspectId) status(e.message,true);
  }
}

function running(active) {
  job = null;
  controller = active ? new AbortController() : null;
  $('controls').disabled = active;
  $('stop').hidden = !active;
  selection();
}

async function preview() {
  running(true);
  status('Preparing voice… The first run may download model weights.');
  $('clip').hidden = true;
  try {
    let response;
    const text = $('sample').value;
    if (cloning()) {
      const form = new FormData();
      attachReference(form);
      form.set('options', JSON.stringify(settings()));
      form.set('text', text);
      response = await request('/preview/reference', form);
    } else {
      response = await request('/preview', JSON.stringify({settings:settings(),text}));
    }
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = URL.createObjectURL(await response.blob());
    $('clip').src = previewURL;
    $('clip').hidden = false;
    $('clip').play().catch(() => {});
    status('Preview ready.');
  } catch(e) { failure(e); }
  finally { running(false); }
}

function failure(e) {
  if (e.name==='AbortError') status('Stopped. The current model call may still be finishing.');
  else status(e.message,true);
}

function link(url,title) {
  const a = document.createElement('a');
  a.href = url;
  a.textContent = title;
  a.download = '';
  return a;
}

function update(event) {
  const {type,chapter_position:pos,total_chapters:total,chapter_title:title} = event;
  if (type==='job') job = event.job;
  if (type==='stopped') status('Stopped. Finished chapters are saved.');
  if (type==='error') throw Error(event.message);
  if (type==='segment_start' || type==='segment_done') {
    const done = event.segment_index - (type==='segment_start' ? 1 : 0);
    $('progress').value = (pos-1 + done/event.total_segments)/total;
    status(title + ' · Chapter ' + pos + '/' + total + ' · Segment ' + event.segment_index + '/' + event.total_segments);
  }
  if (type==='chapter_done') {
    $('results').hidden = false;
    const track = document.createElement('div');
    track.className = 'track';
    const audio = new Audio();
    audio.preload = 'none';
    audio.controls = true;
    audio.src = event.url;
    track.append(title + ' · ' + Math.round(event.seconds) + ' s',audio,link(event.url,'Save'));
    $('tracks').append(track);
  }
  if (type==='complete') {
    $('progress').value = 1;
    $('links').append(link(event.manifest,'Manifest'),link(event.url,'Download ZIP'));
    status('Saved to ' + event.output_dir);
  }
}

async function generate(e) {
  e.preventDefault();
  if ($('generate').disabled || controller) return;
  const form = new FormData();
  if (cloning()) {
    try { attachReference(form); }
    catch (e) { return failure(e); }
  }
  form.set('book',$('book').files[0]);
  form.set('options',JSON.stringify(settings()));
  running(true);
  $('results').hidden = true;
  $('links').replaceChildren();
  $('tracks').replaceChildren();
  $('progress').hidden = false;
  $('progress').value = 0;
  status('Preparing narrator… The first run may download model weights.');
  try {
    const response = await request('/render',form);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = '';
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      const lines = (pending+value).split('\n');
      pending = lines.pop();
      lines.filter(Boolean).forEach(line => update(JSON.parse(line)));
    }
  } catch(e) { failure(e); }
  finally { running(false); }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $('theme').textContent = theme === 'dark' ? 'Light' : 'Dark';
}

async function init() {
  const key = 'book2speech-theme';
  try { applyTheme(localStorage.getItem(key) === 'dark' ? 'dark' : 'light'); }
  catch { applyTheme('light'); }
  $('theme').onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem(key, next); } catch { /* Private browsing */ }
  };
  $('controls').disabled = true;
  config = await (await request('/config')).json();
  $('engine').value = config.engine;
  $('book').accept = config.formats.join(',');
  $('formats').textContent = config.formats.filter(f=>f!=='.docsx').map(f=>f.slice(1).toUpperCase()).join(' · ');
  $('book').onchange = () => {
    $('range').hidden = true;
    resetBounds(1);
    inspect();
  };
  $('multiple').onchange = pageMode;
  $('applyPages').onclick = () => inspect(pageSpec());
  $('allPages').onclick = () => {
    resetBounds($('lastPage').max);
    if (appliedPages !== '') inspect();
  };
  $('range').oninput = selection;
  $('range').onkeydown = event => {
    if (event.key === 'Enter' && event.target.tagName === 'INPUT') {
      event.preventDefault();
      inspect(pageSpec());
    }
  };
  $('chapters').onchange = selection;
  $('all').onclick = () => {
    const select = checked().length !== $('chapters').childElementCount;
    document.querySelectorAll('#chapters input').forEach(box=>box.checked=select);
    selection();
  };
  $('mode').onchange = showMode;
  $('recording').onchange = () => $('transcript').value = '';
  $('engine').onchange = refreshEngine;
  $('language').onchange = () => $('sample').value = config.samples[$('language').value];
  $('controls').oninput = e => {
    if (!e.target.closest('#range') && !['book','format','size','flexible'].includes(e.target.id)) {
      $('clip').pause();
      $('clip').hidden = true;
    }
  };
  $('speed').oninput = () => $('rate').value = Number($('speed').value).toFixed(2)+'×';
  $('preview').onclick = preview;
  $('studio').onsubmit = generate;
  $('stop').onclick = async () => {
    if (!job) return controller?.abort();
    status('Stopping after this segment…');
    try { await request('/stop/'+job, '{}'); }
    catch(e) { failure(e); }
  };
  refreshEngine();
  $('controls').disabled = false;
}
init().catch(e=>status(e.message,true));
