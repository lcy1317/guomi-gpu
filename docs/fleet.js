'use strict';

const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const en = query.get('lang') === 'en';
const t = (zh, english) => en ? english : zh;
const fmt = (n, digits = 2) => Number(n).toLocaleString('en-US', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const unique = list => [...new Set(list)];
const element = (tag, text = '', css = '') => {
  const el = document.createElement(tag);
  el.className = css;
  el.textContent = text;
  return el;
};
const rows = typeof fleetRows === 'undefined' ? [] : fleetRows;
const environment = id => id === 'bare-metal' ? t('裸机', 'Bare metal') : id;
const peer = r => r.project + ' · ' + r.device;
const power = r => Number(r.power_limit_w) > 0 ? ' · ' + Number(r.power_limit_w) + ' W' : '';
const hardware = r => environment(r.environment) + power(r);
const board = r => [r.gpu, r.environment, r.power_limit_w, r.driver].join('|');
const boards = new Map(rows.map(r => [board(r), r]));
const ratioText = r => fmt(r.speedup, Math.abs(+r.speedup - 1) < .005 ? 3 : 2) + '×';
const ratio = r => element('b', ratioText(r), +r.speedup < 1 ? 'ratio loss' : 'ratio');
const size = r => {
  const b = +r.bytes_per_item;
  const item = b >= 1048576 ? b / 1048576 + ' MiB' : b >= 1024 ? b / 1024 + ' KiB' : b + ' B';
  return +r.batch === 1 ? item : fmt(r.batch, 0) + ' × ' + item;
};
const scopeNames = {
  full1024: t('完整摘要 · 显存内', 'Full digest · device'),
  full1024_copy: t('完整摘要 · 含拷贝', 'Full digest · copies'),
  compress64: t('预填充单块', 'Pre-padded block'),
  resident: t('显存内', 'Device resident'),
  copy: t('含双向拷贝', 'With transfers'),
  public: t('公开接口', 'Host API')
};
// The counter normalization is timed. Keep the adapter visible on every such row.
const scope = r => r.scope === 'resident_be' ? 'resident' : r.scope;
const adapter = r => r.scope === 'resident_be' ? t(' · 大端适配', ' · BE adapter') : '';
const timing = r => {
  const assist = r.host_assist === 'on' ? t(' · 开协同', ' · assisted') :
    r.scope === 'public' ? t(' · 关协同', ' · unassisted') : '';
  return (scopeNames[scope(r)] || r.scope) + assist;
};
const task = r => [r.algorithm, scope(r), r.batch, r.bytes_per_item, r.host_assist, r.binding].join('-');
const tasks = [...new Map(rows.map(r => [task(r), r])).values()].sort((a, b) =>
  a.algorithm.localeCompare(b.algorithm) ||
  Object.keys(scopeNames).indexOf(scope(a)) - Object.keys(scopeNames).indexOf(scope(b)) ||
  a.host_assist.localeCompare(b.host_assist) || a.bytes_per_item - b.bytes_per_item);
const label = r => [r.algorithm, size(r), timing(r)].join(' · ');
const options = (id, items, value) => {
  $(id).replaceChildren(...items.map(([key, name]) => new Option(name, key)));
  if (items.some(([key]) => key === value)) $(id).value = value;
};
const filterFields = ['environment', 'gpu', 'workload', 'project'];

function showDetails(gpu = '') {
  for (const field of filterFields) $(field).selectedIndex = 0;
  $('gpu').value = gpu;
  $('workload').value = $('task').value;
  drawTable();
  remember();
}

function bars(r, max) {
  const rates = element('div', '', 'rates');
  for (const field of ['opensmx_rate', 'baseline_rate']) {
    const own = field === 'opensmx_rate';
    const line = element('div', '', own ? 'own' : 'peer');
    const project = own ? 'OpenSMX' : r.project.split('/').pop();
    const backend = own ? (r.host_assist === 'on' ? t('CUDA · 开协同', 'CUDA · assist on') : 'CUDA') : r.device;
    const source = element('span', '', 'implementation');
    source.title = own ? 'OpenSMX v15 · ' + backend : peer(r) + adapter(r);
    source.append(element('strong', project), element('span', backend, 'backend'));
    if (!own && r.scope === 'resident_be') {
      source.append(element('span', t('大端适配', 'BE adapter'), 'backend'));
    }
    const track = element('span', '', 'track');
    const bar = element('i');
    bar.style.width = (r[field] / max * 100) + '%';
    track.append(bar);
    track.setAttribute('aria-hidden', 'true');
    const rate = element('span', fmt(r[field]), 'throughput');
    rate.append(element('span', ' Gb/s', 'unit'));
    line.append(source, track, rate);
    rates.append(line);
  }
  return rates;
}

function chooseWorkload(preferred) {
  const available = rows.filter(r => task(r) === $('task').value);
  options('peer', [
    ['', t('每张卡上吞吐最高的对照', 'Fastest peer on each GPU')],
    ...unique(available.map(peer)).sort().map(key => [key, key])
  ], preferred);
  for (const button of $('shortcuts').children) {
    button.setAttribute('aria-pressed', button.textContent === available[0].algorithm);
  }
  drawChart();
}

function drawChart() {
  const matching = rows.filter(r => task(r) === $('task').value &&
    (!$('peer').value || peer(r) === $('peer').value));
  // Select the full paired record by baseline rate, never by OpenSMX rate or ratio.
  const selected = new Map();
  for (const r of matching) {
    const current = selected.get(board(r));
    if (!current || +r.baseline_rate > +current.baseline_rate) selected.set(board(r), r);
  }
  const pairs = [...selected.values()].sort((a, b) => b.opensmx_rate - a.opensmx_rate);
  const max = Math.max(...pairs.flatMap(r => [+r.opensmx_rate, +r.baseline_rate]));
  $('chart-title').textContent = label(pairs[0]);
  const info = [];
  if (!$('peer').value) info.push(t('每张卡从当前负载的实测项目中选吞吐最高的对照，保留同轮 OpenSMX 数据。',
    'Each GPU shows the fastest measured peer for this workload alongside its paired OpenSMX result.'));
  if (unique(pairs.map(peer)).length === 1) {
    const first = pairs[0];
    info.push(t('蓝条是 ' + first.project + ' 的 ' + first.device + ' 实测成绩。',
      'Blue bars show ' + first.project + ' using ' + first.device + '.'));
  }
  if (pairs[0].scope === 'compress64') info.push(t('每条 55 B 消息预填充成 64 B，按 64 B 计量。',
    'Each 55 B message is pre-padded and counted as a 64 B block.'));
  if (pairs[0].algorithm === 'SM3' && pairs[0].scope !== 'compress64') info.push(t(
    '每条消息独立填充并计算完整摘要。', 'Each message is padded and hashed independently.'));
  if (matching.some(adapter)) info.push(t('大端适配版计入计数器字节序转换，仅测 CTR32 加密。',
    'The adapted kernel includes counter byte-order conversion and measures CTR32 encryption only.'));
  if (pairs[0].scope === 'public') info.push(t('计入初始化、传输、计算与清理。', 'Includes setup, transfers, computation and cleanup.'));
  if (['copy','full1024_copy'].includes(pairs[0].scope)) info.push(t('预分配缓冲区，计入上传、计算和下载。', 'Upload, computation and download use preallocated buffers.'));
  if (pairs[0].algorithm === 'SM4-ECB') info.push(t('ECB 使用单密钥，计时范围仅含设备计算。',
    'ECB uses a single key and measures device work only.'));
  if (pairs.some(r => r.baseline === 'BESTICSP')) info.push(t('SM4-CTR 仓库取其 ECB 内核。',
    'The SM4-CTR repository supplies its ECB kernel here.'));
  $('context').textContent = info.join(en ? ' ' : '');
  const sorted = pairs.map(r => +r.speedup).sort((a,b) => a - b);
  const n = sorted.length;
  const median = (sorted[Math.floor((n - 1) / 2)] + sorted[Math.floor(n / 2)]) / 2;
  $('coverage-task').textContent = selected.size + ' / ' + boards.size +
    t(' 张卡 · 倍率中位数 ', ' GPUs · median ') + fmt(median) + '×';
  $('chart').replaceChildren();
  for (const r of [...pairs, ...[...boards.values()].filter(item => !selected.has(board(item)))]) {
    const row = element('div', '', 'device-row');
    const name = element('div');
    const present = selected.has(board(r));
    const link = element(present ? 'a' : 'b', r.gpu);
    if (present) {
      link.href = '#details';
      link.onclick = () => showDetails(board(r));
    }
    name.append(link, element('small', hardware(r)));
    row.append(name);
    if (present) {
      row.append(bars(r, max), ratio(r));
    } else {
      row.append(element('small', '—', 'missing'));
    }
    $('chart').append(row);
  }
}

function drawTable() {
  const filtered = rows.filter(r => (!$('gpu').value || board(r) === $('gpu').value) &&
    (!$('environment').value || r.environment === $('environment').value) &&
    (!$('project').value || peer(r) === $('project').value) &&
    (!$('workload').value || task(r) === $('workload').value));
  $('count').textContent = filtered.length + ' / ' + rows.length + t(' 组', ' pairs');
  $('grid').scrollTop = 0;
  $('records').replaceChildren();
  for (const r of filtered) {
    const row = element('tr');
    function cell(value, sub) {
      const td = element('td');
      td.append(value);
      if (sub) td.append(element('small', sub));
      row.append(td);
    }
    cell(r.gpu, hardware(r) + (r.driver ? ' · ' + r.driver : ''));
    cell(r.algorithm + ' · ' + size(r), timing(r) + adapter(r));
    cell(r.project, r.device + (r.revision ? ' · ' + r.revision.slice(0, 7) : ''));
    cell(r.samples);
    cell(fmt(r.opensmx_rate));
    cell(fmt(r.baseline_rate));
    cell(ratio(r));
    cell(r.process_ratio_min && r.process_ratio_max ?
      fmt(r.process_ratio_min, 3) + '–' + fmt(r.process_ratio_max, 3) + '×' : '—');
    $('records').append(row);
  }
  if (!filtered.length) {
    const cell = $('records').insertRow().insertCell();
    cell.colSpan = 8;
    cell.textContent = t('本次没有匹配的记录，请重置筛选。', 'No matching pairs. Reset the filters.');
  }
}

function address(english) {
  const url = new URL(location.href);
  url.searchParams.set('lang', english ? 'en' : 'zh');
  for (const name of ['task', 'peer', 'retask', ...filterFields]) {
    if ($(name).selectedIndex > 0) url.searchParams.set(name, $(name).value);
    else url.searchParams.delete(name);
  }
  return url;
}
function remember() {
  if (location.protocol.startsWith('http')) history.replaceState(null, '', address(en));
}

if (en) {
  document.documentElement.lang = 'en';
  document.title = 'OpenSMX v15 · GPU comparisons';
  document.querySelectorAll('[data-en]').forEach(el => el.textContent = el.dataset.en);
  $('home').href = 'index.html?lang=en';
  $('local').href = 'compare.html?lang=en';
  $('lang').textContent = '中文';
}
if (location.hostname === 'lcy1317.github.io') {
  $('guide').href = 'https://github.com/lcy1317/guomi-gpu/blob/main/benchmarks/comparisons/fleet/README.md';
  $('reference').href = 'https://github.com/lcy1317/guomi-gpu/blob/main/benchmarks/comparisons/fleet/reference/v15_fleet.csv';
}
$('lang').onclick = () => location.assign(address(!en));
if (rows.length) {
  const environments = unique(rows.map(r => r.environment));
  $('coverage').append(
    element('strong', boards.size + t(' 张卡 · ', ' GPUs · ') +
      unique(rows.map(r => r.project)).length + t(' 个对照项目 · ', ' peers · ') +
      rows.length + t(' 组实测', ' pairs')),
    element('span', environments.map(id => environment(id) + ' × ' +
      [...boards.values()].filter(r => r.environment === id).length).join(' · ')));
  for (const algo of unique(tasks.map(r => r.algorithm))) {
    const button = element('button', algo);
    button.onclick = () => {
      $('task').value = task(tasks.find(r => r.algorithm === algo));
      chooseWorkload();
      remember();
    };
    $('shortcuts').append(button);
  }
  const choices = tasks.map(r => [task(r), label(r)]);
  options('task', choices, query.get('task'));
  options('environment', [['', t('全部环境', 'All environments')], ...environments.map(id => [id, environment(id)])], query.get('environment'));
  options('gpu', [['', t('全部显卡', 'All GPUs')], ...[...boards].map(([id, r]) => [id, r.gpu + ' · ' + hardware(r)])], query.get('gpu'));
  options('workload', [['', t('全部负载', 'All workloads')], ...choices], query.get('workload'));
  options('project', [['', t('全部对照项目', 'All peers')], ...unique(rows.map(peer)).sort().map(id => [id, id])], query.get('project'));
  $('task').onchange = () => { chooseWorkload($('peer').value); remember(); };
  $('peer').onchange = () => { drawChart(); remember(); };
  $('match').onclick = () => showDetails();
  for (const id of filterFields) $(id).onchange = () => { drawTable(); remember(); };
  $('reset').onclick = () => {
    for (const id of filterFields) $(id).selectedIndex = 0;
    drawTable();
    remember();
  };
  chooseWorkload(query.get('peer'));
  drawTable();
}

// Pick one whole pair per GPU and workload independently of the chart filters.
function overview() {
  const grid = $('heatmap');
  const title = grid.createTHead().insertRow();
  title.append(element('th', 'GPU'));
  const groups = [...new Set(tasks.map(r => r.algorithm))];
  for (const algo of groups) {
    const cell = element('th',algo,'group-start');
    cell.colSpan = tasks.filter(r => r.algorithm === algo).length;
    cell.scope = 'colgroup';
    title.append(cell);
  }
  const labels = grid.tHead.insertRow();
  labels.append(element('th',t('吞吐比','Ratio')));
  const first = i => !i || tasks[i-1].algorithm !== tasks[i].algorithm;
  tasks.forEach((r, i) => {
    const column = element('th',r.algorithm === 'SM3' ? (+r.bytes_per_item === 64 ? '64 B':'1 KiB') : size(r),
      first(i) ? 'group-start' : '');
    const short = {full1024:t('显存','Device'),compress64:t('单块','Block'),
      full1024_copy:t('拷贝','Copies'),resident:t('显存','Device'),copy:t('拷贝','Copies'),
      public:r.host_assist === 'on' ? t('协同','Assist') : t('接口','Host')};
    column.append(element('small',short[scope(r)]));
    column.title=label(r);
    column.scope='col';
    labels.append(column);
  });
  let total=0, wins=0;
  const body = grid.createTBody();
  for (const [id, hw] of boards) {
    const row = body.insertRow();
    const header = element('th', hw.gpu);
    header.scope='row';
    row.append(header);
    const candidates=rows.filter(r => board(r) === id);
    tasks.forEach((test,i)=>{
      const cell=row.insertCell();
      if (first(i)) cell.className='group-start';
      const best=candidates.filter(r => task(r) === task(test)).sort((a,b)=> b.baseline_rate-a.baseline_rate)[0];
      if (!best) { cell.textContent='—'; return; }
      const x=+best.speedup;
      total++;
      if (x>1) wins++;
      const varies = +best.process_ratio_min < 1 && +best.process_ratio_max > 1;
      const link=element('a', ratioText(best) + (varies ? '*' : ''), x<1 ? 'loss' : '');
      link.style.setProperty('--shade',String(Math.min(0.46,0.09+0.085*Math.log2(Math.max(1,x)))));
      link.title=[hw.gpu,label(best), peer(best)+adapter(best)].join(' · ');
      link.setAttribute('aria-label',link.title+' '+link.textContent);
      link.href='#details';
      link.onclick=()=>{ $('task').value=task(best); chooseWorkload(); showDetails(id); };
      cell.append(link);
    });
  }
  $('outcomes').textContent = t('OpenSMX 在 '+total+' 个设备和负载组合中领先 '+wins+' 个。接口列关闭 CPU 协同，协同列开启。拷贝列含双向传输。',
    'OpenSMX led in '+wins+' of '+total+' GPU and workload pairs. Host disables CPU assist. Assist enables it. Copies include both directions.');
}
if (rows.length) overview();

// A separate comparison keeps each model's original observation in the grid.
if (typeof fleetRechecks !== 'undefined' && fleetRechecks.length) {
  const select = $('retask');
  const models = unique(fleetRechecks.map(r => r.gpu));
  const choices = tasks.slice().sort((a,b) => {
    const focus = r => r.scope === 'public' && +r.bytes_per_item === 108 * 1024 * 1024;
    return Number(focus(b)) - Number(focus(a));
  });
  options('retask', choices.map(r => [task(r), label(r)]), query.get('retask'));
  function retests() {
    const body = $('rechecks');
    body.replaceChildren();
    for (const gpu of models) {
      for (const source of [rows, fleetRechecks]) {
        const r = source.filter(row => row.gpu === gpu && task(row) === select.value)
          .sort((a,b) => b.baseline_rate - a.baseline_rate)[0];
        if (!r) continue;
        const tr = body.insertRow();
        const tag = source === rows ? t('主表', 'Main') :
          r.environment === 'bare-metal' ? t('解锁', 'Unlocked') : t('换机', 'New host');
        tr.insertCell().append(gpu, element('small', tag + ' · ' + hardware(r)));
        tr.insertCell().append(r.logical_cpus + ' / ' + r.pcie_gen_max + '.0 ×' + r.pcie_width_max);
        tr.insertCell().append(fmt(r.memory_clock_max_mhz, 0) + ' MHz');
        tr.insertCell().append(r.project, element('small',r.device + adapter(r)));
        tr.insertCell().append(fmt(r.opensmx_rate));
        tr.insertCell().append(fmt(r.baseline_rate));
        tr.insertCell().append(ratio(r));
      }
    }
  }
  select.onchange = () => { retests(); remember(); };
  $('see-retest').onclick = () => { select.value = $('task').value; retests(); remember(); };
  retests();
}
