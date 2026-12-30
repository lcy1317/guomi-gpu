'use strict';

const $ = id => document.getElementById(id);
const query = new URLSearchParams(location.search);
const en = query.get('lang') === 'en';
const t = (zh, english) => en ? english : zh;
const fmt = (v, digits = 2) => Number(v).toLocaleString('en-US', {
  minimumFractionDigits: digits, maximumFractionDigits: digits
});
const rows = comparisons.rows.map(values =>
  Object.fromEntries(comparisons.columns.map((key, i) => [key, values[i]])));
const deviceGroup = r => r.device === 'CPU' ? 'CPU' : 'GPU';
const projects = [...new Set(rows.map(r => r.project))];
const title = t('开源项目对比', 'Open-source comparisons');
document.title = 'OpenSMX v15 · ' + title;
document.documentElement.lang = en ? 'en' : 'zh-CN';
if (en) {
  document.querySelectorAll('[data-en]').forEach(el => el.textContent = el.dataset.en);
  $('lang').textContent = '中文';
  $('back').href = 'index.html?lang=en';
  $('fleet').href = 'fleet.html?lang=en';
  $('history').href = 'index.html?lang=en#sec-baseline';
}

if (location.protocol === 'file:') {
  $('raw').href = '../benchmarks/comparisons/rtx5060ti/';
  $('guide').href = '../benchmarks/comparisons/README.md';
}

const names = {
  triton: 'Triton', 'GmSSL-CL': 'GmSSL CL'
};
const scopes = {
  compress64: t('预填充单块', 'Pre-padded block'),
  full1024: t('完整摘要 · 显存内', 'Full digest · device'),
  full1024_copy: t('完整摘要 · 含传输', 'Full digest · with copies'),
  resident_be: t('显存内 · 大端适配', 'Device · BE adapter'),
  copy: t('含双向传输', 'With transfers'),
  resident: t('显存内', 'Device resident'),
  public: t('公开接口', 'Host API'),
  digest_verify: t('摘要验签', 'Digest verify'),
  fixed: t('验签 · 固定主公钥', 'Verify · fixed MPK'),
  alternating: t('验签 · 轮换主公钥', 'Verify · alternating MPK')
};
const unit = r => r.unit === 'Gb/s' ? r.unit : t('次/秒', 'verify/s');
const baseline = r => names[r.baseline] || r.baseline.split('_')[0];
const rate = (r, field) => fmt(r[field], r.unit === 'Gb/s' ? 2 : 0);
const ratio = r => '<span class="ratio' + (+r.speedup < 1 ? ' loss' : '') + '">' + fmt(r.speedup) + '×</span>';
function workload(r) {
  const n = fmt(r.batch, 0), bytes = +r.bytes_per_item;
  if (!bytes) return n + t(' 条', ' items');
  const size = bytes >= 1048576 ? bytes / 1048576 + ' MiB' : bytes >= 1024 ? bytes / 1024 + ' KiB' : bytes + ' B';
  return n === '1' ? size : n + ' × ' + size;
}

// Select whole pairs. Never substitute a peak OpenSMX run from another comparison.
function pick(base, algo, batch, scope, assist = 'off', bytes = 0) {
  const matched = rows.filter(r => r.baseline === base && r.algorithm === algo &&
    +r.batch === batch && r.scope === scope && r.host_assist === assist &&
    (r.binding === 'free' || deviceGroup(r) === 'GPU') && (!bytes || +r.bytes_per_item === bytes));
  if (matched.length !== 1) throw Error('Missing or ambiguous comparison for ' + base + ' ' + algo);
  return matched[0];
}
const gcm = (n, workers) => ['GmSSL', 'gmsm'].map(name => [
  name + ' · ' + workers + (name === 'gmsm' ? t(' 个 Go 协程',' Go workers') : t(' 个 CPU 线程',' CPU threads')),
  pick(name + '_' + workers + 't', 'SM4-GCM', n, 'public')
]);
const gcmNote = t(
  '两次对照使用相同输入序列，每条独立密钥、12 B IV、13 B AAD 和 16 B 标签。计入密钥准备和 GPU 往返，关闭 CPU 协同。每个项目独立与 OpenSMX 配对，各测 30 轮。Go 使用汇编加速路径。',
  'Both trials use the same inputs, independent keys, 12 B IVs, 13 B AAD and 16 B tags. Timings include key setup and GPU transfers with host assist off. Each library was paired separately with OpenSMX for 30 runs. Go used the assembly path.');
const hashPeers = [
  ['GmSSL · OpenCL', 'GmSSL-CL'], ['lwzhenglittle · Triton', 'triton'], ['firefrogliu · CUDA', 'firefrogliu']
];
function sm3Gpu(scope) {
  const raw = scope === 'compress64';
  const details = raw
    ? t('55 B 消息预填充为单块，按 64 B 计量。','Each 55 B message is pre-padded and counted as one 64 B block. ')
    : t('每条 1 KiB 消息独立填充并计算完整摘要。','Each 1 KiB message is padded and hashed independently. ');
  const clock = scope === 'full1024_copy'
    ? t('计入上传、计算和下载，复用预分配缓冲区。','Timings include upload, computation and download with preallocated buffers. ')
    : t('仅计设备执行。','Device work only. ');
  return ['SM3 · ' + (raw ? '1,048,576 × 64 B' : '65,536 × 1 KiB') + ' · ' + scopes[scope],
    hashPeers.map(([label, base]) => [label, pick(base,'SM3',raw ? 1048576 : 65536,scope)]),
    details + clock + t('GmSSL 和 firefrogliu 使用本项目编写的批量入口，Triton 使用上游内核。每组 36 轮，关闭 CPU 协同。',
      'We wrote batch wrappers for GmSSL and firefrogliu and used the upstream Triton kernel. Each pair ran 36 times with host assist off.')];
}
function sm4Gpu(mode, mib) {
  const ecb = mode === 'ECB';
  const peers = ecb
    ? [['sunm1996','sunm1996'],['BESTICSP','BESTICSP'],['waderwu','waderwu']]
    : [[t('caixianzhang · 大端适配','caixianzhang · BE adapter'),'caixianzhang'],['GmSSL · OpenCL','GmSSL-CL'],['sydnash','sydnash']];
  const algo = 'SM4-' + mode;
  const note = ecb
    ? t('虽然 BESTICSP 仓库名带 CTR，这里调用的是 ECB 内核。它与 sunm1996 的实现结构相近，三方轮换顺序，共用 OpenSMX 样本。waderwu 单独配对。',
        'BESTICSP includes an ECB kernel despite its repository name. It shares a similar design with sunm1996. They share one set of OpenSMX measurements in a three-way rotation. We paired waderwu separately.')
    : t('仅测 CTR32 加密，低 32 位大端计数，无回绕。caixianzhang 使用仅加密内核，计入大端转换。这里不含 GHASH 或认证标签。',
        'CTR32 encryption with a big-endian low counter and no wrap. The timed caixianzhang kernel includes our byte-order adapter. GHASH and authentication tags are outside this test.');
  return [algo + ' · ' + mib + ' MiB · ' + scopes.resident,
    peers.map(([label, base]) => [label, pick(base, algo, 1, base === 'caixianzhang' ? 'resident_be' : 'resident','off',mib*1048576)]),
    t('同卡，单密钥，关闭 CPU 协同，每组 36 轮。','One GPU, one key, host assist off, 36 runs per comparison. ') + note];
}
const tasks = {
  hashGpu: sm3Gpu('full1024'),
  hashCopy: sm3Gpu('full1024_copy'),
  hashBlock: sm3Gpu('compress64'),
  ecb: sm4Gpu('ECB',64),
  ecb108: sm4Gpu('ECB',108),
  ctrGpu: sm4Gpu('CTR32',64),
  ctrGpu108: sm4Gpu('CTR32',108),
  cl: ['SM4-CTR32 · 64 MiB · GmSSL OpenCL', ['resident','copy'].map(scope => [
    scopes[scope], pick('GmSSL-CL','SM4-CTR32',1,scope,'off',67108864)]),
    t('同一张显卡，CUDA 与 OpenCL 按设备名和 PCI 总线号核对。第一组仅计内核，另一组包含预分配缓冲区的双向拷贝。',
      'We matched the CUDA and OpenCL devices by GPU name and PCI bus. The first pair times kernels. The second includes transfers in both directions with preallocated buffers.')],
  batch: ['SM4-GCM · 16,384 × 1 KiB', gcm(16384, 20), gcmNote],
  single: ['SM4-GCM · 1 × 1 MiB', gcm(1, 1), gcmNote],
  ctr: ['SM4-CTR32 · 64 MiB · sydnash', ['off','on'].map(a => [
    a === 'on' ? t('公开接口 · CPU 协同','Host API · assisted') : t('公开接口 · 关协同','Host API · unassisted'),
    pick('sydnash','SM4-CTR32',1,'public',a,67108864)]),
    t('相同单密钥和起始计数器，两组均包含双向传输。第二组开启默认 CPU 协同，sydnash 在两轮各自重测。显存内的纯计算可在下方明细查看。',
      'Same key and counter, with transfers included. The second run enables default host assist. Each run remeasures sydnash. See the table for device-only throughput.')],
  hash: ['SM3 · 65,536 × 1 KiB · firefrogliu', ['full1024','full1024_copy'].map(scope => [
    scopes[scope], pick('firefrogliu','SM3',65536,scope)]),
    t('相同的完整摘要，先只计显存内计算，再把上传和下载计入时间。上游采用一线程一条消息的批量封装。两组各测 36 轮。',
      'Full digests, timed on device and then including transfers. The upstream digest routines use a one-thread-per-message wrapper. Each pair has 36 samples.')],
  crossover: [t('SM3 · 小批量与大批量','SM3 · small vs large batches'), [64,65536].map(n => [
    fmt(n,0) + ' × 1 KiB · ' + (n === 64 ? '1' : '20') + t(' 线程',' CPU threads'),
    pick(n === 64 ? 'OpenSSL_1t':'OpenSSL_20t','SM3',n,'public','on')]),
    t('公开 API，默认协同，不绑核。每档展示本次 OpenSSL 单线程和 20 线程中更快的一组。不同批量的坐标轴独立。',
      'Host API, default assist, unbound. Each case uses the faster of the one- and 20-thread OpenSSL measurements. Each batch has its own scale.')],
  sm2: [t('SM2 · 摘要验签','SM2 · digest verification'), [4096,65536].map(n =>
    [fmt(n,0) + t(' 条 · 20 线程',' items · 20 threads'), pick('OpenSSL_20t','SM2',n,'digest_verify')]),
    t('同一份公开样本。OpenSSL 预先导入公钥并准备 DER，OpenSMX 包括传输。均不计 ZA 和消息哈希。批量扩大后吞吐会变化，两个批量独立绘制。',
      'Shared public samples. OpenSSL preloads public keys and DER signatures. OpenSMX includes transfers. Both exclude ZA and message hashing. Scales are independent.')],
  sm9: [t('SM9-IBS · 固定主公钥验签','SM9-IBS · fixed MPK verification'), [1,1024].map(n =>
    [n === 1 ? t('单条 · 单线程','Single · one thread') : t('1,024 条 · 20 线程','1,024 items · 20 threads'),
      pick(n === 1 ? 'GmSSL_1t':'GmSSL_20t','SM9-IBS',n,'fixed')]),
    t('OpenSMX 可以复用固定主公钥的公开配对，GmSSL 标准路径按条计算。倍率反映验签接口的综合表现。两种批量独立绘制。',
      'OpenSMX can reuse a public pairing for a fixed master key. GmSSL recomputes it per item. Ratios describe the verification APIs. Scales are independent.')]
};

function drawTask() {
  for (const button of document.querySelectorAll('#shortcuts button')) {
    button.setAttribute('aria-pressed', button.dataset.task === $('task').value);
  }
  const [, pairs, note] = tasks[$('task').value];
  $('context').textContent = note;
  const shared = pairs[0][1].batch === pairs[1][1].batch;
  const ceiling = data => Math.max(...data.flatMap(([, r]) => [r.opensmx_rate, r.baseline_rate]));
  $('scenarios').innerHTML = pairs.map(([caption,r]) => {
    const max = shared ? ceiling(pairs) : Math.max(r.opensmx_rate, r.baseline_rate);
    const bar = (label, field) => '<div class="bar-row"><span>' + label +
      '</span><div class="track"><i style="width:' + (+r[field] / max * 100) + '%"></i></div><strong>' +
      rate(r, field) + ' ' + unit(r) + '</strong></div>';
    const range = r.process_ratio_min ? '<small>' + t('3 个进程范围', '3 processes') +
      ' &nbsp; ' + fmt(r.process_ratio_min,3) + '–' + fmt(r.process_ratio_max,3) + '×' +
      (r.repeat_speedup ? t(' · 重测 ', ' · Rerun ') + fmt(r.repeat_speedup) + '×' : '') + '</small>' : '';
    return '<div class="pair"><div class="pair-head"><b>' + caption + '</b>' + ratio(r) + '</div>' +
      bar('OpenSMX','opensmx_rate') + bar(baseline(r),'baseline_rate') + range + '</div>';
  }).join('');
}

function drawMatrix() {
  // Each cell links to the exact workload, including the matching CPU thread count.
  const sample = (label, task, index) => {
    const record = tasks[task][1][index][1];
    return '<a href="#task-title" data-task="' + task + '">' + label + ' ' + ratio(record) + '</a>';
  };
  const verify = t('验签','Verify');
  const digest = t('完整摘要','Digest');
  const local = {
    'GmSSL-CL': ['',sample(digest,'hashGpu',0),sample('CTR32','ctrGpu',1),''],
    triton: ['',sample(digest,'hashGpu',1),'',''],
    firefrogliu: ['',sample(digest,'hashGpu',2),'',''],
    caixianzhang: ['','',sample('CTR32 BE','ctrGpu',0),''],
    sydnash: ['','',sample('CTR32','ctrGpu',2),''],
    sunm1996: ['','',sample('ECB','ecb',0),''],
    BESTICSP: ['','',sample('ECB','ecb',1),''],
    waderwu: ['','',sample('ECB','ecb',2),''],
    OpenSSL: [sample(verify,'sm2',1),sample(t('小批量','Small batch'),'crossover',0),t('CTR 校验','CTR check'),''],
    GmSSL: ['','',sample('GCM','batch',0),sample('IBS','sm9',1)],
    gmsm: ['','',sample('GCM','batch',1),'']
  };
  const entries = [
    ['lcy1317/guomi-gpu', rows[0].opensmx_commit, 'CUDA', [verify, t('摘要','Hash'), 'ECB / CTR32 / GCM', 'IBS'], 'our'],
    ...Object.entries(local).map(([key, cells]) => {
      const r = rows.find(item => item.baseline.split('_')[0] === key);
      return [r.project, r.revision, r.device, cells, 'measured'];
    }),
    ['CGCL-codes/gECC','322c1c143d6a886747308f5b4d88603d6e30a48a','CUDA',[verify,'','',''],'skip'],
    ['RapidsAtHKUST/RapidEC','5d15dab15813066c4593e9e0492113a65e92ceb3','CUDA',[verify,'','',''],'skip']
  ];
  $('matrix').innerHTML = entries.map(([name,rev,platform,cells,kind]) => {
    const pinned = rev ? '/tree/' + rev : '';
    const display = rev.length === 40 ? rev.slice(0,7) : rev.replace('openssl-','');
    const link = '<a href="https://github.com/' + name + pinned + '">' + name + ' ↗</a>';
    const labels = {our:t('本次构建','This build'),archive:t('历史数据','Archive'),
      skip:t('校验未通过','Excluded'), measured:platform !== 'CPU' ? t('同卡实测','Same GPU') : t('同机 CPU','Local CPU')};
    const dest = kind === 'our' ? '#method' : kind === 'measured' ? '#measurements' : '#archive';
    const action = '<a href="' + dest + '" class="' + kind + '" data-name="' + name + '" data-group="' + (platform === 'CPU' ? 'CPU' : 'GPU') + '">' + labels[kind] + ' →</a>';
    return '<tr><td>' + link + '<small>' + display + '</small></td><td>' + platform + '</td>' +
      cells.map(s => '<td>' + (s || '—') + '</td>').join('') + '<td>' + action + '</td></tr>';
  }).join('');
}

function drawTable() {
  const filtered = rows.filter(r => (!$('project').value || r.project === $('project').value) &&
    (!$('device').value || deviceGroup(r) === $('device').value) &&
    (!$('algo').value || r.algorithm === $('algo').value) &&
    (!$('host').value || r.host_assist === $('host').value) &&
    (!$('bind').value || r.binding === $('bind').value));
  const metric = $('metric').value;
  $('grid').scrollTop = 0;
  $('count').textContent = filtered.length + ' / ' + rows.length + t(' 行',' rows');
  $('records').innerHTML = filtered.map(r => {
    const value = key => metric === 'rate' ? rate(r,key + '_rate') : fmt(r[key + '_' + metric],4);
    const workers = !r.workers ? r.device : r.workers + (baseline(r) === 'gmsm' ? ' Go workers' : t(' 线程',' threads'));
    return '<tr><td>' + baseline(r) + '<small>' + workers + '</small></td><td>' + r.algorithm + '<small>' +
      scopes[r.scope] + '</small></td><td>' + workload(r) + '</td><td>' +
      (r.host_assist === 'on' ? t('开','On'):t('关','Off')) + ' · ' +
      (r.binding === 'free' ? t('不绑核','Free'):t('紧密','Close')) + '</td><td>' + value('opensmx') +
      '</td><td>' + value('baseline') + '</td><td>' + (metric === 'rate' ? unit(r) : 'ms') +
      '</td><td>' + r.samples + '</td><td>' + ratio(r) +
      (r.repeat_speedup ? '<small>' + t('重测 ', 'Rerun ') + fmt(r.repeat_speedup) + '×</small>' : '') +
      '</td></tr>';
  }).join('') || '<tr><td colspan="9">' + t('没有符合条件的对照，请重置筛选。','No measurements match. Reset the filters.') + '</td></tr>';
}

const filters = {
  task: Object.entries(tasks).map(([id, task]) => [id, task[0]]),
  device: [['',t('全部平台','All platforms')],['GPU',t('仅同卡 GPU','Same GPU')],['CPU',t('仅 CPU 对照','CPU peers')]],
  project: [['', t('所有项目','All projects')], ...projects.map(p => [p,p])],
  algo: [['', t('所有算法','All algorithms')], ...[...new Set(rows.map(r => r.algorithm))].sort().map(a => [a,a])],
  host: [['',t('全部协同设置','All builds')],['on',t('开协同','Assisted')],['off',t('关协同','Unassisted')]],
  bind: [['',t('全部绑核设置','All affinity')],['free',t('不绑核','Unbound')],['close',t('紧密绑核','Close')]],
  metric: [['rate',t('吞吐','Throughput')],['ms',t('批耗时中位数','Median batch time')],['p95_ms',t('批耗时 P95','P95 batch time')]]
};

function locationFor(lang) {
  const url = new URL(location.href);
  url.searchParams.set('lang', lang);
  for (const [name, options] of Object.entries(filters)) {
    if ($(name).value === options[0][0]) url.searchParams.delete(name);
    else url.searchParams.set(name,$(name).value);
  }
  return url;
}
function refresh() {
  drawTask();
  drawTable();
  if (location.protocol.startsWith('http')) history.replaceState(null,'',locationFor(en ? 'en' : 'zh'));
}
function reset(project = '', device = '') {
  for (const name of Object.keys(filters)) if (name !== 'task') $(name).selectedIndex = 0;
  $('project').value = project;
  $('device').value = device;
  refresh();
}
for (const [name, options] of Object.entries(filters)) {
  for (const [id,label] of options) $(name).add(new Option(label,id));
  if (options.some(([id]) => id === query.get(name))) $(name).value = query.get(name);
  $(name).onchange = refresh;
}
$('shortcuts').onclick = e => {
  if (!e.target.dataset.task) return;
  $('task').value = e.target.dataset.task;
  refresh();
};
$('lang').onclick = () => location.assign(locationFor(en ? 'zh' : 'en'));
$('reset').onclick = () => reset();
$('matrix').onclick = e => {
  const task = e.target.closest('a[data-task]');
  if (task) {
    $('task').value = task.dataset.task;
    refresh();
    return;
  }
  const link = e.target.closest('a[data-name]');
  if (!link) return;
  if (link.classList.contains('measured')) reset(link.dataset.name, link.dataset.group);
  if (link.hash === '#archive') $('archive').open = true;
};
if (location.hash === '#archive') $('archive').open = true;
drawMatrix();
refresh();
