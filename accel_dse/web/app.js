/* accel-dse 0.41 workbench (core v2: LLM / VLM / video DiT / protein). Zero dependencies. */
'use strict';

const $ = (id) => document.getElementById(id);
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'style') e.style.cssText = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : String(c));
  return e;
}
function num(x, d = 3) {
  if (x === null || x === undefined || !isFinite(x)) return '—';
  const a = Math.abs(x);
  if (a >= 1e4) return Math.round(x).toLocaleString('en-US');
  if (a === 0) return '0';
  // 0.130: round first, then pick the tier of the rounded value (99.96 was "100.0", 9999.6 "10000" vs "10,000")
  const dec = a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : null;
  if (dec === null) {
    const t = x.toPrecision(Math.max(1, d - 1));
    return Math.abs(Number(t)) >= 1 ? num(Number(t), d) : t;
  }
  const r = Number(x.toFixed(dec));
  const dec2 = Math.abs(r) >= 1e4 ? -1 : Math.abs(r) >= 100 ? 0 : Math.abs(r) >= 10 ? 1 : 2;
  return dec2 === dec ? x.toFixed(dec) : num(r, d);
}
function put(e, ...kids) {
  e.replaceChildren(...kids.flat().filter((k) => k !== null && k !== undefined && k !== false));
}
const pct = (x) => (x === null || x === undefined || !isFinite(x)) ? '—' : (x * 100).toFixed(x < 0.1 ? 1 : 0) + '%';

const COVER_ZH = { full: '完整', partial: '部分', proxy: '架构代理' };
const COVER_LEGEND = '覆盖度表示本工具对该模型结构的建模覆盖程度，与模型好坏无关：完整 = 全部算子按发布结构逐项建模；部分 = 主干逐项建模，个别机制近似；架构代理 = 有未建模的结构，结果只作量级参考。';
function coverTip(m) {
  const r = m.coverage_reasons || [];
  return (r.length ? '近似之处：\n· ' + r.join('\n· ') : '全部算子按发布结构逐项建模') +
    (m.vision ? `\n· 视觉编码器 ${m.vision.label}（${num(m.vision_params_B)}B 参数，bf16）已按发布建模：图像数 / 分辨率在「服务」里设，默认 0 张 = 只算文本`
      : m.vision_params_B ? `\n· 视觉编码器（${num(m.vision_params_B)}B 参数）未建模：只评估语言主干` : '');
}
function coverBadge(m) {
  return h('span', { class: 'badge cov ' + m.coverage, title: coverTip(m) }, h('span', { class: 'ax' }, '覆盖'), COVER_ZH[m.coverage]);
}
const PROV_ZH = { official: '官方', mirror: '镜像' };
const DOMAIN_ZH = { gen: '视频生成', protein: '蛋白质', genomics: '基因组', asr: '语音识别', tts: '语音合成', omni: '全模态' };
const isFull = (m) => !!m && (m.domain === 'gen' || m.domain === 'protein' || m.domain === 'genomics');   // non-autoregressive full-sequence forward
const UNIT_ZH = { frame: '帧', seq: '序列', token: 'tok', window: '窗口' };
// 0.119: throughput unit of a full-forward model — image DiT 张, video 帧, genomics 窗口, protein 序列
const unitZh = (m) => (m.domain === 'gen' ? (m.workload && m.workload.image ? '张' : '帧') : m.domain === 'genomics' ? '窗口' : '序列');
const clipZh = (m) => (m && m.workload && m.workload.image ? '单张延迟' : '单段延迟');   // 0.130: image DiTs
const isSeqEnc = (m) => !!m && (m.domain === 'protein' || m.domain === 'genomics');   // per-sequence encoders (0.106)
function fmtDur(sec) {
  if (sec === null || sec === undefined || !isFinite(sec)) return '—';
  if (sec >= 7200) return num(sec / 3600) + ' h';
  if (sec >= 120) return num(sec / 60) + ' min';
  if (sec >= 1) return num(sec) + ' s';
  return num(sec * 1e3) + ' ms';
}
function domainBadge(m) {
  if (m.domain === 'gen') {        // 0.119: image DiTs (one latent frame) are labelled as image generation
    const g = m.workload && m.workload.image ? '图像生成' : '视频生成';
    return h('span', { class: 'badge vlm', title: coverTip(m) },
      S.sc.workload.pipeline === false ? `${g} · 只评估 DiT 主干` : `${g} · DiT + 文本编码器 + VAE 解码`);
  }
  if (m.domain === 'llm' && /^HuggingFaceBio\/Carbon-/.test(m.hf_id || ''))     // 0.119: Carbon base DNA LMs (decoder path)
    return h('span', { class: 'badge vlm', title: coverTip(m) }, '基因组 · DNA 自回归语言模型（按 LLM 解码评估）');
  if (m.domain === 'protein') return h('span', { class: 'badge vlm', title: coverTip(m) }, m.is_pair ? '蛋白质 · 结构预测' : '蛋白质 · 编码器前向');
  if (m.domain === 'genomics') return h('span', { class: 'badge vlm', title: coverTip(m) }, '基因组 · 双向编码器前向（逐 token 分类）');
  // 0.268: audio-only release (Ming-3.0-asr-tiny) — the encoder is costed via serving.audio_s (API / CLI --audio-s)
  if (m.domain === 'tts' && /CosyVoice/.test(m.hf_id || '')) return h('span', { class: 'badge vlm', title: coverTip(m) }, '语音合成 · LM 每秒 25 个语音 token → 分块流匹配 → HiFT 声码器（按输出音频秒计）');   // 0.271
  if (m.domain === 'tts' && m.family === 'Drama 3') return h('span', { class: 'badge vlm', title: coverTip(m) },   // 0.276
    'TTS · Qwen3.5-MoE 主干 + 13 层码本塔 · 21.5 帧/s + DAC 解码（同卡）');
  if (m.domain === 'tts' && m.family === 'FireRedTTS3') return h('span', { class: 'badge vlm', title: coverTip(m) },   // 0.275
    '语音合成 · Qwen3-1.7B 每步 → DiT 流匹配头（10 步 × CFG 2）出 4 帧潜变量（160 ms）→ 整段生成完后 RedAE 一次解码（非流式）');
  if (m.domain === 'tts') return h('span', { class: 'badge vlm', title: coverTip(m) }, '语音合成 · 每 token = 1 帧潜变量（流匹配头 + AudioVAE 解码）');
  if (m.domain === 'omni' && m.family === 'Moshi') return h('span', { class: 'badge vlm', title: coverTip(m) },   // 0.274
    '全双工语音 · 每 80 ms 帧：Mimi 编码 → 时间 Transformer 7B 一步 → 深度 Transformer 8 步（每步独立权重切片，每帧复读）→ Mimi 解码');
  if (m.domain === 'omni' && m.family === 'Kimi-Audio') return h('span', { class: 'badge vlm', title: coverTip(m) },   // 0.273
    '全模态 · Whisper 编码器 → LLM（每步文本 token + 12.5 Hz 音频 token 并行两头）→ 流匹配 DiT 去分词器 → BigVGAN（按输出音频秒计）');
  if (m.domain === 'omni') return h('span', { class: 'badge vlm', title: coverTip(m) }, m.family === 'Step-Audio-2'   // 0.273
    ? '全模态 · 音频编码器 → LLM（文本 + 25 Hz 语音 token）→ token2wav（缓存式分块 flow + HiFT）语音输出（按输出音频秒计）'
    : '全模态 · Thinker（+ 音频编码器）→ Talker → token2wav 语音输出（按输出音频秒计）');   // 0.271
  if (m.domain === 'asr') return h('span', { class: 'badge vlm', title: coverTip(m) }, '语音识别 · 含音频编码器（serving.audio_s，按音频秒计）');
  return null;
}
const BOUND_ZH = { MAC: 'MAC 算力', FEED: 'FEED 供数', VECTOR: 'VECTOR 向量', DRAM: 'DRAM 带宽', SLC: 'SLC 系统级缓存', LINK: 'LINK 互连', SYNC: 'SYNC 同步' };
const COMPONENTS = ['mac', 'feed', 'vector', 'dram', 'link', 'sync'];
const MAP_DESC = {
  os: '输出驻留：权重与激活都从 SRAM 流入，供数端口常是小 M 时的瓶颈。',
  ws_edge: '权重驻留，边缘逐列加载权重（K-split）；装载慢，适合大 M。',
  ws_broad: '权重驻留，宽面广播加载；装载快，小 M 也能复用阵列。',
  os_vec: 'OS 阵列 + 独立 GEMV 单元，逐算子取较快者（小 M decode 友好）。',
  reconf: '可重构：逐算子在全部组织中取最快（上界参考）。',
};

/* ------------------------------------------------------------------ state */
const S = {
  cooling: null,          // 0.313: chip-panel cooling preset (eval body.cooling)
  tco: null,              // 0.317: chip-panel TCO preset (eval body.tco, priced with N5 + CoWoS-S on the shoreline die)
  cat: null, models: [], byId: {}, preset: '100T', chipOver: {}, mixed: [], sc: null,
  mem: {}, memInfo: null, wiW: '', wiKV: '', wiAct: '', best: false, last: null,
  cmpObj: 'decode', layObj: 'decode', tab: 'eval',
  kindMem: {},   // per model kind (llm / full): batch + auto-batch, restored when switching between kinds
};

/* ------------------------------------------------------------------ requests (sequenced: stale responses dropped) */
const seq = {}, ctl = {};
async function req(chan, path, body) {
  const my = (seq[chan] = (seq[chan] || 0) + 1);
  if (ctl[chan]) ctl[chan].abort();
  const c = (ctl[chan] = new AbortController());
  const opt = body === undefined ? { signal: c.signal }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: c.signal };
  const pid = PROG.start(chan, path);
  let r, j;
  try {
    r = await fetch(path, opt);
    // 0.130: a non-JSON error body (proxy 502 page, truncated reply) showed "Unexpected token <" instead of the status
    j = await r.json().catch(() => null);
  } catch (e) {
    if (e.name === 'AbortError' || my !== seq[chan]) return null;
    throw e;
  } finally { PROG.end(pid); }
  if (my !== seq[chan]) return null;
  if (j === null) throw new Error(`HTTP ${r.status}：响应不是 JSON`);
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  return j;
}
// a scenario edit makes an in-flight request of this channel stale: drop its reply (and, in the static build, free
// its worker — a running slow-lane search is terminated)
function cancel(chan) {
  seq[chan] = (seq[chan] || 0) + 1;
  if (ctl[chan]) { ctl[chan].abort(); ctl[chan] = null; }
}

/* ------------------------------------------------------------------ progress (non-blocking: never disables or dims
   inputs; overlay parts are pointer-events: none).  A thin animated bar at the top of the results area + a floating
   pill near the metric cards ("计算中… 3.2 s · 阶段"), shown only after 150 ms so fast evals don't flicker.  The static
   (Pyodide) build also reports its first-load phases here (download / init / package). */
const STAGE = { eval: 'eval 评估', sensitivity: 'sensitivity 敏感度', fit: 'fit 容量修正搜索', memory: 'memory 内存',
  compare: 'compare 映射对比', layouts: 'layouts 布局搜索', stability: 'stability 排名稳定性', sweep: 'sweep 扫描',
  pareto: 'pareto', insight: 'insight 设计洞察', insight_path: 'path 升级路径', insight_sizing: 'sizing 缩减余量', insight_slc: 'SLC 能耗最优', insight_speech: '语音瓶颈', insight_speech_streams: '语音实时路数 vs SLC', insight_dispatch: 'LLM 派发敏感度', insight_noc: 'NoC 能耗', insight_vec: '向量 / SFU 选型', insight_kv: 'KV-Cache 与上下文', insight_parallel: '多芯片并行', insight_sla: '服务 SLA 良吞吐', insight_quant: '量化精度与低比特算力', insight_spec: '投机解码与 MTP', insight_pd: 'Prefill-Decode 分离', insight_sram: '片上 SRAM 与访存层次', insight_power_tco: '功耗、能效与 TCO', insight_context: '长上下文与注意力架构缩放', insight_moe: 'MoE 专家并行与 All-to-All 通信选型', insight_omni: '多模态视觉/音频塔与 Omni 流水线', insight_gen: '扩散 / DiT 图像与视频生成', insight_chip: '跨芯片集群基准与 Pareto 前沿选型', insight_bio: '生物科学（蛋白质折叠与基因组）序列长度缩放', insight_roofline: '微架构规格灵敏度与算子 Roofline', insight_batch: '批处理并发扩展与 Continuous Batching Goodput', insight_prefix: 'Prefix Caching 前缀复用与多轮会话加速', insight_dse: '能耗设计搜索', report: 'report 设计结论报告', report_cmp: 'compare 设计对比',
  health: 'catalog 载入目录', catalog: 'catalog 载入目录', models: 'catalog 载入目录' };
const CHAN_STAGE = new Set(['report_cmp']);     // 0.322: stage keyed by channel, not endpoint
const LOAD_ZH = { download: '下载 Python 运行时', init: '初始化 Pyodide', package: '载入 accel_dse 包', ready: '就绪', error: '静态版加载失败' };
const PROG = {
  act: new Map(), n: 0, timer: null, load: null, DELAY: 150,
  start(chan, path) {
    const id = ++this.n;
    // 0.322: channels that share an endpoint name their own stage (compare vs report on /api/report)
    const ep = path.replace(/^\/api\//, '').split('?')[0];
    this.act.set(id, { chan, stage: CHAN_STAGE.has(chan) ? chan : ep, t0: performance.now() });
    this.tick();
    return id;
  },
  end(id) { this.act.delete(id); this.tick(); },
  setLoad(st) { this.load = st && st.phase !== 'ready' ? { ...st, t0: (this.load && this.load.t0) || performance.now() } : null; this.tick(); },
  tick() {
    const el = $('busy');
    if (!el) return;
    const now = performance.now();
    const shown = [...this.act.values()].filter((a) => now - a.t0 >= this.DELAY).sort((a, b) => a.t0 - b.t0);
    const on = shown.length > 0 || !!this.load;
    el.classList.toggle('on', on);
    const ev = shown.some((a) => a.stage === 'eval' || a.stage === 'sensitivity' || a.stage === 'fit');
    $('kpis').classList.toggle('updating', ev);
    let txt = '';
    if (this.load) {
      const l = this.load;
      txt = l.phase === 'error' ? `${LOAD_ZH.error}：${l.msg || ''}`
        : `${LOAD_ZH[l.phase] || l.phase}… ${((now - l.t0) / 1000).toFixed(1)} s` + (l.mb ? ` · ${l.mb.toFixed(1)} MB` : '') + ' · 静态版首次加载';
    } else if (shown.length) {
      const a = shown[0];
      txt = `计算中… ${((now - a.t0) / 1000).toFixed(1)} s · ${STAGE[a.stage] || a.stage}` + (shown.length > 1 ? ` (+${shown.length - 1})` : '');
    }
    $('busy-pill').textContent = txt;
    el.dataset.stage = this.load ? 'load' : (shown[0] ? shown[0].stage : '');
    const want = this.act.size > 0 || !!this.load;
    if (want && !this.timer) this.timer = setInterval(() => this.tick(), 100);
    if (!want && this.timer) { clearInterval(this.timer); this.timer = null; }
  },
};
window.addEventListener('accel-static-progress', (e) => PROG.setLoad(e.detail));
if (window.__accelStatic && window.__accelStatic.progress) PROG.setLoad(window.__accelStatic.progress);   // phases before app.js loaded

let busy = 0;
function status(msg, cls = '') {
  const s = $('status');
  s.textContent = msg;
  s.className = 'status ' + cls;
}
async function track(p) {
  busy++;
  status('计算中…', 'busy');
  try { return await p; } finally { busy--; if (!busy && $('status').classList.contains('busy')) status('就绪'); }
}

/* ------------------------------------------------------------------ scenario */
const model = () => S.byId[S.sc.model];
function overrides() {
  const fo = [];
  if (S.wiW) for (const r of Object.keys(model().roles)) if (!['embed', 'lm_head', 'router'].includes(r)) fo.push([r, S.wiW]);
  if (S.wiKV && !isFull(model())) fo.push(['kv', S.wiKV]);
  if (S.wiAct && isFull(model())) fo.push(['act', S.wiAct]);
  return fo;
}
function body(extra = {}) {
  const sc = JSON.parse(JSON.stringify(S.sc));
  sc.chip = { ...S.chipOver };
  if (S.mixed.length) sc.chip.formats = { mixed: [...S.cat.chips[S.preset].mixed, ...S.mixed.flatMap((k) => S.cat.mixed_presets[k].pairs)] };
  sc.formats_override = overrides();
  if (sc.pd && !model().is_moe) Object.assign(sc.pd.prefill_layout, { dp: 1, ep: 1, etp: 1 });
  if (sc.pd && isFull(model())) sc.pd.enabled = false;
  if (!sc.d2d_enabled) sc.package_cards = 1;            // D2D off = monolithic die: one die per package
  if (S.memInfo) sc.mem_id = S.memInfo.id;
  const en = Object.fromEntries(Object.entries(S.energy || {}).filter(([, v]) => v !== null && v !== undefined));
  const bu = Object.fromEntries(Object.entries(S.budget || {}).filter(([, v]) => v !== null && v !== undefined));
  return { chip_preset: S.preset, scenario: sc, ...(Object.keys(en).length ? { energy: en } : {}),
    ...(Object.keys(bu).length ? { budget: bu } : {}), ...extra };
}

/* ------------------------------------------------------------------ inputs */
function readNum(inp, int) {
  const v = inp.value.trim();
  if (v === '') return null;
  const x = Number(v);
  const lo = inp.min !== '' ? Number(inp.min) : -Infinity, hi = inp.max !== '' ? Number(inp.max) : Infinity;
  if (!isFinite(x) || x < lo || x > hi || (int && !Number.isInteger(x))) return undefined;
  return x;
}
function bindNumber(id, get, set, { int = false, nullable = false, check = null } = {}) {
  const inp = $(id);
  inp.addEventListener('input', () => {
    const x = readNum(inp, int);
    const ok = x !== undefined && (x !== null || nullable) && (x === null || !check || check(x));
    inp.classList.toggle('bad', !ok);
    if (!ok) return;
    set(x);
    if (inp.dataset.after) AFTER[inp.dataset.after]();
    schedule();
  });
  inp._sync = () => { const v = get(); inp.value = v === null || v === undefined ? '' : v; inp.classList.remove('bad'); };
}
const AFTER = {};
/* three-tier interconnect (0.50): D2D off = monolithic die; on = catalog grade × units, or a custom figure */
function d2dStd() { return ((S.cat && S.cat.d2d_standards) || []).find((d) => d.id === S.sc.d2d_std); }
function d2dGBps() { const d = d2dStd(); return d ? d.per_unit_GBps * S.sc.d2d_units : S.sc.d2d.GBps; }
function d2dNote() {
  const d = d2dStd();
  $('d2d-note').textContent = d ? `${num(d.per_unit_GBps)} GB/s / ${d.unit} × ${S.sc.d2d_units} = ${num(d2dGBps())} GB/s；参考 ${d.pJ_bit} pJ/bit${d.open ? '' : '（厂商专有）'}。${d.note}` : '自定义 D2D 带宽「假设」';
  $('d2d-units').disabled = !d;
}
function d2dPaint() { $('d2d-inputs').hidden = !S.sc.d2d_enabled; d2dNote(); }
/* 0.59 topology-aware collectives */
function fab() { if (!S.sc.fabric) S.sc.fabric = JSON.parse(JSON.stringify(S.cat.defaults.fabric)); return S.sc.fabric; }
function fabPaint() {
  $('fab-enabled').checked = !!fab().enabled; $('fab-inputs').hidden = !fab().enabled;
  for (const k of ['algo', 'net_topology', 'innet_reduce', 'overlap']) $('fab-' + k).value = fab()[k];
  $('fab-protocol').value = fab().protocol || 'off';
  $('fab-net_tiers').value = String(fab().net_tiers || 2);
  $('fab-link_topology').value = S.sc.link.topology || 'switch';
  $('fab-contention').checked = !!fab().contention;
  $('fab-kv_feedback').checked = !!fab().kv_feedback;
  $('fab-kv_feedback_prefill').checked = !!fab().kv_feedback_prefill;
  const three = (fab().net_tiers || 2) === 3;
  $('fab-pod_nodes').disabled = !three; $('fab-oversub_spine').disabled = !three;
}
const FAB_ALGO_ZH = { ring: 'ring（扁平环）', tree: 'tree（双二叉树）', hier: 'hier（分层）', direct: 'direct（直接）', p2p: 'p2p', innet: 'innet（交换机内，NVLS 类）' };
function fabAlgoZh(a) { const [b, p] = String(a).split('/'); return (FAB_ALGO_ZH[b] || b) + (p ? ` · ${p}` : ''); }
const FAB_TOP_ZH = { ring: '顶层 ring', tree: '顶层 tree', innet: '顶层网内归约' };
function renderFabric(r) {
  const f = r.fabric;
  $('fab-box').hidden = !f;
  if (!f) return;
  const off = f.step_ms_off;
  const nt = f.net_traffic, stg = (f.stages || []).reduce((a, b) => (!a || b.link_us > a.link_us ? b : a), null);
  $('fab-basis').textContent = `${f.basis} 步时间 ${num(f.step_ms)} ms` + (off ? `（拓扑模型关时 ${num(off)} ms，${f.step_ms >= off ? '+' : ''}${pct(f.step_ms / off - 1)}）` : '')
    + (nt ? `。跨节点流量 ${num(nt.net_MB)} MB/步，其中 ${pct(nt.leaf_up_share)} 离开 leaf${f.pod_nodes ? `、${pct(nt.pod_up_share)} 离开 pod（每 pod ${f.pod_nodes} 节点）` : ''}` : '')
    + (f.overlap === 'ports' && stg ? `。端口并发：最重级链路 ${num(stg.link_us / 1e3)} ms（相加为 ${num(stg.link_sum_us / 1e3)} ms；忙时 ${Object.entries(stg.busy_us).filter(([, v]) => v > 0).map(([t, v]) => `${{ d2d: 'D2D', link: '节点内', net: '网络' }[t]} ${num(v / 1e3)}`).join(' · ')} ms）` : '');
  const tier = { d2d: 'D2D', link: '节点内', net: '网络' };
  const head = h('tr', {}, h('th', { class: 'l' }, '集合通信'), h('th', {}, '组大小'), h('th', { class: 'l' }, '分层'), h('th', {}, '每 rank 数据'),
    h('th', {}, '次数 / 步'), h('th', { class: 'l' }, '所选算法'), h('th', {}, '带宽时间 µs'), h('th', {}, '时延 µs'), h('th', {}, '离开 leaf / pod'), h('th', { class: 'l' }, '其他候选（带宽 + 时延 µs）'));
  const rows = f.rows.slice(0, 24).map((x) => h('tr', {}, h('td', { class: 'l' }, x.kind === 'alltoall' ? 'all-to-all' : x.kind),
    h('td', {}, String(x.group)), h('td', { class: 'l' }, x.levels.map(([t, n]) => `${tier[t] || t} × ${n}`).join(' · ')),
    h('td', {}, num(x.bytes / 1024) + ' KiB'), h('td', {}, String(x.count)),
    h('td', { class: 'l' }, fabAlgoZh(x.algo) + (x.top ? `，${FAB_TOP_ZH[x.top] || x.top}` : '')),
    h('td', {}, num(x.bw_us)), h('td', {}, num(x.alpha_us)),
    h('td', {}, x.net_leaf_share === undefined ? '—' : `${pct(x.net_leaf_share)}${f.pod_nodes ? ' / ' + pct(x.net_pod_share) : ''}`),
    h('td', { class: 'l small' }, Object.entries(x.cands).filter(([k]) => k !== x.algo).map(([k, v]) => `${k} ${num(v.bw_us + v.alpha_us)}`).join(' · ') || '—')));
  put($('fab-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
}
// 0.223: independent draft model picker — catalog LLMs; a different vocabulary (tokenizer) is flagged here and by the server
function fillDrafts() {
  const sel = $('s-draft_model');
  if (!sel || sel._filled === S.sc.model) return;
  sel._filled = S.sc.model;
  const opts = [h('option', { value: '' }, '（目标自带 MTP / DSpark）')];
  for (const m of S.models || []) if (m.domain === 'llm' && m.id !== S.sc.model) opts.push(h('option', { value: m.id }, m.label || m.id));
  put(sel, ...opts);
}
function draftWarn() {
  const w = $('s-draft-warn');
  if (!w) return;
  const d = S.byId[S.sc.serving.draft_model || ''], t = S.byId[S.sc.model];
  w.textContent = d && t && d.vocab && t.vocab && d.vocab !== t.vocab ? ` ⚠ 词表 ${d.vocab} ≠ 目标 ${t.vocab}（需同一分词器）` : '';
}
function treeWarn() {     // 0.225: client-side checks of the tree fields (the server's warnings show in #warns)
  const w = $('s-tree-warn');
  if (!w) return;
  const sv = S.sc.serving, k = sv.spec_k || 0, t = sv.spec_topk || 1, n = sv.spec_draft_tokens || 0, out = [];
  if (t > 1 && k) {
    const cap = 1 + t + (k - 1) * t * t;
    if (n && n - 1 > cap) out.push(`⚠ 树 token ${n} 超过 k = ${k}、topk = ${t} 的候选节点数 + 1（${cap + 1}）`);
    if (sv.spec_rollback === 'replay') out.push('⚠ 树形验证不支持 ReplaySSM，按快照计');
    const m = S.byId[S.sc.model];
    if (m && m.draft === 'dspark' && !sv.draft_model) out.push('⚠ DSpark 是块草稿，topk 被忽略');
    const am = sv.spec_tree_accept_model || 'chain';
    out.push(`树接受率主值 ${am}：对照 EAGLE-1 ${{ chain: '−17…−19 %（下界）', rank: '+1…+4 %（Sequoia 位次向量）', indep: '+49…+63 %（上界）' }[am]}`);
  } else if (n && k) out.push('线性链（topk 1）：树 token 被忽略');
  if (!k && (t > 1 || n)) out.push('spec_k = 0：未启用投机解码');
  w.textContent = out.join('；');
}
function syncInputs() {
  document.querySelectorAll('input[type=number]').forEach((i) => i._sync && i._sync());
  if ($('l-pp_split')) $('l-pp_split').value = S.sc.pp_split || 'cost';
  if ($('l-indexer')) $('l-indexer').value = S.sc.indexer || 'reference';
  if ($('l-attn_mode')) $('l-attn_mode').value = S.sc.attn_mode || 'reference';
  if ($('h-host_overlap')) $('h-host_overlap').value = S.sc.host_overlap || 'serial';
  if ($('s-spec_rollback')) $('s-spec_rollback').value = S.sc.serving.spec_rollback || 'snapshot';
  if ($('s-draft_model')) { fillDrafts(); $('s-draft_model').value = S.sc.serving.draft_model || ''; draftWarn(); }
  if ($('s-spec_tree_accept_model')) $('s-spec_tree_accept_model').value = S.sc.serving.spec_tree_accept_model || 'chain';
  if ($('s-spec_sampling')) $('s-spec_sampling').value = S.sc.serving.spec_sampling || 'greedy';      // 0.253
  if ($('s-spec_accept_src')) $('s-spec_accept_src').value = S.sc.serving.spec_accept_src || 'manual';
  if ($('w-loop_kv')) $('w-loop_kv').value = (S.sc.workload && S.sc.workload.loop_kv) || 'per_loop';
  treeWarn();
  if ($('pd-length_mix') && $('pd-length_mix')._sync) $('pd-length_mix')._sync();
  if ($('pd-prefix_tree') && $('pd-prefix_tree')._sync) $('pd-prefix_tree')._sync();
  if ($('w-pipeline')) $('w-pipeline').checked = S.sc.workload.pipeline !== false;
  if ($('w-placement')) $('w-placement').value = S.sc.workload.placement || 'auto';
  if ($('w-vae_tiling')) $('w-vae_tiling').checked = !!S.sc.workload.vae_tiling;
  for (const k of ['dit_fsdp', 'te_cpu', 'vae_parallel', 'overlap']) if ($('w-' + k)) $('w-' + k).checked = !!S.sc.workload[k];
  if ($('w-sample_split')) $('w-sample_split').checked = S.sc.workload.sample_split !== false;
  if ($('w-tri_attn')) $('w-tri_attn').value = S.sc.workload.tri_attn || 'fused';
  if ($('pd-chunk_profile')) {   // 0.231
    const cp = S.sc.pd.chunk_profile || 'vllm';
    $('pd-chunk_profile').value = cp;
    $('pd-chunk_budget').disabled = !(cp.startsWith('vllm') || cp.startsWith('sglang'));
    $('pd-chunk_tokens').disabled = cp !== 'fixed';
  }
  if ($('pd-prefix_host_policy')) $('pd-prefix_host_policy').value = S.sc.pd.prefix_host_policy || 'write_through';
  if ($('w-step_cache')) $('w-step_cache').value = S.sc.workload.step_cache || 'teacache';
  if ($('w-mode_cache')) $('w-mode_cache').value = S.sc.workload.mode_cache || 'off';   // 0.255 FLUX 3 mode-stream reuse
  if ($('w-cfg_branches')) $('w-cfg_branches').value = S.sc.workload.cfg_branches || 'ref';   // 0.260 CFG negative branch
  if ($('w-tri_chunk')) { $('w-tri_chunk').value = S.sc.workload.tri_chunk || ''; $('w-tri_chunk').disabled = (S.sc.workload.tri_attn || 'fused') !== 'chunked'; }
  if ($('c-slc_policy') && S.cat) $('c-slc_policy').value = chipVal('slc_policy') || 'pin';
  if ($('c-attn_fmt') && S.cat) $('c-attn_fmt').value = chipVal('attn_fmt') || '';
  if ($('c-dispatch') && S.cat) $('c-dispatch').value = chipVal('dispatch') || '';
  for (const k of ['noc_topology', 'noc_routing', 'noc_mem_attach', 'noc_eject']) {   // 0.306: NoC selects ('' = preset / default)
    if ($('c-' + k) && S.cat) $('c-' + k).value = k in S.chipOver ? S.chipOver[k] : '';
  }
  if ($('c-hbm_base') && S.cat) $('c-hbm_base').value = S.chipOver.hbm_base || '';   // 0.324: custom HBM base die ('' = std)
  if ($('c-hbm_pkg') && S.cat) $('c-hbm_pkg').value = S.chipOver.hbm_pkg || '';   // 0.326: SPHBM4 on organic ('' = si)
  if ($('c-noc_mem_edges') && S.cat) $('c-noc_mem_edges').value = 'noc_mem_edges' in S.chipOver ? String(S.chipOver.noc_mem_edges) : '';   // 0.310
  if ($('c-noc_mem_io_edges') && S.cat) $('c-noc_mem_io_edges').value = 'noc_mem_io_edges' in S.chipOver && S.chipOver.noc_mem_io_edges !== -1 ? String(S.chipOver.noc_mem_io_edges) : '';   // 0.312
  if ($('c-io_su_lane_Gbps') && S.cat) $('c-io_su_lane_Gbps').value = 'io_su_lane_Gbps' in S.chipOver ? String(S.chipOver.io_su_lane_Gbps) : '';   // 0.313
  if ($('c-io_host_lanes') && S.cat) $('c-io_host_lanes').value = 'io_host_lanes' in S.chipOver ? String(S.chipOver.io_host_lanes) : '';   // 0.312
  if ($('c-clk_datapath_gate')) $('c-clk_datapath_gate').checked = !!chipVal('clk_datapath_gate');
  if ($('fab-enabled') && S.sc && S.cat) fabPaint();
  if ($('d2d-enabled') && S.sc) { $('d2d-enabled').checked = !!S.sc.d2d_enabled; if (S.cat) $('d2d-std').value = S.sc.d2d_std; d2dPaint(); }
  if ($('pd-enabled') && S.sc) { $('pd-enabled').checked = !!S.sc.pd.enabled; $('pd-inputs').hidden = !S.sc.pd.enabled; $('pd-kv_layerwise').checked = !!S.sc.pd.kv_layerwise;
    $('pd-prefix_on_decode').checked = S.sc.pd.prefix_on_decode !== false; $('pd-search_layouts').checked = !!S.sc.pd.search_layouts; $('pd-search_decode_batch').checked = !!S.sc.pd.search_decode_batch; $('pd-simulate').checked = !!S.sc.pd.simulate;
    $('pd-prefix_affinity').checked = !!S.sc.pd.prefix_affinity;
    $('pd-kv_policy').value = S.sc.pd.kv_policy || 'off';
    $('pd-kv_admit').value = S.sc.pd.kv_admit || 'before_prefill';
    $('pd-ttft_resid').value = S.sc.pd.ttft_resid || 'full';
    $('pd-prefix_writeback').checked = !!S.sc.pd.prefix_writeback;
    $('pd-prefix_turn_prompt').checked = !!S.sc.pd.prefix_turn_prompt;
    if (S.cat) {
      const sel = $('pd-prefill_chip'), pc = S.sc.pd.prefill_chip;
      if (!sel.options.length) put(sel, h('option', { value: '' }, '同 decode'), ...Object.keys(S.cat.chips).map((k) => h('option', { value: k }, k)));
      sel.value = typeof pc === 'string' ? pc : (pc && pc.name && S.cat.chips[pc.name] ? pc.name : '');
    }
    $('pd-prefill_mem_id').value = S.sc.pd.prefill_mem_id || ''; }
  paintPanel();
}

function seg(id, items, get, set) {
  const box = $(id);
  if (items) put(box, ...items.map(([v, label]) => h('button', { 'data-v': v }, label)));
  box.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    set(b.dataset.v);
    paintSeg(id, get());
  });
  paintSeg(id, get());
}
function paintSeg(id, v) { $(id).querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === v)); }

/* ------------------------------------------------------------------ model */
function catalogRows() {
  // full catalog in API order: vendor (厂商) → evaluable families → catalog-only families (video generation / protein)
  const off = Object.fromEntries(S.offline.map((o) => [o.id, o]));
  return S.catalog.map((id) => S.byId[id] || off[id]).filter(Boolean);
}
function vendorGroups(rows) {
  const groups = [];
  for (const m of rows) {
    let g = groups[groups.length - 1];
    if (!g || g.key !== m.provider) groups.push((g = { key: m.provider, label: m.provider_label, items: [] }));
    g.items.push(m);
  }
  return groups;
}
const OFF_DOMAIN = { gen: '视频生成', protein: '蛋白质' };
const offBadge = (o) => h('span', { class: 'badge off', title: (OFF_DOMAIN[o.domain] || o.domain_label) + '模型在 core v2 中暂未接入，只列在目录中，不能评估' + (o.reason ? '：' + o.reason : '') }, o.status);
function fillModels() {
  const sel = $('model');
  put(sel, ...vendorGroups(catalogRows()).map((g) => h('optgroup', { label: g.label }, g.items.map((m) => m.evaluable
    ? h('option', { value: m.id, title: coverTip(m) }, `${m.label}${m.domain === 'vlm' ? '（VLM）' : DOMAIN_ZH[m.domain] ? `（${DOMAIN_ZH[m.domain]}）` : ''}　· ${COVER_ZH[m.coverage]}`)
    : h('option', { value: m.id, disabled: true, title: '暂未接入 v2，不能评估' + (m.reason ? '：' + m.reason : '') }, `${m.label}　· ${OFF_DOMAIN[m.domain]} · ${m.status}`)))));
  sel.value = S.sc.model;
  sel.addEventListener('change', () => { setModel(sel.value); schedule(); });
}
function badges(m, whatIf) {
  return [
    h('span', { class: 'badge ' + m.provenance, title: m.provenance === 'mirror' ? '官方仓库需授权，使用字节相同的公开镜像' : '官方发布' },
      h('span', { class: 'ax' }, '来源'), PROV_ZH[m.provenance] || m.provenance),
    coverBadge(m),
    m.domain === 'vlm' ? h('span', { class: 'badge vlm', title: coverTip(m) }, m.vision ? 'VLM · 含视觉编码器' : 'VLM · 视觉编码器未建模') : domainBadge(m),
    h('span', { class: 'badge' }, h('span', { class: 'ax' }, 'dtype'), m.dtype),
    whatIf ? h('span', { class: 'badge wi' }, 'what-if dtype') : null,
  ].filter(Boolean);
}
function setModel(id) {
  // switching between LLM and video / protein models keeps a separate batch + auto-batch per kind
  const was = model(), next = S.byId[id];
  const kw = isFull(was) ? 'full' : 'llm', kn = isFull(next) ? 'full' : 'llm';
  if (kw !== kn) {
    S.kindMem[kw] = { batch: S.sc.serving.batch, best: S.best };
    const k = S.kindMem[kn] || (kn === 'full' ? { batch: 1, best: false } : { batch: 1, best: true });
    S.sc.serving.batch = k.batch; S.best = k.best; $('best-batch').checked = S.best;
  }
  if (!was || !next || was.id !== next.id) S.sc.workload = { ...S.cat.defaults.workload, clip_slo_s: S.sc.workload.clip_slo_s, seq_slo_ms: S.sc.workload.seq_slo_ms, fold_slo_s: S.sc.workload.fold_slo_s };
  S.sc.model = id;
  $('model').value = id;
  onModel();
}
function paintDomain(m) {
  const full = isFull(m);
  document.querySelectorAll('.llm-only').forEach((e) => (e.hidden = full));
  document.querySelectorAll('.full-only').forEach((e) => (e.hidden = !full));
  document.querySelectorAll('.gen-only').forEach((e) => (e.hidden = m.domain !== 'gen'));
  document.querySelectorAll('.protein-only').forEach((e) => (e.hidden = !isSeqEnc(m)));
  if ($('w-seq_len-name')) $('w-seq_len-name').textContent = m.domain === 'genomics' ? '窗口长度（token）' : '序列长度（残基）';
  document.querySelectorAll('.dp-in').forEach((e) => (e.hidden = !(m.is_moe || full)));
  document.querySelectorAll('.pair-only').forEach((e) => (e.hidden = !m.is_pair));
  const img = m.domain === 'gen' && !!(m.workload && m.workload.image);      // 0.119: image DiT — no frame axis
  document.querySelectorAll('.vgen-only').forEach((e) => (e.hidden = img));     // 0.256: own class (was 'video-only', which the VLM video toggle then hid)
  if ($('w-clip_slo_s-name')) $('w-clip_slo_s-name').textContent = img ? '单张 SLO s' : '单段 SLO s';
  const refs = m.domain === 'gen' && !!(m.workload && m.workload.max_refs);     // 0.252: FLUX 3 reference images
  document.querySelectorAll('.ref-only').forEach((e) => (e.hidden = !refs));
  if (!refs && S.sc && S.sc.workload) for (const k of ['ref_images', 'ref_width', 'ref_height', 'mode_cache']) delete S.sc.workload[k];
  const unc = m.domain === 'gen' && !!(m.workload && m.workload.uncond);       // 0.260: model-declared CFG negative branch
  document.querySelectorAll('.uncond-only').forEach((e) => (e.hidden = !unc));
  if (!unc && S.sc && S.sc.workload) delete S.sc.workload.cfg_branches;
  const loops = !!m.loop_default;                                              // 0.253: Dory looped LM
  document.querySelectorAll('.loop-only').forEach((e) => (e.hidden = !loops));
  if (!loops && S.sc && S.sc.workload) for (const k of ['loops', 'loop_kv']) delete S.sc.workload[k];
  document.querySelectorAll('.seq-slo').forEach((e) => (e.hidden = !!m.is_pair));
  document.querySelectorAll('.diff-only').forEach((e) => (e.hidden = !(m.is_pair && m.workload && m.workload.diff_steps)));
  document.querySelectorAll('.tp-in').forEach((e) => (e.hidden = !!m.is_pair));   // structure models: PP × DP × DAP, no TP
  document.querySelectorAll('.sp-in').forEach((e) => (e.hidden = !full));
  document.querySelectorAll('.cp-in').forEach((e) => (e.hidden = full));
  $('l-sp-name').textContent = m.is_pair ? 'DAP' : 'SP';
  $('l-sp-lab').title = m.is_pair
    ? 'DAP（动态轴并行，FastFold）：pair / MSA / 模板网格沿一个残基轴切到 DAP 张卡，单一 / 原子轨道每卡重复；三角乘法、偏置、外积均值 all-gather，轴切换 all-to-all'
    : 'Ulysses 序列并行：token 按 SP 切分，注意力前后各一次 all-to-all（每 rank 算 heads/SP 个头的完整序列）';
  if (full) {
    if (S.cmpObj === 'goodput') { S.cmpObj = 'decode'; paintSeg('cmp-obj', 'decode'); }
    if (S.layObj === 'goodput') { S.layObj = 'decode'; paintSeg('lay-obj', 'decode'); }
  }
  const unit = m.domain === 'gen' ? (m.workload && m.workload.image ? '张/s/卡' : '帧/s/卡') : m.domain === 'genomics' ? '窗口/s/卡' : m.domain === 'protein' ? '序列/s/卡' : null;
  for (const id of ['cmp-obj', 'lay-obj']) $(id).querySelector('[data-v=decode]').textContent = unit ? `目标：吞吐（${unit}）` : '目标：decode 吞吐';
  $('batch-label').textContent = m.domain === 'gen' ? (m.workload && m.workload.image ? 'batch（图像数）' : 'batch（视频段数）') : m.domain === 'genomics' ? 'batch（窗口数）' : m.domain === 'protein' ? 'batch（序列数）' : 'batch';
  $('best-batch-label').textContent = m.domain === 'gen' ? (m.workload && m.workload.image ? '自动取满足单张延迟 SLO 的最大 batch（最大化张/s/卡）' : '自动取满足单段延迟 SLO 的最大 batch（最大化帧/s/卡）')
    : isSeqEnc(m) ? `自动取满足批延迟 SLO 的最大 batch（最大化${m.domain === 'genomics' ? '窗口' : '序列'}/s/卡）` : '自动取满足 TPOT SLO 的最大 batch';
  const w = m.workload;
  if (w) {
    $('wl-kind').textContent = m.domain === 'gen' && w.image ? `图像 · 默认 ${w.width}×${w.height} · 单帧 · ${w.steps} 步 · CFG ${w.cfg}`
      : m.domain === 'gen' ? `视频 · 默认 ${w.width}×${w.height} · ${w.frames} 帧 · ${w.fps} fps · ${w.steps} 步 · CFG ${w.cfg}`
      : w.structure ? `蛋白质结构 · 默认 ${w.seq_len} 残基 · ${w.msa ? `MSA ${w.msa} 行` : w.xmsa ? `MSA ${w.xmsa} 行` : '单序列'} · 主干 ${w.recycles} 遍${w.diff_steps ? ` · 扩散 ${w.diff_steps} 步 × ${w.samples} 样本` : ''}`
      : w.kind === 'genomics' ? `基因组 · 默认窗口 ${w.seq_len} token（${w.kmer}-mer，${num(w.seq_len * w.kmer)} bp）· 重叠 ${w.overlap} token`
      : `蛋白质 · 默认 ${w.seq_len} 残基（训练上限 ${w.max_seq}）`;
    for (const [k, v] of Object.entries({ frames: w.frames, height: w.height, width: w.width, steps: w.steps, cfg: w.cfg, seq_len: w.seq_len,
      msa: w.msa || w.xmsa, recycles: w.recycles, psteps: w.diff_steps, samples: w.samples }))
      if ($('w-' + k)) $('w-' + k).placeholder = v ? `默认 ${v}` : '';
    if ($('w-msa')) $('w-msa').disabled = !!w.structure && !w.msa && !w.xmsa;
    const fr = m.domain !== 'gen' ? '' : w.vae_frames === 'chunk17' ? `帧每 17 帧一块 → ${(16 / w.vae[0] | 0) + 1} 潜帧`
      : w.vae_frames === 'h3' ? '帧补齐到 17n+5 → 5n+2 潜帧'
      : w.vae_frames === 'wan' ? `帧取 ⌊F/${w.vae[0]}⌋·${w.vae[0]}+1 → F/${w.vae[0]}+1 潜帧` : `帧 (F−1)/${w.vae[0]}+1`;
    $('wl-note').textContent = '留空 = 按发布默认（' + w.source + '）。' + (m.domain === 'gen'
      ? `token 数 = 潜空间网格（${fr}，像素 /${w.vae[1]}，patch ${w.patch.join('×')}）${w.joint_text ? ` + ${w.text_tokens} 个文本 token（联合注意力）` : `；文本 ${w.text_tokens} token 走跨注意力`}`
        + (w.audio_per_s ? ` + 音频 ${w.audio_per_s}/s × ${w.audio_channels} 声道 token（同一序列）` : '')
        + (w.attention === 'factorized' ? '；注意力按发布结构分解：空间块在潜帧内、时间块沿时间轴'
          : w.attention === 'per_mode' ? '；分模态块在各模态（文本 / 图像 / 参考图）内自注意力，单流块联合注意力' : '；全 3D 注意力')
        + (w.max_refs ? `；参考图 ≤ ${w.max_refs} 张（每张 VAE 编码 → (宽/16)(高/16) token，每步重算）` : '')
        + (w.pipeline ? `；pipeline 组件：${w.pipeline.map((p) => `${p.label}（${num(p.GB)} GB ${p.dtype}${p.tokens ? `，${p.tokens} token` : ''}）`).join('、')}` : '') + '。'
      : w.structure ? `N 残基 → pair 表示 N² × ${w.pair_dim} 维（三角乘法 / 三角注意力 ∝ N³）`
        + (w.msa || w.xmsa ? '；MSA 表示 行数 × N（行 / 列注意力、外积均值 ∝ 行数 · N²）' : '')
        + (w.templates ? `；模板 ${w.templates} 个 × N² 网格` : '')
        + (w.atoms_per_res ? `；原子 ≈ ${w.atoms_per_res} / 残基「假设」，局部窗口注意力` : '')
        + '。只评估网络推理（MSA / 模板检索与特征化不在范围内）；布局取 PP × DP × DAP（DAP = pair / MSA 网格按残基轴切分，FastFold 动态轴并行；pair 的 TP 未建模）。'
      : 'token 数 = 残基 + <cls>/<eos>。');
  } else $('wl-kind').textContent = '';    // 0.343: LLM / speech models have no workload preset — do not keep the last gen / protein line
}
function onModel() {
  const m = model();
  paintDomain(m);
  if ($('sw-path').options.length) fillSweepPaths();
  put($('model-badges'), ...badges(m, S.wiW || S.wiKV || (S.wiAct && isFull(m))));
  put($('model-facts'), 
    h('span', {}, '参数 ', h('b', {}, num(m.params_B) + 'B')),
    m.is_pair ? h('span', {}, 'pair ', h('b', {}, m.workload.pair_dim + ' 维')) : isFull(m) ? h('span', {}, '头 ', h('b', {}, m.heads)) : h('span', {}, '激活 ', h('b', {}, num(m.active_B) + 'B')),
    h('span', {}, '层 ', h('b', {}, m.n_layers)),
    h('span', {}, m.arch),
    m.mtp_layers ? h('span', {}, `MTP ×${m.mtp_layers}`) : null,
    h('span', { class: 'muted', title: '与发布 safetensors 头统计值的偏差' }, `vs 发布 ${(m.param_err * 100).toFixed(2)}%`));
  put($('model-approx'), ...(m.coverage_reasons || []).map((r) => h('li', {}, r)),
    ...(m.vision_params_B && !m.vision ? [h('li', {}, `视觉编码器（${num(m.vision_params_B)}B 参数）未建模：不计其权重存储与图像 prefill，只评估语言主干`)] : []));
  $('model-approx-wrap').hidden = !(m.coverage_reasons || []).length && !(m.vision_params_B && !m.vision);
  put($('model-notes'), ...m.notes.map((n) => h('li', {}, n)));
  $('model-notes-wrap').hidden = !m.notes.length;
  document.querySelectorAll('.moe-only').forEach((e) => (e.hidden = !m.is_moe));
  document.querySelectorAll('.vlm-only').forEach((e) => (e.hidden = !m.vision));
  if (!m.vision && S.sc.serving.images) { S.sc.serving.images = 0; $('s-images')._sync(); }
  const vid = !!(m.vision && m.vision.video);   // 0.166: only models with a modelled video processor
  document.querySelectorAll('.video-only').forEach((e) => (e.hidden = !vid));
  if (!vid && S.sc.serving.videos) { delete S.sc.serving.videos; $('s-videos')._sync(); }   // images only mean something on a VLM
  const L = S.sc.layout;
  if (isFull(m)) { L.ep = 1; L.etp = 1; L.sp = L.sp || 1; delete L.cp; if (m.is_pair) L.tp = 1; }
  else { L.sp = 1; if (!m.is_moe) { L.dp = 1; L.ep = 1; L.etp = 1; } else fixMoe('tp'); }
  if (L.pp > m.n_layers) L.pp = 1;
  syncInputs();
  cardsNote();
}
function fixMoe(changed) {
  const L = S.sc.layout;
  if (!model().is_moe) return;
  const want = L.tp * L.dp * (L.cp || 1);
  if (changed === 'etp') { if (want % L.etp === 0) { L.ep = want / L.etp; return; } }
  if (want % L.ep === 0) L.etp = want / L.ep; else { L.ep = want; L.etp = 1; }
}
const cards = () => S.sc.layout.pp * S.sc.layout.tp * S.sc.layout.dp * (S.sc.layout.sp || 1) * (S.sc.layout.cp || 1);
function setCards(n) {
  // default fill for a new card count: all TP (MoE: experts spread with EP = TP); 「布局搜索」finds the best
  const L = S.sc.layout;
  L.pp = 1; L.tp = n; L.dp = 1; L.sp = 1; delete L.cp;
  if (model().is_pair) { L.tp = 1; L.sp = n; }   // structure models: no TP — fill with DAP (pair grid split)
  if (model().is_moe) { L.ep = n; L.etp = 1; } else { L.ep = 1; L.etp = 1; }
  if (n > 64 && !model().is_pair) {   // 0.60: large replicas — TP inside a node, the rest DP (MoE) / PP (dense)
    const divs = [...Array(n).keys()].map((i) => i + 1).filter((d) => n % d === 0);
    const tpMax = Math.max(1, S.sc.node_cards || 8);
    let tp = Math.max(...divs.filter((d) => d <= tpMax));
    if (model().is_moe) { L.tp = tp; L.dp = n / tp; }
    else if (!isFull(model())) {
      const nl = model().n_layers || 64;
      while (n / tp > nl) tp = divs.find((d) => d > tp) || n;
      L.tp = tp; L.pp = n / tp;
    }
  }
}
function cardsNote() {
  const L = S.sc.layout;
  const m = model();
  $('cards-note').textContent = m.is_pair ? `PP${L.pp} × DP${L.dp} × DAP${L.sp || 1} = ${cards()} 卡；结构模型无 TP（改卡数按 DAP 填充）`
    : `PP${L.pp} × TP${L.tp} × DP${L.dp}${isFull(m) ? ` × SP${L.sp || 1}` : ''}${(L.cp || 1) > 1 ? ` × CP${L.cp}` : ''} = ${cards()} 卡；改卡数会重新填充布局（≤ 64 卡全 TP；更大时 TP ≤ 每节点卡数，其余 MoE 用 DP、dense 用 PP）`;
  const c = $('l-cards');
  if (c._sync && document.activeElement !== c) c._sync();
  syncParChips();
  syncSlaInputs();
  syncQuantInputs();
  syncSpecInputs();
  syncPdInputs();
  syncSramInputs();
  syncPowerTcoInputs();
  syncContextInputs();
  syncMoeInputs();
  syncOmniInputs();
  syncGenInputs();
  syncChipInputs();
  syncBioInputs();
  syncRooflineInputs();
  syncBatchInputs();
  syncPrefixInputs();
}

/* ------------------------------------------------------------------ chip */
function chipVal(k) { return k in S.chipOver ? S.chipOver[k] : S.cat.chips[S.preset][k]; }
function onPreset() {
  const c = S.cat.chips[S.preset];
  put($('chip-facts'), 
    h('span', {}, '阵列 ', h('b', {}, `${c.rows}×${c.cols}×${c.engines}`)),
    h('span', {}, 'bf16 峰值 ', h('b', {}, num(c.peak_tflops_bf16 * (chipVal('freq_ghz') / c.freq_ghz)) + ' TFLOPS')),
    h('span', {}, 'SRAM 端口 ', h('b', {}, num(c.port_GBps / c.freq_ghz) + ' B/cycle'), ' (默认)'),
    h('span', {}, '累加器 ', h('b', {}, num(c.acc_total_kib) + ' KiB'), ` (默认 ${c.acc_kib_per_engine_default} KiB/核)`));
  $('c-sram_port_Bpc').placeholder = `默认 ${num(c.port_GBps / c.freq_ghz)}`;
  $('c-gemv_macs').placeholder = `默认 ${c.gemv}`;
  $('c-acc_kib').placeholder = `默认 ${num(c.acc_total_kib)}`;
  $('c-acc_kib').title = `留空 = 默认 ${c.acc_kib_per_engine_default} KiB/核 × ${c.engines} 核 = ${num(c.acc_total_kib)} KiB（填入值为整片总量）`;
  const mx = [...c.mixed, ...S.mixed.flatMap((k) => S.cat.mixed_presets[k].pairs)];
  $('chip-formats').textContent = '原生格式 × 速率：' + c.formats.map(([f, r]) => `${f}×${r}`).join(' · ') +
    (mx.length ? '；混合精度 MAC（W×A）：' + mx.map(([w, a, r]) => `${w}×${a}@${r}`).join(' · ') : '') +
    '；其余 W/A 组合：权重反量化到激活格式（或双方上转 bf16），在向量单元计入开销。';
  paintMixed();
}
/* 0.147: mixed-precision MAC toggles (design variable; default chip has none) */
function paintMixed() {
  const box = $('chip-mixed'); if (!box || !S.cat.mixed_presets) return;
  put(box, '混合精度 MAC：', ...Object.entries(S.cat.mixed_presets).map(([k, p]) => {
    const cb = h('input', { type: 'checkbox', id: 'mx-' + k });
    cb.checked = S.mixed.includes(k);
    cb.addEventListener('change', () => { S.mixed = cb.checked ? [...S.mixed, k] : S.mixed.filter((x) => x !== k); onPreset(); schedule(); });
    return h('label', { title: p.pairs.map(([w, a, r]) => `${w}×${a} @${r}`).join('，') + ' — ' + p.source }, cb, ' ' + k.toUpperCase() + ' ');
  }));
}

/* ------------------------------------------------------------------ memory */
const memType = () => S.cat.memory.types.find((t) => t.id === S.mem.type);
const memForm = () => memType().forms.find((f) => f.id === S.mem.form) || memType().forms[0];
function tagSuffix(o) {
  // Prefer dual-axis 「规范 · 产品」; fall back to legacy single tag.
  if (o && typeof o === 'object') {
    const zh = o.status_zh || '';
    if (!zh || zh === 'SoC 设计选择' || (o.product === 'shipping' && (o.spec === 'jedec' || o.spec === 'jedec_likely'))) return '';
    return ` (${zh})`;
  }
  return o && o !== 'jedec' && o !== 'vendor_shipping' ? ` (${S.cat.memory.tag_zh[o] || o})` : '';
}
function opts(sel, list, value) {
  put(sel, ...list.map(([v, l]) => h('option', { value: v }, l)));
  sel.value = String(value);
  if (sel.value !== String(value) && list.length) sel.value = String(list[0][0]);
}
function fillMem() {
  const t = memType(), f = memForm();
  opts($('m-type'), S.cat.memory.types.map((x) => [x.id, x.id]), S.mem.type);
  opts($('m-form'), t.forms.map((x) => [x.id, x.label]), f.id);
  opts($('m-width'), f.widths.map((w) => [w.bits, w.bits + ' bit' + tagSuffix(w)]), S.mem.width);
  opts($('m-rate'), f.rates.map((r) => [r.MTps, r.MTps + tagSuffix(r)]), S.mem.rate);
  opts($('m-count'), f.counts.map((c) => [c.n, `${c.n} × ${f.unit === 'stack' ? '堆栈' : '颗'}` + tagSuffix(c)]), S.mem.count);
  const hbm = t.kind === 'HBM';
  $('m-cap-wrap').hidden = hbm;
  $('m-height-wrap').hidden = !hbm;
  if (hbm) opts($('m-height'), f.cap_tags.map((c) => [`${c.height}:${c.die_Gb}`, `${c.height}-Hi ${c.die_Gb}Gb · ${c.GB} GB` + tagSuffix(c)]), `${S.mem.height}:${S.mem.die}`);
  else opts($('m-cap'), (f.caps[String(S.mem.width)] || []).map((c) => [c.GB, c.GB + ' GiB' + tagSuffix(c)]), S.mem.cap);
  $('m-meta-wrap').hidden = t.id !== 'LPDDR6';
  if (t.id !== 'LPDDR6') S.mem.meta_mode = false;
  $('m-meta').checked = !!S.mem.meta_mode;
  // read back the (possibly clamped) selection
  S.mem.form = $('m-form').value; S.mem.width = +$('m-width').value; S.mem.rate = +$('m-rate').value; S.mem.count = +$('m-count').value;
  if (hbm) [S.mem.height, S.mem.die] = $('m-height').value.split(':').map(Number); else S.mem.cap = +$('m-cap').value;
}
function memDefaults(level) {
  const t = memType();
  if (level <= 0) S.mem.form = t.default_form;
  const f = memForm();
  if (level <= 1) {
    S.mem.width = f.default_width; S.mem.rate = f.default_rate; S.mem.count = f.default_count;
    if (t.kind === 'HBM') { S.mem.height = f.default_height; S.mem.die = f.default_density; }
  }
  if (t.kind !== 'HBM' && level <= 2) S.mem.cap = (f.default_cap || {})[String(S.mem.width)];
}
async function resolveMem() {
  const t = memType();
  const b = { type: S.mem.type, form: S.mem.form, width: S.mem.width, rate: S.mem.rate, count: S.mem.count };
  if (t.kind === 'HBM') { b.height = S.mem.height; b.die = S.mem.die; } else { b.cap = S.mem.cap; if (t.id === 'LPDDR6') b.meta_mode = !!S.mem.meta_mode; }
  try {
    const r = await req('mem', '/api/memory', b);
    if (!r) return;
    S.memInfo = r;
    paintMem();
    schedule();
  } catch (e) { showErr('存储器：' + e.message); }
}
function paintMem() {
  const r = S.memInfo;
  put($('mem-facts'), 
    h('span', {}, '带宽 ', h('b', {}, num(r.raw_GBps) + ' GB/s'), ' 原始'),
    h('span', {}, '容量 ', h('b', {}, num(r.capacity_GiB) + ' GiB')),
    h('span', { class: 'mono muted' }, r.id),
    h('span', { title: (S.cat.memory.spec_hint || {})[r.spec_status] || '' }, '规范 ', h('b', {}, r.spec_zh || r.tag_zh), ' · 产品 ', h('b', {}, r.product_zh || '')),
    ...(r.meta_mode ? [h('span', { class: 'tag assume' }, 'meta')] : []),
    ...r.warnings.map((w) => h('span', { style: 'color:var(--warn)' }, w)));
  $('mem_eff').placeholder = String(r.efficiency);
}
function bindMem() {
  const on = (id, fn) => $(id).addEventListener('change', () => { fn($(id).value); fillMem(); resolveMem(); });
  on('m-type', (v) => { S.mem.type = v; memDefaults(0); });
  on('m-form', (v) => { S.mem.form = v; memDefaults(1); });
  on('m-width', (v) => { S.mem.width = +v; memDefaults(2); });
  on('m-rate', (v) => { S.mem.rate = +v; });
  on('m-count', (v) => { S.mem.count = +v; });
  on('m-cap', (v) => { S.mem.cap = +v; });
  on('m-height', (v) => { [S.mem.height, S.mem.die] = v.split(':').map(Number); });
  $('m-meta').addEventListener('change', () => { S.mem.meta_mode = $('m-meta').checked; resolveMem(); });
}

/* ------------------------------------------------------------------ evaluation */
let timer = null;
function schedule() { clearTimeout(timer); timer = setTimeout(runEval, 120); invalidate(); cancel('fit'); cancel('sens'); swHint(); paintPanel(); }
// 0.90: fabric algo = auto picks each collective's algorithm alone (bw + α, like a runtime tuner) — with D2D chiplets a
// faster link can switch to a higher-α algorithm whose bandwidth hides under compute (≤ 0.4 % non-monotone, 0.89
// audit, MODEL §35); auto_overlap minimises the stage time and is monotone
const BW_PATH = /^(link\.|d2d\.|net\.|fabric\.|hop_)|GBps|alpha_us/;
function swHint() {
  const el = $('sw-hint');
  if (!el || !S.sc || !S.cat) return;
  const f = S.sc.fabric;
  const on = !!(f && f.enabled && f.algo !== 'auto_overlap' && S.sc.d2d_enabled && (S.sc.package_cards || 1) > 1);
  el.hidden = !on;
  if (!on) return;
  const bw = BW_PATH.test($('sw-path').value || '');
  put(el, h('b', {}, bw ? '带宽敏感性扫描：建议把集合通信算法改为 auto_overlap。' : '提示：fabric + D2D 下做带宽敏感性分析时建议用 auto_overlap。'),
    (f.algo === 'auto' ? ' 当前 fabric 算法为 auto：每次集合通信单独取「带宽 + α」最小的算法（类似运行时调优器）。'
      : ` 当前 fabric 算法为 ${f.algo}：算法固定，但协议 / 变体仍按每次集合通信单独取「带宽 + α」最小。`) + '开启 D2D 芯粒时，链路更快可能改选 α 更大、带宽更省的算法，而这部分带宽本来就被计算掩盖，于是结果对带宽不单调（实测 ≤ 0.4 %，约 1/5 的场景）。auto_overlap 按流水级的暴露时间选算法，对带宽单调。 ',
    h('button', { class: 'btn ghost', id: 'sw-hint-fix', onclick: () => { fab().algo = 'auto_overlap'; $('fab-algo').value = 'auto_overlap'; schedule(); } }, '切换为 auto_overlap'));
}
// 0.61.2: every scenario change bumps S.ver; a search / sweep that lands after an edit is labelled stale and is
// rendered with the model / phase it was computed for (it used to read the current ones: an LLM sweep that finished
// after switching to a video model showed 帧/s and a 0 s latency column)
const STALE = '场景已改变，需重新运行';
function staleTag(v0) { return S.ver !== v0 ? ` · ${STALE}` : ''; }
function invalidate() {
  S.ver = (S.ver || 0) + 1;
  if (S.cat) paintScope();
  for (const id of ['cmp-status', 'lay-status', 'sw-status'])
    if ($(id).dataset.done) $(id).textContent = STALE;
  // 0.285: speech / streams / dispatch insight panels keep their text and gain the stale tag once
  // 0.288: + the design-insight panels (insight / SLC size / sizing / upgrade path) — they kept old results untagged
  // 0.529: + the Vector ALU / SFU sizing panel
  // 0.533: + the KV-cache / context panel
  // 0.537: + the TP/PP/EP panel (channel insight_parallel is the req() cancel key)
  // 0.541: + the serving SLA goodput panel (channel insight_sla is the req() cancel key)
  // 0.545: + the quantization / precision panel (channel insight_quant is the req() cancel key)
  // 0.549: + the speculative decoding / MTP panel (channel insight_spec is the req() cancel key)
  // 0.553: + the prefill-decode disaggregation panel (channel insight_pd is the req() cancel key)
  // 0.557: + the on-chip SRAM / dataflow hierarchy panel (channel insight_sram is the req() cancel key)
  // 0.561: + the power / energy / TCO panel (channel insight_power_tco is the req() cancel key)
  // 0.565: + the long-context / attention-architecture panel (channel insight_context is the req() cancel key)
  // 0.569: + the MoE expert-parallel / All-to-All panel (channel insight_moe is the req() cancel key)
  // 0.572: + the multimodal vision / audio tower panel (channel insight_omni is the req() cancel key)
  // 0.574: + the diffusion / DiT generation panel (channel insight_gen is the req() cancel key)
  // 0.576: + the cross-chip fleet / Pareto panel (channel insight_chip is the req() cancel key)
  // 0.578: + the Bio-AI protein / genomics length-scaling panel (channel insight_bio is the req() cancel key)
  // 0.580: + the hardware-spec sensitivity / operator roofline panel (channel insight_roofline is the req() cancel key)
  // 0.582: + the batching / continuous-batching goodput panel (channel insight_batch is the req() cancel key)
  // 0.584: + the prefix-caching / multi-turn reuse panel (channel insight_prefix is the req() cancel key)
  for (const id of ['ins-sp-status', 'ins-sps-status', 'ins-dp-status', 'ins-vec-status', 'ins-kv-status', 'ins-par-status', 'ins-sla-status', 'ins-quant-status', 'ins-spec-status', 'ins-pd-status', 'ins-sram-status', 'ins-pt-status', 'ins-ctx-status', 'ins-moe-status', 'ins-omni-status', 'ins-gen-status', 'ins-chip-status', 'ins-bio-status', 'ins-rf-status', 'ins-bt-status', 'ins-px-status', 'ins-status', 'ins-slc-status', 'ins-size-status',
    'ins-path-status', 'ins-noc-status', 'ins-dse-status', 'ins-dse-report-status', 'ins-dse-compare-status']) {
    const el = $(id);
    if (el && el.dataset.done && !el.textContent.includes(STALE)) el.textContent += ` · ${STALE}`;
  }
  // 0.301: a scenario edit drops an in-flight design search (the long slow-lane job; static build frees its worker)
  const ds = $('ins-dse-status');
  if (ds && !ds.dataset.done && ds.textContent.startsWith('计算中')) {
    cancel('insight_dse');
    ds.textContent = `已丢弃进行中的搜索 · ${STALE}`;
    ds.dataset.done = '1';
  }
  dropReports();                         // 0.322: report / compare of the old search
  // 0.78: the stability verdict was only tagged at render time — later edits left it looking current
  const sb = $('stab-box');
  if (sb && sb.dataset.done && !sb.querySelector('.stale')) {
    delete sb.dataset.done;
    sb.prepend(h('div', { class: 'stale warn' }, STALE));
  }
}
function showErr(msg) {
  put($('warns'), h('div', { class: 'err' }, msg));
  status('错误', 'err');
}
async function runEval() {
  const t0 = performance.now();
  try {
    const r = await track(req('eval', '/api/eval', body({ best_batch: S.best, sensitivity: false, ...(S.powerCap ? { power_cap: true } : {}), ...(S.cooling ? { cooling: S.cooling } : {}), ...(S.tco ? { tco: { preset: S.tco, cost: 'n5_cowos_s' } } : {}) })));
    if (!r) return;
    S.last = r;
    markEvalStale(false);
    renderEval(r);
    status(`就绪 · ${Math.round(performance.now() - t0)} ms`);
    runSensitivity(r);
  } catch (e) { showErr(e.message); markEvalStale(!!S.last); }
}
// 0.130: a rejected eval (400) left the previous result on screen looking current — dim it and say so
function markEvalStale(on) {
  for (const id of ['kpis', 'tab-eval']) $(id).classList.toggle('stale-res', on);
  if (on) $('warns').append(h('div', { class: 'warn' }, '下方结果来自上一次有效输入，与当前参数不符'));
}
// 0.97: the 敏感度 panel is filled after the main result (≈ 4 extra evaluations; a DiT point costs ≈ 5× the eval)
async function runSensitivity(r) {
  const b = body();
  if (S.best) b.scenario.serving = { ...b.scenario.serving, batch: r.summary.batch };
  // 0.227: the what-if checks the cap only when the user turned the cap on and gave a TDP (no default value)
  const capW = S.powerCap ? ((S.energy || {}).tdp_W ?? (S.budget || {}).tdp_W_card) : null;
  if (capW) b.power_cap_W = capW;
  $('sens-note').textContent = '敏感度计算中…';
  try {
    const x = await req('sens', '/api/sensitivity', b);
    if (!x || S.last !== r) return;
    r.sensitivity = x.sensitivity;
    renderSensitivity(r);
  } catch (e) { $('sens-note').textContent = '敏感度：' + e.message; }
}
function kpi(label, value, sub, cls = '') {
  return h('div', { class: 'kpi ' + cls }, h('div', { class: 'l' }, label), h('div', { class: 'v' }, value), h('div', { class: 's' }, sub));
}
function boundTag(b, dq) {
  // 0.290: dq = the VECTOR-bound stage's vector time is mostly weight dequant (api.dequant_bound)
  if (!b) return '—';
  const t = h('span', { class: 'bound ' + b, title: BOUND_ZH[b] + (dq ? ' · 主要是权重反量化' : '') }, b);
  return dq ? h('span', {}, t, h('span', { class: 'small', title: '向量时间过半是权重反量化（码本 / 打包格式在向量单元解码）' }, ' 反量化')) : t;
}
const DQ_ZH = ' · 向量时间过半为权重反量化';
function ttftFlag(ok, ms) {
  if (ok === null || ok === undefined) return h('span', { class: 'flag pend' }, '—');
  return h('span', { class: 'flag ' + (ok ? 'ok' : 'no'), title: 'DP 组内 prefill 的 TTFT 与 SLO 比较' },
    (ok ? '✓ ' : '✗ ') + (ms === undefined ? '' : ms === null ? '不可行' : num(ms) + ' ms'));
}
function renderEval(r) {
  const s = r.summary, sv = r.scenario.serving, g = r.goodput;
  const hv = (r.stages || [])[s.heaviest_stage];
  S.dq = !!(hv && hv.dequant_bound);
  const m = model();
  put($('model-badges'), ...badges(m, r.model.what_if));
  put($('warns'), ...s.warnings.filter((w) => !w.startsWith('容量不足')).map((w) => h('div', {}, w)),
    ...(r.model.what_if ? [h('div', {}, 'what-if：dtype 已偏离官方发布，结果仅供推演。')] : []));
  renderStages(r);
  renderWalls(r);
  renderEnergy(r);
  renderFabric(r);
  renderShore(r.shoreline);       // 0.312: chip-panel shoreline buildability
  renderThermal(r.thermal);       // 0.313: thermal / power buildability
  renderTco(r.tco);               // 0.317: $/M unit (opt-in)
  renderBudget(r);
  renderSensitivity(r);
  renderPD(r);
  { const sc = r.scenario, P = sc.d2d_enabled ? (sc.package_cards || 1) : 1, N = sc.node_cards || 0,
      // 0.78: shares of the bytes actually sent (per algorithm and tier: what the energy table charges)
      sum = (k) => r.stages.reduce((x, st) => x + (st.link_GB && st.link_GB.wire ? st.link_GB.wire[k] || 0 : 0), 0),
      tot = sum('d2d') + sum('link') + sum('net');
    const parts = [];
    if (P > 1) parts.push(`D2D ${tot > 0 ? pct(sum('d2d') / tot) : '—'}`);
    if (N > 0) parts.push(`跨节点 ${tot > 0 ? pct(sum('net') / tot) : '—'}`);
    $('tier-note').textContent = parts.length ? `上线字节分层（按所选集合通信算法的实际发送量；每封装 ${P} die${N ? `，每节点 ${N} 卡` : ''}）：${parts.join('，')}，其余走节点内 scale-up` : ''; }
  renderAssumptions(r);
  if (!s.fits) { $('kpis').hidden = true; runFit(); return; }
  $('fit').hidden = true;
  $('kpis').hidden = false;
  const cap = S.memInfo ? S.memInfo.capacity_GiB : NaN;
  const k = [];
  const auto = S.best ? '（自动）' : '';
  if (s.gen) { put($('kpis'), ...domainKpis(s, cap, auto)); return; }
  if (s.phase === 'decode') {
    const over = s.tpot_ms > sv.tpot_slo_ms;
    k.push(kpi('TPOT', num(s.tpot_ms) + ' ms', `batch ${s.batch}${auto} · SLO ${sv.tpot_slo_ms} ms${over ? ' · 超出' : ''}`, over ? 'warn' : ''));
    k.push(kpi('吞吐 / 卡', num(s.tok_s_card) + ' tok/s', `共 ${num(s.tok_s)} tok/s · ${s.cards} 卡 · ${s.layout}`));
    // 0.226: tree drafting — headline TPOT uses the chain lower bound by default; the band and the upper bound are secondary
    const sp = r.spec;
    if (sp && sp.tau_indep !== undefined)
      k.push(h('div', { class: 'kpi', id: 'kpi-tree-band' }, h('div', { class: 'l' }, `树 TPOT 区间（主值 ${sp.accept_model}）`),
        h('div', { class: 'v' }, `${num(sp.tpot_ms_chain)} … ${num(sp.tpot_ms_indep)} ms`),
        h('div', { class: 's' }, `τ chain ${num(sp.tau_chain)} · rank ${num(sp.tau_rank)} · indep ${num(sp.tau_indep)}；上界 TPOT ${num(sp.tpot_ms_indep)} ms 仅供参考（EAGLE-1 对照：indep ${pct(sp.check.indep[0])}…${pct(sp.check.indep[1])}，rank ${pct(sp.check.rank[0])}…${pct(sp.check.rank[1])}，chain ${pct(sp.check.chain[0])}…${pct(sp.check.chain[1])}）`)));
  } else {
    const over = s.ttft_ms > sv.ttft_slo_ms;
    const vz = s.vision;
    k.push(kpi('TTFT', num(s.ttft_ms) + ' ms', `batch ${s.batch} · prompt ${vz ? `${vz.text_prompt} 文本 + ${vz.image_tokens} ${vz.video ? '视觉（图像 + 视频）' : '图像'} token` : sv.prompt} · SLO ${sv.ttft_slo_ms} ms`
      + (vz && vz.cards ? ` · 含视觉编码 ${num(vz.s * 1e3)} ms` : ''), over ? 'warn' : ''));
    k.push(kpi('prefill 吞吐 / 卡', num(s.tok_s_card) + ' tok/s', `共 ${num(s.tok_s)} tok/s · ${s.cards} 卡 · ${s.layout}`));
  }
  k.push(h('div', { class: 'kpi' }, h('div', { class: 'l' }, '绑定瓶颈 · 有效 MAC'),
    h('div', { class: 'v' }, boundTag(s.bound, S.dq), ' ', pct(s.array_util)),
    h('div', { class: 's' }, `${BOUND_ZH[s.bound] || ''}${S.dq ? DQ_ZH : ''} · 最重流水级 ${s.heaviest_stage}`)));
  if (g) k.push(h('div', { class: 'kpi ' + (g.ttft_ok ? '' : 'warn') }, h('div', { class: 'l' }, 'goodput / 卡（含 prefill）'),
    h('div', { class: 'v' }, num(g.tok_s_card) + ' tok/s'),
    h('div', { class: 's' }, 'DP prefill TTFT ', ttftFlag(g.ttft_ok, g.ttft_ms), g.prefill_batch ? ` · prefill batch ${g.prefill_batch}` : '')));
  else k.push(kpi('映射组织', (S.cat.mappings.find((x) => x.id === s.mapping) || {}).label || s.mapping, MAP_DESC[s.mapping] || ''));
  const frac = isFinite(cap) && cap > 0 ? Math.min(1, s.dram_need_GiB / cap) : 0;
  k.push(h('div', { class: 'kpi' }, h('div', { class: 'l' }, 'DRAM 需求 / 容量（每卡）'),
    h('div', { class: 'v' }, `${num(s.dram_need_GiB)} / ${num(cap)} GiB`),
    h('div', { class: 's' }, h('span', { class: 'ubar wide' }, h('i', { style: `width:${frac * 100}%` })), `SRAM 驻留 ${pct(s.residency)}`)));
  if (s.vision) {
    const v = s.vision;
    if (v.images || !v.video) k.push(kpi('视觉编码器', v.cards ? num(v.s * 1e3) + ' ms' : '—',
      `${v.label} · ${v.images} 张/请求 · ${v.px[0]}×${v.px[1]} → ${v.resized_px[0]}×${v.resized_px[1]} · ${v.tokens_per_image} token/张`
      + (v.cards ? ` · ${num(v.tflop)} TFLOP · ${v.cards} 卡各 ${v.per_card} 张（数据并行「假设」）· ${BOUND_ZH[v.bound] || v.bound}` : ' · decode 不跑编码器，图像 token 在 KV 中')
      + ` · 权重 ${num(v.weights_GB)} GB 在首级`));
    const vv = v.video;
    if (vv) k.push(kpi('视频编码', vv.s ? num(vv.s * 1e3) + ' ms' : '—',
      `${vv.videos} 段/请求 · ${vv.frames} 帧 → ${vv.slices} 时间片 · ${vv.px[0]}×${vv.px[1]} → ${vv.resized_px[0]}×${vv.resized_px[1]} · ${vv.tokens_per_video} token/段`
      + (vv.cap ? ' · 逐帧上限' : '') + (vv.s ? ` · ${num(vv.tflop)} TFLOP · 每卡 ${vv.slices_per_card} 片` : ' · decode 不跑编码器，视频 token 在 KV 中')
      + (v.images ? '' : ` · ${v.label} 权重 ${num(v.weights_GB)} GB 在首级`)));
  }
  if (s.tts) {         // 0.269: TTS — one decode step = one latent = s_per_step of audio
    const t = s.tts, g = t.gflop_per_step || {};
    k.push(kpi('语音合成 TTS', t.rtf != null ? `RTF ${num(t.rtf)}` : '—',
      `每步 ${num(t.s_per_step * 1e3)} ms 音频 · 流匹配 ${t.flow_steps} 步 × CFG ${t.cfg}`
      + (t.audio_s_per_s != null ? ` · ${num(t.audio_s_per_s)} 音频秒/秒 · 实时流 ${t.streams_realtime}` : '')
      + ` · 每步 GFLOP：头 ${num(g.total)}（流 ${num(g.flow)} · VAE ${num(g.vae)}）vs LLM ≈ ${num(g.llm_approx)}`
      + ` · 头权重每步读 ${num(t.head_w_GB_per_step)} GB（存 ${num(t.head_w_GB_stored)} GB）`, t.rtf != null && t.rtf > 1 ? 'warn' : ''));
  }
  if (s.asr) {         // 0.270: speech input — cost per audio second (this phase)
    const a = s.asr;
    k.push(kpi('语音识别 ASR（本阶段）', a.audio_s_per_s_card != null ? `${num(a.audio_s_per_s_card)} 音频秒/秒/卡` : '—',
      `${num(a.audio_s)} s 音频 → 编码器 ${a.enc_positions} 位置` + (a.windows ? `（${a.windows} 个 30 s 填充窗）` : '')
      + (a.cross ? ` · 交叉注意力（解码器 prompt 不含音频 token）· 交叉 K/V ${num(a.cross_kv_MB_per_seq)} MB/序列` : ` · prompt 音频 token ${a.prompt_audio_tokens}`)
      + (a.truncated_s ? ` · 超过 ${num(a.max_audio_s)} s 的 ${num(a.truncated_s)} s 被截断（处理器 / 位置表上限）` : '')   // 0.273: per-model cap
      + (a.first_token_s != null ? ` · 首 token ${num(a.first_token_s * 1e3)} ms（编码器 ${num(a.encoder_s * 1e3)} ms）` : '')
      + (a.rtf_decode != null ? ` · 解码 RTF ${num(a.rtf_decode)}` : '')));
  }
  if (r.speech && !r.speech.error) {   // 0.270: end to end over both phases (core/speech.py)
    const p = r.speech;
    if (p.kind === 'asr') k.push(kpi('语音端到端 · ASR', `RTF ${num(p.rtf)}`,
      `${num(p.audio_s)} s 音频 → ${p.out_len} token · 首 token ${num(p.first_token_s * 1e3)} ms（编码器 ${num(p.encoder_s * 1e3)} ms · prompt 音频 token ${p.prompt_audio_tokens}）· 共 ${num(p.total_s)} s · ${num(p.audio_s_per_s_card)} 音频秒/秒/卡（静态 batch，两阶段串行「近似」）`,
      p.rtf > 1 ? 'warn' : ''));
    else if (p.kind === 'cosyvoice') k.push(kpi(`语音端到端 · ${p.label || 'CosyVoice' + p.version}`, `首音频 ${num(p.first_audio_s * 1e3)} ms`,   // 0.271; 0.273 label
      `${num(p.audio_out_s)} s 输出音频 = ${p.speech_tokens} 语音 token（LM RTF ${num(p.lm_rtf)}）· 分块 ${p.hops.length > 6 ? `${p.hops[0]} token × ${p.hops.length}` : p.hops.join('/') + ' token'}，`
      + (p.stream === 'cache' ? '每块只算新 token（编码器 / 估计器 K/V 缓存）' : '每块 flow 从头重算') + `（Euler ${p.flow_steps} 步 × CFG ${p.cfg}）`
      + ` · 语音卡 RTF ${num(p.rtf)}（${p.streams_per_card} 路）· 实时路数 ${p.streams_realtime} · 常驻实例首音频 ${num(p.first_audio_warm_s * 1e3)} ms（${p.stream === 'cache' ? '编码器缓存不裁剪' : 'hop 不复位'}）· ${num(p.audio_out_s_per_s_card)} 输出音频秒/秒/卡`
      + (p.audio_in ? ` · 输入 ${num(p.audio_in.audio_s)} s 音频 = ${p.audio_in.prompt_audio_tokens} token（编码器 ${num(p.audio_in.encoder_s * 1e3)} ms）` : ''),
      p.rtf > 1 || p.lm_rtf > 1 ? 'warn' : ''));
    if (p.kind === 'cosyvoice' && p.split_first) {   // 0.273: first-audio split + per-chunk flow / HiFT
      const f = p.split_first, ms = (a) => a.map((x) => num(x * 1e3)).join(' / ');
      k.push(kpi(`${p.label || 'CosyVoice'} 首音频拆分`, `${num(p.first_audio_s * 1e3)} ms`,
        `LM 首 token ${num(f.lm_ttft_s * 1e3)} ms + ${p.hops[0]}+3 token ${num(f.lm_tokens_s * 1e3)} ms + flow ${num(f.flow_chunk0_s * 1e3)} ms + HiFT ${num(f.hift_chunk0_s * 1e3)} ms`
        + ` · 每块 flow ${ms(p.flow_s)} ms · HiFT ${ms(p.hift_s)} ms · 估计器权重 SRAM 未命中 ${num(p.flow_pin_miss * 100)}%`));
    }
    if (p.kind === 's2st') {     // 0.279 Index-Echo: speech → translated speech, serial, non-streaming
      const f = p.split || {}, ms = (x) => num((x || 0) * 1e3);
      k.push(kpi(`语音翻译端到端 · ${p.label}`, `RTF ${num(p.rtf)}`,
        `${num(p.audio_s)} s 源音频 → 原文 ${p.src_tokens} + 译文 ${p.tgt_tokens} token → ${p.speech_tokens} 语音 token → ${num(p.audio_out_s)} s 输出（非流式：首音频 = 全程 ${ms(p.total_s)} ms）`
        + ` · 编码器 ${ms(f.encoder_s)} · ST 预填充 ${ms(f.st_prefill_s)} + 解码 ${ms(f.st_decode_s)} + 隐状态前向 ${ms(f.st_hidden_pass_s)} · 映射器 ${ms(f.mapper_s)}`
        + ` · CV3 预填充 ${ms(f.cv3_prefill_s)} + 解码 ${ms(f.cv3_decode_s)} · flow ${ms(f.flow_s)} · HiFT ${ms(f.hift_s)} ms · 单卡 ${num(p.card_GB)} GB`
        + (f.speech_tokenizer_s !== undefined ? ` · 语音分词器 ${ms(f.speech_tokenizer_s)} ms · 重载固定权重 ${ms(f.repin_s)} ms` : '')   // 0.280
        + (p.frontend && p.frontend.campplus_gflop_host ? ` · CampPlus 主机 CPU ${num(p.frontend.campplus_gflop_host)} GFLOP（不计卡时间）` : '')
        + (p.clips > 1 ? ` · 并发 ${p.clips} 段` : '')
        + (p.fits ? '' : ' · 放不下'), p.rtf > 1 || !p.fits ? 'warn' : ''));
    }
    if (p.kind === 'omni') k.push(kpi('语音端到端 · Omni 语音输出', `首音频 ${num(p.first_audio_s * 1e3)} ms`,   // 0.271
      `${num(p.audio_out_s)} s 输出音频 = ${p.codec_tokens} codec token（Talker 每步 ${num(p.talker_step_s * 1e3)} ms）· DiT 每 ${num(p.chunk_s)} s 分块 ${num(p.dit_chunk_s * 1e3)} ms（RK4 ${p.dit_evals} 次 × CFG ${p.cfg}）`
      + ` · 语音卡 RTF ${num(p.rtf)}（${p.streams_per_card} 路）· 实时路数 ${p.streams_realtime} · 共 ${num(p.total_s)} s · ${num(p.audio_out_s_per_s_card)} 输出音频秒/秒/卡（含 ${p.speech_cards} 张语音卡「假设」）`
      + (p.speech_card_fits ? '' : ' · 语音卡放不下'), p.rtf > 1 || !p.speech_card_fits ? 'warn' : ''));
    if (p.kind === 'omni') {     // 0.273: first-audio split, speech-card SLC block (0.272), audio input
      const f = p.split_first || {};
      k.push(kpi('Omni 首音频拆分', `${num(p.first_audio_s * 1e3)} ms`,
        `Thinker 首 token ${num(f.thinker_ttft_s * 1e3)} + 1 步 ${num(f.thinker_tpot_s * 1e3)} · Talker 预填充 ${num(f.talker_prefill_s * 1e3)} + 48 步 ${num(f.talker_steps_s * 1e3)}`
        + ` · DiT 块 0 ${num(f.dit_chunk0_s * 1e3)} · 声码器 ${num(f.voc_chunk0_s * 1e3)} ms · 首块 ${num(p.first_chunk_audio_s)} s 音频`
        + (p.streams_per_card > 1 ? ` · 最后一路 ${num(p.first_audio_last_s * 1e3)} ms（token2wav batch 1）` : '')));
      const c = p.slc;
      if (c) k.push(kpi('Omni 语音卡 · SLC 钉住', c.mib ? `SLC ${num(c.mib)} MiB` : 'SLC 无',
        `每音频秒：Talker ${num(c.talker_s_per_audio_s)} s（权重 ${num(c.talker_weight_GB)} GB/步，命中 ${num(c.talker_hit * 100)}%）`
        + ` · DiT ${num(c.dit_s_per_audio_s)} s（SRAM 未命中 ${num(p.dit_pin_miss * 100)}%，SLC 命中 ${num(c.dit_hit * 100)}%）`
        + ' · 钉住顺序：DiT 复读权重 → Talker（芯片 slc_mib / slc_policy = pin）', p.rtf > 1 ? 'warn' : ''));
      if (p.audio_in) k.push(kpi('Omni 音频输入', `${p.audio_in.prompt_audio_tokens} token`,
        `${num(p.audio_in.audio_s)} s 音频 · 编码器 ${num(p.audio_in.encoder_s * 1e3)} ms`));
    }
    if (p.kind === 'kimi') {     // 0.273 Kimi-Audio: parallel text / audio heads → chunked DiT detokenizer → BigVGAN
      const f = p.split_first || {}, ms = (a) => a.map((x) => num(x * 1e3)).join(' / ');
      k.push(kpi(`语音端到端 · ${p.label}`, `首音频 ${num(p.first_audio_s * 1e3)} ms`,
        `${num(p.audio_out_s)} s 输出音频 = ${p.audio_tokens} 音频 token（${p.token_rate} Hz，前 ${p.delay_steps} 步空，LM RTF ${num(p.lm_rtf)}）`
        + ` · 分块 ${p.chunks.join('/')} token（+${p.look_ahead_tokens} 前瞻），DiT Euler ${p.dit_evals} 次 + 1 次 K/V 提交`
        + ` · 语音卡 RTF ${num(p.rtf)}（${p.streams_per_card} 路）· 实时路数 ${p.streams_realtime}`
        + ` · 发布版 kimia.py（先生成完再去分词）首音频 ${num(p.first_audio_released_s * 1e3)} ms · ${num(p.audio_out_s_per_s_card)} 输出音频秒/秒/卡`
        + (p.speech_card_fits ? '' : ' · 语音卡放不下'), p.rtf > 1 || p.lm_rtf > 1 || !p.speech_card_fits ? 'warn' : ''));
      k.push(kpi(`${p.label} 首音频拆分`, `${num(p.first_audio_s * 1e3)} ms`,
        `LM 首 token ${num(f.lm_ttft_s * 1e3)} ms + ${p.delay_steps}+${p.chunks[0]}−1 步 ${num(f.lm_tokens_s * 1e3)} ms + DiT ${num(f.dit_chunk0_s * 1e3)} ms + BigVGAN ${num(f.voc_chunk0_s * 1e3)} ms`
        + ` · 首块 ${num(p.first_chunk_audio_s)} s 音频 · 每块 DiT ${ms(p.dit_s)} ms（K/V 帧 ${p.dit_kv_frames.join('/')}）· BigVGAN ${ms(p.voc_s)} ms`
        + ` · DiT 权重 SRAM 未命中 ${num(p.dit_pin_miss * 100)}%`));
      if (p.audio_in) k.push(kpi(`${p.label.split(' ')[0]} 音频输入`, `${p.audio_in.prompt_audio_tokens} token`,
        `${num(p.audio_in.audio_s)} s 音频 · Whisper 编码器 + 适配器 ${num(p.audio_in.encoder_s * 1e3)} ms`));
    }
    if (p.kind === 'moshi') {     // 0.274 Moshi: per 80 ms frame, serial on one card
      const f = p.split_frame || {}, b = p.bytes_per_frame || {};
      k.push(kpi(`语音端到端 · ${p.label}`, `帧 ${num(p.frame_s * 1e3)} ms / ${num(p.frame_ms)} ms`,
        `RTF ${num(p.rtf)}（${p.streams_per_card} 路）· Mimi 编码 ${num(f.mimi_encode_s * 1e3)} + 时间步 ${num(f.temporal_s * 1e3)}（KV ${p.ctx_frames} 帧）`
        + ` + 深度 ${p.depformer_steps} 步 × ${p.depformer_layer_passes / p.depformer_steps} 层 ${num(f.depformer_s * 1e3)} + Mimi 解码 ${num(f.mimi_decode_s * 1e3)} ms`
        + ` · 响应延迟 ${num(p.first_audio_s * 1e3)} ms（下限 ${num(p.latency_floor_s * 1e3)} ms）· 实时路数 ${p.streams_realtime}`
        + (p.layer_overhead_s ? ` · 层固定开销 ${num(p.layer_overhead_us)} µs × ${Object.values(p.layer_passes).reduce((a, x) => a + x, 0)} 次串行层（深度 + Mimi）= ${num(p.layer_overhead_s * 1e3)} ms` : ''),   // 0.275
        p.rtf > 1 || !p.fits ? 'warn' : ''));
      k.push(kpi('Moshi 每帧复读字节', `${num(p.bytes_per_frame_GB)} GB`,
        `时间 Transformer ${num(b.temporal_GB)} + KV ${num(b.kv_GB)} + 深度 Transformer ${num(b.depformer_GB)} + Mimi ${num(b.mimi_GB)} GB`
        + ` · 实时需有效 DRAM ${num(p.dram_GBps_for_realtime)} GB/s（当前 ${num(p.dram_GBps)}）· 每帧全部权重读一遍 → SLC 每钉住 1 GB 省 12.5 GB/s`));
    }
        if (p.kind === 'qwen3_tts') {     // 0.338 Qwen3-TTS: per 80 ms frame — Talker + code predictor + tokenizer
      const f = p.split_frame || {};
      k.push(kpi(`语音端到端 · ${p.label}`, `帧 ${num(p.frame_s * 1e3)} ms / ${num(p.frame_ms)} ms`,
        `RTF ${num(p.rtf)}（${p.streams_per_card} 路）· Talker ${num(f.talker_s * 1e3)} + code predictor ${p.cp_steps} 步 ${num(f.code_predictor_s * 1e3)}`
        + ` + tokenizer 解码 ${num(f.tokenizer_s * 1e3)} ms · 首音频 ${num(p.first_audio_s * 1e3)} ms · 实时路数 ${p.streams_realtime}`
        + ` · predictor ${num(p.code_predictor_GB)} GB + tokenizer ${num(p.tokenizer_GB)} GB`
        + (p.speaker_encode_s ? ` · 说话人编码 ${num(p.speaker_encode_s * 1e3)} ms` : ''),
        p.rtf > 1 || !p.fits ? 'warn' : ''));
    }
    if (p.kind === 'qwen3_omni') {     // 0.345 Qwen3-Omni: Thinker + Talker MoE + code predictor + code2wav per 80 ms
      const f = p.split_frame || {}, sf = p.split_first || {};
      k.push(kpi(`语音端到端 · ${p.label}`, `帧 ${num(p.frame_s * 1e3)} ms / ${num(p.frame_ms)} ms`,
        `RTF ${num(p.rtf)}（${p.streams_per_card} 路）· Talker MoE ${num(f.talker_s * 1e3)} + code predictor ${p.cp_steps} 步 ${num(f.code_predictor_s * 1e3)}`
        + ` + code2wav ${num(f.code2wav_s * 1e3)} ms · 首音频 ${num(p.first_audio_s * 1e3)} ms（Thinker TTFT ${num((sf.thinker_ttft_s || 0) * 1e3)}）`
        + ` · 实时路数 ${p.streams_realtime} · Talker ${num(p.talker_GB)} + predictor ${num(p.code_predictor_GB)} + code2wav ${num(p.code2wav_GB)} GB`,
        p.rtf > 1 || !p.fits ? 'warn' : ''));
    }
    if (p.kind === 'moss_tts') {     // 0.346 MOSS-TTS Delay: backbone + n_vq audio heads per 80 ms
      const f = p.split_frame || {}, sf = p.split_first || {};
      k.push(kpi(`语音端到端 · ${p.label}`, `帧 ${num(p.frame_s * 1e3)} ms / ${num(p.frame_ms)} ms`,
        `RTF ${num(p.rtf)}（${p.streams_per_card} 路）· 主干 ${num(f.backbone_s * 1e3)} + ${p.n_vq} 路音频头 ${num(f.audio_heads_s * 1e3)} ms`
        + ` · 首音频 ${num(p.first_audio_s * 1e3)} ms（delay ${p.delay_frames} 帧）· 实时路数 ${p.streams_realtime}`
        + ` · 音频头/码本 ${num(p.audio_heads_GB)} GB`
        + (p.tokenizer_note ? ` · ${p.tokenizer_note}` : ''),
        p.rtf > 1 || !p.fits ? 'warn' : ''));
    }

if (p.kind === 'tts') k.push(kpi(`语音端到端 · ${p.label || 'TTS'}`, `RTF ${num(p.rtf)}`,
      `${num(p.audio_out_s)} s 音频输出 = ${p.steps} 步 · 首音频 ${num(p.first_audio_s * 1e3)} ms · 共 ${num(p.total_s)} s · ${num(p.audio_out_s_per_s_card)} 输出音频秒/秒/卡`
      + (p.split_first && p.split_first.prompt_s != null ? ` · 非流式：提示音频 ${num(p.prompt_audio_s)} s 编码 ${num(p.split_first.prompt_s * 1e3)} + 预填充 ${num(p.split_first.prefill_s * 1e3)}`   // 0.275 FireRedTTS3
        + ` + ${p.steps} 步 ${num(p.split_first.steps_s * 1e3)}（每步 ${num(p.tpot_s * 1e3)} ms：主干 + DiT ${p.flow_steps} 步 × CFG ${p.cfg} + patch 编码器）+ RedAE 解码 ${num(p.split_first.redae_decode_s * 1e3)} ms` : '')
      + (p.first_chunk_frames ? ` · 流式：每步 1 帧 ${num(p.frame_ms)} ms（主干 + 13 层码本塔，TPOT ${num(p.tpot_s * 1e3)} ms）· 首音频 = 预填充 ${num(p.split_first.prefill_s * 1e3)}`   // 0.276 Drama 3
        + `（文本 + 参考音频 ${p.ref_rows} 行）+ 首块 ${p.first_chunk_frames} 帧 ${num(p.split_first.first_chunk_steps_s * 1e3)} ms`
        + (p.dac ? ` + DAC 首窗 ${num(p.split_first.dac_window0_s * 1e3)} ms · DAC 与 LM 同卡分时（fp32 ${num(p.dac.GB)} GB，${num(p.dac.gflop_per_frame)} GFLOP/帧，有状态，${p.dac.batch} 路同批）`   // 0.277
          + `：RTF ${num(p.lm_rtf)}（LM）+ ${num(p.dac.load)}（DAC）· 无状态重解左上下文 ${num(p.dac.redecode_s_per_request * 1e3)} ms/请求（有状态 ${num(p.dac.s_per_request_batch1 * 1e3)}）` : ' · DAC 解码未计') : '')
      + (p.dit_pin ? ` · fp32 DiT ${num(p.dit_pin.dit_GB)} GB × ${p.dit_pin.reads_per_step} 读/步：SRAM ${num(p.dit_pin.sram_pinned_GB)} + SLC ${num(p.dit_pin.slc_GB)} GB，`   // 0.276
        + `DRAM ${num(p.dit_pin.dram_GB_per_step)} GB/步（全驻留需 SLC ≈ ${num(p.dit_pin.slc_full_GiB)} GiB）` : '')
      + (p.bf16_recast ? ` · 若按 GPU autocast 逐步重铸 bf16：+${num(p.bf16_recast.extra_GB_per_step)} GB/步 → 每步 ${num(p.bf16_recast.tpot_s * 1e3)} ms、RTF ${num(p.bf16_recast.rtf)}（未计入）` : ''),
      p.rtf > 1 ? 'warn' : ''));
  }
  if (r.balance) {     // 0.205: machine balance vs workload arithmetic intensity
    const b = r.balance;
    k.push(kpi('机器平衡 · machine balance', `${num(b.chip_flop_per_byte)} FLOP/B`,
      `负载 workload ${num(b.workload_flop_per_byte)} FLOP/B · 比值 ratio ${num(b.ratio)}× · 原始带宽 raw ${num(b.chip_flop_per_byte_raw)} FLOP/B`
      + (b.reachable !== null && b.reachable !== undefined
        ? ` · 临界 batch critical batch ${b.critical_batch ?? `∞（${ASYM_ZH[b.asymptote_by] || b.asymptote_by || 'KV'} 受限 · saturation-bound）`} · 上限 limit ${b.batch_limit}`
          + (b.limited_by ? `（${LIMIT_ZH[b.limited_by] || b.limited_by}）` : '')
          + (b.asymptote_by ? ` · 饱和来源 ${ASYM_ZH[b.asymptote_by] || b.asymptote_by}` : '')
          + ` · 饱和强度 asymptote ${num(b.ai_asymptote)} FLOP/B` : '')
      + (b.idle ? ` · ${b.idle === 'compute' ? '算力闲置 compute idle' : '带宽闲置 bandwidth idle'}` : '')
      + (b.hint ? ` · ${b.hint}` : ''), b.warning ? 'warn' : ''));
    if (b.warning) $('warns').append(h('div', { class: 'warn balance-warn' }, b.warning));   // 0.206: only when balance is unreachable within the limits
  }
  if (s.host) {
    const hh = s.host;
    k.push(kpi('主机开销', num(hh.exposed_s * 1e3) + ' ms 暴露', `${hh.overlap} · 每 ${hh.steps} 步 · ${num(hh.s * 1e3)} ms 主机 / ${num(hh.device_s * 1e3)} ms 设备`
      + (hh.host_bound ? ' · 主机受限' : ''), hh.host_bound ? 'warn' : ''));
  }
  put($('kpis'), ...k);
}
function memKpi(s, cap) {
  const frac = isFinite(cap) && cap > 0 ? Math.min(1, s.dram_need_GiB / cap) : 0;
  return h('div', { class: 'kpi' }, h('div', { class: 'l' }, 'DRAM 需求 / 容量（每卡）'),
    h('div', { class: 'v' }, `${num(s.dram_need_GiB)} / ${num(cap)} GiB`),
    h('div', { class: 's' }, h('span', { class: 'ubar wide' }, h('i', { style: `width:${frac * 100}%` })),
      s.gen && s.gen.act_GiB !== undefined ? `激活常驻 ${num(s.gen.act_GiB)} GiB · SRAM 驻留 ${pct(s.residency)}` : `SRAM 驻留 ${pct(s.residency)}`));
}
function boundKpi(s) {
  return h('div', { class: 'kpi' }, h('div', { class: 'l' }, '绑定瓶颈 · 有效 MAC'),
    h('div', { class: 'v' }, boundTag(s.bound, S.dq), ' ', pct(s.array_util)),
    h('div', { class: 's' }, `${BOUND_ZH[s.bound] || ''}${S.dq ? DQ_ZH : ''} · 最重流水级 ${s.heaviest_stage}`));
}
function domainKpis(s, cap, auto) {
  // video: clip latency, per-frame latency, frames/s/card; protein: batch latency, sequences/s/card, residues/s/card
  const g = s.gen, w = g.workload;
  const k = [];
  if (g.unit === 'frame') {
    const over = !s.slo_ok;
    const pl = g.pipeline;
    const im = !!w.image;           // 0.119: image DiT — per-image wording, no frame / fps axis
    k.push(kpi(im ? '单张延迟' : '单段延迟（clip）', fmtDur(g.clip_s),
      `${w.width}×${w.height}${im ? '' : ` · ${w.frames} 帧`} · ${w.steps} 步 × CFG ${w.cfg} · batch ${s.batch}${auto} · SLO ${fmtDur(g.slo_s)}${over ? ' · 超出' : ''}`
      + (pl ? ` · 文本编码 ${fmtDur(pl.te_s)}${pl.enc_s ? ` + 参考图编码 ${fmtDur(pl.enc_s)}` : ''} + 去噪 ${fmtDur(g.denoise_s)} + 解码 ${fmtDur(pl.decode_s)}${pl.load_s ? ` + 主机重载 ${fmtDur(pl.load_s)}` : ''} · 组件${pl.placement === 'auto' ? '（自动）' : ''}${pl.place_label}` : ' · 只计 DiT 去噪（文本编码器 / VAE 未计）'), over ? 'warn' : ''));
    const sc = g.step_cache;
    if (sc) k.push(kpi('跳步缓存', `${sc.skip} / ${sc.steps} 步跳过`,
      `${sc.mode} · 跳过的步 ${fmtDur(sc.t_skip_ms / 1e3)}（只跑嵌入 + 输出头 + 残差加）· 省去噪 ${fmtDur(sc.denoise_saved_s)} · 残差缓存 ${num(sc.buffer_GiB_card)} GiB/卡`));
    const mc = g.mode_cache;      // 0.255 FLUX 3 Base mode-stream reuse (SGLang StaticStreams)
    if (mc) k.push(kpi('模态流复用', `${fmtDur(mc.first_ms / 1e3)} → ${fmtDur(mc.reused_ms / 1e3)}`,
      `第 1 步全算，之后每步只跑图像分模态块 · 复用 ${num(mc.rows)} 行（文本 + 参考图）· ${num(mc.extract_tflop_seq)} → ${num(mc.cached_tflop_seq)} TFLOP/步/序列 · 缓存 ${num(mc.cache_GiB_card)} GiB/卡`));
    if (im) k.push(kpi('每去噪步', fmtDur(g.step_ms / 1e3), `${num(w.seq_tokens)} token / 前向 · ${w.steps} 步 × CFG ${w.cfg}`));
    else k.push(kpi('每帧延迟', fmtDur(g.s_per_frame),
      `每去噪步 ${fmtDur(g.step_ms / 1e3)} · ${num(w.seq_tokens)} token / 前向${w.audio_tokens ? `（含音频 ${num(w.audio_tokens)}）` : ''}${w.attention === 'factorized' ? ' · 分解注意力' : ''} · 视频 ${num(w.video_s)} s${g.realtime_x ? ` · 实时倍率 ${num(g.realtime_x)}×` : ''}`));
    k.push(kpi('吞吐 / 卡', im ? num(g.frames_per_s_card * 3600) + ' 张/小时' : num(g.frames_per_s_card) + ' 帧/s',
      `${im ? `${num(g.frames_per_s_card)} 张/s/卡` : `${num(g.clips_per_hour_card)} 段/小时/卡`} · ${s.cards} 卡 · ${s.layout} · ${num(g.tflop_per_request)} TFLOP/${im ? '张' : '段'}${pl ? `（其中文本编码 + 解码 ${num(pl.tflop / s.batch)}）` : ''}`));
  } else if (g.unit === 'window') {     // 0.106 genomics encoder: windows of a long record
    const over = !s.slo_ok;
    k.push(kpi('批延迟', fmtDur(g.batch_ms / 1e3),
      `batch ${s.batch}${auto} × ${w.seq_len} token（${num(w.bp_per_window)} bp）· SLO ${num(g.slo_ms)} ms${over ? ' · 超出' : ''}`, over ? 'warn' : ''));
    k.push(kpi('吞吐 / 卡', num(g.bp_per_s_card / 1e6) + ' Mbp/s',
      `${num(g.windows_per_s_card)} 窗口/s/卡（每窗口新增 ${num(w.new_bp_per_window)} bp，重叠 ${w.overlap_tokens} token）· ${s.cards} 卡 · ${s.layout}`));
    k.push(kpi('每窗口计算', num(g.tflop_per_request) + ' TFLOP', `${w.seq_len} token · 双向全注意力（S²）· 单次编码器前向`));
  } else {
    const over = !s.slo_ok;
    k.push(kpi('批延迟', fmtDur(g.batch_ms / 1e3),
      `batch ${s.batch}${auto} × ${w.seq_len} 残基 · SLO ${w.recycles ? num(g.slo_ms / 1e3) + ' s' : num(g.slo_ms) + ' ms'}${over ? ' · 超出' : ''}`, over ? 'warn' : ''));
    k.push(kpi('吞吐 / 卡', num(g.seq_per_s_card) + ' 序列/s',
      `${num(g.residues_per_s_card)} 残基/s/卡 · ${s.cards} 卡 · ${model().is_pair ? s.layout.replace('SP', 'DAP') : s.layout}`));
    k.push(w.recycles
      ? kpi('每序列计算', num(g.tflop_per_request) + ' TFLOP', `${w.seq_len} 残基${w.msa ? ` · MSA ${num(w.msa)} 行` : ''}${w.xmsa ? ` · extra MSA ${num(w.xmsa)} 行` : ''} · 主干 ${w.recycles} 遍${w.diff_steps ? ` · 扩散 ${w.diff_steps} 步 × ${w.samples} 样本` : ''}`)
      : kpi('每序列计算', num(g.tflop_per_request * 1e3) + ' GFLOP', `${w.tokens} token（含 <cls>/<eos>）· 单次编码器前向`));
  }
  k.push(boundKpi(s));
  k.push(memKpi(s, cap));
  return k;
}
function placeText(pl, sc) {
  const gb = (x) => num(x / 1e9) + ' GB';
  const cpu = pl.te_cpu ? `文本编码器在主机 CPU 上运行（Wan --t5_cpu；${fmtDur(pl.te_s)} = ${num(pl.parts.filter((p) => p.role === 'text_encoder').reduce((a, p) => a + p.tflop, 0))} TFLOP ÷ ${num(pl.host_TFLOPS)} TFLOPS「假设」，卡上不放编码器）；` : '';
  const fsdp = sc && sc.workload.dit_fsdp && (sc.layout.sp || 1) * sc.layout.dp > 1 ? `DiT 权重 FSDP 切到每级 ${(sc.layout.sp || 1) * sc.layout.dp} 张卡（Wan --dit_fsdp，逐层 all-gather 与计算重叠）；` : '';
  const vp = pl.vae_par > 1;
  const vae = vp ? `VAE 每卡一份（分块解码拆到 ${pl.vae_par} 张卡）` : 'VAE 在末级卡';
  const all = (pl.te_cpu ? 0 : pl.te_w) + pl.vae_w;
  if (pl.place === 'resident') return `${cpu}${fsdp}常驻——${pl.te_cpu ? '' : '文本编码器在首级卡、'}${vae}，与 DiT 同时占用显存（共 ${gb(all)}）`;
  const sh = pl.te_cards > 1 ? `文本编码器权重按 FSDP 切到 ${pl.te_cards} 张卡（每卡 ${gb(pl.te_card_w)}，含 2 层预取；逐层 all-gather ${fmtDur(pl.gather_s)}，与编码计算重叠）` : '';
  const off = pl.load_s ? `组件与 DiT 分时占用显存（需求取三者最大值），每请求从主机重载文本编码器 + DiT + VAE 权重 ${fmtDur(pl.load_s)}（${num(pl.host_GBps)} GB/s「假设」，主机保留副本）` : '';
  return cpu + fsdp + [sh, off].filter(Boolean).join('；') + '；' + vae;
}
async function runFit() {
  const box = $('fit');
  const v0 = S.ver;
  box.hidden = false;
  put(box, h('div', { class: 'muted' }, '容量不足，正在计算可行的修正方案…'));
  try {
    const f = await track(req('fit', '/api/fit', body()));
    if (!f || S.ver !== v0) return;      // an edit during the search: its own eval decides (and refits if needed)
    const m = model();
    const lines = [h('div', { class: 'fit-title' }, h('b', {}, '放不下：'),
      `${m.label} 在当前 ${f.cards} 卡上，最重流水级每卡需要 ${num(f.need_GiB)} GiB（其中权重 ${num(f.weights_GiB)} GiB${f.pipe_w_GiB ? `，含文本编码器 / VAE ${num(f.pipe_w_GiB)} GiB` : ''}），每卡容量 ${num(f.cap_GiB)} GiB。`)];
    const acts = [];
    if (f.max_batch) {
      acts.push(h('button', { class: 'btn', onclick: () => { S.sc.serving.batch = f.max_batch; syncInputs(); schedule(); } },
        `batch 改为 ${f.max_batch}（能放下的最大值）`));
      if (!S.best) acts.push(h('button', { class: 'btn ghost', onclick: () => { S.best = true; $('best-batch').checked = true; schedule(); } }, '开启自动 batch'));
    }
    if (f.min_cards) {
      const c = f.min_cards;
      acts.push(h('button', { class: 'btn', onclick: () => applyLayout(c.layout_obj, c.batch) },
        `改为 ${c.cards} 卡 · ${c.layout} · batch ${c.batch}（每卡 ${num(c.need_GiB)} GiB${c.meets_slo ? '' : isFull(m) ? '，延迟 SLO 未满足' : '，TPOT SLO 未满足'}${c.pow2_cards && c.pow2_cards !== c.cards ? `；2 的幂卡数为 ${c.pow2_cards}` : ''}）`));
    }
    if (m.domain === 'gen' && S.sc.workload.pipeline !== false && (S.sc.workload.placement || 'auto') !== 'auto') acts.push(h('button', { class: 'btn', onclick: () => { S.sc.workload.placement = 'auto'; syncInputs(); schedule(); } },
      '组件放置改为「自动」（常驻 → 文本编码器分片 → 顺序卸载，取第一个放得下的）'));
    if (m.domain === 'gen' && !S.sc.workload.dit_fsdp && (S.sc.layout.sp || 1) * S.sc.layout.dp > 1) acts.push(h('button', { class: 'btn', onclick: () => { S.sc.workload.dit_fsdp = true; syncInputs(); schedule(); } },
      `DiT 权重 FSDP 分片到 ${(S.sc.layout.sp || 1) * S.sc.layout.dp} 张卡（Wan --dit_fsdp）`));
    if (m.domain === 'gen' && !S.sc.workload.te_cpu && S.sc.workload.pipeline !== false) acts.push(h('button', { class: 'btn ghost', onclick: () => { S.sc.workload.te_cpu = true; syncInputs(); schedule(); } },
      '文本编码器放主机 CPU（Wan --t5_cpu；编码时间按主机 TFLOPS「假设」）'));
    if (m.domain === 'gen' && S.sc.workload.pipeline !== false) acts.push(h('button', { class: 'btn ghost', onclick: () => { S.sc.workload.pipeline = false; syncInputs(); schedule(); } },
      '只评估 DiT（文本编码器 / VAE 权重不计，相当于卸载到主机）'));
    if (f.min_mem) {
      const mm = f.min_mem;
      acts.push(h('button', { class: 'btn ghost', onclick: () => applyMem(mm.id) },
        `存储器改为 ${mm.count} ${S.memInfo && S.memInfo.kind === 'HBM' ? '堆栈' : '颗'} × ${+(mm.capacity_GiB / mm.count).toFixed(1)} GiB = ${num(mm.capacity_GiB)} GiB / 卡（${mm.tag_zh}）`));
    }
    if (!acts.length) lines.push(h('div', {}, `在 ${S.cat.max_cards || 8192} 卡以内、当前存储器类型的任何容量下都放不下；请换容量更大的存储器类型或更小的模型。`));
    else lines.push(h('div', { class: 'small muted' }, `一键修正（最少卡数的布局按${isFull(m) ? unitZh(m) + '/s/卡' : ' decode 吞吐'}取最优；存储器只在当前类型、速率内加大容量）：`));
    put(box, ...lines, h('div', { class: 'fit-acts' }, acts));
  } catch (e) { put(box, h('div', { class: 'err' }, '容量检查失败：' + e.message)); }
}
function applyLayout(lay, batch) {
  Object.assign(S.sc.layout, lay);
  if (batch) S.sc.serving.batch = batch;
  syncInputs(); cardsNote(); schedule();
}
async function applyMem(id) {
  try {
    const r = await req('mem', '/api/memory', { id });
    if (!r) return;
    S.memInfo = r; S.mem = { ...r.fields };
    fillMem(); paintMem(); schedule();
  } catch (e) { showErr('存储器：' + e.message); }
}
const E_UNIT = { token: 'token', 'prompt token': 'prompt token', frame: '帧', seq: '序列', window: '窗口' };
function renderEnergy(r) {
  const e = r.energy;
  if (!e) { put($('energy-tbl')); return; }
  const c = e.counts_per_unit, j = e.J_by_action || {};
  const u = e.unit === 'frame' && model() && model().workload && model().workload.image ? '张' : (E_UNIT[e.unit] || e.unit);   // 0.130
  const sci = (x) => (x === 0 ? '0' : x.toExponential(3));
  const rows = [['MAC（bf16 等效）', c.mac, '', 'mac', 'pJ_mac'], ['向量操作', c.vec, '', 'vec', 'pJ_vec'],
    ['SRAM 端口' + (e.sram_access && e.sram_access.scale > 1 ? `（本地分片 ${num(e.sram_access.slice_mib)} MiB · 线缆 ${num(e.sram_access.wire_mm)} mm · ×${num(e.sram_access.scale)}）` : ''), c.sram, ' B', 'sram', 'pJ_bit_sram'],   // 0.298
    ...(c.slc ? [['SLC 命中' + (e.slc_access && e.slc_access.scale > 1 ? `（${e.slc_access.deprecated ? '√C 已弃用 · ' : ''}线缆 ×${num(e.slc_access.scale)} @ ${num(e.slc_access.slc_mib)} MiB` + (e.slc_access.wire_mm != null ? ` · ${num(e.slc_access.wire_mm)} mm` + (e.slc_access.over_reticle ? ' · 超光罩' : '') : '') + '）' : ''), c.slc, ' B', 'slc', 'pJ_bit_slc']] : []),
    [c.slc ? 'DRAM 读写（SLC 未命中）' : 'DRAM 读写', c.dram, ' B', 'dram', e.dram_pJ_field || 'pJ_bit_dram'],
    ...(e.phy_pJ_field ? [['DRAM PHY（芯片侧）', c.dram, ' B', 'dram_phy', e.phy_pJ_field]] : []),   // 0.188
    ...(c.noc ? [['NoC 路由（字节·跳）' + (e.noc ? `（${e.noc.topology} · ${num(e.noc.engines)} 引擎 · 间距 ${num(e.noc.pitch_mm)} mm）` : ''), c.noc, ' B·跳', 'noc', 'pJ_bit_hop_noc'],
      ['NoC 链路导线（字节·间距；需同时填 NoC 与导线）', c.noc_wire, ' B·间距', 'noc_wire', 'pJ_bit_hop_noc']] : []),   // 0.299
    ...(c.d2d ? [['D2D 发送（封装内）', c.d2d, ' B', 'd2d', 'pJ_bit_d2d']] : []),
    [c.d2d || c.net ? '节点内 scale-up 发送' : '链路发送', c.link, ' B', 'link', 'pJ_bit_link'],
    ...(c.net ? [['跨节点网络发送', c.net, ' B', 'net', 'pJ_bit_net']] : []),
    ...(c.host ? [['主机链路重载（卸载放置）', c.host, ' B', 'host', 'pJ_bit_host']] : []),
    ...(c.clock != null ? [['时钟（MAC 槽·周期，忙或停顿）' + (e.clock_W_card != null ? `（${num(e.clock_W_card)} W/卡` + (e.clock_gating && e.clock_gating.ungated_share < 1 ? `，门控：未门控 ${num(e.clock_gating.ungated_share)} · 利用率 ${num(e.clock_gating.util != null ? e.clock_gating.util : e.clock_gating.mac_util)}` + (e.clock_gating.datapath_gate ? `（数据通路 mean MAC/向量/SRAM口）` : '') : '') + '）' : ''), c.clock, '', 'clock', 'pJ_clk_mac_cycle']] : []),   // 0.228/0.265
    ...(e.noc_router ? [[`NoC 路由器时钟底（卡·秒；${num(e.noc_router.routers)} 个 · ${num(e.noc_router.link_Bpc)} B/周期 · ${num(e.noc_router.clk_W)} W/卡）`, c.idle_card_s, ' 卡·s', 'noc_clk', 'pJ_noc_router_cycle'],
      [`NoC 路由器泄漏（卡·秒；${num(e.noc_router.leak_W)} W/卡，静态）`, c.idle_card_s, ' 卡·s', 'noc_leak', 'mW_noc_router_leak']] : []),   // 0.307
    ['卡·秒（静态）' + (e.idle_source && e.idle_source !== 'idle_W' ? `（${num(e.idle_W_used)} W = idle/TDP × TDP）` : ''), c.idle_card_s, ' 卡·s', 'idle', 'idle_W']];
  const head = h('tr', {}, h('th', {}, '动作'), h('th', {}, `次数 / ${u}`), h('th', {}, `能耗 J / ${u}`));
  const body = rows.map(([lab, n, sfx, k, key]) => h('tr', {}, h('td', {}, lab), h('td', { class: 'num' }, sci(n) + sfx),
    h('td', { class: 'num' }, (e.provided.includes(key) || k in j) ? sci(j[k] || 0) : h('span', { class: 'muted' }, '未提供'))));
  if (e.J_per_unit !== undefined) body.push(h('tr', {}, h('td', {}, h('b', {}, '合计')), h('td', { class: 'num' }, ''),
    h('td', { class: 'num' }, h('b', {}, sci(e.J_per_unit)), ` · 平均 ${num(e.avg_W_per_card)} W/卡`)));
  if (e.idle_source_note) body.push(h('tr', {}, h('td', { colspan: 3, class: 'small muted' }, '静态功耗来源：' + e.idle_source_note)));   // 0.189
  if (e.static_share != null) body.push(h('tr', {}, h('td', { colspan: 3, class: 'small', style: e.static_warning ? 'color:var(--danger)' : '' },
    e.static_warning || `静态能耗占 ${(e.static_share * 100).toFixed(1)}%`)));
  const pc = e.power_cap;
  if (pc) body.push(h('tr', {}, h('td', { colspan: 3, class: 'small' }, pc.error ? '功耗封顶：' + pc.error
    : `功耗封顶：需 ${num(pc.P_needed_W)} W${pc.scope === 'package' ? `（封装 ${num(pc.pkg_needed_W)} W，含静态底功耗与稳压器损耗）` : ''} / ${pc.cap_src === 'budget.power_W_card' ? '功耗预算' : 'TDP'} ${num(pc.tdp_W)} W → ` + (pc.capped ? `吞吐 ×${num(pc.throughput_factor)}（占空比口径，保守）· J/单位 ${sci(pc.J_per_unit_capped)}；热 / TCO 按下列 dfs 降频工作点（同能耗 DSE）` : '未超上限')
      // 0.227: the clock / voltage the cap implies
      + (pc.dvfs ? '；' + Object.values(pc.dvfs).map((d) => d.error ? d.error
        : `${d.curve === 'dfs' ? '仅降频' : 'V–f（' + d.tag + '）'} f ${num(d.f_ghz)} GHz（×${num(d.s)}）V ×${num(d.v)} → 吞吐 ×${num(d.throughput_factor)}，${d.bound}`).join('；') : ''))));
  if (e.host_note) body.push(h('tr', {}, h('td', { colspan: 3, class: 'small muted' }, e.host_note)));
  if (e.note) body.push(h('tr', {}, h('td', { colspan: 3, class: 'small muted' }, e.note)));   // 0.131
  put($('energy-tbl'), h('thead', {}, head), h('tbody', {}, ...body));
  renderEnergyBreakdown(e);
}
/* 0.299: component breakdown (energy.energy_breakdown): MAC / SRAM / wire / NoC / DRAM / static …, Σ = J per unit */
const EB_COLOR = { mac: '#4e79a7', vec: '#76b7b2', sram: '#59a14f', slc: '#8cd17d', wire: '#edc948', noc: '#f28e2b',
  dram: '#e15759', io: '#b07aa1', clock: '#9c755f', static: '#bab0ac' };
function renderEnergyBreakdown(e) {
  const box = $('energy-breakdown');
  const sci = (x) => (x === 0 ? '0' : x.toExponential(3));
  const b = e && e.breakdown;
  if (!b || !(b.total > 0)) { put(box); return; }
  const keys = Object.keys(b.J).filter((k) => b.J[k] > 0);
  put(box, h('div', { class: 'wbar' }, ...keys.map((k) => h('i', { style: `width:${(b.share[k] * 100).toFixed(2)}%;background:${EB_COLOR[k] || '#999'}`,
    title: `${b.labels[k] || k}：${sci(b.J[k])} J（${(b.share[k] * 100).toFixed(1)}%）` }))),
    h('div', { class: 'legend' }, ...keys.map((k) => h('span', { style: `--c:${EB_COLOR[k] || '#999'}` },
      `${b.labels[k] || k} ${(b.share[k] * 100).toFixed(1)}%`))));
}
function renderPD(r) {
  const pd = r.pd;
  $('pd-box').hidden = !pd;
  if (!pd) return;
  if (pd.error) { put($('pd-tbl')); $('pd-note').textContent = pd.error; $('pdpc-box').hidden = true; return; }
  const c = pd.coloc, P = pd.prefill, D = pd.decode, K = pd.kv;
  const ok = (b) => b ? '' : 'color:var(--danger)';
  const head = h('tr', {}, h('th', { class: 'l' }, '模式'), h('th', { class: 'l' }, '卡'), h('th', {}, 'TTFT ms'), h('th', {}, 'TPOT ms'),
    h('th', {}, '有效 TPOT ms'), h('th', {}, 'goodput tok/s/卡'), h('th', { class: 'l' }, '瓶颈 / 说明'));
  const rows = [
    h('tr', { class: pd.goodput_per_card >= c.goodput_per_card ? 'best' : '' }, h('td', { class: 'l' }, h('b', {}, 'PD 分离')),
      h('td', { class: 'l small', style: 'white-space:normal;min-width:150px' }, `prefill ${P.cards}（${P.replicas} × ${P.layout}，batch ${P.batch}）+ decode ${D.cards}（${D.replicas} × ${D.layout}，batch ${D.batch}）`),
      h('td', { style: ok(pd.ttft_ok) }, num(pd.ttft_ms)), h('td', { style: ok(pd.tpot_ok) }, num(pd.tpot_ms)), h('td', { style: ok(pd.tpot_ok) }, num(pd.tpot_ms)),
      h('td', {}, h('b', {}, num(pd.goodput_per_card))),
      h('td', { class: 'l small', style: 'white-space:normal;min-width:150px' }, `${{ prefill: 'prefill 池', decode: 'decode 池', kv: 'KV 传输', host: '主机→卡加载', host_write: '卡→主机备份' }[pd.bottleneck]}；利用率 P ${pct(pd.util.prefill)} · D ${pct(pd.util.decode)} · KV ${pct(pd.util.kv)}${pd.util.host != null ? ` · 主机读 ${pct(pd.util.host)} · 主机写 ${pct(pd.util.host_write)}` : ''}`)),
    h('tr', { class: c.goodput_per_card > pd.goodput_per_card ? 'best' : '' }, h('td', { class: 'l' }, '合并（同卡数）'),
      h('td', { class: 'l small', style: 'white-space:normal;min-width:150px' }, `${c.cards}（${c.replicas} × ${c.layout}${c.idle_cards ? `，${c.idle_cards} 卡闲置` : ''}）`),
      h('td', { style: ok(c.ttft_ok) }, num(c.ttft_ms)), h('td', {}, num(c.tpot_ms)), h('td', { style: ok(c.tpot_eff_ok) }, num(c.tpot_eff_ms)),
      h('td', {}, h('b', {}, num(c.goodput_per_card))), h('td', { class: 'l small', style: 'white-space:normal;min-width:150px' }, `decode 时间占比 ${pct(c.decode_share)}（prefill 期间 decode 暂停）`)),
  ];
  put($('pd-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
  const bs = pd.best_split;
  $('pd-note').textContent = `KV 每请求 ${num(K.bytes_per_req / 2 ** 20)} MiB，${num(K.GBps_req)} GB/s（${K.source}，min(c_p, c_d) 卡并行），传输 ${num(K.t_ms)} ms，暴露 ${num(K.exposed_ms)} ms${K.layerwise ? '（逐层流式）' : ''}。`
    + (K.fabric ? ` 拓扑「假设」：上行系数 ${num(K.fabric.leaf_factor)}，NIC 被集合通信占用 ${pct(K.fabric.u_coll)}，${num(K.fabric.GBps_raw)} → ${num(K.fabric.GBps_eff)} GB/s/卡`
      + (K.fabric.feedback ? `；回馈：KV 占 decode 池 NIC ${pct(K.fabric.feedback.u_kv)} → decode TPOT ${num(K.fabric.feedback.tpot_ms_before)} → ${num(K.fabric.feedback.tpot_ms_after)} ms`
        + (K.fabric.feedback.ttft_ms_after != null ? `，prefill TTFT ${num(K.fabric.feedback.ttft_ms_before)} → ${num(K.fabric.feedback.ttft_ms_after)} ms` : '') : '') + '。' : '')
    + (bs ? ` 同 ${pd.cards} 卡最佳切分：prefill ${bs.prefill_cards} + decode ${bs.decode_cards} → ${num(bs.goodput_per_card)} tok/s/卡（瓶颈 ${bs.bottleneck}）。` : '')
    + (pd.warnings.length ? ' ⚠ ' + pd.warnings.join('；') : '');
  renderPDQueue(pd.queue, pd.cards, pd.lengths);
  renderPDLayouts(pd.layout_search);
  renderPDCache(pd.prefix_cache);
  if (P.hetero) $('pd-note').textContent = `异构池：prefill ${P.chip} / ${P.mem_id}，decode ${D.chip} / ${D.mem_id}（合并对照用 decode 池的芯片与存储器）。` + $('pd-note').textContent;
}
function renderPDCache(pc) {
  $('pdpc-box').hidden = !pc;
  if (!pc) return;
  const hn = pc.host ? (() => { const x = pc.host, l = x.load || {};   // 0.168/0.169 host L2 tier
    return `；主机 L2 ${num(x.GB)} GB/副本（${x.policy === 'write_through' ? 'write_through 包含式' : 'write_back 互斥式'}，`
      + `${x.K_host} 前缀）：显存命中 ${pct(x.hit_device)} + 主机命中 ${pct(x.hit_host)}；每次主机命中每卡加载 ${num(l.bytes_per_card_MB)} MB `
      + `${num(l.t_load_ms)} ms（逐层重叠后露出 ${num(l.exposed_ms)} ms，TTFT 均值 +${num(l.mean_added_ms)} ms）；`
      + `备份写 ${num(l.write_MB_card_req)} MB/卡/请求（主机链路 ${num(l.host_GBps_card)} GB/s「假设」）`; })() : '';
  if (pc.tree) {   // 0.58 radix tree
    $('pdpc-basis').textContent = `前缀树 ${pc.tree.map((r) => `${r[0]} tok × ${r[1]}（Zipf ${r[2]}）`).join(' → ')}，${pc.policy}；${pc.basis}`
      + hn + (pc.turns ? `；${pc.turns.turns} 轮 / 会话（每轮输出 ${pc.turns.output_tokens} + 用户 ${pc.turns.user_tokens} tok，平均 prompt ${num(pc.turns.mean_turn_prompt)} tok${pc.turns.auto_prompt ? '，已用作 prompt' : ''}）${pc.turns.session_survival != null ? `，会话历史存活 ${pct(pc.turns.session_survival)}` : ''}；${pc.turns.basis}` : '');
    const headT = h('tr', {}, h('th', { class: 'l' }, '缓存'), h('th', {}, '副本'), h('th', {}, '容量 GB', h('br'), '/ 副本'),
      h('th', {}, '容量', h('br'), 'tok / 副本'), h('th', {}, 'token', h('br'), '命中率'), h('th', {}, '各层命中', h('br'), 'P(深度 ≥ k)'), h('th', { class: 'l' }, '说明'));
    const rowsT = [['prefill', 'PD · prefill 池'], ['decode', 'PD · decode 池'], ['coloc', '合并副本']].map(([k, nm]) => {
      const x = pc[k];
      const note = (x.source === 'pd.prefix_cache_GB' ? '给定容量' : '剩余 DRAM（权重 + 活跃 KV 之后）')
        + (k === 'decode' ? `；decode 池也持有的匹配 token 比例 ${pct(x.holds_given_prefill_hit)}（只传其余 KV）` : '');
      return h('tr', {}, h('td', { class: 'l' }, nm), h('td', {}, String(x.replicas)), h('td', {}, num(x.capacity_GB)),
        h('td', {}, num(x.capacity_tokens)), h('td', {}, h('b', {}, pct(x.token_hit))), h('td', {}, x.level_hit.map((v) => pct(v)).join(' / ')),
        h('td', { class: 'l small', style: 'white-space:normal;min-width:180px' }, note));
    });
    put($('pdpc-tbl'), h('thead', {}, headT), h('tbody', {}, ...rowsT));
    return;
  }
  $('pdpc-basis').textContent = `${pc.prefix_count} 个前缀 × ${pc.prefix_len} tok，Zipf α ${pc.zipf}，${pc.policy}；${pc.basis}` + hn;
  const head = h('tr', {}, h('th', { class: 'l' }, '缓存'), h('th', {}, '副本'), h('th', {}, '容量 GB', h('br'), '/ 副本'),
    h('th', {}, '每前缀', h('br'), 'MB'), h('th', {}, '可存前缀', h('br'), '/ 副本'), h('th', {}, '命中率'), h('th', { class: 'l' }, '说明'));
  const src = (x) => x.source === 'pd.prefix_cache_GB' ? '给定容量' : '剩余 DRAM（权重 + 活跃 KV 之后）';
  const rows = [['prefill', 'PD · prefill 池'], ['decode', 'PD · decode 池'], ['coloc', '合并副本']].map(([k, nm]) => {
    const x = pc[k];
    const note = src(x) + (k === 'decode' ? `；prefill 命中时 decode 池也持有该前缀的概率 ${pct(x.holds_given_prefill_hit)}（只传未缓存部分 KV）` : '');
    return h('tr', {}, h('td', { class: 'l' }, nm), h('td', {}, String(x.replicas)), h('td', {}, num(x.capacity_GB)), h('td', {}, num(x.footprint_MB)),
      h('td', {}, String(x.K)), h('td', {}, h('b', {}, pct(x.hit))), h('td', { class: 'l small', style: 'white-space:normal;min-width:180px' }, note));
  });
  put($('pdpc-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
}
function renderPDLayouts(ls) {
  $('pdls-box').hidden = !ls;
  if (!ls) return;
  $('pdls-basis').textContent = `${ls.cards} 卡，${ls.candidates} 种布局${ls.truncated ? '（已截断）' : ''}，${ls.pairs} 对；${ls.basis}`;
  const showB = ls.decode_batch_searched;
  const head = h('tr', {}, h('th', { class: 'l' }, 'prefill 布局 × 卡'), h('th', { class: 'l' }, 'decode 布局 × 卡'),
    h('th', {}, 'prefill', h('br'), 'TTFT ms'), h('th', {}, 'decode', h('br'), 'TPOT ms'),
    ...(showB ? [h('th', {}, 'decode', h('br'), 'batch')] : []), h('th', {}, '流体 goodput', h('br'), 'tok/s/卡'),
    h('th', { class: 'l' }, '瓶颈'), h('th', {}, 'SLO goodput', h('br'), 'tok/s/卡'));
  const bs = ls.best_slo, cur = ls.current_layouts;
  const same = (a, b) => a && b && a.prefill_layout === b.prefill_layout && a.decode_layout === b.decode_layout && a.prefill_cards === b.prefill_cards;
  const rows = [...ls.rows.slice(0, 8)];
  for (const x of [bs, cur]) if (x && !rows.some((r) => same(r, x))) rows.push(x);
  const body = rows.map((r) => h('tr', { class: same(r, bs) ? 'best' : '' },
    h('td', { class: 'l' }, `${r.prefill_layout} × ${r.prefill_cards}`, same(r, cur) ? h('span', { class: 'tag', style: 'margin-left:6px' }, '当前布局') : null),
    h('td', { class: 'l' }, `${r.decode_layout} × ${r.decode_cards}`), h('td', {}, num(r.prefill_ttft_ms)), h('td', {}, num(r.decode_tpot_ms)),
    ...(showB ? [h('td', {}, String(r.decode_batch))] : []), h('td', {}, num(r.goodput_per_card)), h('td', { class: 'l' }, { prefill: 'prefill 池', decode: 'decode 池', kv: 'KV 传输', host: '主机→卡加载', host_write: '卡→主机备份' }[r.bottleneck]),
    h('td', {}, r.slo_goodput_per_card === undefined ? h('span', { class: 'muted' }, '未算') : h('b', {}, num(r.slo_goodput_per_card)))));
  put($('pdls-tbl'), h('thead', {}, head), h('tbody', {}, ...body));
  $('pdls-note').textContent = bs ? `SLO 下最佳：prefill ${bs.prefill_layout} × ${bs.prefill_cards} + decode ${bs.decode_layout} × ${bs.decode_cards} → ${num(bs.slo_goodput_per_card)} tok/s/卡（流体 ${num(bs.goodput_per_card)}）。流体排名与 SLO 排名可以不同：流体只看容量，SLO 还看 TTFT / TPOT 尾部。` : '';
}
function renderPDQueue(q, cards, L) {
  if (!q || q.error || !q.modes) { put($('pdq-tbl')); $('pdq-basis').textContent = ''; $('pdq-note').textContent = q && q.error ? q.error : ''; return; }
  $('pdq-basis').textContent = `到达率 ${num(q.lambda_rps)} req/s${q.load ? `（PD 容量的 ${pct(q.load)}）` : ''}；${q.basis}`;
  const sci = (x) => (x === 0 ? '0' : x.toExponential(3));
  const names = { pd: 'PD 分离', coloc_prefill_first: '合并 · prefill 优先', coloc_chunked: `合并 · 分块 prefill（${(q.chunk_profile || {}).profile || 'fixed'} · ${q.chunk_tokens} tok${(q.chunk_profile || {}).budget ? ' · 预算 ' + q.chunk_profile.budget : ''}）` };
  const ok = (b) => b === false ? 'color:var(--danger)' : '';
  const E = q.energy || {};
  const hasJ = Object.values(E).some((e) => e.J_per_token !== undefined);
  const head = h('tr', {}, h('th', { class: 'l' }, '模式'), h('th', {}, 'TTFT ms', h('br'), 'p50/p90/p99'), h('th', {}, 'TPOT ms', h('br'), '均值/p90/p99'),
    h('th', {}, '最长停顿', h('br'), 'ms'), h('th', {}, 'SLO 到达率', h('br'), 'req/s'), h('th', {}, 'SLO goodput', h('br'), 'tok/s/卡'),
    h('th', {}, hasJ ? 'J /' : 'DRAM B /', h('br'), '输出 token'), h('th', { class: 'l' }, '说明'));
  const best = Math.max(...Object.values(q.modes).map((x) => x.slo_goodput_per_card || 0));
  const rows = Object.entries(q.modes).map(([k, x]) => {
    const e = E[k] || {};
    const en = hasJ ? (e.J_per_token !== undefined ? `${sci(e.J_per_token)}${e.tok_per_J ? ` (${num(e.tok_per_J)} tok/J${e.static_share ? `，静态 ${pct(e.static_share)}` : ''})` : ''}` : '—') : (e.counts_per_token ? sci(e.counts_per_token.dram) : '—');
    let note = '';
    if (!x.stable) note = '不稳定：' + (x.why || '');
    else if (k === 'pd') note = `prefill batch 上限 ${x.prefill.batch_cap}，排队均值 ${num(x.prefill.wait_ms.mean)} ms；decode 运行 batch ≈ ${num(x.decode.occupancy)}（p90 ${x.decode.running_p90}）/ ${x.decode.slots} 槽；KV 链路被集合通信占用 ${pct(x.kv.u_coll)}`;
    else if (k === 'coloc_prefill_first') note = `decode 时间占比 ${pct(x.decode.share)}，运行 batch ≈ ${num(x.decode.occupancy)}；新请求 prefill 时整批 decode 停顿`;
    else if (x.prefill && x.prefill.nonfused) note = `SGLang 不混合：每请求 ${num(x.prefill.chunks)} 个 prefill-only 块连续执行，期间整批 decode 暂停；decode 时间占比 ${pct(x.decode.share)}，运行 batch ≈ ${num(x.decode.occupancy)}`;
    else note = `每请求 ${Number.isInteger(x.prefill.chunks) ? x.prefill.chunks : num(x.prefill.chunks)} 块，融合迭代 ${num(x.prefill.iter_ms)} ms（无分块 ${num(x.decode.iter_ms_no_chunk)} ms），prefill 占用 ${pct(x.prefill.rho)}`;
    if (x.stable && x.kv_cap) {
      const c = x.kv_cap;
      const pre = c.policy === 'recompute' ? `，抢占 ${num(c.preempt_per_req)} 次/请求（重算 ${num(c.recompute_ms)} ms）`
        : c.policy === 'swap' ? `，抢占 ${num(c.preempt_per_req)} 次/请求（换出 + 换入 ${num(2 * c.swap_ms)} ms，${num(c.swap_GBps_card)} GB/s/卡${c.swap_source === 'pd.swap_GBps' ? '' : '「假设」'}）` : '';
      const rs = (c.restore_share || 0) > 0 ? `，恢复停顿占副本 ${pct(c.restore_share)} → 槽位占用 ×${num(c.slot_slowdown)}「假设」` : '';
      const hold = c.slot_hold_prefill_ms ? `，prefill 期间占槽 ${num(c.slot_hold_prefill_ms)} ms` : '';
      note += `；KV ${c.policy}：${c.capacity_tokens} tok / 副本 → ${c.slots_kv} 槽` + (c.binds ? `（生效，准入等待均值 ${num(c.slot_wait_mean_ms)} ms（P ${pct(c.p_wait || 0)}，M/G/c 槽位队列${hold}），`
        + (c.in_ttft ? '先准入后 prefill（vLLM）：已计入 TTFT 与 SLO goodput' : 'prefill 后准入：单列、不计入 TTFT / TPOT / SLO goodput') + pre + rs + '）' : '（不生效）');
    }
    if (e.static_note) note += '；' + e.static_note;
    const t = x.ttft_ms;
    return h('tr', { class: x.slo_goodput_per_card > 0 && x.slo_goodput_per_card >= best ? 'best' : '' }, h('td', { class: 'l' }, k === 'pd' ? h('b', {}, names[k]) : names[k]),
      h('td', { style: ok(x.ttft_p90_ok) }, x.stable ? `${num(t.p50)}/${num(t.p90)}/${num(t.p99)}` : '—'),
      h('td', { style: ok(x.tpot_p90_ok) }, x.stable ? `${num(x.tpot_mean_ms)}/${num(x.tpot_p90_ms)}/${num(x.tpot_p99_ms)}` : '—'),
      h('td', {}, x.stable ? num(x.itl_max_ms) : '—'), h('td', {}, num(x.slo_rate_rps)), h('td', {}, h('b', {}, num(x.slo_goodput_per_card))),
      h('td', {}, en), h('td', { class: 'l small', style: 'white-space:normal;min-width:180px' }, note));
  });
  const sm = (q.sim && q.sim.modes) || {};
  const ep = (e) => { if (e === undefined || e === null || !isFinite(e)) return ''; const r = Math.round(e * 100) || 0; return ` (${r > 0 ? '+' : ''}${r}%)`; };
  for (const [k, x] of Object.entries(sm)) {
    const t = x.ttft_ms, tp = x.tpot_ms, e = x.err || {};
    rows.push(h('tr', { class: 'muted' }, h('td', { class: 'l' }, `DES · ${names[k]}`),
      h('td', {}, `${num(t.p50)}/${num(t.p90)}/${num(t.p99)}`), h('td', {}, `${num(tp.mean)}/${num(tp.p90)}/${num(tp.p99)}`),
      h('td', {}, num(x.itl_max_ms.p99)), h('td', {}, '—'), h('td', {}, '—'), h('td', {}, '—'),
      h('td', { class: 'l small', style: 'white-space:normal;min-width:180px' },
        `闭式相对 DES：TTFT p90${ep(e.ttft_p90)}，TPOT p90${ep(e.tpot_p90)}，最长停顿${ep(e.itl_max)}` + (x.prefix_hit != null ? `；DES 前缀命中 ${pct(x.prefix_hit)}` : ''))));
  }
  put($('pdq-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
  const b = q.pd_slo_best_split;
  $('pdq-note').textContent = '「SLO 到达率」= p90 TTFT 与 p90 TPOT 都满足 SLO（未设 SLO 时即稳定上限）的最大泊松到达率；SLO goodput = 该到达率 × 输出长度 / 卡数（DistServe 口径）。'
    + (b ? ` 同 ${cards} 卡 PD 在 SLO 下的最佳切分：prefill ${b.prefill_cards} + decode ${b.decode_cards} → ${num(b.slo_goodput_per_card)} tok/s/卡。` : '')
    + (L && !L.plain ? ` 长度「假设」（${{ fixed: '固定', cv: '对数正态 8 档', mix: '离散分布' }[L.source]}）：prompt 均值 ${num(L.mean_prompt)}（CV ${num(L.prompt_cv_eff)}），输出均值 ${num(L.mean_out)}（CV ${num(L.out_cv_eff)}），decode 上下文按长度偏置取 ${L.decode_ctx}${L.prefix_hit ? `；前缀命中 ${pct(L.prefix_hit)}${L.prefix_hit_source === 'capacity' ? '（容量模型，PD prefill 池）' : ''}${L.prefix_on_decode ? '（KV 只传未缓存部分）' : '（KV 全量交接）'}` : ''}。` : '')
    + ' 稳定上限：' + Object.entries(q.modes).map(([k, x]) => `${names[k]} ${num(x.stable_rate_rps)}`).join('，') + ' req/s。'
    + (q.sim ? ' DES 行「假设」：请求级离散事件仿真（FCFS、泊松、同一套逐步代价，n = ' + q.sim.n_req + '），括号内为（闭式 − DES）/ DES，> 0 = 闭式偏保守。' : '')
    + ' TTFT 分位数：服务时间混合时等待与自身时延按独立和计算（0.54），单一服务时间时逐项相加（精确）；KV 容量排队 / recompute / swap 抢占只在「KV 策略」非 off 且容量受限时计入（0.55 / 0.56；默认先准入后 prefill = vLLM，等待计入 TTFT 与 SLO goodput；抢占者的停顿按混合计入 TPOT 尾部与最长停顿）；未建模：调度器开销（前缀缓存容量与 LRU 淘汰只在设了「前缀长度」时按 Che 近似计入，见上表）。';
}
function budgetMark(x) {
  if (x.budget_ok === false) return h('span', { class: 'tag danger', title: '超出预算：' + (x.budget_violations || []).join(', ') }, '超预算');
  if (x.budget_ok === null) return h('span', { class: 'tag', title: '预算无法判定（缺输入或只有下界）' }, '预算?');
  return null;
}
// 0.96: 敏感度 panel — the result under the 「假设」 constants that drive design conclusions (MODEL §41)
const SENS_ZH = { exec_overlap: '重叠上下界（stage / serial）', pipe: '硬件推导重叠（pipe，现实估计）', mem_eff: 'DRAM 效率', vector_lanes: '向量 lane 数' };
// 0.208: balance limit / saturation labels, shared by the KPI and the what-if table
const LIMIT_ZH = { kv_capacity: '内存容量 capacity', tpot_slo: 'TPOT SLO', ttft_slo: 'TTFT SLO' };
const ASYM_ZH = { kv: 'KV（随 ctx 增长）', state: '循环状态（每序列固定）', 'kv+state': 'KV + 状态（混合）', weights: '权重（MoE 专家）', act: '激活' };
// 0.208: machine-balance what-if (one lever each), from the same /api/sensitivity response — no extra request
// 0.227: does the user's power cap bind at this lever's operating point — dfs (clock only, headline) / V–f curve (二手)
function capCell(pc, base) {
  if (!pc) return '';
  if (pc.error) return h('div', { class: 'small' }, '封顶：' + pc.error);
  const g = (v) => v == null ? '—' : num(v) + '×';
  return h('div', { class: 'small cap-cell' + (pc.binds ? ' warn' : ''), style: pc.binds ? 'color:var(--danger)' : '' },
    !pc.feasible ? `封顶 ${num(pc.cap_W)} W：静态功耗已超`
      : pc.binds ? `封顶 ${num(pc.cap_W)} W 生效：吞吐 dfs ×${num(pc.tf_dfs)} · V–f ×${num(pc.tf_vf)}` + (base ? '' : `；对基线 dfs ${g(pc.gain_dfs)} · V–f ${g(pc.gain_vf)}`)
      : `封顶 ${num(pc.cap_W)} W 未生效` + (base ? '' : `；对基线 dfs ${g(pc.gain_dfs)}`));
}
function renderBalanceWhatif(w) {
  let box = $('bal-whatif');
  if (!box) { box = h('div', { id: 'bal-whatif' }); $('sens-tbl').after(box); }
  if (!w) { put(box); return; }
  const cell = (x) => x.reachable ? `${x.critical_batch} ✓` : (x.critical_batch ? `${x.critical_batch} ✗` : '∞');
  const tr = (lab, x, base) => h('tr', { class: x.works ? 'ok' : '' }, h('td', { class: 'l' }, lab),
    h('td', {}, num(x.chip_flop_per_byte)), h('td', {}, cell(x)), h('td', {}, `${x.batch_limit}${x.limited_by ? '（' + (LIMIT_ZH[x.limited_by] || x.limited_by) + '）' : ''}`),
    h('td', {}, num(x.ai_asymptote)), h('td', {}, num(x.tpot_ms) + ' ms'),
    // 0.211: lever cost — Δ die area (SRAM incl. state buffer + DRAM PHY) and dynamic J/token at the lever's critical batch
    h('td', { class: x.over_reticle ? 'warn' : '' }, base ? (x.area_mm2 != null ? num(x.area_mm2) + ' mm²' : '—')
      : (x.d_area_mm2 != null ? (x.d_area_mm2 >= 0 ? '+' : '') + num(x.d_area_mm2) + ' mm²' + (x.over_reticle ? ' ⚠ 超光罩' : '') : '—'),
      // 0.212: HBM shoreline (stacks × 11 mm vs the square die's two long sides / four sides)
      x.dies > 1 ? h('div', { class: 'small' }, `每晶粒 per die × ${x.dies}；D2D PHY ${num(x.d2d_phy_mm2 || 0)} mm²/晶粒`
        + (x.d2d_J_per_tok != null ? ` · D2D ${num(x.d2d_J_per_tok * 1e3)} mJ/tok` : '') + (x.coll_lat_ms ? ` · 集合延迟 ${num(x.coll_lat_ms)} ms/步` : '')) : '',   // 0.214
      x.shoreline ? h('div', { class: 'small' + (x.shoreline.status !== 'ok' ? ' warn' : ''), title: x.shoreline.warning || '' },
        `岸线 ${x.shoreline.stacks} 堆栈 ${num(x.shoreline.need_mm)} / ${num(x.shoreline.edge_typical_mm)} mm（两边）`
        + (x.shoreline.status === 'tight' ? ' ⚠ 需第三边起' : x.shoreline.status === 'over' ? ` ⚠ 超出可用 ${x.shoreline.sides_max} 边 · 需多晶粒` : '')) : ''),
    h('td', {}, x.J_per_tok == null ? '—' : `${num(x.J_per_tok * 1e3)} mJ @B${x.cost_batch}${x.cost_basis ? '（' + ({critical_batch: '临界', batch_limit: '上限', configured: '配置'}[x.cost_basis] || x.cost_basis) + '）' : ''}`
      + (x.base_J_per_tok_at_cost_batch != null ? `（基线 ${num(x.base_J_per_tok_at_cost_batch * 1e3)}${x.base_cost_batch != null && x.base_cost_batch !== x.cost_batch ? ' @B' + x.base_cost_batch : ''}）` : '')),
    h('td', {}, (x.W_card != null ? num(x.W_card) + ' W' + (x.cost_batch != null ? ` @B${x.cost_batch}` : '') : '—')
      + (x.d_leak_W ? `（泄漏 ${x.d_leak_W > 0 ? '+' : ''}${num(x.d_leak_W)} W）` : (base && x.leak_W ? `（泄漏 ${num(x.leak_W)} W）` : ''))
      + (x.d_hbm_W ? `（HBM ${x.d_hbm_W > 0 ? '+' : ''}${num(x.d_hbm_W)} W）` : (base && x.hbm_W ? `（HBM ${num(x.hbm_W)} W）` : '')),
      capCell(x.power_cap, base)),
    h('td', { class: 'l small' }, base ? '当前' : (x.error ? x.error : (x.works ? '有效 · works' : '无效 · no effect')),
      // 0.223: spec rollback lever — both modes at batch 1 / 32
      x.spec_rollback_compare ? h('div', { class: 'small', id: 'spec-roll-cmp' }, x.spec_rollback_compare.map((c) => c.error
        ? `B${c.batch} ${c.mode}: ${c.error}`
        : `B${c.batch} ${c.mode}: ${num(c.tpot_ms)} ms · ${num(c.tok_s_card)} tok/s/卡 · ${num(c.dram_need_GiB)} GiB${c.fits ? '' : ' ⚠ 放不下'}`).join('；')) : '',
      // 0.225: drafting shape lever — chain vs tree (both acceptance bounds) per batch + crossover
      x.spec_tree_compare ? treeCmp(x.spec_tree_compare) : ''));
  put(box, h('h4', {}, '机器平衡 what-if · balance levers（每次只改一个变量 · one variable each）'),
    h('table', { class: 'tbl', id: 'bal-whatif-tbl' },
      h('thead', {}, h('tr', {}, ...['杠杆 lever', '芯片 FLOP/B', '临界 batch critical batch', '上限 batch limit', '饱和强度 asymptote', 'TPOT', 'Δ面积 area', 'J/token @计价 batch（临界 / 上限 / 配置）', '功耗 W/卡（含 SRAM 泄漏 + DRAM 后台/刷新）', '判定'].map((t, i) => h('th', i ? {} : { class: 'l' }, t)))),
      h('tbody', {}, tr('当前 base', w.base, true), ...w.rows.map((x) => x.error ? h('tr', {}, h('td', { class: 'l' }, x.label), h('td', { colspan: 9, class: 'l small' }, x.error)) : tr(x.label, x, false)))),
    w.cost_basis ? h('div', { class: 'small' }, w.cost_basis.note) : '',
    h('div', { class: 'small' }, w.works.length ? `有效杠杆 · levers that work：${w.works.join('、')}（阈值 ${pct(w.gain)}）` : '没有单一杠杆有效 · no single lever works'),
    w.power_cap_W ? h('div', { class: 'small', id: 'whatif-cap' }, `功耗封顶 ${num(w.power_cap_W)} W/卡下仍有效 · works under the cap（dfs 主值）：${w.works_capped.length ? w.works_capped.join('、') : '无'}；封顶生效：${w.binds.length ? w.binds.join('、') : '无'}。${w.cap_basis}`) : '');
}
function treeCmp(t) {
  // 0.226: headline = the scenario's acceptance model (default chain); the band [chain, indep] and rank alongside
  const one = (v) => !v ? '—' : v.error ? v.error : `${num(v.tpot_ms)} ms（τ ${num(v.tau)}）${v.fits ? '' : ' ⚠ 放不下'}`;
  const fl = (a) => !a ? '—' : a.length ? a.map(([p, q]) => `B${p}→B${q}`).join('、') : '无翻转';
  const hd = t.headline || 'chain';
  return h('div', { class: 'small', id: 'spec-tree-cmp' },
    `链 vs 树（k ${t.k}，topk ${t.topk}，N ${t.draft_tokens}；主值 ${hd}）：`,
    ...t.rows.map((x) => h('div', {}, `B${x.batch} 链 ${one(x.chain)} · 树（${hd}）${one(x['tree_' + hd])} · 区间 [chain ${one(x.tree_chain)}, indep ${one(x.tree_indep)}] · rank ${one(x.tree_rank)}`)),
    h('div', {}, `胜负翻转 · crossover（主值 ${hd}）：${fl(t.crossover)}；chain ${fl(t.crossover_chain)}；rank ${fl(t.crossover_rank)}；indep ${fl(t.crossover_indep)}。对照 EAGLE-1 已发表链/树配对：chain ${pct(t.check.chain[0])}…${pct(t.check.chain[1])}，rank ${pct(t.check.rank[0])}…${pct(t.check.rank[1])}，indep ${pct(t.check.indep[0])}…${pct(t.check.indep[1])}；已发表树增益 ${pct(t.check.gain_published[0])}…${pct(t.check.gain_published[1])}（不拟合）`));
}
function renderSensitivity(r) {
  const s = r.sensitivity;
  $('sens-box').hidden = false;
  if (!s) { put($('sens-tbl')); renderBalanceWhatif(null); return; }
  const m = model(), u = isFull(m) ? unitZh(m) : 'tok';
  const head = h('tr', {}, h('th', { class: 'l' }, '假设变化'), h('th', {}, `${u}/s`), h('th', {}, '相对当前'), h('th', {}, '瓶颈'), h('th', { class: 'l' }, '判定'));
  const rows = s.rows.map((x) => x.error ? h('tr', {}, h('td', { class: 'l' }, x.label), h('td', { colspan: 4, class: 'l small' }, x.error))
    : h('tr', { class: x.hinge ? 'warn' : '' }, h('td', { class: 'l' }, x.label), h('td', {}, num(x.tok_s)),
      h('td', { style: x.hinge ? 'color:var(--danger);font-weight:700' : '' }, num(x.ratio) + '×'),
      h('td', {}, boundTag(x.bound), x.bound_flip ? h('span', { class: 'small' }, ' ⇄') : ''),
      h('td', { class: 'l small' }, x.hinge ? (x.bound_flip ? '瓶颈翻转' : `变化 > ${pct(s.threshold)}`) : '稳健')));
  put($('sens-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
  renderBalanceWhatif(s.balance_whatif);
  $('sens-note').textContent = s.hinges.length
    ? `⚠ 本结果取决于：${s.hinges.map((k) => SENS_ZH[k] || k).join('、')}——比较设计点时请在这些假设下复核（当前 ${num(s.base_tok_s)} ${u}/s，瓶颈 ${s.base_bound}）`
    : `本结果对重叠方式、DRAM 效率、向量 lane 的变化不敏感（阈值 ${pct(s.threshold)}）`;
  if (s.scope && s.scope !== '本场景') $('sens-note').textContent += `；范围：${s.scope}`;
  if (s.base_label) $('sens-note').textContent += `；当前重叠：${s.base_label}`;   // 0.99: stage = 上界, pipe = 现实, serial = 下界
}
// 0.97: sweep / Pareto sensitivity summaries
function renderSweepSens(s, xl, u) {
  $('sw-sens-box').hidden = !s;
  if (!s) return;
  const head = h('tr', {}, h('th', { class: 'l' }, '假设变化'), h('th', { class: 'l' }, '最佳取值（1% 内并列）'),
    h('th', { class: 'l' }, `拐点（达最佳 ${pct(1 - s.knee_tol)}）`), h('th', {}, '排序翻转对数'), h('th', { class: 'l' }, '瓶颈翻转点'), h('th', { class: 'l' }, '判定'));
  const base = h('tr', {}, h('td', { class: 'l' }, '当前假设'), h('td', { class: 'l' }, s.best_values.join(', ') || '—'),
    h('td', { class: 'l' }, s.knee_value ?? '—'), h('td', {}, '—'), h('td', { class: 'l' }, '—'), h('td', { class: 'l small' }, '基准'));
  const rows = s.cases.map((c) => {
    const bad = c.best_changed || c.flips || c.knee_changed;
    const why = [c.best_changed && '最佳取值改变', c.knee_changed && '拐点移动', c.flips && `${c.flips} 对排序翻转`].filter(Boolean).join('；');
    return h('tr', { class: bad ? 'warn' : '' }, h('td', { class: 'l' }, c.label),
      h('td', { class: 'l', style: c.best_changed ? 'color:var(--danger);font-weight:700' : '' }, c.best_values.join(', ') || '—'),
      h('td', { class: 'l', style: c.knee_changed ? 'color:var(--danger);font-weight:700' : '' }, c.knee_value ?? '—'),
      h('td', {}, c.flips), h('td', { class: 'l small' }, c.rows.filter((x) => x.bound_flip).map((x) => `${x.value}→${x.bound}`).join(', ') || '—'),
      h('td', { class: 'l small' }, bad ? '⚠ ' + why : '稳健'));
  });
  put($('sw-sens-tbl'), h('thead', {}, head), h('tbody', {}, base, ...rows));
  $('sw-sens-note').textContent = s.hinges.length
    ? `⚠ 「${xl}」扫描的结论取决于：${s.hinges.map((k) => SENS_ZH[k] || k).join('、')}（最佳取值 / 拐点 / 排序在该假设下改变）`
    : `「${xl}」扫描的最佳取值、拐点与排序在各假设下不变`;
}
function renderParetoSens(s) {
  $('sw-sens-box').hidden = !s;
  if (!s) return;
  const head = h('tr', {}, h('th', { class: 'l' }, '假设变化'), h('th', { class: 'l' }, '前沿 batch'), h('th', { class: 'l' }, '离开前沿'), h('th', { class: 'l' }, '新进前沿'));
  put($('sw-sens-tbl'), h('thead', {}, head), h('tbody', {}, ...s.cases.map((c) => c.error
    ? h('tr', {}, h('td', { class: 'l' }, c.label), h('td', { colspan: 3, class: 'l small' }, c.error))
    : h('tr', { class: c.off_front.length || c.new_on_front.length ? 'warn' : '' }, h('td', { class: 'l' }, c.label),
      h('td', { class: 'l small' }, c.front_batches.join(', ')), h('td', { class: 'l', style: c.off_front.length ? 'color:var(--danger)' : '' }, c.off_front.join(', ') || '—'),
      h('td', { class: 'l' }, c.new_on_front.join(', ') || '—')))));
  $('sw-sens-note').textContent = s.hinges.length
    ? `⚠ Pareto 前沿取决于：${s.hinges.map((k) => SENS_ZH[k] || k).join('、')}`
    : 'Pareto 前沿上的点在各假设下不变';
}
// 0.312: shoreline buildability in the chip panel — per die edge: memory units / D2D / host + scale-up I/O vs length
function renderShore(x) {
  const el = $('chip-shore');
  if (!el) return;
  el.textContent = '';
  if (!x || !x.edges) { if (x && x.reasons && x.reasons.length) el.append(h('div', { class: 'small' }, '岸线：' + x.reasons.join('；'))); return; }
  const st = { ok: '✓ 可建', tight: '✓ 可建（外存占第三边起）', over: '✗ 不可建' }[x.status] || x.status;
  const io = x.io || {}, m = x.mem || {}, d = x.d2d;
  const head = `岸线 ${st} · 晶粒 ${num(x.die_mm2)} mm²${x.die_src === 'budget' ? '（预算面积）' : ''} · 外存 ${m.units != null ? m.units + ' 单元 ' + num(m.need_mm) + ' mm / 可用 ' + m.sides_max + ' 边' : '未判定'}`
    + (d ? ` · D2D ${d.edges} 边${d.need_mm != null ? ' ' + num(d.need_mm) + ' mm' : ''}` : '')
    + (io.mode === 'none' ? ' · I/O 不计（0.310）' : ` · I/O ${io.mode === 'edge' ? '整边（0.311）' : '按通道'} 主机 ${io.host_lanes} + scale-up ${io.scaleup_lanes} 通道 ${num(io.need_mm)} mm`);
  el.append(h('div', { class: x.feasible === false ? 'warn' : '', id: 'chip-shore-head' }, head));
  const rows = x.edges.map((e) => h('tr', { class: e.free_mm < -1e-6 ? 'warn' : '' },
    h('td', { class: 'l' }, e.edge), h('td', {}, num(e.len_mm)), h('td', {}, e.mem_units ? `${e.mem_units} · ${num(e.mem_mm)}` : '—'),
    h('td', {}, e.d2d_mm ? num(e.d2d_mm) : '—'), h('td', {}, e.io_mm ? num(e.io_mm) : '—'), h('td', {}, num(e.free_mm)), h('td', { class: 'l' }, e.role)));
  el.append(h('table', { class: 'small', id: 'chip-shore-table' }, h('tr', {}, ...['边', '长 mm', '外存 单元·mm', 'D2D mm', 'I/O mm', '余 mm', '用途'].map((t) => h('th', {}, t))), ...rows));
  if (x.reasons && x.reasons.length) el.append(h('div', { class: 'warn' }, x.reasons.join('；')));
}

// 0.313: thermal / power buildability in the chip panel (package W, per-die heat flux vs the cooling preset)
const COOL_ZH = { air_oam: '风冷 OAM', air_hgx: '风冷 HGX', liquid: '液冷' };   // 0.316

// 0.318: TCO sensitivity bars — each input at the two ends of its sourced range (one at a time); left = cheaper,
// right = dearer, scaled to the largest |Δ|; the tag of each end is shown on hover
const SENS_FMT = { capital_rate: (v) => (v * 100).toFixed(2) + '%', host: (v) => (v === 0 ? '0' : v === 1 ? '服务器' : v.toFixed(2)),
  pkg_scale: (v) => '×' + v.toFixed(3) };
function sensBars(s, id) {
  if (!s || !(s.bars || []).length) return null;
  const m = Math.max(...s.bars.map((b) => Math.max(Math.abs(b.d_lo), Math.abs(b.d_hi))), 1e-9);
  const pc = (v) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(1)}%`;
  const fv = (k, v) => (SENS_FMT[k] ? SENS_FMT[k](v) : num(v));
  const seg = (d, col) => {
    const w = (Math.abs(d) / m) * 50;
    return h('div', { style: `position:absolute;top:2px;height:10px;background:${col};${d < 0 ? `right:50%;width:${w}%` : `left:50%;width:${w}%`}` });
  };
  return h('div', { id, class: 'sens-bars' },
    h('div', { class: 'small muted' }, `TCO 敏感性（$/M ${s.unit} 基值 $${num(s.usd_per_Munit)}；一次只动一个输入，区间两端「标签」见悬停；按影响排序）`),
    s.bars.map((b) => h('div', { class: 'sens-row', style: 'display:flex;align-items:center;gap:6px', title: `${b.src}` },
      h('span', { style: 'width:7em;text-align:right' }, b.label),
      h('div', { style: 'position:relative;width:240px;height:14px;background:#f2f2f2' },
        h('div', { style: 'position:absolute;left:50%;top:0;bottom:0;border-left:1px solid #888' }),
        seg(b.d_lo, '#4a90d9'), seg(b.d_hi, '#d9734a')),
      h('span', { class: 'small' }, `${fv(b.input, b.lo)}「${b.tag_lo}」${pc(b.d_lo)} · ${fv(b.input, b.hi)}「${b.tag_hi}」${pc(b.d_hi)}`))),
    s.corners ? h('div', { class: 'small', id: `${id}-corners` }, `联合角点（0.319，所有适用输入同时取不利 / 有利端）：不利 $${num(s.corners.adverse.usd)}（${pc(s.corners.adverse.d)}）· 有利 $${num(s.corners.favourable.usd)}（${pc(s.corners.favourable.d)}）`) : null,
    (s.skipped || []).length ? h('div', { class: 'small muted' }, '未变动：' + s.skipped.join('；')) : null);
}

function renderTco(t) {          // 0.317
  const el = $('chip-tco');
  if (!el) return;
  el.textContent = '';
  if (!t) return;
  if (t.usd_per_Munit == null) { el.append(h('div', { class: 'small muted' }, 'TCO：缺 ' + (t.missing || []).join('；'))); return; }
  const sh = t.share || {};
  const pc = (v) => `${((v || 0) * 100).toFixed(0)}%`;
  el.append(h('div', {}, `TCO：$${t.usd_per_Munit.toPrecision(3)} / M ${t.unit}${t.buildable === false ? '（不可建，仅供参考）' : ''} · ${num(t.units_per_s_per_W)} ${t.unit}/s/W（封装）`
    + ` · 资本 $${num(t.capex_usd)}（封装 $${num(t.pkg_usd)} + 内存 $${num(t.mem_usd)}，${num(t.mem_GB)} GB × $${num(t.mem_usd_per_GB)}「${t.mem_price_src}」）`
    + ` · 封装功耗 ${num(t.pkg_W)} W × PUE → ${num(t.kWh_per_yr)} kWh/年 · 占比 封装 ${pc(sh.package)} / 内存 ${pc(sh.memory)} / 系统 ${pc(sh.system)} / 电 ${pc(sh.energy)}`),
    h('div', { class: 'small muted' }, (t.notes || []).join('；')));
  const sb = sensBars(t.sens, 'chip-tco-sens');   // 0.318
  if (sb) el.append(sb);
}

function renderThermal(x) {
  const el = $('chip-thermal');
  if (!el) return;
  el.textContent = '';
  if (!x) return;
  if (x.pkg_W == null) { el.append(h('div', { class: 'small muted' }, '热 / 功耗：' + (x.reasons || []).join('；'))); return; }
  const st = { ok: '✓ 可建', over: '✗ 不可建', unchecked: '（未选冷却，只报告）', unknown: '?' }[x.status] || x.status;
  const lim = x.limits ? Object.entries(x.limits).map(([k, v]) => `${{ air_oam: '风冷OAM', air_hgx: '风冷HGX', liquid: '液冷' }[k] || k} ${v.pkg_ok && v.flux_ok !== false ? '✓' : '✗'}`).join(' · ') : '';
  el.append(h('div', { class: x.feasible === false ? 'warn' : '', id: 'chip-thermal-head' },
    `热 / 功耗 ${st} · 封装 ${num(x.pkg_W)} W（模块输入侧：能耗 ${x.card_W != null ? num(x.card_W) : '—'} W`
    + (x.static_add_W ? ` + 静态底功耗 ${num(x.static_add_W)} W` : '') + (x.vr_loss_W ? ` + 稳压器损耗 ${num(x.vr_loss_W)} W` : '')   // 0.315
    + `；DRAM 器件 ${num(x.dram_dev_W)} W）· 每晶粒 ${num(x.die_W)} W · 热流 ${x.flux_W_mm2 != null ? x.flux_W_mm2.toFixed(2) : '—'} W/mm²（封装功耗 ÷ 晶粒面积，出货件同口径）`
    + (x.die_flux_W_mm2 != null ? ` · 晶粒热流 ${x.die_flux_W_mm2.toFixed(2)}（扣 DRAM 器件与稳压器损耗）` : '')
    + (x.hot_ok === false ? ` · 余量不足（85 °C 泄漏上界 ${num(x.pkg_W_hot)} W）` : '')
    + ((() => { const cr = x.card_flux_ratio != null ? x.card_flux_ratio : x.flux_ratio;  // 0.351: card axis for design ×上限
               if (cr == null) return '';
               let s = ` · 卡级 ${cr.toFixed(2)}× 上限`;
               if (x.die_flux_ratio != null && x.card_flux_ratio != null && Math.abs(x.die_flux_ratio - x.card_flux_ratio) > 1e-6)
                 s += `（晶粒 ${x.die_flux_ratio.toFixed(2)}×；可行性取 min）`;
               return s; })())
    + (x.pd && x.pd.A_per_mm2 != null ? ` · 电流 ${x.pd.A_per_mm2.toFixed(2)} A/mm² @ ${x.pd.vdd_V} V「假设」（供电只报告）` : '') + (lim ? ` · ${lim}` : '')));
  if (x.reasons && x.reasons.length) el.append(h('div', { class: 'warn' }, x.reasons.join('；')));
  if (x.notes && x.notes.length) el.append(h('div', { class: 'small muted' }, x.notes.join('；')));   // 0.314
}

function renderBudget(r) {
  const b = r.budget;
  $('budget-box').hidden = !b;
  if (!b) return;
  const mark = (ok) => ok === true ? h('span', { style: 'color:var(--ok)' }, '✓ 未超') : ok === false ? h('span', { style: 'color:var(--danger);font-weight:700' }, '✗ 超出') : h('span', { class: 'muted' }, '? 无法判定');
  const head = h('tr', {}, h('th', { class: 'l' }, '项目'), h('th', {}, '用量'), h('th', {}, '限额'), h('th', {}, '余量'), h('th', { class: 'l' }, '判定'), h('th', { class: 'l' }, '说明'));
  const rows = b.items.map((i) => h('tr', {}, h('td', { class: 'l' }, i.label), h('td', {}, i.value === null ? '—' : num(i.value) + ' ' + i.unit),
    h('td', {}, num(i.limit) + ' ' + i.unit), h('td', {}, i.headroom === null ? '—' : pct(i.headroom)), h('td', { class: 'l' }, mark(i.ok)),
    h('td', { class: 'l small' }, i.note || '')));
  if (b.shoreline) rows.push(h('tr', { class: b.shoreline.status !== 'ok' ? 'warn' : '' }, h('td', { class: 'l' }, 'HBM 岸线 shoreline'),
    h('td', {}, num(b.shoreline.need_mm) + ' mm'), h('td', {}, num(b.shoreline.edge_typical_mm) + ' mm'), h('td', {}, '—'),
    h('td', { class: 'l' }, b.shoreline.status === 'ok' ? '✓' : '⚠'), h('td', { class: 'l small' }, b.shoreline.warning || `${b.shoreline.stacks} 堆栈 × ${num(b.shoreline.stack_edge_mm || 11)} mm${b.shoreline.stack_edge_mm ? '（SPHBM4 有机基板）' : ''}；两长边可放 ${b.shoreline.fit_typical}`)));   // 0.212
  if (b.area && b.area.mm2 !== null) rows.push(h('tr', {}, h('td', { class: 'l' }, '面积代理分项'), h('td', { colspan: 5, class: 'l small' },
    Object.entries(b.area.terms).map(([k, v]) => `${{ sram: 'SRAM', slc: 'SLC', mac: 'MAC 阵列', fixed: '固定' }[k] || k} ${num(v)} mm²`).join(' + ') + ` = ${num(b.area.mm2)} mm² / 卡「假设」`)));
  if (b.scope_note) rows.push(h('tr', {}, h('td', { class: 'l' }, '范围'), h('td', { colspan: 5, class: 'l small' }, b.scope_note)));
  put($('budget-tbl'), h('thead', {}, head), h('tbody', {}, ...rows));
}
// 0.204: per-step walls (r.walls from the same /api/eval response — rendered with it, so it can never show a stale
// or mismatched step; no extra request channel to race)
const WALL_LBL = { compute: ['计算', 'compute'], dram: ['DRAM', 'DRAM'], collective_bw: ['集合通信带宽', 'collective BW'],
  collective_lat: ['集合通信延迟', 'collective latency'], dispatch: ['派发', 'dispatch'], fixed_overhead: ['固定开销', 'fixed overhead'] };
function renderWalls(r) {
  const w = r.walls, box = $('walls-box');
  if (!box) return;
  if (!w || !(w.stage_ms > 0)) { box.hidden = true; return; }
  box.hidden = false;
  const keys = Object.keys(WALL_LBL);
  put($('walls-bar'), ...keys.filter((k) => w.share[k] > 0).map((k) => h('i', {
    class: `wk-${k}` + (k === w.wall ? ' wall' : ''), 'data-k': k, style: `width:${w.share[k] * 100}%`,
    title: `${WALL_LBL[k][0]} · ${WALL_LBL[k][1]}：${num(w.exposed_ms[k])} ms（${pct(w.share[k])}）· 原始 raw ${num(w.raw_ms[k])} ms` })));
  put($('walls-legend'), ...keys.map((k) => h('span', { class: 'wleg' + (k === w.wall ? ' wall' : '') },
    h('i', { class: `wk-${k}` }), h('b', {}, `${WALL_LBL[k][0]} ${WALL_LBL[k][1]}`), ` ${num(w.exposed_ms[k])} ms · ${pct(w.share[k])}`)));
  const lb = WALL_LBL[w.wall] || [w.wall, w.wall];
  $('walls-note').textContent = `墙 wall：${lb[0]} · ${lb[1]} · 流水级 stage ${w.stage} ${num(w.stage_ms)} ms / 步 step ${num(w.step_ms)} ms`
    + ` · 派发 dispatch：${w.dispatch_mode}` + dispSensNote(r.dispatch_sens)
    + (w.exact ? '' : ` · 近似：exec_overlap = ${w.overlap} 下重叠窗口按主导资源归因 · approximate: overlapped window attributed to the dominant resource under exec_overlap = ${w.overlap}`)
    + ' · 固定开销 = 每层固定开销时间（layer_overhead_us），非静态功耗 · fixed overhead = per-layer fixed time, not static power';
}
/* 0.284: per-op dispatch sensitivity of the step (Result.dispatch_sens) — where the dispatch knob lives and what it costs */
function dispSensNote(d) {
  if (!d || !(d.ops_per_step > 0)) return '';
  return ` · 派发敏感度 dispatch sensitivity：${num(d.ops_per_step)} op/步，每 op ${d.us_10 != null ? num(d.us_10) : '—'} µs 时步长 +10 %`
    + `（trace ${num(d.us_at.trace)} µs → ×${num(d.slowdown_at.trace)}，host ${num(d.us_at.host)} µs → ×${num(d.slowdown_at.host)}${d.exact ? '' : '，流水线近似'}）`
    + ' — 在芯片面板 › 高级芯片参数 › 派发 dispatch 中设置';
}
function renderStages(r) {
  const hasSlc = r.stages.some((st) => st.mem.slc_MiB > 0);
  const COMPS = hasSlc ? ['mac', 'feed', 'vector', 'dram', 'slc', 'link', 'sync'] : COMPONENTS;
  const head = h('tr', {}, h('th', { class: 'l' }, '流水级'), h('th', { class: 'l' }, '层'), h('th', {}, '瓶颈'),
    ...COMPS.map((c) => h('th', {}, c.toUpperCase() + ' ms')), h('th', {}, '合计 ms'), h('th', { class: 'l' }, '有效 MAC'),
    h('th', {}, 'TFLOP / 步'));
  const rows = r.stages.map((st) => {
    const comp = { mac: st.t_ms.mac, feed: st.t_ms.feed, vector: st.t_ms.vector, dram: st.t_ms.dram, slc: st.t_ms.slc || 0, link: st.t_ms.link, sync: st.t_ms.sync };
    return h('tr', { class: st.index === r.summary.heaviest_stage ? 'best' : '' },
      h('td', { class: 'l' }, st.index), h('td', { class: 'l' }, `${st.layers[0]}–${st.layers[1] - 1}`), h('td', {}, boundTag(st.bound, st.dequant_bound)),
      ...COMPS.map((c) => h('td', { style: c.toUpperCase() === st.bound ? 'color:var(--b-' + c + ');font-weight:700' : '' }, num(comp[c]))),
      h('td', {}, num(st.t_ms.total)),
      h('td', { class: 'l' }, h('span', { class: 'ubar' }, h('i', { style: `width:${Math.min(100, st.array_util * 100)}%` })), pct(st.array_util)),
      h('td', {}, num(st.tflops)));
  });
  put($('stage-tbl'), h('thead', {}, head), h('tbody', {}, rows));
  put($('legend'), ...COMPS.map((c) => h('span', { style: `--c:var(--b-${c})` }, BOUND_ZH[c.toUpperCase()])),
    h('span', { style: '--c:transparent' }, 'MAC / FEED 为逐算子取 max 之前的分项和'));
  const mh = h('tr', {}, h('th', { class: 'l' }, '流水级'), h('th', {}, '权重 GiB'), h('th', {}, r.summary.gen ? 'KV GiB（无 KV 缓存）' : 'KV GiB'), h('th', {}, '状态 GiB'),
    h('th', {}, '需求 / 容量 GiB'), h('th', {}, 'SRAM 驻留'), h('th', {}, 'SRAM 中 KV MiB'), h('th', {}, '暂存区 MiB'),
    h('th', {}, r.summary.gen ? 'DRAM 流量 / 前向 GB（含激活流式）' : 'DRAM 流量 / 步 GB'),
    ...(hasSlc ? [h('th', {}, '含 SLC 驻留'), h('th', {}, 'SLC 命中 GB')] : []), h('th', {}, '反量化 百万元素'));
  const mr = r.stages.map((st) => h('tr', {}, h('td', { class: 'l' }, st.index), h('td', {}, num(st.mem.stored_w_GiB)),
    h('td', {}, num(st.mem.kv_GiB)), h('td', {}, num(st.mem.state_GiB)),
    h('td', { style: st.mem.fits ? '' : 'color:var(--danger)' }, `${num(st.mem.need_GiB)} / ${num(st.mem.cap_GiB)}`),
    h('td', {}, pct(st.mem.residency)), h('td', {}, num(st.mem.kv_sram_MiB)), h('td', {}, num(st.mem.staging_MiB)),
    h('td', {}, num(st.dram_GB.total)),
    ...(hasSlc ? [h('td', { title: st.mem.slc_policy === 'lru' ? (st.mem.slc_all ? 'lru：片外工作集放得下 → 全部读命中' : 'lru：放不下 → 循环访问全部未命中') : st.mem.slc_policy === 'dip' ? `dip：每类读命中 ${pct(st.mem.slc_frac)}（${st.mem.slc_all ? '放得下 → 全部命中' : '循环访问 (K − ε(T − K)) / T，ε = 1/32'}）` : `${st.mem.slc_policy === 'pin_bw' ? 'pin_bw（带宽均衡分流）' : 'pin'}：SLC 中权重 ${num(st.mem.slc_w_MiB)} MiB，KV / 状态 ${num(st.mem.slc_kv_MiB)} MiB` }, pct(st.mem.slc_residency)),
      h('td', {}, num(st.dram_GB.slc || 0))] : []), h('td', {}, num(st.convert_Melems))));
  put($('mem-tbl'), h('thead', {}, mh), h('tbody', {}, mr));
}
function renderAssumptions(r) {
  const c = r.scenario.chip, cc = S.cat.chips[S.preset], sc = r.scenario;
  const port = c.sram_port_Bpc || cc.port_GBps / cc.freq_ghz;
  const items = [
    `芯片 ${c.name}：${c.rows}×${c.cols}×${c.engines} @ ${c.freq_ghz} GHz，MAC 效率 ${c.mac_eff}`,
    `SRAM ${c.sram_mib} MiB，端口 ${num(port)} B/cycle${c.sram_port_Bpc ? '' : '（默认每核 4·(R+C)·2 × E，0.141）'}`,
    `GEMV 单元 ${c.gemv_macs || cc.gemv} MAC/cycle${c.gemv_macs ? '' : '（默认 = 阵列 MAC / 8）'}；向量通道 ${c.vector_lanes || cc.lanes}`,
    `累加器 ${num(c.acc_kib ?? (c.acc_kib_per_engine ?? cc.acc_kib_per_engine_default) * c.engines)} KiB${c.acc_kib == null && c.acc_kib_per_engine == null ? `（默认 ${cc.acc_kib_per_engine_default} KiB/核 × ${c.engines}）` : ''}（超出的部分和行溢出到 SRAM）`,
    `DRAM 效率 ${sc.mem_eff ?? (S.memInfo ? S.memInfo.efficiency : 0.7)}；预留 1 GiB；暂存区 = max(2 MiB, 2·最大激活)`,
    `三层互连：${sc.d2d_enabled && (sc.package_cards || 1) > 1 ? `封装内 ${sc.package_cards} die 走 D2D ${num(sc.d2d_std === 'custom' ? sc.d2d.GBps : ((S.cat.d2d_standards || []).find((d) => d.id === sc.d2d_std) || {}).per_unit_GBps * sc.d2d_units)} GB/s（${sc.d2d_std === 'custom' ? '自定义' : sc.d2d_std + ' × ' + sc.d2d_units}）、α ${sc.d2d.alpha_us} µs` : 'D2D 关（单片大 die，每卡一个封装）'}；节点内 scale-up ${sc.link.GBps} GB/s、α ${sc.link.alpha_us} µs（${sc.fabric && sc.fabric.enabled ? ({ switch: '交换', ring: '环形', full_mesh: '全互连', torus2d: '2D torus' }[sc.link.topology] || sc.link.topology) : '交换；拓扑只在拓扑感知集合通信开启时生效'}）；${sc.node_cards ? `每节点 ${sc.node_cards} 卡，跨节点网络 ${sc.net.GBps} GB/s、α ${sc.net.alpha_us} µs` : '单节点（跨节点层未用）'}。卡按 TP → SP → DP → PP 编号，通信组按落在同一封装 / 节点内的成员数分层（allreduce / allgather 逐级、all-to-all 各层同时按目的地分摊；PP 交接按流水级边界判断所走层级）`,
    c.slc_mib > 0
      ? `系统级缓存 SLC ${c.slc_mib} MiB @ ${c.slc_GBps} GB/s，策略 ${c.slc_policy === 'lru' ? 'lru（循环访问：片外工作集放得下全部读命中，否则 0 命中——上界 / 下界之间）' : c.slc_policy === 'dip' ? 'dip（防抖插入 DIP / BIP：放得下全部命中，否则循环访问命中 (K − ε(T − K)) / T，ε = 1/32，各类读同比例）' : c.slc_policy === 'pin_bw' ? 'pin_bw（同 pin 钉住，读命中按 SLC / DRAM 带宽均衡分流：两条路径同时读完，SLC 慢于 DRAM 也不变慢）' : 'pin（SRAM 之后按热权重 → 专家 → KV / 状态钉住，流式激活与 KV 写入绕过）'}；不增加容量；文本编码器 / VAE 不用 SLC`
      : '无系统级缓存（SLC MiB = 0）',
    `芯片不支持的权重格式：反量化每元素 2 次向量操作「假设」${Object.entries(S.cat.dequant_ops || {}).map(([f, n]) => `；${f} ${num(n)} 次（码本查表 + 符号 + 子块缩放，按 ggml 参考反量化「推导」）`).join('')}`,
  ];
  if (r.summary.gen) {
    const g = r.summary.gen;
    items.splice(4, 1, `DRAM 效率 ${sc.mem_eff ?? (S.memInfo ? S.memInfo.efficiency : 0.7)}；预留 1 GiB；激活超出 SRAM/2 时分块流式进出 DRAM（GEMM 取激活分块 / 权重分块中较省者；注意力按 flash 式 K/V 重读）`);
    if (g.unit === 'frame') items.push(
      `每个去噪步 ${g.workload.cfg} 次前向（CFG 的 cond / uncond 作为 batch，DP 可切分 = CFG 并行），${g.workload.steps} 步；单段延迟 = ${g.pipeline ? '文本编码 + ' : ''}步数 × max(微批, PP) × 最重流水级时间${g.pipeline ? ' + VAE 解码' : ''}${g.pipeline && g.pipeline.load_s ? ' + 主机重载' : ''}`,
      g.pipeline
        ? `文本编码器与 VAE 解码：按发布检查点头的算子图与去噪串行执行「假设」（${g.pipeline.parts.map((p) => `${p.label} ${fmtDur(p.s)} · ${p.bound}${p.tiles ? ` · ${p.tiles} 个 tile（重叠 ×${num(p.overlap)}${p.tiling ? '，分块解码' : ''}）` : ''}${p.par ? ` · 拆到 ${p.par} 卡（最慢卡 ${p.rank_tiles} 个 tile，all-gather ${fmtDur(p.gather_s)}；单卡 ${fmtDur(p.single_s)}）` : ''}`).join('；')}）；${g.pipeline.overlap ? `跨请求重叠：主机编码下一请求与卡上去噪并行，稳态周期 ${fmtDur(g.period_s)}（单段延迟不变）` : '吞吐按单请求串行计（跨请求重叠仅在文本编码器放主机 CPU 时可选）'}`
          + `；组件放置${g.pipeline.placement === 'auto' ? '（自动）' : ''}：${placeText(g.pipeline, sc)}`
        : '文本编码器与 VAE 解码未计时、未计存储（工作负载里已取消勾选「计入文本编码器与 VAE 解码」）',
      '时间步嵌入与 AdaLN 调制按每序列一次计入',
      `单段延迟 SLO ${fmtDur(g.slo_s)}（「假设」，可在左侧修改）`);
    else items.push(r.model.is_pair
        ? `结构预测：主干（pair / MSA 表示）${g.workload.recycles} 遍${g.workload.diff_steps ? ` + 扩散 ${g.workload.diff_steps} 步 × ${g.workload.samples} 样本` : ' + 结构模块'}，无 KV 缓存；批延迟 = (微批 + PP − 1) × 最重流水级时间`
          + ((sc.layout.sp || 1) > 1 ? `；DAP ${sc.layout.sp}：pair / MSA / 模板网格按残基轴切到 ${sc.layout.sp} 卡，单一 / 原子轨道每卡重复，通信按 FastFold DAP（all-gather / all-to-all，与计算重叠取 max，每次集合通信 α）${g.workload.samples > 1 ? (sc.workload.sample_split !== false ? `；扩散 ${g.workload.samples} 个样本分到各卡（每卡 ${Math.ceil(g.workload.samples / sc.layout.sp)} 条）` : '；扩散样本每卡重复') : ''}` : '')
        : '单次编码器前向（双向注意力，无 KV 缓存）；批延迟 = (微批 + PP − 1) × 最重流水级时间',
      `批延迟 SLO ${r.model.is_pair ? num(g.slo_ms / 1e3) + ' s' : num(g.slo_ms) + ' ms'}（「假设」）；激活 dtype ${r.model.act_fmt || 'bf16'}${r.model.what_if ? '（what-if）' : `（「假设」${/^W fp32/.test(r.model.dtype) ? '，发布权重 fp32' : ''}；可用激活 dtype what-if 看 fp32 激活）`}`);
  } else items.splice(6, 0, `投机解码：k = ${sc.serving.spec_k}，接受率 ${sc.serving.spec_accept}（期望 token = (1−a^(k+1))/(1−a)）`,
    'MoE：每 rank 命中专家数取 max(局部期望, 全局期望/EP)；token 均匀路由');
  put($('assume-list'), ...items.map((t) => h('li', {}, t)));
}

/* ------------------------------------------------------------------ mapping comparison */
function caseText(c) {
  const v = c.same ? 'top-1 不变' : c.within5 ? `top-1 → ${c.top}，原布局差距 ≤5%` : `top-1 → ${c.top}（原布局 ${num(c.base_top_tok_s_card)} vs ${num(c.top_tok_s_card)}）`;
  return `${c.case}：${v}`;
}
function stabFlag(st) {
  if (!st) return h('span', { class: 'flag pend' }, '…');
  if (st.error) return h('span', { class: 'flag no', title: st.error }, '错误');
  const n = st.cases.length;
  return h('span', { class: 'flag ' + (st.stable ? 'ok' : 'no'), title: st.rule + '\n' + st.cases.map(caseText).join('\n') },
    (st.stable ? '✓ 稳定 ' : '⚠ 不稳定 ') + `${Math.round(st.agree * n)}/${n}`);
}
function scopeText() {
  const sv = S.sc.serving, m = model();
  const mi = S.memInfo;
  const w = S.sc.workload, mw = m.workload;
  const tail = m.domain === 'gen' ? (mw.image ? `${w.width || mw.width}×${w.height || mw.height} · ${w.steps || mw.steps} 步 · 单张 SLO ${fmtDur(w.clip_slo_s)}`
      : `${w.width || mw.width}×${w.height || mw.height} · ${w.frames || mw.frames} 帧 · ${w.steps || mw.steps} 步 · 单段 SLO ${fmtDur(w.clip_slo_s)}`)
    : m.domain === 'genomics' ? `窗口 ${w.seq_len || mw.seq_len} token · 批延迟 SLO ${w.seq_slo_ms} ms`
    : m.domain === 'protein' ? `${w.seq_len || mw.seq_len} 残基 · 批延迟 SLO ${m.is_pair ? w.fold_slo_s + ' s' : w.seq_slo_ms + ' ms'}` : `ctx ${sv.ctx} · TPOT SLO ${sv.tpot_slo_ms} ms`;
  return `场景：${m.label} · ${cards()} 卡 · 芯片 ${S.preset} · 存储器 ${mi ? `${mi.kind} ${num(mi.raw_GBps)} GB/s ${num(mi.capacity_GiB)} GiB` : S.sc.mem_id} · ${tail}（在左侧面板修改）`;
}
function paintScope() { $('cmp-scope').textContent = scopeText(); $('lay-scope').textContent = scopeText(); }

/* ------------------------------------------------------------------ 0.89: CSV / JSON export of compare / sweep / Pareto */
const EXP = {};
const EXP_SCHEMA = 1;   // 0.128: JSON export layout version (bump on any key / meaning change); booleans are exported as 是/否 labels
function csvCell(v) {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number') return isFinite(v) ? String(v) : '';
  if (typeof v === 'boolean') return v ? '是' : '否';
  let t = String(v);
  if (/^[=+\-@\t\r]/.test(t)) t = "'" + t;            // spreadsheet formula injection guard
  return /[",\r\n]/.test(t) || t !== String(v) ? '"' + t.replace(/"/g, '""') + '"' : t;
}
function expCSV(cols, rows) {
  return '\ufeff' + [cols.map((c) => csvCell(c.label)).join(','), ...rows.map((r) => cols.map((c) => csvCell(c.v(r))).join(','))].join('\r\n') + '\r\n';
}
function expJSON(kind, e) {
  const rows = e.rows();
  return JSON.stringify({ tool: 'accel-dse', schema: EXP_SCHEMA, version: S.version || null, exported_at: new Date().toISOString(), kind, title: e.title,
    scenario: e.scenario, columns: e.cols.map((c) => ({ key: c.key, label: c.label })),
    rows: rows.map((r) => Object.fromEntries(e.cols.map((c) => { const v = c.v(r); return [c.key, v === undefined || (typeof v === 'number' && !isFinite(v)) ? null : v]; }))),
    raw: e.raw }, null, 2);
}
function expName(e, ext) {
  const d = new Date(), z = (n) => String(n).padStart(2, '0');
  const stamp = `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}`;
  return `accel-dse_${e.kind}_${String(e.scenario.model || 'model').replace(/[^\w.\-]+/g, '_')}_${stamp}.${ext}`;
}
async function runDesignReport() {     // 0.320: design verdict report of the selected DSE row (Markdown + JSON)
  const st = $('ins-dse-report-status');
  if (!S.dseBody || !S.dseRes) { st.textContent = '先运行「搜索设计点」'; return; }
  const sn = S.dseRes.tco && S.dseRes.tco.sens;
  const res0 = S.dseRes;
  st.textContent = '生成中…';
  delete st.dataset.done;
  let rr;
  try {
    rr = await track(req('report', '/api/report', { ...S.dseBody, ...(sn && sn.row != null ? { report_row: sn.row } : {}) }));
  } catch (e) { st.textContent = '报告失败：' + e.message; st.dataset.done = '1'; return; }
  if (!rr) return;                       // 0.322: superseded — the newer request owns the status line
  if (reportStale(st, res0)) return;
  const base = `accel-dse_design-report_${String(S.dseRes.model || 'model').replace(/[^\w.\-]+/g, '_')}_row${rr.row}`;
  download(base + '.md', rr.markdown, 'text/markdown;charset=utf-8');
  download(base + '.json', JSON.stringify(rr.report, null, 1), 'application/json');
  st.textContent = `第 ${rr.row} 行：${rr.report.design} · 警告 ${rr.report.verdict.n_near_ties} 条 · 缺项 ${rr.report.missing.length} 项（已下载 .md / .json）${staleTag(S.dseVer)}`;
  st.dataset.done = '1';
}
async function runDesignCompare() {    // 0.321: side-by-side design comparison (Markdown + JSON)
  const st = $('ins-dse-compare-status');
  if (!S.dseBody || !S.dseRes) { st.textContent = '先运行「搜索设计点」'; return; }
  const raw = $('ins-dse-cmp-rows').value.trim();
  const rows = raw ? raw.split(',').map((x) => x.trim()).filter((x) => x !== '').map(Number) : null;
  if (rows && (rows.length < 2 || rows.length > 3 || rows.some((x) => !Number.isInteger(x) || x < 0))) {
    st.textContent = '行号：2 – 3 个非负整数，逗号分隔'; return;
  }
  const res0 = S.dseRes;
  st.textContent = '生成中…';
  delete st.dataset.done;
  let rr;
  try {
    rr = await track(req('report_cmp', '/api/report', { ...S.dseBody, ...(rows ? { report_rows: rows } : { report_compare: true }) }));
  } catch (e) { st.textContent = '对比失败：' + e.message; st.dataset.done = '1'; return; }
  if (!rr) return;                       // 0.322: superseded — the newer request owns the status line
  if (reportStale(st, res0)) return;
  const base = `accel-dse_design-compare_${String(S.dseRes.model || 'model').replace(/[^\w.\-]+/g, '_')}_rows${rr.rows.join('-')}`;
  download(base + '.md', rr.markdown, 'text/markdown;charset=utf-8');
  download(base + '.json', JSON.stringify(rr.compare, null, 1), 'application/json');
  st.textContent = `行 ${rr.rows.join(' / ')}：不同 ${rr.compare.n_differ} 项 · 警告 ${rr.compare.near_ties.length} 条（已下载 .md / .json）${staleTag(S.dseVer)}`;
  st.dataset.done = '1';
}
// 0.322: a report / compare reply that lands after the design search it was asked for was replaced (new search, or
// the search was dropped) is discarded, not downloaded
function reportStale(st, res0) {
  if (S.dseRes === res0) return false;
  st.textContent = `已丢弃过期的报告结果 · ${STALE}`;
  st.dataset.done = '1';
  return true;
}
// 0.322: drop in-flight report / compare requests (static build: frees the slow-lane worker) and say so
function dropReports() {
  for (const [chan, id] of [['report', 'ins-dse-report-status'], ['report_cmp', 'ins-dse-compare-status']]) {
    const el = $(id);
    if (el && !el.dataset.done && el.textContent.startsWith('生成中')) {
      cancel(chan);
      el.textContent = `已丢弃进行中的报告 · ${STALE}`;
      el.dataset.done = '1';
    }
  }
}
function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
}
function setExport(box, spec) { EXP[box] = spec; $(box + '-exp').hidden = false; }
function clearExport(box) { delete EXP[box]; $(box + '-exp').hidden = true; }
function doExport(box, fmt) {
  const e = EXP[box];
  if (!e) return;
  if (fmt === 'csv') download(expName(e, 'csv'), expCSV(e.cols, e.rows()), 'text/csv;charset=utf-8');
  else download(expName(e, 'json'), expJSON(e.kind, e), 'application/json');
}
const yesNo = (x) => (x === null || x === undefined ? null : x ? '是' : '否');
const snap = (b) => JSON.parse(JSON.stringify(b.scenario));
async function runCompare() {
  paintScope();
  const btn = $('cmp-run');
  $('cmp-status').textContent = '搜索中（5 种映射 × 全部布局）…';
  delete $('cmp-status').dataset.done;
  const t0 = performance.now();
  const v0 = S.ver, m0 = model();
  try {
    const b = body({ cards: cards(), objective: S.cmpObj });
    clearExport('cmp');
    const r = await track(req('compare', '/api/compare', b));
    if (!r) return;
    const mySeq = seq.compare;
    const stab = {};
    paintCompare(r, stab, m0);
    {
      const full = isFull(m0), ux = full ? `${unitZh(m0)}/s/卡` : 'tok/s/卡';
      const tokLat = (x) => x.unit === 'token' || !x.unit;
      const cols = [
        { key: 'mapping', label: '映射组织', v: (x) => x.label }, { key: 'mapping_id', label: '映射 id', v: (x) => x.mapping },
        { key: 'layout', label: '最佳布局', v: (x) => (x.batch ? x.layout : '放不下') }, { key: 'cards', label: '卡数', v: () => b.cards },
        { key: 'batch', label: 'batch', v: (x) => x.batch || null },
        { key: 'thr_card', label: `吞吐（${ux}）`, v: (x) => (x.batch ? x.tok_s_card : null) },
        ...(full ? [] : [{ key: 'goodput_card', label: '有效吞吐 goodput（tok/s/卡）', v: (x) => (x.batch ? x.goodput_card : null) }]),
        full ? { key: 'latency_s', label: m0.domain === 'gen' ? `${clipZh(m0)}（s）` : '批延迟（s）', v: (x) => (x.batch ? x.latency_ms / 1e3 : null) }
          : { key: 'tpot_ms', label: 'TPOT（ms）', v: (x) => (x.batch ? (tokLat(x) ? x.tpot_ms : x.latency_ms) : null) },
        { key: 'bound', label: '瓶颈', v: (x) => (x.batch ? x.bound : null) }, { key: 'bound_zh', label: '瓶颈说明', v: (x) => (x.batch ? BOUND_ZH[x.bound] : null) },
        { key: 'mac_util_pct', label: '有效 MAC 利用率（%）', v: (x) => (x.batch && x.array_util != null ? x.array_util * 100 : null) },
        ...(full ? [] : [{ key: 'ttft_ms', label: 'prefill TTFT（ms）', v: (x) => (x.batch ? x.ttft_ms : null) },
          { key: 'ttft_ok', label: 'TTFT 满足 SLO', v: (x) => (x.batch ? yesNo(x.ttft_ok) : null) }]),
        { key: 'runner_up', label: '次优布局', v: (x) => (x.runner_up ? x.runner_up.layout : null) },
        { key: 'runner_up_score', label: '次优得分（同目标单位）', v: (x) => (x.runner_up ? x.runner_up.score : null) },
        { key: 'stable', label: '排名稳定性', v: (x) => { const st = stab[x.mapping]; return !x.batch || !st ? null : st.error ? '错误' : st.stable ? '稳定' : '不稳定'; } },
        { key: 'stable_agree_pct', label: '稳定性一致率（%）', v: (x) => { const st = stab[x.mapping]; return st && !st.error ? st.agree * 100 : null; } },
      ];
      setExport('cmp', { kind: 'compare', title: `映射对比（目标 ${r.objective}）`, cols, rows: () => r.rows, raw: { compare: r, stability: stab }, scenario: snap(b) });
    }
    const none = r.rows.every((x) => !x.batch);
    $('cmp-status').textContent = none ? `${cards()} 卡下任何布局都放不下或不满足 SLO —— 先在「单点评估」按提示修正卡数${staleTag(v0)}` :
      `完成 · ${((performance.now() - t0) / 1000).toFixed(1)} s · 稳定性计算中（0/${r.rows.length}）…${staleTag(v0)}`;
    // 0.85: the "nothing fits" verdict is a result too — mark it done so a later edit (e.g. more cards) flags it stale
    if (none) { $('cmp-status').dataset.done = '1'; return; }
    let done = 0;
    $('cmp-status').dataset.done = '1';
    // the server runs these in parallel worker processes; each row fills in as its result arrives
    const one = async (row) => {
      const bb = JSON.parse(JSON.stringify(b));
      bb.scenario.mapping = row.mapping;
      try {
        const st = await track(req('stab-' + row.mapping, '/api/stability', bb));
        if (st === null || seq.compare !== mySeq) return false;
        stab[row.mapping] = st;
      } catch (e) { stab[row.mapping] = { error: e.message }; }
      if (seq.compare !== mySeq) return false;
      done++;
      $('cmp-status').textContent = `完成 · ${((performance.now() - t0) / 1000).toFixed(1)} s · 稳定性计算中（${done}/${r.rows.filter((x) => x.batch).length}）…${staleTag(v0)}`;
      paintCompare(r, stab, m0);
      return true;
    };
    const res = await Promise.all(r.rows.filter((x) => x.batch).map(one));
    if (res.some((x) => !x)) return;
    $('cmp-status').textContent = `完成 · ${((performance.now() - t0) / 1000).toFixed(1)} s${staleTag(v0)}`;
  } catch (e) { $('cmp-status').textContent = '错误：' + e.message; $('cmp-status').dataset.done = '1'; }   // 0.85: stale-flag errors too

}
function latCell(x) { return x.unit === 'token' || !x.unit ? num(x.tpot_ms) : fmtDur(x.latency_ms / 1e3); }
function paintCompare(r, stab, m = model()) {
  const gp = r.objective === 'goodput';
  const full = isFull(m);
  const ux = full ? `${unitZh(m)}/s/卡` : 'tok/s/卡';
  const head = h('tr', {}, h('th', { class: 'l' }, '映射组织'), h('th', { class: 'l' }, '最佳布局 / 次优'), h('th', {}, 'batch'),
    h('th', {}, ux), full ? null : h('th', {}, 'goodput/卡'), h('th', {}, full ? (m.domain === 'gen' ? clipZh(m) : '批延迟') : 'TPOT ms'),
    h('th', { class: 'l' }, '瓶颈 · 有效 MAC'), full ? null : h('th', {}, 'prefill TTFT'), h('th', {}, '排名稳定性'));
  const rows = r.rows.map((x) => {
    const ok = !!x.batch;
    return h('tr', { class: (ok ? 'click ' : '') + (x.mapping === r.best_mapping && ok ? 'best' : ''), title: ok ? '点击把映射、布局（含卡数）和 batch 应用到场景' : '',
      onclick: ok ? () => applyRow(x) : null },
      h('td', { class: 'l' }, x.label),
      h('td', { class: 'l mono' }, ok ? x.layout : '放不下', ' ', budgetMark(x),
        x.runner_up ? h('div', { class: 'small muted' }, `次优 ${x.runner_up.layout}（${num(x.runner_up.score)}）`) : null),
      h('td', {}, ok ? x.batch : '—'),
      h('td', { style: gp ? '' : 'font-weight:700' }, ok ? num(x.tok_s_card) : '—'),
      full ? null : h('td', { style: gp ? 'font-weight:700' : '' }, ok ? num(x.goodput_card) : '—'), h('td', {}, ok ? latCell(x) : '—'),
      h('td', { class: 'l nowrap' }, ok ? boundTag(x.bound) : '—', ' ',
        ok ? h('span', { class: 'ubar sm' }, h('i', { style: `width:${Math.min(100, (x.array_util || 0) * 100)}%` })) : null, ok ? pct(x.array_util) : ''),
      full ? null : h('td', {}, ok ? ttftFlag(x.ttft_ok, x.ttft_ms) : '—'), h('td', {}, ok ? stabFlag(stab[x.mapping]) : '—'));
  });
  put($('cmp-tbl'), h('thead', {}, head), h('tbody', {}, rows));
}
function applyRow(x) {
  // mapping + full layout (card count follows from PP·TP·DP) + the batch the search found
  S.sc.mapping = x.mapping;
  paintSeg('mapping', x.mapping);
  $('mapping-desc').textContent = MAP_DESC[x.mapping];
  Object.assign(S.sc.layout, x.layout_obj);
  S.sc.serving.batch = x.batch;
  syncInputs(); cardsNote();
  activate('eval');
  schedule();
}
async function bestLayout() {
  const btn = $('best-layout');
  const old = btn.dataset.label || (btn.dataset.label = btn.textContent);   // re-clicking restarts the search (no disabled button)
  btn.textContent = '搜索中…';
  const v0 = S.ver;
  try {
    const r = await track(req('best-layout', '/api/layouts', body({ cards: cards(), objective: 'decode' })));
    if (!r) return;
    // 0.78: an edit during the search (model, cards, phase…) — don't overwrite it with a layout for the old scenario
    if (S.ver !== v0) { showErr(`最佳布局：${STALE}（搜索期间场景已修改，结果未应用）`); return; }
    const top = r.rows[0];
    if (!top || !top.batch) { showErr(`${cards()} 卡下没有满足容量和 SLO 的布局`); return; }
    applyLayout(top.layout_obj, top.batch);
  } catch (e) { showErr('布局搜索：' + e.message); }
  finally { btn.textContent = old; }
}

/* ------------------------------------------------------------------ layouts + stability */
async function runLayouts() {
  paintScope();
  $('lay-status').textContent = '搜索中…';
  delete $('lay-status').dataset.done;
  const t0 = performance.now();
  const v0 = S.ver, m0 = model();
  try {
    const r = await track(req('layouts', '/api/layouts', body({ cards: cards(), objective: S.layObj })));
    if (!r) return;
    const hasG = r.rows.some((x) => x.goodput_card !== null && x.goodput_card !== undefined);
    const full = isFull(m0);
    const head = h('tr', {}, h('th', {}, '#'), h('th', { class: 'l' }, '布局'), h('th', {}, 'batch'),
      h('th', {}, full ? `${unitZh(m0)}/s/卡` : 'tok/s/卡'),
      hasG ? h('th', {}, 'goodput/卡') : null, h('th', {}, full ? (m0.domain === 'gen' ? clipZh(m0) : '批延迟') : 'TPOT ms'), h('th', {}, '瓶颈'), h('th', { class: 'l' }, '有效 MAC'),
      hasG ? h('th', {}, 'prefill TTFT') : null);
    const rows = r.rows.map((x, i) => h('tr', { class: (x.batch ? 'click ' : '') + (i === 0 && x.batch ? 'best' : ''), onclick: x.batch ? () => applyRow(x) : null },
      h('td', {}, i + 1), h('td', { class: 'l mono' }, x.layout, ' ', budgetMark(x)), h('td', {}, x.batch || '放不下'), h('td', {}, num(x.tok_s_card)),
      hasG ? h('td', {}, num(x.goodput_card)) : null, h('td', {}, x.batch ? latCell(x) : '—'), h('td', {}, boundTag(x.bound)),
      h('td', { class: 'l' }, h('span', { class: 'ubar' }, h('i', { style: `width:${Math.min(100, (x.array_util || 0) * 100)}%` })), pct(x.array_util)),
      hasG ? h('td', {}, x.ttft_ok === undefined ? '—' : ttftFlag(x.ttft_ok, x.ttft_ms)) : null));
    put($('lay-tbl'), h('thead', {}, head), h('tbody', {}, rows));
    $('lay-status').textContent = `${r.n_layouts} 个布局 · 精确前 ${r.rows.length} 名 · ${((performance.now() - t0) / 1000).toFixed(1)} s${staleTag(v0)}`;
    $('lay-status').dataset.done = '1';
  } catch (e) { $('lay-status').textContent = '错误：' + e.message; $('lay-status').dataset.done = '1'; }   // 0.85: stale-flag errors too
}
async function runStability() {
  paintScope();
  delete $('stab-box').dataset.done;
  put($('stab-box'), h('div', { class: 'stab muted' }, '稳定性计算中（每个扰动重新精确搜索 top-1 布局）…'));
  const v0 = S.ver;
  try {
    const r = await track(req('stab', '/api/stability', body({ cards: cards(), objective: S.layObj, include_mapping: false })));
    if (!r) return;
    put($('stab-box'), h('div', { class: 'stab' },
      h('div', {}, '基准 top-1：', h('b', { class: 'mono' }, r.base_top), '  ', stabFlag(r), '  ', h('span', { class: 'muted' }, r.rule + staleTag(v0))),
      h('ul', {}, r.cases.map((c) => h('li', { style: c.same || c.within5 ? '' : 'color:var(--warn)' }, caseText(c))))));
    $('stab-box').dataset.done = '1';
  } catch (e) { put($('stab-box'), h('div', { class: 'stab' }, '错误：' + e.message)); }
}

/* ------------------------------------------------------------------ sweep + pareto */
const SWEEP_ZH = {
  'serving.batch': 'batch', 'serving.ctx': '上下文 ctx', 'serving.prompt': 'prompt 长度', 'serving.spec_k': '投机 k',
  'chip.sram_mib': 'SRAM MiB', 'chip.sram_port_Bpc': 'SRAM 端口 B/cycle', 'chip.freq_ghz': '频率 GHz', 'chip.mac_eff': 'MAC 效率',
  'chip.gemv_macs': 'GEMV MAC/cycle', mem_eff: 'DRAM 效率', 'link.GBps': '节点内 GB/s', 'link.alpha_us': '节点内 α µs',
  'serving.moe_skew': 'MoE 倾斜', 'chip.slc_mib': 'SLC MiB', 'chip.slc_GBps': 'SLC GB/s', 'd2d.GBps': 'D2D GB/s（自定义）', 'd2d.alpha_us': 'D2D α µs', package_cards: '每封装 die 数（开 D2D）',
  d2d_units: 'D2D 单元数', 'net.GBps': '跨节点 GB/s', 'net.alpha_us': '跨节点 α µs', node_cards: '每节点卡数', 'fabric.oversub': '收敛比 r（需开拓扑感知）', 'fabric.oversub_spine': 'spine 收敛比 r₂（需三层）', 'fabric.pod_nodes': '每 pod 节点数（需三层）', 'fabric.hop_spine_us': '跨 leaf 每步附加 µs（需拓扑感知）', 'fabric.hop_core_us': '跨 pod 每步附加 µs（需三层）',
  'workload.frames': '帧数', 'workload.steps': '去噪步数', 'workload.height': '高 px', 'workload.width': '宽 px',
  'workload.seq_len': '序列长度（残基）', 'workload.msa': 'MSA 行数', 'workload.recycles': '主干遍数',
  'workload.samples': '扩散样本数', 'serving.images': '图像 / 请求', 'serving.image_w': '图像宽 px', 'serving.image_h': '图像高 px',
};
const SWEEP_DOMAIN = { 'serving.moe_skew': 'llm', 'serving.ctx': 'llm', 'serving.prompt': 'llm', 'serving.spec_k': 'llm', 'workload.frames': 'gen',
  'workload.steps': 'gen', 'workload.height': 'gen', 'workload.width': 'gen', 'workload.seq_len': 'seqenc',
  'workload.msa': 'pair', 'workload.recycles': 'pair', 'workload.samples': 'pair',
  'serving.images': 'vlm', 'serving.image_w': 'vlm', 'serving.image_h': 'vlm' };
function fillSweepPaths() {
  const m = model(), d = isFull(m) ? m.domain : 'llm';
  const cur = $('sw-path').value;
  const list = S.cat.sweep_paths.filter((p) => !SWEEP_DOMAIN[p] || SWEEP_DOMAIN[p] === d
    || (SWEEP_DOMAIN[p] === 'pair' && m.is_pair && (p !== 'workload.msa' || m.workload.msa || m.workload.xmsa)
        && (p !== 'workload.samples' || m.workload.diff_steps))
    || (p === 'workload.steps' && m.is_pair && m.workload.diff_steps)
    || (SWEEP_DOMAIN[p] === 'seqenc' && isSeqEnc(m))
    || (SWEEP_DOMAIN[p] === 'vlm' && !!m.vision))
    // 0.130: knobs the model does not read (server answers 400 since 0.129): MoE skew on dense, spec_k without
    // MTP / draft, frames on an image DiT
    .filter((p) => !(p === 'serving.moe_skew' && !m.is_moe) && !(p === 'serving.spec_k' && !(m.mtp_layers || m.draft || S.sc.serving.draft_model))
      && !(p === 'workload.frames' && m.workload && m.workload.image));
  opts($('sw-path'), list.map((p) => [p, SWEEP_ZH[p] || p]), list.includes(cur) ? cur : 'serving.batch');
  if (!list.includes(cur)) $('sw-values').value = SWEEP_DEFAULT[$('sw-path').value] || '';
}
const SWEEP_DEFAULT = {
  'serving.batch': '1,2,4,8,16,32,64', 'serving.ctx': '1024,4096,16384,32768,131072', 'serving.prompt': '512,2048,8192,32768',
  'serving.spec_k': '0,1,2,3,4,6,8', 'chip.sram_mib': '16,32,64,128,256,512', 'chip.sram_port_Bpc': '2048,4096,7616,16384,32768',
  'chip.freq_ghz': '0.6,0.8,1,1.2,1.5', 'chip.mac_eff': '0.5,0.6,0.7,0.8,0.9,1', 'chip.gemv_macs': '1024,4096,12544,50176',
  mem_eff: '0.5,0.6,0.7,0.8,0.9', 'link.GBps': '50,100,200,400,900', 'link.alpha_us': '0,1,3,5,10',
  'serving.moe_skew': '1,1.25,1.5,2,3,4', 'chip.slc_mib': '0,64,256,1024,4096', 'chip.slc_GBps': '500,1000,2000,4000', 'd2d.GBps': '500,1000,2000,4000',
  'd2d.alpha_us': '0,0.5,1,2', package_cards: '1,2,4,8',
  d2d_units: '1,2,4,8', 'net.GBps': '12.5,25,50,100,200', 'net.alpha_us': '2,5,10,20', node_cards: '0,2,4,8', 'fabric.oversub': '1,2,4,8', 'fabric.oversub_spine': '1,2,4,8', 'fabric.pod_nodes': '8,16,32,64', 'fabric.hop_spine_us': '0,0.5,1,2', 'fabric.hop_core_us': '0,0.5,1,2',
  'workload.frames': '17,33,49,81,121', 'workload.steps': '10,20,30,50', 'workload.height': '240,480,720',
  'workload.width': '416,832,1280', 'workload.seq_len': '128,256,512,1022,2048',
  'workload.msa': '64,256,512,1024,4096', 'workload.recycles': '1,2,3,4,6', 'workload.samples': '1,5,10,25',
  'serving.images': '0,1,2,4,8', 'serving.image_w': '448,640,1024,1536,2048', 'serving.image_h': '448,640,1024,1536,2048',
};
function line(points, { xl, yl, y2l, log }) {
  if (!points.length) return h('div', { class: 'empty' }, '无数据');
  const W = 760, H = 270, P = { l: 56, r: 56, t: 30, b: 36 };
  const xs = points.map((p) => p.x), fx = log ? Math.log2 : (v) => v;
  const x0 = Math.min(...xs.map(fx)), x1 = Math.max(...xs.map(fx));
  const y1 = Math.max(...points.map((p) => p.y)) * 1.08 || 1;
  const y21 = y2l ? Math.max(...points.map((p) => p.y2)) * 1.08 || 1 : 1;
  const X = (v) => P.l + (x1 === x0 ? 0.5 : (fx(v) - x0) / (x1 - x0)) * (W - P.l - P.r);
  const Y = (v, m) => H - P.b - (v / m) * (H - P.t - P.b);
  const ns = 'http://www.w3.org/2000/svg';
  const s = (tag, a, txt) => { const e = document.createElementNS(ns, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; return e; };
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' });
  svg.append(s('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yv = (y1 * i) / 4;
    svg.append(s('line', { x1: P.l, x2: W - P.r, y1: Y(yv, y1), y2: Y(yv, y1), stroke: '#1f2b3b' }));
    svg.append(s('text', { x: P.l - 6, y: Y(yv, y1) + 4, 'text-anchor': 'end', fill: '#34d399', 'font-size': 11 }, num(yv)));
    if (y2l) svg.append(s('text', { x: W - P.r + 6, y: Y((y21 * i) / 4, y21) + 4, fill: '#f59e0b', 'font-size': 11 }, num((y21 * i) / 4)));
  }
  for (const p of points) svg.append(s('text', { x: X(p.x), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, p.xlabel ?? (Number.isInteger(p.x) ? p.x.toLocaleString('en-US') : num(p.x))));
  svg.append(s('text', { x: (W) / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, xl));
  svg.append(s('text', { x: 4, y: 11, fill: '#34d399', 'font-size': 11 }, yl));
  if (y2l) svg.append(s('text', { x: W - 4, y: 11, 'text-anchor': 'end', fill: '#f59e0b', 'font-size': 11 }, y2l));
  const path = (key, m, col) => {
    svg.append(s('polyline', { points: points.map((p) => `${X(p.x)},${Y(p[key], m)}`).join(' '), fill: 'none', stroke: col, 'stroke-width': 2 }));
    for (const p of points) svg.append(s('circle', { cx: X(p.x), cy: Y(p[key], m), r: 3, fill: col }));
  };
  path('y', y1, '#34d399');
  if (y2l) path('y2', y21, '#f59e0b');
  return svg;
}
async function runSweep() {
  const path = $('sw-path').value;
  const vals = $('sw-values').value.split(/[,\s]+/).filter(Boolean).map(Number);
  if (!vals.length || vals.some((v) => !isFinite(v)) || vals.length > 32) { $('sw-values').classList.add('bad'); return; }
  $('sw-values').classList.remove('bad');
  $('sw-status').textContent = '计算中…';
  delete $('sw-status').dataset.done;
  const v0 = S.ver, m = model(), decode = S.sc.serving.phase === 'decode';
  try {
    clearExport('sw'); $('sw-sens-box').hidden = true;
    const sens = $('sw-sens').checked;
    const bs = body({ path, values: vals, ...(sens ? { sensitivity: true } : {}) });
    const r = await track(req('sweep', '/api/sweep', bs));
    if (!r) return;
    const full = isFull(m), gen = m.domain === 'gen';
    const u = full ? unitZh(m) : 'tok';
    const latL = full ? (gen ? `${clipZh(m)} s` : '批延迟 ms') : decode ? 'TPOT ms' : 'TTFT ms';
    const lat = (x) => full ? (gen ? x.latency_ms / 1e3 : x.latency_ms) : decode ? x.tpot_ms : x.ttft_ms;
    put($('sw-chart'), line(r.rows.map((x) => ({ x: x.value, y: x.tok_s_card, y2: lat(x) })),
      { xl: SWEEP_ZH[path] || path, yl: `${u}/s/卡`, y2l: latL, log: vals.every((v) => v > 0) && Math.max(...vals) / Math.min(...vals) >= 16 }));
    const head = h('tr', {}, h('th', { class: 'l' }, SWEEP_ZH[path] || path), h('th', {}, latL),
      h('th', {}, `${u}/s`), h('th', {}, `${u}/s/卡`), h('th', {}, '瓶颈'), h('th', {}, '有效 MAC'), h('th', {}, '放得下'),
      ...(r.sensitivity ? [h('th', { class: 'l' }, '敏感度（排序 / 瓶颈翻转）')] : []));
    const fl = r.sensitivity ? r.sensitivity.row_flags : null;
    put($('sw-tbl'), h('thead', {}, head), h('tbody', {}, r.rows.map((x, i) => h('tr', { class: fl && fl[i].length ? 'warn' : '' },
      h('td', { class: 'l' }, x.value), h('td', {}, num(lat(x))), h('td', {}, num(x.tok_s)),
      h('td', {}, num(x.tok_s_card)), h('td', {}, boundTag(x.bound)), h('td', {}, pct(x.array_util)),
      h('td', {}, x.fits ? '✓' : h('span', { style: 'color:var(--danger)' }, '✗')),
      ...(fl ? [h('td', { class: 'l small' }, fl[i].length ? '⚠ ' + fl[i].join('、') : '稳健')] : [])))));
    renderSweepSens(r.sensitivity, SWEEP_ZH[path] || path, u);
    const latK = full ? (gen ? `${clipZh(m)}（s）` : '批延迟（ms）') : decode ? 'TPOT（ms）' : 'TTFT（ms）';
    setExport('sw', { kind: 'sweep', title: `参数扫描：${SWEEP_ZH[path] || path}`, raw: r, scenario: snap(bs), rows: () => r.rows, cols: [
      { key: 'path', label: '扫描参数', v: () => path }, { key: 'param', label: SWEEP_ZH[path] || path, v: (x) => x.value },
      { key: 'latency', label: latK, v: lat }, { key: 'thr', label: `吞吐（${u}/s）`, v: (x) => x.tok_s }, { key: 'thr_card', label: `吞吐（${u}/s/卡）`, v: (x) => x.tok_s_card },
      { key: 'bound', label: '瓶颈', v: (x) => x.bound }, { key: 'mac_util_pct', label: '有效 MAC 利用率（%）', v: (x) => (x.array_util != null ? x.array_util * 100 : null) },
      { key: 'fits', label: '放得下', v: (x) => yesNo(x.fits) },
      ...(fl ? [{ key: 'sens_flags', label: '敏感度翻转（假设）', v: (x) => fl[r.rows.indexOf(x)].join('；') }] : [])] });
    $('sw-status').textContent = `${r.rows.length} 点${staleTag(v0)}`;
    $('sw-status').dataset.done = '1';
  } catch (e) { $('sw-status').textContent = '错误：' + e.message; $('sw-status').dataset.done = '1'; }   // 0.85: stale-flag errors too
}
async function runPareto() {
  $('sw-status').textContent = '计算 Pareto…';
  delete $('sw-status').dataset.done;
  const v0 = S.ver, m = model();
  try {
    clearExport('sw'); $('sw-sens-box').hidden = true;
    const bp = body($('sw-sens').checked ? { sensitivity: true } : {});
    const r = await track(req('sweep', '/api/pareto', bp));
    if (!r) return;
    const full = isFull(m), gen = m.domain === 'gen';
    const u = full ? unitZh(m) : 'tok';
    const latL = full ? (gen ? `${clipZh(m)} s` : '批延迟 ms') : 'TPOT ms';
    const lat = (p) => full ? (gen ? p.latency_ms / 1e3 : p.latency_ms) : p.tpot_ms;
    const thr = (p) => full ? p.units_s_card : p.tok_s_card;
    const pts = r.front.map((p) => ({ x: p.batch, xlabel: 'B' + p.batch, y: thr(p), y2: lat(p) }));
    put($('sw-chart'), line(pts, { xl: `batch（布局 ${r.layout}，Pareto 前沿：延迟 ↑ 换吞吐 ↑）`, yl: `${u}/s/卡`, y2l: latL, log: true }));
    const pf = r.sensitivity ? r.sensitivity.point_flags : null;
    const head = h('tr', {}, h('th', { class: 'l' }, 'batch'), h('th', {}, latL), h('th', {}, `${u}/s/卡`),
      ...(pf ? [h('th', { class: 'l' }, '敏感度（在该假设下被支配、离开前沿）')] : []));
    put($('sw-tbl'), h('thead', {}, head), h('tbody', {}, r.front.map((p, i) => h('tr', { class: pf && pf[i].length ? 'warn' : '' },
      h('td', { class: 'l' }, p.batch), h('td', {}, num(lat(p))), h('td', {}, num(thr(p))),
      ...(pf ? [h('td', { class: 'l small' }, pf[i].length ? '⚠ ' + pf[i].join('、') : '稳健')] : [])))));
    renderParetoSens(r.sensitivity);
    setExport('sw', { kind: 'pareto', title: `Pareto 前沿（布局 ${r.layout}）`, raw: r, scenario: snap(bp), rows: () => r.front, cols: [
      { key: 'layout', label: '布局', v: () => r.layout }, { key: 'batch', label: 'batch', v: (p) => p.batch },
      { key: 'latency', label: full ? (gen ? `${clipZh(m)}（s）` : '批延迟（ms）') : 'TPOT（ms）', v: lat },
      { key: 'thr_card', label: `吞吐（${u}/s/卡）`, v: thr },
      ...(pf ? [{ key: 'sens_flags', label: '敏感度：离开前沿（假设）', v: (p) => pf[r.front.indexOf(p)].join('；') }] : [])] });
    $('sw-status').textContent = `Pareto ${r.front.length} 点${staleTag(v0)}`;
    $('sw-status').dataset.done = '1';
  } catch (e) { $('sw-status').textContent = '错误：' + e.message; $('sw-status').dataset.done = '1'; }   // 0.85: stale-flag errors too
}

/* ------------------------------------------------------------------ models table */
function renderModels() {
  const head = h('tr', {}, h('th', { class: 'l' }, '模型'), h('th', { class: 'l' }, '系列'), h('th', { class: 'l' }, '来源'),
    h('th', { class: 'l' }, '覆盖'), h('th', { class: 'l' }, '近似之处'), h('th', { class: 'l' }, 'dtype（按发布）'),
    h('th', {}, '参数 B'), h('th', {}, '激活 B'), h('th', {}, 'vs 发布'), h('th', { class: 'l' }, '结构'));
  const NC = 10;
  const rows = [];
  const all = catalogRows();
  for (const g of vendorGroups(all)) {
    const ne = g.items.filter((m) => m.evaluable).length, no = g.items.length - ne;
    rows.push(h('tr', { class: 'grp dom', 'data-vendor': g.key }, h('td', { class: 'l', colspan: NC }, g.label,
      h('span', { class: 'cnt' }, [ne ? `${ne} 个可评估` : null, no ? `${no} 个暂未接入 v2` : null].filter(Boolean).join(' · ')))));
    let fam = null;
    for (const m of g.items) {
      const famCell = h('td', { class: 'l' + (m.family === fam ? ' muted' : '') }, m.family);
      fam = m.family;
      if (!m.evaluable) {
        rows.push(h('tr', { class: 'off', 'data-id': m.id, 'data-domain': m.domain },
          h('td', { class: 'l' }, m.label.replace(/_/g, '_\u200b'), h('div', {}, h('span', { class: 'badge dom' }, OFF_DOMAIN[m.domain])),
            h('div', { class: 'small muted mono' }, m.hf_id || 'github: ' + m.source.replace(/^https:\/\/github\.com\//, '').split('/').slice(0, 2).join('/'))),
          famCell, h('td', { class: 'l' }, '—'), h('td', { class: 'l' }, offBadge(m)),
          h('td', { class: 'wrap small muted' }, `${m.arch_detail}；${OFF_DOMAIN[m.domain]}模型在 core v2 中暂未接入，不能评估${m.reason ? '：' + m.reason : ''}`),
          h('td', { class: 'l' }, '—'), h('td', {}, '—'), h('td', {}, '—'), h('td', {}, '—'), h('td', { class: 'l' }, m.arch)));
        continue;
      }
      const approx = [...(m.coverage_reasons || []), ...(m.vision_params_B && !m.vision ? [`视觉编码器（${num(m.vision_params_B)}B）未建模`] : [])];
      rows.push(h('tr', { class: 'click', 'data-id': m.id, 'data-domain': m.domain, onclick: () => { setModel(m.id); activate('eval'); schedule(); } },
        h('td', { class: 'l' }, m.label, m.domain === 'vlm' ? h('div', {}, h('span', { class: 'badge vlm', title: coverTip(m) }, m.vision ? 'VLM · 含视觉编码器' : 'VLM · 视觉编码器未建模'))
          : DOMAIN_ZH[m.domain] ? h('div', {}, h('span', { class: 'badge dom' }, DOMAIN_ZH[m.domain] + ' · 可评估')) : null,
          h('div', { class: 'small muted mono' }, m.hf_id),
          m.same_as.length ? h('div', { class: 'small muted' }, '同结构：' + m.same_as.map((x) => x.label).join('、')) : null),
        famCell,
        h('td', { class: 'l' }, h('span', { class: 'badge ' + m.provenance }, PROV_ZH[m.provenance])),
        h('td', { class: 'l' }, coverBadge(m)),
        h('td', { class: 'wrap small' }, approx.length ? approx.join('；') : h('span', { class: 'muted' }, '—')),
        h('td', { class: 'l' }, m.dtype), h('td', {}, num(m.params_B)), h('td', {}, num(m.active_B)),
        h('td', {}, (m.param_err * 100).toFixed(2) + '%'), h('td', { class: 'l' }, m.arch)));
    }
  }
  const cnt = (f) => all.filter(f).length;
  put($('models-summary'), `共 ${all.length} 个：可评估 ${cnt((m) => m.evaluable)} 个（LLM ${cnt((m) => m.domain === 'llm')} · VLM ${cnt((m) => m.domain === 'vlm')}`
    + ` · 视频生成 ${cnt((m) => m.evaluable && m.domain === 'gen')} · 蛋白质 ${cnt((m) => m.evaluable && m.domain === 'protein')} · 基因组编码器 ${cnt((m) => m.evaluable && m.domain === 'genomics')}）；`,
    `暂未接入 v2（灰色行，不能评估）${cnt((m) => !m.evaluable)} 个（视频生成 ${cnt((m) => !m.evaluable && m.domain === 'gen')} · 蛋白质 ${cnt((m) => !m.evaluable && m.domain === 'protein')}）。`,
    '分子动力学 / 机器学习力场（MLFF）目录中暂无条目。');
  put($('models-tbl'), h('thead', {}, head), h('tbody', {}, rows));
  put($('models-unlisted'), ...S.unlisted.map((u) => h('li', {}, h('b', {}, u.label), '：', u.reason)));
}


/* ------------------------------------------------------------------ 0.146 design insight */
const INS_COST_ZH = { die: '片上（面积代理）', offdie: '片外 / PHY（不在面积代理内）', none: '无面积项' };
const insX = (x) => (x === null || x === undefined ? '—' : '×' + x.toFixed(3));
async function runInsight() {
  const btn = $('ins-run');
  const v0 = S.ver;
  $('ins-status').textContent = '计算中（每个模型 × 每个旋钮 × prefill + decode）…';
  delete $('ins-status').dataset.done;
  try {
    const ms = $('ins-models').value.split(',').map((x) => x.trim()).filter(Boolean);
    const r = await track(req('insight', '/api/insight', body(ms.length ? { models: ms } : {})));
    if (!r) return;
    S.insight = r;
    S.insMetric = r.default_metric || S.insMetric;
    paintInsMetric(r);
    paintInsight();
    setInsightExport();
    const st = r.slc_temp, tip = (st && st.recommend && st.recommend.some((x) => x.hot_cuts_J_opt))
      ? ' · SLC 85 °C 削减 J 最优' : (st ? ' · 含 SLC 25/85 °C' : '');
    $('ins-status').textContent = `完成 · ${r.domain} · ${r.chip} · ${r.mem_id} · ${r.layout} · batch ${r.serving.batch}${tip}${staleTag(v0)}`;
    $('ins-status').dataset.done = '1';
  } catch (e) {
    $('ins-status').textContent = '错误：' + e.message;
    $('ins-status').dataset.done = '1';
  }
}
/* 0.149: cited density presets per process node — fill the budget densities (still editable), sources on hover */
function initDensityPresets() {
  const sel = $('b-preset'), P = S.cat.density_presets || {};
  for (const [k, v] of Object.entries(P)) sel.appendChild(h('option', { value: k }, v.label));
  sel.addEventListener('change', () => {
    const p = P[sel.value];
    const b = { ...(S.budget || {}) };
    S.presetFilled = S.presetFilled || {};
    if (!p) {                                   // 0.150: back to 「不用预设」 → drop the values a preset filled (unchanged)
      for (const [f, v] of Object.entries(S.presetFilled)) if (b[f] === v) { delete b[f]; const inp = $('b-' + f); if (inp) inp.title = ''; }
      S.presetFilled = {};
      S.budget = b; syncInputs(); $('b-preset-note').textContent = ''; schedule(); return;
    }
    const kept = [], st = {};
    for (const [f, x] of Object.entries(p.fields)) {
      // 0.150: a value the user typed wins — fill only empty fields or ones a preset filled earlier (unchanged since)
      const cur = b[f], mine = cur !== null && cur !== undefined && S.presetFilled[f] !== cur;
      const inp = $('b-' + f);
      if (mine) { kept.push(f); if (inp) inp.title = '你的输入（预设未覆盖）'; continue; }
      b[f] = +x.value.toPrecision(4); S.presetFilled[f] = b[f];
      st[x.status] = (st[x.status] || 0) + 1;
      if (inp) inp.title = `「${x.status}」${x.source}`;
    }
    S.budget = b;
    syncInputs();
    $('b-preset-note').textContent = '已填入：' + Object.entries(st).map(([k, n]) => `${n} 项「${k}」`).join('，') +
      (kept.length ? `；保留你的输入：${kept.join('、')}` : '') + '（悬停各输入框看出处）';
    schedule();
  });
}
/* 0.151: metric buttons follow the report domain; export uses the shared EXP_SCHEMA envelope */
function paintInsMetric(r) {
  const box = $('ins-metric'); if (!box || !r || !r.metrics) return;
  const keys = Object.keys(r.metrics);
  const cur = keys.includes(S.insMetric) ? S.insMetric : (r.default_metric || keys[0]);
  S.insMetric = cur;
  put(box, ...keys.map((k) => {
    const b = h('button', { 'data-v': k }, '按 ' + r.metrics[k].replace(/加速$/, ''));
    if (k === cur) b.classList.add('on');
    b.addEventListener('click', () => { S.insMetric = k; paintInsMetric(r); paintInsight(); });
    return b;
  }));
}
function setInsightExport() {
  const r = S.insight; if (!r) { clearExport('ins'); return; }
  const m = S.insMetric || r.default_metric || 'tpot';
  const lab = (k) => (r.knobs.find((x) => x.key === k) || {}).label || k;
  setExport('ins', {
    kind: 'insight', title: `设计洞察 · ${r.domain} · ${r.metrics[m] || m}`,
    scenario: { chip: r.chip, mem_id: r.mem_id, layout: r.layout, serving: r.serving, models: r.models.map((x) => x.model), domain: r.domain, metric: m },
    cols: [
      { key: 'rank', label: '排名', v: (row) => row._rank },
      { key: 'key', label: '旋钮', v: (row) => row.key },
      { key: 'label', label: '说明', v: (row) => row.label },
      { key: 'score', label: r.metrics[m] || m, v: (row) => row.score[m] },
      { key: 'd_mm2', label: 'Δmm²', v: (row) => row.d_mm2 },
      { key: 'gain_per_mm2', label: '增益/mm²', v: (row) => row.gain_per_mm2[m] },
      { key: 'cost', label: '成本类', v: (row) => row.cost },
      { key: 'inverted', label: '取反', v: (row) => yesNo(row.inverted) },
    ],
    rows: () => r.knobs.slice().sort((a, b) => (b.score[m] || 0) - (a.score[m] || 0)).map((k, i) => ({ ...k, _rank: i + 1 })),
    raw: r,
  });
}
function setInsightPathExport() {
  const r = S.insPath; if (!r) { clearExport('ins-path'); return; }
  setExport('ins-path', {
    kind: 'insight_path', title: `升级路径 · ${r.domain} · ${r.metrics[r.metric] || r.metric}`,
    scenario: { models: Object.keys(r.start), domain: r.domain, metric: r.metric, cost_mode: r.cost_mode, search: r.search, beam: r.beam },
    cols: [
      { key: 'step', label: '步', v: (p) => p.step },
      { key: 'key', label: '旋钮', v: (p) => p.key },
      { key: 'label', label: '说明', v: (p) => p.label },
      { key: 'gain', label: '本步增益', v: (p) => p.gain },
      { key: 'cum_gain', label: '累计增益', v: (p) => p.cum_gain },
      { key: 'cost', label: '本步成本', v: (p) => p.cost },
      { key: 'cost_basis', label: '成本依据', v: (p) => p.cost_basis },
      { key: 'cum_cost', label: '累计成本', v: (p) => p.cum_cost },
      { key: 'gain_per_cost', label: '增益/成本', v: (p) => p.gain_per_cost },
    ],
    rows: () => r.path,
    raw: r,
  });
}
/* 0.152: cited energy presets — fill unset energy fields (idle_W never preset); same precedence as density */
function initEnergyPresets() {
  const sel = $('e-preset'), P = S.cat.energy_presets || {};
  if (!sel) return;
  for (const [k, v] of Object.entries(P)) sel.appendChild(h('option', { value: k }, v.label));
  sel.addEventListener('change', () => {
    const p = P[sel.value];
    const e = { ...(S.energy || {}) };
    S.energyPresetFilled = S.energyPresetFilled || {};
    if (!p) {
      for (const [f, v] of Object.entries(S.energyPresetFilled)) if (e[f] === v) { delete e[f]; const inp = $('e-' + f); if (inp) inp.title = ''; }
      S.energyPresetFilled = {};
      S.energy = e; syncInputs(); $('e-preset-note').textContent = ''; schedule(); return;
    }
    const kept = [], st = {};
    for (const [f, x] of Object.entries(p.fields)) {
      const cur = e[f], mine = cur !== null && cur !== undefined && S.energyPresetFilled[f] !== cur;
      const inp = $('e-' + f);
      if (f === 'pJ_bit_mm_onchip' && e.slc_access_ref_mib != null) { kept.push(f + '（已用 √C 模型）'); continue; }
      if (mine) { kept.push(f); if (inp) inp.title = '你的输入（预设未覆盖）'; continue; }
      e[f] = +x.value.toPrecision(4); S.energyPresetFilled[f] = e[f];
      st[x.status] = (st[x.status] || 0) + 1;
      if (inp) inp.title = `「${x.status}」${x.source}`;
    }
    S.energy = e; syncInputs();
    $('e-preset-note').textContent = '已填入：' + Object.entries(st).map(([k, n]) => `${n} 项「${k}」`).join('，') +
      (kept.length ? `；保留你的输入：${kept.join('、')}` : '') + '（idle_W 不进预设；悬停看出处）';
    schedule();
  });
}
/* 0.153: labelled electricity-rate presets — fill usd_per_kWh only if unset; never a silent default */
function initElectricityPresets(selId = 'b-elec-preset', catKey = 'electricity_presets', fillKey = 'elecPresetFilled') {
  const sel = $(selId), P = S.cat[catKey] || {}, noteId = selId + '-note';
  if (!sel) return;
  for (const [k, v] of Object.entries(P)) sel.appendChild(h('option', { value: k }, v.label));
  sel.addEventListener('change', () => {
    const p = P[sel.value];
    const b = { ...(S.budget || {}) };
    S[fillKey] = S[fillKey] || {};
    if (!p) {
      for (const [f, v] of Object.entries(S[fillKey])) if (b[f] === v) {
        const dv = catKey === 'mc_presets' ? (S.presetFilled || {})[f] : undefined;   // 0.328: back to the density fill
        if (dv !== undefined) b[f] = dv; else delete b[f];
        const inp = $('b-' + f); if (inp) inp.title = '';
      }
      S[fillKey] = {};
      S.budget = b; syncInputs(); $(noteId).textContent = ''; schedule(); return;
    }
    const kept = [], st = {};
    for (const [f, x] of Object.entries(p.fields)) {
      // 0.328: the n5_derived density preset fills mm2_per_hbm_mc — a controller preset may replace that fill
      const byDens = catKey === 'mc_presets' && (S.presetFilled || {})[f] === cur;
      const mine = cur !== null && cur !== undefined && S[fillKey][f] !== cur && !byDens;
      const inp = $('b-' + f);
      if (mine) { kept.push(f); if (inp) inp.title = '你的输入（预设未覆盖）'; continue; }
      b[f] = +x.value.toPrecision(4); S[fillKey][f] = b[f];
      st[x.status] = (st[x.status] || 0) + 1;
      if (inp) inp.title = `「${x.status}」${x.source}`;
    }
    S.budget = b; syncInputs();
    $(noteId).textContent = '已填入：' + Object.entries(st).map(([k, n]) => `${n} 项「${k}」`).join('，') +
      (kept.length ? `；保留你的输入：${kept.join('、')}` : '') + (catKey === 'tco_presets' ? '（卡价 / 摊销需自填；悬停看出处）' : catKey === 'mc_presets' ? '（每 HBM4 栈；HBM3 / 3E × 16/32 通道；悬停看出处）' : '（不静默填电价；悬停看出处）');
    schedule();
  });
}

/* 0.187: worst model's DRAM-byte and energy ratio at min_ok (energy only with an energy table) */
function trafficCell(t) {
  const v = Object.values(t || {});
  if (!v.length) return '—';
  const mx = (k) => { const xs = v.map((e) => e[k]).filter((x) => x != null); return xs.length ? Math.max(...xs) : null; };
  const d = mx('dram_B'), e = mx('J'), ep = mx('J_prefill');
  return `DRAM ×${d != null ? num(d) : '—'}` + (e != null ? ` · 能耗 ×${num(e)}${v.some((x) => x.J_partial) ? '（部分）' : ''}` : '')
    + (ep != null ? ` · prefill ×${num(ep)}` : '');   // 0.188
}

/* 0.275: speech bottleneck panel (/api/insight_speech, core/speech_insight.py) */
const SP_STAGE = { lm: 'LM', speech_card: '语音卡', thinker: 'Thinker', frame: '帧（串行）', encoder: '编码器', pipeline: 'S2ST 全流程（串行）' };   // 0.280 pipeline
function speechInsightRows(r) {
  return (r.rows || []).map((x) => {
    const st = Object.entries(x.stages || {}).map(([k, v]) => `${SP_STAGE[k] || k} ${num(v)}`).join(' · ');
    const unlock = x.realtime ? '—' : (x.slc_GB_needed != null
      ? `${num(x.slc_GB_needed)} GB` + (x.verify ? `（复算 x ${num(x.verify.x)}${x.verify.realtime ? ' ✓' : ' ✗'}）` : '')
      : (x.unlock_note || '—'));
    return h('tr', { style: x.realtime ? '' : 'color:var(--warn)' }, h('td', {}, x.model), h('td', {}, x.kind),
      h('td', {}, SP_STAGE[x.binding] || x.binding), h('td', {}, num(x.x)), h('td', {}, x.realtime ? '是' : '否'),
      h('td', {}, `${num(x.first_audio_s * 1e3)} ms（${x.first_audio_dominant}）`),
      h('td', {}, x.dram_GBps_eff_needed != null ? num(x.dram_GBps_eff_needed) : '—'), h('td', {}, unlock),
      h('td', { class: 'small muted' }, st), ...(r.rows.some((y) => y.dispatch) ? [h('td', { class: 'small' }, speechDispCell(x.dispatch))] : []));
  });
}
/* 0.283: per-op dispatch sensitivity — x(u) = x(0) + n·u (core/speech_insight._dispatch_row) */
function speechDispCell(d) {
  if (!d) return '—';
  const ops = Object.values(d.ops_per_audio_s || {}).reduce((a, b) => Math.max(a, b), 0);
  const rt = d.us_rt == null ? '∞' : (d.us_rt === 0 ? '理想下已不实时' : `${num(d.us_rt)} µs/op`);
  return `实时临界 ${rt} · 调度主导 > ${d.us_eq == null ? '—' : num(d.us_eq) + ' µs/op'} · ${num(ops)} op/音频秒`
    + ` · x@trace ${num(d.x_at.trace)} / host ${num(d.x_at.host)} · 首音频 +${num(d.first_audio_ms_per_us)} ms/(µs/op)`;
}
async function runInsightSpeech() {
  const v0 = S.ver;      // 0.285: an edit during the run tags the result stale (invalidate tags it afterwards)
  $('ins-sp-status').textContent = '计算中（每个语音模型 batch 1）…';
  delete $('ins-sp-status').dataset.done;
  try {
    const a = Number($('ins-sp-audio').value) || 10;
    const r = await track(req('insight_speech', '/api/insight_speech', body({ audio_s: a, verify: $('ins-sp-verify').checked, dispatch: $('ins-sp-disp').checked })));
    if (!r) return;
    const miss = (r.rows || []).filter((x) => !x.realtime);
    $('ins-sp-summary').textContent = `${r.chip} · ${r.mem_id} · 有效 DRAM ${num(r.dram_GBps_eff)} GB/s · batch ${r.batch} · ${num(r.audio_s)} s 音频`
      + ` · ${miss.length}/${(r.rows || []).length} 个模型达不到实时` + (r.method ? ' · ' + r.method : '');
    put($('ins-sp-tbl'), h('thead', {}, h('tr', {},
      ['模型', '类型', '瓶颈阶段', 'x（忙碌秒/音频秒）', '实时', '首音频 / 首 token（主导）', '所需有效带宽 GB/s', '或 SLC 钉住', '各阶段 x',
        ...((r.rows || []).some((y) => y.dispatch) ? ['op 调度敏感度（每 op 延迟 u）'] : [])]
        .map((x) => h('th', {}, x)))), h('tbody', {}, speechInsightRows(r)));
    $('ins-sp-status').textContent = `完成 · ${(r.rows || []).length} 模型${staleTag(v0)}`;
    $('ins-sp-status').dataset.done = '1';
  } catch (e) {
    $('ins-sp-status').textContent = '错误：' + e.message;
    $('ins-sp-status').dataset.done = '1';
  }
}

/* 0.284: LLM decode per-op dispatch sensitivity (/api/insight_dispatch, core/dispatch_insight.py) */
async function runInsightDispatch() {
  const v0 = S.ver;
  $('ins-dp-status').textContent = '计算中…';
  delete $('ins-dp-status').dataset.done;
  try {
    const models = $('ins-dp-models').value.split(/[\s,]+/).filter(Boolean);
    const batches = $('ins-dp-batches').value.split(/[\s,]+/).filter(Boolean).map(Number);
    const r = await track(req('insight_dispatch', '/api/insight_dispatch', body({ models, batches })));
    if (!r) return;
    $('ins-dp-summary').textContent = `${r.chip} · ${r.mem_id} · ctx ${r.ctx} · 芯片当前派发 ${r.chip_dispatch} · ${r.method}`;
    const rows = (r.rows || []).map((x) => h('tr', { style: x.us_10 != null && x.us_10 < r.us_at.host ? 'color:var(--warn)' : '' },
      h('td', {}, x.model), h('td', {}, String(x.batch)), h('td', {}, num(x.tpot_ms)), h('td', {}, x.bound + (x.fits ? '' : ' ✗放不下')),
      h('td', {}, num(x.ops_per_step)), h('td', {}, num(x.ops_per_token)), h('td', {}, x.us_10 != null ? num(x.us_10) : '—'),
      h('td', {}, x.us_eq != null ? num(x.us_eq) : '—'),
      ...['trace', 'static', 'host'].map((m) => h('td', {}, `${num(x.tpot_ms_at[m])}（×${num(x.slowdown_at[m])}）`))));
    put($('ins-dp-tbl'), h('thead', {}, h('tr', {}, ['模型', 'batch', 'TPOT ms（理想）', '瓶颈', 'op / 步', 'op / token',
      'TPOT +10 % 的 µs/op', '派发 = 其余时间的 µs/op', `trace ${r.us_at.trace} µs`, `static ${r.us_at.static} µs/步`, `host ${r.us_at.host} µs`]
      .map((x) => h('th', {}, x)))), h('tbody', {}, ...rows));
    $('ins-dp-status').textContent = `完成 · ${(r.rows || []).length} 行${staleTag(v0)}`;
    $('ins-dp-status').dataset.done = '1';
  } catch (e) {
    $('ins-dp-status').textContent = '错误：' + e.message;
    $('ins-dp-status').dataset.done = '1';
  }
}

/* 0.529: Vector ALU and SFU sizing (/api/insight_vec, core/vec_insight.py). Text goes through h() / textContent. */
const VEC_FAMILIES = ['norm', 'mlp_mul', 'act', 'softmax', 'rope', 'quant_cast', 'other'];
function vecFamLabel(name) {
  const zh = {
    norm: '归一化', mlp_mul: 'MLP 逐元乘', act: '激活', softmax: 'softmax',
    rope: 'RoPE', quant_cast: '量化 / 转换', other: '其他',
  };
  return Object.prototype.hasOwnProperty.call(zh, name) ? zh[name] : String(name == null ? '—' : name);
}
function vecKneeText(knee) {
  const basis = knee.ratio_basis === 'sfu_per_cycle' ? '基线 SFU'
    : (knee.ratio_basis === 'lanes' || knee.ratio_basis === 'vector_lanes' ? '基线 lane' : (knee.ratio_basis || '基线'));
  return num(knee.gops) + ' GOPS · ' + num(knee.ratio) + '× ' + basis
    + ' · 步 ' + num(knee.step_ms) + ' ms · 目标 ' + num(knee.target_ms) + ' ms';
}
function vecKneeCard(label, knee, unit) {
  if (!knee) return kpi(label, '—', '无拐点（地板已在带宽内，或有限吞吐达不到）');
  return kpi(label, num(knee.per_cycle) + ' ' + unit, vecKneeText(knee));
}
function vecBoundCard(bound) {
  const known = typeof bound === 'string' && Object.prototype.hasOwnProperty.call(BOUND_ZH, bound);
  return h('div', { class: 'kpi' + (bound === 'VECTOR' ? ' warn' : '') },
    h('div', { class: 'l' }, '瓶颈'),
    h('div', { class: 'v' }, known ? boundTag(bound) : (bound || '—')),
    h('div', { class: 's' }, known ? BOUND_ZH[bound] : ''));
}
function vecPhaseNote(phases) {
  if (!phases) return '';
  const bits = [];
  for (const name of ['prefill', 'decode']) {
    const ph = phases[name];
    if (!ph) continue;
    if (ph.error) { bits.push(name + '：' + ph.error); continue; }
    bits.push(name + ' 步 ' + num(ph.step_ms) + ' ms · 向量 ' + num(ph.vec_overhead_pct) + '%'
      + (ph.vec_critical ? ' 关键' : '') + ' · SFU ' + num(ph.sfu_overhead_pct) + '%'
      + (ph.sfu_critical ? ' 关键' : '') + ' · 主导 ' + (ph.dominant_family || '—')
      + ' · +10% 向量 ' + num(ph.vec_10pct_gops) + ' GOPS（' + num(ph.vec_10pct_ratio) + '×）'
      + ' · SFU ' + num(ph.sfu_10pct_gops) + ' GOPS（' + num(ph.sfu_10pct_ratio) + '×）');
  }
  return bits.join(' · ');
}
function vecFamilyTable(bd) {
  const fams = bd.families || {};
  const base = bd.baseline || {};
  const lanes = base.vector_lanes;
  const sfuRate = base.sfu_per_cycle;
  const body = VEC_FAMILIES.map((name) => {
    const fam = fams[name] || {};
    return { name, fam };
  });
  let total = 0;
  for (const item of body) total += Number(item.fam.cycles) || 0;
  const cycles = (ops, rate) => (ops == null || !(rate > 0) ? null : ops / rate);
  return [h('thead', {}, h('tr', {},
    ['算子族', 'op 数', '元素（向量 / SFU）', '向量周期', 'SFU 周期', '占比'].map((x, i) => h('th', { class: i ? '' : 'l' }, x)))),
  h('tbody', {}, body.map((item) => {
    const fam = item.fam;
    return h('tr', { class: item.name === bd.dominant_family ? 'dom' : null },
      h('td', { class: 'l', title: item.name }, vecFamLabel(item.name) + (item.name === bd.dominant_family ? ' ←主导' : '')),
      h('td', {}, num(fam.count)),
      h('td', { title: num(fam.vec_ms) + ' ms' }, num(fam.vec_ops) + ' / ' + num(fam.sfu_ops)),
      h('td', { title: '向量元素 / 基线 lane' }, num(cycles(fam.vec_ops, lanes))),
      h('td', { title: sfuRate > 0 ? 'SFU 元素 / 基线 SFU/周期' : '芯片未单独设置 SFU' }, num(cycles(fam.sfu_ops, sfuRate))),
      h('td', {}, pct(total ? fam.cycles / total : 0)));
  }))];
}
function vecScaleLabel(scale) {
  const zh = { 0.0625: '1/16×', 0.125: '1/8×', 0.25: '1/4×', 0.5: '1/2×', 1: '1×', 2: '2×', 4: '4×' };
  if (scale == null) return '∞';
  return Object.prototype.hasOwnProperty.call(zh, scale) ? zh[scale] : (num(scale) + '×');
}
function vecList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function vecScaleOf(pt) {
  return pt ? pt.scale : null;
}
function vecLane(pt) {
  if (!pt) return '—';
  if (pt.limit) return '∞';
  return num(pt.per_cycle);
}
function vecGops(pt) {
  if (!pt) return '—';
  if (pt.limit) return '—';
  return num(pt.gops);
}
function vecStep(pt) {
  if (!pt) return '—';
  return num(pt.step_ms);
}
function vecOnKnee(knee, pt) {
  if (!knee || !pt || pt.limit || !isFinite(pt.per_cycle) || !isFinite(knee.per_cycle)) return false;
  return Math.abs(pt.per_cycle - knee.per_cycle) <= 1e-6 * Math.max(1, Math.abs(knee.per_cycle));
}
function vecSweepMarks(sz, pt, other) {
  const marks = [];
  const scale = vecScaleOf(pt) != null ? vecScaleOf(pt) : vecScaleOf(other);
  if (scale === 1) marks.push('基线');
  if ((pt && pt.limit) || (other && other.limit)) marks.push('地板');
  if (vecOnKnee(sz.vec_10pct, pt)) marks.push('向量 +10%');
  if (vecOnKnee(sz.vec_5pct, pt)) marks.push('向量 +5%');
  if (vecOnKnee(sz.sfu_10pct, other)) marks.push('SFU +10%');
  if (vecOnKnee(sz.sfu_5pct, other)) marks.push('SFU +5%');
  return marks;
}
function vecSweepChart(sz) {
  const finite = (rows) => vecList(rows).filter((pt) => pt && pt.scale != null && !pt.limit && pt.scale > 0);
  const vec = finite(sz.vec_sweep);
  const sfu = finite(sz.sfu_sweep);
  if (!vec.length && !sfu.length) return h('div', { class: 'empty' }, '无扫描数据');
  const scales = (vec.length ? vec : sfu).map((pt) => pt.scale);
  const W = 760, H = 280, P = { l: 64, r: 16, t: 28, b: 42 };
  let lo = Math.log2(scales[0]), hi = Math.log2(scales[scales.length - 1]);
  for (const knee of [sz.vec_5pct, sz.vec_10pct, sz.sfu_5pct, sz.sfu_10pct]) {
    if (knee && knee.ratio > 0) {
      const g = Math.log2(knee.ratio);
      if (g > lo - 1 && g < hi + 1) { lo = Math.min(lo, g); hi = Math.max(hi, g); }
    }
  }
  const span = (hi - lo) || 1;
  const ys = vec.concat(sfu).map((pt) => pt.step_ms).filter((v) => isFinite(v));
  const y1 = (Math.max(...ys, 0) * 1.12) || 1;
  const Xof = (scale) => P.l + ((Math.log2(scale) - lo) / span) * (W - P.l - P.r);
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, y1)) / y1) * (H - P.t - P.b);
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, txt) => {
    const node = document.createElementNS(ns, tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (txt !== undefined) node.textContent = txt;
    return node;
  };
  const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img' });
  svg.append(el('title', {}, '向量 ALU 与 SFU 吞吐扫描'));
  svg.append(el('text', { x: P.l, y: 14, fill: '#34d399', 'font-size': 11 }, '向量 ALU'));
  svg.append(el('text', { x: P.l + 64, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'SFU'));
  svg.append(el('text', { x: P.l + 104, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄圈 基线'));
  svg.append(el('text', { x: P.l + 172, y: 14, fill: '#93c5fd', 'font-size': 11 }, '蓝圈 +10%'));
  svg.append(el('text', { x: P.l + 250, y: 14, fill: '#c4b5fd', 'font-size': 11 }, '紫圈 +5%'));
  svg.append(el('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yv = (y1 * i) / 4;
    svg.append(el('line', { x1: P.l, x2: W - P.r, y1: Y(yv), y2: Y(yv), stroke: '#1f2b3b' }));
    svg.append(el('text', { x: P.l - 6, y: Y(yv) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yv)));
  }
  for (const [ms, color] of [[sz.limit_vec_ms, '#34d399'], [sz.limit_sfu_ms, '#f59e0b']]) {
    if (!(ms > 0) || ms > y1) continue;
    svg.append(el('line', { x1: P.l, x2: W - P.r, y1: Y(ms), y2: Y(ms), stroke: color, 'stroke-dasharray': '2 4', 'stroke-width': 1 }));
  }
  if (scales.some((scale) => scale === 1)) {
    const x0 = Xof(1);
    svg.append(el('line', { x1: x0, y1: P.t, x2: x0, y2: H - P.b, stroke: '#fbbf24', 'stroke-dasharray': '3 3', 'stroke-width': 1 }));
  }
  const drawSeries = (rows, color) => {
    const pts = rows.filter((pt) => pt.scale > 0 && isFinite(pt.step_ms));
    if (pts.length > 1) {
      svg.append(el('polyline', {
        points: pts.map((pt) => Xof(pt.scale) + ',' + Y(pt.step_ms)).join(' '),
        fill: 'none', stroke: color, 'stroke-width': 2,
      }));
    }
    for (const pt of pts) {
      const atBase = pt.scale === 1;
      const c = el('circle', {
        cx: Xof(pt.scale), cy: Y(pt.step_ms), r: atBase ? 6 : 3.5,
        fill: color, stroke: atBase ? '#fbbf24' : 'none', 'stroke-width': atBase ? 2 : 0,
      });
      c.append(el('title', {}, vecScaleLabel(pt.scale) + ' · ' + num(pt.per_cycle) + ' · ' + num(pt.gops) + ' GOPS · ' + num(pt.step_ms) + ' ms'));
      svg.append(c);
    }
  };
  drawSeries(vec, '#34d399');
  drawSeries(sfu, '#f59e0b');
  let labelN = 0;
  for (const [knee, color, lab] of [[sz.vec_10pct, '#93c5fd', '向量 +10%'], [sz.vec_5pct, '#c4b5fd', '向量 +5%'],
    [sz.sfu_10pct, '#93c5fd', 'SFU +10%'], [sz.sfu_5pct, '#c4b5fd', 'SFU +5%']]) {
    if (!knee || !(knee.ratio > 0) || !isFinite(knee.step_ms)) continue;
    const t = (Math.log2(knee.ratio) - lo) / span;
    if (t < -0.02 || t > 1.02) continue;
    const x = P.l + t * (W - P.l - P.r);
    const y = Y(knee.step_ms);
    const c = el('circle', { cx: x, cy: y, r: 6, fill: 'none', stroke: color, 'stroke-width': 2 });
    c.append(el('title', {}, lab + ' · ' + num(knee.per_cycle) + ' · ' + num(knee.gops) + ' GOPS · ' + num(knee.ratio) + '× '
      + (knee.ratio_basis || '') + ' · 步 ' + num(knee.step_ms) + ' ms · 上限 ' + num(knee.limit_ms) + ' ms · ' + num(knee.pct) + '%'));
    svg.append(c);
    svg.append(el('text', { x, y: Math.max(24, y - 8 - (labelN % 2) * 11), 'text-anchor': 'middle', fill: color, 'font-size': 10 }, lab));
    labelN += 1;
  }
  for (const scale of scales) {
    svg.append(el('text', { x: Xof(scale), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, vecScaleLabel(scale)));
  }
  svg.append(el('text', { x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, '相对基线的吞吐（纵轴：步时延 ms）'));
  return svg;
}
function vecSweepTable(sz) {
  const vec = vecList(sz.vec_sweep);
  const sfu = vecList(sz.sfu_sweep);
  const n = Math.max(vec.length, sfu.length);
  const rows = [];
  for (let i = 0; i < n; i++) {
    const pt = vec[i] || null;
    const other = sfu[i] || null;
    const scale = vecScaleOf(pt) != null ? vecScaleOf(pt) : vecScaleOf(other);
    const marks = vecSweepMarks(sz, pt, other);
    const kneeish = marks.some((m) => m.indexOf('+') >= 0);
    const cls = [scale === 1 ? 'best' : '', kneeish ? 'knee' : ''].filter(Boolean).join(' ');
    rows.push(h('tr', { class: cls || null },
      h('td', { class: 'l' }, vecScaleLabel(scale)),
      h('td', {}, vecLane(pt)), h('td', {}, vecGops(pt)), h('td', {}, vecStep(pt)),
      h('td', {}, vecLane(other)), h('td', {}, vecGops(other)), h('td', {}, vecStep(other)),
      h('td', { class: 'l' }, marks.join(' · ') || '—')));
  }
  return [h('thead', {}, h('tr', {},
    ['倍率', '向量 lane', '向量 GOPS', '向量步 ms', 'SFU/周期', 'SFU GOPS', 'SFU 步 ms', '标记'].map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, rows)];
}
async function runInsightVec() {
  const v0 = S.ver;
  $('ins-vec-status').textContent = '计算中（向量 ALU 与 SFU 吞吐扫描）…';
  delete $('ins-vec-status').dataset.done;
  try {
    const phases = $('ins-vec-phases').checked;
    const r = await track(req('insight_vec', '/api/insight_vec', body({ phases })));
    if (!r) return;
    const bd = r.breakdown || {};
    const sz = r.sizing || {};
    const base = bd.baseline || {};
    const critZh = { both: '向量与 SFU', vector: '向量 ALU', sfu: 'SFU', neither: '都不是' };
    const crit = Object.prototype.hasOwnProperty.call(critZh, bd.critical_path) ? critZh[bd.critical_path] : (bd.critical_path || '—');
    const sfuTxt = base.sfu_per_cycle == null ? 'SFU 未单独设置'
      : (num(base.sfu_per_cycle) + ' SFU/周期 · ' + num(base.sfu_gops) + ' GOPS');
    const bits = [
      (r.model || '—') + ' · ' + (r.phase || '—'),
      num(base.freq_ghz) + ' GHz',
      num(base.vector_lanes) + ' lane · ' + num(base.vector_gops) + ' GOPS',
      sfuTxt,
      '关键路径 ' + crit,
    ];
    const phaseNote = vecPhaseNote(r.phases);
    if (phaseNote) bits.push(phaseNote);
    $('ins-vec-summary').textContent = bits.join(' · ');
    put($('ins-vec-kpis'),
      kpi('当前步时延', num(bd.step_ms) + ' ms', (r.phase || '—') + ' · 去掉向量 ' + num(bd.step_no_vec_ms) + ' ms'),
      vecBoundCard(bd.bound),
      kpi('主导算子族', vecFamLabel(bd.dominant_family), bd.dominant_family || '—'),
      kpi('向量 ALU 开销', num(bd.vec_overhead_pct) + '%', bd.vec_critical ? '在关键路径上' : '不在关键路径上', bd.vec_critical ? 'warn' : ''),
      kpi('SFU 开销', num(bd.sfu_overhead_pct) + '%',
        (bd.sfu_critical ? '在关键路径上' : '不在关键路径上') + ' · 去掉 SFU ' + num(bd.step_no_sfu_ms) + ' ms',
        bd.sfu_critical ? 'warn' : ''),
      vecKneeCard('向量 ALU +5%', sz.vec_5pct, 'lane'),
      vecKneeCard('向量 ALU +10%', sz.vec_10pct, 'lane'),
      vecKneeCard('SFU +5%', sz.sfu_5pct, 'SFU/周期'),
      vecKneeCard('SFU +10%', sz.sfu_10pct, 'SFU/周期'),
      kpi('向量 ALU 地板', r.vec_floor_phase || '—', r.phases ? 'prefill / decode 中 +10% 拐点更大者' : '未比较另一阶段'),
      kpi('SFU 地板', r.sfu_floor_phase || '—', r.phases ? 'prefill / decode 中 +10% 拐点更大者' : '未比较另一阶段'));
    put($('ins-vec-tbl'), vecFamilyTable(bd));
    put($('ins-vec-chart'), vecSweepChart(sz));
    put($('ins-vec-sweep'), vecSweepTable(sz));
    $('ins-vec-status').textContent = '完成 · ' + (r.model || '—') + ' · ' + (r.phase || '—') + staleTag(v0);
    $('ins-vec-status').dataset.done = '1';
  } catch (e) {
    $('ins-vec-status').textContent = '错误：' + e.message;
    $('ins-vec-status').dataset.done = '1';
  }
}

/* 0.533: KV-cache and context extension (/api/insight_kv, core/kv_insight.py). Text goes through h() / textContent. */
const KV_DTYPES = ['bf16', 'fp16', 'fp8', 'int8', 'int4'];
function kvInt(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return Math.round(Number(n)).toLocaleString('en-US');
}
function kvCrossText(n) {
  if (n === null || n === undefined) return '未在 max_ctx 内交叉';
  return kvInt(n);
}
function kvFitsText(ok) {
  if (ok === true) return '放下';
  if (ok === false) return '放不下';
  return '—';
}
function kvLimitLabel(kind) {
  const zh = { memory: '显存', model_max_ctx: '模型 max_ctx', search_cap: '搜索上限', serving_max: '服务上限' };
  if (typeof kind !== 'string' || !Object.prototype.hasOwnProperty.call(zh, kind)) return kind ? String(kind) : '—';
  return zh[kind];
}
function kvStateNote(mem) {
  const n = Number(mem.state_bytes_per_seq);
  if (!(n > 0)) return '';
  return '循环 / SSM ' + num(n) + ' B/序列';
}
function kvList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function kvDtypeTable(rows, base) {
  const list = kvList(rows).slice().sort((a, b) => {
    const ia = KV_DTYPES.indexOf(a && a.kv_dtype);
    const ib = KV_DTYPES.indexOf(b && b.kv_dtype);
    return (ia < 0 ? KV_DTYPES.length : ia) - (ib < 0 ? KV_DTYPES.length : ib);
  });
  const body = list.map((row) => {
    const on = row.kv_dtype === base;
    return h('tr', { class: on ? 'best' : null },
      h('td', { class: 'l', title: on ? '当前场景的 KV 精度' : row.kv_dtype }, (row.kv_dtype || '—') + (on ? ' ←当前' : '')),
      h('td', {}, num(row.kv_gb)),
      h('td', {}, kvFitsText(row.fits)),
      h('td', {}, num(row.step_ms)),
      h('td', {}, num(row.tok_per_s)),
      h('td', {}, row.speedup_vs_baseline == null ? '—' : (num(row.speedup_vs_baseline) + '×')),
      h('td', {}, kvInt(row.max_ctx_at_batch)),
      h('td', {}, kvInt(row.max_batch_at_ctx)),
      h('td', {}, kvCrossText(row.kv_crossover_ctx)));
  });
  return [h('thead', {}, h('tr', {},
    ['KV 精度', 'KV GiB', '放下', 'decode 步 ms', 'tok/s', '相对基线', '该 batch 最大上下文', '该上下文最大 batch', 'KV 交叉']
      .map((x, i) => h('th', { class: i ? '' : 'l' }, x)))),
  h('tbody', {}, body)];
}
function kvPointClass(pt, cross) {
  const bits = [];
  if (cross != null && pt.ctx === cross) bits.push('cross');
  if (pt.fits === false) bits.push('oom');
  if (pt.exceeds_model_max_ctx) bits.push('over');
  return bits.join(' ') || null;
}
function kvPointMarks(pt, cross) {
  const marks = [];
  if (cross != null && pt.ctx === cross) marks.push('交叉');
  if (pt.fits === false) marks.push('放不下');
  if (pt.exceeds_model_max_ctx) marks.push('超过 max_ctx');
  return marks.join(' · ') || '—';
}
function kvCtxTable(rows, cross) {
  const list = kvList(rows);
  const body = list.map((pt) => h('tr', { class: kvPointClass(pt, cross) },
    h('td', { class: 'l' }, kvInt(pt.ctx)),
    h('td', {}, kvFitsText(pt.fits)),
    h('td', {}, pt.exceeds_model_max_ctx ? '是' : '否'),
    h('td', {}, num(pt.kv_gb)),
    h('td', {}, num(pt.total_gb)),
    h('td', {}, num(pt.step_ms)),
    h('td', {}, num(pt.tok_per_s)),
    h('td', {}, pt.bound || '—'),
    h('td', {}, num(pt.kv_share_of_traffic_pct) + '%'),
    h('td', { class: 'l' }, kvPointMarks(pt, cross))));
  return [h('thead', {}, h('tr', {},
    ['上下文', '放下', '超过 max_ctx', 'KV GiB', '合计 GiB', 'decode 步 ms', 'tok/s', '瓶颈', 'KV 流量占比', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 9 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function kvCtxChart(rows, cross) {
  const pts = kvList(rows).filter((pt) => pt && isFinite(pt.ctx) && pt.ctx > 0 && isFinite(pt.step_ms));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const ctxs = pts.map((pt) => pt.ctx);
  const W = 760, H = 292, P = { l: 64, r: 52, t: 28, b: 46 };
  let lo = Math.log2(Math.min.apply(null, ctxs));
  let hi = Math.log2(Math.max.apply(null, ctxs));
  if (cross > 0 && isFinite(cross)) {
    const g = Math.log2(cross);
    if (g > lo - 1 && g < hi + 1) { lo = Math.min(lo, g); hi = Math.max(hi, g); }
  }
  const span = (hi - lo) || 1;
  const steps = pts.map((pt) => pt.step_ms).filter((v) => isFinite(v));
  const shares = pts.map((pt) => pt.kv_share_of_traffic_pct).filter((v) => isFinite(v));
  const yStep = (Math.max.apply(null, steps.concat([0])) * 1.12) || 1;
  const yShare = Math.max(100, (Math.max.apply(null, shares.concat([0])) * 1.05) || 1);
  const Xof = (ctx) => P.l + ((Math.log2(ctx) - lo) / span) * (W - P.l - P.r);
  const Ys = (v) => H - P.b - (Math.max(0, Math.min(v, yStep)) / yStep) * (H - P.t - P.b);
  const Yp = (v) => H - P.b - (Math.max(0, Math.min(v, yShare)) / yShare) * (H - P.t - P.b);
  const ns = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs, txt) => {
    const node = document.createElementNS(ns, tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (txt !== undefined) node.textContent = txt;
    return node;
  };
  const svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img' });
  svg.append(el('title', {}, '上下文扩展：decode 步时延与 KV 流量占比'));
  svg.append(el('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '步时延 ms'));
  svg.append(el('text', { x: P.l + 72, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'KV 流量占比'));
  svg.append(el('text', { x: P.l + 156, y: 14, fill: '#f87171', 'font-size': 11 }, '红圈 放不下'));
  svg.append(el('text', { x: P.l + 236, y: 14, fill: '#8fa3b8', 'font-size': 11 }, '灰叉 超过 max_ctx'));
  if (cross > 0 && isFinite(cross)) {
    svg.append(el('text', { x: P.l + 348, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄线 交叉'));
  }
  svg.append(el('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(el('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yStep * i) / 4;
    const yp = (yShare * i) / 4;
    svg.append(el('line', { x1: P.l, x2: W - P.r, y1: Ys(ys), y2: Ys(ys), stroke: '#1f2b3b' }));
    svg.append(el('text', { x: P.l - 6, y: Ys(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
    svg.append(el('text', { x: W - P.r + 6, y: Yp(yp) + 4, fill: '#f59e0b', 'font-size': 11 }, num(yp)));
  }
  const ordered = pts.slice().sort((a, b) => a.ctx - b.ctx);
  if (ordered.length > 1) {
    svg.append(el('polyline', {
      points: ordered.map((pt) => Xof(pt.ctx) + ',' + Ys(pt.step_ms)).join(' '),
      fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
    }));
    svg.append(el('polyline', {
      points: ordered.map((pt) => Xof(pt.ctx) + ',' + Yp(pt.kv_share_of_traffic_pct)).join(' '),
      fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
    }));
  }
  for (const pt of ordered) {
    const x = Xof(pt.ctx);
    const y = Ys(pt.step_ms);
    const oom = pt.fits === false;
    const over = !!pt.exceeds_model_max_ctx;
    const tip = 'ctx ' + num(pt.ctx) + ' · 步 ' + num(pt.step_ms) + ' ms · KV 流量 ' + num(pt.kv_share_of_traffic_pct) + '%'
      + (oom ? ' · 放不下' : '') + (over ? ' · 超过 max_ctx' : '');
    let mark;
    if (over) {
      const d = 4.5;
      mark = el('path', {
        d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
          + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
        fill: 'none', stroke: oom ? '#f87171' : '#8fa3b8', 'stroke-width': 1.6,
      });
    } else if (oom) {
      mark = el('circle', { cx: x, cy: y, r: 5, fill: 'none', stroke: '#f87171', 'stroke-width': 2 });
    } else {
      mark = el('circle', { cx: x, cy: y, r: 3.5, fill: '#3d9cf0' });
    }
    const share = el('circle', {
      cx: x, cy: Yp(pt.kv_share_of_traffic_pct), r: 3,
      fill: over || oom ? 'none' : '#f59e0b',
      stroke: oom ? '#f87171' : (over ? '#8fa3b8' : 'none'),
      'stroke-width': oom || over ? 1.5 : 0,
    });
    mark.append(el('title', {}, tip));
    share.append(el('title', {}, tip));
    svg.append(mark);
    svg.append(share);
  }
  if (cross > 0 && isFinite(cross)) {
    const t = (Math.log2(cross) - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(el('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#fbbf24', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
      svg.append(el('text', {
        x: x + 6, y: P.t + 12, 'text-anchor': 'start', fill: '#fbbf24', 'font-size': 10,
      }, '交叉 ' + kvInt(cross)));
    }
  }
  const seen = {};
  for (const ctx of ctxs.slice().sort((a, b) => a - b)) {
    if (seen[ctx]) continue;
    seen[ctx] = true;
    svg.append(el('text', {
      x: Xof(ctx), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 10,
    }, kvInt(ctx)));
  }
  svg.append(el('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '上下文长度（对数；左轴步时延 ms，右轴 KV 占 DRAM 流量 %）'));
  return svg;
}
async function runInsightKv() {
  const v0 = S.ver;
  $('ins-kv-status').textContent = '计算中（KV 与上下文扫描）…';
  delete $('ins-kv-status').dataset.done;
  try {
    const r = await track(req('insight_kv', '/api/insight_kv', body()));
    if (!r) return;
    const mem = r.memory || {};
    const dec = r.decode || {};
    const stateNote = kvStateNote(mem);
    const bits = [
      (r.model || '—') + ' · ' + (r.phase || '—'),
      '请求 ' + (r.requested_phase || '—'),
      'batch ' + kvInt(r.batch) + ' · ctx ' + kvInt(r.ctx),
      'KV ' + (r.kv_dtype || '—'),
      '模型 max_ctx ' + kvInt(r.model_max_ctx),
      '评估 ' + kvInt(r.evals) + ' 次',
    ];
    $('ins-kv-summary').textContent = bits.join(' · ');
    put($('ins-kv-kpis'),
      kpi('每 token KV', num(mem.kv_bytes_per_tok) + ' B', stateNote || 'B/token'),
      kpi('显存', num(mem.total_gb) + ' / ' + num(mem.mem_cap_gb) + ' GiB',
        '权重 ' + num(mem.weights_gb) + ' · KV ' + num(mem.kv_gb) + ' · 状态 ' + num(mem.state_gb)
        + ' · 激活 ' + num(mem.act_gb) + ' · 预留 ' + num(mem.reserve_gb)
        + ' · 余量 ' + num(mem.headroom_gb) + ' · KV 占 ' + num(mem.kv_share_of_mem_pct) + '%',
        mem.fits ? '' : 'warn'),
      kpi('decode 步', num(dec.step_ms) + ' ms', num(dec.tok_per_s) + ' tok/s · ' + (dec.bound || '—')),
      kpi('KV 流量', num(dec.kv_share_of_traffic_pct) + '%',
        'KV ' + num(dec.kv_traffic_gb) + ' · 权重 ' + num(dec.weight_traffic_gb) + ' · 状态 ' + num(dec.state_traffic_gb) + ' GiB'),
      kpi('该 batch 最大上下文', kvInt(r.max_ctx_at_batch), kvLimitLabel(r.max_ctx_bounded_by)),
      kpi('该上下文最大 batch', kvInt(r.max_batch_at_ctx), kvLimitLabel(r.max_batch_bounded_by)),
      kpi('KV 交叉上下文', kvCrossText(r.kv_crossover_ctx),
        r.kv_crossover_ctx == null ? 'decode KV 流量未赶上权重' : 'KV 流量赶上权重的最短上下文'));
    put($('ins-kv-tbl'), kvDtypeTable(r.kv_dtype_sweep, r.kv_dtype));
    put($('ins-kv-chart'), kvCtxChart(r.ctx_sweep, r.kv_crossover_ctx));
    put($('ins-kv-sweep'), kvCtxTable(r.ctx_sweep, r.kv_crossover_ctx));
    $('ins-kv-status').textContent = '完成 · ' + (r.model || '—') + ' · ' + (r.phase || '—') + staleTag(v0);
    $('ins-kv-status').dataset.done = '1';
  } catch (e) {
    $('ins-kv-status').textContent = '错误：' + e.message;
    $('ins-kv-status').dataset.done = '1';
  }
}

/* 0.537: TP/PP/EP scaling and scale-up bandwidth (/api/insight_parallel, core/parallel_insight.py).
   Text goes through h() / textContent. The insight_parallel channel aborts the previous run. */
function parIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function parList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function parJoin(xs) {
  const list = parList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function parScaleText(scale) {
  const zh = { 0.25: '0.25×', 0.5: '0.5×', 1: '1×', 2: '2×', 4: '4×' };
  if (Object.prototype.hasOwnProperty.call(zh, scale)) return zh[scale];
  return num(scale) + '×';
}
function parBound(name) {
  if (!name) return '—';
  if (Object.prototype.hasOwnProperty.call(BOUND_ZH, name)) return boundTag(name);
  return String(name);
}
function parSameTopo(a, b) {
  return !!(a && b && a.tp === b.tp && a.pp === b.pp && a.ep === b.ep);
}
function parRowClass(row, onTpot, onThr, onFront) {
  const bits = [];
  if (row.error) bits.push('err');
  else if (row.oom || row.feasible === false) bits.push('oom');
  if (onFront) bits.push('pareto');
  if (onTpot || onThr) bits.push('best');
  return bits.join(' ') || null;
}
function parMarks(row, onTpot, onThr, onFront) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else if (row.error) marks.push('错误');
  else if (row.oom) marks.push('放不下');
  else marks.push('不可行');
  if (row.reason) marks.push(String(row.reason));
  if (onTpot) marks.push('最优 TPOT');
  if (onThr) marks.push('最优吞吐');
  if (onFront) marks.push('Pareto');
  return marks;
}
function parSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function parCross(x, y, color) {
  const d = 4.5;
  return parSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function parTopoTable(rows, front, tpot, thr) {
  const body = parList(rows).map((row) => {
    const onTpot = parSameTopo(tpot, row);
    const onThr = parSameTopo(thr, row);
    const onFront = parList(front).some((mark) => parSameTopo(mark, row));
    const label = 'TP' + row.tp + '×PP' + row.pp + '×EP' + row.ep;
    const tip = (row.layout || label) + ' · ' + row.n_chips + ' 芯片 · DP' + row.dp + ' · ETP' + row.etp
      + ' · 扩展效率 ' + (row.scaling_efficiency == null ? '—' : num(row.scaling_efficiency))
      + (row.bottleneck_prefill ? (' · prefill ' + row.bottleneck_prefill) : '');
    return h('tr', { class: parRowClass(row, onTpot, onThr, onFront) },
      h('td', { class: 'l', title: tip }, label),
      h('td', {}, num(row.ttft_ms)),
      h('td', {}, num(row.tpot_ms)),
      h('td', {}, num(row.throughput_tok_s)),
      h('td', {}, num(row.tok_s_per_chip)),
      h('td', { title: '已用 / 余量（GB）' }, num(row.hbm_used_GB) + ' / ' + num(row.hbm_headroom_GB)),
      h('td', { title: 'decode / prefill' }, pct(row.comm_share) + ' / ' + pct(row.comm_share_prefill)),
      h('td', {}, parBound(row.bottleneck)),
      h('td', { class: 'l' }, parMarks(row, onTpot, onThr, onFront).map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['拓扑', 'TTFT ms', 'TPOT ms', '吞吐 tok/s', 'tok/s/芯片', 'HBM 已用 / 余量', 'Decode / Prefill 链路', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function parTopoChart(rows, front, tpot, thr) {
  const pts = parList(rows).filter((row) => row && row.feasible && isFinite(row.tpot_ms) && isFinite(row.throughput_tok_s));
  if (!pts.length) return h('div', { class: 'empty' }, '没有可行拓扑');
  const W = 760, H = 300, P = { l: 72, r: 20, t: 28, b: 46 };
  let x0 = Math.min.apply(null, pts.map((row) => row.tpot_ms));
  let x1 = Math.max.apply(null, pts.map((row) => row.tpot_ms));
  let y0 = Math.min.apply(null, pts.map((row) => row.throughput_tok_s));
  let y1 = Math.max.apply(null, pts.map((row) => row.throughput_tok_s));
  const px = (x1 - x0) * 0.14 || Math.max(Math.abs(x1) * 0.08, 1e-6);
  const py = (y1 - y0) * 0.22 || Math.max(Math.abs(y1) * 0.08, 1e-6);
  x0 -= px;
  x1 += px;
  y0 = Math.max(0, y0 - py);
  y1 += py;
  const X = (v) => P.l + ((v - x0) / (x1 - x0 || 1)) * (W - P.l - P.r);
  const Y = (v) => H - P.b - ((v - y0) / (y1 - y0 || 1)) * (H - P.t - P.b);
  const svg = parSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(parSvg('title', {}, '该芯片数的拓扑：TPOT 与吞吐，绿线为 Pareto'));
  svg.append(parSvg('text', { x: P.l, y: 14, fill: '#34d399', 'font-size': 11 }, '绿线 / 绿点 Pareto'));
  svg.append(parSvg('text', { x: P.l + 118, y: 14, fill: '#93c5fd', 'font-size': 11 }, '蓝圈 最优 TPOT'));
  svg.append(parSvg('text', { x: P.l + 214, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄圈 最优吞吐'));
  svg.append(parSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(parSvg('line', { x1: P.l, y1: P.t, x2: P.l, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const xv = x0 + ((x1 - x0) * i) / 4;
    const yv = y0 + ((y1 - y0) * i) / 4;
    svg.append(parSvg('line', { x1: P.l, x2: W - P.r, y1: Y(yv), y2: Y(yv), stroke: '#1f2b3b' }));
    svg.append(parSvg('text', { x: P.l - 6, y: Y(yv) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yv)));
    svg.append(parSvg('text', { x: X(xv), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, num(xv)));
  }
  const frontPts = pts.filter((row) => parList(front).some((mark) => parSameTopo(mark, row)))
    .slice().sort((a, b) => a.tpot_ms - b.tpot_ms || b.throughput_tok_s - a.throughput_tok_s);
  if (frontPts.length > 1) {
    svg.append(parSvg('polyline', {
      points: frontPts.map((row) => X(row.tpot_ms) + ',' + Y(row.throughput_tok_s)).join(' '),
      fill: 'none', stroke: '#34d399', 'stroke-width': 2,
    }));
  }
  pts.forEach((row, i) => {
    const onFront = parList(front).some((mark) => parSameTopo(mark, row));
    const onTpot = parSameTopo(tpot, row);
    const onThr = parSameTopo(thr, row);
    const x = X(row.tpot_ms);
    const y = Y(row.throughput_tok_s);
    const label = 'TP' + row.tp + '×PP' + row.pp + '×EP' + row.ep;
    let stroke = 'none';
    if (onTpot && onThr) stroke = '#c4b5fd';
    else if (onTpot) stroke = '#93c5fd';
    else if (onThr) stroke = '#fbbf24';
    const c = parSvg('circle', {
      cx: x, cy: y, r: onFront ? 5.5 : 3.5,
      fill: onFront ? '#34d399' : '#8fa3b8',
      stroke: stroke, 'stroke-width': stroke === 'none' ? 0 : 2,
    });
    c.append(parSvg('title', {}, label + ' · TPOT ' + num(row.tpot_ms) + ' ms · ' + num(row.throughput_tok_s) + ' tok/s'
      + (onFront ? ' · Pareto' : '') + (onTpot ? ' · 最优 TPOT' : '') + (onThr ? ' · 最优吞吐' : '')));
    svg.append(c);
    const lx = Math.max(P.l + 28, Math.min(W - P.r - 28, x));
    const ly = y < P.t + 22 ? y + 14 : y - 8 - (i % 3) * 11;
    svg.append(parSvg('text', {
      x: lx, y: ly, 'text-anchor': 'middle', fill: onFront ? '#34d399' : '#8fa3b8', 'font-size': 10,
    }, label));
  });
  svg.append(parSvg('text', {
    x: W / 2, y: H - 6, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'TPOT ms（横轴）· 吞吐 tok/s（纵轴）'));
  return svg;
}
function parScaleTable(rows) {
  const body = parList(rows).map((sw) => {
    const swTpot = sw.best_tpot;
    const swThr = sw.best_throughput;
    const tip = '拓扑 ' + sw.n_topologies + ' · 可行 ' + sw.n_feasible
      + (swTpot ? (' · 最优 TPOT TP' + swTpot.tp + '×PP' + swTpot.pp + '×EP' + swTpot.ep + ' · ' + num(swTpot.tpot_ms) + ' ms') : '')
      + (swThr ? (' · 最优吞吐 TP' + swThr.tp + '×PP' + swThr.pp + '×EP' + swThr.ep + ' · ' + (swThr.bottleneck || '—')) : '');
    return h('tr', { class: sw.oom_only ? 'oom' : null },
      h('td', { class: 'l', title: tip }, String(sw.n_chips)),
      h('td', {}, String(sw.n_feasible) + ' / ' + String(sw.n_topologies)),
      h('td', {}, sw.oom_only ? '是' : '否'),
      h('td', {}, swThr ? num(swThr.throughput_tok_s) : '—'),
      h('td', {}, num(sw.tok_s_per_chip)),
      h('td', {}, sw.scaling_efficiency == null ? '—' : num(sw.scaling_efficiency)),
      h('td', {}, pct(sw.comm_share) + ' / ' + pct(sw.comm_share_prefill)),
      h('td', {}, parBound(sw.bottleneck)),
      h('td', {}, swTpot ? num(swTpot.tpot_ms) : '—'));
  });
  return [h('thead', {}, h('tr', {},
    ['芯片数', '可行 / 总数', '仅 OOM', '最优吞吐 tok/s', 'tok/s/芯片', '扩展效率', 'Decode / Prefill 链路', '瓶颈', '最优 TPOT ms']
      .map((x, i) => h('th', { class: i === 0 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function parScaleChart(rows) {
  const list = parList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 56, t: 28, b: 42 };
  const n = list.length;
  const X = (i) => P.l + (n === 1 ? 0.5 : i / (n - 1)) * (W - P.l - P.r);
  const thrs = [];
  const effs = [];
  list.forEach((sw) => {
    const swThr = sw.best_throughput;
    if (swThr && isFinite(swThr.throughput_tok_s)) thrs.push(swThr.throughput_tok_s);
    if (isFinite(sw.scaling_efficiency)) effs.push(sw.scaling_efficiency);
  });
  const yThr = (Math.max.apply(null, thrs.concat([0])) * 1.12) || 1;
  const yEff = Math.max(1.15, (Math.max.apply(null, effs.concat([0])) * 1.12) || 1);
  const Yt = (v) => H - P.b - (Math.max(0, Math.min(v, yThr)) / yThr) * (H - P.t - P.b);
  const Ye = (v) => H - P.b - (Math.max(0, Math.min(v, yEff)) / yEff) * (H - P.t - P.b);
  const svg = parSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(parSvg('title', {}, '芯片数扩展：最优吞吐与扩展效率'));
  svg.append(parSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '最优吞吐 tok/s'));
  svg.append(parSvg('text', { x: P.l + 108, y: 14, fill: '#f59e0b', 'font-size': 11 }, '扩展效率'));
  svg.append(parSvg('text', { x: P.l + 176, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 放不下'));
  svg.append(parSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(parSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yt = (yThr * i) / 4;
    const ye = (yEff * i) / 4;
    svg.append(parSvg('line', { x1: P.l, x2: W - P.r, y1: Yt(yt), y2: Yt(yt), stroke: '#1f2b3b' }));
    svg.append(parSvg('text', { x: P.l - 6, y: Yt(yt) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yt)));
    svg.append(parSvg('text', { x: W - P.r + 6, y: Ye(ye) + 4, fill: '#f59e0b', 'font-size': 11 }, num(ye)));
  }
  const thrSeg = [];
  const effSeg = [];
  let curT = [];
  let curE = [];
  const breakT = () => { if (curT.length > 1) thrSeg.push(curT); curT = []; };
  const breakE = () => { if (curE.length > 1) effSeg.push(curE); curE = []; };
  list.forEach((sw, i) => {
    const swThr = sw.best_throughput;
    const tv = swThr && isFinite(swThr.throughput_tok_s) ? swThr.throughput_tok_s : null;
    const ev = isFinite(sw.scaling_efficiency) ? sw.scaling_efficiency : null;
    if (tv == null) breakT();
    else curT.push(X(i) + ',' + Yt(tv));
    if (ev == null) breakE();
    else curE.push(X(i) + ',' + Ye(ev));
  });
  breakT();
  breakE();
  thrSeg.forEach((seg) => svg.append(parSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
  })));
  effSeg.forEach((seg) => svg.append(parSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
  })));
  list.forEach((sw, i) => {
    const x = X(i);
    const swThr = sw.best_throughput;
    const tipBase = sw.n_chips + ' 芯片';
    if (sw.oom_only || !swThr || !isFinite(swThr.throughput_tok_s)) {
      const mark = parCross(x, H - P.b, '#f87171');
      mark.append(parSvg('title', {}, tipBase + ' · 放不下'));
      svg.append(mark);
    } else {
      const y = Yt(swThr.throughput_tok_s);
      const label = 'TP' + swThr.tp + '×PP' + swThr.pp + '×EP' + swThr.ep;
      const c = parSvg('circle', { cx: x, cy: y, r: 4, fill: '#3d9cf0' });
      c.append(parSvg('title', {}, tipBase + ' · ' + label + ' · ' + num(swThr.throughput_tok_s) + ' tok/s'
        + ' · 效率 ' + (sw.scaling_efficiency == null ? '—' : num(sw.scaling_efficiency))));
      svg.append(c);
    }
    if (isFinite(sw.scaling_efficiency)) {
      const e = parSvg('circle', {
        cx: x, cy: Ye(sw.scaling_efficiency), r: 3.5, fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
      });
      e.append(parSvg('title', {}, tipBase + ' · 扩展效率 ' + num(sw.scaling_efficiency)));
      svg.append(e);
    }
    svg.append(parSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle', fill: sw.oom_only ? '#f87171' : '#8fa3b8', 'font-size': 11,
    }, String(sw.n_chips)));
  });
  svg.append(parSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '芯片数（左轴最优吞吐 tok/s，右轴扩展效率，理想线性为 1）'));
  return svg;
}
function parBwTable(points) {
  const body = parList(points).map((bw) => {
    const label = 'TP' + bw.tp + '×PP' + bw.pp + '×EP' + bw.ep;
    const tip = (bw.layout || label) + ' · ' + (bw.link_field || 'link.GBps')
      + ' · ' + bw.n_chips + ' 芯片 · DP' + bw.dp + ' · ETP' + bw.etp
      + ' · tok/s/芯片 ' + num(bw.tok_s_per_chip)
      + ' · HBM ' + num(bw.hbm_used_GB) + ' / ' + num(bw.hbm_headroom_GB)
      + ' · prefill 链路 ' + pct(bw.comm_share_prefill)
      + ' · ' + (bw.bottleneck || '—')
      + (bw.reason ? (' · ' + bw.reason) : '');
    let flag = '';
    if (bw.error) flag = 'err';
    else if (bw.feasible === false) flag = 'oom';
    const cls = [bw.scale === 1 ? 'base' : '', bw.comm_bound ? 'comm' : '', flag].filter(Boolean).join(' ');
    const state = bw.feasible ? '可行' : (bw.error ? '错误' : (bw.oom ? '放不下' : '不可行'));
    return h('tr', { class: cls || null },
      h('td', { class: 'l', title: tip }, parScaleText(bw.scale)),
      h('td', {}, num(bw.link_GBps)),
      h('td', {}, num(bw.tpot_ms)),
      h('td', {}, num(bw.ttft_ms)),
      h('td', {}, num(bw.throughput_tok_s)),
      h('td', {}, bw.speedup_vs_1x == null ? '—' : (num(bw.speedup_vs_1x) + '×')),
      h('td', {}, pct(bw.comm_share)),
      h('td', {}, bw.comm_bound ? '是' : '否'),
      h('td', { class: 'l' }, state));
  });
  return [h('thead', {}, h('tr', {},
    ['倍数', '有效 GB/s', 'TPOT ms', 'TTFT ms', '吞吐 tok/s', '相对 1×', '通信占比', '通信瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function parBwChart(points) {
  const list = parList(points).slice().sort((a, b) => a.scale - b.scale);
  if (!list.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 268, P = { l: 64, r: 52, t: 28, b: 42 };
  const slot = (W - P.l - P.r) / list.length;
  const barW = Math.max(8, Math.min(36, slot * 0.46));
  const X = (i) => P.l + slot * (i + 0.5);
  const thrs = [];
  const speeds = [];
  const tpots = [];
  list.forEach((bw) => {
    if (isFinite(bw.throughput_tok_s)) thrs.push(bw.throughput_tok_s);
    if (isFinite(bw.speedup_vs_1x)) speeds.push(bw.speedup_vs_1x);
    if (isFinite(bw.tpot_ms)) tpots.push(bw.tpot_ms);
  });
  const yThr = (Math.max.apply(null, thrs.concat([0])) * 1.15) || 1;
  const ySp = Math.max(1.15, (Math.max.apply(null, speeds.concat([1])) * 1.15) || 1);
  const Yt = (v) => H - P.b - (Math.max(0, Math.min(v, yThr)) / yThr) * (H - P.t - P.b);
  const Ys = (v) => H - P.b - (Math.max(0, Math.min(v, ySp)) / ySp) * (H - P.t - P.b);
  const svg = parSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(parSvg('title', {}, '片间带宽：吞吐、相对 1× 加速，红框为通信瓶颈'));
  svg.append(parSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '吞吐 tok/s'));
  svg.append(parSvg('text', { x: P.l + 78, y: 14, fill: '#f59e0b', 'font-size': 11 }, '相对 1×'));
  svg.append(parSvg('text', { x: P.l + 142, y: 14, fill: '#f87171', 'font-size': 11 }, '红框 通信瓶颈'));
  svg.append(parSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(parSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yt = (yThr * i) / 4;
    const ys = (ySp * i) / 4;
    svg.append(parSvg('line', { x1: P.l, x2: W - P.r, y1: Yt(yt), y2: Yt(yt), stroke: '#1f2b3b' }));
    svg.append(parSvg('text', { x: P.l - 6, y: Yt(yt) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yt)));
    svg.append(parSvg('text', { x: W - P.r + 6, y: Ys(ys) + 4, fill: '#f59e0b', 'font-size': 11 }, num(ys)));
  }
  if (ySp >= 1) {
    svg.append(parSvg('line', {
      x1: P.l, x2: W - P.r, y1: Ys(1), y2: Ys(1),
      stroke: '#fbbf24', 'stroke-dasharray': '3 3', 'stroke-width': 1,
    }));
  }
  const speedPts = [];
  list.forEach((bw, i) => {
    const x = X(i);
    const base = bw.scale === 1;
    if (!isFinite(bw.throughput_tok_s)) {
      const mark = parCross(x, H - P.b, '#f87171');
      mark.append(parSvg('title', {}, parScaleText(bw.scale) + ' · ' + num(bw.link_GBps) + ' GB/s · 放不下'));
      svg.append(mark);
    } else {
      const y = Yt(bw.throughput_tok_s);
      const hgt = Math.max(0, (H - P.b) - y);
      const rect = parSvg('rect', {
        x: x - barW / 2, y: y, width: barW, height: hgt,
        fill: base ? '#fbbf24' : '#3d9cf0',
        stroke: bw.comm_bound ? '#f87171' : 'none',
        'stroke-width': bw.comm_bound ? 2 : 0,
      });
      rect.append(parSvg('title', {}, parScaleText(bw.scale) + ' · ' + num(bw.link_GBps) + ' GB/s'
        + ' · TPOT ' + num(bw.tpot_ms) + ' ms · TTFT ' + num(bw.ttft_ms) + ' ms'
        + ' · ' + num(bw.throughput_tok_s) + ' tok/s'
        + ' · ' + (bw.speedup_vs_1x == null ? '—' : (num(bw.speedup_vs_1x) + '×'))
        + ' · 通信 ' + pct(bw.comm_share)
        + (bw.comm_bound ? ' · 通信瓶颈' : '')));
      svg.append(rect);
    }
    if (isFinite(bw.speedup_vs_1x)) {
      speedPts.push({ x: x, y: Ys(bw.speedup_vs_1x), scale: bw.scale, speed: bw.speedup_vs_1x });
    }
    svg.append(parSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle', fill: base ? '#fbbf24' : '#8fa3b8', 'font-size': 11,
    }, parScaleText(bw.scale)));
  });
  if (speedPts.length > 1) {
    svg.append(parSvg('polyline', {
      points: speedPts.map((pt) => pt.x + ',' + pt.y).join(' '),
      fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
    }));
  }
  speedPts.forEach((pt) => {
    const c = parSvg('circle', { cx: pt.x, cy: pt.y, r: 3, fill: '#f59e0b' });
    c.append(parSvg('title', {}, parScaleText(pt.scale) + ' · 相对 1× ' + num(pt.speed) + '×'));
    svg.append(c);
  });
  if (tpots.length) {
    svg.append(parSvg('text', {
      x: W - P.r - 4, y: P.t + 12, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 10,
    }, 'TPOT ' + num(Math.min.apply(null, tpots)) + '–' + num(Math.max.apply(null, tpots)) + ' ms'));
  }
  svg.append(parSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'link.GBps 倍数（柱：吞吐，线：相对 1×）'));
  return svg;
}
function parCardsOr8() {
  if (!S.sc || !S.sc.layout) return 8;
  const n = cards();
  if (n > 64) return 64;
  if (n > 1) return n;
  return 8;
}
function parReadInt(el, lo, hi) {
  if (!el) return undefined;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
  return n;
}
function syncParChips() {
  const chips = $('ins-par-chips');
  const maxEl = $('ins-par-max');
  if (!chips || !maxEl || chips.dataset.touched) return;
  let n = parCardsOr8();
  if (!maxEl.dataset.touched) {
    const mx = Math.min(64, Math.max(16, n));
    maxEl.value = String(mx);
  }
  const mxNow = parReadInt(maxEl, 1, 64);
  if (typeof mxNow === 'number' && n > mxNow) n = mxNow;
  chips.value = String(n);
}
async function runInsightParallel() {
  const v0 = S.ver;
  const chipsEl = $('ins-par-chips');
  const maxEl = $('ins-par-max');
  let n = parReadInt(chipsEl, 1, 64);
  let mx = parReadInt(maxEl, 1, 64);
  if (mx === null) mx = 16;
  if (n === null) n = Math.min(parCardsOr8(), mx);
  if (n === undefined || mx === undefined || n > mx) {
    $('ins-par-status').textContent = '错误：芯片数和扫描上限须为 1..64 的整数，且芯片数不能大于扫描上限';
    $('ins-par-status').dataset.done = '1';
    return;
  }
  if (chipsEl && document.activeElement !== chipsEl) chipsEl.value = String(n);
  if (maxEl && document.activeElement !== maxEl) maxEl.value = String(mx);
  $('ins-par-status').textContent = '计算中（TP/PP/EP 与片间带宽）…';
  delete $('ins-par-status').dataset.done;
  try {
    const r = await track(req('insight_parallel', '/api/insight_parallel', body({ n_chips: n, max_chips: mx })));
    if (!r) return;
    const sum = r.summary || {};
    const tpot = r.best_tpot;
    const thr = r.best_throughput;
    const ttft = r.best_ttft;
    const pin = sum.best_topology_at_n;
    const bwTop = sum.bw_topology;
    const bits = [
      sum.headline || '—',
      sum.recommendation || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + parIntText(r.n_layers) + ' 层',
      '请求 ' + (r.requested_phase || '—') + ' · batch ' + parIntText(r.batch) + ' · ctx ' + parIntText(r.ctx) + ' · prompt ' + parIntText(r.prompt),
      '芯片 ' + parIntText(r.n_chips) + ' / 上限 ' + parIntText(r.max_chips),
      (r.link_field || 'link.GBps') + ' ' + num(r.link_GBps) + ' GB/s',
      '芯片数 ' + parJoin(r.chip_counts),
      '带宽倍数 ' + parJoin(r.bw_scales),
      '评估 ' + parIntText(r.evals) + ' 次',
    ];
    $('ins-par-summary').textContent = bits.join(' · ');
    put($('ins-par-kpis'),
      kpi('无 OOM 最少芯片', sum.min_chips_no_oom == null ? '—' : String(sum.min_chips_no_oom),
        sum.min_chips_no_oom == null ? '扫描范围内都放不下' : '再少就放不下'),
      kpi('最优 TPOT', tpot ? ('TP' + tpot.tp + '×PP' + tpot.pp + '×EP' + tpot.ep) : '—',
        tpot ? (num(tpot.tpot_ms) + ' ms · ' + num(tpot.throughput_tok_s) + ' tok/s · ' + (tpot.bottleneck || '—')
          + (tpot.layout ? (' · ' + tpot.layout) : '')) : '该芯片数没有可行拓扑'),
      kpi('最优吞吐', thr ? ('TP' + thr.tp + '×PP' + thr.pp + '×EP' + thr.ep) : '—',
        thr ? (num(thr.throughput_tok_s) + ' tok/s · ' + num(thr.tpot_ms) + ' ms · ' + num(thr.tok_s_per_chip) + ' tok/s/芯片 · '
          + (thr.bottleneck || '—') + (thr.layout ? (' · ' + thr.layout) : '')) : '该芯片数没有可行拓扑'),
      kpi('最优 TTFT', ttft ? ('TP' + ttft.tp + '×PP' + ttft.pp + '×EP' + ttft.ep) : '—',
        ttft ? (num(ttft.ttft_ms) + ' ms' + (ttft.layout ? (' · ' + ttft.layout) : '')) : '该芯片数没有可行拓扑'),
      kpi('互联瓶颈', sum.is_comm_bound ? '是' : '否',
        sum.is_comm_bound ? 'decode 通信在关键路径，或带宽扫描会改变 tok/s' : '提高片间带宽不改变 tok/s',
        sum.is_comm_bound ? 'warn' : ''),
      kpi('该芯片数最优拓扑', pin ? ('TP' + pin.tp + '×PP' + pin.pp + '×EP' + pin.ep) : '—',
        '当前芯片数上吞吐最高的可行拓扑'),
      kpi('带宽扫描拓扑', bwTop ? ('TP' + bwTop.tp + '×PP' + bwTop.pp + '×EP' + bwTop.ep) : '—',
        'bw_sweep 使用的 TP×PP×EP'));
    put($('ins-par-chart'), parTopoChart(r.topologies, r.pareto_front, tpot, thr));
    put($('ins-par-tbl'), parTopoTable(r.topologies, r.pareto_front, tpot, thr));
    put($('ins-par-scale-chart'), parScaleChart(r.chip_sweep));
    put($('ins-par-scale'), parScaleTable(r.chip_sweep));
    put($('ins-par-bw-chart'), parBwChart(r.bw_sweep));
    put($('ins-par-bw'), parBwTable(r.bw_sweep));
    $('ins-par-status').textContent = '完成 · ' + (r.model_id || '—') + ' · ' + parIntText(r.n_chips) + ' 芯片' + staleTag(v0);
    $('ins-par-status').dataset.done = '1';
  } catch (e) {
    $('ins-par-status').textContent = '错误：' + e.message;
    $('ins-par-status').dataset.done = '1';
  }
}

/* 0.541: Serving SLA goodput frontier and batch size (/api/insight_sla, core/sla_insight.py).
   Text goes through h() / textContent. The insight_sla channel aborts the previous run. */
const SLA_MAX = 16777216;
function slaIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function slaList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function slaJoin(xs) {
  const list = slaList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function slaLimitLabel(kind) {
  const zh = {
    sla_tpot: 'TPOT', sla_ttft: 'TTFT', hbm_oom: 'OOM', max_batch: 'batch 上限', infeasible: '不可行',
  };
  if (typeof kind !== 'string' || !Object.prototype.hasOwnProperty.call(zh, kind)) return kind ? String(kind) : '—';
  return zh[kind];
}
function slaFailLabel(kind) {
  const zh = { oom: 'OOM', tpot_exceeded: 'TPOT', ttft_exceeded: 'TTFT' };
  if (kind == null || kind === '') return '达标';
  if (typeof kind !== 'string' || !Object.prototype.hasOwnProperty.call(zh, kind)) return String(kind);
  return zh[kind];
}
function slaBound(name) {
  if (!name) return '—';
  if (Object.prototype.hasOwnProperty.call(BOUND_ZH, name)) return boundTag(name);
  return String(name);
}
function slaBatchClass(row, under, noOom) {
  const bits = [];
  if (row.oom || row.feasible === false) bits.push('oom');
  else if (row.meets_sla === false) bits.push('miss');
  if (under != null && row.batch === under) bits.push('sla');
  if (noOom != null && row.batch === noOom) bits.push('cap');
  return bits.join(' ') || null;
}
function slaBatchMarks(row, under, noOom) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else if (row.oom) marks.push('OOM');
  else marks.push('不可行');
  if (row.meets_sla) marks.push('达标');
  else marks.push('未达标');
  if (under != null && row.batch === under) marks.push('SLA batch');
  if (noOom != null && row.batch === noOom) marks.push('无 OOM 上限');
  return marks;
}
function slaSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function slaCross(x, y, color) {
  const d = 4.5;
  return slaSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function slaPeakGoodput(rows, fallback) {
  let peak = null;
  for (const row of slaList(rows)) {
    if (!row || row.meets_sla !== true || !isFinite(row.throughput_tok_s)) continue;
    if (peak == null || row.throughput_tok_s > peak) peak = row.throughput_tok_s;
  }
  if (peak != null) return peak;
  return fallback;
}
function slaBatchTable(rows, under, noOom) {
  const body = slaList(rows).map((row) => h('tr', { class: slaBatchClass(row, under, noOom) },
    h('td', { class: 'l' }, slaIntText(row.batch)),
    h('td', {}, num(row.throughput_tok_s)),
    h('td', {}, num(row.tok_s_per_chip)),
    h('td', {}, num(row.tpot_ms)),
    h('td', {}, num(row.ttft_ms)),
    h('td', { title: '已用 / 余量（GB）' }, num(row.hbm_used_GB) + ' / ' + num(row.hbm_headroom_GB)),
    h('td', {}, slaBound(row.bottleneck)),
    h('td', {}, row.energy_j_per_tok == null ? '—' : num(row.energy_j_per_tok)),
    h('td', { class: 'l' }, slaBatchMarks(row, under, noOom).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['batch', '吞吐 tok/s', 'tok/s/芯片', 'TPOT ms', 'TTFT ms', 'HBM 已用 / 余量', '瓶颈', 'J/tok', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function slaBatchChart(rows, under, noOom, tpotMax, ttftMax) {
  const pts = slaList(rows).filter((row) => row && isFinite(row.batch) && row.batch > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 300, P = { l: 64, r: 72, t: 28, b: 46 };
  const batches = pts.map((row) => row.batch);
  let lo = Math.log2(Math.min.apply(null, batches));
  let hi = Math.log2(Math.max.apply(null, batches));
  for (const mark of [under, noOom]) {
    if (mark > 0 && isFinite(mark)) {
      const g = Math.log2(mark);
      lo = Math.min(lo, g);
      hi = Math.max(hi, g);
    }
  }
  lo -= 0.12;
  hi += 0.12;
  const span = (hi - lo) || 1;
  const rates = pts.map((row) => row.throughput_tok_s).filter((v) => isFinite(v));
  const tpots = pts.map((row) => row.tpot_ms).filter((v) => isFinite(v));
  const ttfts = pts.map((row) => row.ttft_ms).filter((v) => isFinite(v));
  const hbms = pts.map((row) => row.hbm_used_GB).filter((v) => isFinite(v));
  const yRate = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const tpotHi = Math.max.apply(null, tpots.concat([tpotMax || 0, 0]));
  const ttftHi = Math.max.apply(null, ttfts.concat([ttftMax || 0, 0]));
  const plotTtft = ttftHi > 0 && ttftHi <= 3 * Math.max(tpotHi, 1e-9);
  const yMs = ((plotTtft ? Math.max(tpotHi, ttftHi) : tpotHi) * 1.12) || 1;
  const Xof = (batch) => P.l + ((Math.log2(batch) - lo) / span) * (W - P.l - P.r);
  const Yr = (v) => H - P.b - (Math.max(0, Math.min(v, yRate)) / yRate) * (H - P.t - P.b);
  const Ym = (v) => H - P.b - (Math.max(0, Math.min(v, yMs)) / yMs) * (H - P.t - P.b);
  const svg = slaSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(slaSvg('title', {}, 'Batch 扫描：吞吐、TPOT、TTFT 与 HBM'));
  svg.append(slaSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '吞吐 tok/s'));
  svg.append(slaSvg('text', { x: P.l + 78, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'TPOT ms'));
  if (plotTtft) svg.append(slaSvg('text', { x: P.l + 142, y: 14, fill: '#c4b5fd', 'font-size': 11 }, 'TTFT ms'));
  svg.append(slaSvg('text', { x: P.l + (plotTtft ? 206 : 142), y: 14, fill: '#34d399', 'font-size': 11 }, '绿圈 达标'));
  svg.append(slaSvg('text', { x: P.l + (plotTtft ? 274 : 210), y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 OOM'));
  if (under > 0) svg.append(slaSvg('text', { x: P.l + (plotTtft ? 342 : 278), y: 14, fill: '#34d399', 'font-size': 11 }, '绿线 SLA batch'));
  if (noOom > 0) svg.append(slaSvg('text', { x: P.l + (plotTtft ? 430 : 366), y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄线 无 OOM'));
  svg.append(slaSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(slaSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yr = (yRate * i) / 4;
    const ym = (yMs * i) / 4;
    svg.append(slaSvg('line', { x1: P.l, x2: W - P.r, y1: Yr(yr), y2: Yr(yr), stroke: '#1f2b3b' }));
    svg.append(slaSvg('text', { x: P.l - 6, y: Yr(yr) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yr)));
    svg.append(slaSvg('text', { x: W - P.r + 6, y: Ym(ym) + 4, fill: '#f59e0b', 'font-size': 11 }, num(ym)));
  }
  if (tpotMax > 0 && tpotMax <= yMs) {
    svg.append(slaSvg('line', {
      x1: P.l, x2: W - P.r, y1: Ym(tpotMax), y2: Ym(tpotMax),
      stroke: '#f59e0b', 'stroke-dasharray': '3 3', 'stroke-width': 1,
    }));
  }
  if (ttftMax > 0 && ttftMax <= yMs) {
    svg.append(slaSvg('line', {
      x1: P.l, x2: W - P.r, y1: Ym(ttftMax), y2: Ym(ttftMax),
      stroke: '#c4b5fd', 'stroke-dasharray': '3 3', 'stroke-width': 1,
    }));
  }
  const ordered = pts.slice().sort((a, b) => a.batch - b.batch);
  const rateSeg = [];
  const tpotSeg = [];
  const ttftSeg = [];
  let curR = [];
  let curT = [];
  let curF = [];
  const flush = () => {
    if (curR.length > 1) rateSeg.push(curR);
    if (curT.length > 1) tpotSeg.push(curT);
    if (curF.length > 1) ttftSeg.push(curF);
    curR = [];
    curT = [];
    curF = [];
  };
  ordered.forEach((row) => {
    if (row.oom || row.feasible === false || !isFinite(row.throughput_tok_s)) {
      flush();
      return;
    }
    curR.push(Xof(row.batch) + ',' + Yr(row.throughput_tok_s));
    if (isFinite(row.tpot_ms)) curT.push(Xof(row.batch) + ',' + Ym(row.tpot_ms));
    if (plotTtft && isFinite(row.ttft_ms)) curF.push(Xof(row.batch) + ',' + Ym(row.ttft_ms));
  });
  flush();
  rateSeg.forEach((seg) => svg.append(slaSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
  })));
  tpotSeg.forEach((seg) => svg.append(slaSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
  })));
  ttftSeg.forEach((seg) => svg.append(slaSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#c4b5fd', 'stroke-width': 2,
  })));
  ordered.forEach((row) => {
    const x = Xof(row.batch);
    const tip = 'batch ' + slaIntText(row.batch)
      + ' · ' + num(row.throughput_tok_s) + ' tok/s'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · HBM ' + num(row.hbm_used_GB) + ' / ' + num(row.hbm_headroom_GB) + ' GB'
      + (row.meets_sla ? ' · 达标' : ' · 未达标')
      + (row.oom ? ' · OOM' : '');
    if (row.oom || row.feasible === false || !isFinite(row.throughput_tok_s)) {
      const mark = slaCross(x, H - P.b, '#f87171');
      mark.append(slaSvg('title', {}, tip));
      svg.append(mark);
    } else {
      const c = slaSvg('circle', {
        cx: x, cy: Yr(row.throughput_tok_s), r: row.meets_sla ? 5 : 3.5,
        fill: row.meets_sla ? '#34d399' : '#3d9cf0',
        stroke: under != null && row.batch === under ? '#34d399' : (noOom != null && row.batch === noOom ? '#fbbf24' : 'none'),
        'stroke-width': (under != null && row.batch === under) || (noOom != null && row.batch === noOom) ? 2 : 0,
      });
      c.append(slaSvg('title', {}, tip));
      svg.append(c);
    }
  });
  for (const [mark, color, lab] of [[under, '#34d399', 'SLA'], [noOom, '#fbbf24', '无 OOM']]) {
    if (!(mark > 0) || !isFinite(mark)) continue;
    const t = (Math.log2(mark) - lo) / span;
    if (t < -0.02 || t > 1.02) continue;
    const x = P.l + t * (W - P.l - P.r);
    svg.append(slaSvg('line', {
      x1: x, x2: x, y1: P.t, y2: H - P.b,
      stroke: color, 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
    }));
    const nearRight = x > W - P.r - 78;
    svg.append(slaSvg('text', {
      x: nearRight ? x - 6 : x + 6, y: P.t + 12,
      'text-anchor': nearRight ? 'end' : 'start', fill: color, 'font-size': 10,
    }, lab + ' ' + slaIntText(mark)));
  }
  const seen = {};
  for (const batch of batches.slice().sort((a, b) => a - b)) {
    if (seen[batch]) continue;
    seen[batch] = true;
    svg.append(slaSvg('text', {
      x: Xof(batch), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 10,
    }, slaIntText(batch)));
  }
  const hbmNote = hbms.length ? (' · HBM ' + num(Math.min.apply(null, hbms)) + '–' + num(Math.max.apply(null, hbms)) + ' GB') : '';
  svg.append(slaSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'batch（对数；左轴吞吐 tok/s，右轴 ' + (plotTtft ? 'TPOT / TTFT ms' : 'TPOT ms，TTFT 见表') + '）' + hbmNote));
  return svg;
}
function slaFrontTable(rows, homeTpot) {
  const body = slaList(rows).map((fr) => {
    const on = homeTpot != null && fr.tpot_target_ms === homeTpot;
    const cls = [on ? 'base' : '', fr.feasible ? '' : 'miss'].filter(Boolean).join(' ');
    const marks = [];
    marks.push(fr.feasible ? '可行' : '不可行');
    if (fr.feasible || fr.limiting_factor !== 'infeasible') marks.push(slaLimitLabel(fr.limiting_factor));
    if (on) marks.push('当前 TPOT');
    return h('tr', { class: cls || null },
      h('td', { class: 'l' }, num(fr.tpot_target_ms)),
      h('td', {}, fr.opt_batch == null ? '—' : slaIntText(fr.opt_batch)),
      h('td', {}, num(fr.goodput_tok_s)),
      h('td', {}, num(fr.goodput_per_chip)),
      h('td', {}, num(fr.tpot_ms)),
      h('td', {}, num(fr.ttft_ms)),
      h('td', {}, slaBound(fr.bottleneck)),
      h('td', { class: 'l' }, marks.map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['TPOT 目标 ms', '达标 batch', '良吞吐 tok/s', 'tok/s/芯片', 'TPOT ms', 'TTFT ms', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function slaFrontChart(rows, homeTpot) {
  const list = slaList(rows).slice().sort((a, b) => a.tpot_target_ms - b.tpot_target_ms);
  if (!list.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 72, t: 28, b: 42 };
  const xs = list.map((fr) => fr.tpot_target_ms).filter((v) => isFinite(v) && v > 0);
  if (!xs.length) return h('div', { class: 'empty' }, '无扫描数据');
  let lo = Math.log2(Math.min.apply(null, xs));
  let hi = Math.log2(Math.max.apply(null, xs));
  if (homeTpot > 0 && isFinite(homeTpot)) {
    const g = Math.log2(homeTpot);
    lo = Math.min(lo, g);
    hi = Math.max(hi, g);
  }
  lo -= 0.12;
  hi += 0.12;
  const span = (hi - lo) || 1;
  const gps = list.map((fr) => fr.goodput_tok_s).filter((v) => isFinite(v));
  const bats = list.map((fr) => fr.opt_batch).filter((v) => isFinite(v));
  const yGp = (Math.max.apply(null, gps.concat([0])) * 1.12) || 1;
  const yBt = (Math.max.apply(null, bats.concat([0])) * 1.12) || 1;
  const Xof = (ms) => P.l + ((Math.log2(ms) - lo) / span) * (W - P.l - P.r);
  const Yg = (v) => H - P.b - (Math.max(0, Math.min(v, yGp)) / yGp) * (H - P.t - P.b);
  const Yb = (v) => H - P.b - (Math.max(0, Math.min(v, yBt)) / yBt) * (H - P.t - P.b);
  const svg = slaSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(slaSvg('title', {}, 'SLA 前沿：良吞吐与达标 batch'));
  svg.append(slaSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '良吞吐 tok/s'));
  svg.append(slaSvg('text', { x: P.l + 96, y: 14, fill: '#f59e0b', 'font-size': 11 }, '达标 batch'));
  svg.append(slaSvg('text', { x: P.l + 176, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 不可行'));
  if (homeTpot > 0) svg.append(slaSvg('text', { x: P.l + 252, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄线 当前 TPOT'));
  svg.append(slaSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(slaSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yg = (yGp * i) / 4;
    const yb = (yBt * i) / 4;
    svg.append(slaSvg('line', { x1: P.l, x2: W - P.r, y1: Yg(yg), y2: Yg(yg), stroke: '#1f2b3b' }));
    svg.append(slaSvg('text', { x: P.l - 6, y: Yg(yg) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yg)));
    svg.append(slaSvg('text', { x: W - P.r + 6, y: Yb(yb) + 4, fill: '#f59e0b', 'font-size': 11 }, num(yb)));
  }
  const gpPts = [];
  const btPts = [];
  list.forEach((fr) => {
    if (!(fr.tpot_target_ms > 0)) return;
    const x = Xof(fr.tpot_target_ms);
    const tip = 'TPOT ≤ ' + num(fr.tpot_target_ms) + ' ms · batch ' + (fr.opt_batch == null ? '—' : slaIntText(fr.opt_batch))
      + ' · ' + num(fr.goodput_tok_s) + ' tok/s · ' + slaLimitLabel(fr.limiting_factor);
    if (!fr.feasible || !isFinite(fr.goodput_tok_s)) {
      const mark = slaCross(x, H - P.b, '#f87171');
      mark.append(slaSvg('title', {}, tip));
      svg.append(mark);
    } else {
      gpPts.push({ x: x, y: Yg(fr.goodput_tok_s), fr: fr });
      const c = slaSvg('circle', {
        cx: x, cy: Yg(fr.goodput_tok_s), r: homeTpot != null && fr.tpot_target_ms === homeTpot ? 6 : 4,
        fill: '#3d9cf0',
        stroke: homeTpot != null && fr.tpot_target_ms === homeTpot ? '#fbbf24' : 'none',
        'stroke-width': homeTpot != null && fr.tpot_target_ms === homeTpot ? 2 : 0,
      });
      c.append(slaSvg('title', {}, tip));
      svg.append(c);
    }
    if (isFinite(fr.opt_batch)) {
      btPts.push({ x: x, y: Yb(fr.opt_batch), fr: fr });
      const e = slaSvg('circle', { cx: x, cy: Yb(fr.opt_batch), r: 3.5, fill: 'none', stroke: '#f59e0b', 'stroke-width': 2 });
      e.append(slaSvg('title', {}, tip));
      svg.append(e);
    }
    svg.append(slaSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: homeTpot != null && fr.tpot_target_ms === homeTpot ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, num(fr.tpot_target_ms)));
  });
  if (gpPts.length > 1) {
    svg.append(slaSvg('polyline', {
      points: gpPts.map((pt) => pt.x + ',' + pt.y).join(' '),
      fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
    }));
  }
  if (btPts.length > 1) {
    svg.append(slaSvg('polyline', {
      points: btPts.map((pt) => pt.x + ',' + pt.y).join(' '),
      fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
    }));
  }
  if (homeTpot > 0 && isFinite(homeTpot)) {
    const t = (Math.log2(homeTpot) - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(slaSvg('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#fbbf24', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
    }
  }
  svg.append(slaSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'TPOT 目标 ms（对数；左轴良吞吐 tok/s，右轴达标 batch）'));
  return svg;
}
function slaRegimeTable(rows, homePrompt) {
  const body = slaList(rows).map((reg) => {
    const on = homePrompt != null && reg.prompt === homePrompt;
    const miss = reg.max_batch_under_sla == null;
    const cls = [on ? 'home' : '', miss ? 'miss' : ''].filter(Boolean).join(' ');
    const marks = [];
    marks.push(slaLimitLabel(reg.limiting_factor));
    if (reg.sla_failed) marks.push(slaFailLabel(reg.sla_failed));
    else marks.push('达标');
    if (on) marks.push('场景 prompt');
    return h('tr', { class: cls || null },
      h('td', { class: 'l' }, slaIntText(reg.prompt)),
      h('td', {}, reg.max_batch_no_oom == null ? '—' : slaIntText(reg.max_batch_no_oom)),
      h('td', {}, reg.max_batch_under_sla == null ? '—' : slaIntText(reg.max_batch_under_sla)),
      h('td', {}, num(reg.goodput_tok_s)),
      h('td', {}, num(reg.goodput_per_chip)),
      h('td', {}, num(reg.tpot_ms)),
      h('td', {}, num(reg.ttft_ms)),
      h('td', { class: 'l' }, marks.map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['prompt', '无 OOM batch', '达标 batch', '良吞吐 tok/s', 'tok/s/芯片', 'TPOT ms', 'TTFT ms', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function slaRegimeChart(rows, homePrompt) {
  const pts = slaList(rows).filter((reg) => reg && isFinite(reg.prompt) && reg.prompt > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 72, t: 28, b: 46 };
  const prompts = pts.map((reg) => reg.prompt);
  let lo = Math.log2(Math.min.apply(null, prompts));
  let hi = Math.log2(Math.max.apply(null, prompts));
  if (homePrompt > 0 && isFinite(homePrompt)) {
    const g = Math.log2(homePrompt);
    lo = Math.min(lo, g);
    hi = Math.max(hi, g);
  }
  lo -= 0.12;
  hi += 0.12;
  const span = (hi - lo) || 1;
  const gps = pts.map((reg) => reg.goodput_tok_s).filter((v) => isFinite(v));
  const bats = pts.map((reg) => reg.max_batch_under_sla).filter((v) => isFinite(v));
  const yGp = (Math.max.apply(null, gps.concat([0])) * 1.15) || 1;
  const yBt = (Math.max.apply(null, bats.concat([0])) * 1.15) || 1;
  const Xof = (prompt) => P.l + ((Math.log2(prompt) - lo) / span) * (W - P.l - P.r);
  const Yg = (v) => H - P.b - (Math.max(0, Math.min(v, yGp)) / yGp) * (H - P.t - P.b);
  const Yb = (v) => H - P.b - (Math.max(0, Math.min(v, yBt)) / yBt) * (H - P.t - P.b);
  const svg = slaSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(slaSvg('title', {}, 'Prompt 长度：良吞吐与限制因素'));
  svg.append(slaSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '良吞吐 tok/s'));
  svg.append(slaSvg('text', { x: P.l + 96, y: 14, fill: '#f59e0b', 'font-size': 11 }, '达标 batch'));
  svg.append(slaSvg('text', { x: P.l + 176, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 未达标'));
  if (homePrompt > 0) svg.append(slaSvg('text', { x: P.l + 252, y: 14, fill: '#93c5fd', 'font-size': 11 }, '蓝圈 场景 prompt'));
  svg.append(slaSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(slaSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yg = (yGp * i) / 4;
    const yb = (yBt * i) / 4;
    svg.append(slaSvg('line', { x1: P.l, x2: W - P.r, y1: Yg(yg), y2: Yg(yg), stroke: '#1f2b3b' }));
    svg.append(slaSvg('text', { x: P.l - 6, y: Yg(yg) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yg)));
    svg.append(slaSvg('text', { x: W - P.r + 6, y: Yb(yb) + 4, fill: '#f59e0b', 'font-size': 11 }, num(yb)));
  }
  const ordered = pts.slice().sort((a, b) => a.prompt - b.prompt);
  const gpPts = [];
  ordered.forEach((reg) => {
    const x = Xof(reg.prompt);
    const home = homePrompt != null && reg.prompt === homePrompt;
    const tip = 'prompt ' + slaIntText(reg.prompt)
      + ' · 达标 batch ' + (reg.max_batch_under_sla == null ? '—' : slaIntText(reg.max_batch_under_sla))
      + ' · 无 OOM ' + (reg.max_batch_no_oom == null ? '—' : slaIntText(reg.max_batch_no_oom))
      + ' · ' + num(reg.goodput_tok_s) + ' tok/s'
      + ' · ' + slaLimitLabel(reg.limiting_factor)
      + (reg.sla_failed ? (' · ' + slaFailLabel(reg.sla_failed)) : '');
    if (reg.max_batch_under_sla == null || !isFinite(reg.goodput_tok_s)) {
      const mark = slaCross(x, H - P.b, '#f87171');
      mark.append(slaSvg('title', {}, tip));
      svg.append(mark);
    } else {
      gpPts.push({ x: x, y: Yg(reg.goodput_tok_s) });
      const barW = 14;
      const y = Yg(reg.goodput_tok_s);
      const rect = slaSvg('rect', {
        x: x - barW / 2, y: y, width: barW, height: Math.max(0, (H - P.b) - y),
        fill: home ? '#93c5fd' : '#3d9cf0',
      });
      rect.append(slaSvg('title', {}, tip));
      svg.append(rect);
      const c = slaSvg('circle', {
        cx: x, cy: y, r: home ? 5.5 : 3.5, fill: home ? '#93c5fd' : '#3d9cf0',
        stroke: home ? '#e7eef6' : 'none', 'stroke-width': home ? 1.5 : 0,
      });
      c.append(slaSvg('title', {}, tip));
      svg.append(c);
    }
    if (isFinite(reg.max_batch_under_sla)) {
      const e = slaSvg('circle', {
        cx: x, cy: Yb(reg.max_batch_under_sla), r: 3.5, fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
      });
      e.append(slaSvg('title', {}, tip));
      svg.append(e);
    }
    svg.append(slaSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle', fill: home ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, slaIntText(reg.prompt)));
  });
  if (gpPts.length > 1) {
    svg.append(slaSvg('polyline', {
      points: gpPts.map((pt) => pt.x + ',' + pt.y).join(' '),
      fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
    }));
  }
  svg.append(slaSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'prompt 长度（对数；左轴良吞吐 tok/s，右轴达标 batch）'));
  return svg;
}
function slaReadMs(el, optional) {
  if (!el) return optional ? null : undefined;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return optional ? null : undefined;
  const n = Number(raw);
  if (!isFinite(n) || n <= 0) return undefined;
  return n;
}
function slaReadInt(el, lo, hi) {
  if (!el) return undefined;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
  return n;
}
function slaReadList(el, kind, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (kind === 'int') {
      if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
      out.push(n);
    } else if (!isFinite(n) || n <= 0) {
      return undefined;
    } else {
      out.push(n);
    }
  }
  return out;
}
function syncSlaInputs() {
  const maxEl = $('ins-sla-max');
  if (!maxEl || maxEl.dataset.touched) return;
  let cap = 1024;
  if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.batch) && S.sc.serving.batch > cap) {
    cap = Math.min(SLA_MAX, S.sc.serving.batch);
  }
  maxEl.value = String(cap);
}
async function runInsightSla() {
  const v0 = S.ver;
  const tpotEl = $('ins-sla-tpot');
  const ttftEl = $('ins-sla-ttft');
  const maxEl = $('ins-sla-max');
  const tgtEl = $('ins-sla-targets');
  const regEl = $('ins-sla-regimes');
  let mt = slaReadMs(tpotEl, true);
  const tt = slaReadMs(ttftEl, true);
  let mx = slaReadInt(maxEl, 1, SLA_MAX);
  const targets = slaReadList(tgtEl, 'ms', 0, 0);
  const regimes = slaReadList(regEl, 'int', 1, SLA_MAX);
  if (mt === null) mt = 35;
  if (mx === null) mx = 1024;
  if (mt === undefined || tt === undefined || mx === undefined || targets === undefined || regimes === undefined) {
    $('ins-sla-status').textContent = '错误：TPOT / TTFT 须为正有限数，batch 上限须为 1..16777216 的整数，目标与 prompt 列表须合法';
    $('ins-sla-status').dataset.done = '1';
    return;
  }
  if (tpotEl && document.activeElement !== tpotEl) tpotEl.value = String(mt);
  if (maxEl && document.activeElement !== maxEl) maxEl.value = String(mx);
  $('ins-sla-status').textContent = '计算中（SLA 良吞吐与 batch）…';
  delete $('ins-sla-status').dataset.done;
  try {
    const r = await track(req('insight_sla', '/api/insight_sla', body({
      max_tpot_ms: mt, max_ttft_ms: tt, max_batch: mx,
      tpot_targets_ms: targets, prompt_regimes: regimes,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const peak = slaPeakGoodput(r.batch_sweep, sum.goodput_tok_s);
    const bits = [
      sum.headline || '—',
      sum.recommendation || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + slaIntText(r.n_chips) + ' 芯片',
      '请求 ' + (r.requested_phase || '—') + ' · batch ' + slaIntText(r.batch)
        + ' · ctx ' + slaIntText(r.ctx) + ' · prompt ' + slaIntText(r.prompt),
      'TPOT ≤ ' + num(r.max_tpot_ms) + ' ms · TTFT '
        + (r.max_ttft_ms == null ? '不限' : ('≤ ' + num(r.max_ttft_ms) + ' ms')),
      'batch 上限 ' + slaIntText(r.max_batch),
      'batch 点 ' + slaJoin(r.batches),
      'TPOT 目标 ' + slaJoin(r.tpot_targets_ms),
      'prompt ' + slaJoin(r.prompt_regimes),
      '评估 ' + slaIntText(r.evals) + ' 次',
    ];
    $('ins-sla-summary').textContent = bits.join(' · ');
    const limitBadge = h('span', { class: 'badge' }, slaLimitLabel(sum.limiting_factor));
    const failBadge = h('span', {
      class: 'flag ' + (sum.sla_failed ? 'no' : 'ok'),
    }, slaFailLabel(sum.sla_failed));
    put($('ins-sla-kpis'),
      kpi('达标最大 batch', sum.max_batch_under_sla == null ? '—' : slaIntText(sum.max_batch_under_sla),
        sum.max_batch_under_sla == null ? '没有 batch 满足 SLA' : 'max_batch_under_sla',
        sum.max_batch_under_sla == null ? 'warn' : 'good'),
      kpi('无 OOM 最大 batch', sum.max_batch_no_oom == null ? '—' : slaIntText(sum.max_batch_no_oom),
        sum.max_batch_no_oom == null ? 'batch 1 已放不下' : 'max_batch_no_oom'),
      kpi('峰值良吞吐', peak == null ? '—' : (num(peak) + ' tok/s'),
        (sum.goodput_tok_s == null ? '无达标点' : ('达标点 ' + num(sum.goodput_tok_s) + ' tok/s'))
          + (sum.goodput_per_chip == null ? '' : (' · ' + num(sum.goodput_per_chip) + ' tok/s/芯片'))),
      kpi('限制因素', limitBadge,
        h('span', {}, failBadge, ' · ' + slaLimitLabel(sum.limiting_factor)),
        sum.sla_failed || sum.limiting_factor === 'infeasible' ? 'warn' : ''),
      kpi('达标 TPOT / TTFT',
        (sum.tpot_at_sla_ms == null ? '—' : (num(sum.tpot_at_sla_ms) + ' ms'))
          + ' / ' + (sum.ttft_at_sla_ms == null ? '—' : (num(sum.ttft_at_sla_ms) + ' ms')),
        '上限 ' + num(r.max_tpot_ms) + ' ms'
          + (r.max_ttft_ms == null ? ' · TTFT 不限' : (' / ' + num(r.max_ttft_ms) + ' ms'))),
      kpi('HBM', sum.hbm_used_GB == null ? '—' : (num(sum.hbm_used_GB) + ' GB'),
        '余量 ' + num(sum.hbm_headroom_GB) + ' GB'),
      kpi('瓶颈', sum.bottleneck ? slaBound(sum.bottleneck) : '—',
        sum.energy_j_per_tok == null ? 'evaluate() 未报告焦耳' : (num(sum.energy_j_per_tok) + ' J/tok')));
    put($('ins-sla-chart'), slaBatchChart(r.batch_sweep, sum.max_batch_under_sla, sum.max_batch_no_oom,
      r.max_tpot_ms, r.max_ttft_ms));
    put($('ins-sla-tbl'), slaBatchTable(r.batch_sweep, sum.max_batch_under_sla, sum.max_batch_no_oom));
    put($('ins-sla-sla-chart'), slaFrontChart(r.sla_sweep, r.max_tpot_ms));
    put($('ins-sla-sla'), slaFrontTable(r.sla_sweep, r.max_tpot_ms));
    put($('ins-sla-reg-chart'), slaRegimeChart(r.regime_sweep, r.prompt));
    put($('ins-sla-reg'), slaRegimeTable(r.regime_sweep, r.prompt));
    $('ins-sla-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + (sum.max_batch_under_sla == null ? '无达标 batch' : ('达标 batch ' + slaIntText(sum.max_batch_under_sla)))
      + staleTag(v0);
    $('ins-sla-status').dataset.done = '1';
  } catch (e) {
    $('ins-sla-status').textContent = '错误：' + e.message;
    $('ins-sla-status').dataset.done = '1';
  }
}


/* 0.545: Quantization and precision tradeoff (/api/insight_quant, core/quant_insight.py).
   Text goes through h() / textContent. The insight_quant channel aborts the previous run. */
const QT_CTX_MAX = 16777216;
const QT_CTX_DEFAULT = [4096, 16384, 32768, 65536, 131072];
const QT_PRESETS = ['BF16', 'W8A8-FP8', 'W8A8-INT8', 'W8A16', 'W4A16', 'W4A8-FP8', 'W4A4-FP4'];
const QT_KV_COLOR = { bf16: '#3d9cf0', fp8: '#34d399', int8: '#f59e0b', fp16: '#c4b5fd', int4: '#f472b6', nvfp4: '#fb923c' };
function qtIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function qtList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function qtJoin(xs) {
  const list = qtList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function qtBound(name) {
  if (!name) return '—';
  if (Object.prototype.hasOwnProperty.call(BOUND_ZH, name)) return boundTag(name);
  return String(name);
}
function qtScaleLabel(kind) {
  const zh = { compute_bound: '算力受限', memory_bound: '带宽受限', unknown: '未知' };
  if (typeof kind !== 'string' || !Object.prototype.hasOwnProperty.call(zh, kind)) return kind ? String(kind) : '—';
  return zh[kind];
}
function qtDtypeText(w, a, kv) {
  return (w || '—') + ' / ' + (a || '—') + ' / ' + (kv || '—');
}
function qtSpeedup(now, base) {
  if (now == null || base == null || !(base > 0) || !isFinite(now) || !isFinite(base)) return null;
  return now / base;
}
function qtSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function qtCross(x, y, color) {
  const d = 4.5;
  return qtSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function qtPrecClass(row, best, lean) {
  const bits = [];
  if (row.oom || row.feasible === false) bits.push('oom');
  if (best && row.name === best) bits.push('best');
  if (lean && row.name === lean) bits.push('lean');
  return bits.join(' ') || null;
}
function qtPrecMarks(row, best, lean) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else if (row.oom) marks.push('OOM');
  else marks.push('不可行');
  if (best && row.name === best) marks.push('最快可行');
  if (lean && row.name === lean) marks.push('最低 HBM');
  if (row.bottleneck) marks.push(String(row.bottleneck));
  return marks;
}
function qtPrecTable(rows, base, best, lean) {
  const head = [];
  if (base) {
    head.push(h('tr', { class: 'base' },
      h('td', { class: 'l' }, 'baseline'),
      h('td', { class: 'l' }, qtDtypeText(base.weight_dtype, base.act_dtype, base.kv_dtype)),
      h('td', {}, num(base.decode_tok_s)),
      h('td', {}, num(base.prefill_tok_s)),
      h('td', {}, num(base.tok_s_per_chip)),
      h('td', {}, num(base.tpot_ms)),
      h('td', {}, num(base.ttft_ms)),
      h('td', {}, num(base.weights_GB)),
      h('td', {}, num(base.kv_GB)),
      h('td', { title: '已用 / 余量（GB）' }, num(base.hbm_used_GB) + ' / ' + num(base.hbm_headroom_GB)),
      h('td', {}, '1×'),
      h('td', {}, '0'),
      h('td', {}, qtBound(base.bottleneck || base.limiting_factor)),
      h('td', {}, base.energy_j_per_tok == null ? '—' : num(base.energy_j_per_tok)),
      h('td', { class: 'l' }, [
        base.feasible ? '可行' : (base.oom ? 'OOM' : '不可行'),
        '场景基线',
      ].map((lab) => h('span', { class: 'badge' }, lab)))));
  }
  const body = qtList(rows).map((row) => h('tr', { class: qtPrecClass(row, best, lean) },
    h('td', { class: 'l' }, row.name || '—'),
    h('td', { class: 'l' }, qtDtypeText(row.weight_dtype, row.act_dtype, row.kv_dtype)),
    h('td', {}, num(row.decode_tok_s)),
    h('td', {}, num(row.prefill_tok_s)),
    h('td', {}, num(row.tok_s_per_chip)),
    h('td', {}, num(row.tpot_ms)),
    h('td', {}, num(row.ttft_ms)),
    h('td', {}, num(row.weights_GB)),
    h('td', {}, num(row.kv_GB)),
    h('td', { title: '已用 / 余量（GB）' }, num(row.hbm_used_GB) + ' / ' + num(row.hbm_headroom_GB)),
    h('td', {}, row.speedup_vs_baseline == null ? '—' : (num(row.speedup_vs_baseline) + '×')),
    h('td', {}, row.hbm_reduction_GB == null ? '—' : (num(row.hbm_reduction_GB) + ' GB'
      + (row.hbm_reduction_pct == null ? '' : (' · ' + num(row.hbm_reduction_pct) + '%')))),
    h('td', {}, qtBound(row.bottleneck)),
    h('td', {}, row.energy_j_per_tok == null ? '—' : num(row.energy_j_per_tok)),
    h('td', { class: 'l' }, qtPrecMarks(row, best, lean).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['预设', '权重 / 激活 / KV', 'decode tok/s', 'prefill tok/s', 'tok/s/芯片', 'TPOT ms', 'TTFT ms',
      '权重 GB', 'KV GB', 'HBM 已用 / 余量', '相对基线', 'HBM 节省', '瓶颈', 'J/tok', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 1 || i === 14 ? 'l' : '' }, x)))),
  h('tbody', {}, head.concat(body))];
}
function qtPrecChart(rows, best, lean) {
  const pts = qtList(rows).filter((row) => row && row.name);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 300, P = { l: 64, r: 72, t: 28, b: 52 };
  const n = pts.length;
  const rates = pts.map((row) => row.decode_tok_s).filter((v) => isFinite(v));
  const hbms = pts.map((row) => row.hbm_used_GB).filter((v) => isFinite(v));
  const yRate = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const yHbm = (Math.max.apply(null, hbms.concat([0])) * 1.12) || 1;
  const slot = (W - P.l - P.r) / n;
  const Xof = (i) => P.l + slot * (i + 0.5);
  const Yr = (v) => H - P.b - (Math.max(0, Math.min(v, yRate)) / yRate) * (H - P.t - P.b);
  const Yh = (v) => H - P.b - (Math.max(0, Math.min(v, yHbm)) / yHbm) * (H - P.t - P.b);
  const svg = qtSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(qtSvg('title', {}, '精度预设：decode tok/s 与 HBM'));
  svg.append(qtSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, 'decode tok/s'));
  svg.append(qtSvg('text', { x: P.l + 96, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'HBM GB'));
  svg.append(qtSvg('text', { x: P.l + 156, y: 14, fill: '#34d399', 'font-size': 11 }, '绿 最快可行'));
  svg.append(qtSvg('text', { x: P.l + 236, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄框 最低 HBM'));
  svg.append(qtSvg('text', { x: P.l + 328, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 OOM'));
  svg.append(qtSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(qtSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yr = (yRate * i) / 4;
    const yh = (yHbm * i) / 4;
    svg.append(qtSvg('line', { x1: P.l, x2: W - P.r, y1: Yr(yr), y2: Yr(yr), stroke: '#1f2b3b' }));
    svg.append(qtSvg('text', { x: P.l - 6, y: Yr(yr) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yr)));
    svg.append(qtSvg('text', { x: W - P.r + 6, y: Yh(yh) + 4, fill: '#f59e0b', 'font-size': 11 }, num(yh)));
  }
  const hbmPts = [];
  pts.forEach((row, i) => {
    const x = Xof(i);
    const tip = (row.name || '—') + ' · ' + qtDtypeText(row.weight_dtype, row.act_dtype, row.kv_dtype)
      + ' · ' + num(row.decode_tok_s) + ' tok/s'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · HBM ' + num(row.hbm_used_GB) + ' GB'
      + (row.speedup_vs_baseline == null ? '' : (' · ' + num(row.speedup_vs_baseline) + '×'))
      + (row.oom ? ' · OOM' : (row.feasible ? ' · 可行' : ' · 不可行'));
    if (row.oom || row.feasible === false || !isFinite(row.decode_tok_s)) {
      const mark = qtCross(x, H - P.b, '#f87171');
      mark.append(qtSvg('title', {}, tip));
      svg.append(mark);
    } else {
      const barW = Math.max(10, Math.min(28, slot * 0.46));
      const y = Yr(row.decode_tok_s);
      const rect = qtSvg('rect', {
        x: x - barW / 2, y: y, width: barW, height: Math.max(0, (H - P.b) - y),
        fill: best && row.name === best ? '#34d399' : '#3d9cf0',
        stroke: lean && row.name === lean ? '#fbbf24' : 'none',
        'stroke-width': lean && row.name === lean ? 2 : 0,
      });
      rect.append(qtSvg('title', {}, tip));
      svg.append(rect);
    }
    if (isFinite(row.hbm_used_GB)) {
      hbmPts.push({ x: x, y: Yh(row.hbm_used_GB) });
      const c = qtSvg('circle', { cx: x, cy: Yh(row.hbm_used_GB), r: 3.5, fill: 'none', stroke: '#f59e0b', 'stroke-width': 2 });
      c.append(qtSvg('title', {}, tip));
      svg.append(c);
    }
    svg.append(qtSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: best && row.name === best ? '#34d399' : '#8fa3b8', 'font-size': 10,
    }, row.name));
  });
  if (hbmPts.length > 1) {
    svg.append(qtSvg('polyline', {
      points: hbmPts.map((pt) => pt.x + ',' + pt.y).join(' '),
      fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
    }));
  }
  svg.append(qtSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '精度预设（左轴 decode tok/s，右轴 HBM GB）'));
  return svg;
}
function qtRatioClass(cr, knee) {
  const bits = [];
  if (cr.oom || cr.feasible === false) bits.push('oom');
  if (knee != null && cr.ratio === knee) bits.push('knee');
  return bits.join(' ') || null;
}
function qtRatioMarks(cr, knee) {
  const marks = [];
  if (cr.feasible) marks.push('可行');
  else if (cr.oom) marks.push('OOM');
  else marks.push('不可行');
  if (knee != null && cr.ratio === knee) marks.push('收益拐点');
  if (cr.bottleneck) marks.push(String(cr.bottleneck));
  return marks;
}
function qtRatioTable(rows, knee) {
  const body = qtList(rows).map((cr) => h('tr', { class: qtRatioClass(cr, knee) },
    h('td', { class: 'l' }, num(cr.ratio) + '×'),
    h('td', {}, num(cr.decode_tok_s)),
    h('td', {}, num(cr.prefill_tok_s)),
    h('td', {}, num(cr.tpot_ms)),
    h('td', {}, num(cr.ttft_ms)),
    h('td', {}, cr.decode_speedup_vs_1x == null ? '—' : (num(cr.decode_speedup_vs_1x) + '×')),
    h('td', {}, cr.tpot_speedup_vs_1x == null ? '—' : (num(cr.tpot_speedup_vs_1x) + '×')),
    h('td', {}, cr.ttft_speedup_vs_1x == null ? '—' : (num(cr.ttft_speedup_vs_1x) + '×')),
    h('td', { title: '已用 / 余量（GB）' }, num(cr.hbm_used_GB) + ' / ' + num(cr.hbm_headroom_GB)),
    h('td', {}, qtBound(cr.bottleneck)),
    h('td', {}, qtBound(cr.prefill_bottleneck)),
    h('td', {}, cr.energy_j_per_tok == null ? '—' : num(cr.energy_j_per_tok)),
    h('td', { class: 'l' }, qtRatioMarks(cr, knee).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['倍率', 'decode tok/s', 'prefill tok/s', 'TPOT ms', 'TTFT ms', 'decode 相对 1×', 'TPOT 相对 1×',
      'TTFT 相对 1×', 'HBM 已用 / 余量', 'decode 瓶颈', 'prefill 瓶颈', 'J/tok', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 12 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function qtRatioChart(rows, knee) {
  const pts = qtList(rows).filter((cr) => cr && isFinite(cr.ratio) && cr.ratio > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 300, P = { l: 64, r: 72, t: 28, b: 46 };
  const ratios = pts.map((cr) => cr.ratio);
  let lo = Math.min.apply(null, ratios);
  let hi = Math.max.apply(null, ratios);
  if (knee > 0 && isFinite(knee)) {
    lo = Math.min(lo, knee);
    hi = Math.max(hi, knee);
  }
  if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  const span = (hi - lo) || 1;
  const rates = pts.map((cr) => cr.decode_tok_s).filter((v) => isFinite(v));
  const ttfts = pts.map((cr) => cr.ttft_ms).filter((v) => isFinite(v));
  const tpots = pts.map((cr) => cr.tpot_ms).filter((v) => isFinite(v));
  const yRate = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const yMs = (Math.max.apply(null, ttfts.concat(tpots).concat([0])) * 1.12) || 1;
  const Xof = (ratio) => P.l + ((ratio - lo) / span) * (W - P.l - P.r);
  const Yr = (v) => H - P.b - (Math.max(0, Math.min(v, yRate)) / yRate) * (H - P.t - P.b);
  const Ym = (v) => H - P.b - (Math.max(0, Math.min(v, yMs)) / yMs) * (H - P.t - P.b);
  const svg = qtSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(qtSvg('title', {}, '低精度算力倍率：吞吐、TTFT、TPOT 与收益拐点'));
  svg.append(qtSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, 'decode tok/s'));
  svg.append(qtSvg('text', { x: P.l + 96, y: 14, fill: '#c4b5fd', 'font-size': 11 }, 'TTFT ms'));
  svg.append(qtSvg('text', { x: P.l + 160, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'TPOT ms'));
  svg.append(qtSvg('text', { x: P.l + 224, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 OOM'));
  if (knee > 0) svg.append(qtSvg('text', { x: P.l + 292, y: 14, fill: '#fbbf24', 'font-size': 11 }, '黄线 收益拐点'));
  svg.append(qtSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(qtSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yr = (yRate * i) / 4;
    const ym = (yMs * i) / 4;
    svg.append(qtSvg('line', { x1: P.l, x2: W - P.r, y1: Yr(yr), y2: Yr(yr), stroke: '#1f2b3b' }));
    svg.append(qtSvg('text', { x: P.l - 6, y: Yr(yr) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yr)));
    svg.append(qtSvg('text', { x: W - P.r + 6, y: Ym(ym) + 4, fill: '#f59e0b', 'font-size': 11 }, num(ym)));
  }
  const ordered = pts.slice().sort((a, b) => a.ratio - b.ratio);
  const rateSeg = [];
  const ttftSeg = [];
  const tpotSeg = [];
  let curR = [];
  let curF = [];
  let curT = [];
  const flush = () => {
    if (curR.length > 1) rateSeg.push(curR);
    if (curF.length > 1) ttftSeg.push(curF);
    if (curT.length > 1) tpotSeg.push(curT);
    curR = [];
    curF = [];
    curT = [];
  };
  ordered.forEach((cr) => {
    if (cr.oom || cr.feasible === false || !isFinite(cr.decode_tok_s)) {
      flush();
      return;
    }
    curR.push(Xof(cr.ratio) + ',' + Yr(cr.decode_tok_s));
    if (isFinite(cr.ttft_ms)) curF.push(Xof(cr.ratio) + ',' + Ym(cr.ttft_ms));
    if (isFinite(cr.tpot_ms)) curT.push(Xof(cr.ratio) + ',' + Ym(cr.tpot_ms));
  });
  flush();
  rateSeg.forEach((seg) => svg.append(qtSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
  })));
  ttftSeg.forEach((seg) => svg.append(qtSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#c4b5fd', 'stroke-width': 2,
  })));
  tpotSeg.forEach((seg) => svg.append(qtSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#f59e0b', 'stroke-width': 2,
  })));
  ordered.forEach((cr) => {
    const x = Xof(cr.ratio);
    const tip = num(cr.ratio) + '× · ' + num(cr.decode_tok_s) + ' tok/s'
      + ' · TPOT ' + num(cr.tpot_ms) + ' ms · TTFT ' + num(cr.ttft_ms) + ' ms'
      + (cr.decode_speedup_vs_1x == null ? '' : (' · decode ' + num(cr.decode_speedup_vs_1x) + '×'))
      + (cr.oom ? ' · OOM' : '');
    if (cr.oom || cr.feasible === false || !isFinite(cr.decode_tok_s)) {
      const mark = qtCross(x, H - P.b, '#f87171');
      mark.append(qtSvg('title', {}, tip));
      svg.append(mark);
    } else {
      const c = qtSvg('circle', {
        cx: x, cy: Yr(cr.decode_tok_s), r: knee != null && cr.ratio === knee ? 6 : 4,
        fill: '#3d9cf0',
        stroke: knee != null && cr.ratio === knee ? '#fbbf24' : 'none',
        'stroke-width': knee != null && cr.ratio === knee ? 2 : 0,
      });
      c.append(qtSvg('title', {}, tip));
      svg.append(c);
    }
    svg.append(qtSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: knee != null && cr.ratio === knee ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, num(cr.ratio) + '×'));
  });
  if (knee > 0 && isFinite(knee)) {
    const t = (knee - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(qtSvg('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#fbbf24', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
    }
  }
  svg.append(qtSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '低精度算力倍率（左轴 decode tok/s，右轴 TTFT / TPOT ms）'));
  return svg;
}
function qtKvClass(kv, homeCtx) {
  const bits = [];
  if (kv.oom || kv.feasible === false) bits.push('oom');
  if (kv.capacity_unlock) bits.push('unlock');
  if (homeCtx != null && kv.ctx === homeCtx) bits.push('home');
  return bits.join(' ') || null;
}
function qtKvMarks(kv, homeCtx) {
  const marks = [];
  if (kv.feasible) marks.push('可行');
  else if (kv.oom) marks.push('OOM');
  else marks.push('不可行');
  if (kv.capacity_unlock) marks.push('容量解锁');
  if (kv.baseline_fits === false) marks.push('bf16 放不下');
  if (homeCtx != null && kv.ctx === homeCtx) marks.push('场景 ctx');
  if (kv.bottleneck) marks.push(String(kv.bottleneck));
  return marks;
}
function qtKvTable(rows, homeCtx) {
  const body = qtList(rows).map((kv) => h('tr', { class: qtKvClass(kv, homeCtx) },
    h('td', { class: 'l' }, qtIntText(kv.ctx)),
    h('td', { class: 'l' }, kv.kv_dtype || '—'),
    h('td', {}, num(kv.decode_tok_s)),
    h('td', {}, num(kv.prefill_tok_s)),
    h('td', {}, num(kv.tpot_ms)),
    h('td', {}, num(kv.ttft_ms)),
    h('td', {}, num(kv.weights_GB)),
    h('td', {}, num(kv.kv_GB)),
    h('td', { title: '已用 / 余量（GB）' }, num(kv.hbm_used_GB) + ' / ' + num(kv.hbm_headroom_GB)),
    h('td', {}, kv.speedup_vs_bf16 == null ? '—' : (num(kv.speedup_vs_bf16) + '×')),
    h('td', {}, kv.hbm_reduction_GB == null ? '—' : (num(kv.hbm_reduction_GB) + ' GB'
      + (kv.hbm_reduction_pct == null ? '' : (' · ' + num(kv.hbm_reduction_pct) + '%')))),
    h('td', {}, qtBound(kv.bottleneck)),
    h('td', {}, kv.energy_j_per_tok == null ? '—' : num(kv.energy_j_per_tok)),
    h('td', { class: 'l' }, qtKvMarks(kv, homeCtx).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['上下文', 'KV 精度', 'decode tok/s', 'prefill tok/s', 'TPOT ms', 'TTFT ms',
      '权重 GB', 'KV GB', 'HBM 已用 / 余量', '相对 bf16', 'HBM 节省', '瓶颈', 'J/tok', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 1 || i === 13 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function qtKvChart(rows, homeCtx) {
  const pts = qtList(rows).filter((kv) => kv && isFinite(kv.ctx) && kv.ctx > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 300, P = { l: 64, r: 72, t: 28, b: 46 };
  const ctxs = pts.map((kv) => kv.ctx);
  let lo = Math.log2(Math.min.apply(null, ctxs));
  let hi = Math.log2(Math.max.apply(null, ctxs));
  if (homeCtx > 0 && isFinite(homeCtx)) {
    const g = Math.log2(homeCtx);
    lo = Math.min(lo, g);
    hi = Math.max(hi, g);
  }
  lo -= 0.12;
  hi += 0.12;
  const span = (hi - lo) || 1;
  const rates = pts.map((kv) => kv.decode_tok_s).filter((v) => isFinite(v));
  const hbms = pts.map((kv) => kv.hbm_used_GB).filter((v) => isFinite(v));
  const yRate = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const yHbm = (Math.max.apply(null, hbms.concat([0])) * 1.12) || 1;
  const Xof = (ctx) => P.l + ((Math.log2(ctx) - lo) / span) * (W - P.l - P.r);
  const Yr = (v) => H - P.b - (Math.max(0, Math.min(v, yRate)) / yRate) * (H - P.t - P.b);
  const Yh = (v) => H - P.b - (Math.max(0, Math.min(v, yHbm)) / yHbm) * (H - P.t - P.b);
  const svg = qtSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(qtSvg('title', {}, 'KV 精度与上下文：decode tok/s、容量解锁与长上下文加速'));
  svg.append(qtSvg('text', { x: P.l, y: 14, fill: '#3d9cf0', 'font-size': 11 }, 'bf16'));
  svg.append(qtSvg('text', { x: P.l + 40, y: 14, fill: '#34d399', 'font-size': 11 }, 'fp8'));
  svg.append(qtSvg('text', { x: P.l + 76, y: 14, fill: '#f59e0b', 'font-size': 11 }, 'int8'));
  svg.append(qtSvg('text', { x: P.l + 116, y: 14, fill: '#34d399', 'font-size': 11 }, '绿圈 容量解锁'));
  svg.append(qtSvg('text', { x: P.l + 208, y: 14, fill: '#f87171', 'font-size': 11 }, '红叉 OOM'));
  if (homeCtx > 0) svg.append(qtSvg('text', { x: P.l + 276, y: 14, fill: '#93c5fd', 'font-size': 11 }, '蓝线 场景 ctx'));
  svg.append(qtSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(qtSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yr = (yRate * i) / 4;
    const yh = (yHbm * i) / 4;
    svg.append(qtSvg('line', { x1: P.l, x2: W - P.r, y1: Yr(yr), y2: Yr(yr), stroke: '#1f2b3b' }));
    svg.append(qtSvg('text', { x: P.l - 6, y: Yr(yr) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yr)));
    svg.append(qtSvg('text', { x: W - P.r + 6, y: Yh(yh) + 4, fill: '#f59e0b', 'font-size': 11 }, num(yh)));
  }
  const dtypes = [];
  pts.forEach((kv) => {
    if (kv.kv_dtype && dtypes.indexOf(kv.kv_dtype) < 0) dtypes.push(kv.kv_dtype);
  });
  dtypes.forEach((dtype) => {
    const color = QT_KV_COLOR[dtype] || '#8fa3b8';
    const series = pts.filter((kv) => kv.kv_dtype === dtype).slice().sort((a, b) => a.ctx - b.ctx);
    const segs = [];
    let cur = [];
    series.forEach((kv) => {
      if (kv.oom || kv.feasible === false || !isFinite(kv.decode_tok_s)) {
        if (cur.length > 1) segs.push(cur);
        cur = [];
        return;
      }
      cur.push(Xof(kv.ctx) + ',' + Yr(kv.decode_tok_s));
    });
    if (cur.length > 1) segs.push(cur);
    segs.forEach((seg) => svg.append(qtSvg('polyline', {
      points: seg.join(' '), fill: 'none', stroke: color, 'stroke-width': 2,
    })));
  });
  pts.forEach((kv) => {
    const x = Xof(kv.ctx);
    const color = QT_KV_COLOR[kv.kv_dtype] || '#8fa3b8';
    const tip = 'ctx ' + qtIntText(kv.ctx) + ' · ' + (kv.kv_dtype || '—')
      + ' · ' + num(kv.decode_tok_s) + ' tok/s'
      + ' · HBM ' + num(kv.hbm_used_GB) + ' GB'
      + (kv.speedup_vs_bf16 == null ? '' : (' · ' + num(kv.speedup_vs_bf16) + '× vs bf16'))
      + (kv.capacity_unlock ? ' · 容量解锁' : '')
      + (kv.oom ? ' · OOM' : '');
    if (kv.oom || kv.feasible === false || !isFinite(kv.decode_tok_s)) {
      const mark = qtCross(x, H - P.b, '#f87171');
      mark.append(qtSvg('title', {}, tip));
      svg.append(mark);
    } else {
      const c = qtSvg('circle', {
        cx: x, cy: Yr(kv.decode_tok_s), r: kv.capacity_unlock ? 6 : 4,
        fill: color,
        stroke: kv.capacity_unlock ? '#34d399' : (homeCtx != null && kv.ctx === homeCtx ? '#93c5fd' : 'none'),
        'stroke-width': kv.capacity_unlock || (homeCtx != null && kv.ctx === homeCtx) ? 2 : 0,
      });
      c.append(qtSvg('title', {}, tip));
      svg.append(c);
    }
  });
  const seen = {};
  for (const ctx of ctxs.slice().sort((a, b) => a - b)) {
    if (seen[ctx]) continue;
    seen[ctx] = true;
    svg.append(qtSvg('text', {
      x: Xof(ctx), y: H - P.b + 16, 'text-anchor': 'middle',
      fill: homeCtx != null && ctx === homeCtx ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, qtIntText(ctx)));
  }
  if (homeCtx > 0 && isFinite(homeCtx)) {
    const t = (Math.log2(homeCtx) - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(qtSvg('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#93c5fd', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
    }
  }
  svg.append(qtSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '上下文（对数；左轴 decode tok/s，右轴 HBM GB）'));
  return svg;
}
function qtReadNames(el, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  return parts;
}
function qtReadRatios(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || n <= 0) return undefined;
    out.push(n);
  }
  return out;
}
function qtReadCtx(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < 1 || n > QT_CTX_MAX) return undefined;
    out.push(n);
  }
  return out;
}
function qtReadPct(el) {
  if (!el) return 10;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return 10;
  const n = Number(raw);
  if (!isFinite(n) || n < 0) return undefined;
  return n;
}
function syncQuantInputs() {
  const ctxEl = $('ins-quant-ctx');
  if (!ctxEl || ctxEl.dataset.touched) return;
  const vals = QT_CTX_DEFAULT.slice();
  if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.ctx) && S.sc.serving.ctx >= 1
      && S.sc.serving.ctx <= QT_CTX_MAX && vals.indexOf(S.sc.serving.ctx) < 0) {
    vals.push(S.sc.serving.ctx);
  }
  vals.sort((a, b) => a - b);
  ctxEl.value = vals.join(', ');
}
async function runInsightQuant() {
  const v0 = S.ver;
  const presetEl = $('ins-quant-presets');
  const targetEl = $('ins-quant-target');
  const ratioEl = $('ins-quant-ratios');
  const kvEl = $('ins-quant-dtypes');
  const ctxEl = $('ins-quant-ctx');
  const speedEl = $('ins-quant-speed');
  const presets = qtReadNames(presetEl, 16);
  const ratios = qtReadRatios(ratioEl);
  const kvs = qtReadNames(kvEl, 8);
  const ctxs = qtReadCtx(ctxEl);
  const pct = qtReadPct(speedEl);
  const target = targetEl && targetEl.value ? String(targetEl.value) : 'W8A8-FP8';
  if (presets === undefined || ratios === undefined || kvs === undefined || ctxs === undefined || pct === undefined) {
    $('ins-quant-status').textContent = '错误：预设 / KV 列表、算力倍率、上下文长度或加速阈值不合法';
    $('ins-quant-status').dataset.done = '1';
    return;
  }
  if (speedEl && document.activeElement !== speedEl) speedEl.value = String(pct);
  $('ins-quant-status').textContent = '计算中（量化精度与低比特算力）…';
  delete $('ins-quant-status').dataset.done;
  try {
    const r = await track(req('insight_quant', '/api/insight_quant', body({
      presets: presets, compute_ratios: ratios, compute_preset: target,
      kv_dtypes: kvs, ctx_points: ctxs, speedup_pct: pct,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const bestRow = qtList(r.precision_sweep).find((row) => row && row.name === sum.best_precision) || null;
    const leanRow = qtList(r.precision_sweep).find((row) => row && row.name === sum.lowest_hbm_precision) || null;
    const bestSpd = bestRow ? bestRow.speedup_vs_baseline : qtSpeedup(sum.best_decode_tok_s, sum.baseline_decode_tok_s);
    const leanSave = leanRow ? leanRow.hbm_reduction_GB : (
      (sum.baseline_hbm_GB != null && sum.lowest_hbm_GB != null) ? (sum.baseline_hbm_GB - sum.lowest_hbm_GB) : null);
    const leanPct = leanRow ? leanRow.hbm_reduction_pct : (
      (sum.baseline_hbm_GB > 0 && leanSave != null) ? (100 * leanSave / sum.baseline_hbm_GB) : null);
    const bits = [
      sum.headline || '—',
      sum.recommendation || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + qtIntText(r.n_chips) + ' 芯片',
      '请求 ' + (r.requested_phase || '—') + ' · batch ' + qtIntText(r.batch)
        + ' · ctx ' + qtIntText(r.ctx) + ' · prompt ' + qtIntText(r.prompt),
      '预设 ' + qtJoin(r.presets),
      '算力预设 ' + (r.compute_preset || '—') + ' · 倍率 ' + qtJoin(r.compute_ratios),
      '放大格式 ' + qtJoin(r.scaled_formats),
      'KV ' + qtJoin(r.kv_dtypes) + ' · 上下文 ' + qtJoin(r.ctx_points),
      '加速阈值 ' + num(r.speedup_pct) + '%',
      '评估 ' + qtIntText(r.evals) + ' 次',
    ];
    $('ins-quant-summary').textContent = bits.join(' · ');
    const scaleBadge = h('span', { class: 'badge' }, qtScaleLabel(sum.decode_scaling));
    const kvTake = (sum.kv_unlock_ctx == null ? '容量未解锁' : ('解锁 ctx ' + qtIntText(sum.kv_unlock_ctx)))
      + (sum.kv_speedup_ctx == null ? '' : (' · ' + (sum.kv_speedup_dtype || 'KV')
        + ' 超 ' + num(sum.speedup_pct) + '% @ ctx ' + qtIntText(sum.kv_speedup_ctx)));
    put($('ins-quant-kpis'),
      kpi('基线精度 / decode',
        qtDtypeText(base.weight_dtype, base.act_dtype, base.kv_dtype),
        (sum.baseline_decode_tok_s == null && base.decode_tok_s == null ? '—'
          : (num(base.decode_tok_s != null ? base.decode_tok_s : sum.baseline_decode_tok_s) + ' tok/s'))
          + ' · TPOT ' + num(base.tpot_ms) + ' ms · TTFT ' + num(base.ttft_ms) + ' ms'
          + (base.feasible === false ? ' · 基线不可行' : ''),
        base.feasible === false ? 'warn' : ''),
      kpi('最快可行精度', sum.best_precision || '—',
        (sum.best_decode_tok_s == null ? '没有可行预设' : (num(sum.best_decode_tok_s) + ' tok/s'))
          + (bestSpd == null ? '' : (' · ' + num(bestSpd) + '× 相对基线')),
        sum.best_precision ? 'good' : 'warn'),
      kpi('最低 HBM 可行精度', sum.lowest_hbm_precision || '—',
        (sum.lowest_hbm_GB == null ? '—' : (num(sum.lowest_hbm_GB) + ' GB'))
          + (leanSave == null ? '' : (' · 节省 ' + num(leanSave) + ' GB'
            + (leanPct == null ? '' : (' · ' + num(leanPct) + '%')))),
        sum.lowest_hbm_precision ? '' : 'warn'),
      kpi('算力放大 / KV 结论', scaleBadge,
        h('span', {}, 'decode ' + qtScaleLabel(sum.decode_scaling)
          + ' · prefill ' + qtScaleLabel(sum.prefill_scaling)
          + (sum.compute_knee_ratio == null ? '' : (' · 拐点 ' + num(sum.compute_knee_ratio) + '×'))
          + ' · ' + kvTake),
        sum.decode_scaling === 'memory_bound' ? 'warn' : ''),
      kpi('基线 HBM / 瓶颈',
        sum.baseline_hbm_GB == null && base.hbm_used_GB == null ? '—'
          : (num(base.hbm_used_GB != null ? base.hbm_used_GB : sum.baseline_hbm_GB) + ' GB'),
        '余量 ' + num(base.hbm_headroom_GB) + ' GB · '
          + (sum.baseline_bottleneck || base.bottleneck || base.limiting_factor || '—')
          + (base.energy_j_per_tok == null ? '' : (' · ' + num(base.energy_j_per_tok) + ' J/tok'))));
    put($('ins-quant-chart'), qtPrecChart(r.precision_sweep, sum.best_precision, sum.lowest_hbm_precision));
    put($('ins-quant-tbl'), qtPrecTable(r.precision_sweep, base, sum.best_precision, sum.lowest_hbm_precision));
    put($('ins-quant-ratio-chart'), qtRatioChart(r.compute_ratio_sweep, sum.compute_knee_ratio));
    put($('ins-quant-ratio'), qtRatioTable(r.compute_ratio_sweep, sum.compute_knee_ratio));
    put($('ins-quant-kv-chart'), qtKvChart(r.kv_precision_sweep, r.ctx));
    put($('ins-quant-kv'), qtKvTable(r.kv_precision_sweep, r.ctx));
    $('ins-quant-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + (sum.best_precision ? ('最快 ' + sum.best_precision) : '无可行预设')
      + staleTag(v0);
    $('ins-quant-status').dataset.done = '1';
  } catch (e) {
    $('ins-quant-status').textContent = '错误：' + e.message;
    $('ins-quant-status').dataset.done = '1';
  }
}

/* 0.549: Speculative decoding and MTP acceleration (/api/insight_spec, core/spec_insight.py).
   Text goes through h() / textContent. The insight_spec channel aborts the previous run. */
const SX_K_MAX = 16;
const SX_BATCH_MAX = 16777216;
const SX_LEN_DEFAULT = [1, 2, 3, 4, 6, 8];
const SX_RATE_DEFAULT = [0.4, 0.55, 0.7, 0.85];
const SX_BATCH_DEFAULT = [1, 2, 4, 8, 16, 32, 64, 128];
const SX_MTP_HINT = ['qwen3.8-27b', 'deepseek-v3'];
function sxIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function sxList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function sxJoin(xs) {
  const list = sxList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function sxBound(name) {
  if (!name) return '—';
  if (Object.prototype.hasOwnProperty.call(BOUND_ZH, name)) return boundTag(name);
  return String(name);
}
function sxRegime(kind) {
  const zh = { compute_bound: '算力受限', memory_bound: '带宽受限' };
  if (typeof kind !== 'string' || !Object.prototype.hasOwnProperty.call(zh, kind)) return kind ? String(kind) : '—';
  return zh[kind];
}
function sxSpeedup(now, base) {
  if (now == null || base == null || !(base > 0) || !isFinite(now) || !isFinite(base)) return null;
  return now / base;
}
function sxSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function sxCross(x, y, color) {
  const d = 4.5;
  return sxSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function sxNeedDraft(msg) {
  const s = String(msg || '');
  return s.indexOf('MTP') >= 0 || s.indexOf('DSpark') >= 0 || s.indexOf('draft_model') >= 0
    || s.indexOf('draft') >= 0 || s.indexOf('autoregressive') >= 0;
}
function sxErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0) {
    return '投机解码洞察需要自回归 LLM / VLM。请选择草稿模型，或切换到带 MTP 的模型（如 qwen3.8-27b、deepseek-v3）。';
  }
  if (sxNeedDraft(s)) {
    return '当前模型没有 MTP / DSpark，也没有选择草稿模型。请在本面板选择草稿模型，或切换到带 MTP 的模型（如 qwen3.8-27b、deepseek-v3）。';
  }
  return s;
}
function sxDraftId() {
  const el = $('ins-spec-draft');
  if (el && el.value) return String(el.value);
  if (S.sc && S.sc.serving && S.sc.serving.draft_model) return String(S.sc.serving.draft_model);
  return '';
}
function sxCanSpeculate() {
  const m = model();
  if (!m) return false;
  if (m.domain !== 'llm' && m.domain !== 'vlm') return false;
  return !!(m.mtp_layers || m.draft === 'dspark' || sxDraftId());
}
function fillSpecDrafts() {
  const sel = $('ins-spec-draft');
  if (!sel) return;
  const keep = sel.value;
  const opts = [h('option', { value: '' }, '（自动检测 MTP / DSpark）')];
  const cur = S.sc && S.sc.model;
  for (const m of S.models || []) {
    if (m.domain === 'llm' && m.id !== cur) opts.push(h('option', { value: m.id }, m.label || m.id));
  }
  put(sel, ...opts);
  if (keep && [...sel.options].some((o) => o.value === keep)) sel.value = keep;
}
function sxShowNeedDraft() {
  const box = $('ins-spec-hint');
  if (!box) return;
  box.hidden = false;
  const kids = [
    h('div', {}, '当前模型没有 MTP / DSpark，也没有选择草稿模型。投机解码需要目标自带 MTP、DSpark，或一份独立草稿。请在上方选择草稿模型，或切换到带 MTP 的模型。'),
  ];
  for (const id of SX_MTP_HINT) {
    if (S.byId[id]) {
      kids.push(h('button', {
        class: 'btn ghost', type: 'button',
        onclick: () => { setModel(id); schedule(); syncSpecInputs(); },
      }, '切换到 ' + id));
    }
  }
  kids.push(h('button', {
    class: 'btn ghost', type: 'button',
    onclick: () => { const el = $('ins-spec-draft'); if (el) el.focus(); },
  }, '选择草稿模型'));
  put(box, ...kids);
}
function syncSpecHint() {
  const box = $('ins-spec-hint');
  if (!box) return;
  if (sxCanSpeculate()) {
    box.hidden = true;
    put(box);
    return;
  }
  sxShowNeedDraft();
}
function sxSweepClass(row, bestK, bestA) {
  const bits = [];
  if (row.oom || row.feasible === false) bits.push('oom');
  if (bestK != null && row.draft_length === bestK && bestA != null && row.acceptance_rate === bestA) bits.push('best');
  if (row.regime_shift) bits.push('shift');
  return bits.join(' ') || null;
}
function sxSweepMarks(row, bestK, bestA) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else if (row.oom) marks.push('OOM');
  else marks.push('不可行');
  if (bestK != null && row.draft_length === bestK && bestA != null && row.acceptance_rate === bestA) marks.push('最优草稿');
  if (row.beats_baseline) marks.push('快于基线');
  if (row.regime_shift) marks.push('转到算力受限');
  if (row.verify_bound) marks.push(String(row.verify_bound));
  if (row.accept_model) marks.push(String(row.accept_model));
  return marks;
}
function sxSweepTable(rows, base, bestK, bestA) {
  const head = [];
  if (base) {
    head.push(h('tr', { class: 'base' },
      h('td', { class: 'l' }, 'baseline'),
      h('td', {}, '—'),
      h('td', {}, num(base.expected_tokens_per_step)),
      h('td', {}, num(base.decode_tok_s)),
      h('td', {}, num(base.tok_s_per_chip)),
      h('td', {}, num(base.tpot_ms)),
      h('td', {}, num(base.step_ms)),
      h('td', {}, '1×'),
      h('td', {}, '1×'),
      h('td', {}, sxBound(base.bottleneck || base.limiting_factor)),
      h('td', {}, sxRegime(base.regime)),
      h('td', {}, num(base.arithmetic_intensity)),
      h('td', { title: '已用 / 余量（GB）' }, num(base.hbm_used_GB) + ' / ' + num(base.hbm_headroom_GB)),
      h('td', { class: 'l' }, [
        base.feasible ? '可行' : (base.oom ? 'OOM' : '不可行'),
        '场景基线',
      ].map((lab) => h('span', { class: 'badge' }, lab)))));
  }
  const body = sxList(rows).map((row) => h('tr', { class: sxSweepClass(row, bestK, bestA) },
    h('td', { class: 'l' }, sxIntText(row.draft_length) + (row.engine_k != null && row.engine_k !== row.draft_length
      ? (' / ' + sxIntText(row.engine_k)) : '')),
    h('td', {}, num(row.acceptance_rate)),
    h('td', {}, num(row.expected_tokens_per_step)),
    h('td', {}, num(row.decode_tok_s)),
    h('td', {}, num(row.tok_s_per_chip)),
    h('td', {}, num(row.tpot_ms)),
    h('td', {}, num(row.step_ms)),
    h('td', {}, row.speedup == null ? '—' : (num(row.speedup) + '×')),
    h('td', {}, row.tpot_speedup == null ? '—' : (num(row.tpot_speedup) + '×')),
    h('td', {}, sxBound(row.verify_bound)),
    h('td', {}, sxRegime(row.verify_regime)),
    h('td', {}, num(row.verify_arithmetic_intensity)
      + (row.compute_util == null ? '' : (' · C ' + pct(row.compute_util)))
      + (row.memory_util == null ? '' : (' · M ' + pct(row.memory_util)))
      + (row.array_util == null ? '' : (' · A ' + pct(row.array_util)))),
    h('td', { title: '已用 / 余量（GB）' }, num(row.hbm_used_GB) + ' / ' + num(row.hbm_headroom_GB)),
    h('td', { class: 'l' }, sxSweepMarks(row, bestK, bestA).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['草稿长度', '接受率', '每步期望', 'decode tok/s', 'tok/s/芯片', 'TPOT ms', 'step ms',
      '相对基线', 'TPOT 加速', '验证瓶颈', '验证区间', '算术强度', 'HBM 已用 / 余量', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 13 ? 'l' : '' }, x)))),
  h('tbody', {}, head.concat(body))];
}
function sxHeatColor(row) {
  if (!row || row.oom || row.feasible === false || row.speedup == null || !isFinite(row.speedup)) return '#3a2030';
  if (row.speedup < 1) return '#7f1d1d';
  const t = Math.max(0, Math.min(1, (row.speedup - 1) / 1.2));
  const r = Math.round(30 + (52 - 30) * t);
  const g = Math.round(80 + (211 - 80) * t);
  const b = Math.round(120 + (153 - 120) * t);
  return 'rgb(' + r + ',' + g + ',' + b + ')';
}
function sxHeatmap(rows, bestK, bestA) {
  const pts = sxList(rows).filter((row) => row && isFinite(row.draft_length) && isFinite(row.acceptance_rate));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const ks = [];
  const rates = [];
  pts.forEach((row) => {
    if (ks.indexOf(row.draft_length) < 0) ks.push(row.draft_length);
    if (rates.indexOf(row.acceptance_rate) < 0) rates.push(row.acceptance_rate);
  });
  ks.sort((a, b) => a - b);
  rates.sort((a, b) => a - b);
  const W = 760, H = 280, P = { l: 72, r: 24, t: 36, b: 48 };
  const cw = (W - P.l - P.r) / Math.max(1, rates.length);
  const ch = (H - P.t - P.b) / Math.max(1, ks.length);
  const svg = sxSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(sxSvg('title', {}, '草稿长度 × 接受率：相对基线加速'));
  svg.append(sxSvg('text', { x: P.l, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 加速 > 1'));
  svg.append(sxSvg('text', { x: P.l + 88, y: 16, fill: '#f87171', 'font-size': 11 }, '红 不快于基线 / OOM'));
  svg.append(sxSvg('text', { x: P.l + 230, y: 16, fill: '#fbbf24', 'font-size': 11 }, '黄框 最优草稿'));
  svg.append(sxSvg('text', { x: P.l + 320, y: 16, fill: '#93c5fd', 'font-size': 11 }, '蓝点 转到算力受限'));
  ks.forEach((k, yi) => {
    svg.append(sxSvg('text', {
      x: P.l - 8, y: P.t + ch * (yi + 0.5) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11,
    }, 'k=' + sxIntText(k)));
    rates.forEach((a, xi) => {
      const row = pts.find((p) => p.draft_length === k && p.acceptance_rate === a);
      const x = P.l + xi * cw;
      const y = P.t + yi * ch;
      const best = bestK != null && k === bestK && bestA != null && a === bestA;
      const rect = sxSvg('rect', {
        x: x + 2, y: y + 2, width: Math.max(4, cw - 4), height: Math.max(4, ch - 4),
        fill: sxHeatColor(row),
        stroke: best ? '#fbbf24' : '#1f2b3b',
        'stroke-width': best ? 2 : 1,
      });
      const tip = row
        ? ('k ' + sxIntText(k) + ' · α ' + num(a)
          + ' · ' + num(row.decode_tok_s) + ' tok/s'
          + ' · TPOT ' + num(row.tpot_ms) + ' ms'
          + (row.speedup == null ? '' : (' · ' + num(row.speedup) + '×'))
          + ' · ' + (row.verify_bound || '—')
          + ' · ' + sxRegime(row.verify_regime)
          + (row.regime_shift ? ' · 转到算力受限' : '')
          + (row.oom ? ' · OOM' : (row.feasible ? ' · 可行' : ' · 不可行')))
        : ('k ' + sxIntText(k) + ' · α ' + num(a));
      rect.append(sxSvg('title', {}, tip));
      svg.append(rect);
      if (row && row.regime_shift) {
        svg.append(sxSvg('circle', {
          cx: x + cw - 8, cy: y + 8, r: 3, fill: '#93c5fd',
        }));
      }
      if (row && (row.oom || row.feasible === false)) {
        svg.append(sxCross(x + cw / 2, y + ch / 2, '#f87171'));
      } else if (row && row.speedup != null) {
        svg.append(sxSvg('text', {
          x: x + cw / 2, y: y + ch / 2 + 4, 'text-anchor': 'middle',
          fill: '#e7eef6', 'font-size': 10,
        }, num(row.speedup) + '×'));
      }
    });
  });
  rates.forEach((a, xi) => {
    svg.append(sxSvg('text', {
      x: P.l + cw * (xi + 0.5), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 10,
    }, num(a)));
  });
  svg.append(sxSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '接受率 α（行 = 草稿长度，格内为相对基线加速）'));
  return svg;
}
function sxBatchClass(cv, cross, home) {
  const bits = [];
  if (cv.spec_oom || cv.baseline_oom || cv.feasible === false) bits.push('oom');
  if (cross != null && cv.batch === cross) bits.push('cross');
  if (home != null && cv.batch === home) bits.push('home');
  return bits.join(' ') || null;
}
function sxBatchMarks(cv, cross, home, remains) {
  const marks = [];
  if (cv.feasible) marks.push('可行');
  else if (cv.spec_oom || cv.baseline_oom) marks.push('OOM');
  else marks.push('不可行');
  if (cv.beats_baseline) marks.push('快于基线');
  if (cross != null && cv.batch === cross) marks.push('交叉 batch');
  if (remains && cv.feasible && cv.beats_baseline) marks.push('加速仍在');
  if (home != null && cv.batch === home) marks.push('场景 batch');
  if (cv.regime_shift) marks.push('转到算力受限');
  if (cv.spec_bound) marks.push(String(cv.spec_bound));
  if (cv.baseline_feasible === false) marks.push('基线不可行');
  if (cv.spec_feasible === false) marks.push('投机不可行');
  return marks;
}
function sxBatchTable(rows, cross, home, remains) {
  const body = sxList(rows).map((cv) => h('tr', { class: sxBatchClass(cv, cross, home) },
    h('td', { class: 'l' }, sxIntText(cv.batch)),
    h('td', {}, num(cv.baseline_tok_s)),
    h('td', {}, num(cv.spec_tok_s)),
    h('td', {}, num(cv.baseline_tpot_ms)),
    h('td', {}, num(cv.spec_tpot_ms)),
    h('td', {}, cv.speedup == null ? '—' : (num(cv.speedup) + '×')),
    h('td', {}, cv.tpot_speedup == null ? '—' : (num(cv.tpot_speedup) + '×')),
    h('td', {}, num(cv.expected_tokens_per_step)),
    h('td', {}, sxBound(cv.baseline_bound)),
    h('td', {}, sxBound(cv.spec_bound)),
    h('td', {}, sxRegime(cv.baseline_regime) + ' → ' + sxRegime(cv.spec_regime)),
    h('td', {}, num(cv.spec_arithmetic_intensity)
      + (cv.baseline_arithmetic_intensity == null ? '' : (' / ' + num(cv.baseline_arithmetic_intensity)))
      + (cv.compute_util == null ? '' : (' · C ' + pct(cv.compute_util)))
      + (cv.memory_util == null ? '' : (' · M ' + pct(cv.memory_util)))),
    h('td', { class: 'l' }, sxBatchMarks(cv, cross, home, remains).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['batch', '基线 tok/s', '投机 tok/s', '基线 TPOT', '投机 TPOT', '相对基线', 'TPOT 加速',
      '每步期望', '基线瓶颈', '验证瓶颈', '区间变化', '验证强度', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 12 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function sxBatchChart(rows, cross, home) {
  const pts = sxList(rows).filter((cv) => cv && isFinite(cv.batch) && cv.batch > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 300, P = { l: 64, r: 72, t: 28, b: 46 };
  const batches = pts.map((cv) => cv.batch);
  let lo = Math.log2(Math.min.apply(null, batches));
  let hi = Math.log2(Math.max.apply(null, batches));
  if (home > 0 && isFinite(home)) {
    const g = Math.log2(home);
    lo = Math.min(lo, g);
    hi = Math.max(hi, g);
  }
  if (cross > 0 && isFinite(cross)) {
    const g = Math.log2(cross);
    lo = Math.min(lo, g);
    hi = Math.max(hi, g);
  }
  lo -= 0.12;
  hi += 0.12;
  const span = (hi - lo) || 1;
  const spds = pts.map((cv) => cv.speedup).filter((v) => isFinite(v));
  const rates = pts.map((cv) => cv.spec_tok_s).filter((v) => isFinite(v))
    .concat(pts.map((cv) => cv.baseline_tok_s).filter((v) => isFinite(v)));
  const ySpd = (Math.max.apply(null, spds.concat([1])) * 1.12) || 1;
  const yRate = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const Xof = (batch) => P.l + ((Math.log2(batch) - lo) / span) * (W - P.l - P.r);
  const Ys = (v) => H - P.b - (Math.max(0, Math.min(v, ySpd)) / ySpd) * (H - P.t - P.b);
  const Yr = (v) => H - P.b - (Math.max(0, Math.min(v, yRate)) / yRate) * (H - P.t - P.b);
  const svg = sxSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(sxSvg('title', {}, 'Batch 交叉：投机相对基线加速随 batch 衰减'));
  svg.append(sxSvg('text', { x: P.l, y: 14, fill: '#34d399', 'font-size': 11 }, '加速 ×'));
  svg.append(sxSvg('text', { x: P.l + 64, y: 14, fill: '#3d9cf0', 'font-size': 11 }, '投机 tok/s'));
  svg.append(sxSvg('text', { x: P.l + 148, y: 14, fill: '#8fa3b8', 'font-size': 11 }, '基线 tok/s'));
  svg.append(sxSvg('text', { x: P.l + 232, y: 14, fill: '#f59e0b', 'font-size': 11 }, '黄线 交叉 batch'));
  svg.append(sxSvg('text', { x: P.l + 330, y: 14, fill: '#93c5fd', 'font-size': 11 }, '蓝线 场景 batch'));
  svg.append(sxSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(sxSvg('line', { x1: W - P.r, y1: P.t, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(sxSvg('line', {
    x1: P.l, x2: W - P.r, y1: Ys(1), y2: Ys(1), stroke: '#f87171', 'stroke-dasharray': '3 3',
  }));
  for (let i = 0; i <= 4; i++) {
    const ys = (ySpd * i) / 4;
    const yr = (yRate * i) / 4;
    svg.append(sxSvg('line', { x1: P.l, x2: W - P.r, y1: Ys(ys), y2: Ys(ys), stroke: '#1f2b3b' }));
    svg.append(sxSvg('text', { x: P.l - 6, y: Ys(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
    svg.append(sxSvg('text', { x: W - P.r + 6, y: Yr(yr) + 4, fill: '#3d9cf0', 'font-size': 11 }, num(yr)));
  }
  const ordered = pts.slice().sort((a, b) => a.batch - b.batch);
  const spdSeg = [];
  const specSeg = [];
  const baseSeg = [];
  let curS = [];
  let curP = [];
  let curB = [];
  const flush = () => {
    if (curS.length > 1) spdSeg.push(curS);
    if (curP.length > 1) specSeg.push(curP);
    if (curB.length > 1) baseSeg.push(curB);
    curS = [];
    curP = [];
    curB = [];
  };
  ordered.forEach((cv) => {
    if (cv.feasible === false || !isFinite(cv.speedup)) {
      flush();
      return;
    }
    curS.push(Xof(cv.batch) + ',' + Ys(cv.speedup));
    if (isFinite(cv.spec_tok_s)) curP.push(Xof(cv.batch) + ',' + Yr(cv.spec_tok_s));
    if (isFinite(cv.baseline_tok_s)) curB.push(Xof(cv.batch) + ',' + Yr(cv.baseline_tok_s));
  });
  flush();
  spdSeg.forEach((seg) => svg.append(sxSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#34d399', 'stroke-width': 2,
  })));
  specSeg.forEach((seg) => svg.append(sxSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#3d9cf0', 'stroke-width': 2,
  })));
  baseSeg.forEach((seg) => svg.append(sxSvg('polyline', {
    points: seg.join(' '), fill: 'none', stroke: '#8fa3b8', 'stroke-width': 1.5, 'stroke-dasharray': '4 3',
  })));
  ordered.forEach((cv) => {
    const x = Xof(cv.batch);
    const tip = 'batch ' + sxIntText(cv.batch)
      + ' · 投机 ' + num(cv.spec_tok_s) + ' tok/s'
      + ' · 基线 ' + num(cv.baseline_tok_s) + ' tok/s'
      + (cv.speedup == null ? '' : (' · ' + num(cv.speedup) + '×'))
      + ' · TPOT ' + num(cv.spec_tpot_ms) + ' ms'
      + (cv.beats_baseline ? ' · 快于基线' : '')
      + (cv.spec_oom || cv.baseline_oom ? ' · OOM' : '');
    if (cv.feasible === false || !isFinite(cv.speedup)) {
      const mark = sxCross(x, H - P.b, '#f87171');
      mark.append(sxSvg('title', {}, tip));
      svg.append(mark);
    } else {
      const c = sxSvg('circle', {
        cx: x, cy: Ys(cv.speedup), r: cross != null && cv.batch === cross ? 6 : 4,
        fill: cv.beats_baseline ? '#34d399' : '#f59e0b',
        stroke: home != null && cv.batch === home ? '#93c5fd' : 'none',
        'stroke-width': home != null && cv.batch === home ? 2 : 0,
      });
      c.append(sxSvg('title', {}, tip));
      svg.append(c);
    }
    svg.append(sxSvg('text', {
      x: x, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: cross != null && cv.batch === cross ? '#fbbf24' : (home != null && cv.batch === home ? '#93c5fd' : '#8fa3b8'),
      'font-size': 10,
    }, sxIntText(cv.batch)));
  });
  if (cross > 0 && isFinite(cross)) {
    const t = (Math.log2(cross) - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(sxSvg('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#fbbf24', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
    }
  }
  if (home > 0 && isFinite(home)) {
    const t = (Math.log2(home) - lo) / span;
    if (t >= -0.02 && t <= 1.02) {
      const x = P.l + t * (W - P.l - P.r);
      svg.append(sxSvg('line', {
        x1: x, x2: x, y1: P.t, y2: H - P.b,
        stroke: '#93c5fd', 'stroke-dasharray': '4 3', 'stroke-width': 1.5,
      }));
    }
  }
  svg.append(sxSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'batch（对数；左轴相对基线加速，右轴 tok/s）'));
  return svg;
}
function sxBeClass(be, bestK) {
  const bits = [];
  if (be.alpha_breakeven == null) bits.push('miss');
  if (bestK != null && be.draft_length === bestK) bits.push('best');
  return bits.join(' ') || null;
}
function sxBeMarks(be, bestK) {
  const marks = [];
  if (be.feasible_at_one) marks.push('α=1 可行');
  else marks.push('α=1 不可行');
  if (be.alpha_breakeven == null) marks.push('无盈亏平衡');
  else marks.push('盈亏平衡');
  if (bestK != null && be.draft_length === bestK) marks.push('最优草稿');
  return marks;
}
function sxBeTable(rows, bestK) {
  const body = sxList(rows).map((be) => h('tr', { class: sxBeClass(be, bestK) },
    h('td', { class: 'l' }, sxIntText(be.draft_length)),
    h('td', {}, be.alpha_breakeven == null ? '—' : num(be.alpha_breakeven)),
    h('td', {}, be.speedup_at_one == null ? '—' : (num(be.speedup_at_one) + '×')),
    h('td', {}, num(be.tpot_ms_at_one)),
    h('td', {}, num(be.expected_tokens_at_one)),
    h('td', { class: 'l' }, sxBeMarks(be, bestK).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['草稿长度', 'alpha_breakeven', 'α=1 加速', 'α=1 TPOT ms', 'α=1 每步期望', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function sxReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function sxReadRates(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n > 0) || n > 1) return undefined;
    out.push(n);
  }
  return out;
}
function sxReadAccept(el) {
  if (!el) return 0.7;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return 0.7;
  const n = Number(raw);
  if (!isFinite(n) || !(n > 0) || n > 1) return undefined;
  return n;
}
function syncSpecInputs() {
  fillSpecDrafts();
  const accEl = $('ins-spec-accept');
  if (accEl && !accEl.dataset.touched && S.sc && S.sc.serving
      && isFinite(S.sc.serving.spec_accept) && S.sc.serving.spec_accept > 0 && S.sc.serving.spec_accept <= 1) {
    accEl.value = String(S.sc.serving.spec_accept);
  }
  const draftEl = $('ins-spec-draft');
  if (draftEl && !draftEl.dataset.touched) {
    const want = (S.sc && S.sc.serving && S.sc.serving.draft_model) || '';
    if ([...draftEl.options].some((o) => o.value === want)) draftEl.value = want;
  }
  const modelEl = $('ins-spec-accept-model');
  if (modelEl && !modelEl.dataset.touched && S.sc && S.sc.serving && S.sc.serving.spec_tree_accept_model) {
    const want = String(S.sc.serving.spec_tree_accept_model);
    if ([...modelEl.options].some((o) => o.value === want)) modelEl.value = want;
  }
  syncSpecHint();
}
async function runInsightSpec() {
  const v0 = S.ver;
  const accEl = $('ins-spec-accept');
  const lenEl = $('ins-spec-lengths');
  const rateEl = $('ins-spec-rates');
  const batEl = $('ins-spec-batches');
  const draftEl = $('ins-spec-draft');
  const modelEl = $('ins-spec-accept-model');
  const ref = sxReadAccept(accEl);
  const lengths = sxReadInts(lenEl, 1, SX_K_MAX, 64);
  const rates = sxReadRates(rateEl);
  const batches = sxReadInts(batEl, 1, SX_BATCH_MAX, 64);
  const draft = draftEl && draftEl.value ? String(draftEl.value) : '';
  const acceptModel = modelEl && modelEl.value ? String(modelEl.value) : 'chain';
  if (ref === undefined || lengths === undefined || rates === undefined || batches === undefined) {
    $('ins-spec-status').textContent = '错误：参考接受率、草稿长度、接受率扫描或 batch 扫描不合法';
    $('ins-spec-status').dataset.done = '1';
    return;
  }
  if (!sxCanSpeculate()) {
    sxShowNeedDraft();
    $('ins-spec-status').textContent = '错误：当前模型不能做投机解码，请选择草稿模型或切换到带 MTP 的模型';
    $('ins-spec-status').dataset.done = '1';
    return;
  }
  if (accEl && document.activeElement !== accEl) accEl.value = String(ref);
  $('ins-spec-status').textContent = '计算中（投机解码与 MTP）…';
  delete $('ins-spec-status').dataset.done;
  try {
    const topk = (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.spec_topk) && S.sc.serving.spec_topk > 1)
      ? S.sc.serving.spec_topk : null;
    const nDraft = (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.spec_draft_tokens)
      && S.sc.serving.spec_draft_tokens >= 2) ? S.sc.serving.spec_draft_tokens : null;
    const r = await track(req('insight_spec', '/api/insight_spec', body({
      draft_lengths: lengths, acceptance_rates: rates, accept_model: acceptModel,
      draft_model: draft, batch_sizes: batches, reference_accept: ref,
      spec_topk: topk, spec_draft_tokens: nDraft,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const xo = r.batch_crossover || {};
    const opt = r.optimal || {};
    const lay = r.layout || {};
    const hint = $('ins-spec-hint');
    if (hint) { hint.hidden = true; put(hint); }
    const bits = [
      sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + sxIntText(r.n_chips) + ' 芯片',
      '布局 TP' + sxIntText(lay.tp) + ' PP' + sxIntText(lay.pp) + ' EP' + sxIntText(lay.ep) + ' DP' + sxIntText(lay.dp),
      '请求 ' + (r.requested_phase || '—') + ' · batch ' + sxIntText(r.batch)
        + ' · ctx ' + sxIntText(r.ctx) + ' · prompt ' + sxIntText(r.prompt),
      'MTP ×' + sxIntText(r.mtp_layers) + (r.draft ? (' · ' + r.draft) : '')
        + (r.draft_model ? (' · 草稿 ' + r.draft_model) : ' · 自动检测 MTP / DSpark'),
      '接受模型 ' + (r.accept_model || '—') + ' · topk ' + sxIntText(r.spec_topk)
        + ' · 树 token ' + sxIntText(r.spec_draft_tokens),
      '草稿长度 ' + sxJoin(r.draft_lengths) + ' · 接受率 ' + sxJoin(r.acceptance_rates),
      'batch ' + sxJoin(r.batch_sizes) + ' · 参考 α ' + num(r.reference_accept),
      '评估 ' + sxIntText(r.evals) + ' 次',
    ];
    $('ins-spec-summary').textContent = bits.join(' · ');
    const crossText = sum.remains_faster
      ? '可行范围内始终更快'
      : (sum.crossover_batch == null ? '无交叉点' : ('交叉 batch ' + sxIntText(sum.crossover_batch)));
    put($('ins-spec-kpis'),
      kpi('最优草稿 / 每步期望',
        sum.best_draft_length == null ? '—' : ('k = ' + sxIntText(sum.best_draft_length)),
        (sum.best_expected_tokens_per_step == null ? '没有可行投机点'
          : ('每步 ' + num(sum.best_expected_tokens_per_step) + ' token'))
          + (sum.best_acceptance_rate == null ? '' : (' · α ' + num(sum.best_acceptance_rate)))
          + (opt.draft_length == null ? '' : (' · 最优 k ' + sxIntText(opt.draft_length))),
        sum.best_draft_length ? 'good' : 'warn'),
      kpi('相对基线加速 / 有效 TPOT',
        sum.best_speedup == null ? '—' : (num(sum.best_speedup) + '×'),
        (sum.best_tpot_ms == null ? '—' : ('TPOT ' + num(sum.best_tpot_ms) + ' ms'))
          + (sum.best_decode_tok_s == null ? '' : (' · ' + num(sum.best_decode_tok_s) + ' tok/s'))
          + (opt.speedup == null ? '' : (' · 最优 ' + num(opt.speedup) + '×')),
        sum.best_speedup != null && sum.best_speedup > 1 ? 'good' : 'warn'),
      kpi('基线 decode / 瓶颈',
        sum.baseline_decode_tok_s == null && base.decode_tok_s == null ? '—'
          : (num(base.decode_tok_s != null ? base.decode_tok_s : sum.baseline_decode_tok_s) + ' tok/s'),
        'TPOT ' + num(base.tpot_ms != null ? base.tpot_ms : sum.baseline_tpot_ms) + ' ms · '
          + (sum.baseline_bottleneck || base.bottleneck || base.limiting_factor || '—')
          + ' · ' + sxRegime(sum.baseline_regime || base.regime)
          + (base.step_ms == null ? '' : (' · step ' + num(base.step_ms) + ' ms'))
          + (base.tok_s_per_chip == null ? '' : (' · ' + num(base.tok_s_per_chip) + ' tok/s/芯片')),
        base.feasible === false ? 'warn' : ''),
      kpi('Batch 交叉',
        sum.remains_faster ? '始终更快' : (sum.crossover_batch == null ? '—' : sxIntText(sum.crossover_batch)),
        crossText
          + (xo.draft_length == null ? '' : (' · 曲线 k ' + sxIntText(xo.draft_length)))
          + (xo.acceptance_rate == null ? '' : (' · α ' + num(xo.acceptance_rate)))
          + (xo.remains_faster ? ' · 加速仍在' : '')
          + (xo.crossover_batch == null ? '' : (' · 交叉 ' + sxIntText(xo.crossover_batch))),
        sum.remains_faster ? 'good' : ''),
      kpi('盈亏平衡 / 验证区间',
        sum.alpha_breakeven == null ? '—' : ('α ' + num(sum.alpha_breakeven)),
        '验证 ' + sxRegime(sum.verify_regime || opt.verify_regime)
          + (sum.regime_shift || opt.regime_shift ? ' · 已转到算力受限' : '')
          + (sum.verify_arithmetic_intensity == null ? '' : (' · 强度 ' + num(sum.verify_arithmetic_intensity)))
          + (sum.baseline_arithmetic_intensity == null && base.arithmetic_intensity == null ? ''
            : (' · 基线强度 ' + num(base.arithmetic_intensity != null
              ? base.arithmetic_intensity : sum.baseline_arithmetic_intensity)))
          + (sum.reference_accept == null ? '' : (' · 参考 α ' + num(sum.reference_accept)))
          + (opt.verify_bound == null ? '' : (' · ' + opt.verify_bound))
          + (base.hbm_used_GB == null ? '' : (' · HBM ' + num(base.hbm_used_GB) + ' GB'))
          + (sum.chip_balance_flop_per_byte == null && base.chip_balance_flop_per_byte == null ? ''
            : (' · 芯片平衡 ' + num(base.chip_balance_flop_per_byte != null
              ? base.chip_balance_flop_per_byte : sum.chip_balance_flop_per_byte) + ' flop/B'))
          + (base.compute_util == null ? '' : (' · 算力 ' + pct(base.compute_util)))
          + (base.memory_util == null ? '' : (' · 访存 ' + pct(base.memory_util)))
          + (base.array_util == null ? '' : (' · 阵列 ' + pct(base.array_util)))
          + (opt.tpot_ms == null ? '' : (' · 最优 TPOT ' + num(opt.tpot_ms) + ' ms'))
          + (opt.decode_tok_s == null ? '' : (' · ' + num(opt.decode_tok_s) + ' tok/s'))
          + (opt.acceptance_rate == null ? '' : (' · 最优 α ' + num(opt.acceptance_rate)))
          + (opt.expected_tokens_per_step == null ? '' : (' · 每步 ' + num(opt.expected_tokens_per_step))),
        sum.regime_shift ? 'warn' : ''));
    put($('ins-spec-chart'), sxHeatmap(r.sweep, sum.best_draft_length, sum.best_acceptance_rate));
    put($('ins-spec-tbl'), sxSweepTable(r.sweep, base, sum.best_draft_length, sum.best_acceptance_rate));
    put($('ins-spec-batch-chart'), sxBatchChart(xo.curve, xo.crossover_batch, r.batch));
    put($('ins-spec-batch'), sxBatchTable(xo.curve, xo.crossover_batch, r.batch, xo.remains_faster));
    put($('ins-spec-be'), sxBeTable(r.breakeven, sum.best_draft_length));
    $('ins-spec-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + (sum.best_draft_length == null ? '无可行草稿' : ('最优 k ' + sxIntText(sum.best_draft_length)))
      + (sum.best_speedup == null ? '' : (' · ' + num(sum.best_speedup) + '×'))
      + staleTag(v0);
    $('ins-spec-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-spec-status').textContent = '错误：' + sxErrText(raw);
    $('ins-spec-status').dataset.done = '1';
    if (sxNeedDraft(raw)) sxShowNeedDraft();
  }
}

/* 0.553: Prefill-decode disaggregation and ratio sizing (/api/insight_pd, core/pd_insight.py).
   Text goes through h() / textContent. The insight_pd channel aborts the previous run. */
const PD_CHIPS_MIN = 2;
const PD_CHIPS_MAX = 256;
const PD_PROMPT_MAX = 16777216;
const PD_KV_DEFAULT = [25, 50, 100, 200, 400];
const PD_PROMPT_DEFAULT = [512, 2048, 8192, 32768];
function pdIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function pdList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function pdJoin(xs) {
  const list = pdList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function pdBound(name) {
  if (!name) return '—';
  if (Object.prototype.hasOwnProperty.call(BOUND_ZH, name)) return boundTag(name);
  return String(name);
}
function pdBottleneck(name) {
  const zh = {
    prefill: 'prefill 池', decode: 'decode 池', kv_transfer: 'KV 传输',
    host: '主机', host_write: '主机写回',
  };
  if (typeof name !== 'string' || !Object.prototype.hasOwnProperty.call(zh, name)) return name ? String(name) : '—';
  return zh[name];
}
function pdSpeedup(now, base) {
  if (now == null || base == null || !(base > 0) || !isFinite(now) || !isFinite(base)) return null;
  return now / base;
}
function pdSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function pdCross(x, y, color) {
  const d = 4.5;
  return pdSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function pdErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0) {
    return 'Prefill-Decode 分离洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型。';
  }
  if (s.indexOf('total_chips') >= 0 && (s.indexOf('[2,') >= 0 || s.indexOf('must be an integer') >= 0
      || s.indexOf('< 2') >= 0 || s.indexOf('must be') >= 0)) {
    return '总卡数须为不小于 2 的整数（最多 256），并且能放下 prefill 与 decode 两个池。';
  }
  if (s.indexOf('multiple of both replica') >= 0) {
    return '总卡数须同时是 prefill 与 decode 副本卡数的倍数。';
  }
  if (s.indexOf('at least one prefill replica') >= 0) {
    return '总卡数至少要放下一个 prefill 副本和一个 decode 副本。';
  }
  if (s.indexOf('no feasible') >= 0) {
    return '当前卡数下没有可行的 PD 切分。请增加总卡数，或先保证两个池都能放下模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请增加总卡数、降低 batch / 上下文，或换更大显存。';
  }
  if (s.indexOf('kv_bw') >= 0) {
    return 'KV 带宽须为正有限数。';
  }
  if (s.indexOf('prompt_lens') >= 0) {
    return 'prompt 长度列表不合法。';
  }
  return s;
}
function pdPoolOr8() {
  if (S.sc && S.sc.pd && S.sc.pd.enabled) {
    const p = Number(S.sc.pd.prefill_cards) || 0;
    const d = Number(S.sc.pd.decode_cards) || 0;
    const n = p + d;
    if (n >= PD_CHIPS_MIN && n <= PD_CHIPS_MAX) return n;
  }
  if (S.sc && S.sc.layout) {
    const n = cards();
    if (n >= PD_CHIPS_MIN) return Math.min(PD_CHIPS_MAX, n);
  }
  return 8;
}
function pdReadChips(el) {
  if (!el) return pdPoolOr8();
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return pdPoolOr8();
  const n = Number(raw);
  if (!Number.isInteger(n) || n < PD_CHIPS_MIN || n > PD_CHIPS_MAX) return undefined;
  return n;
}
function pdReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function pdReadBws(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n > 0) || n >= 1e7) return undefined;
    out.push(n);
  }
  return out;
}
function syncPdInputs() {
  const chips = $('ins-pd-chips');
  if (chips && !chips.dataset.touched) chips.value = String(pdPoolOr8());
  const kvEl = $('ins-pd-kv');
  if (kvEl && !kvEl.dataset.touched && !String(kvEl.value || '').trim()) {
    kvEl.value = PD_KV_DEFAULT.join(', ');
  }
  const prEl = $('ins-pd-prompts');
  if (prEl && !prEl.dataset.touched) {
    const vals = PD_PROMPT_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.prompt) && S.sc.serving.prompt >= 1
        && S.sc.serving.prompt <= PD_PROMPT_MAX && vals.indexOf(S.sc.serving.prompt) < 0) {
      vals.push(S.sc.serving.prompt);
    }
    vals.sort((a, b) => a - b);
    prEl.value = vals.join(', ');
  }
}
function pdRatioClass(row, bestP, bestD) {
  const bits = [];
  if (row.feasible === false) bits.push('oom');
  if (bestP != null && bestD != null && row.n_prefill_instances === bestP && row.n_decode_instances === bestD) {
    bits.push('best');
  }
  return bits.join(' ') || null;
}
function pdRatioMarks(row, bestP, bestD) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else marks.push('不可行');
  if (bestP != null && bestD != null && row.n_prefill_instances === bestP && row.n_decode_instances === bestD) {
    marks.push('最优切分');
  }
  if (row.pd_wins) marks.push('PD 占优');
  if (row.beats_colocated_throughput) marks.push('吞吐高于合并');
  if (row.beats_colocated_ttft) marks.push('TTFT 更好');
  if (row.beats_colocated_tpot) marks.push('TPOT 更好');
  if (row.bottleneck) marks.push(pdBottleneck(row.bottleneck));
  if (row.engine_bottleneck) marks.push(String(row.engine_bottleneck));
  if (row.prefill_bound) marks.push('P ' + String(row.prefill_bound));
  if (row.decode_bound) marks.push('D ' + String(row.decode_bound));
  if (row.prefill_share != null) marks.push('P 份额 ' + pct(row.prefill_share));
  if (row.prefill_batch != null) marks.push('P batch ' + pdIntText(row.prefill_batch));
  return marks;
}
function pdRatioTable(rows, base, bestP, bestD) {
  const head = [];
  if (base) {
    head.push(h('tr', { class: 'base' },
      h('td', { class: 'l' }, '合并部署'),
      h('td', {}, pdIntText(base.cards) + ' 卡 / ' + pdIntText(base.replicas) + ' 副本'),
      h('td', {}, '—'),
      h('td', {}, '—'),
      h('td', {}, '—'),
      h('td', {}, num(base.throughput_req_s)),
      h('td', {}, num(base.throughput_tok_s)),
      h('td', {}, num(base.ttft_ms)),
      h('td', {}, num(base.tpot_eff_ms != null ? base.tpot_eff_ms : base.tpot_ms)),
      h('td', {}, '1×'),
      h('td', {}, pdBound(base.prefill_bound) + ' / ' + pdBound(base.decode_bound)),
      h('td', { class: 'l' }, [
        base.fits ? '可行' : '不可行',
        '场景基线',
      ].map((lab) => h('span', { class: 'badge' }, lab)))));
  }
  const body = pdList(rows).map((row) => h('tr', { class: pdRatioClass(row, bestP, bestD) },
    h('td', { class: 'l' }, pdIntText(row.n_prefill_instances) + ' + ' + pdIntText(row.n_decode_instances)),
    h('td', {}, pdIntText(row.prefill_cards) + ' / ' + pdIntText(row.decode_cards)),
    h('td', {}, num(row.prefill_cap_req_s)),
    h('td', {}, num(row.decode_cap_req_s)),
    h('td', {}, num(row.kv_cap_req_s)),
    h('td', {}, num(row.req_s != null ? row.req_s : row.throughput_req_s)),
    h('td', {}, num(row.throughput_tok_s)
      + (row.goodput_tok_s == null ? '' : (' · gp ' + num(row.goodput_tok_s)))
      + (row.goodput_per_card == null ? '' : (' · ' + num(row.goodput_per_card) + '/卡'))),
    h('td', {}, num(row.ttft_ms)
      + (row.prefill_ttft_ms == null ? '' : (' · P ' + num(row.prefill_ttft_ms)))
      + (row.kv_transfer_ms == null ? '' : (' · KV ' + num(row.kv_transfer_ms)))
      + (row.kv_exposed_ms == null ? '' : (' · 暴露 ' + num(row.kv_exposed_ms)))
      + (row.kv_share_of_ttft == null ? '' : (' · ' + pct(row.kv_share_of_ttft)))
      + (row.kv_GBps == null ? '' : (' · ' + num(row.kv_GBps) + ' GB/s'))
      + (row.ttft_speedup == null ? '' : (' · ' + num(row.ttft_speedup) + '×'))),
    h('td', {}, num(row.tpot_ms)
      + (row.tpot_speedup == null ? '' : (' · ' + num(row.tpot_speedup) + '×'))
      + (row.prefill_util == null ? '' : (' · P ' + pct(row.prefill_util)))
      + (row.decode_util == null ? '' : (' · D ' + pct(row.decode_util)))
      + (row.kv_util == null ? '' : (' · KV ' + pct(row.kv_util)))),
    h('td', {}, row.speedup_vs_colocated == null ? '—' : (num(row.speedup_vs_colocated) + '×')),
    h('td', {}, pdBottleneck(row.bottleneck)),
    h('td', { class: 'l' }, pdRatioMarks(row, bestP, bestD).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['切分 P+D', '卡数 P / D', 'prefill req/s', 'decode req/s', 'KV 池 req/s',
      '系统 req/s', 'tok/s', 'TTFT ms（含 KV）', 'decode TPOT ms', '相对合并', '瓶颈池', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 11 ? 'l' : '' }, x)))),
  h('tbody', {}, head.concat(body))];
}
function pdRatioChart(rows, bestP, bestD) {
  const pts = pdList(rows).filter((row) => row && isFinite(row.n_prefill_instances) && isFinite(row.n_decode_instances));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const rates = pts.map((row) => row.throughput_tok_s).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = pdSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(pdSvg('title', {}, 'PD 比例扫描：各切分相对合并部署的吞吐'));
  svg.append(pdSvg('text', { x: P.l, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 最优切分'));
  svg.append(pdSvg('text', { x: P.l + 88, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 其他可行切分'));
  svg.append(pdSvg('text', { x: P.l + 210, y: 16, fill: '#f87171', 'font-size': 11 }, '红 不可行'));
  svg.append(pdSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(pdSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(pdSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const best = bestP != null && bestD != null
      && row.n_prefill_instances === bestP && row.n_decode_instances === bestD;
    const tok = isFinite(row.throughput_tok_s) ? row.throughput_tok_s : 0;
    const y = Y(tok);
    const rect = pdSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: row.feasible === false ? '#7f1d1d' : (best ? '#34d399' : '#3d9cf0'),
      stroke: best ? '#fbbf24' : '#1f2b3b',
      'stroke-width': best ? 2 : 1,
    });
    const tip = 'P' + pdIntText(row.n_prefill_instances) + '+D' + pdIntText(row.n_decode_instances)
      + ' · ' + num(row.throughput_tok_s) + ' tok/s'
      + (row.speedup_vs_colocated == null ? '' : (' · ' + num(row.speedup_vs_colocated) + '×'))
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · ' + pdBottleneck(row.bottleneck)
      + (row.engine_bottleneck ? (' · ' + row.engine_bottleneck) : '')
      + (row.feasible === false ? ' · 不可行' : ' · 可行');
    rect.append(pdSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false) svg.append(pdCross(x + bw / 2, H - P.b - 8, '#f87171'));
    svg.append(pdSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: best ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, pdIntText(row.n_prefill_instances) + '+' + pdIntText(row.n_decode_instances)));
  });
  svg.append(pdSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '切分 n_prefill + n_decode（柱高为系统 tok/s）'));
  return svg;
}
function pdKvClass(kv, floor) {
  const bits = [];
  if (floor != null && kv.kv_bw_gbps === floor) bits.push('floor');
  if (kv.kv_stops_dominating === false) bits.push('hot');
  return bits.join(' ') || null;
}
function pdKvMarks(kv, floor) {
  const marks = [];
  if (kv.kv_stops_dominating) marks.push('KV 不再主导');
  else marks.push('KV 仍占 TTFT');
  if (floor != null && kv.kv_bw_gbps === floor) marks.push('带宽下限');
  if (kv.bottleneck) marks.push(pdBottleneck(kv.bottleneck));
  if (kv.kv_share_of_ttft != null) marks.push('暴露 ' + pct(kv.kv_share_of_ttft));
  if (kv.engine_bottleneck) marks.push(String(kv.engine_bottleneck));
  return marks;
}
function pdKvTable(rows, floor) {
  const body = pdList(rows).map((kv) => h('tr', { class: pdKvClass(kv, floor) },
    h('td', { class: 'l' }, num(kv.kv_bw_gbps)),
    h('td', {}, num(kv.kv_transfer_ms)),
    h('td', {}, num(kv.kv_exposed_ms)),
    h('td', {}, kv.kv_share_of_ttft == null ? '—' : pct(kv.kv_share_of_ttft)),
    h('td', {}, num(kv.ttft_ms)),
    h('td', {}, num(kv.tpot_ms)),
    h('td', {}, num(kv.throughput_tok_s)),
    h('td', {}, num(kv.req_s)),
    h('td', {}, num(kv.kv_cap_req_s)),
    h('td', {}, kv.speedup_vs_colocated == null ? '—' : (num(kv.speedup_vs_colocated) + '×')),
    h('td', {}, pdBottleneck(kv.bottleneck)),
    h('td', { class: 'l' }, pdKvMarks(kv, floor).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['KV GB/s', '传输 ms', '暴露 ms', '占 TTFT', 'TTFT ms', 'TPOT ms',
      'tok/s', 'req/s', 'KV 池 req/s', '相对合并', '瓶颈池', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 11 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function pdKvChart(rows, floor) {
  const pts = pdList(rows).filter((kv) => kv && isFinite(kv.kv_bw_gbps) && kv.kv_bw_gbps > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 260, P = { l: 64, r: 24, t: 36, b: 48 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const shares = pts.map((kv) => kv.kv_share_of_ttft).filter((v) => isFinite(v));
  const yMax = Math.max(0.12, (Math.max.apply(null, shares.concat([0.1])) * 1.12) || 0.12);
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = pdSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(pdSvg('title', {}, 'KV 传输暴露时间占 TTFT 的份额'));
  svg.append(pdSvg('text', { x: P.l, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 带宽下限'));
  svg.append(pdSvg('text', { x: P.l + 88, y: 16, fill: '#f59e0b', 'font-size': 11 }, '黄 KV 仍占 TTFT ≥ 10%'));
  svg.append(pdSvg('text', { x: P.l + 250, y: 16, fill: '#93c5fd', 'font-size': 11 }, '虚线 10%'));
  svg.append(pdSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  svg.append(pdSvg('line', {
    x1: P.l, x2: W - P.r, y1: Y(0.1), y2: Y(0.1), stroke: '#93c5fd', 'stroke-dasharray': '3 3',
  }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(pdSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(pdSvg('text', {
      x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11,
    }, pct(ys)));
  }
  pts.forEach((kv, i) => {
    const x = P.l + i * bw;
    const share = isFinite(kv.kv_share_of_ttft) ? kv.kv_share_of_ttft : 0;
    const y = Y(share);
    const isFloor = floor != null && kv.kv_bw_gbps === floor;
    const rect = pdSvg('rect', {
      x: x + 8, y: y, width: Math.max(6, bw - 16), height: Math.max(2, H - P.b - y),
      fill: isFloor ? '#34d399' : (kv.kv_stops_dominating ? '#3d9cf0' : '#f59e0b'),
      stroke: isFloor ? '#fbbf24' : '#1f2b3b',
      'stroke-width': isFloor ? 2 : 1,
    });
    const tip = num(kv.kv_bw_gbps) + ' GB/s'
      + ' · 暴露 ' + (kv.kv_share_of_ttft == null ? '—' : pct(kv.kv_share_of_ttft))
      + ' · TTFT ' + num(kv.ttft_ms) + ' ms'
      + ' · ' + pdBottleneck(kv.bottleneck)
      + (kv.kv_stops_dominating ? ' · KV 不再主导' : ' · KV 仍占 TTFT');
    rect.append(pdSvg('title', {}, tip));
    svg.append(rect);
    svg.append(pdSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isFloor ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, num(kv.kv_bw_gbps)));
  });
  svg.append(pdSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'KV 带宽 GB/s（柱高为 KV 暴露时间占 TTFT 的份额）'));
  return svg;
}
function pdXoClass(cv, cross, home) {
  const bits = [];
  if (cv.feasible === false) bits.push('oom');
  if (cv.pd_wins) bits.push('win');
  if (cross != null && cv.prompt_len === cross) bits.push('cross');
  if (home != null && cv.prompt_len === home) bits.push('home');
  return bits.join(' ') || null;
}
function pdXoMarks(cv, cross, home, xo) {
  const marks = [];
  if (cv.feasible) marks.push('可行');
  else marks.push('不可行');
  if (cv.pd_wins) marks.push('PD 占优');
  if (cv.beats_colocated_throughput) marks.push('吞吐占优');
  if (cv.beats_colocated_ttft || cv.beats_colocated_tpot) marks.push('TTFT/TPOT 隔离');
  if (cross != null && cv.prompt_len === cross) marks.push('交叉 prompt');
  if (xo && xo.throughput_crossover_prompt_len != null
      && cv.prompt_len === xo.throughput_crossover_prompt_len) marks.push('吞吐交叉');
  if (xo && xo.isolation_crossover_prompt_len != null
      && cv.prompt_len === xo.isolation_crossover_prompt_len) marks.push('隔离交叉');
  if (home != null && cv.prompt_len === home) marks.push('场景 prompt');
  if (cv.bottleneck) marks.push(pdBottleneck(cv.bottleneck));
  if (cv.output_len != null) marks.push('输出 ' + pdIntText(cv.output_len));
  if (cv.colocated_decode_share != null) marks.push('decode 份额 ' + pct(cv.colocated_decode_share));
  if (cv.ttft_speedup != null) marks.push('TTFT ' + num(cv.ttft_speedup) + '×');
  if (cv.tpot_speedup != null) marks.push('TPOT ' + num(cv.tpot_speedup) + '×');
  return marks;
}
function pdXoTable(rows, cross, home, xo) {
  const body = pdList(rows).map((cv) => h('tr', { class: pdXoClass(cv, cross, home) },
    h('td', { class: 'l' }, pdIntText(cv.prompt_len)),
    h('td', {}, num(cv.io_ratio)),
    h('td', {}, num(cv.colocated_tok_s)),
    h('td', {}, num(cv.pd_tok_s)),
    h('td', {}, num(cv.colocated_ttft_ms)),
    h('td', {}, num(cv.pd_ttft_ms)),
    h('td', {}, num(cv.colocated_tpot_eff_ms != null ? cv.colocated_tpot_eff_ms : cv.colocated_tpot_ms)),
    h('td', {}, num(cv.pd_tpot_ms)),
    h('td', {}, cv.n_prefill_instances == null ? '—'
      : (pdIntText(cv.n_prefill_instances) + ' + ' + pdIntText(cv.n_decode_instances))),
    h('td', {}, cv.speedup_vs_colocated == null ? '—' : (num(cv.speedup_vs_colocated) + '×')),
    h('td', {}, pdBottleneck(cv.bottleneck)),
    h('td', { class: 'l' }, pdXoMarks(cv, cross, home, xo).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['prompt', 'I/O', '合并 tok/s', 'PD tok/s', '合并 TTFT', 'PD TTFT',
      '合并有效 TPOT', 'PD TPOT', '最优切分', '相对合并', '瓶颈池', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 11 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
async function runInsightPd() {
  const v0 = S.ver;
  const chipsEl = $('ins-pd-chips');
  const kvEl = $('ins-pd-kv');
  const prEl = $('ins-pd-prompts');
  const chips = pdReadChips(chipsEl);
  const bws = pdReadBws(kvEl);
  const prompts = pdReadInts(prEl, 1, PD_PROMPT_MAX, 64);
  if (chips === undefined || bws === undefined || prompts === undefined) {
    $('ins-pd-status').textContent = '错误：总卡数须为 2..256 的整数，KV 带宽与 prompt 长度列表须合法';
    $('ins-pd-status').dataset.done = '1';
    return;
  }
  if (chipsEl && document.activeElement !== chipsEl) chipsEl.value = String(chips);
  $('ins-pd-status').textContent = '计算中（Prefill-Decode 分离与比例）…';
  delete $('ins-pd-status').dataset.done;
  try {
    const r = await track(req('insight_pd', '/api/insight_pd', body({
      total_chips: chips, kv_bw_gbps_list: bws, prompt_lens: prompts,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const xo = r.workload_crossover || {};
    const opt = r.optimal || {};
    const lay = r.layout || {};
    const pre = r.prefill_layout || {};
    const rep = r.replica_cards || {};
    const bits = [
      sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + pdIntText(r.n_chips) + ' 芯片 · 总池 ' + pdIntText(r.total_chips),
      'decode 布局 TP' + pdIntText(lay.tp) + ' PP' + pdIntText(lay.pp) + ' EP' + pdIntText(lay.ep) + ' DP' + pdIntText(lay.dp),
      'prefill 布局 TP' + pdIntText(pre.tp) + ' PP' + pdIntText(pre.pp) + ' EP' + pdIntText(pre.ep) + ' DP' + pdIntText(pre.dp),
      '副本卡数 prefill ' + pdIntText(rep.prefill) + ' · decode ' + pdIntText(rep.decode)
        + (r.total_instances == null ? '' : (' · 实例 ' + pdIntText(r.total_instances))),
      'batch ' + pdIntText(r.batch) + ' · ctx ' + pdIntText(r.ctx)
        + ' · prompt ' + pdIntText(r.prompt) + ' · 输出 ' + pdIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + pdIntText(r.prompt_len))),
      'KV 工作带宽 ' + num(r.kv_bw_gbps) + ' GB/s · 扫描 ' + pdJoin(r.kv_bw_gbps_list),
      'prompt 扫描 ' + pdJoin(r.prompt_lens),
      '切分 ' + pdList(r.splits).map((sp) => pdIntText(sp.n_prefill_instances) + '+' + pdIntText(sp.n_decode_instances)).join(', '),
      r.basis || 'colocated goodput() and PD disagg_report() fluid model; queueing / DES off',
      '评估 ' + pdIntText(r.evals) + ' 次',
    ];
    $('ins-pd-summary').textContent = bits.join(' · ');
    const splitText = sum.best_n_prefill_instances == null
      ? '—'
      : (pdIntText(sum.best_n_prefill_instances) + ' + ' + pdIntText(sum.best_n_decode_instances));
    const floorText = (sum.kv_bw_floor_gbps != null ? sum.kv_bw_floor_gbps : r.kv_bw_floor_gbps);
    put($('ins-pd-kpis'),
      kpi('最优切分 P+D',
        splitText,
        (sum.best_prefill_cards == null ? '没有可行 PD 切分'
          : ('prefill ' + pdIntText(sum.best_prefill_cards) + ' 卡 · decode ' + pdIntText(sum.best_decode_cards) + ' 卡'))
          + (opt.n_prefill_instances == null ? ''
            : (' · 最优 ' + pdIntText(opt.n_prefill_instances) + '+' + pdIntText(opt.n_decode_instances)))
          + (opt.prefill_share == null ? '' : (' · prefill 份额 ' + pct(opt.prefill_share))),
        sum.best_n_prefill_instances ? 'good' : 'warn'),
      kpi('相对合并加速',
        sum.best_speedup == null ? '—' : (num(sum.best_speedup) + '×'),
        (sum.best_throughput_tok_s == null ? '—' : (num(sum.best_throughput_tok_s) + ' tok/s'))
          + (sum.colocated_tok_s == null && base.throughput_tok_s == null ? ''
            : (' · 合并 ' + num(base.throughput_tok_s != null ? base.throughput_tok_s : sum.colocated_tok_s) + ' tok/s'))
          + (opt.speedup_vs_colocated == null ? '' : (' · 最优 ' + num(opt.speedup_vs_colocated) + '×'))
          + (sum.pd_wins_throughput ? ' · 吞吐高于合并' : ''),
        sum.best_speedup != null && sum.best_speedup > 1 ? 'good' : 'warn'),
      kpi('TTFT / TPOT',
        sum.best_ttft_ms == null ? '—' : (num(sum.best_ttft_ms) + ' ms'),
        (sum.best_tpot_ms == null ? '—' : ('TPOT ' + num(sum.best_tpot_ms) + ' ms'))
          + (sum.best_ttft_speedup == null ? '' : (' · TTFT ' + num(sum.best_ttft_speedup) + '×'))
          + (sum.best_tpot_speedup == null ? '' : (' · TPOT ' + num(sum.best_tpot_speedup) + '×'))
          + (sum.colocated_ttft_ms == null && base.ttft_ms == null ? ''
            : (' · 合并 TTFT ' + num(base.ttft_ms != null ? base.ttft_ms : sum.colocated_ttft_ms) + ' ms'))
          + (sum.colocated_tpot_eff_ms == null && base.tpot_eff_ms == null ? ''
            : (' · 合并有效 TPOT ' + num(base.tpot_eff_ms != null ? base.tpot_eff_ms : sum.colocated_tpot_eff_ms) + ' ms'))
          + (opt.ttft_ms == null ? '' : (' · 最优 TTFT ' + num(opt.ttft_ms) + ' ms'))
          + (opt.tpot_ms == null ? '' : (' · 最优 TPOT ' + num(opt.tpot_ms) + ' ms'))
          + (sum.pd_wins_isolation ? ' · TTFT/TPOT 隔离更好' : ''),
        ''),
      kpi('瓶颈池 / KV 带宽下限',
        pdBottleneck(sum.bottleneck || opt.bottleneck),
        (floorText == null ? '扫描范围内 KV 仍占 TTFT 较大份额'
          : ('KV 下限 ' + num(floorText) + ' GB/s'))
          + (opt.kv_share_of_ttft == null ? '' : (' · 最优暴露 ' + pct(opt.kv_share_of_ttft)))
          + (opt.kv_exposed_ms == null ? '' : (' · 暴露 ' + num(opt.kv_exposed_ms) + ' ms'))
          + (opt.kv_transfer_ms == null ? '' : (' · 传输 ' + num(opt.kv_transfer_ms) + ' ms'))
          + (opt.engine_bottleneck == null ? '' : (' · 引擎 ' + opt.engine_bottleneck)),
        floorText == null ? 'warn' : 'good'),
      kpi('Prompt 交叉',
        sum.crossover_prompt_len == null && xo.crossover_prompt_len == null ? '—'
          : pdIntText(sum.crossover_prompt_len != null ? sum.crossover_prompt_len : xo.crossover_prompt_len),
        (xo.pd_wins_any ? 'PD 已开始占优' : '扫描范围内合并部署仍合适')
          + (sum.throughput_crossover_prompt_len == null && xo.throughput_crossover_prompt_len == null ? ''
            : (' · 吞吐交叉 ' + pdIntText(sum.throughput_crossover_prompt_len != null
              ? sum.throughput_crossover_prompt_len : xo.throughput_crossover_prompt_len)))
          + (sum.isolation_crossover_prompt_len == null && xo.isolation_crossover_prompt_len == null ? ''
            : (' · 隔离交叉 ' + pdIntText(sum.isolation_crossover_prompt_len != null
              ? sum.isolation_crossover_prompt_len : xo.isolation_crossover_prompt_len)))
          + (xo.pd_wins_throughput_any ? ' · 吞吐可占优' : '')
          + (xo.pd_wins_isolation_any ? ' · 隔离可占优' : '')
          + (base.goodput_per_card == null ? '' : (' · 合并 ' + num(base.goodput_per_card) + ' tok/s/卡'))
          + (base.decode_share == null ? '' : (' · decode 份额 ' + pct(base.decode_share)))
          + (base.idle_cards == null ? '' : (' · 空闲 ' + pdIntText(base.idle_cards) + ' 卡'))
          + (base.layout == null ? '' : (' · ' + base.layout))
          + (base.batch == null ? '' : (' · 基线 batch ' + pdIntText(base.batch)))
          + (base.prefill_batch == null ? '' : (' · prefill batch ' + pdIntText(base.prefill_batch)))
          + (base.ttft_ok === false ? ' · 基线 TTFT 未达标' : '')
          + (base.energy_j_per_tok == null ? '' : (' · ' + num(base.energy_j_per_tok) + ' J/tok'))
          + (base.prefill_energy_j_per_tok == null ? '' : (' · prefill ' + num(base.prefill_energy_j_per_tok) + ' J/tok'))
          + (base.goodput_tok_s == null ? '' : (' · goodput ' + num(base.goodput_tok_s) + ' tok/s'))
          + (base.throughput_req_s == null ? '' : (' · ' + num(base.throughput_req_s) + ' req/s'))
          + (base.decode_tok_s_replica == null ? '' : (' · decode 副本 ' + num(base.decode_tok_s_replica) + ' tok/s'))
          + (base.prefill_tok_s_replica == null ? '' : (' · prefill 副本 ' + num(base.prefill_tok_s_replica) + ' tok/s'))
          + (base.prefill_util == null ? '' : (' · prefill 占用 ' + pct(base.prefill_util)))
          + (base.decode_util == null ? '' : (' · decode 占用 ' + pct(base.decode_util)))
          + (base.tpot_ms == null ? '' : (' · 基线 TPOT ' + num(base.tpot_ms) + ' ms'))
          + (opt.goodput_tok_s == null ? '' : (' · 最优 goodput ' + num(opt.goodput_tok_s)))
          + (opt.goodput_per_card == null ? '' : (' · ' + num(opt.goodput_per_card) + ' tok/s/卡'))
          + (opt.prefill_ttft_ms == null ? '' : (' · prefill TTFT ' + num(opt.prefill_ttft_ms) + ' ms'))
          + (opt.kv_GBps == null ? '' : (' · KV 需求 ' + num(opt.kv_GBps) + ' GB/s'))
          + (opt.prefill_util == null ? '' : (' · P 占用 ' + pct(opt.prefill_util)))
          + (opt.decode_util == null ? '' : (' · D 占用 ' + pct(opt.decode_util)))
          + (opt.kv_util == null ? '' : (' · KV 占用 ' + pct(opt.kv_util)))
          + (opt.prefill_batch == null ? '' : (' · prefill batch ' + pdIntText(opt.prefill_batch)))
          + (opt.prefill_bound == null ? '' : (' · P ' + opt.prefill_bound))
          + (opt.decode_bound == null ? '' : (' · D ' + opt.decode_bound))
          + (opt.decode_cards == null ? '' : (' · D 卡 ' + pdIntText(opt.decode_cards)))
          + (opt.prefill_cards == null ? '' : (' · P 卡 ' + pdIntText(opt.prefill_cards)))
          + (opt.throughput_req_s == null ? '' : (' · ' + num(opt.throughput_req_s) + ' req/s'))
          + (opt.req_s == null ? '' : (' · req_s ' + num(opt.req_s)))
          + (opt.feasible === false ? ' · 最优不可行' : '')
          + (opt.beats_colocated_throughput ? ' · 吞吐高于合并' : '')
          + (opt.beats_colocated_ttft ? ' · TTFT 更好' : '')
          + (opt.beats_colocated_tpot ? ' · TPOT 更好' : '')
          + (opt.pd_wins ? ' · PD 占优' : '')
          + (opt.ttft_speedup == null ? '' : (' · TTFT 加速 ' + num(opt.ttft_speedup) + '×'))
          + (opt.tpot_speedup == null ? '' : (' · TPOT 加速 ' + num(opt.tpot_speedup) + '×'))
          + (opt.prefill_cap_req_s == null ? '' : (' · P cap ' + num(opt.prefill_cap_req_s)))
          + (opt.decode_cap_req_s == null ? '' : (' · D cap ' + num(opt.decode_cap_req_s)))
          + (opt.kv_cap_req_s == null ? '' : (' · KV cap ' + num(opt.kv_cap_req_s)))
          + (opt.throughput_tok_s == null ? '' : (' · ' + num(opt.throughput_tok_s) + ' tok/s')),
        xo.pd_wins_any ? 'good' : ''));
    put($('ins-pd-chart'), pdRatioChart(r.ratio_sweep, sum.best_n_prefill_instances, sum.best_n_decode_instances));
    put($('ins-pd-tbl'), pdRatioTable(r.ratio_sweep, base, sum.best_n_prefill_instances, sum.best_n_decode_instances));
    put($('ins-pd-kv-chart'), pdKvChart(r.kv_sweep, floorText));
    put($('ins-pd-kv-tbl'), pdKvTable(r.kv_sweep, floorText));
    put($('ins-pd-xo'), pdXoTable(xo.curve, xo.crossover_prompt_len, r.prompt, xo));
    $('ins-pd-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + (sum.best_n_prefill_instances == null ? '无可行切分'
        : ('最优 ' + pdIntText(sum.best_n_prefill_instances) + '+' + pdIntText(sum.best_n_decode_instances)))
      + (sum.best_speedup == null ? '' : (' · ' + num(sum.best_speedup) + '×'))
      + staleTag(v0);
    $('ins-pd-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-pd-status').textContent = '错误：' + pdErrText(raw);
    $('ins-pd-status').dataset.done = '1';
  }
}

/* 0.557: On-chip SRAM capacity and dataflow hierarchy (/api/insight_sram, core/sram_insight.py).
   Text goes through h() / textContent. The insight_sram channel aborts the previous run. */
const SR_SERVING_MAX = 16777216;
const SR_MIB_MAX = 1048576;
const SR_SCALE_MAX = 64;
const SR_SCALE_DEFAULT = [0.25, 0.5, 1, 2, 4, 8];
const SR_BW_DEFAULT = [0.25, 0.5, 1, 2, 4];
const SR_BATCH_DEFAULT = [1, 4, 8, 16, 32];
const SR_SEQ_DEFAULT = [512, 2048, 8192];
function srIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function srList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function srJoin(xs) {
  const list = srList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function srBound(name) {
  if (!name) return '—';
  return String(name);
}
function srLimiter(name) {
  const zh = {
    hbm_bandwidth: 'HBM 带宽',
    sram_capacity: 'SRAM 容量',
    sram_bandwidth: 'SRAM 端口 FEED',
    sram_capacity_then_compute: 'SRAM 容量，随后算力',
    sram_capacity_then_sram_bandwidth: 'SRAM 容量，随后 SRAM 端口',
    compute: '算力',
    slc: 'SLC',
    interconnect: '互连',
    sync: '同步',
    unknown: '未知',
  };
  if (typeof name !== 'string' || !Object.prototype.hasOwnProperty.call(zh, name)) return name ? String(name) : '—';
  return zh[name];
}
function srRegime(name) {
  const zh = {
    memory_bound: '访存受限',
    compute_bound: '算力受限',
    sram_bandwidth_bound: 'SRAM 端口受限',
  };
  if (typeof name !== 'string' || !Object.prototype.hasOwnProperty.call(zh, name)) return name ? String(name) : '—';
  return zh[name];
}
function srPctDrop(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function srSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function srCross(x, y, color) {
  const d = 4.5;
  return srSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function srErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0) {
    return '片上 SRAM 洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请增加卡数、降低 batch / 上下文，或换更大显存。';
  }
  if (s.indexOf('sram_mib_list') >= 0 || s.indexOf('sram_mb_list') >= 0 || s.indexOf('sram_scales') >= 0
      || s.indexOf('sram_mib') >= 0) {
    return 'SRAM 容量倍率或 MiB 网格不合法。倍率须为正且不超过 64，MiB 须为正且不超过 1048576。';
  }
  if (s.indexOf('bw_scales') >= 0 || s.indexOf('sram_bw_scales') >= 0) {
    return 'SRAM 端口倍率须为正有限数，且不超过 64。';
  }
  if (s.indexOf('batches') >= 0 || s.indexOf('batch_sizes') >= 0 || s.indexOf('batch_size') >= 0) {
    return 'batch 列表须为正整数。';
  }
  if (s.indexOf('seq_lens') >= 0 || s.indexOf('prompt_lens') >= 0 || s.indexOf('ctx_points') >= 0
      || s.indexOf('seq_len') >= 0 || s.indexOf('prompt_len') >= 0) {
    return '序列长度列表须为正整数。';
  }
  return s;
}
function srReadFloats(el, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n > 0) || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function srReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function syncSramInputs() {
  const scEl = $('ins-sram-scales');
  if (scEl && !scEl.dataset.touched) scEl.value = SR_SCALE_DEFAULT.join(', ');
  const bwEl = $('ins-sram-bw');
  if (bwEl && !bwEl.dataset.touched && !String(bwEl.value || '').trim()) {
    bwEl.value = SR_BW_DEFAULT.join(', ');
  }
  const bEl = $('ins-sram-batches');
  if (bEl && !bEl.dataset.touched) {
    const vals = SR_BATCH_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.batch) && S.sc.serving.batch >= 1
        && S.sc.serving.batch <= SR_SERVING_MAX && vals.indexOf(S.sc.serving.batch) < 0) {
      vals.push(S.sc.serving.batch);
    }
    vals.sort((a, b) => a - b);
    bEl.value = vals.join(', ');
  }
  const qEl = $('ins-sram-seqs');
  if (qEl && !qEl.dataset.touched) {
    const vals = SR_SEQ_DEFAULT.slice();
    const add = (n) => {
      if (Number.isInteger(n) && n >= 1 && n <= SR_SERVING_MAX && vals.indexOf(n) < 0) vals.push(n);
    };
    if (S.sc && S.sc.serving) {
      add(S.sc.serving.ctx);
      add(S.sc.serving.prompt);
    }
    vals.sort((a, b) => a - b);
    qEl.value = vals.join(', ');
  }
}
function srSweepClass(row, kneeMib, baseMib, bestMib) {
  const bits = [];
  if (row.feasible === false || row.oom) bits.push('oom');
  if (baseMib != null && row.sram_mib === baseMib) bits.push('base');
  if (kneeMib != null && row.sram_mib === kneeMib) bits.push('knee');
  if (bestMib != null && row.sram_mib === bestMib) bits.push('best');
  return bits.join(' ') || null;
}
function srSweepMarks(row, kneeMib, baseMib, bestMib) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else marks.push('不可行');
  if (row.oom) marks.push('OOM');
  if (baseMib != null && row.sram_mib === baseMib) marks.push('场景基线');
  if (kneeMib != null && row.sram_mib === kneeMib) marks.push('膝点');
  if (bestMib != null && row.sram_mib === bestMib) marks.push('最大吞吐');
  if (row.beats_baseline) marks.push('快于基线');
  if (row.decode_regime) marks.push(srRegime(row.decode_regime));
  if (row.decode_bound) marks.push('D ' + String(row.decode_bound));
  if (row.prefill_bound) marks.push('P ' + String(row.prefill_bound));
  if (row.decode_limiter) marks.push(srLimiter(row.decode_limiter));
  if (row.prefill_limiter) marks.push('P ' + srLimiter(row.prefill_limiter));
  if (row.prefill_regime) marks.push('P ' + srRegime(row.prefill_regime));
  if (row.sram_scale != null) marks.push(num(row.sram_scale) + '×');
  if (row.sram_mb != null) marks.push(num(row.sram_mb) + ' MB');
  if (row.spill_frac != null) marks.push('spill ' + pct(row.spill_frac));
  if (row.tok_s_per_chip != null) marks.push(num(row.tok_s_per_chip) + '/卡');
  return marks;
}
function srSweepTable(rows, kneeMib, baseMib, bestMib) {
  const body = srList(rows).map((row) => h('tr', { class: srSweepClass(row, kneeMib, baseMib, bestMib) },
    h('td', { class: 'l' }, num(row.sram_mib) + ' MiB'),
    h('td', {}, num(row.ttft_ms)
      + (row.ttft_speedup == null ? '' : (' · ' + num(row.ttft_speedup) + '×'))
      + (row.prefill_tok_s == null ? '' : (' · ' + num(row.prefill_tok_s) + ' tok/s'))),
    h('td', {}, num(row.tpot_ms)
      + (row.tpot_speedup == null ? '' : (' · ' + num(row.tpot_speedup) + '×'))),
    h('td', {}, num(row.decode_tok_s)
      + (row.speedup == null ? '' : (' · ' + num(row.speedup) + '×'))),
    h('td', {}, num(row.hbm_bytes)
      + (row.hbm_reduction_pct == null ? '' : (' · 降 ' + srPctDrop(row.hbm_reduction_pct)))),
    h('td', {}, row.residency == null ? '—' : pct(row.residency)),
    h('td', {}, srBound(row.decode_bound) + ' / ' + srBound(row.prefill_bound)
      + (row.decode_regime == null ? '' : (' · ' + srRegime(row.decode_regime)))),
    h('td', { class: 'l' }, srSweepMarks(row, kneeMib, baseMib, bestMib).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['SRAM MiB', 'prefill TTFT ms', 'decode TPOT ms', 'decode tok/s', 'HBM 流量 B',
      '驻留率', '瓶颈区间', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function srSweepChart(rows, kneeMib, baseMib) {
  const pts = srList(rows).filter((row) => row && isFinite(row.sram_mib) && row.sram_mib > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const rates = pts.map((row) => row.decode_tok_s).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, rates.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = srSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(srSvg('title', {}, 'SRAM 容量扫描：decode tok/s 与膝点'));
  svg.append(srSvg('text', { x: P.l, y: 16, fill: '#f59e0b', 'font-size': 11 }, '黄 膝点'));
  svg.append(srSvg('text', { x: P.l + 72, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(srSvg('text', { x: P.l + 160, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 其他可行点'));
  svg.append(srSvg('text', { x: P.l + 270, y: 16, fill: '#f87171', 'font-size': 11 }, '红 不可行'));
  svg.append(srSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(srSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(srSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isKnee = kneeMib != null && row.sram_mib === kneeMib;
    const isBase = baseMib != null && row.sram_mib === baseMib;
    const tok = isFinite(row.decode_tok_s) ? row.decode_tok_s : 0;
    const y = Y(tok);
    const rect = srSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: row.feasible === false ? '#7f1d1d' : (isKnee ? '#f59e0b' : (isBase ? '#3d9cf0' : '#34d399')),
      stroke: isKnee ? '#fbbf24' : '#1f2b3b',
      'stroke-width': isKnee ? 2 : 1,
    });
    const tip = num(row.sram_mib) + ' MiB'
      + ' · ' + num(row.decode_tok_s) + ' tok/s'
      + (row.speedup == null ? '' : (' · ' + num(row.speedup) + '×'))
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · HBM ' + num(row.hbm_bytes) + ' B'
      + (row.residency == null ? '' : (' · 驻留 ' + pct(row.residency)))
      + ' · ' + (row.decode_bound || '—')
      + (row.feasible === false ? ' · 不可行' : ' · 可行')
      + (isKnee ? ' · 膝点' : '')
      + (isBase ? ' · 场景基线' : '');
    rect.append(srSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false) svg.append(srCross(x + bw / 2, H - P.b - 8, '#f87171'));
    svg.append(srSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isKnee ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, num(row.sram_mib)));
  });
  svg.append(srSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'SRAM 容量 MiB（柱高为 decode tok/s）'));
  return svg;
}
function srBwClass(bw, baseMib) {
  const bits = [];
  if (bw.feasible === false) bits.push('oom');
  if (baseMib != null && bw.sram_mib === baseMib && bw.port_scale === 1) bits.push('base');
  if (bw.decode_bound === 'FEED') bits.push('feed');
  return bits.join(' ') || null;
}
function srBwMarks(bw, baseMib, hiMib) {
  const marks = [];
  if (bw.feasible) marks.push('可行');
  else marks.push('不可行');
  if (baseMib != null && bw.sram_mib === baseMib) marks.push('基线容量');
  if (hiMib != null && bw.sram_mib === hiMib) marks.push('最大容量');
  if (bw.port_scale === 1) marks.push('基线端口');
  if (bw.decode_bound === 'FEED') marks.push('FEED 受限');
  if (bw.decode_bound === 'DRAM') marks.push('HBM 受限');
  if (bw.decode_bound === 'MAC' || bw.decode_bound === 'VECTOR') marks.push('算力受限');
  if (bw.decode_limiter) marks.push(srLimiter(bw.decode_limiter));
  if (bw.prefill_limiter) marks.push('P ' + srLimiter(bw.prefill_limiter));
  if (bw.decode_regime) marks.push(srRegime(bw.decode_regime));
  if (bw.prefill_regime) marks.push('P ' + srRegime(bw.prefill_regime));
  if (bw.beats_baseline) marks.push('快于该容量基线端口');
  if (bw.residency != null) marks.push('驻留 ' + pct(bw.residency));
  return marks;
}
function srBwTable(rows, baseMib, hiMib) {
  const body = srList(rows).map((bw) => h('tr', { class: srBwClass(bw, baseMib) },
    h('td', { class: 'l' }, num(bw.sram_mib) + ' MiB'),
    h('td', {}, num(bw.port_scale) + '×'),
    h('td', {}, num(bw.sram_port_GBps) + ' GB/s'
      + (bw.sram_port_Bpc == null ? '' : (' · ' + num(bw.sram_port_Bpc) + ' B/cycle'))),
    h('td', {}, num(bw.ttft_ms)
      + (bw.ttft_speedup == null ? '' : (' · ' + num(bw.ttft_speedup) + '×'))),
    h('td', {}, num(bw.tpot_ms)
      + (bw.tpot_speedup == null ? '' : (' · ' + num(bw.tpot_speedup) + '×'))),
    h('td', {}, num(bw.decode_tok_s)
      + (bw.speedup == null ? '' : (' · ' + num(bw.speedup) + '×'))),
    h('td', {}, num(bw.hbm_bytes)
      + (bw.hbm_reduction_pct == null ? '' : (' · 降 ' + srPctDrop(bw.hbm_reduction_pct)))),
    h('td', {}, srBound(bw.decode_bound) + ' / ' + srBound(bw.prefill_bound)),
    h('td', { class: 'l' }, srBwMarks(bw, baseMib, hiMib).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['SRAM MiB', '端口倍率', '端口带宽', 'prefill TTFT ms', 'decode TPOT ms',
      'decode tok/s', 'HBM 流量 B', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function srXoClass(cv, homeBatch, homeSeq) {
  const bits = [];
  if (cv.feasible === false) bits.push('oom');
  if (cv.sram_helps) bits.push('help');
  if (cv.stays_hbm_bound) bits.push('stay');
  if (homeBatch != null && homeSeq != null && cv.batch === homeBatch && cv.seq_len === homeSeq) bits.push('home');
  return bits.join(' ') || null;
}
function srXoMarks(cv, homeBatch, homeSeq, xo) {
  const marks = [];
  if (cv.feasible) marks.push('可行');
  else marks.push('不可行');
  if (cv.sram_helps) marks.push('更大 SRAM 有收益');
  else marks.push('放大 SRAM 收益不足');
  if (cv.stays_hbm_bound) marks.push('放大后仍 HBM 受限');
  if (homeBatch != null && homeSeq != null && cv.batch === homeBatch && cv.seq_len === homeSeq) {
    marks.push('场景 batch / 序列');
  }
  if (xo && xo.first_unhelpful_batch != null && cv.batch === xo.first_unhelpful_batch) marks.push('首个无收益 batch');
  if (xo && xo.first_unhelpful_seq_len != null && cv.seq_len === xo.first_unhelpful_seq_len) {
    marks.push('首个无收益序列');
  }
  if (cv.baseline_bound) marks.push('基线 ' + String(cv.baseline_bound));
  if (cv.scaled_bound) marks.push('放大 ' + String(cv.scaled_bound));
  if (cv.baseline_limiter) marks.push(srLimiter(cv.baseline_limiter));
  if (cv.scaled_limiter) marks.push('放大 ' + srLimiter(cv.scaled_limiter));
  if (cv.ctx != null) marks.push('ctx ' + srIntText(cv.ctx));
  if (cv.prompt != null) marks.push('prompt ' + srIntText(cv.prompt));
  if (cv.baseline_sram_mib != null) marks.push('基线 ' + num(cv.baseline_sram_mib) + ' MiB');
  if (cv.scaled_sram_mib != null) marks.push('放大 ' + num(cv.scaled_sram_mib) + ' MiB');
  return marks;
}
function srXoTable(rows, homeBatch, homeSeq, xo) {
  const body = srList(rows).map((cv) => h('tr', { class: srXoClass(cv, homeBatch, homeSeq) },
    h('td', { class: 'l' }, srIntText(cv.batch)),
    h('td', {}, srIntText(cv.seq_len)),
    h('td', {}, num(cv.baseline_tok_s) + ' tok/s'
      + (cv.baseline_tpot_ms == null ? '' : (' · TPOT ' + num(cv.baseline_tpot_ms)))),
    h('td', {}, num(cv.scaled_tok_s) + ' tok/s'
      + (cv.scaled_tpot_ms == null ? '' : (' · TPOT ' + num(cv.scaled_tpot_ms)))),
    h('td', {}, cv.speedup == null ? '—' : (num(cv.speedup) + '×')),
    h('td', {}, srPctDrop(cv.hbm_reduction_pct)),
    h('td', {}, srBound(cv.baseline_bound) + ' → ' + srBound(cv.scaled_bound)),
    h('td', { class: 'l' }, srXoMarks(cv, homeBatch, homeSeq, xo).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['batch', '序列', '基线 SRAM', '放大 SRAM', '加速', 'HBM 降幅', '瓶颈变化', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function srRecs(rows) {
  const list = srList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.sram_mib == null ? '' : (' · 膝点 ' + num(rec.sram_mib) + ' MiB'))
      + (rec.limiter == null ? '' : (' · ' + srLimiter(rec.limiter)))
      + (rec.sram_helps_any == null ? '' : (rec.sram_helps_any ? ' · 部分负载仍受益' : ' · 扫描负载几乎不受益')))));
}
async function runInsightSram() {
  const v0 = S.ver;
  const scEl = $('ins-sram-scales');
  const mibEl = $('ins-sram-mib');
  const bwEl = $('ins-sram-bw');
  const bEl = $('ins-sram-batches');
  const qEl = $('ins-sram-seqs');
  const scales = srReadFloats(scEl, SR_SCALE_MAX);
  const mibs = srReadFloats(mibEl, SR_MIB_MAX);
  const bws = srReadFloats(bwEl, SR_SCALE_MAX);
  const batches = srReadInts(bEl, 1, SR_SERVING_MAX, 64);
  const seqs = srReadInts(qEl, 1, SR_SERVING_MAX, 64);
  if (scales === undefined || mibs === undefined || bws === undefined
      || batches === undefined || seqs === undefined) {
    $('ins-sram-status').textContent = '错误：SRAM 倍率 / MiB 网格、端口倍率、batch 与序列长度列表须合法';
    $('ins-sram-status').dataset.done = '1';
    return;
  }
  $('ins-sram-status').textContent = '计算中（片上 SRAM 与访存层次）…';
  delete $('ins-sram-status').dataset.done;
  try {
    const r = await track(req('insight_sram', '/api/insight_sram', body({
      sram_scales: mibs ? null : scales, sram_mib_list: mibs, bw_scales: bws,
      batches: batches, seq_lens: seqs,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const xo = r.workload_crossover || {};
    const knee = r.knee || {};
    const lay = r.layout || {};
    const recs = r.recommendations || sum.recommendations || [];
    const dec = base.decode || {};
    const pre = base.prefill || {};
    const bits = [
      sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + srIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || base.mapping || '—'),
      '布局 TP' + srIntText(lay.tp) + ' PP' + srIntText(lay.pp) + ' EP' + srIntText(lay.ep) + ' DP' + srIntText(lay.dp),
      'batch ' + srIntText(r.batch) + ' · ctx ' + srIntText(r.ctx)
        + ' · 序列 ' + srIntText(r.seq_len)
        + ' · prompt ' + srIntText(r.prompt)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + srIntText(r.prompt_len)))
        + ' · 输出 ' + srIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.gen_len == null ? '' : (' · gen_len ' + srIntText(r.gen_len))),
      '请求阶段 ' + (r.requested_phase || '—'),
      '基线 SRAM ' + num(r.baseline_sram_mib != null ? r.baseline_sram_mib : base.sram_mib) + ' MiB'
        + (base.sram_mb == null ? '' : (' · ' + num(base.sram_mb) + ' MB')),
      'SRAM 网格 ' + srJoin(r.sram_mib_list)
        + (r.sram_scales == null ? '' : (' · 倍率 ' + srJoin(r.sram_scales))),
      '端口倍率 ' + srJoin(r.bw_scales),
      'batch 扫描 ' + srJoin(r.batches) + ' · 序列扫描 ' + srJoin(r.seq_lens),
      (r.working_set_mib == null && base.working_set_mib == null && sum.working_set_mib == null ? ''
        : ('工作集 ' + num(r.working_set_mib != null ? r.working_set_mib
          : (base.working_set_mib != null ? base.working_set_mib : sum.working_set_mib)) + ' MiB')),
      r.basis || 'evaluate() after chip.sram_mib / chip.sram_port_Bpc replacement; no fitted traffic',
      '评估 ' + srIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-sram-summary').textContent = bits.join(' · ');
    put($('ins-sram-recs'), srRecs(recs));
    const kneeMib = sum.knee_sram_mib != null ? sum.knee_sram_mib : knee.knee_sram_mib;
    const satMib = sum.saturation_sram_mib != null ? sum.saturation_sram_mib : knee.saturation_sram_mib;
    const baseMib = sum.baseline_sram_mib != null ? sum.baseline_sram_mib
      : (r.baseline_sram_mib != null ? r.baseline_sram_mib : base.sram_mib);
    const hiMib = sum.scaled_sram_mib;
    put($('ins-sram-kpis'),
      kpi('基线 SRAM / 瓶颈区间',
        baseMib == null ? '—' : (num(baseMib) + ' MiB'),
        (sum.baseline_bound || base.decode_bound
          ? ('decode ' + (sum.baseline_bound || base.decode_bound)) : '—')
          + (sum.baseline_regime || base.decode_regime
            ? (' · ' + srRegime(sum.baseline_regime || base.decode_regime)) : '')
          + (sum.baseline_limiter || base.decode_limiter
            ? (' · ' + srLimiter(sum.baseline_limiter || base.decode_limiter)) : '')
          + (base.prefill_bound == null ? '' : (' · prefill ' + base.prefill_bound))
          + (base.prefill_regime == null ? '' : (' · ' + srRegime(base.prefill_regime)))
          + (base.prefill_limiter == null ? '' : (' · ' + srLimiter(base.prefill_limiter)))
          + (base.ttft_ms == null ? '' : (' · TTFT ' + num(base.ttft_ms) + ' ms'))
          + (base.tpot_ms == null ? '' : (' · TPOT ' + num(base.tpot_ms) + ' ms'))
          + (base.decode_tok_s == null ? '' : (' · ' + num(base.decode_tok_s) + ' tok/s'))
          + (base.prefill_tok_s == null ? '' : (' · prefill ' + num(base.prefill_tok_s) + ' tok/s'))
          + (base.tok_s_per_chip == null ? '' : (' · ' + num(base.tok_s_per_chip) + '/卡'))
          + (base.fits === false ? ' · 基线不可行' : '')
          + (dec.t_feed_ms == null ? '' : (' · decode FEED ' + num(dec.t_feed_ms) + ' ms'))
          + (dec.t_dram_ms == null ? '' : (' · decode DRAM ' + num(dec.t_dram_ms) + ' ms'))
          + (dec.t_mac_ms == null ? '' : (' · decode MAC ' + num(dec.t_mac_ms) + ' ms'))
          + (pre.t_feed_ms == null ? '' : (' · prefill FEED ' + num(pre.t_feed_ms) + ' ms'))
          + (pre.hbm_bytes == null ? '' : (' · prefill HBM ' + num(pre.hbm_bytes) + ' B')),
        base.decode_bound === 'DRAM' || base.decode_bound === 'FEED' ? 'warn' : ''),
      kpi('SRAM 膝点 / 饱和容量',
        kneeMib == null ? '尚未饱和' : (num(kneeMib) + ' MiB'),
        (satMib == null ? '饱和容量 —' : ('饱和 ' + num(satMib) + ' MiB'))
          + ((sum.saturated != null ? sum.saturated : knee.saturated) ? ' · 已饱和' : ' · 扫描范围内仍在下降')
          + (knee.hbm_floor_bytes == null ? '' : (' · HBM 下限 ' + num(knee.hbm_floor_bytes) + ' B'))
          + (sum.working_set_mib == null && base.working_set_mib == null ? ''
            : (' · 工作集 ' + num(sum.working_set_mib != null ? sum.working_set_mib : base.working_set_mib) + ' MiB')),
        kneeMib == null ? 'warn' : 'good'),
      kpi('SRAM 放大最大加速',
        sum.max_speedup == null ? '—' : (num(sum.max_speedup) + '×'),
        (sum.best_sram_mib == null ? '—' : ('最佳 ' + num(sum.best_sram_mib) + ' MiB'))
          + (sum.best_decode_tok_s == null ? '' : (' · ' + num(sum.best_decode_tok_s) + ' tok/s'))
          + (base.decode_tok_s == null ? '' : (' · 基线 ' + num(base.decode_tok_s) + ' tok/s'))
          + (hiMib == null ? '' : (' · 扫描上限 ' + num(hiMib) + ' MiB')),
        sum.max_speedup != null && sum.max_speedup > 1 ? 'good' : 'warn'),
      kpi('HBM 流量降幅',
        sum.max_hbm_reduction_pct == null ? '—' : srPctDrop(sum.max_hbm_reduction_pct),
        (base.hbm_bytes == null ? '—' : ('基线 decode ' + num(base.hbm_bytes) + ' B'))
          + (base.prefill_hbm_bytes == null ? '' : (' · prefill ' + num(base.prefill_hbm_bytes) + ' B'))
          + (base.residency == null ? '' : (' · 驻留 ' + pct(base.residency)))
          + (base.spill_frac == null ? '' : (' · spill ' + pct(base.spill_frac)))
          + (base.hbm_GBps == null ? '' : (' · HBM ' + num(base.hbm_GBps) + ' GB/s')),
        sum.max_hbm_reduction_pct != null && sum.max_hbm_reduction_pct > 0 ? 'good' : ''),
      kpi('活跃限制因素',
        srLimiter(sum.active_limiter),
        (sum.active_limiter ? String(sum.active_limiter) : '—')
          + (base.sram_port_GBps == null ? '' : (' · 端口 ' + num(base.sram_port_GBps) + ' GB/s'))
          + (base.sram_port_Bpc == null ? '' : (' · ' + num(base.sram_port_Bpc) + ' B/cycle'))
          + (base.sram_to_hbm_bw_ratio == null ? '' : (' · 端口/HBM ' + num(base.sram_to_hbm_bw_ratio)))
          + (xo.sram_helps_any || sum.sram_helps_any ? ' · 部分负载放大 SRAM 仍有收益' : ' · 扫描负载放大 SRAM 收益不足')
          + (xo.sram_helps_all ? ' · 扫描负载全部受益' : '')
          + (xo.first_unhelpful_batch == null ? '' : (' · 首个无收益 batch ' + srIntText(xo.first_unhelpful_batch)))
          + (xo.first_unhelpful_seq_len == null ? '' : (' · 首个无收益序列 ' + srIntText(xo.first_unhelpful_seq_len)))
          + (xo.first_hbm_bound_after_scale == null ? ''
            : (' · 放大后仍 HBM：batch ' + srIntText((xo.first_hbm_bound_after_scale || {}).batch)
              + ' / 序列 ' + srIntText((xo.first_hbm_bound_after_scale || {}).seq_len))),
        sum.active_limiter === 'compute' || sum.active_limiter === 'sram_capacity_then_compute' ? 'good' : 'warn'));
    put($('ins-sram-chart'), srSweepChart(r.sram_sweep, kneeMib, baseMib));
    put($('ins-sram-tbl'), srSweepTable(r.sram_sweep, kneeMib, baseMib, sum.best_sram_mib));
    put($('ins-sram-bw-tbl'), srBwTable(r.bw_sweep, baseMib, hiMib));
    put($('ins-sram-xo'), srXoTable(xo.curve, r.batch, r.seq_len != null ? r.seq_len : r.ctx, xo));
    $('ins-sram-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + (baseMib == null ? 'SRAM —' : (num(baseMib) + ' MiB'))
      + (kneeMib == null ? ' · 尚未饱和' : (' · 膝点 ' + num(kneeMib) + ' MiB'))
      + (sum.max_speedup == null ? '' : (' · ' + num(sum.max_speedup) + '×'))
      + (sum.active_limiter ? (' · ' + srLimiter(sum.active_limiter)) : '')
      + staleTag(v0);
    $('ins-sram-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-sram-status').textContent = '错误：' + srErrText(raw);
    $('ins-sram-status').dataset.done = '1';
  }
}

/* 0.561: Power, energy efficiency and TCO cost (/api/insight_power_tco, core/power_tco_insight.py).
   Text goes through h() / textContent. The insight_power_tco channel aborts the previous run. */
const PT_SERVING_MAX = 16777216;
const PT_FREQ_MAX = 8;
const PT_TDP_MAX = 100000;
const PT_KWH_MAX = 10;
const PT_LIFE_MAX = 30;
const PT_SLA_MAX = 1e9;
const PT_BATCH_DEFAULT = [1, 2, 4, 8, 16, 32, 64];
const PT_FREQ_DEFAULT = [0.5, 0.75, 1, 1.25];
const PT_BREAK_KEYS = [
  ['mac', 'MAC'],
  ['vec', '向量'],
  ['sram', 'SRAM'],
  ['dram', 'DRAM'],
  ['interconnect', '互连'],
  ['clock', '时钟'],
  ['static', '静态'],
];
function ptIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function ptList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function ptJoin(xs) {
  const list = ptList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function ptShare(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return pct(v);
}
function ptPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function ptSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function ptCross(x, y, color) {
  const d = 4.5;
  return ptSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function ptErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0) {
    return '功耗 / TCO 洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请增加卡数、降低 batch / 上下文，或换更大显存。';
  }
  if (s.indexOf('batches') >= 0 || s.indexOf('batch_sizes') >= 0 || s.indexOf('batch_size') >= 0) {
    return 'batch 网格须为正整数。';
  }
  if (s.indexOf('freq_scales') >= 0 || s.indexOf('freq_ghz_list') >= 0 || s.indexOf('freq_ghz') >= 0) {
    return '频率倍率须为正有限数，且不超过 8。';
  }
  if (s.indexOf('tdp_W') >= 0 || s.indexOf('power_caps') >= 0) {
    return 'TDP 须为正有限数。';
  }
  if (s.indexOf('usd_per_kWh') >= 0 || s.indexOf('electricity_prices') >= 0) {
    return '电价须为正有限数，且不超过 10 $/kWh。';
  }
  if (s.indexOf('util') >= 0) {
    return '利用率须在 (0, 1]。';
  }
  if (s.indexOf('life_years') >= 0) {
    return '摊销年限须为正有限数，且不超过 30。';
  }
  if (s.indexOf('max_tpot_ms') >= 0 || s.indexOf('max_ttft_ms') >= 0) {
    return 'TPOT / TTFT SLA 须为正有限数。';
  }
  return s;
}
function ptReadFloats(el, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n > 0) || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function ptReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function ptReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function syncPowerTcoInputs() {
  const bEl = $('ins-pt-batches');
  if (bEl && !bEl.dataset.touched) {
    const vals = PT_BATCH_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.batch) && S.sc.serving.batch >= 1
        && S.sc.serving.batch <= PT_SERVING_MAX && vals.indexOf(S.sc.serving.batch) < 0) {
      vals.push(S.sc.serving.batch);
    }
    vals.sort((a, b) => a - b);
    bEl.value = vals.join(', ');
  }
  const fEl = $('ins-pt-freq');
  if (fEl && !fEl.dataset.touched) fEl.value = PT_FREQ_DEFAULT.join(', ');
}
function ptBatchClass(row, energyBatch, costBatch, homeBatch) {
  const bits = [];
  if (row.feasible === false || row.oom) bits.push('oom');
  if (row.sla_ok === false) bits.push('sla');
  if (homeBatch != null && row.batch === homeBatch) bits.push('base');
  if (energyBatch != null && row.batch === energyBatch) bits.push('energy');
  if (costBatch != null && row.batch === costBatch) bits.push('cost');
  return bits.join(' ') || null;
}
function ptBatchMarks(row, energyBatch, costBatch, homeBatch) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else marks.push('不可行');
  if (row.oom) marks.push('OOM');
  if (row.sla_ok) marks.push('SLA 通过');
  else marks.push('SLA 未过');
  if (homeBatch != null && row.batch === homeBatch) marks.push('场景基线');
  if (energyBatch != null && row.batch === energyBatch) marks.push('能耗最优膝点');
  if (costBatch != null && row.batch === costBatch) marks.push('成本最优膝点');
  if (row.decode_bound) marks.push('D ' + String(row.decode_bound));
  if (row.prefill_bound) marks.push('P ' + String(row.prefill_bound));
  if (row.tok_s_per_chip != null) marks.push(num(row.tok_s_per_chip) + '/卡');
  if (row.energy_mJ_per_tok != null) marks.push(num(row.energy_mJ_per_tok) + ' mJ/tok');
  if (row.prefill_j_per_prompt_tok != null) marks.push('prefill ' + num(row.prefill_j_per_prompt_tok) + ' J/prompt-tok');
  if (row.request_j_per_out_tok != null) marks.push('请求 ' + num(row.request_j_per_out_tok) + ' J/out-tok');
  if (row.tok_s_per_pkg_W != null) marks.push('封装 ' + num(row.tok_s_per_pkg_W) + ' tok/s/W');
  if (row.pkg_W != null) marks.push('封装 ' + num(row.pkg_W) + ' W');
  if (row.prefill_avg_W != null) marks.push('prefill ' + num(row.prefill_avg_W) + ' W');
  if (row.usd_per_M_capex != null) marks.push('CapEx ' + num(row.usd_per_M_capex));
  if (row.usd_per_M_opex != null) marks.push('OpEx ' + num(row.usd_per_M_opex));
  if (row.capex_share != null) marks.push('CapEx ' + ptShare(row.capex_share));
  if (row.opex_share != null) marks.push('OpEx ' + ptShare(row.opex_share));
  if (row.freq_ghz != null) marks.push(num(row.freq_ghz) + ' GHz');
  if (row.freq_scale != null) marks.push(num(row.freq_scale) + '×');
  if (row.tdp_W != null) marks.push('TDP ' + num(row.tdp_W) + ' W');
  if (row.ctx != null) marks.push('ctx ' + ptIntText(row.ctx));
  if (row.prompt != null) marks.push('prompt ' + ptIntText(row.prompt));
  if (row.out_len != null) marks.push('输出 ' + ptIntText(row.out_len));
  if (row.error) marks.push(String(row.error));
  if (row.tco_error) marks.push(String(row.tco_error));
  if (row.tco_missing) marks.push('TCO 缺项');
  const pc = row.power_cap || {};
  if (pc.capped) marks.push('功耗封顶');
  if (pc.P_needed_W != null) marks.push('需求 ' + num(pc.P_needed_W) + ' W');
  if (pc.throughput_factor != null) marks.push('封顶系数 ' + num(pc.throughput_factor));
  if (pc.feasible === false) marks.push('封顶不可行');
  if (pc.error) marks.push(String(pc.error));
  if (pc.tdp_W != null) marks.push('封顶 TDP ' + num(pc.tdp_W) + ' W');
  const share = row.tco_share || {};
  if (share.package != null) marks.push('封装份额 ' + ptShare(share.package));
  if (share.memory != null) marks.push('内存份额 ' + ptShare(share.memory));
  if (share.system != null) marks.push('系统份额 ' + ptShare(share.system));
  if (share.energy != null) marks.push('电费份额 ' + ptShare(share.energy));
  const br = row.breakdown || {};
  if (br.mac != null) marks.push('MAC ' + num(br.mac) + ' J');
  if (br.dram != null) marks.push('DRAM ' + num(br.dram) + ' J');
  const pbr = row.prefill_breakdown || {};
  if (pbr.total != null) marks.push('prefill ' + num(pbr.total) + ' J');
  return marks;
}
function ptBatchTable(rows, energyBatch, costBatch, homeBatch) {
  const body = ptList(rows).map((row) => h('tr', { class: ptBatchClass(row, energyBatch, costBatch, homeBatch) },
    h('td', { class: 'l' }, ptIntText(row.batch)),
    h('td', {}, num(row.avg_W) + ' W'
      + (row.tdp_util_pct == null ? '' : (' · TDP ' + ptPct(row.tdp_util_pct)))),
    h('td', {}, num(row.energy_j_per_tok) + ' J/tok'),
    h('td', {}, num(row.tok_s_per_W) + ' tok/s/W'),
    h('td', {}, num(row.usd_per_Mtok) + ' $/1M'),
    h('td', {}, num(row.decode_tok_s) + ' tok/s'
      + (row.tpot_ms == null ? '' : (' · TPOT ' + num(row.tpot_ms) + ' ms'))
      + (row.ttft_ms == null ? '' : (' · TTFT ' + num(row.ttft_ms) + ' ms'))
      + (row.prefill_tok_s == null ? '' : (' · prefill ' + num(row.prefill_tok_s)))),
    h('td', {}, row.sla_ok ? '通过' : '未过'),
    h('td', { class: 'l' }, ptBatchMarks(row, energyBatch, costBatch, homeBatch).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['batch', 'W/卡', 'J/tok', 'tok/s/W', '$/1M tokens', '吞吐 / 延迟', 'SLA', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function ptBatchChart(rows, energyBatch, costBatch, homeBatch) {
  const pts = ptList(rows).filter((row) => row && isFinite(row.batch) && row.batch > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const joule = pts.map((row) => row.energy_j_per_tok).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, joule.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = ptSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(ptSvg('title', {}, 'Batch 扫描：J/tok 与能耗 / 成本最优膝点'));
  svg.append(ptSvg('text', { x: P.l, y: 16, fill: '#f59e0b', 'font-size': 11 }, '黄 能耗最优'));
  svg.append(ptSvg('text', { x: P.l + 88, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 成本最优'));
  svg.append(ptSvg('text', { x: P.l + 176, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(ptSvg('text', { x: P.l + 264, y: 16, fill: '#f87171', 'font-size': 11 }, '红 SLA 未过 / 不可行'));
  svg.append(ptSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(ptSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(ptSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isEnergy = energyBatch != null && row.batch === energyBatch;
    const isCost = costBatch != null && row.batch === costBatch;
    const isBase = homeBatch != null && row.batch === homeBatch;
    const j = isFinite(row.energy_j_per_tok) ? row.energy_j_per_tok : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.sla_ok === false) ? '#7f1d1d'
      : (isEnergy ? '#f59e0b' : (isCost ? '#34d399' : (isBase ? '#3d9cf0' : '#67e8f9')));
    const rect = ptSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isEnergy || isCost ? '#fbbf24' : '#1f2b3b',
      'stroke-width': isEnergy || isCost ? 2 : 1,
    });
    const tip = 'batch ' + ptIntText(row.batch)
      + ' · ' + num(row.energy_j_per_tok) + ' J/tok'
      + ' · ' + num(row.tok_s_per_W) + ' tok/s/W'
      + ' · ' + num(row.usd_per_Mtok) + ' $/1M'
      + ' · ' + num(row.avg_W) + ' W/卡'
      + (row.tdp_util_pct == null ? '' : (' · TDP ' + ptPct(row.tdp_util_pct)))
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + (row.sla_ok ? ' · SLA 通过' : ' · SLA 未过')
      + (row.feasible === false ? ' · 不可行' : ' · 可行')
      + (isEnergy ? ' · 能耗最优膝点' : '')
      + (isCost ? ' · 成本最优膝点' : '')
      + (isBase ? ' · 场景基线' : '');
    rect.append(ptSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.sla_ok === false) svg.append(ptCross(x + bw / 2, H - P.b - 8, '#f87171'));
    svg.append(ptSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isEnergy || isCost ? '#fbbf24' : '#8fa3b8', 'font-size': 10,
    }, ptIntText(row.batch)));
  });
  svg.append(ptSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'batch（柱高为 J/tok；悬停看 tok/s/W、$/1M、W/卡、TDP % 与 SLA）'));
  return svg;
}
function ptFreqClass(fq, homeGhz) {
  const bits = [];
  if (fq.feasible === false || fq.oom) bits.push('oom');
  if (fq.sla_ok === false) bits.push('sla');
  if (homeGhz != null && fq.freq_ghz === homeGhz) bits.push('base');
  if (fq.pareto_optimal) bits.push('pareto');
  return bits.join(' ') || null;
}
function ptFreqMarks(fq, homeGhz) {
  const marks = [];
  if (fq.feasible) marks.push('可行');
  else marks.push('不可行');
  if (fq.oom) marks.push('OOM');
  if (fq.sla_ok) marks.push('SLA 通过');
  else marks.push('SLA 未过');
  if (fq.pareto_optimal) marks.push('Pareto 前沿');
  if (homeGhz != null && fq.freq_ghz === homeGhz) marks.push('基线时钟');
  if (fq.freq_scale != null) marks.push(num(fq.freq_scale) + '×');
  if (fq.decode_tok_s != null) marks.push(num(fq.decode_tok_s) + ' tok/s');
  if (fq.prefill_tok_s != null) marks.push('prefill ' + num(fq.prefill_tok_s) + ' tok/s');
  if (fq.energy_j_per_tok != null) marks.push(num(fq.energy_j_per_tok) + ' J/tok');
  if (fq.tdp_util_pct != null) marks.push('TDP ' + ptPct(fq.tdp_util_pct));
  if (fq.usd_per_M_capex != null) marks.push('CapEx ' + num(fq.usd_per_M_capex));
  if (fq.usd_per_M_opex != null) marks.push('OpEx ' + num(fq.usd_per_M_opex));
  if (fq.capex_share != null) marks.push('CapEx ' + ptShare(fq.capex_share));
  if (fq.opex_share != null) marks.push('OpEx ' + ptShare(fq.opex_share));
  if (fq.decode_bound) marks.push('D ' + String(fq.decode_bound));
  if (fq.prefill_bound) marks.push('P ' + String(fq.prefill_bound));
  if (fq.batch != null) marks.push('batch ' + ptIntText(fq.batch));
  if (fq.error) marks.push(String(fq.error));
  return marks;
}
function ptFreqTable(rows, homeGhz) {
  const body = ptList(rows).map((fq) => h('tr', { class: ptFreqClass(fq, homeGhz) },
    h('td', { class: 'l' }, num(fq.freq_ghz) + ' GHz'),
    h('td', {}, num(fq.tpot_ms) + ' ms'),
    h('td', {}, num(fq.ttft_ms) + ' ms'),
    h('td', {}, num(fq.avg_W) + ' W'),
    h('td', {}, num(fq.tok_s_per_W) + ' tok/s/W'),
    h('td', {}, num(fq.usd_per_Mtok) + ' $/1M'),
    h('td', { class: 'l' }, ptFreqMarks(fq, homeGhz).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['GHz', 'TPOT ms', 'TTFT ms', 'W/卡', 'tok/s/W', '$/1M tokens', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function ptBreakRows(br) {
  const src = br || {};
  const share = src.share || {};
  const joule = src.J || {};
  const known = {
    mac: src.mac != null ? src.mac : joule.mac,
    vec: src.vec != null ? src.vec : joule.vec,
    sram: src.sram != null ? src.sram : joule.sram,
    dram: src.dram != null ? src.dram : joule.dram,
    interconnect: src.interconnect,
    clock: src.clock != null ? src.clock : joule.clock,
    static: src.static != null ? src.static : joule.static,
  };
  return PT_BREAK_KEYS.map((pair) => {
    const key = pair[0];
    const label = pair[1];
    let j = known[key];
    if (j == null && key === 'interconnect') {
      const io = joule.io, noc = joule.noc, wire = joule.wire;
      if (io != null || noc != null || wire != null) {
        j = (io || 0) + (noc || 0) + (wire || 0);
      }
    }
    let sh = share[key];
    if (sh == null && key === 'interconnect') {
      const io = share.io, noc = share.noc, wire = share.wire;
      if (io != null || noc != null || wire != null) sh = (io || 0) + (noc || 0) + (wire || 0);
    }
    if (sh == null && src.total && j != null) sh = j / src.total;
    return { key: key, label: label, J: j, share: sh };
  });
}
function ptBreakChart(br) {
  const rows = ptBreakRows(br).filter((bk) => bk.J != null && isFinite(bk.J));
  if (!rows.length) return h('div', { class: 'empty' }, '无分项能耗');
  const W = 760, H = 240, P = { l: 88, r: 24, t: 28, b: 28 };
  const maxJ = (Math.max.apply(null, rows.map((bk) => bk.J).concat([0])) * 1.12) || 1;
  const bh = (H - P.t - P.b) / Math.max(1, rows.length);
  const svg = ptSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(ptSvg('title', {}, 'Decode 能耗分项：MAC / 向量 / SRAM / DRAM / 互连 / 时钟 / 静态'));
  const colors = {
    mac: '#3d9cf0', vec: '#67e8f9', sram: '#34d399', dram: '#f59e0b',
    interconnect: '#a78bfa', clock: '#fbbf24', static: '#f87171',
  };
  rows.forEach((bk, i) => {
    const y = P.t + i * bh;
    const w = ((W - P.l - P.r) * Math.max(0, bk.J)) / maxJ;
    svg.append(ptSvg('text', {
      x: P.l - 8, y: y + bh / 2 + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11,
    }, bk.label));
    const rect = ptSvg('rect', {
      x: P.l, y: y + 4, width: Math.max(2, w), height: Math.max(6, bh - 8),
      fill: colors[bk.key] || '#3d9cf0', stroke: '#1f2b3b',
    });
    rect.append(ptSvg('title', {}, bk.label + ' · ' + num(bk.J) + ' J'
      + (bk.share == null ? '' : (' · ' + ptShare(bk.share)))));
    svg.append(rect);
    svg.append(ptSvg('text', {
      x: P.l + Math.max(2, w) + 6, y: y + bh / 2 + 4, fill: '#8fa3b8', 'font-size': 11,
    }, num(bk.J) + ' J'));
  });
  return svg;
}
function ptBreakTable(br) {
  const src = br || {};
  const rows = ptBreakRows(src);
  if (!rows.some((bk) => bk.J != null)) {
    return [h('thead', {}, h('tr', {}, h('th', { class: 'l' }, '分项'), h('th', {}, 'J'), h('th', {}, '份额'))),
      h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 3 }, '无分项能耗')))];
  }
  const body = rows.map((bk) => h('tr', {},
    h('td', { class: 'l' }, bk.label),
    h('td', {}, num(bk.J) + ' J'),
    h('td', {}, ptShare(bk.share))));
  const extra = [];
  if (src.compute != null) extra.push(h('tr', {}, h('td', { class: 'l' }, '计算 MAC+向量'), h('td', {}, num(src.compute) + ' J'), h('td', {}, '—')));
  if (src.hbm != null) extra.push(h('tr', {}, h('td', { class: 'l' }, 'HBM'), h('td', {}, num(src.hbm) + ' J'), h('td', {}, '—')));
  if (src.io != null && src.io) extra.push(h('tr', {}, h('td', { class: 'l' }, 'IO'), h('td', {}, num(src.io) + ' J'), h('td', {}, ptShare((src.share || {}).io))));
  if (src.static_clock != null) extra.push(h('tr', {}, h('td', { class: 'l' }, '静态+时钟'), h('td', {}, num(src.static_clock) + ' J'), h('td', {}, '—')));
  if (src.total != null) extra.push(h('tr', { class: 'base' }, h('td', { class: 'l' }, '合计'), h('td', {}, num(src.total) + ' J'), h('td', {}, '100%')));
  return [h('thead', {}, h('tr', {},
    ['分项', '能耗 J', '份额'].map((x, i) => h('th', { class: i === 0 ? 'l' : '' }, x)))),
  h('tbody', {}, body.concat(extra))];
}
function ptSensClass(sv, homeVal) {
  const bits = [];
  if (homeVal != null && sv.value === homeVal) bits.push('hot');
  return bits.join(' ') || null;
}
function ptSensMarks(sv, homeVal) {
  const marks = [];
  if (sv.kind) marks.push(String(sv.kind));
  if (homeVal != null && sv.value === homeVal) marks.push('当前工作点');
  if (sv.avg_W != null) marks.push(num(sv.avg_W) + ' W');
  if (sv.energy_j_per_tok != null) marks.push(num(sv.energy_j_per_tok) + ' J/tok');
  if (sv.decode_tok_s != null) marks.push(num(sv.decode_tok_s) + ' tok/s');
  if (sv.tok_s_per_W != null) marks.push(num(sv.tok_s_per_W) + ' tok/s/W');
  if (sv.usd_per_M_capex != null) marks.push('CapEx ' + num(sv.usd_per_M_capex));
  if (sv.usd_per_M_opex != null) marks.push('OpEx ' + num(sv.usd_per_M_opex));
  const share = sv.tco_share || {};
  if (share.package != null) marks.push('封装 ' + ptShare(share.package));
  if (share.memory != null) marks.push('内存 ' + ptShare(share.memory));
  if (share.energy != null) marks.push('电费 ' + ptShare(share.energy));
  if (share.system != null) marks.push('系统 ' + ptShare(share.system));
  return marks;
}
function ptSensTable(sens, homeKwh, homeUtil, homeLife) {
  const pack = sens || {};
  const groups = [
    ['电价 $/kWh', ptList(pack.electricity), homeKwh],
    ['利用率', ptList(pack.util), homeUtil],
    ['摊销年', ptList(pack.life_years), homeLife],
  ];
  const body = [];
  groups.forEach((g) => {
    g[1].forEach((sv) => {
      body.push(h('tr', { class: ptSensClass(sv, g[2]) },
        h('td', { class: 'l' }, g[0]),
        h('td', {}, num(sv.value)),
        h('td', {}, num(sv.usd_per_Mtok) + ' $/1M'),
        h('td', {}, ptShare(sv.capex_share)),
        h('td', {}, ptShare(sv.opex_share)),
        h('td', { class: 'l' }, ptSensMarks(sv, g[2]).map((lab) => h('span', { class: 'badge' }, lab)))));
    });
  });
  if (!body.length) {
    return [h('thead', {}, h('tr', {},
      ['轴', '取值', '$/1M tokens', 'CapEx 份额', 'OpEx 份额', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 6 }, '无敏感度数据')))];
  }
  return [h('thead', {}, h('tr', {},
    ['轴', '取值', '$/1M tokens', 'CapEx 份额', 'OpEx 份额', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function ptRecs(rows) {
  const list = ptList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.batch == null ? '' : (' · batch ' + ptIntText(rec.batch))))));
}
async function runInsightPowerTco() {
  const v0 = S.ver;
  const bEl = $('ins-pt-batches');
  const fEl = $('ins-pt-freq');
  const tdpEl = $('ins-pt-tdp');
  const kwhEl = $('ins-pt-kwh');
  const utilEl = $('ins-pt-util');
  const lifeEl = $('ins-pt-life');
  const tpotEl = $('ins-pt-tpot');
  const ttftEl = $('ins-pt-ttft');
  const batches = ptReadInts(bEl, 1, PT_SERVING_MAX, 64);
  const scales = ptReadFloats(fEl, PT_FREQ_MAX);
  const tdp = ptReadOptFloat(tdpEl, 0, PT_TDP_MAX);
  const kwh = ptReadOptFloat(kwhEl, 0, PT_KWH_MAX);
  const util = ptReadOptFloat(utilEl, 0, 1);
  const life = ptReadOptFloat(lifeEl, 0, PT_LIFE_MAX);
  const tpot = ptReadOptFloat(tpotEl, 0, PT_SLA_MAX);
  const ttft = ptReadOptFloat(ttftEl, 0, PT_SLA_MAX);
  if (batches === undefined || scales === undefined || tdp === undefined || kwh === undefined
      || util === undefined || life === undefined || tpot === undefined || ttft === undefined) {
    $('ins-pt-status').textContent = '错误：batch 网格、频率倍率、TDP、电价、利用率、摊销年和 SLA 须合法';
    $('ins-pt-status').dataset.done = '1';
    return;
  }
  $('ins-pt-status').textContent = '计算中（功耗、能效与 TCO）…';
  delete $('ins-pt-status').dataset.done;
  try {
    const r = await track(req('insight_power_tco', '/api/insight_power_tco', body({
      batches: batches, freq_scales: scales, tdp_W: tdp, usd_per_kWh: kwh, util: util,
      life_years: life, max_tpot_ms: tpot, max_ttft_ms: ttft,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const lay = r.layout || {};
    const recs = r.recommendations || sum.recommendations || [];
    const ek = r.energy_optimal || {};
    const ck = r.cost_optimal || {};
    const br = r.breakdown || base.breakdown || {};
    const sens = r.tco_sensitivity || {};
    const bits = [
      sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + ptIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + ptIntText(lay.tp) + ' PP' + ptIntText(lay.pp) + ' EP' + ptIntText(lay.ep) + ' DP' + ptIntText(lay.dp),
      'batch ' + ptIntText(r.batch) + ' · ctx ' + ptIntText(r.ctx)
        + ' · prompt ' + ptIntText(r.prompt)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + ptIntText(r.prompt_len)))
        + ' · 输出 ' + ptIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.gen_len == null ? '' : (' · gen_len ' + ptIntText(r.gen_len))),
      '时钟 ' + num(r.freq_ghz) + ' GHz · TDP ' + num(r.tdp_W) + ' W'
        + (r.tdp_src ? (' · ' + r.tdp_src) : ''),
      '能耗预设 ' + (r.energy_preset || '—') + ' · TCO ' + (r.tco_preset || '—')
        + (r.cost == null ? '' : (' · 成本 ' + String(r.cost)))
        + (r.pkg_usd == null ? '' : (' · 封装 $' + num(r.pkg_usd))),
      '电价 ' + num(r.usd_per_kWh) + ' $/kWh · 利用率 ' + num(r.util)
        + ' · 摊销 ' + num(r.life_years) + ' 年',
      (r.max_tpot_ms == null ? 'TPOT SLA 不限' : ('TPOT SLA ' + num(r.max_tpot_ms) + ' ms'))
        + ' · ' + (r.max_ttft_ms == null ? 'TTFT SLA 不限' : ('TTFT SLA ' + num(r.max_ttft_ms) + ' ms')),
      'batch 网格 ' + ptJoin(r.batches) + ' · 频率 ' + ptJoin(r.freq_ghz_list) + ' GHz'
        + (r.freq_scales == null ? '' : (' · 倍率 ' + ptJoin(r.freq_scales))),
      r.power_caps == null ? '' : ('功耗上限 ' + ptJoin(r.power_caps) + ' W'),
      r.power_sweep && r.power_sweep.length ? ('功耗扫描 ' + r.power_sweep.length + ' 点') : '',
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() + energy_report() + eval_tco(); no fitted power or cost',
      '评估 ' + ptIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-pt-summary').textContent = bits.join(' · ');
    put($('ins-pt-recs'), ptRecs(recs));
    const energyBatch = sum.energy_optimal_batch != null ? sum.energy_optimal_batch : ek.batch;
    const costBatch = sum.cost_optimal_batch != null ? sum.cost_optimal_batch : ck.batch;
    put($('ins-pt-kpis'),
      kpi('基线平均功耗 / TDP 利用率',
        (sum.baseline_avg_W != null ? sum.baseline_avg_W : base.avg_W) == null ? '—'
          : (num(sum.baseline_avg_W != null ? sum.baseline_avg_W : base.avg_W) + ' W'),
        (sum.baseline_tdp_util_pct != null ? sum.baseline_tdp_util_pct : base.tdp_util_pct) == null
          ? 'TDP —'
          : ('TDP ' + ptPct(sum.baseline_tdp_util_pct != null ? sum.baseline_tdp_util_pct : base.tdp_util_pct))
          + (r.tdp_W == null ? '' : (' · 上限 ' + num(r.tdp_W) + ' W'))
          + (base.prefill_avg_W == null ? '' : (' · prefill ' + num(base.prefill_avg_W) + ' W'))
          + (base.decode_tok_s == null ? '' : (' · ' + num(base.decode_tok_s) + ' tok/s'))
          + (base.tpot_ms == null ? '' : (' · TPOT ' + num(base.tpot_ms) + ' ms'))
          + (base.ttft_ms == null ? '' : (' · TTFT ' + num(base.ttft_ms) + ' ms'))
          + (base.sla_ok === false ? ' · 基线未过 SLA' : ''),
        (sum.baseline_tdp_util_pct != null ? sum.baseline_tdp_util_pct : base.tdp_util_pct) > 90 ? 'warn' : ''),
      kpi('J/tok',
        (sum.baseline_j_per_tok != null ? sum.baseline_j_per_tok : base.energy_j_per_tok) == null ? '—'
          : (num(sum.baseline_j_per_tok != null ? sum.baseline_j_per_tok : base.energy_j_per_tok) + ' J/tok'),
        (base.energy_mJ_per_tok == null ? '' : (num(base.energy_mJ_per_tok) + ' mJ/tok'))
          + (base.prefill_j_per_prompt_tok == null ? '' : (' · prefill ' + num(base.prefill_j_per_prompt_tok) + ' J/prompt-tok'))
          + (base.request_j_per_out_tok == null ? '' : (' · 请求 ' + num(base.request_j_per_out_tok) + ' J/out-tok')),
        ''),
      kpi('tok/s/W',
        (sum.baseline_tok_s_per_W != null ? sum.baseline_tok_s_per_W : base.tok_s_per_W) == null ? '—'
          : (num(sum.baseline_tok_s_per_W != null ? sum.baseline_tok_s_per_W : base.tok_s_per_W) + ' tok/s/W'),
        (base.tok_s_per_pkg_W == null ? '' : ('封装 ' + num(base.tok_s_per_pkg_W) + ' tok/s/W'))
          + (base.tok_s_per_chip == null ? '' : (' · ' + num(base.tok_s_per_chip) + '/卡'))
          + (base.pkg_W == null ? '' : (' · 封装 ' + num(base.pkg_W) + ' W')),
        'good'),
      kpi('$/1M tokens',
        (sum.baseline_usd_per_Mtok != null ? sum.baseline_usd_per_Mtok : base.usd_per_Mtok) == null ? '—'
          : (num(sum.baseline_usd_per_Mtok != null ? sum.baseline_usd_per_Mtok : base.usd_per_Mtok) + ' $/1M'),
        (base.usd_per_M_capex == null ? '' : ('CapEx ' + num(base.usd_per_M_capex)))
          + (base.usd_per_M_opex == null ? '' : (' · OpEx ' + num(base.usd_per_M_opex)))
          + (base.capex_share == null ? '' : (' · CapEx ' + ptShare(base.capex_share)))
          + (base.opex_share == null ? '' : (' · OpEx ' + ptShare(base.opex_share))),
        ''),
      kpi('CapEx vs OpEx 拆分',
        base.capex_share == null && base.opex_share == null ? '—'
          : (ptShare(base.capex_share) + ' / ' + ptShare(base.opex_share)),
        (base.tco_share && base.tco_share.package != null ? ('封装 ' + ptShare(base.tco_share.package)) : '封装 —')
          + (base.tco_share && base.tco_share.memory != null ? (' · 内存 ' + ptShare(base.tco_share.memory)) : '')
          + (base.tco_share && base.tco_share.system != null ? (' · 系统 ' + ptShare(base.tco_share.system)) : '')
          + (base.tco_share && base.tco_share.energy != null ? (' · 电费 ' + ptShare(base.tco_share.energy)) : '')
          + (r.usd_per_kWh == null ? '' : (' · ' + num(r.usd_per_kWh) + ' $/kWh'))
          + (r.util == null ? '' : (' · 利用率 ' + num(r.util)))
          + (r.life_years == null ? '' : (' · ' + num(r.life_years) + ' 年')),
        ''),
      kpi('能耗最优 / 成本最优 batch 膝点',
        (energyBatch == null ? '能耗 —' : ('能耗 ' + ptIntText(energyBatch)))
          + ' / ' + (costBatch == null ? '成本 —' : ('成本 ' + ptIntText(costBatch))),
        (sum.energy_optimal_j_per_tok == null && ek.energy_j_per_tok == null ? ''
          : (num(sum.energy_optimal_j_per_tok != null ? sum.energy_optimal_j_per_tok : ek.energy_j_per_tok) + ' J/tok'))
          + (ek.tok_s_per_W == null ? '' : (' · ' + num(ek.tok_s_per_W) + ' tok/s/W'))
          + (sum.cost_optimal_usd_per_Mtok == null && ck.usd_per_Mtok == null ? ''
            : (' · ' + num(sum.cost_optimal_usd_per_Mtok != null ? sum.cost_optimal_usd_per_Mtok : ck.usd_per_Mtok) + ' $/1M'))
          + (ck.batch == null ? '' : (' · 成本 batch ' + ptIntText(ck.batch)))
          + (energyBatch != null && costBatch != null && energyBatch !== costBatch
            ? ' · 能耗与成本膝点不一致' : ' · 扫描范围内膝点一致或仅一侧可行'),
        energyBatch != null || costBatch != null ? 'good' : 'warn'));
    put($('ins-pt-chart'), ptBatchChart(r.batch_sweep, energyBatch, costBatch, r.batch));
    put($('ins-pt-tbl'), ptBatchTable(r.batch_sweep, energyBatch, costBatch, r.batch));
    put($('ins-pt-freq-tbl'), ptFreqTable(r.freq_sweep, r.freq_ghz));
    put($('ins-pt-break'), ptBreakChart(br));
    put($('ins-pt-break-tbl'), ptBreakTable(br));
    put($('ins-pt-sens'), ptSensTable(sens, r.usd_per_kWh, r.util, r.life_years));
    $('ins-pt-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + ((sum.baseline_avg_W != null ? sum.baseline_avg_W : base.avg_W) == null ? 'W —'
        : (num(sum.baseline_avg_W != null ? sum.baseline_avg_W : base.avg_W) + ' W'))
      + ((sum.baseline_j_per_tok != null ? sum.baseline_j_per_tok : base.energy_j_per_tok) == null ? ''
        : (' · ' + num(sum.baseline_j_per_tok != null ? sum.baseline_j_per_tok : base.energy_j_per_tok) + ' J/tok'))
      + (energyBatch == null ? '' : (' · 能耗膝点 batch ' + ptIntText(energyBatch)))
      + (costBatch == null ? '' : (' · 成本膝点 batch ' + ptIntText(costBatch)))
      + staleTag(v0);
    $('ins-pt-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-pt-status').textContent = '错误：' + ptErrText(raw);
    $('ins-pt-status').dataset.done = '1';
  }
}

/* 0.565: Long-context and attention architecture scaling (/api/insight_context, core/context_insight.py).
   Text goes through h() / textContent. The insight_context channel aborts the previous run. */
const CX_SERVING_MAX = 16777216;
const CX_SLA_MAX = 1e9;
const CX_LEN_DEFAULT = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
const CX_MARKS = ['32768', '131072', '262144'];
function cxIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function cxList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function cxJoin(xs) {
  const list = cxList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function cxPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function cxArch(arch) {
  const key = String(arch || '');
  if (key === 'gqa') return 'GQA';
  if (key === 'mla') return 'MLA';
  if (key === 'hybrid') return '混合注意力';
  if (key === 'linear') return '线性注意力';
  if (key === 'other') return '其他';
  return key || '—';
}
function cxWall(wall) {
  const key = String(wall || '');
  if (key === 'quadratic_attention') return '二次注意力';
  if (key === 'kv_bandwidth') return 'KV 带宽';
  if (key === 'hbm_capacity') return 'HBM 容量';
  if (key === 'none') return '尚未碰到墙';
  return key || '—';
}
function cxLever(lever) {
  const key = String(lever || '');
  if (key === 'larger_hbm') return '更大 HBM';
  if (key === 'kv_quant_or_larger_hbm') return 'KV 量化或更大 HBM';
  if (key === 'kv_quant') return 'KV 量化';
  if (key === 'kv_quant_fp8_int4') return 'KV 量化 FP8/INT4';
  if (key === 'context_parallel') return 'context parallel';
  if (key === 'mla_or_linear_or_cp') return 'MLA / 线性注意力或 CP';
  if (key === 'hold') return '维持现状';
  return key || '—';
}
function cxSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function cxCross(x, y, color) {
  const d = 4.5;
  return cxSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function cxErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0) {
    return '长上下文洞察需要自回归 LLM / VLM。请切换到带 KV cache 或循环状态的模型。';
  }
  if (s.indexOf('KV cache') >= 0 || s.indexOf('recurrent') >= 0) {
    return '长上下文洞察需要 KV cache 或循环状态。请切换模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请增加卡数、降低 batch / 上下文，或换更大显存。';
  }
  if (s.indexOf('prompt_lens') >= 0 || s.indexOf('ctx_points') >= 0 || s.indexOf('context_lens') >= 0
      || s.indexOf('prompt_len') >= 0) {
    return '上下文长度须为正整数。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return '输出长度须为正整数。';
  }
  if (s.indexOf('max_tpot_ms') >= 0 || s.indexOf('max_ttft_ms') >= 0) {
    return 'TPOT / TTFT SLA 须为正有限数。';
  }
  if (s.indexOf('compare_models') >= 0 || s.indexOf('compare') >= 0) {
    return '对比模型须为 1 到 16 个已知自回归模型 id。';
  }
  return s;
}
function cxReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function cxReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function cxReadModels(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 16) return undefined;
  for (const part of parts) {
    if (!part) return undefined;
  }
  return parts;
}
function syncContextInputs() {
  const el = $('ins-ctx-lens');
  if (el && !el.dataset.touched) {
    const vals = CX_LEN_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.prompt) && S.sc.serving.prompt >= 1
        && S.sc.serving.prompt <= CX_SERVING_MAX && vals.indexOf(S.sc.serving.prompt) < 0) {
      vals.push(S.sc.serving.prompt);
    }
    vals.sort((a, b) => a - b);
    el.value = vals.join(', ');
  }
}
function cxSweepClass(row, homePrompt) {
  const bits = [];
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (row.sla_ok === false) bits.push('sla');
  if (homePrompt != null && row.prompt_len === homePrompt) bits.push('base');
  if (row.attn_dominant) bits.push('attn');
  if (row.kv_dominant) bits.push('kv');
  return bits.join(' ') || null;
}
function cxSweepMarks(row, homePrompt) {
  const marks = [];
  if (row.feasible) marks.push('可行');
  else marks.push('不可行');
  if (row.oom) marks.push('OOM');
  if (row.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (row.sla_ok) marks.push('SLA 通过');
  else marks.push('SLA 未过');
  if (homePrompt != null && row.prompt_len === homePrompt) marks.push('场景基线');
  if (row.attn_dominant) marks.push('attn_dominant');
  if (row.kv_dominant) marks.push('KV 主导');
  if (row.exceeds_model_max_ctx) marks.push('超过模型 max_ctx');
  if (row.prefill_bound) marks.push('P ' + String(row.prefill_bound));
  if (row.decode_bound) marks.push('D ' + String(row.decode_bound));
  if (row.prefill_tok_s != null) marks.push('prefill ' + num(row.prefill_tok_s) + ' tok/s');
  if (row.decode_tok_s != null) marks.push(num(row.decode_tok_s) + ' tok/s');
  if (row.prefill_attn_ms != null) marks.push('注意力 ' + num(row.prefill_attn_ms) + ' ms');
  if (row.prefill_gemm_ms != null) marks.push('GEMM ' + num(row.prefill_gemm_ms) + ' ms');
  if (row.prefill_ffn_share_pct != null) marks.push('FFN ' + cxPct(row.prefill_ffn_share_pct));
  if (row.prefill_gemm_share_pct != null) marks.push('GEMM 份额 ' + cxPct(row.prefill_gemm_share_pct));
  if (row.kv_bytes != null) marks.push('KV ' + num(row.kv_bytes) + ' B');
  if (row.kv_bytes_per_tok != null) marks.push(num(row.kv_bytes_per_tok) + ' B/tok');
  if (row.kv_traffic_bytes != null) marks.push('KV 流量 ' + num(row.kv_traffic_bytes) + ' B');
  if (row.weight_traffic_bytes != null) marks.push('权重流量 ' + num(row.weight_traffic_bytes) + ' B');
  if (row.hbm_need_gib != null) marks.push('HBM 需求 ' + num(row.hbm_need_gib) + ' GiB');
  if (row.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(row.hbm_cap_gib) + ' GiB');
  if (row.ctx != null) marks.push('ctx ' + cxIntText(row.ctx));
  if (row.batch != null) marks.push('batch ' + cxIntText(row.batch));
  if (row.out_len != null) marks.push('输出 ' + cxIntText(row.out_len));
  if (row.gen_len != null) marks.push('gen_len ' + cxIntText(row.gen_len));
  if (row.error) marks.push(String(row.error));
  const warns = cxList(row.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function cxSweepTable(rows, homePrompt) {
  const body = cxList(rows).map((row) => h('tr', { class: cxSweepClass(row, homePrompt) },
    h('td', { class: 'l' }, cxIntText(row.prompt_len)),
    h('td', {}, num(row.ttft_ms) + ' ms'),
    h('td', {}, cxPct(row.prefill_attn_share_pct)
      + (row.attn_dominant ? ' · attn_dominant' : '')),
    h('td', {}, num(row.tpot_ms) + ' ms'),
    h('td', {}, num(row.kv_gib) + ' GiB'),
    h('td', {}, cxPct(row.kv_share_of_decode_traffic_pct)),
    h('td', {}, cxPct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', { class: 'l' }, cxSweepMarks(row, homePrompt).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['上下文', 'TTFT', '注意力份额', 'TPOT', 'KV GiB', 'KV 流量份额', 'HBM 利用率', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function cxSweepChart(rows, homePrompt, attnX, kvX, fitX) {
  const pts = cxList(rows).filter((row) => row && isFinite(row.prompt_len) && row.prompt_len > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const ttft = pts.map((row) => row.ttft_ms).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, ttft.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = cxSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(cxSvg('title', {}, '上下文长度扫描：TTFT、注意力主导与 HBM 边界'));
  svg.append(cxSvg('text', { x: P.l, y: 16, fill: '#f59e0b', 'font-size': 11 }, '黄 注意力主导'));
  svg.append(cxSvg('text', { x: P.l + 96, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(cxSvg('text', { x: P.l + 184, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM / SLA 未过'));
  svg.append(cxSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(cxSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(cxSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isBase = homePrompt != null && row.prompt_len === homePrompt;
    const j = isFinite(row.ttft_ms) ? row.ttft_ms : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.fits_hbm === false || row.sla_ok === false) ? '#7f1d1d'
      : (row.attn_dominant ? '#f59e0b' : (isBase ? '#3d9cf0' : '#67e8f9'));
    const rect = cxSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = 'prompt ' + cxIntText(row.prompt_len)
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · 注意力 ' + cxPct(row.prefill_attn_share_pct)
      + (row.attn_dominant ? ' · attn_dominant' : '')
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · KV ' + num(row.kv_gib) + ' GiB'
      + ' · KV 流量 ' + cxPct(row.kv_share_of_decode_traffic_pct)
      + ' · HBM ' + cxPct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')
      + (row.sla_ok ? ' · SLA 通过' : ' · SLA 未过')
      + (isBase ? ' · 场景基线' : '')
      + (attnX != null && row.prompt_len >= attnX ? ' · 过注意力交叉' : '')
      + (kvX != null && row.prompt_len >= kvX ? ' · 过 KV 交叉' : '')
      + (fitX != null && row.prompt_len > fitX ? ' · 过 HBM 上限' : '');
    rect.append(cxSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.fits_hbm === false || row.sla_ok === false) {
      svg.append(cxCross(x + bw / 2, H - P.b - 8, '#f87171'));
    }
    svg.append(cxSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, cxIntText(row.prompt_len)));
  });
  svg.append(cxSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '上下文长度（柱高为 TTFT ms；悬停看注意力份额、TPOT、KV 与 HBM）'));
  return svg;
}
function cxMarkText(mk) {
  if (!mk) return '—';
  return 'TTFT ' + num(mk.ttft_ms) + ' ms'
    + ' · TPOT ' + num(mk.tpot_ms) + ' ms'
    + ' · 注意力 ' + cxPct(mk.prefill_attn_share_pct)
    + ' · KV ' + num(mk.kv_gib) + ' GiB'
    + (mk.fits_hbm ? ' · fits_hbm' : ' · OOM')
    + (mk.attn_dominant ? ' · attn_dominant' : '')
    + (mk.kv_dominant ? ' · KV 主导' : '');
}
function cxCmpClass(cmp, homeModel) {
  const bits = [];
  const sweep = cxList(cmp.context_sweep);
  if (sweep.some((row) => row.fits_hbm === false || row.oom)) bits.push('oom');
  if (homeModel && cmp.model_id === homeModel) bits.push('home');
  return bits.join(' ') || null;
}
function cxCmpMarks(cmp) {
  const marks = [];
  if (cmp.arch) marks.push(cxArch(cmp.arch));
  if (cmp.moe) marks.push('MoE');
  else marks.push('稠密');
  if (cmp.model_max_ctx != null) marks.push('max_ctx ' + cxIntText(cmp.model_max_ctx));
  const xo = cmp.crossovers || {};
  if (xo.attn_crossover_tokens != null) marks.push('注意力交叉 ' + cxIntText(xo.attn_crossover_tokens));
  if (xo.kv_crossover_tokens != null) marks.push('KV 交叉 ' + cxIntText(xo.kv_crossover_tokens));
  if (xo.max_fit_context_tokens != null) marks.push('HBM 上限 ' + cxIntText(xo.max_fit_context_tokens));
  if (xo.max_sla_context_tokens != null) marks.push('SLA 上限 ' + cxIntText(xo.max_sla_context_tokens));
  if (xo.max_batch_at_longest_context != null) {
    marks.push('最长点最大 batch ' + cxIntText(xo.max_batch_at_longest_context));
  }
  if (xo.search_hi_tokens != null) marks.push('搜索上界 ' + cxIntText(xo.search_hi_tokens));
  if (xo.longest_scanned_tokens != null) marks.push('最长扫描 ' + cxIntText(xo.longest_scanned_tokens));
  return marks;
}
function cxCmpTable(rows, homeModel) {
  const list = cxList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['模型', '架构', '注意力交叉', 'KV 交叉', 'HBM 上限', '32K / 128K / 256K', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '未启用跨架构对比')))];
  }
  const body = list.map((cmp) => {
    const xo = cmp.crossovers || {};
    const marks = cmp.marks || {};
    const mk32 = marks['32768'];
    const mk128 = marks['131072'];
    const mk256 = marks['262144'];
    return h('tr', { class: cxCmpClass(cmp, homeModel) },
      h('td', { class: 'l' }, cmp.model_id || '—'),
      h('td', {}, cxArch(cmp.arch)),
      h('td', {}, xo.attn_crossover_tokens == null ? '—' : (cxIntText(xo.attn_crossover_tokens) + ' tok')),
      h('td', {}, xo.kv_crossover_tokens == null ? '—' : (cxIntText(xo.kv_crossover_tokens) + ' tok')),
      h('td', {}, xo.max_fit_context_tokens == null ? '—' : (cxIntText(xo.max_fit_context_tokens) + ' tok')),
      h('td', { class: 'l' },
        '32K ' + cxMarkText(mk32) + ' · 128K ' + cxMarkText(mk128) + ' · 256K ' + cxMarkText(mk256)),
      h('td', { class: 'l' }, cxCmpMarks(cmp).map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['模型', '架构', '注意力交叉', 'KV 交叉', 'HBM 上限', '32K / 128K / 256K', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function cxRecs(rows) {
  const list = cxList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.wall ? (' · ' + cxWall(rec.wall)) : '')
      + (rec.lever ? (' · ' + cxLever(rec.lever)) : '')
      + (rec.tokens == null ? '' : (' · ' + cxIntText(rec.tokens) + ' tok')))));
}
async function runInsightContext() {
  const v0 = S.ver;
  const lensEl = $('ins-ctx-lens');
  const tpotEl = $('ins-ctx-tpot');
  const ttftEl = $('ins-ctx-ttft');
  const cmpEl = $('ins-ctx-compare');
  const modelsEl = $('ins-ctx-models');
  const lens = cxReadInts(lensEl, 1, CX_SERVING_MAX, 64);
  const tpot = cxReadOptFloat(tpotEl, 0, CX_SLA_MAX);
  const ttft = cxReadOptFloat(ttftEl, 0, CX_SLA_MAX);
  const mode = cmpEl ? String(cmpEl.value || '') : '';
  let compare = null;
  let models = null;
  if (mode === 'default') compare = true;
  if (mode === 'custom') {
    models = cxReadModels(modelsEl);
    if (models === undefined || models === null) {
      $('ins-ctx-status').textContent = '错误：自定义对比须填写 1 到 16 个模型 id';
      $('ins-ctx-status').dataset.done = '1';
      return;
    }
  }
  if (lens === undefined || tpot === undefined || ttft === undefined) {
    $('ins-ctx-status').textContent = '错误：上下文长度网格和 SLA 须合法';
    $('ins-ctx-status').dataset.done = '1';
    return;
  }
  $('ins-ctx-status').textContent = '计算中（长上下文与注意力架构缩放）…';
  delete $('ins-ctx-status').dataset.done;
  try {
    const r = await track(req('insight_context', '/api/insight_context', body({
      prompt_lens: lens, max_tpot_ms: tpot, max_ttft_ms: ttft,
      compare_models: models, compare: compare,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const lay = r.layout || {};
    const xo = r.crossovers || {};
    const recs = r.recommendations || sum.recommendations || [];
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密') + ' · ' + cxArch(r.arch || sum.arch),
      (r.chip || '—') + ' · ' + cxIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + cxIntText(lay.tp) + ' PP' + cxIntText(lay.pp) + ' EP' + cxIntText(lay.ep) + ' DP' + cxIntText(lay.dp),
      'batch ' + cxIntText(r.batch) + ' · ctx ' + cxIntText(r.ctx)
        + ' · prompt ' + cxIntText(r.prompt)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + cxIntText(r.prompt_len)))
        + ' · 输出 ' + cxIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.gen_len == null ? '' : (' · gen_len ' + cxIntText(r.gen_len))),
      r.model_max_ctx == null ? '模型 max_ctx —' : ('模型 max_ctx ' + cxIntText(r.model_max_ctx)),
      (r.max_tpot_ms == null ? 'TPOT SLA 不限' : ('TPOT SLA ' + num(r.max_tpot_ms) + ' ms'))
        + ' · ' + (r.max_ttft_ms == null ? 'TTFT SLA 不限' : ('TTFT SLA ' + num(r.max_ttft_ms) + ' ms')),
      '上下文网格 ' + cxJoin(r.prompt_lens)
        + (r.context_lens == null ? '' : (' · context_lens ' + cxJoin(r.context_lens))),
      r.compare_models == null ? '未对比架构' : ('对比 ' + cxJoin(r.compare_models)),
      '基线 prompt ' + cxIntText(base.prompt_len) + ' · ctx ' + cxIntText(base.ctx)
        + ' · batch ' + cxIntText(base.batch)
        + ' · 输出 ' + cxIntText(base.out_len)
        + (base.gen_len == null ? '' : (' · gen_len ' + cxIntText(base.gen_len)))
        + (base.feasible ? ' · 可行' : ' · 不可行')
        + (base.oom ? ' · OOM' : '')
        + (base.exceeds_model_max_ctx ? ' · 超过模型 max_ctx' : '')
        + (base.prefill_tok_s == null ? '' : (' · prefill ' + num(base.prefill_tok_s) + ' tok/s'))
        + (base.prefill_ffn_share_pct == null ? '' : (' · FFN ' + cxPct(base.prefill_ffn_share_pct)))
        + (base.prefill_gemm_share_pct == null ? '' : (' · GEMM 份额 ' + cxPct(base.prefill_gemm_share_pct)))
        + (base.prefill_bound ? (' · P ' + String(base.prefill_bound)) : '')
        + (base.decode_bound ? (' · D ' + String(base.decode_bound)) : '')
        + (base.kv_bytes == null ? '' : (' · KV ' + num(base.kv_bytes) + ' B'))
        + (base.kv_bytes_per_tok == null ? '' : (' · ' + num(base.kv_bytes_per_tok) + ' B/tok'))
        + (base.kv_traffic_bytes == null ? '' : (' · KV 流量 ' + num(base.kv_traffic_bytes) + ' B'))
        + (base.weight_traffic_bytes == null ? '' : (' · 权重流量 ' + num(base.weight_traffic_bytes) + ' B'))
        + (base.error ? (' · ' + String(base.error)) : '')
        + (cxList(base.warnings).length ? (' · ' + cxList(base.warnings).map((w) => String(w)).join(' / ')) : ''),
      '首先碰到 ' + cxWall(sum.first_wall) + ' · 杠杆 ' + cxLever(sum.highest_leverage_lever),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after serving.prompt / serving.ctx replacement',
      '评估 ' + cxIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-ctx-summary').textContent = bits.join(' · ');
    put($('ins-ctx-recs'), cxRecs(recs));
    const attnX = r.attn_crossover_tokens != null ? r.attn_crossover_tokens
      : (sum.attn_crossover_tokens != null ? sum.attn_crossover_tokens : xo.attn_crossover_tokens);
    const kvX = r.kv_crossover_tokens != null ? r.kv_crossover_tokens
      : (sum.kv_crossover_tokens != null ? sum.kv_crossover_tokens : xo.kv_crossover_tokens);
    const fitX = r.max_fit_context_tokens != null ? r.max_fit_context_tokens
      : (sum.max_fit_context_tokens != null ? sum.max_fit_context_tokens : xo.max_fit_context_tokens);
    const slaX = r.max_sla_context_tokens != null ? r.max_sla_context_tokens
      : (sum.max_sla_context_tokens != null ? sum.max_sla_context_tokens : xo.max_sla_context_tokens);
    put($('ins-ctx-kpis'),
      kpi('注意力交叉点',
        attnX == null ? '尚未交叉' : (cxIntText(attnX) + ' tok'),
        '基线注意力份额 ' + cxPct(sum.baseline_attn_share_pct != null
          ? sum.baseline_attn_share_pct : base.prefill_attn_share_pct)
          + (base.attn_dominant ? ' · 基线已 attn_dominant' : ' · 基线尚未主导')
          + (base.prefill_attn_ms == null ? '' : (' · ' + num(base.prefill_attn_ms) + ' ms'))
          + (base.prefill_gemm_ms == null ? '' : (' · GEMM ' + num(base.prefill_gemm_ms) + ' ms'))
          + (base.ttft_ms == null ? '' : (' · TTFT ' + num(base.ttft_ms) + ' ms')),
        attnX == null ? '' : 'warn'),
      kpi('KV 交叉点',
        kvX == null ? '尚未交叉' : (cxIntText(kvX) + ' tok'),
        '基线 KV ' + num(sum.baseline_kv_gib != null ? sum.baseline_kv_gib : base.kv_gib) + ' GiB'
          + (base.kv_share_of_decode_traffic_pct == null ? ''
            : (' · 流量份额 ' + cxPct(base.kv_share_of_decode_traffic_pct)))
          + (base.kv_dominant ? ' · 基线 KV 主导' : ' · 基线权重流量更大')
          + (base.tpot_ms == null ? '' : (' · TPOT ' + num(base.tpot_ms) + ' ms'))
          + (base.decode_tok_s == null ? '' : (' · ' + num(base.decode_tok_s) + ' tok/s')),
        kvX == null ? '' : 'warn'),
      kpi('HBM 最长上下文',
        fitX == null ? '当前 batch 放不下' : (cxIntText(fitX) + ' tok'),
        (base.fits_hbm ? '基线 fits_hbm' : '基线 OOM')
          + (base.hbm_util_pct == null ? '' : (' · HBM ' + cxPct(base.hbm_util_pct)))
          + (base.hbm_need_gib == null ? '' : (' · 需求 ' + num(base.hbm_need_gib) + ' GiB'))
          + (base.hbm_cap_gib == null ? '' : (' / ' + num(base.hbm_cap_gib) + ' GiB'))
          + (xo.max_batch_at_longest_context == null && sum.max_batch_at_longest_context == null ? ''
            : (' · 最长点最大 batch '
              + cxIntText(sum.max_batch_at_longest_context != null
                ? sum.max_batch_at_longest_context : xo.max_batch_at_longest_context))),
        fitX == null || base.fits_hbm === false ? 'warn' : 'good'),
      kpi('SLA 上限',
        slaX == null ? ((r.max_tpot_ms == null && r.max_ttft_ms == null) ? '未设 SLA' : '无可行点')
          : (cxIntText(slaX) + ' tok'),
        (r.max_tpot_ms == null ? 'TPOT 不限' : ('TPOT ≤ ' + num(r.max_tpot_ms) + ' ms'))
          + ' · ' + (r.max_ttft_ms == null ? 'TTFT 不限' : ('TTFT ≤ ' + num(r.max_ttft_ms) + ' ms'))
          + (base.sla_ok === false ? ' · 基线未过 SLA' : ' · 基线 SLA 通过')
          + (xo.search_hi_tokens == null ? '' : (' · 搜索上界 ' + cxIntText(xo.search_hi_tokens)))
          + (xo.longest_scanned_tokens == null ? '' : (' · 最长扫描 ' + cxIntText(xo.longest_scanned_tokens))),
        slaX == null && (r.max_tpot_ms != null || r.max_ttft_ms != null) ? 'warn' : ''));
    put($('ins-ctx-chart'), cxSweepChart(r.context_sweep, r.prompt, attnX, kvX, fitX));
    put($('ins-ctx-tbl'), cxSweepTable(r.context_sweep, r.prompt));
    put($('ins-ctx-cmp'), cxCmpTable(r.arch_comparison, r.model_id));
    $('ins-ctx-status').textContent = '完成 · ' + (r.model_id || '—') + ' · '
      + cxArch(r.arch)
      + (attnX == null ? '' : (' · 注意力交叉 ' + cxIntText(attnX)))
      + (kvX == null ? '' : (' · KV 交叉 ' + cxIntText(kvX)))
      + (fitX == null ? '' : (' · HBM 上限 ' + cxIntText(fitX)))
      + (slaX == null ? '' : (' · SLA 上限 ' + cxIntText(slaX)))
      + staleTag(v0);
    $('ins-ctx-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-ctx-status').textContent = '错误：' + cxErrText(raw);
    $('ins-ctx-status').dataset.done = '1';
  }
}

/* 0.569: MoE expert parallelism and All-to-All communication (/api/insight_moe, core/moe_insight.py).
   Text goes through h() / textContent. The insight_moe channel aborts the previous run. */
const ME_SERVING_MAX = 16777216;
const ME_CHIP_MAX = 64;
const ME_BW_MAX = 64;
const ME_SKEW_MAX = 64;
const ME_BATCH_DEFAULT = [1, 4, 16, 32, 64, 128, 256];
const ME_BW_DEFAULT = [0.25, 0.5, 1, 2, 4];
const ME_SKEW_DEFAULT = [1, 1.25, 1.5, 2, 4];
function meIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function meList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function meJoin(xs) {
  const list = meList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function mePct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function mePair(tp, ep) {
  if (tp == null || ep == null) return '—';
  return 'TP' + meIntText(tp) + ' EP' + meIntText(ep);
}
function meKind(kind) {
  const key = String(kind || '');
  if (key === 'comm') return 'comm';
  if (key === 'compute') return 'compute';
  if (key === 'memory') return 'memory';
  return key || '—';
}
function meWall(wall) {
  const key = String(wall || '');
  if (key === 'all_to_all') return 'All-to-All 通信';
  if (key === 'tp_comm') return 'TP 集合通信';
  if (key === 'hbm_bandwidth') return 'HBM 带宽';
  if (key === 'hbm_capacity') return 'HBM 容量';
  if (key === 'compute') return '计算';
  if (key === 'none') return '尚未碰到墙';
  return key || '—';
}
function meSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function meCross(x, y, color) {
  const d = 4.5;
  return meSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function meErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('MoE') >= 0 || s.indexOf('moe insight needs a MoE') >= 0) {
    return 'MoE 专家并行洞察需要 MoE 模型。请切换到带路由专家的模型，不要使用稠密模型。';
  }
  if (s.indexOf('autoregressive') >= 0) {
    return 'MoE 专家并行洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请增加 EP、降低 batch，或换更大显存。';
  }
  if (s.indexOf('n_chips') >= 0 || s.indexOf('max_chips') >= 0) {
    return '芯片预算须为正整数，且 n_chips 不超过 max_chips（上限 64）。';
  }
  if (s.indexOf('tp_ep_grid') >= 0) {
    return '(tp, ep) 网格须合法：每对 tp × ep 等于芯片预算，且 ep 不超过专家数。';
  }
  if (s.indexOf('batches') >= 0 || s.indexOf('batch_sizes') >= 0 || s.indexOf('batch_size') >= 0
      || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('bw_scales') >= 0) {
    return '链路带宽倍率须为正有限数。';
  }
  if (s.indexOf('skews') >= 0 || s.indexOf('moe_skew') >= 0) {
    return 'moe_skew 须为不小于 1 的有限数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return '输出长度须为正整数。';
  }
  return s;
}
function meReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function meReadFloats(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n >= lo) || n > hi || (lo === 0 && !(n > 0))) return undefined;
    out.push(n);
  }
  return out;
}
function meReadOptInt(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
  return n;
}
function meReadGrid(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const bits = part.split(':').map((s) => s.trim());
    if (bits.length !== 2) return undefined;
    const tp = Number(bits[0]);
    const ep = Number(bits[1]);
    if (!Number.isInteger(tp) || !Number.isInteger(ep) || tp < 1 || ep < 1
        || tp > ME_CHIP_MAX || ep > ME_CHIP_MAX) return undefined;
    out.push([tp, ep]);
  }
  return out;
}
function syncMoeInputs() {
  const el = $('ins-moe-chips');
  if (el && !el.dataset.touched) {
    let n = 8;
    if (S.sc && S.sc.layout) {
      const scLay = S.sc.layout;
      const cardsN = (Number(scLay.pp) || 1) * (Number(scLay.tp) || 1) * (Number(scLay.dp) || 1)
        * (Number(scLay.sp) || 1);
      if (Number.isInteger(cardsN) && cardsN > 1 && cardsN <= ME_CHIP_MAX) n = cardsN;
    }
    el.value = String(n);
  }
}
function mePointMarks(pt) {
  const marks = [];
  if (!pt) return marks;
  marks.push(mePair(pt.tp, pt.ep));
  if (pt.pp != null) marks.push('PP' + meIntText(pt.pp));
  if (pt.dp != null) marks.push('DP' + meIntText(pt.dp));
  if (pt.etp != null) marks.push('ETP' + meIntText(pt.etp));
  if (pt.n_chips != null) marks.push(meIntText(pt.n_chips) + ' 芯片');
  if (pt.layout) marks.push(String(pt.layout));
  if (pt.batch != null) marks.push('batch ' + meIntText(pt.batch));
  if (pt.prompt_len != null) marks.push('prompt ' + meIntText(pt.prompt_len));
  if (pt.out_len != null) marks.push('输出 ' + meIntText(pt.out_len));
  if (pt.link_GBps != null) marks.push('link ' + num(pt.link_GBps) + ' GB/s');
  if (pt.moe_skew != null) marks.push('moe_skew ' + num(pt.moe_skew));
  if (pt.feasible) marks.push('可行');
  else marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (pt.ttft_ms != null) marks.push('TTFT ' + num(pt.ttft_ms) + ' ms');
  if (pt.tpot_ms != null) marks.push('TPOT ' + num(pt.tpot_ms) + ' ms');
  if (pt.decode_tok_s != null) marks.push(num(pt.decode_tok_s) + ' tok/s');
  if (pt.tok_s != null) marks.push('tok_s ' + num(pt.tok_s));
  if (pt.tok_s_per_chip != null) marks.push(num(pt.tok_s_per_chip) + ' tok/s/chip');
  if (pt.prefill_tok_s != null) marks.push('prefill ' + num(pt.prefill_tok_s) + ' tok/s');
  if (pt.a2a_ms != null) marks.push('All-to-All ' + num(pt.a2a_ms) + ' ms');
  if (pt.tp_comm_ms != null) marks.push('TP 通信 ' + num(pt.tp_comm_ms) + ' ms');
  if (pt.other_comm_ms != null) marks.push('其他通信 ' + num(pt.other_comm_ms) + ' ms');
  if (pt.comm_ms != null) marks.push('通信合计 ' + num(pt.comm_ms) + ' ms');
  if (pt.a2a_share_pct != null) marks.push('All-to-All 份额 ' + mePct(pt.a2a_share_pct));
  if (pt.tp_comm_share_pct != null) marks.push('TP 份额 ' + mePct(pt.tp_comm_share_pct));
  if (pt.comm_share_pct != null) marks.push('通信份额 ' + mePct(pt.comm_share_pct));
  if (pt.a2a_bytes != null) marks.push('All-to-All ' + num(pt.a2a_bytes) + ' B');
  if (pt.tp_comm_bytes != null) marks.push('TP 通信 ' + num(pt.tp_comm_bytes) + ' B');
  if (pt.prefill_a2a_ms != null) marks.push('P All-to-All ' + num(pt.prefill_a2a_ms) + ' ms');
  if (pt.prefill_tp_comm_ms != null) marks.push('P TP 通信 ' + num(pt.prefill_tp_comm_ms) + ' ms');
  if (pt.prefill_comm_ms != null) marks.push('P 通信 ' + num(pt.prefill_comm_ms) + ' ms');
  if (pt.prefill_a2a_share_pct != null) marks.push('P All-to-All 份额 ' + mePct(pt.prefill_a2a_share_pct));
  if (pt.prefill_tp_comm_share_pct != null) marks.push('P TP 份额 ' + mePct(pt.prefill_tp_comm_share_pct));
  if (pt.weight_gib != null) marks.push('权重 ' + num(pt.weight_gib) + ' GiB');
  if (pt.expert_weight_gib != null) marks.push('专家权重 ' + num(pt.expert_weight_gib) + ' GiB');
  if (pt.hot_weight_gib != null) marks.push('热权重 ' + num(pt.hot_weight_gib) + ' GiB');
  if (pt.kv_gib != null) marks.push('KV ' + num(pt.kv_gib) + ' GiB');
  if (pt.hbm_need_gib != null) marks.push('HBM 需求 ' + num(pt.hbm_need_gib) + ' GiB');
  if (pt.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(pt.hbm_cap_gib) + ' GiB');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + mePct(pt.hbm_util_pct));
  if (pt.weight_hbm_util_pct != null) marks.push('权重 HBM ' + mePct(pt.weight_hbm_util_pct));
  if (pt.kv_hbm_util_pct != null) marks.push('KV HBM ' + mePct(pt.kv_hbm_util_pct));
  if (pt.weight_bytes != null) marks.push('权重 ' + num(pt.weight_bytes) + ' B');
  if (pt.expert_weight_bytes != null) marks.push('专家权重 ' + num(pt.expert_weight_bytes) + ' B');
  if (pt.kv_bytes != null) marks.push('KV ' + num(pt.kv_bytes) + ' B');
  if (pt.tokens_per_expert != null) marks.push('每专家 token ' + num(pt.tokens_per_expert));
  if (pt.local_tokens_per_expert != null) marks.push('本地每专家 ' + num(pt.local_tokens_per_expert));
  if (pt.pairs_local != null) marks.push('pairs_local ' + num(pt.pairs_local));
  if (pt.hit_experts != null) marks.push('命中专家 ' + meIntText(pt.hit_experts));
  if (pt.n_local_experts != null) marks.push('本地专家 ' + meIntText(pt.n_local_experts));
  if (pt.m_e != null) marks.push('m_e ' + num(pt.m_e));
  if (pt.arithmetic_intensity != null) marks.push('算术强度 ' + num(pt.arithmetic_intensity));
  if (pt.decode_bound) marks.push('D ' + String(pt.decode_bound));
  if (pt.prefill_bound) marks.push('P ' + String(pt.prefill_bound));
  if (pt.decode_bound_kind) marks.push(meKind(pt.decode_bound_kind));
  if (pt.prefill_bound_kind) marks.push('P ' + meKind(pt.prefill_bound_kind));
  if (pt.comm_bound) marks.push('comm');
  if (pt.compute_bound) marks.push('compute');
  if (pt.memory_bound) marks.push('memory');
  if (pt.error) marks.push(String(pt.error));
  const warns = meList(pt.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function meSweepClass(row, homeTp, homeEp, bestTp, bestEp, ttftTp, ttftEp) {
  const bits = [];
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (homeTp != null && homeEp != null && row.tp === homeTp && row.ep === homeEp) bits.push('base');
  if (bestTp != null && bestEp != null && row.tp === bestTp && row.ep === bestEp) bits.push('best');
  if (ttftTp != null && ttftEp != null && row.tp === ttftTp && row.ep === ttftEp) bits.push('ttft');
  return bits.join(' ') || null;
}
function meSweepMarks(row, homeTp, homeEp, bestTp, bestEp, ttftTp, ttftEp) {
  const marks = mePointMarks(row);
  if (homeTp != null && homeEp != null && row.tp === homeTp && row.ep === homeEp) marks.push('场景基线');
  if (bestTp != null && bestEp != null && row.tp === bestTp && row.ep === bestEp) marks.push('decode 最优');
  if (ttftTp != null && ttftEp != null && row.tp === ttftTp && row.ep === ttftEp) marks.push('TTFT 最优');
  if (row.ep === 1) marks.push('纯 TP');
  return marks;
}
function meSweepTable(rows, homeTp, homeEp, bestTp, bestEp, ttftTp, ttftEp) {
  const body = meList(rows).map((row) => h('tr', { class: meSweepClass(row, homeTp, homeEp, bestTp, bestEp, ttftTp, ttftEp) },
    h('td', { class: 'l' }, mePair(row.tp, row.ep)),
    h('td', {}, num(row.ttft_ms) + ' ms'),
    h('td', {}, num(row.tpot_ms) + ' ms'),
    h('td', {}, num(row.decode_tok_s) + ' tok/s'),
    h('td', {}, num(row.tok_s_per_chip)),
    h('td', {}, num(row.a2a_ms) + ' / ' + num(row.tp_comm_ms) + ' ms'),
    h('td', {}, mePct(row.a2a_share_pct) + ' / ' + mePct(row.tp_comm_share_pct)),
    h('td', {}, mePct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', { class: 'l' }, h('span', { class: 'badge' }, meKind(row.decode_bound_kind))),
    h('td', { class: 'l' }, meSweepMarks(row, homeTp, homeEp, bestTp, bestEp, ttftTp, ttftEp)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['(tp, ep)', 'Prefill TTFT', 'Decode TPOT', 'tok/s', 'tok/s/chip',
      'All-to-All / TP 通信', '通信份额', 'HBM 利用率', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 || i === 9 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function meSweepChart(rows, homeTp, homeEp, bestTp, bestEp) {
  const pts = meList(rows).filter((row) => row && isFinite(row.tp) && isFinite(row.ep));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const toks = pts.map((row) => row.decode_tok_s).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, toks.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = meSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(meSvg('title', {}, '(tp, ep) 分解扫描：decode tok/s、瓶颈与 HBM 边界'));
  svg.append(meSvg('text', { x: P.l, y: 16, fill: '#34d399', 'font-size': 11 }, '绿 decode 最优'));
  svg.append(meSvg('text', { x: P.l + 108, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(meSvg('text', { x: P.l + 196, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM'));
  svg.append(meSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(meSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(meSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isBase = homeTp != null && homeEp != null && row.tp === homeTp && row.ep === homeEp;
    const isBest = bestTp != null && bestEp != null && row.tp === bestTp && row.ep === bestEp;
    const j = isFinite(row.decode_tok_s) ? row.decode_tok_s : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.fits_hbm === false) ? '#7f1d1d'
      : (isBest ? '#34d399' : (isBase ? '#3d9cf0' : '#67e8f9'));
    const rect = meSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = mePair(row.tp, row.ep)
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · ' + num(row.decode_tok_s) + ' tok/s'
      + ' · ' + num(row.tok_s_per_chip) + ' tok/s/chip'
      + ' · All-to-All ' + num(row.a2a_ms) + ' ms'
      + ' · TP 通信 ' + num(row.tp_comm_ms) + ' ms'
      + ' · All-to-All 份额 ' + mePct(row.a2a_share_pct)
      + ' · HBM ' + mePct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')
      + ' · ' + meKind(row.decode_bound_kind)
      + (isBase ? ' · 场景基线' : '')
      + (isBest ? ' · decode 最优' : '');
    rect.append(meSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.fits_hbm === false) {
      svg.append(meCross(x + bw / 2, H - P.b - 8, '#f87171'));
    }
    svg.append(meSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, mePair(row.tp, row.ep)));
  });
  svg.append(meSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '(tp, ep)（柱高为 decode tok/s；悬停看 TTFT、TPOT、All-to-All 与 HBM）'));
  return svg;
}
function meBatchClass(bat, homeBatch) {
  const bits = [];
  if (bat.feasible === false || bat.oom || bat.fits_hbm === false) bits.push('oom');
  if (homeBatch != null && bat.batch === homeBatch) bits.push('base');
  return bits.join(' ') || null;
}
function meBatchMarks(bat, homeBatch) {
  const marks = mePointMarks(bat);
  if (homeBatch != null && bat.batch === homeBatch) marks.push('场景基线');
  return marks;
}
function meBatchTable(rows, homeBatch) {
  const body = meList(rows).map((bat) => h('tr', { class: meBatchClass(bat, homeBatch) },
    h('td', { class: 'l' }, meIntText(bat.batch)),
    h('td', {}, num(bat.tokens_per_expert)),
    h('td', {}, num(bat.local_tokens_per_expert)),
    h('td', {}, num(bat.arithmetic_intensity)),
    h('td', {}, num(bat.tpot_ms) + ' ms'),
    h('td', {}, num(bat.decode_tok_s) + ' tok/s'),
    h('td', {}, mePct(bat.a2a_share_pct)),
    h('td', { class: 'l' }, meBatchMarks(bat, homeBatch).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['batch', '每专家 token', '本地每专家', '算术强度', 'TPOT', '吞吐', 'All-to-All 份额', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function meBatchChart(rows, homeBatch) {
  const pts = meList(rows).filter((bat) => bat && isFinite(bat.batch) && bat.batch > 0);
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const toks = pts.map((bat) => bat.tokens_per_expert).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, toks.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = meSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(meSvg('title', {}, 'Batch 扫描：每专家 token、算术强度与 All-to-All 份额'));
  svg.append(meSvg('text', { x: P.l, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(meSvg('text', { x: P.l + 96, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM'));
  svg.append(meSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(meSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(meSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((bat, i) => {
    const x = P.l + i * bw;
    const isBase = homeBatch != null && bat.batch === homeBatch;
    const j = isFinite(bat.tokens_per_expert) ? bat.tokens_per_expert : 0;
    const y = Y(j);
    const fill = (bat.feasible === false || bat.fits_hbm === false) ? '#7f1d1d'
      : (isBase ? '#3d9cf0' : '#67e8f9');
    const rect = meSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = 'batch ' + meIntText(bat.batch)
      + ' · 每专家 ' + num(bat.tokens_per_expert)
      + ' · 本地 ' + num(bat.local_tokens_per_expert)
      + ' · 算术强度 ' + num(bat.arithmetic_intensity)
      + ' · TPOT ' + num(bat.tpot_ms) + ' ms'
      + ' · ' + num(bat.decode_tok_s) + ' tok/s'
      + ' · All-to-All 份额 ' + mePct(bat.a2a_share_pct)
      + (isBase ? ' · 场景基线' : '');
    rect.append(meSvg('title', {}, tip));
    svg.append(rect);
    svg.append(meSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, meIntText(bat.batch)));
  });
  svg.append(meSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, 'batch（柱高为每专家 token = B × top_k / n_experts）'));
  return svg;
}
function meBwClass(bw) {
  const bits = [];
  if (bw.feasible === false || bw.oom || bw.fits_hbm === false) bits.push('oom');
  if (bw.scale === 1 || bw.scale === 1.0) bits.push('base');
  return bits.join(' ') || null;
}
function meBwMarks(bw) {
  const marks = mePointMarks(bw);
  if (bw.scale != null) marks.push(num(bw.scale) + 'x');
  if (bw.link_field) marks.push(String(bw.link_field));
  if (bw.scale === 1 || bw.scale === 1.0) marks.push('场景基线');
  return marks;
}
function meBwTable(rows) {
  const body = meList(rows).map((bw) => h('tr', { class: meBwClass(bw) },
    h('td', { class: 'l' }, num(bw.scale) + 'x'),
    h('td', {}, num(bw.link_GBps) + ' GB/s'),
    h('td', {}, num(bw.tpot_ms) + ' ms'),
    h('td', {}, num(bw.decode_tok_s) + ' tok/s'),
    h('td', {}, num(bw.a2a_ms) + ' ms'),
    h('td', {}, mePct(bw.a2a_share_pct)),
    h('td', { class: 'l' }, h('span', { class: 'badge' }, meKind(bw.decode_bound_kind))),
    h('td', { class: 'l' }, meBwMarks(bw).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['带宽倍率', 'link.GBps', 'TPOT', '吞吐', 'All-to-All', 'All-to-All 份额', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function meImbClass(imb, homeSkew) {
  const bits = [];
  if (imb.feasible === false || imb.oom || imb.fits_hbm === false) bits.push('oom');
  if (homeSkew != null && imb.skew === homeSkew) bits.push('base');
  return bits.join(' ') || null;
}
function meImbMarks(imb, homeSkew) {
  const marks = mePointMarks(imb);
  if (imb.skew != null) marks.push('skew ' + num(imb.skew));
  if (imb.source) marks.push(String(imb.source));
  if (homeSkew != null && imb.skew === homeSkew) marks.push('场景基线');
  return marks;
}
function meImbTable(rows, homeSkew) {
  const body = meList(rows).map((imb) => h('tr', { class: meImbClass(imb, homeSkew) },
    h('td', { class: 'l' }, num(imb.skew)),
    h('td', {}, num(imb.local_tokens_per_expert)),
    h('td', {}, num(imb.tpot_ms) + ' ms'),
    h('td', {}, num(imb.decode_tok_s) + ' tok/s'),
    h('td', {}, num(imb.a2a_ms) + ' ms'),
    h('td', {}, mePct(imb.a2a_share_pct)),
    h('td', { class: 'l' }, meImbMarks(imb, homeSkew).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['moe_skew', '本地每专家', 'TPOT', '吞吐', 'All-to-All', 'All-to-All 份额', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function meHbmClass(hb, minEp) {
  const bits = [];
  if (hb.feasible === false || hb.oom || hb.fits_hbm === false) bits.push('oom');
  if (hb.fits_hbm) bits.push('fit');
  if (minEp != null && hb.ep === minEp) bits.push('base');
  return bits.join(' ') || null;
}
function meHbmMarks(hb, minEp) {
  const marks = mePointMarks(hb);
  if (minEp != null && hb.ep === minEp) marks.push('最小可放下 EP');
  return marks;
}
function meHbmTable(rows, minEp) {
  const body = meList(rows).map((hb) => h('tr', { class: meHbmClass(hb, minEp) },
    h('td', { class: 'l' }, 'EP' + meIntText(hb.ep)),
    h('td', {}, num(hb.expert_weight_gib) + ' GiB'),
    h('td', {}, num(hb.weight_gib) + ' GiB'),
    h('td', {}, mePct(hb.hbm_util_pct) + (hb.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', {}, num(hb.decode_tok_s) + ' tok/s'),
    h('td', { class: 'l' }, meHbmMarks(hb, minEp).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['EP (TP=1)', '专家权重 / 卡', '权重 / 卡', 'HBM 利用率', '吞吐', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function meRecs(rows) {
  const list = meList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.wall ? (' · ' + meWall(rec.wall)) : '')
      + (rec.tp == null ? '' : (' · TP' + meIntText(rec.tp)))
      + (rec.ep == null ? '' : (' · EP' + meIntText(rec.ep)))
      + (rec.speedup == null ? '' : (' · ' + num(rec.speedup) + 'x')))));
}
async function runInsightMoe() {
  const v0 = S.ver;
  const chipsEl = $('ins-moe-chips');
  const maxEl = $('ins-moe-max');
  const gridEl = $('ins-moe-grid');
  const batchesEl = $('ins-moe-batches');
  const bwEl = $('ins-moe-bw');
  const skewsEl = $('ins-moe-skews');
  const nChips = meReadOptInt(chipsEl, 1, ME_CHIP_MAX);
  const maxChips = meReadOptInt(maxEl, 1, ME_CHIP_MAX);
  const grid = meReadGrid(gridEl);
  const batches = meReadInts(batchesEl, 1, ME_SERVING_MAX, 64);
  const scales = meReadFloats(bwEl, 0, ME_BW_MAX, 64);
  const skews = meReadFloats(skewsEl, 1, ME_SKEW_MAX, 64);
  if (nChips === undefined || maxChips === undefined || grid === undefined
      || batches === undefined || scales === undefined || skews === undefined) {
    $('ins-moe-status').textContent = '错误：芯片预算、(tp, ep) 网格和扫描列表须合法';
    $('ins-moe-status').dataset.done = '1';
    return;
  }
  $('ins-moe-status').textContent = '计算中（MoE 专家并行与 All-to-All 通信选型）…';
  delete $('ins-moe-status').dataset.done;
  try {
    const r = await track(req('insight_moe', '/api/insight_moe', body({
      n_chips: nChips, max_chips: maxChips, tp_ep_grid: grid,
      batches: batches, bw_scales: scales, skews: skews,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const lay = r.layout || {};
    const xo = r.ep_vs_tp_crossover || sum.ep_vs_tp_crossover || {};
    const recs = r.recommendations || sum.recommendations || [];
    const optThr = r.optimal_tp_ep_throughput || {};
    const optTtft = r.optimal_tp_ep_ttft || {};
    const bestThr = r.best_throughput || {};
    const bestTtft = r.best_ttft || {};
    const bestTpot = r.best_tpot || {};
    const pure = r.pure_tp || {};
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.moe ? ' · MoE' : ' · 稠密'),
      (r.chip || '—') + ' · ' + meIntText(r.n_chips) + ' 芯片 · 上限 ' + meIntText(r.max_chips)
        + ' · 映射 ' + (r.mapping || '—'),
      '专家 ' + meIntText(r.n_experts) + ' · top_k ' + meIntText(r.top_k)
        + ' · 层数 ' + meIntText(r.n_layers),
      '布局 TP' + meIntText(lay.tp) + ' PP' + meIntText(lay.pp) + ' EP' + meIntText(lay.ep)
        + ' DP' + meIntText(lay.dp) + (lay.etp == null ? '' : (' ETP' + meIntText(lay.etp))),
      'batch ' + meIntText(r.batch) + ' · ctx ' + meIntText(r.ctx)
        + ' · prompt ' + meIntText(r.prompt)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + meIntText(r.prompt_len)))
        + ' · 输出 ' + meIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.gen_len == null ? '' : (' · gen_len ' + meIntText(r.gen_len))),
      'link ' + num(r.link_GBps) + ' GB/s'
        + (r.link_field ? (' · ' + String(r.link_field)) : ''),
      '(tp, ep) 网格 ' + meList(r.tp_ep_grid).map((pair) => mePair(pair.tp, pair.ep)).join(', '),
      'batch 网格 ' + meJoin(r.batches)
        + ' · 带宽倍率 ' + meJoin(r.bw_scales)
        + ' · moe_skew ' + meJoin(r.skews),
      '基线 ' + mePair(base.tp, base.ep)
        + (base.feasible ? ' · 可行' : ' · 不可行')
        + (base.oom ? ' · OOM' : '')
        + (base.fits_hbm ? ' · fits_hbm' : ' · HBM 放不下')
        + (base.decode_bound_kind ? (' · ' + meKind(base.decode_bound_kind)) : ''),
      '首先碰到 ' + meWall(sum.first_wall)
        + (sum.best_throughput && sum.best_throughput.tp != null
          ? (' · 摘要 decode ' + mePair(sum.best_throughput.tp, sum.best_throughput.ep)) : '')
        + (sum.best_ttft && sum.best_ttft.tp != null
          ? (' · 摘要 TTFT ' + mePair(sum.best_ttft.tp, sum.best_ttft.ep)) : ''),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after layout / serving.batch / link.GBps / serving.moe_skew replacement',
      '评估 ' + meIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-moe-summary').textContent = bits.join(' · ');
    put($('ins-moe-recs'), meRecs(recs));
    const thrTp = optThr.tp != null ? optThr.tp : (bestThr.tp != null ? bestThr.tp : null);
    const thrEp = optThr.ep != null ? optThr.ep : (bestThr.ep != null ? bestThr.ep : null);
    const ttftTp = optTtft.tp != null ? optTtft.tp : (bestTtft.tp != null ? bestTtft.tp : null);
    const ttftEp = optTtft.ep != null ? optTtft.ep : (bestTtft.ep != null ? bestTtft.ep : null);
    const speed = xo.speedup_vs_pure_tp;
    const minEp = r.min_hbm_fitting_ep != null ? r.min_hbm_fitting_ep : sum.min_hbm_fitting_ep;
    put($('ins-moe-kpis'),
      kpi('Decode 最优 (tp, ep)',
        mePair(thrTp, thrEp),
        (bestThr.decode_tok_s == null ? '' : (num(bestThr.decode_tok_s) + ' tok/s'))
          + (bestThr.tpot_ms == null ? '' : (' · TPOT ' + num(bestThr.tpot_ms) + ' ms'))
          + (bestThr.decode_bound_kind ? (' · ' + meKind(bestThr.decode_bound_kind)) : '')
          + (bestTpot.tp == null ? '' : (' · TPOT 最优 ' + mePair(bestTpot.tp, bestTpot.ep))),
        thrTp == null ? 'warn' : 'good'),
      kpi('TTFT 最优 (tp, ep)',
        mePair(ttftTp, ttftEp),
        (bestTtft.ttft_ms == null ? '' : ('TTFT ' + num(bestTtft.ttft_ms) + ' ms'))
          + (bestTtft.decode_tok_s == null ? '' : (' · ' + num(bestTtft.decode_tok_s) + ' tok/s'))
          + (bestTtft.prefill_bound_kind ? (' · P ' + meKind(bestTtft.prefill_bound_kind)) : ''),
        ttftTp == null ? 'warn' : ''),
      kpi('相对纯 TP 加速',
        speed == null ? '—' : (num(speed) + 'x'),
        (pure.ep == null ? '无纯 TP 对照' : ('纯 TP ' + mePair(pure.tp, pure.ep)))
          + (xo.pure_tp_tok_s == null ? '' : (' · ' + num(xo.pure_tp_tok_s) + ' tok/s'))
          + (xo.best_ep_tok_s == null ? '' : (' · 最优 EP ' + num(xo.best_ep_tok_s) + ' tok/s'))
          + (xo.tp == null ? '' : (' · 交叉 ' + mePair(xo.tp, xo.ep)))
          + (xo.pure_tp_tpot_ms == null ? '' : (' · 纯 TP TPOT ' + num(xo.pure_tp_tpot_ms) + ' ms'))
          + (xo.best_ep_tpot_ms == null ? '' : (' · 最优 EP TPOT ' + num(xo.best_ep_tpot_ms) + ' ms')),
        speed != null && speed > 1 ? 'good' : ''),
      kpi('最小可放下 EP',
        minEp == null ? '上限内放不下' : ('EP' + meIntText(minEp)),
        (base.fits_hbm ? '基线 fits_hbm' : '基线 OOM')
          + (base.hbm_util_pct == null ? '' : (' · HBM ' + mePct(base.hbm_util_pct)))
          + (base.expert_weight_gib == null ? '' : (' · 专家权重 ' + num(base.expert_weight_gib) + ' GiB/卡'))
          + (base.hbm_need_gib == null ? '' : (' · 需求 ' + num(base.hbm_need_gib) + ' GiB'))
          + (base.hbm_cap_gib == null ? '' : (' / ' + num(base.hbm_cap_gib) + ' GiB')),
        minEp == null || base.fits_hbm === false ? 'warn' : 'good'));
    put($('ins-moe-chart'), meSweepChart(r.ep_tp_sweep, lay.tp, lay.ep, thrTp, thrEp));
    put($('ins-moe-tbl'), meSweepTable(r.ep_tp_sweep, lay.tp, lay.ep, thrTp, thrEp, ttftTp, ttftEp));
    put($('ins-moe-batch-chart'), meBatchChart(r.batch_sweep, r.batch));
    put($('ins-moe-batch-tbl'), meBatchTable(r.batch_sweep, r.batch));
    put($('ins-moe-bw-tbl'), meBwTable(r.bw_sensitivity));
    const homeSkew = base.moe_skew;
    put($('ins-moe-imb-tbl'), meImbTable(r.imbalance_sensitivity, homeSkew));
    put($('ins-moe-hbm-tbl'), meHbmTable(r.ep_hbm_sweep, minEp));
    $('ins-moe-status').textContent = '完成 · ' + (r.model_id || '—')
      + (thrTp == null ? '' : (' · decode ' + mePair(thrTp, thrEp)))
      + (ttftTp == null ? '' : (' · TTFT ' + mePair(ttftTp, ttftEp)))
      + (speed == null ? '' : (' · ' + num(speed) + 'x vs 纯 TP'))
      + (minEp == null ? '' : (' · 最小 EP ' + meIntText(minEp)))
      + staleTag(v0);
    $('ins-moe-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-moe-status').textContent = '错误：' + meErrText(raw);
    $('ins-moe-status').dataset.done = '1';
  }
}

/* 0.572: Multimodal vision / audio tower and Omni pipeline (/api/insight_omni, core/omni_insight.py).
   Text goes through h() / textContent. The insight_omni channel aborts the previous run. */
const OM_SERVING_MAX = 16777216;
const OM_SLA_MAX = 1e9;
const OM_IMAGE_MAX = 64;
const OM_SIDE_MAX = 16384;
const OM_AUDIO_MAX = 36000;
const OM_DEFAULT_MODEL = 'qwen3-vl-8b';
const OM_IMAGE_DEFAULT = [0, 1, 2, 4, 8, 16, 32];
const OM_RES_DEFAULT = [448, 768, 1024, 1280];
const OM_AUDIO_DEFAULT = [0, 1, 5, 10, 30];
function omIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function omList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function omJoin(xs) {
  const list = omList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function omPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function omWall(wall) {
  const key = String(wall || '');
  if (key === 'vision_encoder') return '视觉编码器';
  if (key === 'audio_encoder') return '音频编码器';
  if (key === 'visual_token_prefill') return '视觉 token LLM prefill';
  if (key === 'hbm_capacity') return 'HBM 容量';
  if (key === 'llm_prefill') return '文本 LLM prefill';
  if (key === 'none') return '尚未碰到墙';
  return key || '—';
}
function omKind(kind) {
  const key = String(kind || '');
  if (key === 'vision_tower') return '视觉塔';
  if (key === 'visual_token_prefill') return '视觉 token LLM prefill';
  return key || '—';
}
function omSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function omCross(x, y, color) {
  const d = 4.5;
  return omSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function omHasVision(m) {
  if (!m || !m.vision) return false;
  return m.domain !== 'asr';
}
function omHasAudio(m) {
  if (!m) return false;
  const d = String(m.domain || '');
  return d === 'omni' || d === 'asr';
}
function omIsMultimodal(m) {
  return omHasVision(m) || omHasAudio(m);
}
function omErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('vision or audio tower') >= 0 || s.indexOf('multimodal') >= 0) {
    return '多模态洞察需要带视觉塔或音频编码器的 VLM / Omni 模型。请切换到 qwen3-vl-8b 等目录多模态模型，不要使用纯文本模型。';
  }
  if (s.indexOf('autoregressive') >= 0) {
    return '多模态洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型。';
  }
  if (s.indexOf('audio encoder') >= 0 || s.indexOf('audio_seconds') >= 0 || s.indexOf('audio_s') >= 0) {
    return '音频秒扫描需要带音频编码器的 Omni / ASR 模型。视觉-only 模型请留空音频秒，或切换到 Omni 模型。';
  }
  if (s.indexOf('vision tower') >= 0 || s.indexOf('image_counts') >= 0 || s.indexOf('resolutions') >= 0
      || s.indexOf('serving.images') >= 0 || s.indexOf('serving.videos') >= 0) {
    return '图像数 / 分辨率扫描需要视觉塔。请切换到 VLM / Omni 模型。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请减少图像数 / 分辨率，降低 batch，或换更大显存。';
  }
  if (s.indexOf('image_counts') >= 0 || s.indexOf('n_images') >= 0 || s.indexOf('images') >= 0) {
    return '图像数须为 0 到 64 的整数。';
  }
  if (s.indexOf('resolutions') >= 0 || s.indexOf('image_w') >= 0 || s.indexOf('image_h') >= 0) {
    return '分辨率须为正整数边长或宽x高。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return '输出长度须为正整数。';
  }
  if (s.indexOf('max_tpot_ms') >= 0 || s.indexOf('max_ttft_ms') >= 0) {
    return 'TPOT / TTFT SLA 须为正有限数。';
  }
  if (s.indexOf('compare_models') >= 0 || s.indexOf('compare') >= 0) {
    return '对比模型须为 1 到 16 个已知多模态模型 id。';
  }
  return s;
}
function omReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function omReadFloats(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function omReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function omReadModels(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 16) return undefined;
  for (const part of parts) {
    if (!part) return undefined;
  }
  return parts;
}
function omReadRes(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const bits = part.split(/[xX×:]/).map((s) => s.trim()).filter(Boolean);
    if (bits.length === 1) {
      const n = Number(bits[0]);
      if (!Number.isInteger(n) || n < 1 || n > OM_SIDE_MAX) return undefined;
      out.push(n);
    } else if (bits.length === 2) {
      const w = Number(bits[0]);
      const hgt = Number(bits[1]);
      if (!Number.isInteger(w) || !Number.isInteger(hgt) || w < 1 || hgt < 1
          || w > OM_SIDE_MAX || hgt > OM_SIDE_MAX) return undefined;
      out.push([w, hgt]);
    } else {
      return undefined;
    }
  }
  return out;
}
function omResText(item) {
  if (item == null) return '—';
  if (typeof item === 'number') return omIntText(item);
  if (Array.isArray(item) && item.length === 2) return omIntText(item[0]) + 'x' + omIntText(item[1]);
  if (item.w != null && item.h != null) return omIntText(item.w) + 'x' + omIntText(item.h);
  return String(item);
}
function omNoticeText(m) {
  if (omIsMultimodal(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  return name + ' 是纯文本或非多模态模型。多模态洞察需要视觉塔或音频编码器。可一键切换到默认 VLM '
    + OM_DEFAULT_MODEL + '，或手动选择 Omni 模型后再运行。';
}
function syncOmniInputs() {
  const notice = $('ins-omni-notice');
  const sw = $('ins-omni-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = omNoticeText(m);
  if (sw) sw.hidden = omIsMultimodal(m);
  const imgEl = $('ins-omni-images');
  if (imgEl && !imgEl.dataset.touched) {
    const vals = OM_IMAGE_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.images) && S.sc.serving.images >= 0
        && S.sc.serving.images <= OM_IMAGE_MAX && vals.indexOf(S.sc.serving.images) < 0) {
      vals.push(S.sc.serving.images);
    }
    vals.sort((a, b) => a - b);
    imgEl.value = vals.join(', ');
  }
  const resEl = $('ins-omni-res');
  if (resEl && !resEl.dataset.touched) {
    resEl.value = OM_RES_DEFAULT.join(', ');
  }
  const audEl = $('ins-omni-audio');
  if (audEl && !audEl.dataset.touched) {
    const vals = OM_AUDIO_DEFAULT.slice();
    if (S.sc && S.sc.serving && isFinite(S.sc.serving.audio_s) && S.sc.serving.audio_s >= 0
        && S.sc.serving.audio_s <= OM_AUDIO_MAX && vals.indexOf(S.sc.serving.audio_s) < 0) {
      vals.push(S.sc.serving.audio_s);
    }
    vals.sort((a, b) => a - b);
    audEl.value = vals.join(', ');
  }
}
function omSwitchDefault() {
  if (!S.byId || !S.byId[OM_DEFAULT_MODEL]) {
    $('ins-omni-status').textContent = '错误：目录中没有默认 VLM ' + OM_DEFAULT_MODEL;
    $('ins-omni-status').dataset.done = '1';
    return;
  }
  setModel(OM_DEFAULT_MODEL);
  if (S.sc && S.sc.serving && (!S.sc.serving.images || S.sc.serving.images < 1)) {
    S.sc.serving.images = 1;
    if ($('s-images') && $('s-images')._sync) $('s-images')._sync();
  }
  syncOmniInputs();
  $('ins-omni-status').textContent = '已切换到 ' + OM_DEFAULT_MODEL + '，可运行多模态 / Omni 流水线';
  $('ins-omni-status').dataset.done = '1';
}
function omPointMarks(pt) {
  const marks = [];
  if (!pt) return marks;
  if (pt.images != null) marks.push('图像 ' + omIntText(pt.images));
  if (pt.image_w != null && pt.image_h != null) {
    marks.push(omIntText(pt.image_w) + 'x' + omIntText(pt.image_h));
  }
  if (pt.videos != null) marks.push('视频 ' + omIntText(pt.videos));
  if (pt.video_frames != null) marks.push('帧 ' + omIntText(pt.video_frames));
  if (pt.audio_s != null) marks.push('音频 ' + num(pt.audio_s) + ' s');
  if (pt.batch != null) marks.push('batch ' + omIntText(pt.batch));
  if (pt.prompt_len != null) marks.push('prompt ' + omIntText(pt.prompt_len));
  if (pt.text_prompt != null) marks.push('文本 prompt ' + omIntText(pt.text_prompt));
  if (pt.expanded_prompt != null) marks.push('展开 prompt ' + omIntText(pt.expanded_prompt));
  if (pt.out_len != null) marks.push('输出 ' + omIntText(pt.out_len));
  if (pt.gen_len != null) marks.push('gen_len ' + omIntText(pt.gen_len));
  if (pt.feasible) marks.push('可行');
  else marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (pt.sla_ok) marks.push('SLA 通过');
  else if (pt.sla_ok === false) marks.push('SLA 未过');
  if (pt.ttft_ms != null) marks.push('TTFT ' + num(pt.ttft_ms) + ' ms');
  if (pt.tpot_ms != null) marks.push('TPOT ' + num(pt.tpot_ms) + ' ms');
  if (pt.prefill_tok_s != null) marks.push('prefill ' + num(pt.prefill_tok_s) + ' tok/s');
  if (pt.decode_tok_s != null) marks.push(num(pt.decode_tok_s) + ' tok/s');
  if (pt.vision_tower_ms != null) marks.push('视觉塔 ' + num(pt.vision_tower_ms) + ' ms');
  if (pt.audio_encoder_ms != null) marks.push('音频编码器 ' + num(pt.audio_encoder_ms) + ' ms');
  if (pt.tower_ms != null) marks.push('塔合计 ' + num(pt.tower_ms) + ' ms');
  if (pt.llm_prefill_ms != null) marks.push('LLM prefill ' + num(pt.llm_prefill_ms) + ' ms');
  if (pt.vision_share_pct != null) marks.push('视觉份额 ' + omPct(pt.vision_share_pct));
  if (pt.audio_share_pct != null) marks.push('音频份额 ' + omPct(pt.audio_share_pct));
  if (pt.tower_share_pct != null) marks.push('塔份额 ' + omPct(pt.tower_share_pct));
  if (pt.llm_prefill_share_pct != null) marks.push('LLM 份额 ' + omPct(pt.llm_prefill_share_pct));
  if (pt.image_tokens != null) marks.push('视觉 token ' + omIntText(pt.image_tokens));
  if (pt.audio_tokens != null) marks.push('音频 token ' + omIntText(pt.audio_tokens));
  if (pt.tokens_per_image != null) marks.push('每图 token ' + omIntText(pt.tokens_per_image));
  if (pt.visual_tokens != null) marks.push('visual_tokens ' + omIntText(pt.visual_tokens));
  if (pt.kv_gib != null) marks.push('KV ' + num(pt.kv_gib) + ' GiB');
  if (pt.kv_bytes != null) marks.push('KV ' + num(pt.kv_bytes) + ' B');
  if (pt.hbm_need_gib != null) marks.push('HBM 需求 ' + num(pt.hbm_need_gib) + ' GiB');
  if (pt.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(pt.hbm_cap_gib) + ' GiB');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + omPct(pt.hbm_util_pct));
  if (pt.rtf != null) marks.push('RTF ' + num(pt.rtf));
  if (pt.rtf_ttft != null) marks.push('TTFT/音频 ' + num(pt.rtf_ttft));
  if (pt.asr_encoder_s != null) marks.push('ASR 编码器 ' + num(pt.asr_encoder_s) + ' s');
  if (pt.asr_first_token_s != null) marks.push('ASR 首 token ' + num(pt.asr_first_token_s) + ' s');
  if (pt.prefill_bound) marks.push('P ' + String(pt.prefill_bound));
  if (pt.decode_bound) marks.push('D ' + String(pt.decode_bound));
  if (pt.error) marks.push(String(pt.error));
  const warns = omList(pt.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function omSweepClass(row, homeKey, homeVal) {
  const bits = [];
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (row.sla_ok === false) bits.push('sla');
  if (homeKey && homeVal != null && row[homeKey] === homeVal) bits.push('base');
  return bits.join(' ') || null;
}
function omSweepMarks(row, homeKey, homeVal) {
  const marks = omPointMarks(row);
  if (homeKey && homeVal != null && row[homeKey] === homeVal) marks.push('场景基线');
  return marks;
}
function omVisionTable(rows, homeImages) {
  const list = omList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['图像数', '视觉 token', '视觉塔', '塔份额', 'LLM prefill', '总 TTFT', 'TPOT', 'KV GiB', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 9 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 10 }, '该模型没有视觉塔，无图像数扫描')))];
  }
  const body = list.map((row) => h('tr', { class: omSweepClass(row, 'images', homeImages) },
    h('td', { class: 'l' }, omIntText(row.images)),
    h('td', {}, omIntText(row.visual_tokens != null ? row.visual_tokens : row.image_tokens)),
    h('td', {}, num(row.vision_tower_ms) + ' ms'),
    h('td', {}, omPct(row.vision_share_pct != null ? row.vision_share_pct : row.tower_share_pct)),
    h('td', {}, num(row.llm_prefill_ms) + ' ms'),
    h('td', {}, num(row.ttft_ms) + ' ms'),
    h('td', {}, num(row.tpot_ms) + ' ms'),
    h('td', {}, num(row.kv_gib)),
    h('td', {}, omPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', { class: 'l' }, omSweepMarks(row, 'images', homeImages)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['图像数', '视觉 token', '视觉塔', '塔份额', 'LLM prefill', '总 TTFT', 'TPOT', 'KV GiB', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 9 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function omVisionChart(rows, homeImages, crossN, fitN) {
  const pts = omList(rows).filter((row) => row && isFinite(row.images));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const vals = pts.map((row) => row.ttft_ms).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, vals.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = omSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(omSvg('title', {}, '图像数扫描：总 TTFT、视觉塔份额与 HBM 边界'));
  svg.append(omSvg('text', { x: P.l, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(omSvg('text', { x: P.l + 96, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM'));
  svg.append(omSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(omSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(omSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isBase = homeImages != null && row.images === homeImages;
    const j = isFinite(row.ttft_ms) ? row.ttft_ms : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.fits_hbm === false) ? '#7f1d1d'
      : (isBase ? '#3d9cf0' : '#67e8f9');
    const rect = omSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = '图像 ' + omIntText(row.images)
      + ' · 视觉 token ' + omIntText(row.visual_tokens != null ? row.visual_tokens : row.image_tokens)
      + ' · 视觉塔 ' + num(row.vision_tower_ms) + ' ms'
      + ' · 份额 ' + omPct(row.vision_share_pct)
      + ' · LLM prefill ' + num(row.llm_prefill_ms) + ' ms'
      + ' · TTFT ' + num(row.ttft_ms) + ' ms'
      + ' · TPOT ' + num(row.tpot_ms) + ' ms'
      + ' · KV ' + num(row.kv_gib) + ' GiB'
      + ' · HBM ' + omPct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')
      + (isBase ? ' · 场景基线' : '');
    rect.append(omSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.fits_hbm === false) {
      svg.append(omCross(x + bw / 2, H - P.b - 8, '#f87171'));
    }
    svg.append(omSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, omIntText(row.images)));
  });
  svg.append(omSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '图像数（柱高为总 TTFT ms'
    + (crossN == null ? '' : (' · 交叉 ' + omIntText(crossN)))
    + (fitN == null ? '' : (' · HBM 上限 ' + omIntText(fitN)))
    + '）'));
  return svg;
}
function omResTable(rows, homeW, homeH) {
  const list = omList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['分辨率', '视觉 token', '视觉塔', '塔份额', '总 TTFT', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '该模型没有视觉塔，无分辨率扫描')))];
  }
  const body = list.map((row) => {
    const isBase = homeW != null && homeH != null && row.image_w === homeW && row.image_h === homeH;
    const cls = [];
    if (row.feasible === false || row.oom || row.fits_hbm === false) cls.push('oom');
    if (row.sla_ok === false) cls.push('sla');
    if (isBase) cls.push('base');
    const marks = omPointMarks(row);
    if (isBase) marks.push('场景基线');
    return h('tr', { class: cls.join(' ') || null },
      h('td', { class: 'l' }, omIntText(row.image_w) + 'x' + omIntText(row.image_h)),
      h('td', {}, omIntText(row.visual_tokens != null ? row.visual_tokens : row.image_tokens)),
      h('td', {}, num(row.vision_tower_ms) + ' ms'),
      h('td', {}, omPct(row.vision_share_pct != null ? row.vision_share_pct : row.tower_share_pct)),
      h('td', {}, num(row.ttft_ms) + ' ms'),
      h('td', {}, omPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
      h('td', { class: 'l' }, marks.map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['分辨率', '视觉 token', '视觉塔', '塔份额', '总 TTFT', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function omAudioTable(rows, homeAudio) {
  if (rows == null) {
    return [h('thead', {}, h('tr', {},
      ['音频秒', '音频 token', '音频编码器', '塔份额', 'LLM prefill', '总 TTFT', 'RTF', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 9 }, '该模型没有音频编码器，audio_sweep 为空')))];
  }
  const list = omList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['音频秒', '音频 token', '音频编码器', '塔份额', 'LLM prefill', '总 TTFT', 'RTF', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 9 }, '无音频扫描数据')))];
  }
  const body = list.map((aud) => h('tr', { class: omSweepClass(aud, 'audio_s', homeAudio) },
    h('td', { class: 'l' }, num(aud.audio_s) + ' s'),
    h('td', {}, omIntText(aud.audio_tokens)),
    h('td', {}, num(aud.audio_encoder_ms) + ' ms'),
    h('td', {}, omPct(aud.audio_share_pct != null ? aud.audio_share_pct : aud.tower_share_pct)),
    h('td', {}, num(aud.llm_prefill_ms) + ' ms'),
    h('td', {}, num(aud.ttft_ms) + ' ms'),
    h('td', {}, aud.rtf == null ? '—' : num(aud.rtf)),
    h('td', {}, omPct(aud.hbm_util_pct) + (aud.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', { class: 'l' }, omSweepMarks(aud, 'audio_s', homeAudio)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['音频秒', '音频 token', '音频编码器', '塔份额', 'LLM prefill', '总 TTFT', 'RTF', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function omCmpClass(cmp, homeModel) {
  const bits = [];
  if (cmp.fits_hbm === false) bits.push('oom');
  if (homeModel && cmp.model_id === homeModel) bits.push('home');
  return bits.join(' ') || null;
}
function omCmpMarks(cmp) {
  const marks = [];
  if (cmp.has_vision) marks.push('视觉塔');
  if (cmp.has_audio) marks.push('音频编码器');
  if (cmp.vision_label) marks.push(String(cmp.vision_label));
  if (cmp.audio_kind) marks.push(String(cmp.audio_kind));
  if (cmp.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  const pt = cmp.point || {};
  if (pt.feasible) marks.push('可行');
  else if (pt.feasible === false) marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + omPct(pt.hbm_util_pct));
  return marks;
}
function omCmpTable(rows, homeModel) {
  const list = omList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['模型', '视觉塔', '音频编码器', '塔份额', 'LLM prefill', 'TTFT', 'TPOT', '视觉/音频 token', 'KV GiB', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 10 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 11 }, '未启用 VLM / Omni 对比')))];
  }
  const body = list.map((cmp) => h('tr', { class: omCmpClass(cmp, homeModel) },
    h('td', { class: 'l' }, cmp.model_id || '—'),
    h('td', {}, num(cmp.vision_tower_ms) + ' ms'),
    h('td', {}, num(cmp.audio_encoder_ms) + ' ms'),
    h('td', {}, omPct(cmp.tower_share_pct)),
    h('td', {}, num(cmp.llm_prefill_ms) + ' ms'),
    h('td', {}, num(cmp.ttft_ms) + ' ms'),
    h('td', {}, num(cmp.tpot_ms) + ' ms'),
    h('td', {}, omIntText(cmp.image_tokens) + ' / ' + omIntText(cmp.audio_tokens)),
    h('td', {}, num(cmp.kv_gib)),
    h('td', {}, cmp.fits_hbm ? 'fits_hbm' : 'OOM'),
    h('td', { class: 'l' }, omCmpMarks(cmp).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['模型', '视觉塔', '音频编码器', '塔份额', 'LLM prefill', 'TTFT', 'TPOT', '视觉/音频 token', 'KV GiB', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 10 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function omRecs(rows) {
  const list = omList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.wall ? (' · ' + omWall(rec.wall)) : '')
      + (rec.images == null ? '' : (' · ' + omIntText(rec.images) + ' 张')))));
}
async function runInsightOmni() {
  const v0 = S.ver;
  const imagesEl = $('ins-omni-images');
  const resEl = $('ins-omni-res');
  const audioEl = $('ins-omni-audio');
  const tpotEl = $('ins-omni-tpot');
  const ttftEl = $('ins-omni-ttft');
  const cmpEl = $('ins-omni-compare');
  const modelsEl = $('ins-omni-models');
  const m = model();
  syncOmniInputs();
  if (!omIsMultimodal(m)) {
    $('ins-omni-status').textContent = '错误：' + omNoticeText(m);
    $('ins-omni-status').dataset.done = '1';
    return;
  }
  const counts = omHasVision(m) ? omReadInts(imagesEl, 0, OM_IMAGE_MAX, 64) : null;
  const ress = omHasVision(m) ? omReadRes(resEl) : null;
  const audios = omHasAudio(m) ? omReadFloats(audioEl, 0, OM_AUDIO_MAX, 64) : null;
  const tpot = omReadOptFloat(tpotEl, 0, OM_SLA_MAX);
  const ttft = omReadOptFloat(ttftEl, 0, OM_SLA_MAX);
  const mode = cmpEl ? String(cmpEl.value || '') : '';
  let compare = null;
  let models = null;
  if (mode === 'default') compare = true;
  if (mode === 'custom') {
    models = omReadModels(modelsEl);
    if (models === undefined || models === null) {
      $('ins-omni-status').textContent = '错误：自定义对比须填写 1 到 16 个模型 id';
      $('ins-omni-status').dataset.done = '1';
      return;
    }
  }
  if (counts === undefined || ress === undefined || audios === undefined
      || tpot === undefined || ttft === undefined) {
    $('ins-omni-status').textContent = '错误：图像数、分辨率、音频秒和 SLA 须合法';
    $('ins-omni-status').dataset.done = '1';
    return;
  }
  $('ins-omni-status').textContent = '计算中（多模态视觉/音频塔与 Omni 流水线）…';
  delete $('ins-omni-status').dataset.done;
  try {
    const r = await track(req('insight_omni', '/api/insight_omni', body({
      image_counts: counts, resolutions: ress, audio_seconds: audios,
      max_tpot_ms: tpot, max_ttft_ms: ttft,
      compare_models: models, compare: compare,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const tower = r.tower || {};
    const lay = r.layout || {};
    const xo = r.crossovers || {};
    const recs = r.recommendations || sum.recommendations || [];
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—')
        + (r.multimodal ? ' · 多模态' : '')
        + (r.has_vision ? ' · 视觉塔' : '')
        + (r.has_audio ? ' · 音频编码器' : ''),
      (r.chip || '—') + ' · ' + omIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + omIntText(lay.tp) + ' PP' + omIntText(lay.pp) + ' EP' + omIntText(lay.ep)
        + ' DP' + omIntText(lay.dp),
      'batch ' + omIntText(r.batch) + ' · ctx ' + omIntText(r.ctx)
        + ' · prompt ' + omIntText(r.prompt)
        + (r.prompt_len == null ? '' : (' · prompt_len ' + omIntText(r.prompt_len)))
        + ' · 输出 ' + omIntText(r.output_len != null ? r.output_len : r.out_len)
        + (r.gen_len == null ? '' : (' · gen_len ' + omIntText(r.gen_len))),
      '图像 ' + omIntText(r.images) + ' · ' + omIntText(r.image_w) + 'x' + omIntText(r.image_h)
        + ' · 视频 ' + omIntText(r.videos) + ' × ' + omIntText(r.video_frames)
        + ' · 音频 ' + num(r.audio_s) + ' s',
      (r.max_tpot_ms == null ? 'TPOT SLA 不限' : ('TPOT SLA ' + num(r.max_tpot_ms) + ' ms'))
        + ' · ' + (r.max_ttft_ms == null ? 'TTFT SLA 不限' : ('TTFT SLA ' + num(r.max_ttft_ms) + ' ms')),
      '图像网格 ' + omJoin(r.image_counts)
        + ' · 分辨率 ' + omList(r.resolutions).map((item) => omResText(item)).join(', ')
        + ' · 音频网格 ' + omJoin(r.audio_seconds),
      r.compare_models == null ? '未对比模型' : ('对比 ' + omJoin(r.compare_models)),
      tower.has_vision
        ? ('视觉塔 ' + (tower.vision_label || tower.vision_family || '—')
          + ' · depth ' + omIntText(tower.vision_depth)
          + ' · hidden ' + omIntText(tower.vision_hidden)
          + (tower.vision_params == null ? '' : (' · params ' + omIntText(tower.vision_params)))
          + (tower.vision_params_B == null ? '' : (' · ' + num(tower.vision_params_B) + ' B'))
          + (tower.vision_w_Bpp == null ? '' : (' · w_Bpp ' + num(tower.vision_w_Bpp)))
          + (tower.vision_dtype ? (' · ' + String(tower.vision_dtype)) : ''))
        : '无视觉塔',
      tower.has_audio
        ? ('音频编码器 ' + (tower.audio_kind || '—')
          + (tower.audio_params == null ? '' : (' · params ' + omIntText(tower.audio_params)))
          + (tower.audio_params_M == null ? '' : (' · ' + num(tower.audio_params_M) + ' M'))
          + (tower.audio_dtype ? (' · ' + String(tower.audio_dtype)) : '')
          + (tower.audio_rate == null ? '' : (' · ' + omIntText(tower.audio_rate) + ' Hz')))
        : '无音频编码器',
      '基线 TTFT ' + num(base.ttft_ms) + ' ms · TPOT ' + num(base.tpot_ms) + ' ms'
        + (base.feasible ? ' · 可行' : ' · 不可行')
        + (base.oom ? ' · OOM' : '')
        + (base.fits_hbm ? ' · fits_hbm' : ' · HBM 放不下'),
      '首先碰到 ' + omWall(sum.first_wall),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after serving.images / image_w / image_h / audio_s replacement',
      '评估 ' + omIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-omni-summary').textContent = bits.join(' · ');
    put($('ins-omni-recs'), omRecs(recs));
    const towerX = r.vision_tower_crossover_images != null ? r.vision_tower_crossover_images
      : (sum.vision_tower_crossover_images != null ? sum.vision_tower_crossover_images
        : xo.vision_tower_crossover_images);
    const visX = r.visual_token_crossover_images != null ? r.visual_token_crossover_images
      : (sum.visual_token_crossover_images != null ? sum.visual_token_crossover_images
        : xo.visual_token_crossover_images);
    const crossN = r.vision_vs_llm_crossover_images != null ? r.vision_vs_llm_crossover_images
      : (sum.vision_vs_llm_crossover_images != null ? sum.vision_vs_llm_crossover_images
        : xo.vision_vs_llm_crossover_images);
    const crossKind = sum.vision_vs_llm_crossover_kind != null ? sum.vision_vs_llm_crossover_kind
      : xo.vision_vs_llm_crossover_kind;
    const fitN = r.max_fit_images != null ? r.max_fit_images
      : (sum.max_fit_images != null ? sum.max_fit_images : xo.max_fit_images);
    const slaN = r.max_sla_images != null ? r.max_sla_images
      : (sum.max_sla_images != null ? sum.max_sla_images : xo.max_sla_images);
    put($('ins-omni-kpis'),
      kpi('视觉/音频塔时间',
        num(base.tower_ms) + ' ms',
        '视觉塔 ' + num(base.vision_tower_ms) + ' ms · 份额 ' + omPct(base.vision_share_pct)
          + ' · 音频编码器 ' + num(base.audio_encoder_ms) + ' ms · 份额 ' + omPct(base.audio_share_pct)
          + ' · 塔合计份额 ' + omPct(base.tower_share_pct)
          + (sum.baseline_vision_share_pct == null ? ''
            : (' · 摘要视觉份额 ' + omPct(sum.baseline_vision_share_pct))),
        (base.tower_share_pct != null && base.tower_share_pct >= 50) ? 'warn' : ''),
      kpi('LLM Prefill',
        num(base.llm_prefill_ms) + ' ms',
        '份额 ' + omPct(base.llm_prefill_share_pct)
          + (sum.baseline_llm_prefill_share_pct == null ? ''
            : (' · 摘要 ' + omPct(sum.baseline_llm_prefill_share_pct)))
          + (base.prefill_tok_s == null ? '' : (' · prefill ' + num(base.prefill_tok_s) + ' tok/s'))
          + (base.prefill_bound ? (' · P ' + String(base.prefill_bound)) : ''),
        ''),
      kpi('总 TTFT',
        num(base.ttft_ms) + ' ms',
        '图像 ' + omIntText(base.images) + ' · ' + omIntText(base.image_w) + 'x' + omIntText(base.image_h)
          + ' · 音频 ' + num(base.audio_s) + ' s'
          + (r.max_ttft_ms == null ? '' : (' · SLA ≤ ' + num(r.max_ttft_ms) + ' ms'))
          + (base.sla_ok === false ? ' · 基线未过 SLA' : ''),
        base.sla_ok === false ? 'warn' : ''),
      kpi('Decode TPOT',
        num(base.tpot_ms) + ' ms',
        (base.decode_tok_s == null ? '' : (num(base.decode_tok_s) + ' tok/s'))
          + (base.decode_bound ? (' · D ' + String(base.decode_bound)) : '')
          + (r.max_tpot_ms == null ? '' : (' · SLA ≤ ' + num(r.max_tpot_ms) + ' ms')),
        ''),
      kpi('视觉/音频 token',
        omIntText(base.visual_tokens != null ? base.visual_tokens : base.image_tokens)
          + ' / ' + omIntText(base.audio_tokens),
        '每图 ' + omIntText(base.tokens_per_image)
          + ' · 文本 prompt ' + omIntText(base.text_prompt)
          + ' · 展开 prompt ' + omIntText(base.expanded_prompt),
        ''),
      kpi('KV / HBM',
        num(base.kv_gib) + ' GiB',
        (sum.baseline_kv_gib == null ? '' : ('摘要 KV ' + num(sum.baseline_kv_gib) + ' GiB · '))
          + (base.kv_bytes == null ? '' : (num(base.kv_bytes) + ' B · '))
          + 'HBM ' + omPct(base.hbm_util_pct)
          + (base.hbm_need_gib == null ? '' : (' · 需求 ' + num(base.hbm_need_gib) + ' GiB'))
          + (base.hbm_cap_gib == null ? '' : (' / ' + num(base.hbm_cap_gib) + ' GiB'))
          + (base.fits_hbm ? ' · fits_hbm' : ' · OOM'),
        base.fits_hbm === false ? 'warn' : 'good'),
      kpi('主导瓶颈与交叉点',
        omWall(sum.first_wall),
        (crossN == null ? '扫描范围内尚未交叉' : ('视觉 vs LLM 交叉 ' + omIntText(crossN) + ' 张'))
          + (crossKind ? (' · ' + omKind(crossKind)) : '')
          + (towerX == null ? '' : (' · 视觉塔交叉 ' + omIntText(towerX) + ' 张'))
          + (visX == null ? '' : (' · 视觉 token 交叉 ' + omIntText(visX) + ' 张'))
          + (fitN == null ? ' · HBM 上限 —' : (' · HBM 最多 ' + omIntText(fitN) + ' 张'))
          + (slaN == null ? '' : (' · SLA 最多 ' + omIntText(slaN) + ' 张'))
          + (xo.search_hi_images == null ? '' : (' · 搜索上界 ' + omIntText(xo.search_hi_images))),
        sum.first_wall && sum.first_wall !== 'llm_prefill' ? 'warn' : ''));
    put($('ins-omni-chart'), omVisionChart(r.vision_sweep, r.images, crossN, fitN));
    put($('ins-omni-tbl'), omVisionTable(r.vision_sweep, r.images));
    put($('ins-omni-res-tbl'), omResTable(r.resolution_sweep, r.image_w, r.image_h));
    put($('ins-omni-audio-tbl'), omAudioTable(r.audio_sweep, r.audio_s));
    put($('ins-omni-cmp'), omCmpTable(r.model_comparison, r.model_id));
    $('ins-omni-status').textContent = '完成 · ' + (r.model_id || '—')
      + (base.ttft_ms == null ? '' : (' · TTFT ' + num(base.ttft_ms) + ' ms'))
      + (crossN == null ? '' : (' · 交叉 ' + omIntText(crossN) + ' 张'))
      + (fitN == null ? '' : (' · HBM 上限 ' + omIntText(fitN) + ' 张'))
      + staleTag(v0);
    $('ins-omni-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-omni-status').textContent = '错误：' + omErrText(raw);
    $('ins-omni-status').dataset.done = '1';
  }
}


/* 0.574: Diffusion / DiT image and video generation (/api/insight_gen, core/gen_insight.py).
   Text goes through h() / textContent. The insight_gen channel aborts the previous run. */
const GN_SERVING_MAX = 16777216;
const GN_STEPS_MAX = 1000;
const GN_TP_MAX = 64;
const GN_SIDE_MAX = 4096;
const GN_LAT_MAX = 1e7;
const GN_DEFAULT_MODEL = 'wan2.1-14b';
const GN_STEPS_DEFAULT = [4, 8, 12, 20, 30, 50];
const GN_TP_DEFAULT = [1, 2, 4, 8];
const GN_CFG_DEFAULT = [1, 2];
const GN_BATCH_DEFAULT = [1, 2, 4, 8];
const GN_RES_IMAGE = [512, 768, 1024];
const GN_RES_VIDEO = ['832x480', '1280x720'];
function gnIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function gnList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function gnJoin(xs) {
  const list = gnList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function gnPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function gnWall(wall) {
  const key = String(wall || '');
  if (key === 'compute') return 'DiT 计算';
  if (key === 'hbm_bandwidth') return 'HBM 带宽';
  if (key === 'tp_allreduce') return 'TP all-reduce';
  if (key === 'hbm_capacity') return 'HBM 容量';
  return key || '—';
}
function gnKind(kind) {
  const key = String(kind || '');
  if (key === 'compute') return '计算';
  if (key === 'memory') return '访存';
  if (key === 'comm') return '通信';
  return key || '—';
}
function gnSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function gnCross(x, y, color) {
  const d = 4.5;
  return gnSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function gnIsGen(m) {
  return !!m && m.domain === 'gen';
}
function gnErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('diffusion') >= 0 || s.indexOf('DiT') >= 0 || s.indexOf('domain') >= 0) {
    return '扩散洞察需要目录中的图像 / 视频 DiT 模型。请切换到 wan2.1-14b 等 gen 模型，不要使用 LLM / VLM / ASR / TTS。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请降低分辨率 / 帧数 / batch，提高 TP，或换更大显存。';
  }
  if (s.indexOf('steps_grid') >= 0 || s.indexOf('num_steps_grid') >= 0
      || s.indexOf('steps') >= 0 || s.indexOf('num_steps') >= 0) {
    return '去噪步数须为 1 到 1000 的整数。';
  }
  if (s.indexOf('cfg_grid') >= 0 || s.indexOf('cfg') >= 0) {
    return 'CFG 须为 1 或 2。';
  }
  if (s.indexOf('tp_grid') >= 0 || s.indexOf('tp') >= 0) {
    return 'TP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('resolutions') >= 0 || s.indexOf('height') >= 0 || s.indexOf('width') >= 0
      || s.indexOf('frames') >= 0) {
    return '分辨率 / 帧数须为正整数。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batches') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('target_latency_s') >= 0 || s.indexOf('clip_slo_s') >= 0) {
    return '生成延迟 SLA 须为正有限数。';
  }
  if (s.indexOf('compare_models') >= 0 || s.indexOf('compare') >= 0) {
    return '对比模型须为 1 到 16 个已知 DiT 模型 id。';
  }
  return s;
}
function gnReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function gnReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function gnReadModels(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 16) return undefined;
  for (const part of parts) {
    if (!part) return undefined;
  }
  return parts;
}
function gnReadRes(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 64) return undefined;
  const out = [];
  for (const part of parts) {
    const bits = part.split(/[xX×:]/).map((s) => s.trim()).filter(Boolean);
    if (bits.length === 1) {
      const n = Number(bits[0]);
      if (!Number.isInteger(n) || n < 1 || n > GN_SIDE_MAX) return undefined;
      out.push(n);
    } else if (bits.length === 2) {
      const w = Number(bits[0]);
      const hgt = Number(bits[1]);
      if (!Number.isInteger(w) || !Number.isInteger(hgt) || w < 1 || hgt < 1
          || w > GN_SIDE_MAX || hgt > GN_SIDE_MAX) return undefined;
      out.push([w, hgt]);
    } else {
      return undefined;
    }
  }
  return out;
}
function gnResText(item) {
  if (item == null) return '—';
  if (typeof item === 'number') return gnIntText(item);
  if (Array.isArray(item) && item.length === 2) return gnIntText(item[0]) + 'x' + gnIntText(item[1]);
  if (item.w != null && item.h != null) return gnIntText(item.w) + 'x' + gnIntText(item.h);
  return String(item);
}
function gnNoticeText(m) {
  if (gnIsGen(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非 gen';
  return name + ' 是 ' + dom + ' 模型，不是扩散 / DiT。扩散洞察需要图像或视频生成模型。可一键切换到默认视频 DiT '
    + GN_DEFAULT_MODEL + '，或手动选择其他 gen 模型后再运行。';
}
function syncGenInputs() {
  const notice = $('ins-gen-notice');
  const sw = $('ins-gen-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = gnNoticeText(m);
  if (sw) sw.hidden = gnIsGen(m);
  const stepsEl = $('ins-gen-steps');
  if (stepsEl && !stepsEl.dataset.touched) {
    const vals = GN_STEPS_DEFAULT.slice();
    if (S.sc && S.sc.workload && Number.isInteger(S.sc.workload.steps) && S.sc.workload.steps >= 1
        && S.sc.workload.steps <= GN_STEPS_MAX && vals.indexOf(S.sc.workload.steps) < 0) {
      vals.push(S.sc.workload.steps);
    }
    vals.sort((a, b) => a - b);
    stepsEl.value = vals.join(', ');
  }
  const tpEl = $('ins-gen-tp');
  if (tpEl && !tpEl.dataset.touched) {
    const vals = GN_TP_DEFAULT.slice();
    if (S.sc && S.sc.layout && Number.isInteger(S.sc.layout.tp) && S.sc.layout.tp >= 1
        && S.sc.layout.tp <= GN_TP_MAX && vals.indexOf(S.sc.layout.tp) < 0) {
      vals.push(S.sc.layout.tp);
    }
    vals.sort((a, b) => a - b);
    tpEl.value = vals.join(', ');
  }
  const cfgEl = $('ins-gen-cfg');
  if (cfgEl && !cfgEl.dataset.touched) {
    const vals = GN_CFG_DEFAULT.slice();
    if (S.sc && S.sc.workload && (S.sc.workload.cfg === 1 || S.sc.workload.cfg === 2)
        && vals.indexOf(S.sc.workload.cfg) < 0) {
      vals.push(S.sc.workload.cfg);
    }
    vals.sort((a, b) => a - b);
    cfgEl.value = vals.join(', ');
  }
  const batEl = $('ins-gen-batches');
  if (batEl && !batEl.dataset.touched) {
    const vals = GN_BATCH_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.batch) && S.sc.serving.batch >= 1
        && S.sc.serving.batch <= GN_SERVING_MAX && vals.indexOf(S.sc.serving.batch) < 0) {
      vals.push(S.sc.serving.batch);
    }
    vals.sort((a, b) => a - b);
    batEl.value = vals.join(', ');
  }
  const resEl = $('ins-gen-res');
  if (resEl && !resEl.dataset.touched) {
    const wl = (m && m.workload) || {};
    const img = !!(wl.image);
    const vals = img ? GN_RES_IMAGE.map((n) => String(n)) : GN_RES_VIDEO.slice();
    if (S.sc && S.sc.workload && Number.isInteger(S.sc.workload.width) && Number.isInteger(S.sc.workload.height)
        && S.sc.workload.width >= 1 && S.sc.workload.height >= 1) {
      const tag = String(S.sc.workload.width) + 'x' + String(S.sc.workload.height);
      if (vals.indexOf(tag) < 0 && vals.indexOf(String(S.sc.workload.width)) < 0) vals.push(tag);
    }
    resEl.value = vals.join(', ');
  }
}
function gnSwitchDefault() {
  if (!S.byId || !S.byId[GN_DEFAULT_MODEL]) {
    $('ins-gen-status').textContent = '错误：目录中没有默认视频 DiT ' + GN_DEFAULT_MODEL;
    $('ins-gen-status').dataset.done = '1';
    return;
  }
  setModel(GN_DEFAULT_MODEL);
  syncGenInputs();
  $('ins-gen-status').textContent = '已切换到 ' + GN_DEFAULT_MODEL + '，可运行扩散 / DiT 生成';
  $('ins-gen-status').dataset.done = '1';
}
function gnPointMarks(pt) {
  const marks = [];
  if (!pt) return marks;
  if (pt.steps != null) marks.push('steps ' + gnIntText(pt.steps));
  if (pt.cfg != null) marks.push('CFG ' + gnIntText(pt.cfg));
  if (pt.batch != null) marks.push('batch ' + gnIntText(pt.batch));
  if (pt.tp != null) marks.push('TP ' + gnIntText(pt.tp));
  if (pt.frames != null) marks.push('帧 ' + gnIntText(pt.frames));
  if (pt.width != null && pt.height != null) {
    marks.push(gnIntText(pt.width) + 'x' + gnIntText(pt.height));
  }
  if (pt.image) marks.push('图像');
  else if (pt.image === false) marks.push('视频');
  if (pt.mode) marks.push(String(pt.mode));
  if (pt.feasible) marks.push('可行');
  else marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (pt.sla_ok) marks.push('SLA 通过');
  else if (pt.sla_ok === false) marks.push('SLA 未过');
  if (pt.total_s != null) marks.push('总延迟 ' + num(pt.total_s) + ' s');
  if (pt.total_ms != null) marks.push(num(pt.total_ms) + ' ms');
  if (pt.denoise_s != null) marks.push('去噪 ' + num(pt.denoise_s) + ' s');
  if (pt.per_step_ms != null) marks.push('每步 ' + num(pt.per_step_ms) + ' ms');
  if (pt.forward_ms != null) marks.push('前向 ' + num(pt.forward_ms) + ' ms');
  if (pt.compute_ms != null) marks.push('计算 ' + num(pt.compute_ms) + ' ms');
  if (pt.memory_ms != null) marks.push('访存 ' + num(pt.memory_ms) + ' ms');
  if (pt.comm_ms != null) marks.push('通信 ' + num(pt.comm_ms) + ' ms');
  if (pt.compute_share_pct != null) marks.push('计算份额 ' + gnPct(pt.compute_share_pct));
  if (pt.memory_share_pct != null) marks.push('访存份额 ' + gnPct(pt.memory_share_pct));
  if (pt.comm_share_pct != null) marks.push('通信份额 ' + gnPct(pt.comm_share_pct));
  if (pt.arithmetic_intensity != null) marks.push('算术强度 ' + num(pt.arithmetic_intensity));
  if (pt.array_util != null) marks.push('阵列利用率 ' + num(pt.array_util));
  if (pt.hbm_need_gib != null) marks.push('HBM 需求 ' + num(pt.hbm_need_gib) + ' GiB');
  if (pt.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(pt.hbm_cap_gib) + ' GiB');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + gnPct(pt.hbm_util_pct));
  if (pt.throughput != null) marks.push('吞吐 ' + num(pt.throughput));
  if (pt.images_per_s != null) marks.push(num(pt.images_per_s) + ' images/s');
  if (pt.frames_per_s != null) marks.push(num(pt.frames_per_s) + ' frames/s');
  if (pt.realtime_x != null) marks.push('实时 ' + num(pt.realtime_x) + 'x');
  if (pt.latent_tokens != null) marks.push('潜空间 token ' + gnIntText(pt.latent_tokens));
  if (pt.seq_tokens != null) marks.push('序列 token ' + gnIntText(pt.seq_tokens));
  if (pt.text_tokens != null) marks.push('文本 token ' + gnIntText(pt.text_tokens));
  if (pt.latent != null) marks.push('latent ' + String(pt.latent));
  if (pt.bound) marks.push(String(pt.bound));
  if (pt.bound_kind) marks.push(gnKind(pt.bound_kind));
  if (pt.speedup_vs_baseline != null) marks.push('加速 ' + num(pt.speedup_vs_baseline));
  if (pt.scaling_efficiency_pct != null) marks.push('扩展效率 ' + gnPct(pt.scaling_efficiency_pct));
  if (pt.error) marks.push(String(pt.error));
  const warns = gnList(pt.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function gnSweepClass(row, homeKey, homeVal) {
  const bits = [];
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (row.sla_ok === false) bits.push('sla');
  if (homeKey && homeVal != null && row[homeKey] === homeVal) bits.push('base');
  return bits.join(' ') || null;
}
function gnSweepMarks(row, homeKey, homeVal) {
  const marks = gnPointMarks(row);
  if (homeKey && homeVal != null && row[homeKey] === homeVal) marks.push('场景基线');
  return marks;
}
function gnThru(row) {
  if (!row) return '—';
  if (row.image && row.images_per_s != null) return num(row.images_per_s) + ' images/s';
  if (row.frames_per_s != null) return num(row.frames_per_s) + ' frames/s';
  if (row.throughput != null) return num(row.throughput);
  return '—';
}
function gnStepsTable(rows, homeSteps) {
  const list = gnList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['steps', '总延迟', '每步', '加速', '吞吐', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无去噪步数扫描')))];
  }
  const body = list.map((row) => h('tr', { class: gnSweepClass(row, 'steps', homeSteps) },
    h('td', { class: 'l' }, gnIntText(row.steps)),
    h('td', {}, num(row.total_s) + ' s'),
    h('td', {}, num(row.per_step_ms) + ' ms'),
    h('td', {}, num(row.speedup_vs_baseline)),
    h('td', {}, gnThru(row)),
    h('td', {}, gnPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', { class: 'l' }, gnSweepMarks(row, 'steps', homeSteps)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['steps', '总延迟', '每步', '加速', '吞吐', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function gnStepsChart(rows, homeSteps, slaN) {
  const pts = gnList(rows).filter((row) => row && isFinite(row.steps));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const vals = pts.map((row) => row.total_s).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, vals.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = gnSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(gnSvg('title', {}, '去噪步数扫描：总生成延迟与 HBM 边界'));
  svg.append(gnSvg('text', { x: P.l, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(gnSvg('text', { x: P.l + 96, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM'));
  svg.append(gnSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(gnSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(gnSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isBase = homeSteps != null && row.steps === homeSteps;
    const j = isFinite(row.total_s) ? row.total_s : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.fits_hbm === false) ? '#7f1d1d'
      : (isBase ? '#3d9cf0' : '#67e8f9');
    const rect = gnSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = 'steps ' + gnIntText(row.steps)
      + ' · 总延迟 ' + num(row.total_s) + ' s'
      + ' · 每步 ' + num(row.per_step_ms) + ' ms'
      + ' · 加速 ' + num(row.speedup_vs_baseline)
      + ' · ' + gnThru(row)
      + ' · HBM ' + gnPct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')
      + (isBase ? ' · 场景基线' : '');
    rect.append(gnSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.fits_hbm === false) {
      svg.append(gnCross(x + bw / 2, H - P.b - 8, '#f87171'));
    }
    svg.append(gnSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, gnIntText(row.steps)));
  });
  svg.append(gnSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '去噪步数（柱高为总延迟 s'
    + (slaN == null ? '' : (' · SLA 最多 ' + gnIntText(slaN) + ' 步'))
    + '）'));
  return svg;
}
function gnScaleTable(rows, homeKey, homeVal, axisLabel) {
  const list = gnList(rows);
  const head = [axisLabel, '总延迟', '加速', '扩展效率', '通信份额', '吞吐', 'HBM', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无' + axisLabel + '扫描')))];
  }
  const body = list.map((row) => {
    let axis = '—';
    if (homeKey === 'tp') axis = 'TP ' + gnIntText(row.tp);
    else if (homeKey === 'cfg') axis = 'CFG ' + gnIntText(row.cfg);
    else if (homeKey === 'batch') axis = gnIntText(row.batch);
    else axis = String(row[homeKey] == null ? '—' : row[homeKey]);
    return h('tr', { class: gnSweepClass(row, homeKey, homeVal) },
      h('td', { class: 'l' }, axis),
      h('td', {}, num(row.total_s) + ' s'),
      h('td', {}, num(row.speedup_vs_baseline)),
      h('td', {}, gnPct(row.scaling_efficiency_pct)),
      h('td', {}, gnPct(row.comm_share_pct)),
      h('td', {}, gnThru(row)),
      h('td', {}, gnPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
      h('td', { class: 'l' }, gnSweepMarks(row, homeKey, homeVal)
        .map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function gnResTable(rows, homeW, homeH) {
  const list = gnList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['分辨率', '潜空间 token', '总延迟', '每步', '吞吐', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无分辨率扫描')))];
  }
  const body = list.map((row) => {
    const isBase = homeW != null && homeH != null && row.width === homeW && row.height === homeH;
    const cls = [];
    if (row.feasible === false || row.oom || row.fits_hbm === false) cls.push('oom');
    if (row.sla_ok === false) cls.push('sla');
    if (isBase) cls.push('base');
    const marks = gnPointMarks(row);
    if (isBase) marks.push('场景基线');
    return h('tr', { class: cls.join(' ') || null },
      h('td', { class: 'l' }, gnIntText(row.width) + 'x' + gnIntText(row.height)),
      h('td', {}, gnIntText(row.latent_tokens)),
      h('td', {}, num(row.total_s) + ' s'),
      h('td', {}, num(row.per_step_ms) + ' ms'),
      h('td', {}, gnThru(row)),
      h('td', {}, gnPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
      h('td', { class: 'l' }, marks.map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    ['分辨率', '潜空间 token', '总延迟', '每步', '吞吐', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function gnCmpClass(cmp, homeModel) {
  const bits = [];
  if (cmp.fits_hbm === false) bits.push('oom');
  if (homeModel && cmp.model_id === homeModel) bits.push('home');
  return bits.join(' ') || null;
}
function gnCmpMarks(cmp) {
  const marks = [];
  if (cmp.image) marks.push('图像');
  else if (cmp.image === false) marks.push('视频');
  if (cmp.mode) marks.push(String(cmp.mode));
  if (cmp.steps != null) marks.push('steps ' + gnIntText(cmp.steps));
  if (cmp.cfg != null) marks.push('CFG ' + gnIntText(cmp.cfg));
  if (cmp.frames != null) marks.push('帧 ' + gnIntText(cmp.frames));
  if (cmp.width != null && cmp.height != null) {
    marks.push(gnIntText(cmp.width) + 'x' + gnIntText(cmp.height));
  }
  if (cmp.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (cmp.bound) marks.push(String(cmp.bound));
  if (cmp.total_s != null) marks.push('总延迟 ' + num(cmp.total_s) + ' s');
  if (cmp.per_step_ms != null) marks.push('每步 ' + num(cmp.per_step_ms) + ' ms');
  if (cmp.throughput != null) marks.push('吞吐 ' + num(cmp.throughput));
  if (cmp.images_per_s != null) marks.push(num(cmp.images_per_s) + ' images/s');
  if (cmp.frames_per_s != null) marks.push(num(cmp.frames_per_s) + ' frames/s');
  if (cmp.realtime_x != null) marks.push('实时 ' + num(cmp.realtime_x) + 'x');
  if (cmp.latent_tokens != null) marks.push('潜空间 token ' + gnIntText(cmp.latent_tokens));
  if (cmp.seq_tokens != null) marks.push('序列 token ' + gnIntText(cmp.seq_tokens));
  const pt = cmp.point || {};
  if (pt.feasible) marks.push('可行');
  else if (pt.feasible === false) marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + gnPct(pt.hbm_util_pct));
  return marks;
}
function gnCmpTable(rows, homeModel) {
  const list = gnList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['模型', '模式', '分辨率', '总延迟', '每步', '吞吐', '潜空间 token', 'HBM', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 9 }, '未启用图像 / 视频 DiT 对比')))];
  }
  const body = list.map((cmp) => h('tr', { class: gnCmpClass(cmp, homeModel) },
    h('td', { class: 'l' }, cmp.model_id || '—'),
    h('td', {}, cmp.image ? '图像' : (cmp.mode || '视频')),
    h('td', {}, gnIntText(cmp.width) + 'x' + gnIntText(cmp.height)
      + ' · ' + gnIntText(cmp.frames) + ' 帧'),
    h('td', {}, num(cmp.total_s) + ' s'),
    h('td', {}, num(cmp.per_step_ms) + ' ms'),
    h('td', {}, gnThru(cmp)),
    h('td', {}, gnIntText(cmp.latent_tokens)),
    h('td', {}, cmp.fits_hbm ? 'fits_hbm' : 'OOM'),
    h('td', { class: 'l' }, gnCmpMarks(cmp).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['模型', '模式', '分辨率', '总延迟', '每步', '吞吐', '潜空间 token', 'HBM', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function gnRecs(rows) {
  const list = gnList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.wall ? (' · ' + gnWall(rec.wall)) : '')
      + (rec.steps == null ? '' : (' · steps ' + gnIntText(rec.steps)))
      + (rec.tp == null ? '' : (' · TP ' + gnIntText(rec.tp))))));
}
async function runInsightGen() {
  const v0 = S.ver;
  const stepsEl = $('ins-gen-steps');
  const tpEl = $('ins-gen-tp');
  const cfgEl = $('ins-gen-cfg');
  const batEl = $('ins-gen-batches');
  const resEl = $('ins-gen-res');
  const slaEl = $('ins-gen-sla');
  const cmpEl = $('ins-gen-compare');
  const modelsEl = $('ins-gen-models');
  const m = model();
  syncGenInputs();
  if (!gnIsGen(m)) {
    $('ins-gen-status').textContent = '错误：' + gnNoticeText(m);
    $('ins-gen-status').dataset.done = '1';
    return;
  }
  const steps = gnReadInts(stepsEl, 1, GN_STEPS_MAX, 64);
  const tps = gnReadInts(tpEl, 1, GN_TP_MAX, 64);
  const cfgs = gnReadInts(cfgEl, 1, 2, 64);
  const batches = gnReadInts(batEl, 1, GN_SERVING_MAX, 64);
  const ress = gnReadRes(resEl);
  const sla = gnReadOptFloat(slaEl, 0, GN_LAT_MAX);
  const mode = cmpEl ? String(cmpEl.value || '') : '';
  let compare = null;
  let models = null;
  if (mode === 'default') compare = true;
  if (mode === 'custom') {
    models = gnReadModels(modelsEl);
    if (models === undefined || models === null) {
      $('ins-gen-status').textContent = '错误：自定义对比须填写 1 到 16 个模型 id';
      $('ins-gen-status').dataset.done = '1';
      return;
    }
  }
  if (steps === undefined || tps === undefined || cfgs === undefined || batches === undefined
      || ress === undefined || sla === undefined) {
    $('ins-gen-status').textContent = '错误：去噪步数、TP、CFG、batch、分辨率和 SLA 须合法';
    $('ins-gen-status').dataset.done = '1';
    return;
  }
  $('ins-gen-status').textContent = '计算中（扩散 / DiT 图像与视频生成）…';
  delete $('ins-gen-status').dataset.done;
  try {
    const r = await track(req('insight_gen', '/api/insight_gen', body({
      steps_grid: steps, tp_grid: tps, cfg_grid: cfgs, batches: batches,
      resolutions: ress, target_latency_s: sla,
      compare_models: models, compare: compare,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const meta = r.model || {};
    const lay = r.layout || {};
    const scale = r.scaling_sweep || {};
    const recs = r.recommendations || sum.recommendations || [];
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—')
        + (r.gen ? ' · DiT' : '')
        + (r.image ? ' · 图像' : ' · 视频')
        + (r.mode ? (' · ' + String(r.mode)) : ''),
      (r.chip || '—') + ' · ' + gnIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + gnIntText(lay.tp) + ' PP' + gnIntText(lay.pp) + ' EP' + gnIntText(lay.ep)
        + ' DP' + gnIntText(lay.dp) + ' SP' + gnIntText(lay.sp),
      'batch ' + gnIntText(r.batch) + ' · steps ' + gnIntText(r.steps)
        + (r.num_steps == null ? '' : (' · num_steps ' + gnIntText(r.num_steps)))
        + ' · CFG ' + gnIntText(r.cfg)
        + ' · TP ' + gnIntText(r.tp)
        + (r.dtype ? (' · ' + String(r.dtype)) : ''),
      gnIntText(r.width) + 'x' + gnIntText(r.height) + ' · ' + gnIntText(r.frames) + ' 帧',
      (r.target_latency_s == null ? '延迟 SLA 不限' : ('延迟 SLA ' + num(r.target_latency_s) + ' s')),
      '步数网格 ' + gnJoin(r.steps_grid)
        + ' · TP 网格 ' + gnJoin(r.tp_grid)
        + ' · CFG 网格 ' + gnJoin(r.cfg_grid)
        + ' · batch 网格 ' + gnJoin(r.batches)
        + ' · 分辨率 ' + gnList(r.resolutions).map((item) => gnResText(item)).join(', '),
      r.compare_models == null ? '未对比模型' : ('对比 ' + gnJoin(r.compare_models)),
      '模型 params ' + gnIntText(meta.params)
        + (meta.params_B == null ? '' : (' · ' + num(meta.params_B) + ' B'))
        + ' · 层 ' + gnIntText(meta.n_layers)
        + ' · hidden ' + gnIntText(meta.hidden)
        + (meta.moe ? ' · MoE' : '')
        + (meta.act_fmt ? (' · act ' + String(meta.act_fmt)) : '')
        + (meta.w_fmt ? (' · w ' + String(meta.w_fmt)) : '')
        + (meta.image ? ' · 图像 DiT' : ' · 视频 DiT')
        + (meta.mode ? (' · ' + String(meta.mode)) : '')
        + ' · 发布 steps ' + gnIntText(meta.native_steps)
        + ' · CFG ' + gnIntText(meta.native_cfg)
        + ' · ' + gnIntText(meta.native_width) + 'x' + gnIntText(meta.native_height)
        + ' · ' + gnIntText(meta.native_frames) + ' 帧',
      '基线总延迟 ' + num(base.total_s) + ' s · 每步 ' + num(base.per_step_ms) + ' ms'
        + (base.feasible ? ' · 可行' : ' · 不可行')
        + (base.oom ? ' · OOM' : '')
        + (base.fits_hbm ? ' · fits_hbm' : ' · HBM 放不下'),
      '首先碰到 ' + gnWall(sum.first_wall),
      (r.max_sla_steps == null && sum.max_sla_steps == null)
        ? '未设 SLA 步数上限'
        : ('SLA 最多 ' + gnIntText(r.max_sla_steps != null ? r.max_sla_steps : sum.max_sla_steps) + ' 步'),
      (r.best_tp == null && sum.best_tp == null)
        ? '最佳 TP —'
        : ('最佳 TP ' + gnIntText(r.best_tp != null ? r.best_tp : sum.best_tp)),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after workload.steps / cfg / serving.batch / layout.tp / resolution replacement',
      '评估 ' + gnIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-gen-summary').textContent = bits.join(' · ');
    put($('ins-gen-recs'), gnRecs(recs));
    const slaN = r.max_sla_steps != null ? r.max_sla_steps : sum.max_sla_steps;
    const bestTp = r.best_tp != null ? r.best_tp : sum.best_tp;
    put($('ins-gen-kpis'),
      kpi('总生成延迟',
        num(base.total_s) + ' s',
        (base.total_ms == null ? '' : (num(base.total_ms) + ' ms · '))
          + '去噪 ' + num(base.denoise_s) + ' s'
          + (sum.baseline_total_s == null ? '' : (' · 摘要 ' + num(sum.baseline_total_s) + ' s'))
          + (r.target_latency_s == null ? '' : (' · SLA ≤ ' + num(r.target_latency_s) + ' s'))
          + (base.sla_ok === false ? ' · 基线未过 SLA' : ''),
        base.sla_ok === false ? 'warn' : ''),
      kpi('每步延迟',
        num(base.per_step_ms) + ' ms',
        '前向 ' + num(base.forward_ms) + ' ms'
          + (sum.baseline_per_step_ms == null ? ''
            : (' · 摘要 ' + num(sum.baseline_per_step_ms) + ' ms'))
          + ' · steps ' + gnIntText(base.steps) + ' · CFG ' + gnIntText(base.cfg),
        ''),
      kpi('计算 / 访存 / 通信',
        gnPct(base.compute_share_pct) + ' / ' + gnPct(base.memory_share_pct)
          + ' / ' + gnPct(base.comm_share_pct),
        '计算 ' + num(base.compute_ms) + ' ms · 访存 ' + num(base.memory_ms) + ' ms'
          + ' · 通信 ' + num(base.comm_ms) + ' ms'
          + (base.arithmetic_intensity == null ? ''
            : (' · 算术强度 ' + num(base.arithmetic_intensity)))
          + (base.array_util == null ? '' : (' · 阵列利用率 ' + num(base.array_util)))
          + (base.bound ? (' · ' + String(base.bound)) : '')
          + (base.bound_kind ? (' · ' + gnKind(base.bound_kind)) : ''),
        ''),
      kpi('HBM',
        num(base.hbm_need_gib) + ' GiB',
        (base.hbm_cap_gib == null ? '' : ('容量 ' + num(base.hbm_cap_gib) + ' GiB · '))
          + '利用率 ' + gnPct(base.hbm_util_pct)
          + (base.fits_hbm ? ' · fits_hbm' : ' · OOM'),
        base.fits_hbm === false ? 'warn' : 'good'),
      kpi('吞吐',
        gnThru(base),
        (base.throughput == null ? '' : ('throughput ' + num(base.throughput)))
          + (base.realtime_x == null ? '' : (' · 实时 ' + num(base.realtime_x) + 'x'))
          + ' · 潜空间 token ' + gnIntText(base.latent_tokens)
          + ' · 序列 token ' + gnIntText(base.seq_tokens)
          + ' · 文本 token ' + gnIntText(base.text_tokens),
        ''),
      kpi('主导瓶颈',
        gnWall(sum.first_wall),
        (slaN == null ? '未设延迟 SLA' : ('SLA 最多 ' + gnIntText(slaN) + ' 步'))
          + (bestTp == null ? ' · 最佳 TP —' : (' · 最佳 TP ' + gnIntText(bestTp)))
          + (base.latent == null ? '' : (' · latent ' + String(base.latent))),
        sum.first_wall && sum.first_wall !== 'compute' ? 'warn' : ''));
    const stepRows = r.steps_sweep;
    const tpRows = r.tp_sweep || scale.tp;
    const cfgRows = r.cfg_sweep || scale.cfg;
    const batRows = r.batch_sweep || scale.batch;
    const resRows = r.resolution_sweep || scale.resolution;
    put($('ins-gen-chart'), gnStepsChart(stepRows, r.steps, slaN));
    put($('ins-gen-tbl'), gnStepsTable(stepRows, r.steps));
    put($('ins-gen-tp-tbl'), gnScaleTable(tpRows, 'tp', r.tp, 'TP'));
    put($('ins-gen-cfg-tbl'), gnScaleTable(cfgRows, 'cfg', r.cfg, 'CFG'));
    put($('ins-gen-batch-tbl'), gnScaleTable(batRows, 'batch', r.batch, 'batch'));
    put($('ins-gen-res-tbl'), gnResTable(resRows, r.width, r.height));
    put($('ins-gen-cmp'), gnCmpTable(r.model_comparison, r.model_id));
    $('ins-gen-status').textContent = '完成 · ' + (r.model_id || '—')
      + (base.total_s == null ? '' : (' · 延迟 ' + num(base.total_s) + ' s'))
      + (slaN == null ? '' : (' · SLA 最多 ' + gnIntText(slaN) + ' 步'))
      + (bestTp == null ? '' : (' · 最佳 TP ' + gnIntText(bestTp)))
      + staleTag(v0);
    $('ins-gen-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-gen-status').textContent = '错误：' + gnErrText(raw);
    $('ins-gen-status').dataset.done = '1';
  }
}

/* 0.576: Cross-chip fleet benchmark and Pareto frontier (/api/insight_chip, core/chip_insight.py).
   Text goes through h() / textContent. The insight_chip channel aborts the previous run. */
const CH_SERVING_MAX = 16777216;
const CH_TP_MAX = 64;
const CH_LAT_MAX = 1e7;
const CH_TPOT_MAX = 1e9;
const CH_DEFAULT_MODEL = 'qwen3-32b';
function chIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function chList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function chJoin(xs) {
  const list = chList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function chPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function chNum(v, unit) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return unit ? (num(v) + ' ' + unit) : num(v);
}
function chBottleneck(kind) {
  const key = String(kind || '');
  if (key === 'compute') return '计算';
  if (key === 'HBM-BW') return 'HBM 带宽';
  if (key === 'comm') return '通信';
  if (key === 'OOM') return 'OOM';
  return key || '—';
}
function chSla(flag) {
  if (flag === true) return 'SLA 通过';
  if (flag === false) return 'SLA 未过';
  return '未设 SLA';
}
function chIsLlm(m) {
  if (!m) return false;
  const d = String(m.domain || '');
  if (d !== 'llm' && d !== 'vlm') return false;
  if (m.kv_cache === false) return false;
  return true;
}
function chErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0 || s.indexOf('chip insight needs') >= 0
      || s.indexOf('domain') >= 0) {
    return '芯片洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型，不要使用 gen / ASR / TTS / 蛋白质模型。';
  }
  if (s.indexOf('unknown chip') >= 0 || s.indexOf('chips') >= 0 || s.indexOf('fleet') >= 0
      || s.indexOf('reference_chip') >= 0) {
    return '芯片或舰队范围不合法。精选舰队用 default，全部舰队用 all；对照芯片须是已知芯片 id。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请提高 TP，降低 batch / 上下文，或换更大 HBM。';
  }
  if (s.indexOf('ttft_sla_s') >= 0 || s.indexOf('max_ttft_ms') >= 0) {
    return 'TTFT SLA 须为正有限数。';
  }
  if (s.indexOf('tpot_sla_ms') >= 0 || s.indexOf('max_tpot_ms') >= 0) {
    return 'TPOT SLA 须为正有限数。';
  }
  if (s.indexOf('tp') >= 0) {
    return 'TP 须为 auto 或 1 到 64 的整数。';
  }
  if (s.indexOf('dtype') >= 0) {
    return 'dtype 须为 bf16、fp16、fp8、int8、int4、nvfp4 或 mxfp4。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return '输出长度须为正整数。';
  }
  return s;
}
function chReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function chReadTp(modeEl, tpEl) {
  const mode = modeEl ? String(modeEl.value || 'auto') : 'auto';
  if (mode !== 'fixed') return 'auto';
  if (!tpEl) return undefined;
  const raw = String(tpEl.value == null ? '' : tpEl.value).trim();
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 1 || n > CH_TP_MAX) return undefined;
  return n;
}
function chNoticeText(m) {
  if (chIsLlm(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非自回归';
  return name + ' 是 ' + dom + ' 模型，不是自回归 LLM / VLM。芯片洞察需要带 KV cache 的 LLM / VLM。可一键切换到默认模型 '
    + CH_DEFAULT_MODEL + '，或手动选择其他自回归模型后再运行。';
}
function syncChipInputs() {
  const notice = $('ins-chip-notice');
  const sw = $('ins-chip-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = chNoticeText(m);
  if (sw) sw.hidden = chIsLlm(m);
  const tpEl = $('ins-chip-tp');
  if (tpEl && !tpEl.dataset.touched) {
    let n = 1;
    if (S.sc && S.sc.layout && Number.isInteger(S.sc.layout.tp) && S.sc.layout.tp >= 1
        && S.sc.layout.tp <= CH_TP_MAX) {
      n = S.sc.layout.tp;
    }
    tpEl.value = String(n);
  }
}
function chSwitchDefault() {
  if (!S.byId || !S.byId[CH_DEFAULT_MODEL]) {
    $('ins-chip-status').textContent = '错误：目录中没有默认模型 ' + CH_DEFAULT_MODEL;
    $('ins-chip-status').dataset.done = '1';
    return;
  }
  setModel(CH_DEFAULT_MODEL);
  syncChipInputs();
  $('ins-chip-status').textContent = '已切换到 ' + CH_DEFAULT_MODEL + '，可运行跨芯片集群基准';
  $('ins-chip-status').dataset.done = '1';
}
function chRowByChip(rows, name) {
  const list = chList(rows);
  if (!name) return null;
  for (const row of list) {
    if (row && row.chip === name) return row;
  }
  return null;
}
function chOnFront(name, front) {
  return chList(front).indexOf(name) >= 0;
}
function chFleetClass(row, paretoLt, paretoLc, refName) {
  const bits = [];
  if (!row) return null;
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (row.meets_sla === false) bits.push('sla');
  if (chOnFront(row.chip, paretoLt) || chOnFront(row.chip, paretoLc)) bits.push('pareto');
  if (refName && row.chip === refName) bits.push('home');
  return bits.join(' ') || null;
}
function chFleetMarks(row, paretoLt, paretoLc, refName) {
  const marks = [];
  if (!row) return marks;
  if (row.vendor) marks.push(String(row.vendor));
  if (row.tp_used != null) marks.push('TP ' + chIntText(row.tp_used));
  if (row.n_chips != null) marks.push(chIntText(row.n_chips) + ' 芯片');
  if (row.feasible) marks.push('可行');
  else marks.push('不可行');
  if (row.oom) marks.push('OOM');
  if (row.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (row.hbm_used_gib != null) marks.push('HBM 占用 ' + num(row.hbm_used_gib) + ' GiB');
  if (row.hbm_need_gib != null) marks.push('HBM 需求 ' + num(row.hbm_need_gib) + ' GiB');
  if (row.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(row.hbm_cap_gib) + ' GiB');
  if (row.hbm_util_pct != null) marks.push('HBM ' + chPct(row.hbm_util_pct));
  if (row.ttft_s != null) marks.push('TTFT ' + num(row.ttft_s) + ' s');
  if (row.ttft_ms != null) marks.push('TTFT ' + num(row.ttft_ms) + ' ms');
  if (row.tpot_ms != null) marks.push('TPOT ' + num(row.tpot_ms) + ' ms');
  if (row.tok_per_s_total != null) marks.push('总吞吐 ' + num(row.tok_per_s_total));
  if (row.tok_per_s_per_chip != null) marks.push(num(row.tok_per_s_per_chip) + ' tok/s/chip');
  if (row.tdp_w != null) marks.push('TDP ' + num(row.tdp_w) + ' W');
  if (row.tdp_w_fleet != null) marks.push('舰队 TDP ' + num(row.tdp_w_fleet) + ' W');
  if (row.avg_W != null) marks.push('平均 ' + num(row.avg_W) + ' W');
  if (row.tok_per_s_per_watt != null) marks.push(num(row.tok_per_s_per_watt) + ' tok/s/W');
  if (row.cost_per_m_tok_usd != null) marks.push('$' + num(row.cost_per_m_tok_usd) + '/M-tok');
  marks.push(chSla(row.meets_sla));
  if (row.decode_bound) marks.push('decode ' + String(row.decode_bound));
  if (row.prefill_bound) marks.push('prefill ' + String(row.prefill_bound));
  if (row.dominant_bottleneck) marks.push(chBottleneck(row.dominant_bottleneck));
  if (row.peak_bf16_tflops != null) marks.push(num(row.peak_bf16_tflops) + ' TFLOPS');
  if (row.tdp_src) marks.push(String(row.tdp_src));
  if (row.hbm_src) marks.push(String(row.hbm_src));
  if (chOnFront(row.chip, paretoLt)) marks.push('Pareto 延迟/吞吐');
  if (chOnFront(row.chip, paretoLc)) marks.push('Pareto 延迟/成本');
  if (refName && row.chip === refName) marks.push('对照芯片');
  if (row.error) marks.push(String(row.error));
  const warns = chList(row.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function chFleetTable(rows, paretoLt, paretoLc, refName) {
  const list = chList(rows);
  const head = ['芯片', '厂商', 'TP', 'HBM', 'TTFT', 'TPOT', 'tok/s/chip', 'tok/s/W', '$/M-tok', '瓶颈', 'SLA', 'Pareto', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 12 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 13 }, '无舰队基准')))];
  }
  const body = list.map((row) => h('tr', { class: chFleetClass(row, paretoLt, paretoLc, refName) },
    h('td', { class: 'l' }, row.chip || '—'),
    h('td', {}, row.vendor || '—'),
    h('td', {}, chIntText(row.tp_used)),
    h('td', {}, chPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', {}, chNum(row.ttft_s, 's')),
    h('td', {}, chNum(row.tpot_ms, 'ms')),
    h('td', {}, chNum(row.tok_per_s_per_chip)),
    h('td', {}, chNum(row.tok_per_s_per_watt)),
    h('td', {}, row.cost_per_m_tok_usd == null ? '—' : ('$' + num(row.cost_per_m_tok_usd))),
    h('td', {}, chBottleneck(row.dominant_bottleneck)),
    h('td', {}, h('span', { class: 'badge' }, chSla(row.meets_sla))),
    h('td', { class: 'l' },
      (chOnFront(row.chip, paretoLt) ? [h('span', { class: 'badge' }, 'Pareto 延迟/吞吐')] : [])
        .concat(chOnFront(row.chip, paretoLc) ? [h('span', { class: 'badge' }, 'Pareto 延迟/成本')] : [])
        .concat((!chOnFront(row.chip, paretoLt) && !chOnFront(row.chip, paretoLc))
          ? [h('span', { class: 'badge' }, '—')] : [])),
    h('td', { class: 'l' }, chFleetMarks(row, paretoLt, paretoLc, refName)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 12 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function chParetoTable(rows, front, kind) {
  const names = chList(front);
  const list = names.map((name) => chRowByChip(rows, name)).filter(Boolean);
  const empty = kind === 'cost' ? '无延迟-成本 Pareto 前沿' : '无延迟-吞吐 Pareto 前沿';
  const head = ['芯片', '厂商', 'TP', 'TPOT', 'tok/s/chip', 'tok/s/W', '$/M-tok', 'HBM', '瓶颈', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 9 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 10 }, empty)))];
  }
  const body = list.map((row) => h('tr', { class: 'pareto' },
    h('td', { class: 'l' }, row.chip || '—'),
    h('td', {}, row.vendor || '—'),
    h('td', {}, chIntText(row.tp_used)),
    h('td', {}, chNum(row.tpot_ms, 'ms')),
    h('td', {}, chNum(row.tok_per_s_per_chip)),
    h('td', {}, chNum(row.tok_per_s_per_watt)),
    h('td', {}, row.cost_per_m_tok_usd == null ? '—' : ('$' + num(row.cost_per_m_tok_usd))),
    h('td', {}, chPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', {}, chBottleneck(row.dominant_bottleneck)),
    h('td', { class: 'l' }, [
      h('span', { class: 'badge' }, kind === 'cost' ? 'Pareto 延迟/成本' : 'Pareto 延迟/吞吐'),
      h('span', { class: 'badge' }, chSla(row.meets_sla)),
    ])));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 9 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function chRefClass(cmp, refName) {
  const bits = [];
  if (refName && cmp.chip === refName) bits.push('home');
  return bits.join(' ') || null;
}
function chRefMarks(cmp) {
  const marks = [];
  if (!cmp) return marks;
  if (cmp.tpot_speedup != null) marks.push('TPOT 加速 ' + num(cmp.tpot_speedup) + 'x');
  if (cmp.throughput_ratio != null) marks.push('吞吐比 ' + num(cmp.throughput_ratio));
  if (cmp.tp_ratio != null) marks.push('TP 比 ' + num(cmp.tp_ratio));
  if (cmp.energy_ratio != null) marks.push('能效比 ' + num(cmp.energy_ratio));
  if (cmp.cost_ratio != null) marks.push('成本比 ' + num(cmp.cost_ratio));
  return marks;
}
function chRefTable(ref, rows) {
  const name = ref && ref.chip ? ref.chip : null;
  const list = chList(ref && ref.comparisons);
  const head = ['芯片', 'TPOT 加速', '吞吐比', 'TP 比', '能效比', '成本比', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无对照芯片比较')))];
  }
  const body = list.map((cmp) => {
    const row = chRowByChip(rows, cmp.chip);
    return h('tr', { class: chRefClass(cmp, name) },
      h('td', { class: 'l' }, cmp.chip || '—'),
      h('td', {}, cmp.tpot_speedup == null ? '—' : (num(cmp.tpot_speedup) + 'x')),
      h('td', {}, chNum(cmp.throughput_ratio)),
      h('td', {}, chNum(cmp.tp_ratio)),
      h('td', {}, chNum(cmp.energy_ratio)),
      h('td', {}, chNum(cmp.cost_ratio)),
      h('td', { class: 'l' }, chRefMarks(cmp)
        .concat(row && row.fits_hbm === false ? ['HBM 放不下'] : [])
        .map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function chRecs(rows) {
  const list = chList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.chip ? (' · ' + String(rec.chip)) : '')
      + (chList(rec.chips).length ? (' · ' + chJoin(rec.chips)) : ''))));
}
async function runInsightChip() {
  const v0 = S.ver;
  const modeEl = $('ins-chip-tp-mode');
  const tpEl = $('ins-chip-tp');
  const fleetEl = $('ins-chip-fleet');
  const ttftEl = $('ins-chip-ttft');
  const tpotEl = $('ins-chip-tpot');
  const m = model();
  syncChipInputs();
  if (!chIsLlm(m)) {
    $('ins-chip-status').textContent = '错误：' + chNoticeText(m);
    $('ins-chip-status').dataset.done = '1';
    return;
  }
  const tp = chReadTp(modeEl, tpEl);
  const fleet = fleetEl ? String(fleetEl.value || 'default') : 'default';
  const ttft = chReadOptFloat(ttftEl, 0, CH_LAT_MAX);
  const tpot = chReadOptFloat(tpotEl, 0, CH_TPOT_MAX);
  if (tp === undefined || (fleet !== 'default' && fleet !== 'all')
      || ttft === undefined || tpot === undefined) {
    $('ins-chip-status').textContent = '错误：TP、舰队范围和 SLA 须合法';
    $('ins-chip-status').dataset.done = '1';
    return;
  }
  const sv = (S.sc && S.sc.serving) ? S.sc.serving : {};
  const batch = Number.isInteger(sv.batch) && sv.batch >= 1 && sv.batch <= CH_SERVING_MAX ? sv.batch : null;
  const prompt = Number.isInteger(sv.prompt) && sv.prompt >= 1 ? sv.prompt
    : (Number.isInteger(sv.ctx) && sv.ctx >= 1 ? sv.ctx : null);
  const gen = Number.isInteger(sv.out_len) && sv.out_len >= 1 && sv.out_len <= CH_SERVING_MAX ? sv.out_len : null;
  const dtype = S.wiW ? String(S.wiW) : null;
  const refChip = S.preset ? String(S.preset) : null;
  $('ins-chip-status').textContent = '计算中（跨芯片集群基准与 Pareto 前沿选型）…';
  delete $('ins-chip-status').dataset.done;
  try {
    const r = await track(req('insight_chip', '/api/insight_chip', body({
      fleet: fleet, tp: tp, dtype: dtype, batch: batch, prompt_len: prompt, gen_len: gen,
      ttft_sla_s: ttft, tpot_sla_ms: tpot, reference_chip: refChip,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const recs = r.recommendations || sum.recommendations || [];
    const rows = r.results || r.fleet_results || [];
    const paretoLt = r.pareto_latency_vs_throughput || sum.pareto_latency_vs_throughput || [];
    const paretoLc = r.pareto_latency_vs_cost || sum.pareto_latency_vs_cost || [];
    const ref = r.reference_chip || {};
    const fastest = r.fastest_tpot_chip || sum.fastest_tpot_chip;
    const thru = r.highest_throughput_per_chip || sum.highest_throughput_per_chip;
    const energy = r.most_energy_efficient_chip || sum.most_energy_efficient_chip;
    const cost = r.lowest_cost_chip || sum.lowest_cost_chip;
    const slaChip = r.best_sla_chip || sum.best_sla_chip;
    const fastRow = chRowByChip(rows, fastest);
    const thruRow = chRowByChip(rows, thru);
    const energyRow = chRowByChip(rows, energy);
    const costRow = chRowByChip(rows, cost);
    const slaRow = chRowByChip(rows, slaChip);
    const refRow = chRowByChip(rows, ref.chip) || ref.point || null;
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.fleet ? ' · 舰队' : ''),
      (r.chip || '—') + ' · ' + chIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      'batch ' + chIntText(r.batch) + ' · prompt ' + chIntText(r.prompt_len)
        + ' · gen ' + chIntText(r.gen_len)
        + (r.output_len == null ? '' : (' · output_len ' + chIntText(r.output_len)))
        + (r.out_len == null ? '' : (' · out_len ' + chIntText(r.out_len)))
        + ' · ctx ' + chIntText(r.ctx)
        + (r.dtype ? (' · ' + String(r.dtype)) : ''),
      'TP ' + String(r.tp == null ? 'auto' : r.tp)
        + ' · 舰队 ' + String(r.fleet_mode || 'default')
        + ' · ' + chJoin(r.chips),
      (r.ttft_sla_s == null ? 'TTFT SLA 不限' : ('TTFT SLA ' + num(r.ttft_sla_s) + ' s'))
        + ' · ' + (r.tpot_sla_ms == null ? 'TPOT SLA 不限' : ('TPOT SLA ' + num(r.tpot_sla_ms) + ' ms')),
      'HBM 放得下 ' + chIntText(sum.feasible_chips) + ' / ' + chIntText(sum.fleet_chips),
      '最低 TPOT ' + (fastest || '—')
        + ' · 最高吞吐 ' + (thru || '—')
        + ' · 最高能效 ' + (energy || '—')
        + ' · 最低成本 ' + (cost || '—')
        + ' · 最佳 SLA ' + (slaChip || '—'),
      'Pareto 延迟/吞吐 ' + chJoin(paretoLt) + ' · Pareto 延迟/成本 ' + chJoin(paretoLc),
      ref.chip ? ('对照芯片 ' + ref.chip) : '无对照芯片',
      r.catalog_chips && r.catalog_chips.length ? ('芯片目录 ' + r.catalog_chips.length) : '',
      r.chips_available && r.chips_available.length ? ('可用芯片 ' + r.chips_available.length) : '',
      r.basis || 'evaluate() after chip / mem_id / link / mapping / layout.tp replacement',
      '评估 ' + chIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-chip-summary').textContent = bits.join(' · ');
    put($('ins-chip-recs'), chRecs(recs));
    put($('ins-chip-kpis'),
      kpi('最低 TPOT',
        fastest || '—',
        (fastRow && fastRow.tpot_ms != null ? (num(fastRow.tpot_ms) + ' ms') : '—')
          + (fastRow && fastRow.vendor ? (' · ' + String(fastRow.vendor)) : '')
          + (fastRow && fastRow.tp_used != null ? (' · TP ' + chIntText(fastRow.tp_used)) : ''),
        ''),
      kpi('最高吞吐 / 芯片',
        thru || '—',
        (thruRow && thruRow.tok_per_s_per_chip != null
          ? (num(thruRow.tok_per_s_per_chip) + ' tok/s/chip') : '—')
          + (thruRow && thruRow.tok_per_s_total != null
            ? (' · 总 ' + num(thruRow.tok_per_s_total)) : ''),
        ''),
      kpi('最高能效',
        energy || '—',
        (energyRow && energyRow.tok_per_s_per_watt != null
          ? (num(energyRow.tok_per_s_per_watt) + ' tok/s/W') : '—')
          + (energyRow && energyRow.tdp_w != null ? (' · TDP ' + num(energyRow.tdp_w) + ' W') : ''),
        ''),
      kpi('最低成本',
        cost || '—',
        (costRow && costRow.cost_per_m_tok_usd != null
          ? ('$' + num(costRow.cost_per_m_tok_usd) + '/M-tok') : '无公开 TDP / 成本'),
        cost ? '' : 'warn'),
      kpi('最佳 SLA',
        slaChip || '—',
        (r.ttft_sla_s == null && r.tpot_sla_ms == null)
          ? '未设 TTFT / TPOT SLA'
          : ((slaRow && slaRow.tpot_ms != null ? (num(slaRow.tpot_ms) + ' ms') : '无芯片同时满足 SLA 与 HBM')
            + (slaRow ? (' · ' + chSla(slaRow.meets_sla)) : '')),
        slaChip ? 'good' : ((r.ttft_sla_s != null || r.tpot_sla_ms != null) ? 'warn' : '')),
      kpi('对照芯片',
        ref.chip || '—',
        (refRow && refRow.tpot_ms != null ? ('TPOT ' + num(refRow.tpot_ms) + ' ms') : '—')
          + (refRow && refRow.tok_per_s_per_chip != null
            ? (' · ' + num(refRow.tok_per_s_per_chip) + ' tok/s/chip') : '')
          + (refRow && refRow.tok_per_s_per_watt != null
            ? (' · ' + num(refRow.tok_per_s_per_watt) + ' tok/s/W') : '')
          + (refRow && refRow.cost_per_m_tok_usd != null
            ? (' · $' + num(refRow.cost_per_m_tok_usd) + '/M-tok') : '')
          + (ref.comparisons ? (' · 比较 ' + chList(ref.comparisons).length + ' 颗') : ''),
        ''));
    put($('ins-chip-tbl'), chFleetTable(rows, paretoLt, paretoLc, ref.chip));
    put($('ins-chip-pareto-lt'), chParetoTable(rows, paretoLt, 'throughput'));
    put($('ins-chip-pareto-lc'), chParetoTable(rows, paretoLc, 'cost'));
    put($('ins-chip-ref'), chRefTable(ref, rows));
    $('ins-chip-status').textContent = '完成 · ' + (r.model_id || '—')
      + (fastest ? (' · 最低 TPOT ' + fastest) : '')
      + (thru ? (' · 最高吞吐 ' + thru) : '')
      + staleTag(v0);
    $('ins-chip-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-chip-status').textContent = '错误：' + chErrText(raw);
    $('ins-chip-status').dataset.done = '1';
  }
}


/* 0.578: Bio-AI protein folding and genomics sequence-length scaling (/api/insight_bio, core/bio_insight.py).
   Text goes through h() / textContent. The insight_bio channel aborts the previous run. */
const BIO_SERVING_MAX = 16777216;
const BIO_SEQ_MAX = 65536;
const BIO_TP_MAX = 64;
const BIO_SP_MAX = 64;
const BIO_LAT_MAX = 1e7;
const BIO_DEFAULT_MODEL = 'boltz-1';
const BIO_LEN_PROTEIN = [128, 256, 384, 512, 768, 1024];
const BIO_LEN_GENOMICS = [2048, 4096, 8192, 16384, 32768];
const BIO_TP_DEFAULT = [1, 2, 4, 8];
const BIO_SP_DEFAULT = [1, 2, 4, 8];
const BIO_BATCH_DEFAULT = [1, 2, 4, 8];
function bioIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function bioList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function bioJoin(xs) {
  const list = bioList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function bioPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function bioWall(wall) {
  const key = String(wall || '');
  if (key === 'compute') return '计算';
  if (key === 'hbm_bandwidth') return 'HBM 带宽';
  if (key === 'parallel_comm') return '并行通信';
  if (key === 'hbm_capacity') return 'HBM 容量';
  return key || '—';
}
function bioKind(kind) {
  const key = String(kind || '');
  if (key === 'compute') return '计算';
  if (key === 'memory') return '访存';
  if (key === 'comm') return '通信';
  return key || '—';
}
function bioRegime(regime) {
  const key = String(regime || '');
  if (key === 'pairformer') return 'Pairformer';
  if (key === 'evoformer') return 'Evoformer';
  if (key === 'protein_lm') return '蛋白质语言模型';
  if (key === 'genomics_lm') return '基因组语言模型';
  return key || '—';
}
function bioExpText(exp, regime) {
  if (exp === null || exp === undefined || !isFinite(exp)) return '—';
  let tag = '';
  if (regime === 'cubic' || exp >= 2.5) tag = ' · O(L^3)';
  else if (regime === 'quadratic' || exp >= 1.5) tag = ' · O(L^2)';
  else if (regime === 'near_linear' || exp >= 0.75) tag = ' · 近线性';
  else tag = ' · 亚线性';
  return num(exp) + tag;
}
function bioSvg(tag, attrs, txt) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) node.setAttribute(k, attrs[k]);
  if (txt !== undefined) node.textContent = txt;
  return node;
}
function bioCross(x, y, color) {
  const d = 4.5;
  return bioSvg('path', {
    d: 'M' + (x - d) + ' ' + (y - d) + ' L' + (x + d) + ' ' + (y + d)
      + ' M' + (x + d) + ' ' + (y - d) + ' L' + (x - d) + ' ' + (y + d),
    fill: 'none', stroke: color, 'stroke-width': 1.6,
  });
}
function bioIsBio(m) {
  return !!m && (m.domain === 'protein' || m.domain === 'genomics');
}
function bioErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('protein') >= 0 || s.indexOf('genomics') >= 0 || s.indexOf('bio insight') >= 0
      || s.indexOf('domain') >= 0) {
    return '生物科学洞察需要目录中的蛋白质或基因组模型。请切换到 boltz-1 或 alphafold2 等 Bio-AI 模型，不要使用 LLM / VLM / Gen。';
  }
  if (s.indexOf('tp = 1') >= 0 || s.indexOf('structure models require tp') >= 0) {
    return '结构模型的 pair stack 不做 TP。请把 TP 设为 1，多卡请用 DAP（SP）。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请缩短序列、降低 batch，提高 DAP / TP，或换更大显存。';
  }
  if (s.indexOf('lengths') >= 0 || s.indexOf('seq_lens') >= 0 || s.indexOf('seq_len') >= 0
      || s.indexOf('length') >= 0 || s.indexOf('residues') >= 0 || s.indexOf('bp') >= 0) {
    return '序列长度须为 1 到 65536 的整数。';
  }
  if (s.indexOf('tp_grid') >= 0 || s.indexOf('tp') >= 0) {
    return 'TP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('sp_grid') >= 0 || s.indexOf('sp') >= 0) {
    return 'DAP / SP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batches') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('target_latency_s') >= 0 || s.indexOf('fold_slo_s') >= 0) {
    return '折叠 / 窗口延迟 SLA 须为正有限数。';
  }
  if (s.indexOf('compare_models') >= 0 || s.indexOf('compare') >= 0) {
    return '对比模型须为 1 到 16 个已知蛋白质或基因组模型 id。';
  }
  if (s.indexOf('dtype') >= 0) {
    return 'dtype 须为 bf16、fp16、fp8、int8、int4、nvfp4 或 mxfp4。';
  }
  if (s.indexOf('recycles') >= 0 || s.indexOf('diff_steps') >= 0 || s.indexOf('msa') >= 0
      || s.indexOf('samples') >= 0) {
    return 'recycles / 扩散步 / MSA / samples 仅对结构模型有效，且须为正整数。';
  }
  return s;
}
function bioReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function bioReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function bioReadModels(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > 16) return undefined;
  for (const part of parts) {
    if (!part) return undefined;
  }
  return parts;
}
function bioNoticeText(m) {
  if (bioIsBio(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非 Bio-AI';
  return name + ' 是 ' + dom + ' 模型，不是蛋白质 / 基因组。生物科学洞察需要 protein 或 genomics 模型。可一键切换到默认折叠模型 '
    + BIO_DEFAULT_MODEL + '，或手动选择 alphafold2 等 Bio-AI 模型后再运行。LLM / VLM / Gen 不能用于本面板。';
}
function syncBioInputs() {
  const notice = $('ins-bio-notice');
  const sw = $('ins-bio-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = bioNoticeText(m);
  if (sw) sw.hidden = bioIsBio(m);
  const wl = (m && m.workload) || {};
  const lenEl = $('ins-bio-lengths');
  if (lenEl && !lenEl.dataset.touched) {
    const genomics = !!(m && m.domain === 'genomics');
    const vals = (genomics ? BIO_LEN_GENOMICS : BIO_LEN_PROTEIN).slice();
    const cur = (S.sc && S.sc.workload && Number.isInteger(S.sc.workload.seq_len) && S.sc.workload.seq_len >= 1)
      ? S.sc.workload.seq_len
      : (Number.isInteger(wl.seq_len) ? wl.seq_len : null);
    if (cur != null && cur >= 1 && cur <= BIO_SEQ_MAX && vals.indexOf(cur) < 0) vals.push(cur);
    vals.sort((a, b) => a - b);
    lenEl.value = vals.join(', ');
  }
  const tpEl = $('ins-bio-tp');
  if (tpEl && !tpEl.dataset.touched) {
    const pair = !!(m && m.is_pair);
    const vals = pair ? [1] : BIO_TP_DEFAULT.slice();
    if (!pair && S.sc && S.sc.layout && Number.isInteger(S.sc.layout.tp) && S.sc.layout.tp >= 1
        && S.sc.layout.tp <= BIO_TP_MAX && vals.indexOf(S.sc.layout.tp) < 0) {
      vals.push(S.sc.layout.tp);
    }
    vals.sort((a, b) => a - b);
    tpEl.value = vals.join(', ');
  }
  const spEl = $('ins-bio-sp');
  if (spEl && !spEl.dataset.touched) {
    const vals = BIO_SP_DEFAULT.slice();
    if (S.sc && S.sc.layout && Number.isInteger(S.sc.layout.sp) && S.sc.layout.sp >= 1
        && S.sc.layout.sp <= BIO_SP_MAX && vals.indexOf(S.sc.layout.sp) < 0) {
      vals.push(S.sc.layout.sp);
    }
    vals.sort((a, b) => a - b);
    spEl.value = vals.join(', ');
  }
  const batEl = $('ins-bio-batches');
  if (batEl && !batEl.dataset.touched) {
    const vals = BIO_BATCH_DEFAULT.slice();
    if (S.sc && S.sc.serving && Number.isInteger(S.sc.serving.batch) && S.sc.serving.batch >= 1
        && S.sc.serving.batch <= BIO_SERVING_MAX && vals.indexOf(S.sc.serving.batch) < 0) {
      vals.push(S.sc.serving.batch);
    }
    vals.sort((a, b) => a - b);
    batEl.value = vals.join(', ');
  }
}
function bioSwitchDefault() {
  if (!S.byId || !S.byId[BIO_DEFAULT_MODEL]) {
    $('ins-bio-status').textContent = '错误：目录中没有默认折叠模型 ' + BIO_DEFAULT_MODEL;
    $('ins-bio-status').dataset.done = '1';
    return;
  }
  setModel(BIO_DEFAULT_MODEL);
  syncBioInputs();
  $('ins-bio-status').textContent = '已切换到 ' + BIO_DEFAULT_MODEL + '，可运行生物科学序列长度缩放';
  $('ins-bio-status').dataset.done = '1';
}
function bioPointMarks(pt) {
  const marks = [];
  if (!pt) return marks;
  if (pt.seq_len != null) marks.push('L ' + bioIntText(pt.seq_len));
  if (pt.length != null && pt.length !== pt.seq_len) marks.push('length ' + bioIntText(pt.length));
  if (pt.batch != null) marks.push('batch ' + bioIntText(pt.batch));
  if (pt.tp != null) marks.push('TP ' + bioIntText(pt.tp));
  if (pt.sp != null) marks.push('SP ' + bioIntText(pt.sp));
  if (pt.recycles != null) marks.push('recycles ' + bioIntText(pt.recycles));
  if (pt.diff_steps != null) marks.push('扩散步 ' + bioIntText(pt.diff_steps));
  if (pt.msa != null) marks.push('MSA ' + bioIntText(pt.msa));
  if (pt.samples != null) marks.push('samples ' + bioIntText(pt.samples));
  if (pt.feasible) marks.push('可行');
  else marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (pt.sla_ok) marks.push('SLA 通过');
  else if (pt.sla_ok === false) marks.push('SLA 未过');
  if (pt.total_s != null) marks.push('总延迟 ' + num(pt.total_s) + ' s');
  if (pt.total_ms != null) marks.push(num(pt.total_ms) + ' ms');
  if (pt.batch_ms != null) marks.push('batch ' + num(pt.batch_ms) + ' ms');
  if (pt.forward_ms != null) marks.push('前向 ' + num(pt.forward_ms) + ' ms');
  if (pt.compute_ms != null) marks.push('计算 ' + num(pt.compute_ms) + ' ms');
  if (pt.memory_ms != null) marks.push('访存 ' + num(pt.memory_ms) + ' ms');
  if (pt.comm_ms != null) marks.push('通信 ' + num(pt.comm_ms) + ' ms');
  if (pt.compute_share_pct != null) marks.push('计算份额 ' + bioPct(pt.compute_share_pct));
  if (pt.memory_share_pct != null) marks.push('访存份额 ' + bioPct(pt.memory_share_pct));
  if (pt.comm_share_pct != null) marks.push('通信份额 ' + bioPct(pt.comm_share_pct));
  if (pt.arithmetic_intensity != null) marks.push('算术强度 ' + num(pt.arithmetic_intensity));
  if (pt.array_util != null) marks.push('阵列利用率 ' + num(pt.array_util));
  if (pt.hbm_need_gib != null) marks.push('HBM 需求 ' + num(pt.hbm_need_gib) + ' GiB');
  if (pt.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(pt.hbm_cap_gib) + ' GiB');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + bioPct(pt.hbm_util_pct));
  if (pt.throughput != null) marks.push('吞吐 ' + num(pt.throughput));
  if (pt.per_card != null) marks.push('每卡 ' + num(pt.per_card));
  if (pt.seq_per_s != null) marks.push(num(pt.seq_per_s) + ' seq/s');
  if (pt.residues_per_s != null) marks.push(num(pt.residues_per_s) + ' residues/s');
  if (pt.windows_per_s != null) marks.push(num(pt.windows_per_s) + ' windows/s');
  if (pt.bp_per_s != null) marks.push(num(pt.bp_per_s) + ' bp/s');
  if (pt.tokens_per_s != null) marks.push(num(pt.tokens_per_s) + ' tok/s');
  if (pt.tflop_per_request != null) marks.push(num(pt.tflop_per_request) + ' TFLOP');
  if (pt.tokens != null) marks.push('token ' + bioIntText(pt.tokens));
  if (pt.atoms != null) marks.push('原子 ' + bioIntText(pt.atoms));
  if (pt.kmer != null) marks.push(bioIntText(pt.kmer) + '-mer');
  if (pt.bp_per_window != null) marks.push(bioIntText(pt.bp_per_window) + ' bp/窗');
  if (pt.new_bp_per_window != null) marks.push('新 bp ' + bioIntText(pt.new_bp_per_window));
  if (pt.unit) marks.push(String(pt.unit));
  if (pt.bound) marks.push(String(pt.bound));
  if (pt.bound_kind) marks.push(bioKind(pt.bound_kind));
  if (pt.speedup_vs_baseline != null) marks.push('加速 ' + num(pt.speedup_vs_baseline));
  if (pt.scaling_efficiency_pct != null) marks.push('扩展效率 ' + bioPct(pt.scaling_efficiency_pct));
  if (pt.scaling_exponent != null) marks.push('经验指数 ' + bioExpText(pt.scaling_exponent, pt.scaling_regime));
  else if (pt.scaling_regime) marks.push(String(pt.scaling_regime));
  if (pt.error) marks.push(String(pt.error));
  const warns = bioList(pt.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function bioSweepClass(row, homeKey, homeVal) {
  const bits = [];
  if (row.feasible === false || row.oom || row.fits_hbm === false) bits.push('oom');
  if (row.sla_ok === false) bits.push('sla');
  if (homeKey && homeVal != null && row[homeKey] === homeVal) bits.push('base');
  return bits.join(' ') || null;
}
function bioSweepMarks(row, homeKey, homeVal) {
  const marks = bioPointMarks(row);
  if (homeKey && homeVal != null && row[homeKey] === homeVal) marks.push('场景基线');
  return marks;
}
function bioThru(row) {
  if (!row) return '—';
  if (row.bp_per_s != null) return num(row.bp_per_s) + ' bp/s';
  if (row.residues_per_s != null) return num(row.residues_per_s) + ' residues/s';
  if (row.seq_per_s != null) return num(row.seq_per_s) + ' seq/s';
  if (row.throughput != null) return num(row.throughput);
  return '—';
}
function bioLenTable(rows, homeLen) {
  const list = bioList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['长度', '总延迟', '经验指数', 'HBM', '吞吐', 'SLA', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无序列长度扫描')))];
  }
  const body = list.map((row) => h('tr', { class: bioSweepClass(row, 'seq_len', homeLen) },
    h('td', { class: 'l' }, bioIntText(row.seq_len != null ? row.seq_len : row.length)),
    h('td', {}, num(row.total_s) + ' s'),
    h('td', {}, bioExpText(row.scaling_exponent, row.scaling_regime)),
    h('td', {}, (row.hbm_need_gib == null ? '—' : (num(row.hbm_need_gib) + ' GiB'))
      + ' · ' + bioPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
    h('td', {}, bioThru(row)),
    h('td', {}, row.sla_ok ? '通过' : (row.sla_ok === false ? '未过' : '—')),
    h('td', { class: 'l' }, bioSweepMarks(row, 'seq_len', homeLen)
      .map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['长度', '总延迟', '经验指数', 'HBM', '吞吐', 'SLA', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function bioLenChart(rows, homeLen, maxFit) {
  const pts = bioList(rows).filter((row) => row && isFinite(row.seq_len));
  if (!pts.length) return h('div', { class: 'empty' }, '无扫描数据');
  const W = 760, H = 280, P = { l: 64, r: 24, t: 36, b: 52 };
  const n = pts.length;
  const bw = (W - P.l - P.r) / Math.max(1, n);
  const vals = pts.map((row) => row.total_s).filter((v) => isFinite(v));
  const yMax = (Math.max.apply(null, vals.concat([0])) * 1.12) || 1;
  const Y = (v) => H - P.b - (Math.max(0, Math.min(v, yMax)) / yMax) * (H - P.t - P.b);
  const svg = bioSvg('svg', {
    viewBox: '0 0 ' + W + ' ' + H, role: 'img',
    'font-family': 'ui-sans-serif, system-ui, sans-serif',
    style: 'shape-rendering:geometricPrecision',
  });
  svg.append(bioSvg('title', {}, '序列长度扫描：总延迟与 HBM 边界'));
  svg.append(bioSvg('text', { x: P.l, y: 16, fill: '#3d9cf0', 'font-size': 11 }, '蓝 场景基线'));
  svg.append(bioSvg('text', { x: P.l + 96, y: 16, fill: '#f87171', 'font-size': 11 }, '红 OOM'));
  svg.append(bioSvg('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const ys = (yMax * i) / 4;
    svg.append(bioSvg('line', { x1: P.l, x2: W - P.r, y1: Y(ys), y2: Y(ys), stroke: '#1f2b3b' }));
    svg.append(bioSvg('text', { x: P.l - 6, y: Y(ys) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(ys)));
  }
  pts.forEach((row, i) => {
    const x = P.l + i * bw;
    const isBase = homeLen != null && row.seq_len === homeLen;
    const j = isFinite(row.total_s) ? row.total_s : 0;
    const y = Y(j);
    const fill = (row.feasible === false || row.fits_hbm === false) ? '#7f1d1d'
      : (isBase ? '#3d9cf0' : '#67e8f9');
    const rect = bioSvg('rect', {
      x: x + 6, y: y, width: Math.max(6, bw - 12), height: Math.max(2, H - P.b - y),
      fill: fill,
      stroke: isBase ? '#93c5fd' : '#1f2b3b',
      'stroke-width': isBase ? 2 : 1,
    });
    const tip = 'L ' + bioIntText(row.seq_len)
      + ' · 总延迟 ' + num(row.total_s) + ' s'
      + ' · 经验指数 ' + bioExpText(row.scaling_exponent, row.scaling_regime)
      + ' · ' + bioThru(row)
      + ' · HBM ' + bioPct(row.hbm_util_pct)
      + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')
      + (isBase ? ' · 场景基线' : '');
    rect.append(bioSvg('title', {}, tip));
    svg.append(rect);
    if (row.feasible === false || row.fits_hbm === false) {
      svg.append(bioCross(x + bw / 2, H - P.b - 8, '#f87171'));
    }
    svg.append(bioSvg('text', {
      x: x + bw / 2, y: H - P.b + 16, 'text-anchor': 'middle',
      fill: isBase ? '#93c5fd' : '#8fa3b8', 'font-size': 10,
    }, bioIntText(row.seq_len)));
  });
  svg.append(bioSvg('text', {
    x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11,
  }, '序列长度（柱高为总延迟 s'
    + (maxFit == null ? '' : (' · HBM 最长 ' + bioIntText(maxFit)))
    + '）'));
  return svg;
}
function bioScaleTable(rows, homeKey, homeVal, axisLabel) {
  const list = bioList(rows);
  const head = [axisLabel, '总延迟', '加速', '扩展效率', '通信份额', '吞吐', 'HBM', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无' + axisLabel + '扫描')))];
  }
  const body = list.map((row) => {
    let axis = '—';
    if (homeKey === 'tp') axis = 'TP ' + bioIntText(row.tp);
    else if (homeKey === 'sp') axis = 'SP ' + bioIntText(row.sp);
    else if (homeKey === 'batch') axis = bioIntText(row.batch);
    else axis = String(row[homeKey] == null ? '—' : row[homeKey]);
    return h('tr', { class: bioSweepClass(row, homeKey, homeVal) },
      h('td', { class: 'l' }, axis),
      h('td', {}, num(row.total_s) + ' s'),
      h('td', {}, num(row.speedup_vs_baseline)),
      h('td', {}, bioPct(row.scaling_efficiency_pct)),
      h('td', {}, bioPct(row.comm_share_pct)),
      h('td', {}, bioThru(row)),
      h('td', {}, bioPct(row.hbm_util_pct) + (row.fits_hbm ? ' · fits_hbm' : ' · OOM')),
      h('td', { class: 'l' }, bioSweepMarks(row, homeKey, homeVal)
        .map((lab) => h('span', { class: 'badge' }, lab))));
  });
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function bioCmpClass(cmp, homeModel) {
  const bits = [];
  if (cmp.fits_hbm === false) bits.push('oom');
  if (homeModel && cmp.model_id === homeModel) bits.push('home');
  return bits.join(' ') || null;
}
function bioCmpMarks(cmp) {
  const marks = [];
  if (cmp.domain) marks.push(String(cmp.domain));
  if (cmp.regime) marks.push(bioRegime(cmp.regime));
  if (cmp.structure) marks.push('结构');
  else if (cmp.structure === false) marks.push('编码器');
  if (cmp.seq_len != null) marks.push('L ' + bioIntText(cmp.seq_len));
  if (cmp.batch != null) marks.push('batch ' + bioIntText(cmp.batch));
  if (cmp.tp != null) marks.push('TP ' + bioIntText(cmp.tp));
  if (cmp.sp != null) marks.push('SP ' + bioIntText(cmp.sp));
  if (cmp.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (cmp.bound) marks.push(String(cmp.bound));
  if (cmp.total_s != null) marks.push('总延迟 ' + num(cmp.total_s) + ' s');
  if (cmp.throughput != null) marks.push('吞吐 ' + num(cmp.throughput));
  if (cmp.seq_per_s != null) marks.push(num(cmp.seq_per_s) + ' seq/s');
  if (cmp.residues_per_s != null) marks.push(num(cmp.residues_per_s) + ' residues/s');
  if (cmp.bp_per_s != null) marks.push(num(cmp.bp_per_s) + ' bp/s');
  if (cmp.hbm_need_gib != null) marks.push('HBM ' + num(cmp.hbm_need_gib) + ' GiB');
  const pt = cmp.point || {};
  if (pt.feasible) marks.push('可行');
  else if (pt.feasible === false) marks.push('不可行');
  if (pt.oom) marks.push('OOM');
  if (pt.hbm_util_pct != null) marks.push('HBM ' + bioPct(pt.hbm_util_pct));
  if (pt.sla_ok === false) marks.push('SLA 未过');
  return marks;
}
function bioCmpTable(rows, homeModel) {
  const list = bioList(rows);
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      ['模型', '领域', '长度', '总延迟', '吞吐', 'HBM', '瓶颈', '标记']
        .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '未启用蛋白质 / 基因组对比')))];
  }
  const body = list.map((cmp) => h('tr', { class: bioCmpClass(cmp, homeModel) },
    h('td', { class: 'l' }, cmp.model_id || '—'),
    h('td', {}, (cmp.domain || '—') + (cmp.regime ? (' · ' + bioRegime(cmp.regime)) : '')),
    h('td', {}, bioIntText(cmp.seq_len)),
    h('td', {}, num(cmp.total_s) + ' s'),
    h('td', {}, bioThru(cmp)),
    h('td', {}, cmp.fits_hbm ? 'fits_hbm' : 'OOM'),
    h('td', {}, cmp.bound || '—'),
    h('td', { class: 'l' }, bioCmpMarks(cmp).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    ['模型', '领域', '长度', '总延迟', '吞吐', 'HBM', '瓶颈', '标记']
      .map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function bioRecs(rows) {
  const list = bioList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.wall ? (' · ' + bioWall(rec.wall)) : '')
      + (rec.exponent == null ? '' : (' · 指数 ' + num(rec.exponent)))
      + (rec.seq_len == null ? '' : (' · L ' + bioIntText(rec.seq_len)))
      + (rec.tp == null ? '' : (' · TP ' + bioIntText(rec.tp)))
      + (rec.sp == null ? '' : (' · SP ' + bioIntText(rec.sp))))));
}
async function runInsightBio() {
  const v0 = S.ver;
  const lenEl = $('ins-bio-lengths');
  const tpEl = $('ins-bio-tp');
  const spEl = $('ins-bio-sp');
  const batEl = $('ins-bio-batches');
  const slaEl = $('ins-bio-sla');
  const cmpEl = $('ins-bio-compare');
  const modelsEl = $('ins-bio-models');
  const m = model();
  syncBioInputs();
  if (!bioIsBio(m)) {
    $('ins-bio-status').textContent = '错误：' + bioNoticeText(m);
    $('ins-bio-status').dataset.done = '1';
    return;
  }
  const lengths = bioReadInts(lenEl, 1, BIO_SEQ_MAX, 64);
  const tps = bioReadInts(tpEl, 1, BIO_TP_MAX, 64);
  const sps = bioReadInts(spEl, 1, BIO_SP_MAX, 64);
  const batches = bioReadInts(batEl, 1, BIO_SERVING_MAX, 64);
  const sla = bioReadOptFloat(slaEl, 0, BIO_LAT_MAX);
  const mode = cmpEl ? String(cmpEl.value || '') : '';
  let compare = null;
  let models = null;
  if (mode === 'default') compare = true;
  if (mode === 'custom') {
    models = bioReadModels(modelsEl);
    if (models === undefined || models === null) {
      $('ins-bio-status').textContent = '错误：自定义对比须填写 1 到 16 个模型 id';
      $('ins-bio-status').dataset.done = '1';
      return;
    }
  }
  if (lengths === undefined || tps === undefined || sps === undefined || batches === undefined
      || sla === undefined) {
    $('ins-bio-status').textContent = '错误：序列长度、TP、DAP / SP、batch 和 SLA 须合法';
    $('ins-bio-status').dataset.done = '1';
    return;
  }
  const sv = (S.sc && S.sc.serving) ? S.sc.serving : {};
  const layNow = (S.sc && S.sc.layout) ? S.sc.layout : {};
  const batch = Number.isInteger(sv.batch) && sv.batch >= 1 && sv.batch <= BIO_SERVING_MAX ? sv.batch : null;
  const tpNow = (m && m.is_pair) ? 1
    : (Number.isInteger(layNow.tp) && layNow.tp >= 1 && layNow.tp <= BIO_TP_MAX ? layNow.tp : null);
  const spNow = Number.isInteger(layNow.sp) && layNow.sp >= 1 && layNow.sp <= BIO_SP_MAX ? layNow.sp : null;
  const dtype = S.wiAct ? String(S.wiAct) : (S.wiW ? String(S.wiW) : null);
  $('ins-bio-status').textContent = '计算中（生物科学序列长度缩放）…';
  delete $('ins-bio-status').dataset.done;
  try {
    const r = await track(req('insight_bio', '/api/insight_bio', body({
      lengths: lengths, tp_grid: tps, sp_grid: sps, batches: batches,
      target_latency_s: sla, compare_models: models, compare: compare,
      batch_size: batch, tp: tpNow, sp: spNow, dtype: dtype,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const meta = r.model || {};
    const lay = r.layout || {};
    const scale = r.scaling_sweep || {};
    const recs = r.recommendations || sum.recommendations || [];
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—')
        + (r.bio ? ' · Bio-AI' : '')
        + (r.domain ? (' · ' + String(r.domain)) : '')
        + (r.regime ? (' · ' + bioRegime(r.regime)) : '')
        + (r.structure ? ' · 结构' : ''),
      (r.chip || '—') + ' · ' + bioIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + bioIntText(lay.tp) + ' PP' + bioIntText(lay.pp) + ' EP' + bioIntText(lay.ep)
        + ' DP' + bioIntText(lay.dp) + ' SP' + bioIntText(lay.sp),
      'batch ' + bioIntText(r.batch) + ' · L ' + bioIntText(r.seq_len)
        + (r.length == null ? '' : (' · length ' + bioIntText(r.length)))
        + ' · TP ' + bioIntText(r.tp)
        + ' · SP ' + bioIntText(r.sp)
        + (r.dtype ? (' · ' + String(r.dtype)) : '')
        + (r.recycles == null ? '' : (' · recycles ' + bioIntText(r.recycles)))
        + (r.diff_steps == null ? '' : (' · 扩散步 ' + bioIntText(r.diff_steps)))
        + (r.msa == null ? '' : (' · MSA ' + bioIntText(r.msa)))
        + (r.samples == null ? '' : (' · samples ' + bioIntText(r.samples))),
      (r.target_latency_s == null ? '延迟 SLA 不限' : ('延迟 SLA ' + num(r.target_latency_s) + ' s')),
      '长度网格 ' + bioJoin(r.lengths)
        + (r.seq_lens ? (' · seq_lens ' + bioJoin(r.seq_lens)) : '')
        + ' · TP 网格 ' + bioJoin(r.tp_grid)
        + ' · SP 网格 ' + bioJoin(r.sp_grid)
        + ' · batch 网格 ' + bioJoin(r.batches),
      r.compare_models == null ? '未对比模型' : ('对比 ' + bioJoin(r.compare_models)),
      '模型 params ' + bioIntText(meta.params)
        + (meta.params_B == null ? '' : (' · ' + num(meta.params_B) + ' B'))
        + ' · 层 ' + bioIntText(meta.n_layers)
        + ' · hidden ' + bioIntText(meta.hidden)
        + (meta.domain ? (' · ' + String(meta.domain)) : '')
        + (meta.regime ? (' · ' + bioRegime(meta.regime)) : '')
        + (meta.structure ? ' · 结构' : '')
        + (meta.act_fmt ? (' · act ' + String(meta.act_fmt)) : '')
        + (meta.w_fmt ? (' · w ' + String(meta.w_fmt)) : '')
        + ' · 发布 L ' + bioIntText(meta.native_seq_len)
        + ' · recycles ' + bioIntText(meta.native_recycles)
        + ' · 扩散步 ' + bioIntText(meta.native_diff_steps)
        + ' · MSA ' + bioIntText(meta.native_msa)
        + ' · samples ' + bioIntText(meta.native_samples)
        + (meta.max_seq == null ? '' : (' · max_seq ' + bioIntText(meta.max_seq))),
      '基线总延迟 ' + num(base.total_s) + ' s'
        + (base.feasible ? ' · 可行' : ' · 不可行')
        + (base.oom ? ' · OOM' : '')
        + (base.fits_hbm ? ' · fits_hbm' : ' · HBM 放不下'),
      '首先碰到 ' + bioWall(sum.first_wall),
      (r.empirical_scaling_exponent == null && sum.empirical_scaling_exponent == null)
        ? '无经验缩放指数'
        : ('经验指数 ' + bioExpText(
          r.empirical_scaling_exponent != null ? r.empirical_scaling_exponent : sum.empirical_scaling_exponent)),
      (r.max_fit_seq_len == null && sum.max_fit_seq_len == null)
        ? 'HBM 最长序列 —'
        : ('HBM 最长 ' + bioIntText(r.max_fit_seq_len != null ? r.max_fit_seq_len : sum.max_fit_seq_len)),
      (r.max_sla_seq_len == null && sum.max_sla_seq_len == null)
        ? '未设 SLA 长度上限'
        : ('SLA 最长 ' + bioIntText(r.max_sla_seq_len != null ? r.max_sla_seq_len : sum.max_sla_seq_len)),
      (r.best_tp == null && sum.best_tp == null)
        ? '最佳 TP —'
        : ('最佳 TP ' + bioIntText(r.best_tp != null ? r.best_tp : sum.best_tp)),
      (r.best_sp == null && sum.best_sp == null)
        ? '最佳 SP —'
        : ('最佳 SP ' + bioIntText(r.best_sp != null ? r.best_sp : sum.best_sp)),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after workload.seq_len / serving.batch / layout.tp / layout.sp replacement',
      '评估 ' + bioIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-bio-summary').textContent = bits.join(' · ');
    put($('ins-bio-recs'), bioRecs(recs));
    const maxFit = r.max_fit_seq_len != null ? r.max_fit_seq_len : sum.max_fit_seq_len;
    const maxSla = r.max_sla_seq_len != null ? r.max_sla_seq_len : sum.max_sla_seq_len;
    const emp = r.empirical_scaling_exponent != null ? r.empirical_scaling_exponent : sum.empirical_scaling_exponent;
    const bestTp = r.best_tp != null ? r.best_tp : sum.best_tp;
    const bestSp = r.best_sp != null ? r.best_sp : sum.best_sp;
    put($('ins-bio-kpis'),
      kpi('总延迟',
        num(base.total_s) + ' s',
        (base.total_ms == null ? '' : (num(base.total_ms) + ' ms · '))
          + 'batch ' + num(base.batch_ms) + ' ms'
          + (sum.baseline_total_s == null ? '' : (' · 摘要 ' + num(sum.baseline_total_s) + ' s'))
          + (r.target_latency_s == null ? '' : (' · SLA ≤ ' + num(r.target_latency_s) + ' s'))
          + (base.sla_ok === false ? ' · 基线未过 SLA' : ''),
        base.sla_ok === false ? 'warn' : ''),
      kpi('计算 / 访存 / 通信',
        bioPct(base.compute_share_pct) + ' / ' + bioPct(base.memory_share_pct)
          + ' / ' + bioPct(base.comm_share_pct),
        '计算 ' + num(base.compute_ms) + ' ms · 访存 ' + num(base.memory_ms) + ' ms'
          + ' · 通信 ' + num(base.comm_ms) + ' ms'
          + (base.arithmetic_intensity == null ? ''
            : (' · 算术强度 ' + num(base.arithmetic_intensity)))
          + (base.array_util == null ? '' : (' · 阵列利用率 ' + num(base.array_util)))
          + (base.bound ? (' · ' + String(base.bound)) : '')
          + (base.bound_kind ? (' · ' + bioKind(base.bound_kind)) : ''),
        ''),
      kpi('经验缩放指数',
        bioExpText(emp),
        (emp == null ? '长度扫描点不足' : '接近 2 为 O(L^2)，接近 3 为 O(L^3)')
          + (base.seq_len == null ? '' : (' · 基线 L ' + bioIntText(base.seq_len))),
        ''),
      kpi('HBM',
        num(base.hbm_need_gib) + ' GiB',
        (base.hbm_cap_gib == null ? '' : ('容量 ' + num(base.hbm_cap_gib) + ' GiB · '))
          + '利用率 ' + bioPct(base.hbm_util_pct)
          + (base.fits_hbm ? ' · fits_hbm' : ' · OOM')
          + (maxFit == null ? '' : (' · 最长 L ' + bioIntText(maxFit))),
        base.fits_hbm === false ? 'warn' : 'good'),
      kpi('吞吐',
        bioThru(base),
        (base.throughput == null ? '' : ('throughput ' + num(base.throughput)))
          + (base.seq_per_s == null ? '' : (' · ' + num(base.seq_per_s) + ' seq/s'))
          + (base.residues_per_s == null ? '' : (' · ' + num(base.residues_per_s) + ' residues/s'))
          + (base.bp_per_s == null ? '' : (' · ' + num(base.bp_per_s) + ' bp/s'))
          + (base.windows_per_s == null ? '' : (' · ' + num(base.windows_per_s) + ' windows/s'))
          + (base.tokens_per_s == null ? '' : (' · ' + num(base.tokens_per_s) + ' tok/s'))
          + ' · token ' + bioIntText(base.tokens)
          + (base.unit ? (' · ' + String(base.unit)) : ''),
        ''),
      kpi('主导瓶颈',
        bioWall(sum.first_wall),
        (maxSla == null ? '未设延迟 SLA' : ('SLA 最长 L ' + bioIntText(maxSla)))
          + (bestTp == null ? ' · 最佳 TP —' : (' · 最佳 TP ' + bioIntText(bestTp)))
          + (bestSp == null ? ' · 最佳 SP —' : (' · 最佳 SP ' + bioIntText(bestSp)))
          + (base.forward_ms == null ? '' : (' · 前向 ' + num(base.forward_ms) + ' ms'))
          + (base.per_card == null ? '' : (' · 每卡 ' + num(base.per_card)))
          + (base.tflop_per_request == null ? '' : (' · ' + num(base.tflop_per_request) + ' TFLOP'))
          + (base.atoms == null ? '' : (' · 原子 ' + bioIntText(base.atoms)))
          + (base.kmer == null ? '' : (' · ' + bioIntText(base.kmer) + '-mer'))
          + (base.bp_per_window == null ? '' : (' · ' + bioIntText(base.bp_per_window) + ' bp/窗'))
          + (base.new_bp_per_window == null ? '' : (' · 新 bp ' + bioIntText(base.new_bp_per_window)))
          + (base.recycles == null ? '' : (' · recycles ' + bioIntText(base.recycles)))
          + (base.diff_steps == null ? '' : (' · 扩散步 ' + bioIntText(base.diff_steps)))
          + (base.msa == null ? '' : (' · MSA ' + bioIntText(base.msa)))
          + (base.samples == null ? '' : (' · samples ' + bioIntText(base.samples)))
          + (base.length == null ? '' : (' · length ' + bioIntText(base.length)))
          + (base.batch == null ? '' : (' · batch ' + bioIntText(base.batch)))
          + (base.tp == null ? '' : (' · TP ' + bioIntText(base.tp)))
          + (base.sp == null ? '' : (' · SP ' + bioIntText(base.sp)))
          + (base.error ? (' · ' + String(base.error)) : ''),
        sum.first_wall && sum.first_wall !== 'compute' ? 'warn' : ''));
    const lenRows = r.length_sweep || scale.length;
    const tpRows = r.tp_sweep || scale.tp;
    const spRows = r.sp_sweep || scale.sp;
    const batRows = r.batch_sweep || scale.batch;
    put($('ins-bio-chart'), bioLenChart(lenRows, r.seq_len, maxFit));
    put($('ins-bio-tbl'), bioLenTable(lenRows, r.seq_len));
    put($('ins-bio-tp-tbl'), bioScaleTable(tpRows, 'tp', r.tp, 'TP'));
    put($('ins-bio-sp-tbl'), bioScaleTable(spRows, 'sp', r.sp, 'DAP / SP'));
    put($('ins-bio-batch-tbl'), bioScaleTable(batRows, 'batch', r.batch, 'batch'));
    put($('ins-bio-cmp'), bioCmpTable(r.model_comparison, r.model_id));
    $('ins-bio-status').textContent = '完成 · ' + (r.model_id || '—')
      + (base.total_s == null ? '' : (' · 延迟 ' + num(base.total_s) + ' s'))
      + (emp == null ? '' : (' · 指数 ' + num(emp)))
      + (maxFit == null ? '' : (' · HBM 最长 ' + bioIntText(maxFit)))
      + staleTag(v0);
    $('ins-bio-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-bio-status').textContent = '错误：' + bioErrText(raw);
    $('ins-bio-status').dataset.done = '1';
  }
}

/* 0.580: Hardware spec sensitivity and operator roofline (/api/insight_roofline, core/roofline_insight.py).
   Text goes through h() / textContent. The insight_roofline channel aborts the previous run. */
const RF_SERVING_MAX = 16777216;
const RF_TP_MAX = 64;
const RF_MULT_MAX = 16;
const RF_LIST_MAX = 16;
const RF_DEFAULT_MODEL = 'qwen3-32b';
const RF_MULT_DEFAULT = [0.5, 1, 1.5, 2, 4];
function rfIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function rfList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function rfJoin(xs) {
  const list = rfList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function rfPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function rfNum(v, unit) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return unit ? (num(v) + ' ' + unit) : num(v);
}
function rfAxis(axis) {
  const key = String(axis || '');
  if (key === 'compute') return '算力';
  if (key === 'hbm_bw') return 'HBM 带宽';
  if (key === 'interconnect') return '互连';
  if (key === 'vector') return '向量 / SFU';
  if (key === 'sram') return '片上 SRAM';
  return key || '—';
}
function rfBottleneck(kind) {
  const key = String(kind || '');
  if (key === 'compute') return '计算';
  if (key === 'HBM-BW') return 'HBM 带宽';
  if (key === 'vector') return '向量';
  if (key === 'comm') return '通信';
  if (key === 'overhead') return '开销';
  if (key === 'OOM') return 'OOM';
  return key || '—';
}
function rfRegime(regime) {
  const key = String(regime || '');
  if (key === 'compute') return '计算';
  if (key === 'memory') return '访存';
  if (key === 'vector') return '向量';
  if (key === 'comm') return '通信';
  if (key === 'overhead') return '开销';
  return key || '—';
}
function rfSat(flag) {
  if (flag === true) return '饱和';
  if (flag === false) return '未饱和';
  return '—';
}
function rfIsLlm(m) {
  if (!m) return false;
  const d = String(m.domain || '');
  if (d !== 'llm' && d !== 'vlm') return false;
  if (m.kv_cache === false) return false;
  return true;
}
function rfErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0 || s.indexOf('roofline insight needs') >= 0
      || s.indexOf('domain') >= 0) {
    return 'Roofline 洞察需要自回归 LLM / VLM。请切换到带 KV cache 的模型，不要使用 gen / ASR / TTS / 蛋白质模型。';
  }
  if (s.indexOf('unknown chip') >= 0 || s.indexOf('chip must') >= 0) {
    return '芯片须为已知芯片 id。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请提高 TP，降低 batch / 上下文，或换更大 HBM。';
  }
  if (s.indexOf('multipliers') >= 0 || s.indexOf('multiplier') >= 0) {
    return '规格倍率须为 1 到 16 个正有限数，且不超过 16。';
  }
  if (s.indexOf('axes') >= 0 || s.indexOf('axis') >= 0) {
    return '硬件轴须为 compute、hbm_bw、interconnect、vector 或 sram。';
  }
  if (s.indexOf('tp') >= 0) {
    return 'TP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('dtype') >= 0) {
    return 'dtype 须为 bf16、fp16、fp8、int8、int4、nvfp4 或 mxfp4。';
  }
  if (s.indexOf('batch_size') >= 0 || s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return '输出长度须为正整数。';
  }
  return s;
}
function rfReadMults(el) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > RF_LIST_MAX) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || !(n > 0) || n > RF_MULT_MAX) return undefined;
    out.push(n);
  }
  return out;
}
function rfNoticeText(m) {
  if (rfIsLlm(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非自回归';
  return name + ' 是 ' + dom + ' 模型，不是自回归 LLM / VLM。Roofline 洞察需要带 KV cache 的 LLM / VLM。可一键切换到默认模型 '
    + RF_DEFAULT_MODEL + '，或手动选择其他自回归模型后再运行。';
}
function syncRooflineInputs() {
  const notice = $('ins-rf-notice');
  const swEl = $('ins-rf-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = rfNoticeText(m);
  if (swEl) swEl.hidden = rfIsLlm(m);
  const multEl = $('ins-rf-mult');
  if (multEl && !multEl.dataset.touched && !String(multEl.value || '').trim()) {
    multEl.value = RF_MULT_DEFAULT.join(', ');
  }
}
function rfSwitchDefault() {
  if (!S.byId || !S.byId[RF_DEFAULT_MODEL]) {
    $('ins-rf-status').textContent = '错误：目录中没有默认模型 ' + RF_DEFAULT_MODEL;
    $('ins-rf-status').dataset.done = '1';
    return;
  }
  setModel(RF_DEFAULT_MODEL);
  syncRooflineInputs();
  $('ins-rf-status').textContent = '已切换到 ' + RF_DEFAULT_MODEL + '，可运行微架构规格灵敏度与算子 Roofline';
  $('ins-rf-status').dataset.done = '1';
}
function rfPhaseMarks(ph) {
  const marks = [];
  if (!ph) return marks;
  if (ph.latency_s != null) marks.push('延迟 ' + num(ph.latency_s) + ' s');
  if (ph.latency_ms != null) marks.push(num(ph.latency_ms) + ' ms');
  if (ph.ttft_s != null) marks.push('TTFT ' + num(ph.ttft_s) + ' s');
  if (ph.tpot_ms != null) marks.push('TPOT ' + num(ph.tpot_ms) + ' ms');
  if (ph.tok_per_s != null) marks.push(num(ph.tok_per_s) + ' tok/s');
  if (ph.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (ph.bound) marks.push(String(ph.bound));
  if (ph.bound_regime) marks.push(rfRegime(ph.bound_regime));
  if (ph.dominant_bottleneck) marks.push(rfBottleneck(ph.dominant_bottleneck));
  if (ph.flops != null) marks.push(num(ph.flops) + ' FLOP');
  if (ph.dram_bytes != null) marks.push(num(ph.dram_bytes) + ' B');
  if (ph.arithmetic_intensity != null) marks.push('算术强度 ' + num(ph.arithmetic_intensity));
  if (ph.achieved_tflops != null) marks.push(num(ph.achieved_tflops) + ' TFLOPs');
  if (ph.hbm_bw_util_pct != null) marks.push('HBM BW ' + rfPct(ph.hbm_bw_util_pct));
  if (ph.hbm_need_gib != null) marks.push('HBM 需求 ' + num(ph.hbm_need_gib) + ' GiB');
  if (ph.hbm_cap_gib != null) marks.push('HBM 容量 ' + num(ph.hbm_cap_gib) + ' GiB');
  if (ph.error) marks.push(String(ph.error));
  const warns = rfList(ph.warnings);
  if (warns.length) marks.push(warns.map((w) => String(w)).join(' / '));
  return marks;
}
function rfHwMarks(hw) {
  const marks = [];
  if (!hw) return marks;
  if (hw.chip) marks.push(String(hw.chip));
  if (hw.freq_ghz != null) marks.push(num(hw.freq_ghz) + ' GHz');
  if (hw.peak_bf16_tflops != null) marks.push('BF16 ' + num(hw.peak_bf16_tflops) + ' TFLOPs');
  if (hw.peak_dtype_tflops != null) marks.push('dtype 峰值 ' + num(hw.peak_dtype_tflops) + ' TFLOPs');
  if (hw.dtype) marks.push(String(hw.dtype));
  if (hw.hbm_GBps != null) marks.push('HBM ' + num(hw.hbm_GBps) + ' GB/s');
  if (hw.hbm_raw_GBps != null) marks.push('HBM 原始 ' + num(hw.hbm_raw_GBps) + ' GB/s');
  if (hw.mem_id) marks.push(String(hw.mem_id));
  if (hw.link_GBps != null) marks.push('互连 ' + num(hw.link_GBps) + ' GB/s');
  if (hw.vector_lanes != null) marks.push('向量通道 ' + rfIntText(hw.vector_lanes));
  if (hw.vector_gops != null) marks.push(num(hw.vector_gops) + ' GOPS');
  if (hw.sfu_per_cycle != null) marks.push('SFU ' + num(hw.sfu_per_cycle) + '/cycle');
  if (hw.sram_mib != null) marks.push('SRAM ' + num(hw.sram_mib) + ' MiB');
  if (hw.sram_port_Bpc != null) marks.push('SRAM 端口 ' + num(hw.sram_port_Bpc) + ' B/cycle');
  if (hw.sram_port_GBps != null) marks.push('SRAM ' + num(hw.sram_port_GBps) + ' GB/s');
  if (hw.ridge_flop_per_byte != null) marks.push('ridge ' + num(hw.ridge_flop_per_byte) + ' FLOP/B');
  return marks;
}
function rfRankClass(row) {
  const bits = [];
  if (!row) return null;
  if (row.rank === 1) bits.push('top');
  if (row.saturated) bits.push('sat');
  return bits.join(' ') || null;
}
function rfRankMarks(row) {
  const marks = [];
  if (!row) return marks;
  if (row.rank != null) marks.push('#' + rfIntText(row.rank));
  if (row.axis) marks.push(rfAxis(row.axis));
  if (row.speedup_at_2x != null) marks.push('2x ' + num(row.speedup_at_2x));
  if (row.speedup_at_4x != null) marks.push('4x ' + num(row.speedup_at_4x));
  if (row.elasticity != null) marks.push('弹性 ' + num(row.elasticity));
  if (row.saturated === true) marks.push('饱和');
  else if (row.saturated === false) marks.push('未饱和');
  if (row.score != null) marks.push('得分 ' + num(row.score));
  if (row.rank === 1) marks.push('Top-1');
  return marks;
}
function rfRankTable(rows, title) {
  const list = rfList(rows);
  const head = ['排名', '硬件轴', '2x 加速', '4x 加速', '弹性', '饱和', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 1 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无' + (title || '升级') + '排序')))];
  }
  const body = list.map((row) => h('tr', { class: rfRankClass(row) },
    h('td', {}, rfIntText(row.rank)),
    h('td', { class: 'l' }, rfAxis(row.axis)),
    h('td', {}, num(row.speedup_at_2x)),
    h('td', {}, num(row.speedup_at_4x)),
    h('td', {}, num(row.elasticity)),
    h('td', {}, rfSat(row.saturated)),
    h('td', { class: 'l' }, rfRankMarks(row).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 1 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function rfCoMarks(syn) {
  const marks = [];
  if (!syn) return marks;
  if (syn.axis_a) marks.push(rfAxis(syn.axis_a));
  if (syn.axis_b) marks.push(rfAxis(syn.axis_b));
  if (syn.speedup_a != null) marks.push('A ' + num(syn.speedup_a));
  if (syn.speedup_b != null) marks.push('B ' + num(syn.speedup_b));
  if (syn.speedup_both != null) marks.push('同时 ' + num(syn.speedup_both));
  if (syn.additive_speedup != null) marks.push('可加 ' + num(syn.additive_speedup));
  if (syn.synergy != null) marks.push('协同 ' + num(syn.synergy));
  if (syn.super_additive) marks.push('超加性');
  else if (syn.super_additive === false) marks.push('接近可加');
  return marks;
}
function rfCoTable(co) {
  const head = ['阶段', '轴 A 2x', '轴 B 2x', '同时 2x', '可加预期', '协同余量', '标记'];
  if (!co) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 7 }, '无协同放大结果')))];
  }
  const axes = rfList(co.axes);
  const rows = [
    ['Prefill', co.prefill],
    ['Decode', co.decode],
  ];
  const body = rows.map((pair) => {
    const syn = pair[1] || {};
    return h('tr', { class: syn.super_additive ? 'top' : null },
      h('td', { class: 'l' }, pair[0]
        + (axes.length ? (' · ' + rfJoin(axes.map((a) => rfAxis(a)))) : '')
        + (co.multiplier == null ? '' : (' · ' + num(co.multiplier) + 'x'))),
      h('td', {}, num(syn.speedup_a)),
      h('td', {}, num(syn.speedup_b)),
      h('td', {}, num(syn.speedup_both)),
      h('td', {}, num(syn.additive_speedup)),
      h('td', {}, num(syn.synergy)),
      h('td', { class: 'l' }, rfCoMarks(syn).map((lab) => h('span', { class: 'badge' }, lab))));
  });
  const alone = co.alone || {};
  const both = co.both || {};
  axes.forEach((axis) => {
    const one = alone[axis] || {};
    body.push(h('tr', {},
      h('td', { class: 'l' }, '单独 ' + rfAxis(axis)),
      h('td', {}, 'Prefill ' + num(one.prefill_speedup)),
      h('td', {}, 'Decode ' + num(one.decode_speedup)),
      h('td', {}, '—'),
      h('td', {}, '—'),
      h('td', {}, '—'),
      h('td', { class: 'l' }, [
        one.prefill_speedup == null ? null : h('span', { class: 'badge' }, 'Prefill ' + num(one.prefill_speedup)),
        one.decode_speedup == null ? null : h('span', { class: 'badge' }, 'Decode ' + num(one.decode_speedup)),
      ])));
  });
  body.push(h('tr', { class: 'top' },
    h('td', { class: 'l' }, '同时放大'),
    h('td', {}, 'Prefill ' + num(both.prefill_speedup)),
    h('td', {}, 'Decode ' + num(both.decode_speedup)),
    h('td', {}, '—'),
    h('td', {}, '—'),
    h('td', {}, '—'),
    h('td', { class: 'l' }, [
      both.prefill_speedup == null ? null : h('span', { class: 'badge' }, 'Prefill ' + num(both.prefill_speedup)),
      both.decode_speedup == null ? null : h('span', { class: 'badge' }, 'Decode ' + num(both.decode_speedup)),
    ])));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 6 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function rfSensClass(sw) {
  const bits = [];
  if (!sw) return null;
  if (sw.saturated) bits.push('sat');
  return bits.join(' ') || null;
}
function rfSensMarks(sw) {
  const marks = [];
  if (!sw) return marks;
  if (sw.axis) marks.push(rfAxis(sw.axis));
  if (sw.prefill_elasticity != null) marks.push('Prefill 弹性 ' + num(sw.prefill_elasticity));
  if (sw.decode_elasticity != null) marks.push('Decode 弹性 ' + num(sw.decode_elasticity));
  if (sw.elasticity_from != null) marks.push('从 ' + num(sw.elasticity_from) + 'x');
  if (sw.elasticity_to != null) marks.push('到 ' + num(sw.elasticity_to) + 'x');
  if (sw.prefill_speedup_at_2x != null) marks.push('Prefill 2x ' + num(sw.prefill_speedup_at_2x));
  if (sw.decode_speedup_at_2x != null) marks.push('Decode 2x ' + num(sw.decode_speedup_at_2x));
  if (sw.prefill_speedup_at_4x != null) marks.push('Prefill 4x ' + num(sw.prefill_speedup_at_4x));
  if (sw.decode_speedup_at_4x != null) marks.push('Decode 4x ' + num(sw.decode_speedup_at_4x));
  if (sw.speedup_at_2x != null) marks.push('综合 2x ' + num(sw.speedup_at_2x));
  if (sw.speedup_at_4x != null) marks.push('综合 4x ' + num(sw.speedup_at_4x));
  if (sw.prefill_saturated === true) marks.push('Prefill 饱和');
  if (sw.decode_saturated === true) marks.push('Decode 饱和');
  if (sw.saturated === true) marks.push('综合饱和');
  const pts = rfList(sw.points);
  if (pts.length) marks.push(pts.length + ' 个倍率点');
  return marks;
}
function rfPointMarks(pt) {
  const marks = [];
  if (!pt) return marks;
  if (pt.multiplier != null) marks.push(num(pt.multiplier) + 'x');
  if (pt.prefill_s != null) marks.push('Prefill ' + num(pt.prefill_s) + ' s');
  if (pt.decode_s != null) marks.push('Decode ' + num(pt.decode_s) + ' s');
  if (pt.prefill_ms != null) marks.push('Prefill ' + num(pt.prefill_ms) + ' ms');
  if (pt.decode_ms != null) marks.push('Decode ' + num(pt.decode_ms) + ' ms');
  if (pt.prefill_speedup != null) marks.push('Prefill 加速 ' + num(pt.prefill_speedup));
  if (pt.decode_speedup != null) marks.push('Decode 加速 ' + num(pt.decode_speedup));
  if (pt.prefill_bound) marks.push('Prefill ' + String(pt.prefill_bound));
  if (pt.decode_bound) marks.push('Decode ' + String(pt.decode_bound));
  if (pt.fits_hbm) marks.push('fits_hbm');
  else marks.push('HBM 放不下');
  if (pt.error) marks.push(String(pt.error));
  return marks;
}
function rfSensTable(rows) {
  const list = rfList(rows);
  const head = ['硬件轴', 'Prefill 2x / 4x', 'Decode 2x / 4x', '弹性', '饱和', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 6 }, '无规格灵敏度扫描')))];
  }
  const body = [];
  list.forEach((sw) => {
    body.push(h('tr', { class: rfSensClass(sw) },
      h('td', { class: 'l' }, rfAxis(sw.axis)),
      h('td', {}, num(sw.prefill_speedup_at_2x) + ' / ' + num(sw.prefill_speedup_at_4x)),
      h('td', {}, num(sw.decode_speedup_at_2x) + ' / ' + num(sw.decode_speedup_at_4x)),
      h('td', {}, 'P ' + num(sw.prefill_elasticity) + ' · D ' + num(sw.decode_elasticity)),
      h('td', {}, rfSat(sw.saturated)
        + (sw.prefill_saturated === true ? ' · Prefill' : '')
        + (sw.decode_saturated === true ? ' · Decode' : '')),
      h('td', { class: 'l' }, rfSensMarks(sw).map((lab) => h('span', { class: 'badge' }, lab)))));
    rfList(sw.points).forEach((pt) => {
      body.push(h('tr', { class: pt.multiplier === 1 ? 'base' : (pt.fits_hbm === false ? 'oom' : null) },
        h('td', { class: 'l' }, rfAxis(sw.axis) + ' · ' + num(pt.multiplier) + 'x'),
        h('td', {}, num(pt.prefill_ms) + ' ms · ' + num(pt.prefill_speedup) + 'x'),
        h('td', {}, num(pt.decode_ms) + ' ms · ' + num(pt.decode_speedup) + 'x'),
        h('td', {}, (pt.prefill_bound || '—') + ' / ' + (pt.decode_bound || '—')),
        h('td', {}, pt.fits_hbm ? 'fits_hbm' : 'OOM'),
        h('td', { class: 'l' }, rfPointMarks(pt).map((lab) => h('span', { class: 'badge' }, lab)))));
    });
  });
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 5 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function rfStageTable(rows) {
  const list = rfList(rows);
  const head = ['Stage', '延迟', '份额', 'FLOPs', '字节', '算术强度', '约束域', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无 stage 拆分')))];
  }
  const body = list.map((st) => h('tr', {},
    h('td', { class: 'l' }, 'S' + rfIntText(st.index)
      + (rfList(st.layers).length ? (' · L' + rfJoin(st.layers)) : '')),
    h('td', {}, num(st.latency_ms) + ' ms'),
    h('td', {}, rfPct(st.share_pct)),
    h('td', {}, num(st.flops)),
    h('td', {}, num(st.bytes)),
    h('td', {}, num(st.arithmetic_intensity)),
    h('td', {}, (st.bound || '—') + (st.bound_regime ? (' · ' + rfRegime(st.bound_regime)) : '')),
    h('td', { class: 'l' }, [
      st.t_compute_ms == null ? null : h('span', { class: 'badge' }, '计算 ' + num(st.t_compute_ms) + ' ms'),
      st.t_dram_ms == null ? null : h('span', { class: 'badge' }, 'DRAM ' + num(st.t_dram_ms) + ' ms'),
      st.t_vector_ms == null ? null : h('span', { class: 'badge' }, '向量 ' + num(st.t_vector_ms) + ' ms'),
      st.t_link_ms == null ? null : h('span', { class: 'badge' }, '互连 ' + num(st.t_link_ms) + ' ms'),
      st.t_sync_ms == null ? null : h('span', { class: 'badge' }, '同步 ' + num(st.t_sync_ms) + ' ms'),
    ])));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function rfOpTable(rows) {
  const list = rfList(rows);
  const head = ['算子', '延迟', '份额', 'FLOPs', '字节', '算术强度', '约束域', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无算子 Roofline 拆分')))];
  }
  const body = list.map((op) => h('tr', {},
    h('td', { class: 'l' }, op.name || '—'),
    h('td', {}, num(op.latency_ms) + ' ms'),
    h('td', {}, rfPct(op.share_pct)),
    h('td', {}, num(op.flops)),
    h('td', {}, num(op.bytes)),
    h('td', {}, num(op.arithmetic_intensity)),
    h('td', {}, rfRegime(op.bound_regime)),
    h('td', { class: 'l' }, [
      op.kind ? h('span', { class: 'badge' }, String(op.kind)) : null,
      op.count == null ? null : h('span', { class: 'badge' }, '×' + rfIntText(op.count)),
    ])));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function rfRecs(rows) {
  const list = rfList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无选型建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.axis ? (' · ' + rfAxis(rec.axis)) : '')
      + (rfList(rec.axes).length ? (' · ' + rfJoin(rfList(rec.axes).map((a) => rfAxis(a)))) : ''))));
}
async function runInsightRoofline() {
  const v0 = S.ver;
  const multEl = $('ins-rf-mult');
  const m = model();
  syncRooflineInputs();
  if (!rfIsLlm(m)) {
    $('ins-rf-status').textContent = '错误：' + rfNoticeText(m);
    $('ins-rf-status').dataset.done = '1';
    return;
  }
  const multipliers = rfReadMults(multEl);
  if (multipliers === undefined) {
    $('ins-rf-status').textContent = '错误：规格倍率须为 1 到 16 个正有限数，且不超过 16';
    $('ins-rf-status').dataset.done = '1';
    return;
  }
  const sv = (S.sc && S.sc.serving) ? S.sc.serving : {};
  const layNow = (S.sc && S.sc.layout) ? S.sc.layout : {};
  const batch = Number.isInteger(sv.batch) && sv.batch >= 1 && sv.batch <= RF_SERVING_MAX ? sv.batch : null;
  const prompt = Number.isInteger(sv.prompt) && sv.prompt >= 1 ? sv.prompt
    : (Number.isInteger(sv.ctx) && sv.ctx >= 1 ? sv.ctx : null);
  const gen = Number.isInteger(sv.out_len) && sv.out_len >= 1 && sv.out_len <= RF_SERVING_MAX ? sv.out_len : null;
  const tpNow = Number.isInteger(layNow.tp) && layNow.tp >= 1 && layNow.tp <= RF_TP_MAX ? layNow.tp : null;
  const dtype = S.wiW ? String(S.wiW) : null;
  const chip = S.preset ? String(S.preset) : null;
  $('ins-rf-status').textContent = '计算中（微架构规格灵敏度与算子 Roofline）…';
  delete $('ins-rf-status').dataset.done;
  try {
    const r = await track(req('insight_roofline', '/api/insight_roofline', body({
      multipliers: multipliers, chip: chip, dtype: dtype, tp: tpNow,
      batch: batch, prompt_len: prompt, gen_len: gen,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const hw = base.hardware || {};
    const lay = r.layout || {};
    const rank = r.upgrade_ranking || {};
    const co = r.co_scaling || null;
    const ops = r.operators || {};
    const pre = base.prefill || {};
    const dec = base.decode || {};
    const opPre = ops.prefill || {};
    const opDec = ops.decode || {};
    const recs = r.recommendations || sum.recommendations || [];
    const topP = sum.top_prefill_axis || ((rank.prefill && rank.prefill[0]) ? rank.prefill[0].axis : null);
    const topD = sum.top_decode_axis || ((rank.decode && rank.decode[0]) ? rank.decode[0].axis : null);
    const topC = sum.top_combined_axis || ((rank.combined && rank.combined[0]) ? rank.combined[0].axis : null);
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.roofline ? ' · Roofline' : ''),
      (r.chip || '—') + ' · ' + rfIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + rfIntText(lay.tp) + ' PP' + rfIntText(lay.pp) + ' EP' + rfIntText(lay.ep)
        + ' DP' + rfIntText(lay.dp),
      'batch ' + rfIntText(r.batch) + ' · prompt ' + rfIntText(r.prompt_len)
        + (r.prompt == null ? '' : (' · prompt ' + rfIntText(r.prompt)))
        + ' · gen ' + rfIntText(r.gen_len)
        + (r.output_len == null ? '' : (' · output_len ' + rfIntText(r.output_len)))
        + (r.out_len == null ? '' : (' · out_len ' + rfIntText(r.out_len)))
        + ' · ctx ' + rfIntText(r.ctx)
        + (r.dtype ? (' · ' + String(r.dtype)) : '')
        + ' · TP ' + rfIntText(r.tp),
      '倍率 ' + rfJoin(r.multipliers) + ' · 轴 ' + rfJoin(r.axes),
      'ridge ' + num(base.ridge_flop_per_byte) + ' FLOP/B'
        + (base.peak_dtype_tflops == null ? '' : (' · 峰值 ' + num(base.peak_dtype_tflops) + ' TFLOPs')),
      'Prefill TTFT ' + num(base.ttft_s) + ' s'
        + (base.ttft_ms == null ? '' : (' · ' + num(base.ttft_ms) + ' ms'))
        + ' · ' + rfBottleneck(base.prefill_bottleneck)
        + (base.prefill_bound ? (' · ' + String(base.prefill_bound)) : ''),
      'Decode TPOT ' + num(base.tpot_ms) + ' ms'
        + (base.tpot_s == null ? '' : (' · ' + num(base.tpot_s) + ' s'))
        + ' · ' + rfBottleneck(base.decode_bottleneck)
        + (base.decode_bound ? (' · ' + String(base.decode_bound)) : ''),
      '达到 Prefill ' + num(base.prefill_achieved_tflops) + ' TFLOPs · Decode '
        + num(base.decode_achieved_tflops) + ' TFLOPs'
        + ' · HBM BW Prefill ' + rfPct(base.prefill_hbm_bw_util_pct)
        + ' · Decode ' + rfPct(base.decode_hbm_bw_util_pct),
      '算术强度 Prefill ' + num(base.prefill_arithmetic_intensity)
        + ' · Decode ' + num(base.decode_arithmetic_intensity),
      (base.fits_hbm ? 'fits_hbm' : 'HBM 放不下')
        + ' · HBM ' + num(base.hbm_need_gib) + ' / ' + num(base.hbm_cap_gib) + ' GiB'
        + ' · ' + num(base.tok_per_s) + ' tok/s'
        + (base.tok_per_s_per_chip == null ? '' : (' · ' + num(base.tok_per_s_per_chip) + ' tok/s/chip')),
      'Top-1 Prefill ' + rfAxis(topP) + ' · Decode ' + rfAxis(topD) + ' · 综合 ' + rfAxis(topC),
      rank.question ? String(rank.question) : '',
      (hw.chip ? ('硬件 ' + String(hw.chip)) : '')
        + (hw.hbm_GBps == null ? '' : (' · HBM ' + num(hw.hbm_GBps) + ' GB/s'))
        + (hw.peak_dtype_tflops == null ? '' : (' · 峰值 ' + num(hw.peak_dtype_tflops) + ' TFLOPs')),
      'Prefill ' + rfBottleneck(pre.dominant_bottleneck)
        + (pre.bound ? (' · ' + String(pre.bound)) : '')
        + (pre.arithmetic_intensity == null ? '' : (' · 强度 ' + num(pre.arithmetic_intensity))),
      'Decode ' + rfBottleneck(dec.dominant_bottleneck)
        + (dec.bound ? (' · ' + String(dec.bound)) : '')
        + (dec.arithmetic_intensity == null ? '' : (' · 强度 ' + num(dec.arithmetic_intensity))),
      opPre.bound ? ('Prefill 算子 bound ' + String(opPre.bound)
        + (opPre.bound_regime ? (' · ' + rfRegime(opPre.bound_regime)) : '')) : '',
      opDec.bound ? ('Decode 算子 bound ' + String(opDec.bound)
        + (opDec.bound_regime ? (' · ' + rfRegime(opDec.bound_regime)) : '')) : '',
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after hardware-axis replacement',
      '评估 ' + rfIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-rf-summary').textContent = bits.join(' · ');
    put($('ins-rf-recs'), rfRecs(recs));
    put($('ins-rf-kpis'),
      kpi('芯片 ridge 点',
        num(base.ridge_flop_per_byte) + ' FLOP/B',
        (hw.peak_dtype_tflops == null ? '' : (num(hw.peak_dtype_tflops) + ' TFLOPs · '))
          + (hw.hbm_GBps == null ? '' : ('HBM ' + num(hw.hbm_GBps) + ' GB/s'))
          + (hw.dtype ? (' · ' + String(hw.dtype)) : '')
          + (sum.ridge_flop_per_byte == null ? '' : (' · 摘要 ' + num(sum.ridge_flop_per_byte))),
        ''),
      kpi('Prefill TTFT',
        num(base.ttft_ms) + ' ms',
        (base.ttft_s == null ? '' : (num(base.ttft_s) + ' s · '))
          + rfBottleneck(base.prefill_bottleneck || sum.prefill_bottleneck)
          + (pre.arithmetic_intensity == null ? '' : (' · 强度 ' + num(pre.arithmetic_intensity)))
          + (pre.tok_per_s == null ? '' : (' · ' + num(pre.tok_per_s) + ' tok/s')),
        ''),
      kpi('Decode TPOT',
        num(base.tpot_ms) + ' ms',
        rfBottleneck(base.decode_bottleneck || sum.decode_bottleneck)
          + (dec.arithmetic_intensity == null ? '' : (' · 强度 ' + num(dec.arithmetic_intensity)))
          + (base.tok_per_s == null ? '' : (' · ' + num(base.tok_per_s) + ' tok/s')),
        ''),
      kpi('达到算力 / HBM BW',
        num(base.prefill_achieved_tflops) + ' / ' + num(base.decode_achieved_tflops) + ' TFLOPs',
        'Prefill BW ' + rfPct(base.prefill_hbm_bw_util_pct)
          + ' · Decode BW ' + rfPct(base.decode_hbm_bw_util_pct)
          + (pre.achieved_tflops == null ? '' : (' · Prefill ' + num(pre.achieved_tflops)))
          + (dec.hbm_bw_util_pct == null ? '' : (' · Decode ' + rfPct(dec.hbm_bw_util_pct))),
        ''),
      kpi('HBM',
        base.fits_hbm ? 'fits_hbm' : 'OOM',
        num(base.hbm_need_gib) + ' / ' + num(base.hbm_cap_gib) + ' GiB'
          + (pre.fits_hbm === false || dec.fits_hbm === false ? ' · 阶段放不下' : ''),
        base.fits_hbm === false ? 'warn' : 'good'),
      kpi('Top-1 升级',
        rfAxis(topC),
        'Prefill ' + rfAxis(topP) + ' · Decode ' + rfAxis(topD)
          + (co && co.axes ? (' · 协同 ' + rfJoin(rfList(co.axes).map((a) => rfAxis(a)))) : ''),
        ''));
    put($('ins-rf-rank-p'), rfRankTable(rank.prefill, 'Prefill'));
    put($('ins-rf-rank-d'), rfRankTable(rank.decode, 'Decode'));
    put($('ins-rf-rank-c'), rfRankTable(rank.combined, '综合'));
    put($('ins-rf-co'), rfCoTable(co));
    put($('ins-rf-sens'), rfSensTable(r.sensitivity));
    put($('ins-rf-pre-st'), rfStageTable(opPre.stages || pre.stages));
    put($('ins-rf-pre-op'), rfOpTable(opPre.operators || pre.operators));
    put($('ins-rf-dec-st'), rfStageTable(opDec.stages || dec.stages));
    put($('ins-rf-dec-op'), rfOpTable(opDec.operators || dec.operators));
    $('ins-rf-status').textContent = '完成 · ' + (r.model_id || '—')
      + (base.ttft_ms == null ? '' : (' · TTFT ' + num(base.ttft_ms) + ' ms'))
      + (base.tpot_ms == null ? '' : (' · TPOT ' + num(base.tpot_ms) + ' ms'))
      + (topC ? (' · Top-1 ' + rfAxis(topC)) : '')
      + staleTag(v0);
    $('ins-rf-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-rf-status').textContent = '错误：' + rfErrText(raw);
    $('ins-rf-status').dataset.done = '1';
  }
}

/* 0.582: Batching, concurrency scaling and continuous-batching goodput (/api/insight_batch, core/batch_insight.py).
   Text goes through h() / textContent. The insight_batch channel aborts the previous run. */
const BT_SERVING_MAX = 16777216;
const BT_TP_MAX = 64;
const BT_LIST_MAX = 32;
const BT_LAT_MAX = 1e7;
const BT_DEFAULT_MODEL = 'qwen3-32b';
const BT_BATCH_DEFAULT = [1, 2, 4, 8, 16, 32, 64, 128, 256];
const BT_CHUNK_DEFAULT = [512, 1024, 2048, 4096];
const BT_TTFT_DEFAULT = 2000;
const BT_TPOT_DEFAULT = 50;
function btIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function btList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function btJoin(xs) {
  const list = btList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function btPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function btNum(v, unit) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return unit ? (num(v) + ' ' + unit) : num(v);
}
function btBottleneck(kind) {
  const key = String(kind || '');
  if (key === 'compute') return '计算';
  if (key === 'hbm_bw') return 'HBM 带宽';
  if (key === 'vector') return '向量';
  if (key === 'interconnect') return '互连';
  if (key === 'oom') return 'OOM';
  return key || '—';
}
function btDriver(kind) {
  const key = String(kind || '');
  if (key === 'weights') return '权重';
  if (key === 'kv_cache') return 'KV cache';
  return key || '—';
}
function btSla(flag) {
  if (flag === true) return 'SLA 通过';
  if (flag === false) return 'SLA 未过';
  return '—';
}
function btIsLlm(m) {
  if (!m) return false;
  const d = String(m.domain || '');
  if (d !== 'llm' && d !== 'vlm' && d !== 'omni') return false;
  if (m.kv_cache === false) return false;
  return true;
}
function btErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0 || s.indexOf('batch insight needs') >= 0
      || s.indexOf('domain') >= 0) {
    return '批处理洞察需要自回归 LLM / VLM / Omni。请切换到带 KV cache 的模型，不要使用 gen / ASR / TTS / 蛋白质模型。';
  }
  if (s.indexOf('unknown chip') >= 0 || s.indexOf('chip must') >= 0) {
    return '芯片须为已知芯片 id。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0) {
    return '当前场景放不下模型（OOM）。请提高 TP，降低 batch / 上下文，或换更大 HBM。';
  }
  if (s.indexOf('batch_sizes') >= 0 || s.indexOf('batches') >= 0) {
    return 'batch 网格须为 1 到 32 个正整数。';
  }
  if (s.indexOf('chunk_sizes') >= 0 || s.indexOf('chunk') >= 0) {
    return 'chunk 网格须为 1 到 32 个正整数。';
  }
  if (s.indexOf('max_ttft_ms') >= 0 || s.indexOf('max_tpot_ms') >= 0
      || s.indexOf('ttft') >= 0 || s.indexOf('tpot') >= 0) {
    return 'TTFT / TPOT SLA 须为正有限数。';
  }
  if (s.indexOf('kv_dtype') >= 0) {
    return 'KV dtype 须为 bf16、fp16、fp8、int8 或 int4。';
  }
  if (s.indexOf('dtype') >= 0) {
    return 'dtype 须为 bf16、fp16、fp8、int8、int4、nvfp4 或 mxfp4。';
  }
  if (s.indexOf('tp') >= 0) {
    return 'TP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('decode_len') >= 0 || s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return 'decode 长度须为正整数。';
  }
  return s;
}
function btReadInts(el, lo, hi, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!Number.isInteger(n) || n < lo || n > hi) return undefined;
    out.push(n);
  }
  return out;
}
function btReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function btNoticeText(m) {
  if (btIsLlm(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非自回归';
  return name + ' 是 ' + dom + ' 模型，不是自回归 LLM / VLM / Omni。批处理洞察需要带 KV cache 的自回归模型。可一键切换到默认模型 '
    + BT_DEFAULT_MODEL + '，或手动选择其他自回归模型后再运行。';
}
function syncBatchInputs() {
  const notice = $('ins-bt-notice');
  const swEl = $('ins-bt-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = btNoticeText(m);
  if (swEl) swEl.hidden = btIsLlm(m);
  const batEl = $('ins-bt-batches');
  if (batEl && !batEl.dataset.touched && !String(batEl.value || '').trim()) {
    batEl.value = BT_BATCH_DEFAULT.join(', ');
  }
  const chunkEl = $('ins-bt-chunks');
  if (chunkEl && !chunkEl.dataset.touched && !String(chunkEl.value || '').trim()) {
    chunkEl.value = BT_CHUNK_DEFAULT.join(', ');
  }
  const ttftEl = $('ins-bt-ttft');
  if (ttftEl && !ttftEl.dataset.touched && !String(ttftEl.value || '').trim()) {
    ttftEl.value = String(BT_TTFT_DEFAULT);
  }
  const tpotEl = $('ins-bt-tpot');
  if (tpotEl && !tpotEl.dataset.touched && !String(tpotEl.value || '').trim()) {
    tpotEl.value = String(BT_TPOT_DEFAULT);
  }
}
function btSwitchDefault() {
  if (!S.byId || !S.byId[BT_DEFAULT_MODEL]) {
    $('ins-bt-status').textContent = '错误：目录中没有默认模型 ' + BT_DEFAULT_MODEL;
    $('ins-bt-status').dataset.done = '1';
    return;
  }
  setModel(BT_DEFAULT_MODEL);
  syncBatchInputs();
  $('ins-bt-status').textContent = '已切换到 ' + BT_DEFAULT_MODEL + '，可运行批处理并发扩展与 Continuous Batching Goodput';
  $('ins-bt-status').dataset.done = '1';
}
function btSnapMarks(op) {
  const marks = [];
  if (!op) return marks;
  if (op.batch != null) marks.push('B=' + btIntText(op.batch));
  if (op.ttft_ms != null) marks.push('TTFT ' + num(op.ttft_ms) + ' ms');
  if (op.tpot_ms != null) marks.push('TPOT ' + num(op.tpot_ms) + ' ms');
  if (op.system_decode_tok_s != null) marks.push(num(op.system_decode_tok_s) + ' tok/s');
  if (op.goodput_tok_s != null) marks.push('goodput ' + num(op.goodput_tok_s) + ' tok/s');
  if (op.hbm_used_gb != null) marks.push('HBM ' + num(op.hbm_used_gb) + ' GB');
  if (op.decode_bottleneck) marks.push(btBottleneck(op.decode_bottleneck));
  if (op.fits_hbm) marks.push('fits_hbm');
  else if (op.fits_hbm === false) marks.push('HBM 放不下');
  if (op.meets_sla === true) marks.push('SLA 通过');
  else if (op.meets_sla === false) marks.push('SLA 未过');
  return marks;
}
function btCurveClass(row, kneeB, goodB) {
  const bits = [];
  if (!row) return null;
  if (row.fits_hbm === false) bits.push('oom');
  else if (row.meets_sla === false) bits.push('sla');
  if (kneeB != null && row.batch === kneeB) bits.push('knee');
  if (goodB != null && row.batch === goodB) bits.push('good');
  return bits.join(' ') || null;
}
function btCurveMarks(row, kneeB, goodB, maxB) {
  const marks = [];
  if (!row) return marks;
  if (row.batch != null) marks.push('B=' + btIntText(row.batch));
  if (row.fits_hbm) marks.push('fits_hbm');
  else marks.push('OOM');
  if (row.ttft_ms != null) marks.push('TTFT ' + num(row.ttft_ms) + ' ms');
  if (row.tpot_ms != null) marks.push('TPOT ' + num(row.tpot_ms) + ' ms');
  if (row.per_user_decode_tok_s != null) marks.push('单用户 ' + num(row.per_user_decode_tok_s) + ' tok/s');
  if (row.system_decode_tok_s != null) marks.push('系统 ' + num(row.system_decode_tok_s) + ' tok/s');
  if (row.prefill_tok_s != null) marks.push('Prefill ' + num(row.prefill_tok_s) + ' tok/s');
  if (row.goodput_tok_s != null) marks.push('goodput ' + num(row.goodput_tok_s) + ' tok/s');
  if (row.hbm_used_gb != null) marks.push('HBM ' + num(row.hbm_used_gb) + ' GB');
  if (row.hbm_capacity_gb != null) marks.push('容量 ' + num(row.hbm_capacity_gb) + ' GB');
  if (row.hbm_util_pct != null) marks.push(btPct(row.hbm_util_pct));
  if (row.kv_cache_gb != null) marks.push('KV ' + num(row.kv_cache_gb) + ' GB');
  if (row.weights_gb != null) marks.push('权重 ' + num(row.weights_gb) + ' GB');
  if (row.compute_util_pct != null) marks.push('计算 ' + btPct(row.compute_util_pct));
  if (row.hbm_bw_util_pct != null) marks.push('HBM BW ' + btPct(row.hbm_bw_util_pct));
  if (row.decode_bottleneck) marks.push(btBottleneck(row.decode_bottleneck));
  if (row.decode_bound) marks.push('Decode ' + String(row.decode_bound));
  if (row.prefill_bound) marks.push('Prefill ' + String(row.prefill_bound));
  if (row.meets_ttft_sla === true) marks.push('TTFT SLA');
  else if (row.meets_ttft_sla === false) marks.push('TTFT 超限');
  if (row.meets_tpot_sla === true) marks.push('TPOT SLA');
  else if (row.meets_tpot_sla === false) marks.push('TPOT 超限');
  if (row.meets_sla === true) marks.push('SLA 通过');
  else if (row.meets_sla === false) marks.push('SLA 未过');
  if (kneeB != null && row.batch === kneeB) marks.push('B_knee');
  if (goodB != null && row.batch === goodB) marks.push('B_best_goodput');
  if (maxB != null && row.batch === maxB) marks.push('B_max');
  if (row.error) marks.push(String(row.error));
  return marks;
}
function btCurveTable(rows, kneeB, goodB, maxB) {
  const list = btList(rows);
  const head = ['batch', 'HBM', 'TTFT', 'TPOT', '单用户 tok/s', '系统 tok/s', 'goodput',
    'HBM GB / 利用率', 'KV GB', '瓶颈', 'SLA', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 9 || i === 11 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 12 }, '无 batch 缩放曲线')))];
  }
  const body = list.map((row) => h('tr', { class: btCurveClass(row, kneeB, goodB) },
    h('td', { class: 'l' }, btIntText(row.batch)),
    h('td', {}, row.fits_hbm ? 'fits_hbm' : 'OOM'),
    h('td', {}, btNum(row.ttft_ms, 'ms')),
    h('td', {}, btNum(row.tpot_ms, 'ms')),
    h('td', {}, num(row.per_user_decode_tok_s)),
    h('td', {}, num(row.system_decode_tok_s)),
    h('td', {}, num(row.goodput_tok_s)),
    h('td', {}, num(row.hbm_used_gb) + ' / ' + btPct(row.hbm_util_pct)),
    h('td', {}, num(row.kv_cache_gb)),
    h('td', { class: 'l' }, btBottleneck(row.decode_bottleneck)),
    h('td', {}, h('span', { class: 'badge' }, btSla(row.meets_sla))),
    h('td', { class: 'l' }, btCurveMarks(row, kneeB, goodB, maxB).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 9 || i === 11 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function btChunkClass(pt, rec) {
  const bits = [];
  if (!pt) return null;
  if (pt.fits_hbm === false) bits.push('oom');
  else if (pt.meets_itl_budget === false) bits.push('sla');
  if (rec != null && pt.chunk_size === rec) bits.push('rec');
  return bits.join(' ') || null;
}
function btChunkMarks(pt, rec) {
  const marks = [];
  if (!pt) return marks;
  if (pt.chunk_size != null) marks.push('chunk ' + btIntText(pt.chunk_size));
  if (pt.chunks_per_prompt != null) marks.push(btIntText(pt.chunks_per_prompt) + ' 段');
  if (pt.chunk_prefill_ms != null) marks.push('prefill ' + num(pt.chunk_prefill_ms) + ' ms');
  if (pt.decode_tpot_ms != null) marks.push('TPOT ' + num(pt.decode_tpot_ms) + ' ms');
  if (pt.worst_case_itl_ms != null) marks.push('ITL ' + num(pt.worst_case_itl_ms) + ' ms');
  if (pt.itl_stall_ratio != null) marks.push('stall ' + num(pt.itl_stall_ratio) + 'x');
  if (pt.meets_itl_budget === true) marks.push('ITL 达标');
  else if (pt.meets_itl_budget === false) marks.push('ITL 超限');
  if (pt.fits_hbm) marks.push('fits_hbm');
  else if (pt.fits_hbm === false) marks.push('OOM');
  if (rec != null && pt.chunk_size === rec) marks.push('推荐 chunk');
  if (pt.error) marks.push(String(pt.error));
  return marks;
}
function btChunkTable(rows, rec) {
  const list = btList(rows);
  const head = ['chunk', '段数', 'chunk prefill', 'decode TPOT', '最坏 ITL', 'stall 比', 'ITL 预算', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无 chunked-prefill 扫描')))];
  }
  const body = list.map((pt) => h('tr', { class: btChunkClass(pt, rec) },
    h('td', { class: 'l' }, btIntText(pt.chunk_size)),
    h('td', {}, btIntText(pt.chunks_per_prompt)),
    h('td', {}, btNum(pt.chunk_prefill_ms, 'ms')),
    h('td', {}, btNum(pt.decode_tpot_ms, 'ms')),
    h('td', {}, btNum(pt.worst_case_itl_ms, 'ms')),
    h('td', {}, num(pt.itl_stall_ratio)),
    h('td', {}, pt.meets_itl_budget ? '达标' : '超限'),
    h('td', { class: 'l' }, btChunkMarks(pt, rec).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function btRecs(rows) {
  const list = btList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无 serving 建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—')
      + (rec.batch == null ? '' : (' · B=' + btIntText(rec.batch)))
      + (rec.chunk_size == null ? '' : (' · chunk ' + btIntText(rec.chunk_size))))));
}
async function runInsightBatch() {
  const v0 = S.ver;
  const batEl = $('ins-bt-batches');
  const ttftEl = $('ins-bt-ttft');
  const tpotEl = $('ins-bt-tpot');
  const chunkEl = $('ins-bt-chunks');
  const m = model();
  syncBatchInputs();
  if (!btIsLlm(m)) {
    $('ins-bt-status').textContent = '错误：' + btNoticeText(m);
    $('ins-bt-status').dataset.done = '1';
    return;
  }
  const batches = btReadInts(batEl, 1, BT_SERVING_MAX, BT_LIST_MAX);
  const chunks = btReadInts(chunkEl, 1, BT_SERVING_MAX, BT_LIST_MAX);
  const ttft = btReadOptFloat(ttftEl, 0, BT_LAT_MAX);
  const tpot = btReadOptFloat(tpotEl, 0, BT_LAT_MAX);
  if (batches === undefined || chunks === undefined || ttft === undefined || tpot === undefined) {
    $('ins-bt-status').textContent = '错误：batch 网格、chunk 网格和 TTFT / TPOT SLA 须合法';
    $('ins-bt-status').dataset.done = '1';
    return;
  }
  const sv = (S.sc && S.sc.serving) ? S.sc.serving : {};
  const layNow = (S.sc && S.sc.layout) ? S.sc.layout : {};
  const prompt = Number.isInteger(sv.prompt) && sv.prompt >= 1 ? sv.prompt
    : (Number.isInteger(sv.ctx) && sv.ctx >= 1 ? sv.ctx : null);
  const decode = Number.isInteger(sv.out_len) && sv.out_len >= 1 && sv.out_len <= BT_SERVING_MAX ? sv.out_len : null;
  const tpNow = Number.isInteger(layNow.tp) && layNow.tp >= 1 && layNow.tp <= BT_TP_MAX ? layNow.tp : null;
  const dtype = S.wiW ? String(S.wiW) : null;
  const kvDtype = S.wiKV ? String(S.wiKV) : null;
  const chip = S.preset ? String(S.preset) : null;
  $('ins-bt-status').textContent = '计算中（批处理并发扩展与 Continuous Batching Goodput）…';
  delete $('ins-bt-status').dataset.done;
  try {
    const r = await track(req('insight_batch', '/api/insight_batch', body({
      batch_sizes: batches, chunk_sizes: chunks, max_ttft_ms: ttft, max_tpot_ms: tpot,
      chip: chip, dtype: dtype, kv_dtype: kvDtype, tp: tpNow,
      prompt_len: prompt, decode_len: decode,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const ops = r.operating_points || {};
    const lay = r.layout || {};
    const ch = r.chunked_prefill || {};
    const recs = r.recommendations || sum.recommendations || [];
    const bmax = ops.b_max_feasible || {};
    const bknee = ops.b_knee || {};
    const bgp = ops.b_best_goodput || {};
    const bpk = ops.b_peak_throughput || {};
    const recChunk = ch.recommended_chunk_size;
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.batch_insight ? ' · batch insight' : ''),
      (r.chip || '—') + ' · ' + btIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + btIntText(lay.tp) + ' PP' + btIntText(lay.pp) + ' EP' + btIntText(lay.ep)
        + ' DP' + btIntText(lay.dp),
      'prompt ' + btIntText(r.prompt_len)
        + ' · decode ' + btIntText(r.decode_len)
        + (r.gen_len == null ? '' : (' · gen ' + btIntText(r.gen_len)))
        + (r.output_len == null ? '' : (' · output_len ' + btIntText(r.output_len)))
        + ' · ctx prefill ' + btIntText(r.ctx_prefill)
        + ' · ctx decode ' + btIntText(r.ctx_decode)
        + (r.dtype ? (' · ' + String(r.dtype)) : '')
        + (r.kv_dtype ? (' · KV ' + String(r.kv_dtype)) : '')
        + ' · TP ' + btIntText(r.tp),
      'batch 网格 ' + btJoin(r.batch_sizes) + ' · chunk 网格 ' + btJoin(r.chunk_sizes),
      'SLA TTFT ' + num(r.max_ttft_ms) + ' ms · TPOT ' + num(r.max_tpot_ms) + ' ms',
      'B_max ' + btIntText(bmax.batch)
        + ' · OOM 上限 ' + btIntText(ops.b_oom_ceiling)
        + ' · 主因 ' + btDriver(ops.oom_driver),
      'B_knee ' + btIntText(bknee.batch)
        + (ops.knee_reason ? (' · ' + String(ops.knee_reason)) : ''),
      'B_best_goodput ' + btIntText(bgp.batch)
        + (bgp.goodput_tok_s == null ? '' : (' · goodput ' + num(bgp.goodput_tok_s) + ' tok/s')),
      'B_peak_throughput ' + btIntText(bpk.batch)
        + (ops.batch_efficiency_gain == null ? '' : (' · 增益 ' + num(ops.batch_efficiency_gain) + 'x')),
      '推荐 chunk ' + btIntText(recChunk)
        + (ch.recommended_reason ? (' · ' + String(ch.recommended_reason)) : '')
        + (ch.batch == null ? '' : (' · 运行 B=' + btIntText(ch.batch)))
        + (ch.prompt_len == null ? '' : (' · prompt ' + btIntText(ch.prompt_len)))
        + (ch.decode_tpot_ms == null ? '' : (' · TPOT ' + num(ch.decode_tpot_ms) + ' ms'))
        + (ch.full_prompt_prefill_ms == null ? '' : (' · 整段 prefill ' + num(ch.full_prompt_prefill_ms) + ' ms'))
        + (ch.full_prompt_itl_ms == null ? '' : (' · 整段 ITL ' + num(ch.full_prompt_itl_ms) + ' ms'))
        + (ch.full_prompt_stall_ratio == null ? '' : (' · stall ' + num(ch.full_prompt_stall_ratio) + 'x'))
        + (ch.itl_budget_ms == null ? '' : (' · ITL 预算 ' + num(ch.itl_budget_ms) + ' ms'))
        + (ch.error ? (' · ' + String(ch.error)) : ''),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after serving.batch / prompt / ctx / phase replacement',
      '评估 ' + btIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-bt-summary').textContent = bits.join(' · ');
    put($('ins-bt-recs'), btRecs(recs));
    put($('ins-bt-kpis'),
      kpi('B_max 可放下',
        btIntText(bmax.batch),
        'OOM 上限 ' + btIntText(ops.b_oom_ceiling)
          + ' · 主因 ' + btDriver(ops.oom_driver)
          + (bmax.hbm_used_gb == null ? '' : (' · HBM ' + num(bmax.hbm_used_gb) + ' GB')),
        bmax.fits_hbm === false ? 'warn' : 'good'),
      kpi('B_knee 拐点',
        btIntText(bknee.batch),
        (ops.knee_reason || '—')
          + (bknee.decode_bottleneck ? (' · ' + btBottleneck(bknee.decode_bottleneck)) : ''),
        ''),
      kpi('B_best_goodput',
        btIntText(bgp.batch),
        (bgp.goodput_tok_s == null ? '—' : (num(bgp.goodput_tok_s) + ' tok/s under SLA'))
          + (bgp.ttft_ms == null ? '' : (' · TTFT ' + num(bgp.ttft_ms) + ' ms'))
          + (bgp.tpot_ms == null ? '' : (' · TPOT ' + num(bgp.tpot_ms) + ' ms')),
        bgp.meets_sla === false ? 'warn' : 'good'),
      kpi('B_peak_throughput',
        btIntText(bpk.batch),
        (bpk.system_decode_tok_s == null ? '—' : (num(bpk.system_decode_tok_s) + ' tok/s'))
          + (ops.batch_efficiency_gain == null ? '' : (' · 相对 B=1 增益 ' + num(ops.batch_efficiency_gain) + 'x')),
        ''),
      kpi('推荐 chunk',
        btIntText(recChunk),
        (ch.recommended_reason || '—')
          + (ch.full_prompt_stall_ratio == null ? '' : (' · 整段 stall ' + num(ch.full_prompt_stall_ratio) + 'x')),
        ''),
      kpi('SLA',
        num(r.max_ttft_ms) + ' / ' + num(r.max_tpot_ms) + ' ms',
        'TTFT / TPOT · prompt ' + btIntText(r.prompt_len) + ' · decode ' + btIntText(r.decode_len),
        ''));
    put($('ins-bt-curve'), btCurveTable(r.curve, bknee.batch, bgp.batch, bmax.batch));
    put($('ins-bt-chunk'), btChunkTable(ch.points, recChunk));
    $('ins-bt-status').textContent = '完成 · ' + (r.model_id || '—')
      + (bmax.batch == null ? '' : (' · B_max ' + btIntText(bmax.batch)))
      + (bgp.batch == null ? '' : (' · goodput B=' + btIntText(bgp.batch)))
      + (recChunk == null ? '' : (' · chunk ' + btIntText(recChunk)))
      + staleTag(v0);
    $('ins-bt-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-bt-status').textContent = '错误：' + btErrText(raw);
    $('ins-bt-status').dataset.done = '1';
  }
}

/* 0.584: Prefix caching, KV-cache hit-rate and multi-turn session reuse (/api/insight_prefix, core/prefix_insight.py).
   Text goes through h() / textContent. The insight_prefix channel aborts the previous run. */
const PX_SERVING_MAX = 16777216;
const PX_TP_MAX = 64;
const PX_LIST_MAX = 32;
const PX_HIT_MAX = 0.99;
const PX_CAP_MAX = 1e6;
const PX_BW_MAX = 1e6;
const PX_DEFAULT_MODEL = 'qwen3-32b';
const PX_RATES_DEFAULT = [0, 0.25, 0.5, 0.75, 0.9, 0.95];
const PX_DRAM_DEFAULT = 512;
const PX_HOST_BW_DEFAULT = 64;
const PX_NVME_BW_DEFAULT = 14;
const PX_TIER_ORDER = ['hbm', 'host_dram', 'nvme'];
function pxIntText(n) {
  if (n === null || n === undefined || !isFinite(Number(n))) return '—';
  return String(Math.round(Number(n)));
}
function pxList(rows) {
  return Array.isArray(rows) ? rows : [];
}
function pxJoin(xs) {
  const list = pxList(xs);
  if (!list.length) return '—';
  return list.map((x) => String(x)).join(', ');
}
function pxPct(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + '%';
}
function pxNum(v, unit) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return unit ? (num(v) + ' ' + unit) : num(v);
}
function pxSpeed(v) {
  if (v === null || v === undefined || !isFinite(v)) return '—';
  return num(v) + 'x';
}
function pxVerdict(kind) {
  const key = String(kind || '');
  if (key === 'reload_beats_recompute') return '回刷快于重算';
  if (key === 'recompute_beats_reload') return '重算快于回刷';
  if (key === 'tie') return '持平';
  if (key === 'unknown') return '未知';
  return key || '—';
}
function pxTierName(kind) {
  const key = String(kind || '');
  if (key === 'hbm') return 'HBM';
  if (key === 'host_dram') return 'Host DRAM';
  if (key === 'nvme') return 'NVMe';
  return key || '—';
}
function pxIsLlm(m) {
  if (!m) return false;
  const d = String(m.domain || '');
  if (d !== 'llm' && d !== 'vlm' && d !== 'omni') return false;
  if (m.kv_cache === false) return false;
  return true;
}
function pxErrText(msg) {
  const s = String(msg || '');
  if (s.indexOf('autoregressive') >= 0 || s.indexOf('prefix insight needs') >= 0
      || s.indexOf('domain') >= 0) {
    return 'Prefix Caching 洞察需要自回归 LLM / VLM / Omni。请切换到带 KV cache 的模型，不要使用 gen / ASR / TTS / 蛋白质模型。';
  }
  if (s.indexOf('unknown chip') >= 0 || s.indexOf('chip must') >= 0) {
    return '芯片须为已知芯片 id。';
  }
  if (s.indexOf('OOM') >= 0 || s.indexOf('oom') >= 0 || s.indexOf('does not fit') >= 0
      || s.indexOf('out of memory') >= 0 || s.indexOf('baseline evaluate') >= 0) {
    return '当前场景放不下模型（OOM）。请提高 TP，降低 batch / 上下文，或换更大 HBM。';
  }
  if (s.indexOf('hit_rates') >= 0 || s.indexOf('hit rate') >= 0) {
    return '命中率网格须为 1 到 32 个 [0, 0.99] 内的有限数。';
  }
  if (s.indexOf('host_dram_gb') >= 0) {
    return 'Host DRAM 容量须为正有限数。';
  }
  if (s.indexOf('host_bw_gb_s') >= 0 || s.indexOf('nvme_bw_gb_s') >= 0
      || s.indexOf('bandwidth') >= 0) {
    return 'Host DRAM / NVMe 带宽须为正有限数。';
  }
  if (s.indexOf('kv_dtype') >= 0) {
    return 'KV dtype 须为 bf16、fp16、fp8、int8 或 int4。';
  }
  if (s.indexOf('dtype') >= 0) {
    return 'dtype 须为 bf16、fp16、fp8、int8、int4、nvfp4 或 mxfp4。';
  }
  if (s.indexOf('tp') >= 0) {
    return 'TP 须为 1 到 64 的整数。';
  }
  if (s.indexOf('batch') >= 0) {
    return 'batch 须为正整数。';
  }
  if (s.indexOf('prompt_len') >= 0 || s.indexOf('prompt') >= 0) {
    return 'prompt 须为正整数。';
  }
  if (s.indexOf('decode_len') >= 0 || s.indexOf('gen_len') >= 0 || s.indexOf('output_len') >= 0) {
    return 'decode 长度须为正整数。';
  }
  return s;
}
function pxReadRates(el, nmax) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const parts = raw.split(',').map((s) => s.trim()).filter(Boolean);
  if (!parts.length || parts.length > nmax) return undefined;
  const out = [];
  for (const part of parts) {
    const n = Number(part);
    if (!isFinite(n) || n < 0 || n > PX_HIT_MAX) return undefined;
    out.push(n);
  }
  return out;
}
function pxReadOptFloat(el, lo, hi) {
  if (!el) return null;
  const raw = String(el.value == null ? '' : el.value).trim();
  if (raw === '') return null;
  const n = Number(raw);
  if (!isFinite(n) || !(n > lo) || n > hi) return undefined;
  return n;
}
function pxNoticeText(m) {
  if (pxIsLlm(m)) return '';
  const name = (m && (m.id || m.label)) || '当前模型';
  const dom = (m && m.domain) ? String(m.domain) : '非自回归';
  return name + ' 是 ' + dom + ' 模型，不是自回归 LLM / VLM / Omni。Prefix Caching 洞察需要带 KV cache 的自回归模型。可一键切换到默认模型 '
    + PX_DEFAULT_MODEL + '，或手动选择其他自回归模型后再运行。';
}
function syncPrefixInputs() {
  const notice = $('ins-px-notice');
  const swEl = $('ins-px-switch');
  const m = (S.sc && S.byId) ? model() : null;
  if (notice) notice.textContent = pxNoticeText(m);
  if (swEl) swEl.hidden = pxIsLlm(m);
  const ratesEl = $('ins-px-rates');
  if (ratesEl && !ratesEl.dataset.touched && !String(ratesEl.value || '').trim()) {
    ratesEl.value = PX_RATES_DEFAULT.join(', ');
  }
  const dramEl = $('ins-px-dram');
  if (dramEl && !dramEl.dataset.touched && !String(dramEl.value || '').trim()) {
    dramEl.value = String(PX_DRAM_DEFAULT);
  }
  const hostEl = $('ins-px-hostbw');
  if (hostEl && !hostEl.dataset.touched && !String(hostEl.value || '').trim()) {
    hostEl.value = String(PX_HOST_BW_DEFAULT);
  }
  const nvmeEl = $('ins-px-nvme');
  if (nvmeEl && !nvmeEl.dataset.touched && !String(nvmeEl.value || '').trim()) {
    nvmeEl.value = String(PX_NVME_BW_DEFAULT);
  }
}
function pxSwitchDefault() {
  if (!S.byId || !S.byId[PX_DEFAULT_MODEL]) {
    $('ins-px-status').textContent = '错误：目录中没有默认模型 ' + PX_DEFAULT_MODEL;
    $('ins-px-status').dataset.done = '1';
    return;
  }
  setModel(PX_DEFAULT_MODEL);
  syncPrefixInputs();
  $('ins-px-status').textContent = '已切换到 ' + PX_DEFAULT_MODEL + '，可运行 Prefix Caching 前缀复用与多轮会话加速';
  $('ins-px-status').dataset.done = '1';
}
function pxCurveAt(curve, hit) {
  const list = pxList(curve);
  for (const row of list) {
    if (row && row.hit_rate != null && Math.abs(Number(row.hit_rate) - hit) <= 1e-12) return row;
  }
  return null;
}
function pxCurveClass(row) {
  const bits = [];
  if (!row) return null;
  if (row.fits_hbm === false) bits.push('oom');
  else if (row.recompute_faster_than_dram || row.recompute_faster_than_nvme) bits.push('sla');
  if (row.hit_rate != null && Math.abs(Number(row.hit_rate) - 0.75) <= 1e-12) bits.push('p75');
  if (row.hit_rate != null && Math.abs(Number(row.hit_rate) - 0.90) <= 1e-12) bits.push('p90');
  return bits.join(' ') || null;
}
function pxCurveMarks(row) {
  const marks = [];
  if (!row) return marks;
  if (row.hit_rate != null) marks.push('h=' + num(row.hit_rate));
  if (row.cached_tokens != null) marks.push('缓存 ' + pxIntText(row.cached_tokens));
  if (row.uncached_tokens != null) marks.push('未命中 ' + pxIntText(row.uncached_tokens));
  if (row.uncached_prefill_ms != null) marks.push('未命中 prefill ' + num(row.uncached_prefill_ms) + ' ms');
  if (row.hbm_kv_read_ms != null) marks.push('HBM 读 ' + num(row.hbm_kv_read_ms) + ' ms');
  if (row.dram_reload_ms != null) marks.push('DRAM 回刷 ' + num(row.dram_reload_ms) + ' ms');
  if (row.nvme_reload_ms != null) marks.push('NVMe 回刷 ' + num(row.nvme_reload_ms) + ' ms');
  if (row.ttft_hbm_hit_ms != null) marks.push('HBM TTFT ' + num(row.ttft_hbm_hit_ms) + ' ms');
  if (row.ttft_dram_hit_ms != null) marks.push('DRAM TTFT ' + num(row.ttft_dram_hit_ms) + ' ms');
  if (row.ttft_nvme_hit_ms != null) marks.push('NVMe TTFT ' + num(row.ttft_nvme_hit_ms) + ' ms');
  if (row.ttft_speedup_hbm != null) marks.push('HBM ' + pxSpeed(row.ttft_speedup_hbm));
  if (row.ttft_speedup_dram != null) marks.push('DRAM ' + pxSpeed(row.ttft_speedup_dram));
  if (row.ttft_speedup_nvme != null) marks.push('NVMe ' + pxSpeed(row.ttft_speedup_nvme));
  if (row.prefill_compute_saved_pct != null) marks.push('节省 ' + pxPct(row.prefill_compute_saved_pct));
  if (row.e2e_ms_hbm != null) marks.push('e2e ' + num(row.e2e_ms_hbm) + ' ms');
  if (row.e2e_speedup_hbm != null) marks.push('e2e ' + pxSpeed(row.e2e_speedup_hbm));
  if (row.recompute_faster_than_dram) marks.push('重算快于 DRAM 回刷');
  if (row.recompute_faster_than_nvme) marks.push('重算快于 NVMe 回刷');
  if (row.fits_hbm) marks.push('fits_hbm');
  else if (row.fits_hbm === false) marks.push('OOM');
  if (row.error) marks.push(String(row.error));
  return marks;
}
function pxCurveTable(rows) {
  const list = pxList(rows);
  const head = ['命中率', '缓存 / 未命中', 'HBM TTFT', 'HBM 加速', 'DRAM TTFT', 'NVMe TTFT',
    '节省 prefill', 'e2e 加速', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 9 }, '无命中率曲线')))];
  }
  const body = list.map((row) => h('tr', { class: pxCurveClass(row) },
    h('td', { class: 'l' }, num(row.hit_rate)),
    h('td', {}, pxIntText(row.cached_tokens) + ' / ' + pxIntText(row.uncached_tokens)),
    h('td', {}, pxNum(row.ttft_hbm_hit_ms, 'ms')),
    h('td', {}, pxSpeed(row.ttft_speedup_hbm)),
    h('td', {}, pxNum(row.ttft_dram_hit_ms, 'ms')),
    h('td', {}, pxNum(row.ttft_nvme_hit_ms, 'ms')),
    h('td', {}, pxPct(row.prefill_compute_saved_pct)),
    h('td', {}, pxSpeed(row.e2e_speedup_hbm)),
    h('td', { class: 'l' }, pxCurveMarks(row).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 8 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function pxTierRows(tiers) {
  const t = tiers || {};
  const out = [];
  for (const key of PX_TIER_ORDER) {
    if (t[key]) out.push(t[key]);
  }
  return out;
}
function pxTierClass(tr) {
  const bits = [];
  if (!tr) return null;
  if (tr.beats_recompute === true) bits.push('good');
  else if (tr.beats_recompute === false) bits.push('sla');
  return bits.join(' ') || null;
}
function pxTierMarks(tr) {
  const marks = [];
  if (!tr) return marks;
  if (tr.tier) marks.push(pxTierName(tr.tier));
  if (tr.capacity_gb != null) marks.push(num(tr.capacity_gb) + ' GB');
  if (tr.capacity_tokens != null) marks.push(pxIntText(tr.capacity_tokens) + ' tokens');
  if (tr.prefix_slots != null) marks.push(pxIntText(tr.prefix_slots) + ' 前缀槽');
  if (tr.bandwidth_gb_s != null) marks.push(num(tr.bandwidth_gb_s) + ' GB/s');
  if (tr.reload_ms_at_75pct_hit != null) marks.push('75% 回刷 ' + num(tr.reload_ms_at_75pct_hit) + ' ms');
  if (tr.beats_recompute === true) marks.push('回刷快于重算');
  else if (tr.beats_recompute === false) marks.push('重算快于回刷');
  return marks;
}
function pxTierTable(tiers) {
  const list = pxTierRows(tiers);
  const head = ['层级', '容量 GB', '容量 tokens', '前缀槽', '带宽 GB/s', '75% 回刷', '裁决', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 6 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无 KV 池分层')))];
  }
  const body = list.map((tr) => h('tr', { class: pxTierClass(tr) },
    h('td', { class: 'l' }, pxTierName(tr.tier)),
    h('td', {}, pxNum(tr.capacity_gb, 'GB')),
    h('td', {}, pxIntText(tr.capacity_tokens)),
    h('td', {}, pxIntText(tr.prefix_slots)),
    h('td', {}, pxNum(tr.bandwidth_gb_s, 'GB/s')),
    h('td', {}, pxNum(tr.reload_ms_at_75pct_hit, 'ms')),
    h('td', { class: 'l' }, h('span', { class: 'badge' },
      tr.beats_recompute === true ? '回刷快于重算' : (tr.beats_recompute === false ? '重算快于回刷' : '—'))),
    h('td', { class: 'l' }, pxTierMarks(tr).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 6 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function pxWorkClass(w) {
  if (!w) return null;
  if (w.id === 'coding_agent_multi_turn') return 'home';
  return null;
}
function pxWorkMarks(w) {
  const marks = [];
  if (!w) return marks;
  if (w.id) marks.push(String(w.id));
  if (w.label_zh) marks.push(String(w.label_zh));
  if (w.hit_rate != null) marks.push('h=' + num(w.hit_rate));
  if (w.cold_ttft_ms != null) marks.push('冷 TTFT ' + num(w.cold_ttft_ms) + ' ms');
  if (w.cached_ttft_hbm_ms != null) marks.push('命中 TTFT ' + num(w.cached_ttft_hbm_ms) + ' ms');
  if (w.ttft_speedup != null) marks.push(pxSpeed(w.ttft_speedup));
  if (w.prefill_compute_saved_pct != null) marks.push('节省 ' + pxPct(w.prefill_compute_saved_pct));
  if (w.effective_prefill_capacity_multiplier != null) {
    marks.push('容量倍率 ' + pxSpeed(w.effective_prefill_capacity_multiplier));
  }
  return marks;
}
function pxWorkTable(rows) {
  const list = pxList(rows);
  const head = ['负载', '命中率', '冷 TTFT', '命中 TTFT', 'TTFT 加速', '节省 prefill', '容量倍率', '标记'];
  if (!list.length) {
    return [h('thead', {}, h('tr', {},
      head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
    h('tbody', {}, h('tr', {}, h('td', { class: 'l', colspan: 8 }, '无典型负载')))];
  }
  const body = list.map((w) => h('tr', { class: pxWorkClass(w) },
    h('td', { class: 'l' }, w.label_zh || w.id || '—'),
    h('td', {}, num(w.hit_rate)),
    h('td', {}, pxNum(w.cold_ttft_ms, 'ms')),
    h('td', {}, pxNum(w.cached_ttft_hbm_ms, 'ms')),
    h('td', {}, pxSpeed(w.ttft_speedup)),
    h('td', {}, pxPct(w.prefill_compute_saved_pct)),
    h('td', {}, pxSpeed(w.effective_prefill_capacity_multiplier)),
    h('td', { class: 'l' }, pxWorkMarks(w).map((lab) => h('span', { class: 'badge' }, lab)))));
  return [h('thead', {}, h('tr', {},
    head.map((x, i) => h('th', { class: i === 0 || i === 7 ? 'l' : '' }, x)))),
  h('tbody', {}, body)];
}
function pxRecs(rows) {
  const list = pxList(rows);
  if (!list.length) return h('div', { class: 'empty' }, '暂无 serving 建议');
  return h('ul', {}, list.map((rec) => h('li', {},
    (rec.kind ? ('[' + rec.kind + '] ') : '')
      + (rec.text || '—'))));
}
async function runInsightPrefix() {
  const v0 = S.ver;
  const ratesEl = $('ins-px-rates');
  const dramEl = $('ins-px-dram');
  const hostEl = $('ins-px-hostbw');
  const nvmeEl = $('ins-px-nvme');
  const m = model();
  syncPrefixInputs();
  if (!pxIsLlm(m)) {
    $('ins-px-status').textContent = '错误：' + pxNoticeText(m);
    $('ins-px-status').dataset.done = '1';
    return;
  }
  const rates = pxReadRates(ratesEl, PX_LIST_MAX);
  const dram = pxReadOptFloat(dramEl, 0, PX_CAP_MAX);
  const hostBw = pxReadOptFloat(hostEl, 0, PX_BW_MAX);
  const nvmeBw = pxReadOptFloat(nvmeEl, 0, PX_BW_MAX);
  if (rates === undefined || dram === undefined || hostBw === undefined || nvmeBw === undefined) {
    $('ins-px-status').textContent = '错误：命中率网格和 Host DRAM / NVMe 容量与带宽须合法';
    $('ins-px-status').dataset.done = '1';
    return;
  }
  const sv = (S.sc && S.sc.serving) ? S.sc.serving : {};
  const layNow = (S.sc && S.sc.layout) ? S.sc.layout : {};
  const prompt = Number.isInteger(sv.prompt) && sv.prompt >= 1 ? sv.prompt
    : (Number.isInteger(sv.ctx) && sv.ctx >= 1 ? sv.ctx : null);
  const decode = Number.isInteger(sv.out_len) && sv.out_len >= 1 && sv.out_len <= PX_SERVING_MAX ? sv.out_len : null;
  const batchNow = Number.isInteger(sv.batch) && sv.batch >= 1 && sv.batch <= PX_SERVING_MAX ? sv.batch : null;
  const tpNow = Number.isInteger(layNow.tp) && layNow.tp >= 1 && layNow.tp <= PX_TP_MAX ? layNow.tp : null;
  const dtype = S.wiW ? String(S.wiW) : null;
  const kvDtype = S.wiKV ? String(S.wiKV) : null;
  const chip = S.preset ? String(S.preset) : null;
  $('ins-px-status').textContent = '计算中（Prefix Caching 前缀复用与多轮会话加速）…';
  delete $('ins-px-status').dataset.done;
  try {
    const r = await track(req('insight_prefix', '/api/insight_prefix', body({
      hit_rates: rates, host_dram_gb: dram, host_bw_gb_s: hostBw, nvme_bw_gb_s: nvmeBw,
      chip: chip, dtype: dtype, kv_dtype: kvDtype, tp: tpNow, batch: batchNow,
      prompt_len: prompt, decode_len: decode,
    })));
    if (!r) return;
    const sum = r.summary || {};
    const base = r.baseline || {};
    const lay = r.layout || {};
    const tiers = r.kv_pool_tiers || {};
    const hbm = tiers.hbm || {};
    const dramTier = tiers.host_dram || {};
    const nvme = tiers.nvme || {};
    const recs = r.recommendations || sum.recommendations || [];
    const p75 = pxCurveAt(r.hit_rate_curve, 0.75) || {};
    const p90 = pxCurveAt(r.hit_rate_curve, 0.90) || {};
    const bits = [
      r.summary_zh || sum.summary_zh || sum.recommendation || sum.headline || '—',
      (r.model_id || '—') + (r.prefix_insight ? ' · prefix insight' : ''),
      (r.chip || '—') + ' · ' + pxIntText(r.n_chips) + ' 芯片 · 映射 ' + (r.mapping || '—'),
      '布局 TP' + pxIntText(lay.tp) + ' PP' + pxIntText(lay.pp) + ' EP' + pxIntText(lay.ep)
        + ' DP' + pxIntText(lay.dp),
      'prompt ' + pxIntText(r.prompt_len)
        + ' · decode ' + pxIntText(r.decode_len)
        + (r.gen_len == null ? '' : (' · gen ' + pxIntText(r.gen_len)))
        + (r.output_len == null ? '' : (' · output_len ' + pxIntText(r.output_len)))
        + ' · batch ' + pxIntText(r.batch)
        + (r.batch_size == null ? '' : (' · batch_size ' + pxIntText(r.batch_size)))
        + (r.dtype ? (' · ' + String(r.dtype)) : '')
        + (r.kv_dtype ? (' · KV ' + String(r.kv_dtype)) : '')
        + ' · TP ' + pxIntText(r.tp),
      '命中率网格 ' + pxJoin(r.hit_rates),
      'Host DRAM ' + num(r.host_dram_gb) + ' GiB · Host BW ' + num(r.host_bw_gb_s)
        + ' GB/s · NVMe BW ' + num(r.nvme_bw_gb_s) + ' GB/s',
      '冷启动 TTFT ' + num(base.cold_ttft_ms) + ' ms · TPOT ' + num(base.tpot_ms)
        + ' ms · e2e ' + num(base.cold_e2e_ms) + ' ms',
      'HBM 容量 ' + num(base.hbm_capacity_gb) + ' GB · 权重 ' + num(base.weights_gb)
        + ' GB · 活跃 KV ' + num(base.active_kv_gb) + ' GB · 剩余 '
        + num(base.free_hbm_gb) + ' GB · 占用 ' + num(base.hbm_used_gb) + ' GB',
      '每 token KV ' + num(base.kv_bytes_per_token) + ' B · 单前缀 KV '
        + num(base.prefix_kv_mb) + ' MiB · KV cache ' + num(base.kv_cache_gb)
        + ' GB · HBM BW ' + num(base.hbm_bw_gb_s) + ' GB/s',
      (base.fits_hbm ? 'fits_hbm' : 'HBM 放不下'),
      pxTierName(hbm.tier) + ' 前缀槽 ' + pxIntText(hbm.prefix_slots)
        + ' · 容量 ' + pxIntText(hbm.capacity_tokens) + ' tokens'
        + (hbm.capacity_gb == null ? '' : (' · ' + num(hbm.capacity_gb) + ' GB'))
        + (hbm.bandwidth_gb_s == null ? '' : (' · ' + num(hbm.bandwidth_gb_s) + ' GB/s'))
        + (hbm.reload_ms_at_75pct_hit == null ? '' : (' · 75% 回刷 ' + num(hbm.reload_ms_at_75pct_hit) + ' ms'))
        + (hbm.beats_recompute === true ? ' · 回刷快于重算' : (hbm.beats_recompute === false ? ' · 重算快于回刷' : '')),
      '75% TTFT 加速 ' + pxSpeed(p75.ttft_speedup_hbm)
        + ' · 90% TTFT 加速 ' + pxSpeed(p90.ttft_speedup_hbm),
      pxTierName(dramTier.tier) + ' 裁决 ' + pxVerdict(r.recompute_vs_dram_verdict)
        + '（beats_recompute=' + String(dramTier.beats_recompute) + '）'
        + (dramTier.capacity_gb == null ? '' : (' · ' + num(dramTier.capacity_gb) + ' GB'))
        + (dramTier.capacity_tokens == null ? '' : (' · ' + pxIntText(dramTier.capacity_tokens) + ' tokens'))
        + (dramTier.prefix_slots == null ? '' : (' · ' + pxIntText(dramTier.prefix_slots) + ' 槽'))
        + (dramTier.bandwidth_gb_s == null ? '' : (' · ' + num(dramTier.bandwidth_gb_s) + ' GB/s'))
        + (dramTier.reload_ms_at_75pct_hit == null ? '' : (' · 75% 回刷 ' + num(dramTier.reload_ms_at_75pct_hit) + ' ms')),
      pxTierName(nvme.tier) + ' 裁决 ' + pxVerdict(r.recompute_vs_nvme_verdict)
        + '（beats_recompute=' + String(nvme.beats_recompute) + '）'
        + (nvme.capacity_gb == null ? '' : (' · ' + num(nvme.capacity_gb) + ' GB'))
        + (nvme.capacity_tokens == null ? '' : (' · ' + pxIntText(nvme.capacity_tokens) + ' tokens'))
        + (nvme.prefix_slots == null ? '' : (' · ' + pxIntText(nvme.prefix_slots) + ' 槽'))
        + (nvme.bandwidth_gb_s == null ? '' : (' · ' + num(nvme.bandwidth_gb_s) + ' GB/s'))
        + (nvme.reload_ms_at_75pct_hit == null ? '' : (' · 75% 回刷 ' + num(nvme.reload_ms_at_75pct_hit) + ' ms')),
      r.chips && r.chips.length ? ('芯片目录 ' + r.chips.length) : '',
      r.basis || 'evaluate() after serving.prompt / ctx / phase / batch replacement',
      '评估 ' + pxIntText(r.evals) + ' 次',
    ].filter(Boolean);
    $('ins-px-summary').textContent = bits.join(' · ');
    put($('ins-px-recs'), pxRecs(recs));
    put($('ins-px-kpis'),
      kpi('冷启动 TTFT',
        pxNum(base.cold_ttft_ms, 'ms'),
        'TPOT ' + num(base.tpot_ms) + ' ms · e2e ' + num(base.cold_e2e_ms) + ' ms'
          + (base.fits_hbm ? ' · fits_hbm' : ' · HBM 放不下'),
        base.fits_hbm === false ? 'warn' : 'good'),
      kpi('HBM 前缀池',
        pxNum(base.free_hbm_gb, 'GB'),
        pxIntText(hbm.prefix_slots) + ' 前缀槽 · '
          + pxIntText(hbm.capacity_tokens) + ' tokens · 带宽 '
          + num(hbm.bandwidth_gb_s) + ' GB/s',
        ''),
      kpi('单前缀 KV',
        pxNum(base.prefix_kv_mb, 'MiB'),
        '每 token ' + num(base.kv_bytes_per_token) + ' B · KV cache '
          + num(base.kv_cache_gb) + ' GB',
        ''),
      kpi('75% HBM TTFT 加速',
        pxSpeed(p75.ttft_speedup_hbm),
        (p75.hit_rate == null ? '本次网格未包含 0.75'
          : ((p75.ttft_hbm_hit_ms == null ? '—' : ('命中 TTFT ' + num(p75.ttft_hbm_hit_ms) + ' ms'))
            + (p75.prefill_compute_saved_pct == null ? '' : (' · 节省 ' + pxPct(p75.prefill_compute_saved_pct))))),
        ''),
      kpi('90% HBM TTFT 加速',
        pxSpeed(p90.ttft_speedup_hbm),
        (p90.hit_rate == null ? '本次网格未包含 0.90'
          : ((p90.ttft_hbm_hit_ms == null ? '—' : ('命中 TTFT ' + num(p90.ttft_hbm_hit_ms) + ' ms'))
            + (p90.prefill_compute_saved_pct == null ? '' : (' · 节省 ' + pxPct(p90.prefill_compute_saved_pct))))),
        ''),
      kpi('Host DRAM 裁决',
        pxVerdict(r.recompute_vs_dram_verdict),
        '75% 回刷 ' + num(dramTier.reload_ms_at_75pct_hit) + ' ms · '
          + num(r.host_bw_gb_s) + ' GB/s · '
          + (dramTier.beats_recompute ? '回刷快于重算' : '重算快于回刷'),
        dramTier.beats_recompute ? 'good' : 'warn'),
      kpi('NVMe 裁决',
        pxVerdict(r.recompute_vs_nvme_verdict),
        '75% 回刷 ' + num(nvme.reload_ms_at_75pct_hit) + ' ms · '
          + num(r.nvme_bw_gb_s) + ' GB/s · '
          + (nvme.beats_recompute ? '回刷快于重算' : '重算快于回刷'),
        nvme.beats_recompute ? 'good' : 'warn'));
    put($('ins-px-curve'), pxCurveTable(r.hit_rate_curve));
    put($('ins-px-tiers'), pxTierTable(tiers));
    put($('ins-px-work'), pxWorkTable(r.workloads));
    $('ins-px-status').textContent = '完成 · ' + (r.model_id || '—')
      + (base.cold_ttft_ms == null ? '' : (' · 冷 TTFT ' + num(base.cold_ttft_ms) + ' ms'))
      + (p75.ttft_speedup_hbm == null ? '' : (' · 75% ' + pxSpeed(p75.ttft_speedup_hbm)))
      + (hbm.prefix_slots == null ? '' : (' · 前缀槽 ' + pxIntText(hbm.prefix_slots)))
      + staleTag(v0);
    $('ins-px-status').dataset.done = '1';
  } catch (e) {
    const raw = e && e.message ? e.message : String(e);
    $('ins-px-status').textContent = '错误：' + pxErrText(raw);
    $('ins-px-status').dataset.done = '1';
  }
}

/* 0.276: real-time streams per card vs SLC size (/api/insight_speech_streams) */
const SPS_OUT = ['moshiko-7b', 'moshika-7b', 'kimi-audio-7b-instruct', 'kimi-audio-7b', 'step-audio-2-mini', 'step-audio-2-mini-base', 'step-audio-2-mini-think', 'qwen2.5-omni-7b', 'qwen2.5-omni-3b', 'qwen3-omni-30b-a3b', 'moss-tts', 'cosyvoice2-0.5b',
  'fun-cosyvoice3-0.5b-2512', 'fireredtts3-base', 'drama-3', 'ming-3.0-tts-tiny', 'ming-3.0-tts-0.5b', 'ming-omni-tts-0.5b',
  'qwen3-tts-0.6b-base', 'qwen3-tts-1.7b-base', 'qwen3-tts-0.6b-custom-voice', 'qwen3-tts-1.7b-custom-voice', 'qwen3-tts-1.7b-voice-design',  // 0.338
  'index-echo-s2st-2b', 'index-echo-s2st-9b'];  // 0.339 +moshika +step-base/think +omni-3b
function speechStreamsCell(c) {
  const lim = { realtime: '实时', memory: '容量', cap: '上限' }[c.lm_limit] || c.lm_limit;
  const tip = `LM 卡 ${c.streams_lm} 路（线性预测 ${c.streams_lm_pred}，止于${lim}）`
    + (c.streams_speech_card != null ? ` · 语音卡 ${c.streams_speech_card} 路/卡 × ${c.speech_cards ?? '—'} 张` : '') + ` · 共 ${c.cards} 张卡`;
  return h('td', { title: tip, style: c.streams ? '' : 'color:var(--warn)' },
    c.streams ? `${num(c.streams_per_card)}${c.capped ? '+' : ''}` : '0');
}
// 0.277: one request per model (rows render as they land; the slow lane stays interleavable between models); a new
// click supersedes the run (req drops the old reply, the static build frees its worker); a scenario edit marks it stale
const SPS_ASR = ['qwen2-audio-7b-instruct', 'qwen3-asr-1.7b', 'fun-asr-nano-2512', 'whisper-large-v3',
  'whisper-large-v3-turbo', 'ming-3.0-asr-tiny',
  'omniasr-llm-300m-v2', 'omniasr-llm-1b-v2', 'omniasr-llm-3b-v2', 'omniasr-llm-7b-v2',
  'whisper-tiny', 'whisper-base', 'whisper-small', 'whisper-medium', 'whisper-large', 'whisper-large-v2',
  'qwen3-asr-0.6b', 'qwen2-audio-7b', 'whisper-tiny.en', 'whisper-base.en', 'whisper-small.en', 'whisper-medium.en',
  'distil-whisper-small.en', 'distil-whisper-medium.en', 'distil-whisper-large-v2', 'distil-whisper-large-v3',
  'distil-whisper-large-v3.5', 'step-audio-2-r1.1', 'qwen3-omni-30b-a3b-thinking', 'qwen3-omni-30b-a3b-captioner'];  // 0.336 OmniASR; 0.357 Whisper family; 0.360 speech siblings
let spsRun = 0;
async function runInsightSpeechStreams() {
  const run = ++spsRun, v0 = S.ver, t0 = performance.now();
  const gib = $('ins-sps-gib').value.split(',').map((x) => Number(x.trim())).filter((x) => Number.isFinite(x) && x >= 0);
  const slc = gib.length ? gib : [0, 1, 2, 4, 8];
  const models = $('ins-sps-asr').checked ? SPS_OUT.concat(SPS_ASR) : SPS_OUT;
  const st = $('ins-sps-status');
  st.textContent = `计算中（0/${models.length} 模型 × ${slc.length} 档，逐点重算）…`;
  delete st.dataset.done;
  const tb = h('tbody', {});
  const b0 = body({ slc_gib: slc });     // 0.285: one scenario snapshot for every row (an edit mid-run must not mix chips)
  put($('ins-sps-tbl'), h('thead', {}, h('tr', {}, h('th', {}, '模型'), h('th', {}, '类型'),
    ...slc.map((g) => h('th', {}, `SLC ${num(g)} GiB`)), h('th', {}, '首次实时'))), tb);
  try {
    for (let i = 0; i < models.length; i++) {
      const r = await track(req('insight_speech_streams', '/api/insight_speech_streams', { ...b0, models: [models[i]] }));
      if (!r || run !== spsRun) return;          // superseded (new click / cancelled): the newer run owns the panel
      if (i === 0) $('ins-sps-summary').textContent = `${r.chip} · ${r.mem_id} · 单元格 = 实时路数 / 卡（LM 卡 + 所需语音卡；悬停看 LM / 语音卡路数）`
        + ` · 上限 ${r.max_streams} 路（+）· ${r.method}`;
      for (const x of r.rows || []) tb.appendChild(h('tr', {}, h('td', {}, x.model), h('td', {}, x.kind),
        ...x.curve.map(speechStreamsCell),
        h('td', {}, x.first_realtime_slc_gib != null ? `${num(x.first_realtime_slc_gib)} GiB` : '—')));
      st.textContent = `${i + 1 < models.length ? '计算中' : '完成'} · ${i + 1}/${models.length} 模型 × ${slc.length} 档 · `
        + `${((performance.now() - t0) / 1000).toFixed(1)} s${staleTag(v0)}`;
    }
    st.dataset.done = '1';
  } catch (e) {
    if (run === spsRun) { st.textContent = '错误：' + e.message; st.dataset.done = '1'; }
  }
}

/* 0.262/0.263: J/token-optimal SLC size under energy.sram_temp_C; optional 25/85 °C compare */
async function runInsightSlc(cmp) {
  const v0 = S.ver;
  $('ins-slc-status').textContent = cmp ? '计算中（25 °C + 85 °C × 逐 GiB）…' : '计算中（逐 GiB × 每个模型）…';
  delete $('ins-slc-status').dataset.done;
  try {
    const ms = $('ins-models').value.split(',').map((x) => x.trim()).filter(Boolean);
    const payload = { ...(ms.length ? { models: ms } : { models: [S.sc.model] }), policy: $('ins-slc-pol').value };
    if (cmp) payload.temps = [25, 85];
    const r = await track(req('insight_slc', '/api/insight_slc', body(payload)));
    if (!r) return;
    if (r.compare) {
      const notes = (r.notes || []).join('；');
      $('ins-slc-summary').textContent = `策略 ${r.policy} · 漏电计入 ${r.leak_charged ? '是' : '否'} · 结温对比 ${r.temps.join('/')} °C`
        + (notes ? ' · ' + notes : '');
      put($('ins-slc-tbl'), h('thead', {}, h('tr', {},
        ['结温 °C', '模型', 'J 最优 GiB', 'J/单位', '时间最优 GiB', 'J 交叉 GiB'].map((x) => h('th', {}, x)))),
        h('tbody', {}, (r.summary || []).map((row) => row.error
          ? h('tr', {}, h('td', {}, num(row.temp_C)), h('td', {}, row.model), h('td', { colspan: 4 }, row.error))
          : h('tr', {}, h('td', {}, num(row.temp_C)), h('td', {}, row.model),
              h('td', {}, String(row.opt_J_gib)), h('td', {}, sci(row.opt_J)),
              h('td', {}, String(row.opt_time_gib)),
              h('td', {}, row.crossover_gib != null ? String(row.crossover_gib) : '无')))));
      $('ins-slc-status').textContent = `完成 · 对比 · ${r.domain} · ${r.chip}${staleTag(v0)}`;
      $('ins-slc-status').dataset.done = '1';
      return;
    }
    const m0 = (r.models || []).find((x) => !x.error) || r.models[0];
    const notes = (r.notes || []).join('；');
    $('ins-slc-summary').textContent = (!m0 || m0.error) ? ('错误：' + ((m0 && m0.error) || '无结果'))
      : (`结温 ${num(r.sram_temp_C)} °C · 策略 ${r.policy} · 漏电计入 ${r.leak_charged ? '是' : '否'} · `
        + `J 最优 ${m0.opt_J_gib} GiB（${sci(m0.opt_J)} J）· 时间最优 ${m0.opt_time_gib} GiB`
        + (m0.crossover_gib != null ? ` · J 交叉（>无 SLC）自 ${m0.crossover_gib} GiB` : ' · 无 J 交叉')
        + (notes ? ' · ' + notes : ''));
    const rows = (m0 && m0.curve) ? m0.curve : [];
    const timeH = r.domain === 'llm' ? 'TPOT ms' : '延迟 s';
    put($('ins-slc-tbl'), h('thead', {}, h('tr', {},
      ['GiB', 'J/单位', timeH, '漏电 W', 'SLC 命中', '放得下'].map((x) => h('th', {}, x)))),
      h('tbody', {}, rows.map((c) => {
        if (c.error) return h('tr', {}, h('td', {}, String(c.gib)), h('td', { colspan: 5 }, c.error));
        const mark = (c.gib === m0.opt_J_gib ? ' ←J' : '') + (c.gib === m0.opt_time_gib ? ' ←时' : '')
          + (m0.crossover_gib != null && c.gib === m0.crossover_gib ? ' ←交叉' : '');
        return h('tr', {}, h('td', {}, String(c.gib) + mark), h('td', {}, sci(c.J_tok)),
          h('td', {}, r.domain === 'llm' ? num(c.tpot_ms) : num(c.lat_s)),
          h('td', {}, c.leak_W != null ? num(c.leak_W) : '—'),
          h('td', {}, c.slc_frac != null ? num(c.slc_frac * 100) + '%' : '—'),
          h('td', {}, c.fits ? '是' : '否'));
      })));
    $('ins-slc-status').textContent = `完成 · ${r.domain} · ${r.chip} · ${(r.models || []).length} 模型${staleTag(v0)}`;
    $('ins-slc-status').dataset.done = '1';
  } catch (e) {
    $('ins-slc-status').textContent = '错误：' + e.message;
    $('ins-slc-status').dataset.done = '1';
  }
}

/* 0.299: NoC / on-chip movement energy vs engine count × topology (/api/insight_noc, core/noc_insight.py) */
async function runInsightNoc() {
  const v0 = S.ver;
  const sci = (x) => (x == null ? '—' : x === 0 ? '0' : x.toExponential(3));
  $('ins-noc-status').textContent = '计算中（引擎切分 × 拓扑 × decode/prefill）…';
  delete $('ins-noc-status').dataset.done;
  try {
    const pr = parseInt($('ins-noc-prompt').value, 10);
    const lk = $('ins-noc-link').value === '' ? null : +$('ins-noc-link').value;   // 0.303: NoC link B/cycle
    const r = await track(req('insight_noc', '/api/insight_noc', body({ ...(pr > 0 ? { prompt: pr } : {}), ...(lk != null && lk >= 0 ? { noc_link_Bpc: lk } : {}), ...($('ins-noc-routing').value ? { noc_routing: $('ins-noc-routing').value } : {}) })));
    if (!r) return;
    const best = Object.entries(r.best || {}).map(([ph, b]) => `${ph} J 最优 ${b.engines}×${b.array} ${b.topology}（${sci(b.J_per_unit)} J）`).join(' · ');
    $('ins-noc-summary').textContent = `${r.chip} · ${r.model} · ${num(r.macs)} MAC · SRAM ${num(r.sram_mib)} MiB · 路由 ${num(r.pJ_bit_hop_noc)} pJ/bit/跳 · 导线 ${num(r.pJ_bit_mm_onchip)} pJ/bit/mm`
      + (best ? ' · ' + best : '') + ((r.notes || []).length ? ' · ' + r.notes.join('；') : '');
    const pct = (x) => (x * 100).toFixed(1) + '%';
    put($('ins-noc-tbl'), h('thead', {}, h('tr', {},
      ['阶段', '引擎 × 阵列', '拓扑', 'J/单位', 'tok/s', 'NoC 拥塞损失', 'MAC', 'SRAM', '导线', 'NoC 路由', 'DRAM', '静态', 'NoC+链路占比', '中心 SRAM J'].map((x) => h('th', {}, x)))),
      h('tbody', {}, (r.rows || []).map((x) => x.error
        ? h('tr', {}, h('td', {}, x.phase), h('td', {}, `${x.engines}×${x.array}`), h('td', {}, x.topology), h('td', { colspan: 11 }, x.error))
        : h('tr', {}, h('td', {}, x.phase), h('td', {}, `${x.engines}×${x.array}` + (x.base ? ' ←当前' : '')), h('td', {}, x.topology),
            h('td', {}, sci(x.J_per_unit)), h('td', {}, num(x.tok_s)), h('td', {}, x.noc_penalty != null ? pct(x.noc_penalty) : '—'),
            ...['mac', 'sram', 'wire', 'noc', 'dram', 'static'].map((k) => h('td', {}, pct(x.share[k] || 0))),
            h('td', {}, pct(x.noc_share)), h('td', {}, x.central ? sci(x.central.J_per_unit) : '—')))));
    $('ins-noc-status').textContent = `完成 · ${(r.rows || []).length} 点${staleTag(v0)}`;
    $('ins-noc-status').dataset.done = '1';
  } catch (e) {
    $('ins-noc-status').textContent = '错误：' + e.message;
    $('ins-noc-status').dataset.done = '1';
  }
}

/* 0.300: energy-aware design search — throughput vs J/unit Pareto front (/api/insight_dse, core/energy_dse.py) */
function paretoChart(rows) {
  const pts = rows.filter((x) => x.thr != null && x.J_per_unit != null);
  if (!pts.length) return h('div', { class: 'empty' }, '无数据');
  const W = 760, H = 300, P = { l: 70, r: 20, t: 24, b: 40 };
  const xs = pts.map((p) => p.J_per_unit), ys = pts.map((p) => p.thr);
  const x0 = Math.min(...xs) * 0.97, x1 = Math.max(...xs) * 1.03, y1 = Math.max(...ys) * 1.08 || 1;
  const X = (v) => P.l + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - P.l - P.r);
  const Y = (v) => H - P.b - (v / y1) * (H - P.t - P.b);
  const ns = 'http://www.w3.org/2000/svg';
  const s = (tag, a, txt) => { const e = document.createElementNS(ns, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; return e; };
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', id: 'ins-dse-svg' });
  svg.append(s('line', { x1: P.l, y1: H - P.b, x2: W - P.r, y2: H - P.b, stroke: '#2e3f55' }));
  for (let i = 0; i <= 4; i++) {
    const yv = (y1 * i) / 4, xv = x0 + ((x1 - x0) * i) / 4;
    svg.append(s('line', { x1: P.l, x2: W - P.r, y1: Y(yv), y2: Y(yv), stroke: '#1f2b3b' }));
    svg.append(s('text', { x: P.l - 6, y: Y(yv) + 4, 'text-anchor': 'end', fill: '#8fa3b8', 'font-size': 11 }, num(yv)));
    svg.append(s('text', { x: X(xv), y: H - P.b + 16, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, xv.toExponential(2)));
  }
  svg.append(s('text', { x: W / 2, y: H - 4, 'text-anchor': 'middle', fill: '#8fa3b8', 'font-size': 11 }, 'J/单位（越左越省电 = perf/W 越高）'));
  svg.append(s('text', { x: 4, y: 12, fill: '#8fa3b8', 'font-size': 11 }, '吞吐 /s/卡'));
  const front = pts.filter((p) => p.front).sort((a, b) => a.J_per_unit - b.J_per_unit);
  if (front.length > 1) svg.append(s('polyline', { points: front.map((p) => `${X(p.J_per_unit)},${Y(p.thr)}`).join(' '), fill: 'none', stroke: '#34d399', 'stroke-width': 2 }));
  for (const p of pts) {
    const c = s('circle', { cx: X(p.J_per_unit), cy: Y(p.thr), r: p.base ? 6 : 4,
      fill: !p.feasible ? 'none' : p.front ? '#34d399' : '#5b6b80', stroke: p.base ? '#f59e0b' : !p.feasible ? '#ef4444' : 'none', 'stroke-width': 2 });
    c.append(s('title', {}, `${p.engines}×${p.array} · MAC×${p.mac_x} · SRAM ${num(p.sram_mib)} MiB · ${p.topology} · ${p.mem_id || ''} · SLC ${num(p.slc_mib || 0)} MiB` + (p.why ? ` · ${p.why}` : '')));
    svg.append(c);
  }
  return svg;
}
async function runInsightDse() {
  const v0 = S.ver;
  const sci = (x) => (x == null ? '—' : x === 0 ? '0' : x.toExponential(3));
  const list = (id) => $(id).value.split(/[,\s]+/).filter(Boolean).map(Number);
  const macs = list('ins-dse-macs'), sram = list('ins-dse-sram'), memn = list('ins-dse-memn'), freq = list('ins-dse-freq');
  const links = $('ins-dse-links') ? list('ins-dse-links') : [];      // 0.306: NoC link-width axis (optional)
  {
    const bad = links.length > 6 || links.some((x) => !isFinite(x) || x <= 0);
    $('ins-dse-links').classList.toggle('bad', bad);
    if (bad) return;
  }
  for (const [id, v] of [['ins-dse-macs', macs], ['ins-dse-sram', sram], ['ins-dse-memn', memn], ['ins-dse-freq', freq]]) {
    const bad = !v.length || v.length > 6 || v.some((x) => !isFinite(x) || x <= 0) || (id === 'ins-dse-freq' && v.some((x) => x < 0.15 || x > 1));
    $(id).classList.toggle('bad', bad);
    if (bad) return;
  }
  // 0.301: memory-side axes, workload mix, SLO, memory $/GB (all optional; empty = the scenario's own)
  const memT = $('ins-dse-mem').value.split(/[,\s]+/).filter(Boolean);
  const memcap = list('ins-dse-memcap'), slc = list('ins-dse-slc');
  const usd = {};
  let badUsd = false;
  for (const kv of $('ins-dse-usd').value.split(/[,\s]+/).filter(Boolean)) {
    const [k, v] = kv.split(':');
    if (!k || !isFinite(+v) || +v < 0) badUsd = true; else usd[k] = +v;
  }
  $('ins-dse-usd').classList.toggle('bad', badUsd);
  for (const [id, v] of [['ins-dse-memcap', memcap], ['ins-dse-slc', slc]]) {
    const bad = v.length > 8 || v.some((x) => !isFinite(x) || x < 0);
    $(id).classList.toggle('bad', bad);
    if (bad) return;
  }
  if (badUsd || memT.length > 12) return;
  $('ins-dse-status').textContent = '计算中（MAC × 引擎边长 × SRAM 网格）…';
  delete $('ins-dse-status').dataset.done;
  try {
    const ex = { mac_scales: macs, sram_scales: sram, power_mode: $('ins-dse-power').value, curve: $('ins-dse-curve').value };
    if (freq.length > 1 || freq[0] !== 1) ex.f_scales = freq;     // 0.302: DVFS operating point axis
    if (links.length) ex.noc_links = links;                        // 0.306: link width as an axis (wins over the single value)
    else if ($('ins-dse-link').value !== '' && +$('ins-dse-link').value >= 0) ex.noc_link_Bpc = +$('ins-dse-link').value;   // 0.303
    if ($('ins-dse-routing').value) ex.noc_routing = $('ins-dse-routing').value;   // 0.304
    if ($('ins-dse-phase').value) ex.phase = $('ins-dse-phase').value;
    {   // 0.308: chiplet partitioning (dies per package × D2D grade, split axis, reticle / package / yield)
      const dies = list('ins-dse-dies'), d2d = $('ins-dse-d2d').value.split(/[,\s]+/).filter(Boolean);
      const bad = dies.length > 5 || dies.some((x) => !Number.isInteger(x) || x < 1 || x > 16);
      $('ins-dse-dies').classList.toggle('bad', bad);
      if (bad) { $('ins-dse-status').textContent = ''; return; }
      if (dies.length) {
        ex.dies = dies;
        if (d2d.length) ex.d2d_stds = d2d;
        if (+$('ins-dse-d2dunits').value >= 1) ex.d2d_units = parseInt($('ins-dse-d2dunits').value, 10);
        ex.die_split = $('ins-dse-split').value;
        if ($('ins-dse-reticle').value !== '' && +$('ins-dse-reticle').value >= 0) ex.reticle_mm2 = +$('ins-dse-reticle').value;
        if ($('ins-dse-pkg').value) ex.pkg_mm2 = $('ins-dse-pkg').value;
        if (+$('ins-dse-d0').value > 0) ex.d0_per_cm2 = +$('ins-dse-d0').value;
        if (!$('ins-dse-clusters').checked) { ex.mono_clusters = false; ex.mem_edges_shoreline = false; }   // 0.309
      }
      // 0.313: buildability switches apply to every DSE (not only the chiplet branch; 0.312 sent include_unbuildable
      // only with dies set)
      if ($('ins-dse-unbuild') && $('ins-dse-unbuild').checked) ex.include_unbuildable = true;   // 0.312
      if ($('ins-dse-strict') && $('ins-dse-strict').checked) ex.shore_strict = true;            // 0.313
      if ($('ins-dse-cooling') && $('ins-dse-cooling').value) ex.cooling = $('ins-dse-cooling').value;   // 0.313
      if ($('ins-dse-cardscope') && $('ins-dse-cardscope').checked) ex.power_scope = 'card';            // 0.316
      const kclu = list('ins-dse-kclu');                 // 0.310: NoC-cluster axis, cost per good package
      const badk = kclu.length > 5 || kclu.some((x) => !Number.isInteger(x) || x < 1 || x > 64);
      $('ins-dse-kclu').classList.toggle('bad', badk);
      if (badk) { $('ins-dse-status').textContent = ''; return; }
      if (kclu.length) ex.clusters = kclu;
      if ($('ins-dse-cost').value) ex.cost = ($('ins-dse-asm') && $('ins-dse-asm').value === 'flat') ? { preset: $('ins-dse-cost').value, asm_model: 'flat' } : $('ins-dse-cost').value;   // 0.319: assembly-yield switch
      if ($('ins-dse-tco') && $('ins-dse-tco').value) ex.tco = $('ins-dse-tco').value;            // 0.317 (needs cost)
    }
    if ($('ins-dse-topo').checked) ex.topologies = ['mesh', 'ring', 'crossbar'];
    if (memT.length) { ex.mem_types = memT; ex.mem_count_scales = memn; }
    if (memT.length && memcap.length) ex.mem_caps = memcap;
    if (slc.length) ex.slc_mibs = slc;
    const out = parseInt($('ins-dse-out').value, 10), tp = +$('ins-dse-tpot').value, tt = +$('ins-dse-ttft').value;
    if (out > 0) ex.mix_out_tokens = out;
    if (tp > 0) ex.slo_tpot_ms = tp;
    if (tt > 0) ex.slo_ttft_ms = tt;
    if (Object.keys(usd).length) ex.mem_usd_per_GB = usd;
    if (+$('ins-dse-maxusd').value > 0) ex.max_mem_usd = +$('ins-dse-maxusd').value;
    const dseBody = body(ex);
    S.dseBody = dseBody; S.dseRes = null;     // 0.320: the design verdict report re-runs this body
    S.dseVer = v0;                            // 0.322: report / compare statuses are stale against this
    dropReports();                            // 0.322: a new search drops reports of the previous one
    const r = await track(req('insight_dse', '/api/insight_dse', dseBody));
    if (!r) return;
    S.dseRes = r;
    const rows = r.rows || [];
    const u = rows.find((x) => x.unit)?.unit || '单位';
    const bp = r.best && r.best.perf_W, bt = r.best && r.best.thr;
    const desc = (b) => `${b.engines}×${b.array} · SRAM ${num(b.sram_mib)} MiB · ${b.topology} · ${b.mem_id} · SLC ${num(b.slc_mib)} MiB${b.f_op != null && b.f_op !== 1 ? ` · f×${b.f_op}` : ''}${(r.noc_links || []).length ? ` · NoC ${num(b.noc_link_Bpc)} B/周期` : ''}${b.dies > 1 ? ` · ${b.dies} 晶粒 ${b.d2d_std}` : ''}（${num(b.thr)} /s · ${sci(b.J_per_unit)} J）`;
    $('ins-dse-summary').textContent = `${r.chip} · ${r.model} · ${r.phase === 'mix' ? `混合（prompt ${r.mix.prompt} + 输出 ${r.mix.out_tokens}）` : r.phase} · 外存 ${(r.mems || []).length} 档 · SLC ${(r.slc_mibs || []).length} 档 · 频率 ${(r.f_scales || [1]).length} 档 · 可行 ${r.n_feasible}/${rows.length} 点 · 前沿 ${(r.front || []).length} 点`
      + (r.power_cap_W ? ` · 功耗预算 ${num(r.power_cap_W)} W（${r.power_mode === 'dvfs' ? 'DVFS 封顶' : '剔除'}；${r.power_scope === 'card' ? '按卡功耗，0.315 口径' : '按封装功耗：能耗 + 静态底功耗 + 稳压器损耗，与热判定同口径'}）` : '')
      + (r.cooling ? ` · 冷却 ${COOL_ZH[r.cooling] || r.cooling}：热超限 ${r.n_thermal_over} 点${r.include_unbuildable ? '（已纳入前沿）' : `，已移出前沿（其中 ${r.n_front_thermal_out || 0} 点本在前沿，表中标 ✗热）`}` : ' · 未选冷却方案：热 / 功耗只报告，不影响前沿')   // 0.316
      + (r.die_mm2 ? ` · 面积预算 ${num(r.die_mm2)} mm²` : '') + ((r.noc_links || []).length ? ` · NoC 链路轴 ${r.noc_links.map(num).join(' / ')} B/周期` : r.noc_link_Bpc ? ` · NoC 链路 ${num(r.noc_link_Bpc)} B/周期${r.noc_routing === 'xy' ? '（逐链路 XY）' : ''}` : '')
      + (bp ? ` · perf/W 最优 ${desc(bp)}` : '') + (bt ? ` · 吞吐最优 ${desc(bt)}` : '')
      + (r.chiplet ? ' · 单片 vs 拆分：' + (r.chiplet.compare || []).map((e) => {
        const v = { only_split: '仅拆分可行', split_both: '拆分吞吐与 J 均更优', split_thr: '拆分吞吐更高', split_J: '拆分 J 更低', mono: '单片更优', none: '均不可行' }[e.verdict] || e.verdict;
        const d = e.d_thr != null ? `（吞吐 ${(e.d_thr * 100).toFixed(1)}%，J ${(e.d_J * 100).toFixed(1)}%）` : e.mono_why ? `（单片：${e.mono_why}）` : '';
        const vf = e.verdict_flat && e.verdict_flat !== e.verdict ? `（对平面单片：${e.verdict_flat}）` : '';   // 0.309
        const vt = e.verdict_tco ? `；按 $/M：${{ split: '拆分更便宜', mono: '单片更便宜', only_split: '仅拆分可建', only_mono: '仅单片可建', none: '均不可建' }[e.verdict_tco] || e.verdict_tco}${e.d_tco != null ? `（${(e.d_tco * 100).toFixed(1)}%）` : ''}` : '';   // 0.317
        return `MAC×${e.mac_x} SRAM×${e.sram_x} ${e.mem_id} → ${v}${d}${vf}${vt}`;
      }).join('；') : '')
      + (r.costed ? ` · 成本前沿（吞吐↑ J↓ $/好封装↓）${rows.filter((x) => x.front_cost).length} 点` : '')
      + (r.tco ? ` · TCO（${r.tco.preset}）：$/M${(rows.find((x) => x.unit) || {}).unit || '单位'} 前沿（吞吐↑ $/M↓，只含可建点）${rows.filter((x) => x.front_tco).length} 点` + (r.tco.best != null ? `，最低 $${rows[r.tco.best].tco.usd_per_Munit.toPrecision(3)}（第 ${r.tco.best} 行，表中 ◆）` : '，无可建且已定价的点') : '')   // 0.317
      + ((r.notes || []).length ? ' · ' + r.notes.join('；') : '');
    if ($('ins-dse-sens')) {            // 0.318: sensitivity of the cheapest $/M row + verdict flips
      const el = $('ins-dse-sens');
      el.textContent = '';
      const sn = r.tco && r.tco.sens;
      if (sn) {
        el.append(h('div', {}, `第 ${sn.row} 行（${sn.row === r.tco.best ? '$/M 最低' : '所选'}）`));
        el.append(sensBars(sn, 'ins-dse-sens-bars'));
        const fl = ((r.chiplet && r.chiplet.compare) || []).filter((e) => (e.tco_flips || []).length);
        el.append(h('div', { class: 'small', id: 'ins-dse-sens-flips' }, fl.length
          ? '有出处区间内会翻转的单片 / 拆分 $/M 结论：' + fl.map((e) => `MAC×${e.mac_x} 边长 ${e.side} ${e.topology}（${e.verdict_tco}）：` + e.tco_flips.map((f) => f.thresholds.map((t) => `${f.label} ${num(t.at)} 处 ${t.from}→${t.to}`).join('，')).join('；')).join(' | ')
          : ((r.chiplet && r.chiplet.compare) || []).some((e) => e.verdict_tco === 'split' || e.verdict_tco === 'mono') ? '单片 / 拆分 $/M 结论在各输入的有出处区间内均不翻转（一次只动一个）' : ''));
        const jc = ((r.chiplet && r.chiplet.compare) || []).filter((e) => e.tco_corners && ['adverse', 'favourable'].some((sd) => e.tco_corners[sd] !== e.verdict_tco));   // 0.319
        el.append(h('div', { class: 'small', id: 'ins-dse-sens-corners' }, ((r.chiplet && r.chiplet.compare) || []).some((e) => e.tco_corners)
          ? (jc.length ? '联合角点翻转：' + jc.map((e) => `MAC×${e.mac_x} 边长 ${e.side} ${e.topology}：${e.verdict_tco} → 不利 ${e.tco_corners.adverse} / 有利 ${e.tco_corners.favourable}`).join(' | ') : '单片 / 拆分 $/M 结论在联合不利 / 有利角点均不翻转') : ''));
      }
    }
    put($('ins-dse-chart'), paretoChart(rows));
    const pct = (x) => (x * 100).toFixed(1) + '%';
    put($('ins-dse-tbl'), h('thead', {}, h('tr', {},
      ['前沿', '热 / 封装 W', 'MAC ×', '引擎 × 阵列', 'SRAM MiB', '拓扑', 'NoC B/周期', 'NoC mm² / W', '晶粒 × D2D', 'D2D GB/s', 'Σ mm² / 良率', '$/好封装', `$/M${u}`, `${u}/s/W`, '外存', 'GB/s', 'GB', 'SLC MiB', `${u}/s/卡`, `J/${u}`, `perf/W（${u}/J）`, 'W/卡', '工作点 f ×', '运行 f ×', 'mm²', 'TPOT ms', 'TTFT ms', '内存 $', 'MAC', 'SRAM', '导线', 'NoC', 'DRAM', '静态', '说明'].map((x) => h('th', {}, x)))),
      h('tbody', {}, rows.map((x) => h('tr', { class: x.front ? 'best' : '' },
        h('td', {}, x.front ? '★' : x.front_thermal_out ? '✗热' : x.front3 ? '☆' : x.front_usd ? '$' : ''),
        h('td', { title: x.thermal && (x.thermal.card_flux_ratio != null || x.thermal.flux_ratio != null) ? `热流 ${x.thermal.flux_W_mm2.toFixed(2)} W/mm²（卡级 ${(x.thermal.card_flux_ratio != null ? x.thermal.card_flux_ratio : x.thermal.flux_ratio).toFixed(2)}× 上限）` : '' },   // 0.316 / 0.351 card axis
          x.thermal && x.thermal.pkg_W != null ? `${x.thermal.feasible === false ? '✗ ' : x.thermal.feasible ? '✓ ' : ''}${num(x.thermal.pkg_W)}` : '—'),
        h('td', {}, String(x.mac_x)),
        h('td', {}, `${x.engines}×${x.array}` + (x.base ? ' ←当前' : '')), h('td', {}, num(x.sram_mib)), h('td', {}, x.topology),
        h('td', {}, x.noc_link_Bpc ? num(x.noc_link_Bpc) : '不限'),
        h('td', {}, x.noc_W != null ? `${x.noc_mm2 != null ? num(x.noc_mm2) : '—'} / ${num(x.noc_W)}` : '—'),
        h('td', {}, x.dies > 1 ? `${x.dies} × ${x.d2d_std}×${x.d2d_units}（${(x.die_split || '').toUpperCase()}）` : x.dies === 1 || x.clusters ? (x.clusters > 1 ? `单片×${x.clusters}簇` : '单片') : '—'),
        h('td', {}, x.d2d_GBps != null ? num(x.d2d_GBps) + (x.d2d_noc_capped ? '（NoC 限）' : '') : '—'),
        h('td', {}, x.si_mm2 != null ? num(x.si_mm2) + (x.die_yield != null ? ` / ${(x.die_yield * 100).toFixed(0)}%` : '') : '—'),
        h('td', { title: x.usd_good_pkg != null ? `硅 $${num(x.si_usd)} + 封装 $${num(x.pkg_usd)} + 测试 $${num(x.test_usd)}` : '' }, x.usd_good_pkg != null ? '$' + num(x.usd_good_pkg) + (x.front_cost ? ' ★' : '') : '—'),   // 0.310
        h('td', { title: x.tco ? (x.tco.usd_per_Munit != null ? `资本 $${num(x.tco.capex_usd)}（封装 $${num(x.tco.pkg_usd)} + 内存 $${num(x.tco.mem_usd)}）· 电 $${num(x.tco.energy_usd_per_yr)}/年 · 电占 ${((x.tco.share.energy || 0) * 100).toFixed(0)}%` : '缺 ' + (x.tco.missing || []).join('；')) : '' },   // 0.317
          x.tco && x.tco.usd_per_Munit != null ? '$' + x.tco.usd_per_Munit.toPrecision(3) + (x.best_tco ? ' ◆' : x.front_tco ? ' ★' : '') : '—'),
        h('td', {}, x.tco && x.tco.units_per_s_per_W != null ? num(x.tco.units_per_s_per_W) : '—'),
        h('td', {}, x.mem_id || '—'), h('td', {}, x.mem_GBps != null ? num(x.mem_GBps) : '—'), h('td', {}, x.mem_GB != null ? num(x.mem_GB) : '—'),
        h('td', {}, x.slc_mib != null ? num(x.slc_mib) : '—'),
        h('td', {}, x.thr != null ? num(x.thr) : '—'), h('td', {}, sci(x.J_per_unit)), h('td', {}, x.perf_W != null ? num(x.perf_W) : '—'),
        h('td', {}, x.W_card != null ? num(x.W_card) : '—'), h('td', {}, x.f_op != null ? x.f_op.toFixed(2) : '—'), h('td', {}, x.f_scale != null ? x.f_scale.toFixed(2) : '—'),
        h('td', {}, x.mm2 != null ? num(x.mm2) : '—'),
        h('td', {}, x.tpot_ms != null ? num(x.tpot_ms) : '—'), h('td', {}, x.ttft_ms != null ? num(x.ttft_ms) : '—'),
        h('td', {}, x.mem_usd != null ? num(x.mem_usd) : '—'),
        ...['mac', 'sram', 'wire', 'noc', 'dram', 'static'].map((k) => h('td', {}, x.share ? pct(x.share[k] || 0) : '—')),
        h('td', { class: 'l' }, x.why || [x.capped ? 'DVFS 封顶' : '', x.shoreline === 'tight' ? '外存岸线紧（占第三边起）' : '', x.why_shore ? '不可建（已纳入前沿）：' + x.why_shore : '', x.why_thermal ? '热不可建（已纳入前沿）：' + x.why_thermal : '', x.front_kgd ? '良率前沿' : ''].filter(Boolean).join('；'))))));
    $('ins-dse-status').textContent = `完成 · ${rows.length} 点${staleTag(v0)}`;
    $('ins-dse-status').dataset.done = '1';
  } catch (e) {
    $('ins-dse-status').textContent = '错误：' + e.message;
    $('ins-dse-status').dataset.done = '1';
  }
}

/* 0.157: datapath sizing headroom */
async function runInsightSizing() {
  const btn = $('ins-size-run');
  const v0 = S.ver;
  $('ins-size-status').textContent = '计算中（每个资源逐次减半再二分 × 每个模型）…';
  delete $('ins-size-status').dataset.done;
  try {
    const ms = $('ins-models').value.split(',').map((x) => x.trim()).filter(Boolean);
    const r = await track(req('insight_sizing', '/api/insight_sizing', body({ ...(ms.length ? { models: ms } : {}), joint: $('ins-size-joint').checked, unpriced: $('ins-size-unpriced').value, energy_tie: $('ins-size-energy').checked })));
    if (!r) return;
    const mz = (k) => (k === 'J_tok' ? '能耗' : (r.metrics[k] || k).replace(/ 加速$/, ''));
    const nv = (x, v) => (x.integer ? String(Math.round(v)) : num(v));   // 0.184: whole cores / packages
    put($('ins-size-tbl'), h('thead', {}, h('tr', {}, ['资源', '当前', '最小可行', '可缩到', '受限于', '省 mm²', 'DRAM B / 能耗（最差模型，× 当前）'].map((x) => h('th', {}, x)))),
      h('tbody', {}, r.resources.map((x) => h('tr', {}, h('td', {}, x.label), h('td', {}, `${nv(x, x.current)} ${x.unit}`),
        h('td', {}, `${nv(x, x.min_ok)} ${x.unit}`), h('td', {}, (x.floor_hit && !x.unit_floor ? '≤ ' : '') + num(x.frac * 100) + '%'),
        h('td', {}, x.unit_floor ? `已是最小值 1 ${x.unit}` : x.limited_by ? `${x.limited_by.model} · ${x.limited_by.metric === 'fits' ? '放不下' : mz(x.limited_by.metric)}${x.limited_by.gain ? ' ×' + num(x.limited_by.gain) : ''}` : '—（到搜索下限）'),
        h('td', {}, x.mm2_saved != null ? num(x.mm2_saved) : '—'), h('td', {}, trafficCell(x.traffic))))));
    const j = r.joint;
    $('ins-size-joint-sum').textContent = j ? `各项最小值同时生效：${j.all_minima_hold ? '仍在 ±1% 内' : `不成立（最差 ×${num(j.all_minima_worst_gain)}，${(j.all_minima_limited_by || []).join(' · ')}）`}；回退 ${j.backoffs.length} 步后 ${j.holds ? '成立' : '仍不成立'}（最差 ×${num(j.worst_gain)}）${j.mm2_saved_total != null ? `，合计省 ${num(j.mm2_saved_total)} mm²（贪心 ${num(j.greedy_mm2_saved)}）` : ''} · 搜索 ${j.search} · 排序 ${j.rank}` : '';
    const bd = r.binding;
    $('ins-size-binding').textContent = bd ? `受限资源（无单项余量）：${bd.binding.map((x) => x.label).join('、') || '无'}；余量最大：${bd.most_slack.slice(0, 2).map((x) => `${x.label} ${num(x.frac * 100)}%`).join('、') || '—'}${bd.joint_only && bd.joint_only.length ? `；仅联合时受限：${bd.joint_only.join('、')}` : ''}` : '';
    put($('ins-size-joint-tbl'), j ? h('thead', {}, h('tr', {}, ['资源', '单项最小', '联合可行', '可缩到', '省 mm²'].map((x) => h('th', {}, x)))) : '',
      j ? h('tbody', {}, j.resources.map((e) => h('tr', {}, h('td', {}, e.key), h('td', {}, num(e.solo_min)), h('td', {}, num(e.joint)), h('td', {}, num(e.frac * 100) + '%'), h('td', {}, e.mm2_saved != null ? num(e.mm2_saved) : '—')))) : '');
    $('ins-size-status').textContent = `完成 · ${r.domain} · ${r.chip} · ${r.mem_id} · ${r.layout}${staleTag(v0)}`;
    $('ins-size-status').dataset.done = '1';
  } catch (e) {
    $('ins-size-status').textContent = '错误：' + e.message;
    $('ins-size-status').dataset.done = '1';
  }
}
/* 0.148: greedy multi-step upgrade path */
async function runInsightPath() {
  const btn = $('ins-path-run');
  const v0 = S.ver;
  $('ins-path-status').textContent = '计算中（每步 × 每个旋钮 × 每个模型）…';
  delete $('ins-path-status').dataset.done;
  try {
    const ms = $('ins-models').value.split(',').map((x) => x.trim()).filter(Boolean);
    const extra = { metric: S.insMetric || (S.insight && S.insight.default_metric) || undefined, steps: Math.round(+$('ins-steps').value || 6), beam: $('ins-beam').checked ? 3 : 1 };
    if (ms.length) extra.models = ms;
    if ($('ins-maxcost').value !== '') extra.max_cost = +$('ins-maxcost').value;
    const r = await track(req('insight_path', '/api/insight_path', body(extra)));
    if (!r) return;
    S.insPath = r;
    paintInsightPath();
    setInsightPathExport();
    $('ins-path-status').textContent = `完成 · ${r.path.length} 步 · ${r.search} · 成本 = ${r.cost_unit}${staleTag(v0)}`;
    $('ins-path-status').dataset.done = '1';
  } catch (e) {
    $('ins-path-status').textContent = '错误：' + e.message;
    $('ins-path-status').dataset.done = '1';
  }
}
function paintInsightPath() {
  const r = S.insPath;
  if (!r) return;
  const last = r.path.length ? r.path[r.path.length - 1] : null;
  const ml = (r.metrics && r.metrics[r.metric]) || r.metric;
  put($('ins-path-summary'),
    h('div', {}, h('b', {}, `${ml}：`), last ? `${r.path.length} 步后 ×${num(last.cum_gain)}（几何平均，相对起点），累计成本 ${num(last.cum_cost)} ${r.cost_unit}`
      : '无可取的升级（没有旋钮在不使任何模型变差、且不超预算的前提下提升 > 1%）'),
    r.beam > 1 ? h('div', {}, `搜索：${r.search}；贪心为 ×${num(r.greedy_cum_gain)} @ ${num(r.greedy_cum_cost)}`) : null,
    (r.notes || []).length ? h('div', {}, '注：', r.notes.join('；')) : null,
    r.skipped.length ? h('div', {}, '跳过：', r.skipped.map((x) => `${x.model}（${x.error}）`).join('；')) : null,
    h('div', { class: 'muted' }, r.basis));
  put($('ins-path-tbl'), h('thead', {}, h('tr', {}, ['步', '旋钮', '本步增益', '累计增益', '本步成本（依据）', '累计成本', '增益/成本', '逐模型累计', '次优备选'].map((x) => h('th', {}, x)))),
    h('tbody', {}, r.path.map((p) => h('tr', {}, h('td', {}, String(p.step)), h('td', {}, p.label), h('td', {}, '×' + num(p.gain)),
      h('td', {}, '×' + num(p.cum_gain)), h('td', {}, `${num(p.cost)}（${p.cost_basis}）`), h('td', {}, num(p.cum_cost)), h('td', {}, num(p.gain_per_cost)),
      h('td', {}, p.models.map((x) => `${x.model} ×${num(x.cum)}`).join('，')),
      h('td', {}, p.alternatives.map((a) => `${a.key} ×${num(a.gain)}@${num(a.cost)}`).join('，') || '—')))));
}
function paintInsight() {
  const r = S.insight;
  if (!r) return;
  const m = S.insMetric || r.default_metric || Object.keys(r.metrics)[0];
  if (!$('ins-models').placeholder) $('ins-models').placeholder = r.default_models.join(', ');
  const rk = r.rank[m] || [], ra = r.rank_per_mm2[m] || [], hu = r.hurts[m] || [];
  const lab = (k) => (r.knobs.find((x) => x.key === k) || {}).label || k;
  put($('ins-summary'),
    h('div', {}, h('b', {}, `${r.domain} · ${r.metrics[m]}：最能改善的旋钮 `), rk.length ? rk.map((k, i) => (i ? ' > ' : '') + lab(k)).join('') : '无（全部在 ±1% 内）'),
    h('div', {}, '每 mm²（按你的面积密度）：', ra.length ? ra.map(lab).join(' > ') : (r.area ? '—' : '未填面积密度（预算 → mm²/MiB、mm²/kMAC、固定面积），不排序')),
    h('div', {}, '每焦耳（能耗表 / 预设，或 TDP×时间）：', (r.rank_per_J && r.rank_per_J[m] && r.rank_per_J[m].length) ? r.rank_per_J[m].map(lab).join(' > ') : (r.j_source ? '—' : '未填能耗（或选能耗预设）且未填 TDP')),
    h('div', {}, '每美元（电价 × ΔJ）：', (r.rank_per_usd && r.rank_per_usd[m] && r.rank_per_usd[m].length) ? r.rank_per_usd[m].map(lab).join(' > ') : (r.usd_per_kWh != null && r.j_source ? '—' : '未填电价（或选电价预设）或缺少 J 来源')),
    h('div', {}, '每单位 TCO（CapEx + OpEx）：', (r.rank_tco && r.rank_tco.length) ? r.rank_tco.map(lab).join(' > ') : (r.tco && Object.keys(r.tco).length ? '—' : '未填卡价 + 摊销年数')),
    hu.length ? h('div', {}, '变差：', hu.map(lab).join('；')) : null,
    (r.notes || []).length ? h('div', {}, '注：', r.notes.join('；')) : null,
    h('div', { class: 'muted' }, r.basis));
  const llm = r.domain === 'llm';
  const heads = llm
    ? ['模型', '布局', '特征', 'TTFT (ms)', 'TPOT (ms)', 'decode tok/s/卡', '瓶颈 d/p', '放得下']
    : ['模型', '布局', '特征', (r.metrics.lat || '延迟').replace(' 加速','') + ' (s)', (r.metrics.thr || '吞吐').replace(' 加速',''), '瓶颈', '放得下'];
  put($('ins-models-tbl'), h('thead', {}, h('tr', {}, heads.map((x) => h('th', {}, x)))),
    h('tbody', {}, r.models.map((x) => x.error ? h('tr', {}, h('td', {}, x.model), h('td', { colspan: heads.length - 1 }, '错误：' + x.error))
      : llm
        ? h('tr', {}, h('td', {}, x.model), h('td', {}, x.layout), h('td', {}, x.features.join('、')), h('td', {}, num(x.ttft * 1e3)),
            h('td', {}, num(x.tpot * 1e3)), h('td', {}, num(x.thr)), h('td', {}, `${x.bound_d} / ${x.bound_p}`), h('td', {}, x.fits ? '是' : '否'))
        : h('tr', {}, h('td', {}, x.model), h('td', {}, x.layout), h('td', {}, x.features.join('、')), h('td', {}, num(x.lat)),
            h('td', {}, num(x.thr)), h('td', {}, x.bound_d), h('td', {}, x.fits ? '是' : '否')))));
  const ks = [...r.knobs].sort((a, b) => (b.score[m] || 0) - (a.score[m] || 0));
  const mkeys = Object.keys(r.metrics);
  put($('ins-tbl'), h('thead', {}, h('tr', {}, ['旋钮', '成本类别', ...mkeys.map((q) => r.metrics[q].replace(/加速$/, '')), 'Δ面积 mm²', `${r.metrics[m]} 收益 / mm²`].map((x) => h('th', {}, x)))),
    h('tbody', {}, ks.map((k) => h('tr', { class: 'ins-row', 'data-key': k.key, onclick: () => paintInsightDetail(k.key) },
      h('td', {}, k.label), h('td', {}, INS_COST_ZH[k.cost]), ...mkeys.map((q) => h('td', { class: q === m ? 'b' : '' }, insX(k.score[q]))),
      h('td', {}, k.d_mm2 === null ? '—' : num(k.d_mm2)), h('td', {}, k.gain_per_mm2[m] === null ? '—' : pct(k.gain_per_mm2[m]))))));
  paintInsightDetail(ks[0] && ks[0].key);
  paintInsightSlcTemp(r);
  setInsightExport();
}
function paintInsightSlcTemp(r) {
  const box = $('ins-slc-temp'); if (!box) return;
  const st = r && r.slc_temp;
  if (!st || !st.recommend || !st.recommend.length) { box.hidden = true; put(box); return; }
  box.hidden = false;
  const rows = st.recommend;
  const apply = (gib, label) => {
    const b = h('button', { class: 'btn ghost', type: 'button', title: '写入左侧 SLC MiB（' + label + '）' },
                `应用 ${label} ${gib == null ? '—' : gib + ' GiB'}`);
    b.disabled = gib == null;
    b.addEventListener('click', () => {
      if (gib == null) return;
      const inp = $('c-slc_mib');
      if (inp) { inp.value = String(gib * 1024); inp.dispatchEvent(new Event('input', { bubbles: true })); }
      if (typeof schedule === 'function') schedule();
    });
    return b;
  };
  put(box,
    h('div', {}, h('b', {}, 'SLC 25/85 °C（随设计洞察）'), ` · 策略 ${st.policy} · 漏电计入`),
    h('div', { class: 'scroll' }, h('table', { class: 'tbl tight' },
      h('thead', {}, h('tr', {}, ['模型', 'J 最优 25 °C', '交叉 25 °C', 'J 最优 85 °C', '交叉 85 °C', '时间最优 25/85'].map((x) => h('th', {}, x)))),
      h('tbody', {}, rows.map((x) => h('tr', {},
        h('td', {}, x.model),
        h('td', {}, x.opt_J_gib_25C == null ? '—' : x.opt_J_gib_25C + ' GiB'),
        h('td', {}, x.crossover_gib_25C == null ? '—' : x.crossover_gib_25C + ' GiB'),
        h('td', {}, x.opt_J_gib_85C == null ? '—' : x.opt_J_gib_85C + ' GiB'),
        h('td', {}, x.crossover_gib_85C == null ? '—' : x.crossover_gib_85C + ' GiB'),
        h('td', {}, `${x.opt_time_gib_25C ?? '—'} / ${x.opt_time_gib_85C ?? '—'} GiB`)))))),
    h('div', { class: 'row' },
      apply(rows[0].opt_J_gib_25C, '25 °C J 最优'),
      apply(rows[0].opt_J_gib_85C, '85 °C J 最优'),
      h('span', { class: 'small muted' }, '写入第一个模型的推荐容量；完整曲线见下方「SLC 能耗最优」。')));
}
function paintInsightDetail(key) {
  const r = S.insight, k = r && r.knobs.find((x) => x.key === key);
  if (!k) return put($('ins-detail'));
  const mkeys = Object.keys(r.metrics);
  const pw = r.energy_provided ? 'Δ能耗/单位' : 'ΔDRAM 字节/单位';
  put($('ins-detail'), h('caption', {}, '逐模型：' + k.label + (k.inverted ? '（数值为「有」相对「无」）' : '')),
    h('thead', {}, h('tr', {}, ['模型', ...mkeys.map((q) => r.metrics[q].replace(/加速$/, '')), pw, 'ΔMAC/单位', '瓶颈', '瓶颈变化', '放得下'].map((x) => h('th', {}, x)))),
    h('tbody', {}, k.models.map((x) => x.error ? h('tr', {}, h('td', {}, x.model), h('td', { colspan: mkeys.length + 5 }, '错误：' + x.error))
      : h('tr', {}, h('td', {}, x.model), ...mkeys.map((q) => h('td', {}, insX(x[q]))),
        h('td', {}, pct(r.energy_provided ? x.d_J_tok : x.d_dram_B_tok)
          + (r.energy_provided && x.d_J_prefill != null ? ` · prefill ${pct(x.d_J_prefill)}` : '')), h('td', {}, pct(x.d_mac_tok)),
        h('td', {}, r.domain === 'llm' ? `${x.bound_d} / ${x.bound_p}` : x.bound_d), h('td', {}, x.bound_flip ? '是' : ''), h('td', {}, x.fits ? '是' : '否')))));
}

/* ------------------------------------------------------------------ tabs */
function activate(tab) {
  S.tab = tab;
  document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === tab));
  document.querySelectorAll('.tab').forEach((t) => (t.hidden = t.id !== 'tab-' + tab));
}

/* ------------------------------------------------------------------ init */
/* ------------------------------------------------------------------ 0.256 panel layout */
// Each label's caption (text + tags, everything before its first control) goes into one block so tags stay inline and
// controls bottom-align across a grid row; a label whose only control is a checkbox lays out as a row.
function wrapCaps() {
  for (const l of document.querySelectorAll('#panel label')) {
    if (l.classList.contains('inline') || l.querySelector(':scope > .cap')) continue;
    const ctrls = l.querySelectorAll('input, select');
    if (ctrls.length && [...ctrls].every((c) => c.type === 'checkbox')) { l.classList.add('chk'); continue; }
    const cap = document.createElement('span'); cap.className = 'cap';
    for (const n of [...l.childNodes]) {
      if (n.nodeType === 1 && (n.matches('input, select') || n.querySelector('input, select'))) break;
      cap.append(n);
    }
    if (cap.textContent.trim()) l.prepend(cap);
  }
}
const SEC_KEY = 'accel-dse.ui.sections';
function secState() { try { return JSON.parse(localStorage.getItem(SEC_KEY) || '{}'); } catch (e) { return {}; } }
function initSections() {
  const st = secState();
  for (const d of document.querySelectorAll('#panel details.sec')) {
    if (d.id in st) d.open = !!st[d.id];
    d.addEventListener('toggle', () => { const x = secState(); x[d.id] = d.open; try { localStorage.setItem(SEC_KEY, JSON.stringify(x)); } catch (e) { /* private mode */ } });
  }
  const all = (open) => document.querySelectorAll('#panel details.sec').forEach((d) => { d.open = open; });
  $('sec-open-all').addEventListener('click', () => all(true));
  $('sec-close-all').addEventListener('click', () => all(false));
}
function filledIn(id) {      // fields the user filled in a section (budget / energy have no defaults: empty = not counted)
  let n = 0;
  for (const c of $(id).querySelectorAll('input, select')) {
    if (c.type === 'checkbox') n += c.checked ? 1 : 0;
    else if (c.value !== '' && !(c.tagName === 'SELECT' && c.closest('.seg'))) n += 1;
  }
  return n;
}
function paintPanel() {
  if (!S.sc || !S.cat) return;
  const sv = S.sc.serving, k = sv.spec_k || 0, L = S.sc.layout, m = model();
  // speculative decoding: the draft / acceptance / tree knobs only matter once k ≥ 1; the tree acceptance model only for a tree
  document.querySelectorAll('#sec-spec .spec-adv').forEach((e) => (e.hidden = !k));
  document.querySelectorAll('#sec-spec .spec-tree').forEach((e) => (e.hidden = !k || !((sv.spec_topk || 1) > 1 || sv.spec_draft_tokens)));
  $('spec-off-note').hidden = !!k;
  const set = (id, t) => { const e = $(id); if (e) e.textContent = t; };
  if (m) {
    const full = isFull(m), w = S.sc.workload || {};
    set('sec-model-sum', m.id + (S.wiW || S.wiKV ? ' · what-if dtype' : ''));
    const bt = S.best ? 'batch 自动' : `batch ${sv.batch}`;
    set('sec-workload-sum', full ? bt
      : `${sv.phase} · ${bt} · ${sv.phase === 'prefill' ? 'prompt ' + sv.prompt : 'ctx ' + sv.ctx}${m.loop_default ? ` · 循环 ${w.loops || m.loop_default}` : ''}`);
    set('sec-spec-sum', k ? `k ${k}${sv.draft_model ? ' · 草稿 ' + sv.draft_model : ''}${(sv.spec_topk || 1) > 1 ? ' · 树 topk ' + sv.spec_topk : ''}${sv.spec_sampling === 'sampled' ? ' · sampled' : ''}` : '关');
  }
  set('sec-serve-sum', [S.sc.pd && S.sc.pd.enabled ? 'PD 分离' : '合并', S.sc.host_step_us || S.sc.host_seq_us ? '主机开销' : ''].filter(Boolean).join(' · '));
  set('sec-par-sum', `${cards()} 卡 · PP${L.pp} TP${L.tp} DP${L.dp}${L.ep > 1 ? ' EP' + L.ep : ''}${(L.sp || 1) > 1 ? ' SP' + L.sp : ''}${(L.cp || 1) > 1 ? ' CP' + L.cp : ''}${S.sc.d2d_enabled ? ' · D2D' : ''}${S.sc.node_cards ? ` · ${S.sc.node_cards} 卡/节点` : ''}`);
  set('sec-chip-sum', `${S.preset} · ${S.sc.mem_id || ''} · ${S.sc.mapping || ''}`);
  {   // 0.256 nested 高级芯片参数 fold: dispatch / kernel launch / SLC / attention format at a glance
    const v = (id) => ($(id) ? $(id).value : ''), opt = (id) => { const e = $(id); return e && e.selectedIndex >= 0 ? e.options[e.selectedIndex].text : ''; };
    const kus = +v('c-kernel_us') || 0, slc = +v('c-slc_mib') || 0;
    set('sec-chip-adv-sum', [`派发 ${v('c-dispatch') ? opt('c-dispatch').split(' ')[0] : '理想'}`, kus ? `kernel ${kus} µs` : '',
      slc ? `SLC ${slc} MiB` : 'SLC 无', v('c-attn_fmt') ? '原生 KV 注意力' : '',
      +v('c-noc_link_Bpc') ? `NoC ${v('c-noc_link_Bpc')} B/周期` : ''].filter(Boolean).join(' · '));   // 0.306
  }
  for (const id of ['sec-budget', 'sec-energy']) { const n = filledIn(id); set(id + '-sum', n ? `已填 ${n} 项` : '未填（不计）'); }
  syncQuantInputs();
  syncSpecInputs();
  syncPdInputs();
  syncSramInputs();
  syncPowerTcoInputs();
  syncContextInputs();
  syncMoeInputs();
  syncOmniInputs();
  syncGenInputs();
  syncChipInputs();
  syncBioInputs();
  syncRooflineInputs();
  syncBatchInputs();
  syncPrefixInputs();
}
// metric cards: notes clamp to 3 lines; a card whose note overflows gets an expand toggle (full text also on hover)
function markKpis() {
  for (const c of document.querySelectorAll('#kpis .kpi')) {
    const s = c.querySelector('.s');
    if (!s) continue;
    const more = c.classList.contains('open') || s.scrollHeight > s.clientHeight + 2;
    c.classList.toggle('more', more);
    if (more) s.title = s.textContent; else s.removeAttribute('title');
  }
}
function initKpis() {
  const k = $('kpis');
  new MutationObserver(() => requestAnimationFrame(markKpis)).observe(k, { childList: true });
  window.addEventListener('resize', () => requestAnimationFrame(markKpis));
  k.addEventListener('click', (e) => {
    const c = e.target.closest('.kpi.more');
    if (c && !getSelection().toString()) { c.classList.toggle('open'); S.kpiOpen = S.kpiOpen || {}; S.kpiOpen[c.querySelector('.l').textContent] = c.classList.contains('open'); }
  });
  // keep a card the user expanded open across re-evaluations
  new MutationObserver(() => {
    for (const c of k.querySelectorAll('.kpi')) { const l = c.querySelector('.l'); if (l && S.kpiOpen && S.kpiOpen[l.textContent]) c.classList.add('open'); }
  }).observe(k, { childList: true });
}
async function init() {
  wrapCaps(); initSections(); initKpis();
  try {
    const [health, cat, models] = await Promise.all([req('h', '/api/health'), req('c', '/api/catalog'), req('m', '/api/models')]);
    S.cat = cat;
    S.models = models.models;
    S.offline = models.offline;
    S.catalog = models.catalog;
    S.unlisted = models.unlisted;
    for (const m of S.models) S.byId[m.id] = m;
    $('ver').textContent = 'v' + health.version;
    S.version = health.version;
    $('honesty-chip').title = cat.honesty;
    $('honesty-text').textContent = cat.honesty;
    S.sc = JSON.parse(JSON.stringify(cat.defaults));
    delete S.sc.chip;
    // UI default: LPDDR-class memory → 100 ms TPOT SLO and auto batch, so the opening scenario is feasible and meets its SLO
    S.sc.serving.tpot_slo_ms = 100;
    S.best = true;
    const mi = await req('mi', '/api/memory', { id: S.sc.mem_id });
    S.memInfo = mi;
    S.mem = { ...mi.fields };
  } catch (e) { showErr('初始化失败：' + e.message); return; }

  fillModels();
  // 0.205: a preset carries its default memory pairing (chip.default_mem) — switching presets applies it (one eval,
  // scheduled by applyMem after the memory resolves, so no eval runs on the old pairing)
  seg('chip-preset', Object.keys(S.cat.chips).map((k) => [k, k]), () => S.preset, (v) => {
    S.preset = v; S.chipOver = {}; S.mixed = []; onPreset(); syncInputs();
    const dm = S.cat.chips[v].default_mem || S.cat.mem_legacy_default || 'lpddr5x_4x64_8533_16g';
    if (!S.memInfo || S.memInfo.id !== dm) applyMem(dm); else schedule();
  });
  for (const k of ['freq_ghz', 'sram_mib', 'state_sram_mib', 'sram_port_Bpc', 'sram_port_Bpc_per_engine', 'gemv_macs', 'mac_eff', 'acc_kib', 'slc_mib', 'slc_GBps', 'kernel_us', 'dispatch_us', 'clk_ungated_share', 'noc_link_Bpc']) {
    const nullable = k === 'sram_port_Bpc' || k === 'acc_kib' || k === 'gemv_macs' || k === 'sram_port_Bpc_per_engine' || k === 'kernel_us' || k === 'dispatch_us' || k === 'clk_ungated_share' || k === 'noc_link_Bpc';
    bindNumber('c-' + k, () => chipVal(k), (x) => { if (x === null) delete S.chipOver[k]; else S.chipOver[k] = x; if (k === 'freq_ghz') onPreset(); },
      { int: k === 'gemv_macs', nullable });
  }
  seg('mapping', S.cat.mappings.map((m) => [m.id, m.label]), () => S.sc.mapping, (v) => { S.sc.mapping = v; $('mapping-desc').textContent = MAP_DESC[v]; schedule(); });
  $('mapping-desc').textContent = MAP_DESC[S.sc.mapping];
  for (const k of ['pp', 'tp', 'dp', 'ep', 'etp', 'sp']) {
    $('l-' + k).dataset.after = 'layout';
    bindNumber('l-' + k, () => S.sc.layout[k], (x) => { S.sc.layout[k] = x; AFTER.lastLayout = k; }, { int: true });
  }
  $('l-cp').dataset.after = 'layout';
  bindNumber('l-cp', () => S.sc.layout.cp || 1, (x) => { if (x > 1) S.sc.layout.cp = x; else delete S.sc.layout.cp; AFTER.lastLayout = 'cp'; }, { int: true });
  bindNumber('l-cards', cards, (x) => { setCards(x); for (const k of ['pp', 'tp', 'dp', 'ep', 'etp', 'sp', 'cp']) $('l-' + k)._sync(); cardsNote(); }, { int: true });
  for (const k of ['frames', 'height', 'width', 'steps', 'cfg', 'seq_len', 'msa', 'recycles', 'samples'])   // empty = release default (0)
    bindNumber('w-' + k, () => S.sc.workload[k] || null, (x) => (S.sc.workload[k] = x === null ? 0 : x), { int: true, nullable: true });
  for (const k of ['ref_images', 'ref_width', 'ref_height'])   // 0.252: 0 / empty = text-to-image / the output size
    bindNumber('w-' + k, () => S.sc.workload[k] || null, (x) => { if (x) S.sc.workload[k] = x; else delete S.sc.workload[k]; }, { int: true, nullable: true });
  bindNumber('w-psteps', () => S.sc.workload.steps || null, (x) => (S.sc.workload.steps = x === null ? 0 : x), { int: true, nullable: true });
  for (const k of ['clip_slo_s', 'seq_slo_ms', 'fold_slo_s']) bindNumber('w-' + k, () => S.sc.workload[k], (x) => (S.sc.workload[k] = x));
  bindNumber('w-host_GBps', () => S.sc.workload.host_GBps, (x) => (S.sc.workload.host_GBps = x));
  // 0.167: at most steps − forced (teacache: first + last; teacache_ret: first 5) — the server refuses more
  const skipCap = () => { const m = model(), st = S.sc.workload.steps || (m && m.workload && m.workload.steps) || 0;
    return Math.max(0, st - (S.sc.workload.step_cache === 'teacache_ret' ? 5 : 2)); };
  bindNumber('w-step_skip', () => S.sc.workload.step_skip || 0, (x) => { if (x) S.sc.workload.step_skip = x; else delete S.sc.workload.step_skip; },
    { int: true, check: (x) => x >= 0 && x <= skipCap() });
  $('w-mode_cache').addEventListener('change', (e) => {     // 0.255: off = reference (omitted from the scenario)
    if (e.target.value === 'on') S.sc.workload.mode_cache = 'on'; else delete S.sc.workload.mode_cache; schedule(); });
  $('w-cfg_branches').addEventListener('change', (e) => {   // 0.260: ref = default (omitted from the scenario)
    if (e.target.value === 'same') S.sc.workload.cfg_branches = 'same'; else delete S.sc.workload.cfg_branches; schedule(); });
  $('w-step_cache').addEventListener('change', (e) => { if (e.target.value === 'teacache') delete S.sc.workload.step_cache; else S.sc.workload.step_cache = e.target.value;
    if ((S.sc.workload.step_skip || 0) > skipCap()) { S.sc.workload.step_skip = skipCap(); $('w-step_skip')._sync(); } schedule(); });
  bindNumber('w-host_TFLOPS', () => S.sc.workload.host_TFLOPS, (x) => (S.sc.workload.host_TFLOPS = x));
  for (const k of ['sram_mib', 'macs', 'tflops', 'cards', 'power_W_card', 'usd_per_kWh', 'tdp_W_card', 'card_usd', 'amort_years', 'pue', 'dram_GiB', 'die_mm2', 'mm2_per_mib_sram', 'mm2_per_kmac',
    'mm2_per_mib_slc', 'mm2_fixed', 'system_mm2', 'mm2_per_dq_hbm', 'mm2_per_dq_hbm3', 'mm2_per_dq_lpddr', 'mm2_per_d2d_unit', 'mm2_per_GBps_c2c', 'uncore_frac', 'mm2_host_io', 'mm2_per_unit_mc', 'mm2_per_hbm_mc'])
    bindNumber('b-' + k, () => (S.budget || {})[k] ?? null, (x) => { S.budget = { ...(S.budget || {}), [k]: x }; },
      { nullable: true, int: k === 'cards' });
  for (const k of ['pJ_mac', 'pJ_vec', 'pJ_bit_sram', 'pJ_bit_dram', 'pJ_bit_link', 'idle_W', 'pJ_bit_slc', 'pJ_bit_d2d', 'pJ_bit_net', 'idle_W_prefill', 'pJ_bit_host', 'pJ_bit_dram_hbm', 'pJ_bit_dram_lpddr', 'pJ_bit_dram_hbm4', 'pJ_bit_dram_lpddr6', 'pJ_bit_phy_hbm', 'pJ_bit_phy_lpddr', 'idle_frac_tdp', 'tdp_W', 'pJ_clk_mac_cycle', 'sram_temp_C', 'dram_temp_C', 'slc_access_ref_mib', 'pJ_bit_mm_onchip', 'slc_mm2_per_mib', 'pJ_bit_hop_noc', 'noc_mm2_per_kmac', 'pJ_noc_router_cycle', 'mW_noc_router_leak'])
    bindNumber('e-' + k, () => (S.energy || {})[k] ?? null, (x) => { S.energy = { ...(S.energy || {}), [k]: x }; }, { nullable: true });
  $('e-power_cap').addEventListener('change', (e) => { S.powerCap = e.target.checked; schedule(); });   // 0.189
  initDensityPresets();
  initEnergyPresets();
  initElectricityPresets();
  initElectricityPresets('b-tco-preset', 'tco_presets', 'tcoPresetFilled');
  initElectricityPresets('b-mc-preset', 'mc_presets', 'mcPresetFilled');   // 0.327
  $('best-layout').addEventListener('click', bestLayout);
  for (const bx of ['cmp', 'sw']) for (const f of ['csv', 'json']) $(`${bx}-exp-${f}`).addEventListener('click', () => doExport(bx, f));
  $('best-batch').checked = S.best;
  AFTER.layout = () => {
    const k = AFTER.lastLayout;
    if (k !== 'pp') fixMoe(k);
    if (S.sc.layout.pp > model().n_layers) S.sc.layout.pp = model().n_layers;
    for (const x of ['pp', 'ep', 'etp']) if (x !== k) $('l-' + x)._sync();
    cardsNote();
  };
  for (const k of ['GBps', 'alpha_us']) bindNumber('k-' + k, () => S.sc.link[k], (x) => (S.sc.link[k] = x));
  bindNumber('d-GBps', () => d2dGBps(), (x) => { S.sc.d2d.GBps = x; S.sc.d2d_std = 'custom'; $('d2d-std').value = 'custom'; d2dNote(); });
  bindNumber('d-alpha_us', () => S.sc.d2d.alpha_us, (x) => (S.sc.d2d.alpha_us = x));
  bindNumber('p-package_cards', () => S.sc.package_cards || 1, (x) => (S.sc.package_cards = x), { int: true });
  bindNumber('d2d-units', () => S.sc.d2d_units, (x) => { S.sc.d2d_units = x; $('d-GBps')._sync(); d2dNote(); }, { int: true });
  for (const k of ['GBps', 'alpha_us']) bindNumber('n-' + k, () => S.sc.net[k], (x) => (S.sc.net[k] = x));
  bindNumber('n-node_cards', () => S.sc.node_cards || 0, (x) => (S.sc.node_cards = x), { int: true });
  for (const [k, o] of [['oversub', {}], ['oversub_spine', {}], ['pod_nodes', { int: true }], ['leaf_nodes', { int: true }], ['switch_radix', { int: true }], ['torus_x', { int: true }],
    ['hop_d2d_us', {}], ['hop_link_us', {}], ['hop_net_us', {}], ['hop_net_tree_us', {}], ['hop_spine_us', {}], ['hop_core_us', {}]])
    bindNumber('fab-' + k, () => fab()[k], (x) => (fab()[k] = x), o);
  for (const k of ['channels', 'channel_GBps'])     // 0.124: both > 0 or both off (read the pair from the inputs)
    bindNumber('fab-' + k, () => fab()[k] || null, () => {
      const c = readNum($('fab-channels'), true), g = readNum($('fab-channel_GBps'), false);
      if (c > 0 && g > 0) { fab().channels = c; fab().channel_GBps = g; } else { delete fab().channels; delete fab().channel_GBps; }
    }, { int: k === 'channels', nullable: true, check: (x) => x >= 0 });
  opts($('fab-link_topology'), [['switch', 'switch（非阻塞交换）'], ['full_mesh', 'full mesh（全互连）'], ['ring', 'ring（双向环）'], ['torus2d', '2D torus']], S.sc.link.topology || 'switch');
  opts($('fab-net_topology'), [['fat_tree', 'fat-tree / leaf-spine'], ['rail', 'rail-optimized']], fab().net_topology);
  opts($('fab-algo'), [['auto', 'auto（取最快）'], ['auto_overlap', 'auto_overlap（按暴露时间，计入与计算重叠）'], ['ring', 'ring'], ['tree', 'tree（双二叉树）'], ['hier', 'hier（分层）']], fab().algo);
  opts($('fab-innet_reduce'), [['off', '关'], ['net', '跨节点（SHARP 类）'], ['net+link', '跨节点 + 节点内（NVLS 类）']], fab().innet_reduce);
  $('fab-enabled').addEventListener('change', (e) => { fab().enabled = e.target.checked; fabPaint(); schedule(); });
  $('fab-contention').addEventListener('change', (e) => { fab().contention = e.target.checked; schedule(); });
  opts($('fab-net_tiers'), [['2', '2 层（leaf-spine）'], ['3', '3 层（leaf / spine / core）']], String(fab().net_tiers || 2));
  opts($('fab-overlap'), [['sum', 'sum（相加，0.59）'], ['ports', 'ports（不同端口并发）']], fab().overlap || 'sum');
  $('fab-net_tiers').addEventListener('change', (e) => { fab().net_tiers = Number(e.target.value); fabPaint(); schedule(); });
  $('fab-overlap').addEventListener('change', (e) => { fab().overlap = e.target.value; schedule(); });
  opts($('fab-protocol'), [['off', 'off（0.60：LL 时延 + 满带宽）'], ['auto', 'auto（每次取最快）'], ['LL', 'LL'], ['LL128', 'LL128'], ['Simple', 'Simple']], fab().protocol || 'off');
  $('fab-protocol').addEventListener('change', (e) => { fab().protocol = e.target.value; schedule(); });
  $('fab-kv_feedback').addEventListener('change', (e) => { fab().kv_feedback = e.target.checked; schedule(); });
  $('fab-kv_feedback_prefill').addEventListener('change', (e) => { fab().kv_feedback_prefill = e.target.checked; schedule(); });
  $('fab-link_topology').addEventListener('change', (e) => { S.sc.link.topology = e.target.value; schedule(); });
  for (const k of ['algo', 'net_topology', 'innet_reduce']) $('fab-' + k).addEventListener('change', (e) => { fab()[k] = e.target.value; schedule(); });
  fabPaint();
  opts($('d2d-std'), [...S.cat.d2d_standards.map((d) => [d.id, d.label]), ['custom', '自定义（直接填 GB/s）']], S.sc.d2d_std);
  $('d2d-std').addEventListener('change', (e) => {
    if (e.target.value === 'custom') S.sc.d2d.GBps = d2dGBps();      // keep the current figure as the custom start
    S.sc.d2d_std = e.target.value; $('d-GBps')._sync(); d2dNote(); schedule();
  });
  $('d2d-enabled').addEventListener('change', (e) => {
    S.sc.d2d_enabled = e.target.checked;
    if (e.target.checked && (S.sc.package_cards || 1) < 2) S.sc.package_cards = 2;
    $('p-package_cards')._sync(); d2dPaint(); schedule();
  });
  $('c-slc_policy').addEventListener('change', (e) => { S.chipOver.slc_policy = e.target.value; schedule(); });
  $('c-attn_fmt').addEventListener('change', (e) => { if (e.target.value) S.chipOver.attn_fmt = e.target.value; else delete S.chipOver.attn_fmt; schedule(); });
  $('c-dispatch').addEventListener('change', (e) => { if (e.target.value) S.chipOver.dispatch = e.target.value; else delete S.chipOver.dispatch; schedule(); });
  for (const k of ['noc_topology', 'noc_routing', 'noc_mem_attach', 'noc_eject']) {   // 0.306: chip-panel NoC selects
    $('c-' + k).addEventListener('change', (e) => { if (e.target.value) S.chipOver[k] = e.target.value; else delete S.chipOver[k]; schedule(); });
  }
  $('c-hbm_base').addEventListener('change', (e) => { if (e.target.value) S.chipOver.hbm_base = e.target.value; else delete S.chipOver.hbm_base; schedule(); });   // 0.324
  $('c-hbm_pkg').addEventListener('change', (e) => { if (e.target.value) S.chipOver.hbm_pkg = e.target.value; else delete S.chipOver.hbm_pkg; schedule(); });   // 0.326
  $('c-noc_mem_edges').addEventListener('change', (e) => { if (e.target.value) S.chipOver.noc_mem_edges = parseInt(e.target.value, 10); else delete S.chipOver.noc_mem_edges; schedule(); });   // 0.310
  $('c-io_su_lane_Gbps').addEventListener('change', (e) => { if (e.target.value) S.chipOver.io_su_lane_Gbps = parseFloat(e.target.value); else delete S.chipOver.io_su_lane_Gbps; schedule(); });   // 0.313
  $('c-cooling').addEventListener('change', (e) => { S.cooling = e.target.value || null; schedule(); });   // 0.313
  $('c-tco').addEventListener('change', (e) => { S.tco = e.target.value || null; schedule(); });           // 0.317
  $('c-noc_mem_io_edges').addEventListener('change', (e) => { if (e.target.value) S.chipOver.noc_mem_io_edges = parseInt(e.target.value, 10); else delete S.chipOver.noc_mem_io_edges; schedule(); });   // 0.312
  $('c-io_host_lanes').addEventListener('change', (e) => { const v = parseInt(e.target.value, 10); if (Number.isFinite(v) && v >= 0) S.chipOver.io_host_lanes = v; else delete S.chipOver.io_host_lanes; schedule(); });   // 0.312
  $('c-clk_datapath_gate').addEventListener('change', (e) => { if (e.target.checked) S.chipOver.clk_datapath_gate = true; else delete S.chipOver.clk_datapath_gate; schedule(); });
  $('l-pp_split').addEventListener('change', (e) => { S.sc.pp_split = e.target.value; schedule(); });
  $('l-indexer').addEventListener('change', (e) => { S.sc.indexer = e.target.value; schedule(); });
  $('l-attn_mode').addEventListener('change', (e) => { if (e.target.value === 'reference') delete S.sc.attn_mode; else S.sc.attn_mode = e.target.value; schedule(); });
  for (const k of ['images', 'image_w', 'image_h'])
    bindNumber('s-' + k, () => S.sc.serving[k] ?? (k === 'images' ? 0 : 1024), (x) => (S.sc.serving[k] = x), { int: true });
  for (const k of ['batch', 'ctx', 'prompt', 'out_len', 'spec_k', 'microbatches'])
    bindNumber('s-' + k, () => S.sc.serving[k], (x) => (S.sc.serving[k] = x), { int: true });
  for (const k of ['spec_accept', 'tpot_slo_ms', 'ttft_slo_ms']) bindNumber('s-' + k, () => S.sc.serving[k], (x) => (S.sc.serving[k] = x));
  bindNumber('s-moe_skew', () => S.sc.serving.moe_skew ?? 1, (x) => (S.sc.serving.moe_skew = x));
  const VDEF = { videos: 0, video_frames: 32, video_w: 1280, video_h: 720 };   // 0.165 video input
  for (const k of Object.keys(VDEF))
    bindNumber('s-' + k, () => S.sc.serving[k] ?? VDEF[k], (x) => { if (x === VDEF[k]) delete S.sc.serving[k]; else S.sc.serving[k] = x; }, { int: true });
  const HDEF = { host_step_us: 0, host_seq_us: 0, host_steps: 1 };              // 0.164 host / runtime overhead
  for (const k of Object.keys(HDEF))
    bindNumber('h-' + k, () => S.sc[k] ?? HDEF[k], (x) => { if (x === HDEF[k]) delete S.sc[k]; else S.sc[k] = x; }, { int: k === 'host_steps' });
  for (const [id, dflt] of [['s-spec_sampling', 'greedy'], ['s-spec_accept_src', 'manual']])   // 0.253
    $(id).addEventListener('change', (e) => { const k = id.slice(2); if (e.target.value === dflt) delete S.sc.serving[k]; else S.sc.serving[k] = e.target.value; schedule(); });
  bindNumber('w-loops', () => S.sc.workload.loops || null, (x) => { if (x) S.sc.workload.loops = x; else delete S.sc.workload.loops; }, { int: true, nullable: true });
  $('w-loop_kv').addEventListener('change', (e) => { if (e.target.value === 'per_loop') delete S.sc.workload.loop_kv; else S.sc.workload.loop_kv = e.target.value; schedule(); });
  $('s-spec_rollback').addEventListener('change', (e) => { if (e.target.value === 'snapshot') delete S.sc.serving.spec_rollback; else S.sc.serving.spec_rollback = e.target.value; treeWarn(); schedule(); });
  // 0.225: tree drafting + radix tracking fields (defaults omitted from the scenario)
  const TDEF = { spec_topk: [1, 1, 10], spec_draft_tokens: [0, 0, 64], mamba_track_interval: [0, 0, 1048576] };
  for (const k of Object.keys(TDEF)) {
    const [d, lo, hi] = TDEF[k];
    bindNumber('s-' + k, () => S.sc.serving[k] ?? d, (x) => { if (x === d) delete S.sc.serving[k]; else S.sc.serving[k] = x; treeWarn(); },
      { int: true, check: (x) => x >= lo && x <= hi && !(k === 'spec_draft_tokens' && x === 1) });
  }
  $('s-spec_tree_accept_model').addEventListener('change', (e) => { if (e.target.value === 'chain') delete S.sc.serving.spec_tree_accept_model; else S.sc.serving.spec_tree_accept_model = e.target.value; treeWarn(); schedule(); });
  $('s-draft_model').addEventListener('change', (e) => { if (e.target.value) S.sc.serving.draft_model = e.target.value; else delete S.sc.serving.draft_model; draftWarn(); schedule(); });
  $('h-host_overlap').addEventListener('change', (e) => { if (e.target.value === 'serial') delete S.sc.host_overlap; else S.sc.host_overlap = e.target.value; schedule(); });
  for (const k of ['pp', 'tp', 'dp', 'ep', 'etp'])
    bindNumber('pd-' + k, () => S.sc.pd.prefill_layout[k], (x) => (S.sc.pd.prefill_layout[k] = x), { int: true });
  for (const k of ['prefill_cards', 'decode_cards'])
    bindNumber('pd-' + k, () => S.sc.pd[k] || null, (x) => (S.sc.pd[k] = x === null ? 0 : x), { int: true, nullable: true });
  bindNumber('pd-prefix_turns', () => S.sc.pd.prefix_turns ?? 1, (x) => { if (x === 1) delete S.sc.pd.prefix_turns; else S.sc.pd.prefix_turns = x; }, { int: true, check: (x) => x >= 1 && x <= 64 });
  bindNumber('pd-prefix_turn_user', () => S.sc.pd.prefix_turn_user ?? 0, (x) => { if (!x) delete S.sc.pd.prefix_turn_user; else S.sc.pd.prefix_turn_user = x; }, { int: true, check: (x) => x >= 0 });
  bindNumber('pd-prefix_sessions', () => S.sc.pd.prefix_sessions ?? 0, (x) => { if (!x) delete S.sc.pd.prefix_sessions; else S.sc.pd.prefix_sessions = x; }, { int: true, check: (x) => x >= 0 });
  $('pd-prefix_turn_prompt').addEventListener('change', (e) => { if (e.target.checked) S.sc.pd.prefix_turn_prompt = true; else delete S.sc.pd.prefix_turn_prompt; schedule(); });
  $('pd-prefix_writeback').addEventListener('change', (e) => { if (e.target.checked) S.sc.pd.prefix_writeback = true; else delete S.sc.pd.prefix_writeback; schedule(); });
  bindNumber('pd-kv_GBps', () => S.sc.pd.kv_GBps, (x) => (S.sc.pd.kv_GBps = x), { nullable: true });
  bindNumber('pd-load', () => S.sc.pd.load ?? 0.8, (x) => (S.sc.pd.load = x), { check: (x) => x > 0 && x < 1 });
  bindNumber('pd-rate_rps', () => S.sc.pd.rate_rps ?? null, (x) => (S.sc.pd.rate_rps = x), { nullable: true, check: (x) => x > 0 });
  bindNumber('pd-chunk_budget', () => S.sc.pd.chunk_budget ?? null, (x) => { if (x === null) delete S.sc.pd.chunk_budget; else S.sc.pd.chunk_budget = x; }, { int: true, nullable: true, check: (x) => x >= 16 && x <= 1048576 });
  $('pd-chunk_profile').addEventListener('change', (e) => {
    if (e.target.value === 'vllm') delete S.sc.pd.chunk_profile; else S.sc.pd.chunk_profile = e.target.value;
    $('pd-chunk_budget').disabled = !(e.target.value.startsWith('vllm') || e.target.value.startsWith('sglang'));
    $('pd-chunk_tokens').disabled = e.target.value !== 'fixed';
    schedule();
  });
  bindNumber('pd-chunk_tokens', () => S.sc.pd.chunk_tokens ?? 512, (x) => (S.sc.pd.chunk_tokens = x), { int: true, check: (x) => x >= 16 });
  for (const k of ['prompt_cv', 'out_cv'])
    bindNumber('pd-' + k, () => S.sc.pd[k] ?? 0, (x) => (S.sc.pd[k] = x), { check: (x) => x >= 0 && x <= 4 });
  bindNumber('pd-prefix_hit', () => S.sc.pd.prefix_hit ?? 0, (x) => (S.sc.pd.prefix_hit = x), { check: (x) => x >= 0 && x <= 0.99 });
  const mixInp = $('pd-length_mix');
  mixInp.addEventListener('input', () => {
    const t = mixInp.value.trim();
    let rows = [];
    let ok = true;
    if (t) {
      rows = t.split(/[,，;]/).map((p) => p.trim()).filter((p) => p).map((p) => p.split(':').map(Number));
      ok = rows.length <= 16 && rows.every((r) => r.length === 3 && r[0] > 0 && Number.isInteger(r[1]) && r[1] >= 1 && Number.isInteger(r[2]) && r[2] >= 1);
    }
    mixInp.classList.toggle('bad', !ok);
    if (!ok) return;
    S.sc.pd.length_mix = rows;
    schedule();
  });
  mixInp._sync = () => { mixInp.value = (S.sc.pd.length_mix || []).map((r) => r.join(':')).join(', '); mixInp.classList.remove('bad'); };
  const treeInp = $('pd-prefix_tree');
  treeInp.addEventListener('input', () => {
    const t = treeInp.value.trim();
    let rows = [];
    let ok = true;
    if (t) {
      rows = t.split(/[,，;]/).map((p) => p.trim()).filter((p) => p).map((p) => p.split(':').map(Number));
      ok = rows.length <= 6 && rows.every((r) => r.length === 3 && Number.isInteger(r[0]) && r[0] >= 1 && Number.isInteger(r[1]) && r[1] >= 1 && r[2] >= 0 && r[2] <= 3);
    }
    treeInp.classList.toggle('bad', !ok);
    if (!ok) return;
    S.sc.pd.prefix_tree = rows;
    if (rows.length) S.sc.pd.prefix_len = 0;
    schedule();
  });
  treeInp._sync = () => { treeInp.value = (S.sc.pd.prefix_tree || []).map((r) => r.join(':')).join(', '); treeInp.classList.remove('bad'); };
  for (const k of ['prefix_on_decode', 'search_layouts', 'prefix_affinity', 'search_decode_batch', 'simulate'])
    $('pd-' + k).addEventListener('change', (e) => { S.sc.pd[k] = e.target.checked; schedule(); });
  bindNumber('pd-prefix_len', () => S.sc.pd.prefix_len || null, (x) => (S.sc.pd.prefix_len = x === null ? 0 : x), { int: true, nullable: true, check: (x) => x >= 0 });
  bindNumber('pd-prefix_count', () => S.sc.pd.prefix_count ?? 1000, (x) => (S.sc.pd.prefix_count = x), { int: true, check: (x) => x >= 1 && x <= 1e9 });
  bindNumber('pd-prefix_zipf', () => S.sc.pd.prefix_zipf ?? 1, (x) => (S.sc.pd.prefix_zipf = x), { check: (x) => x >= 0 && x <= 3 });
  bindNumber('pd-prefix_host_GB', () => S.sc.pd.prefix_host_GB || 0, (x) => { if (x) S.sc.pd.prefix_host_GB = x; else delete S.sc.pd.prefix_host_GB; }, { check: (x) => x >= 0 });
  $('pd-prefix_host_policy').addEventListener('change', (e) => { if (e.target.value === 'write_through') delete S.sc.pd.prefix_host_policy; else S.sc.pd.prefix_host_policy = e.target.value; schedule(); });
  bindNumber('pd-prefix_cache_GB', () => S.sc.pd.prefix_cache_GB ?? null, (x) => (S.sc.pd.prefix_cache_GB = x), { nullable: true, check: (x) => x >= 0 });
  $('pd-kv_policy').addEventListener('change', (e) => { S.sc.pd.kv_policy = e.target.value || 'off'; schedule(); });
  bindNumber('pd-kv_capacity_GB', () => S.sc.pd.kv_capacity_GB ?? null, (x) => (S.sc.pd.kv_capacity_GB = x), { nullable: true, check: (x) => x > 0 });
  $('pd-kv_admit').addEventListener('change', (e) => { S.sc.pd.kv_admit = e.target.value || 'before_prefill'; schedule(); });
  $('pd-ttft_resid').addEventListener('change', (e) => { S.sc.pd.ttft_resid = e.target.value || 'full'; schedule(); });
  bindNumber('pd-swap_GBps', () => S.sc.pd.swap_GBps ?? null, (x) => (S.sc.pd.swap_GBps = x), { nullable: true, check: (x) => x > 0 && x < 1e5 });
  $('pd-prefill_chip').addEventListener('change', (e) => { S.sc.pd.prefill_chip = e.target.value || null; schedule(); });
  $('pd-prefill_mem_id').addEventListener('change', (e) => { S.sc.pd.prefill_mem_id = e.target.value.trim() || null; schedule(); });
  $('pd-enabled').addEventListener('change', (e) => { S.sc.pd.enabled = e.target.checked; $('pd-inputs').hidden = !e.target.checked; schedule(); });
  $('pd-kv_layerwise').addEventListener('change', (e) => { S.sc.pd.kv_layerwise = e.target.checked; schedule(); });
  bindNumber('mem_eff', () => S.sc.mem_eff, (x) => (S.sc.mem_eff = x), { nullable: true });
  seg('phase', null, () => S.sc.serving.phase, (v) => { S.sc.serving.phase = v; schedule(); });
  $('best-batch').addEventListener('change', (e) => { S.best = e.target.checked; schedule(); });
  $('wi-w').addEventListener('change', (e) => { S.wiW = e.target.value; schedule(); });
  $('wi-kv').addEventListener('change', (e) => { S.wiKV = e.target.value; schedule(); });
  $('wi-act').addEventListener('change', (e) => { S.wiAct = e.target.value; schedule(); });
  $('w-placement').addEventListener('change', (e) => { S.sc.workload.placement = e.target.value; schedule(); });
  $('w-vae_tiling').addEventListener('change', (e) => { S.sc.workload.vae_tiling = e.target.checked; schedule(); });
  $('w-tri_attn').addEventListener('change', (e) => {     // 0.119 structure models: triangle-attention kernel
    if (e.target.value === 'fused') delete S.sc.workload.tri_attn; else S.sc.workload.tri_attn = e.target.value;
    if (e.target.value !== 'chunked') delete S.sc.workload.tri_chunk;
    $('w-tri_chunk').disabled = e.target.value !== 'chunked'; if (e.target.value !== 'chunked') $('w-tri_chunk').value = '';
    schedule();
  });
  $('w-tri_chunk').addEventListener('change', (e) => {
    const v = parseInt(e.target.value, 10);
    if (v > 0) S.sc.workload.tri_chunk = v; else delete S.sc.workload.tri_chunk;
    schedule();
  });
  for (const k of ['dit_fsdp', 'te_cpu', 'sample_split', 'vae_parallel', 'overlap']) $('w-' + k).addEventListener('change', (e) => { S.sc.workload[k] = e.target.checked; schedule(); });
  $('w-pipeline').addEventListener('change', (e) => { S.sc.workload.pipeline = e.target.checked; put($('model-badges'), ...badges(model(), S.wiW || S.wiKV || (S.wiAct && isFull(model())))); schedule(); });
  bindMem();
  fillMem();
  paintMem();
  onPreset();
  onModel();
  syncInputs();
  syncQuantInputs();
  syncSpecInputs();
  syncPdInputs();
  syncSramInputs();
  syncPowerTcoInputs();
  syncContextInputs();
  syncMoeInputs();
  syncOmniInputs();
  syncGenInputs();
  syncChipInputs();
  syncBioInputs();
  syncRooflineInputs();
  syncBatchInputs();
  syncPrefixInputs();

  $('tabs').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) activate(b.dataset.tab); });
  $('honesty-chip').addEventListener('click', () => activate('about'));
  seg('cmp-obj', null, () => S.cmpObj, (v) => (S.cmpObj = v));
  seg('lay-obj', null, () => S.layObj, (v) => (S.layObj = v));
  $('cmp-run').addEventListener('click', runCompare);
  $('lay-run').addEventListener('click', runLayouts);
  $('lay-stab').addEventListener('click', runStability);
  opts($('sw-path'), S.cat.sweep_paths.map((p) => [p, SWEEP_ZH[p] || p]), 'serving.batch');
  $('sw-path').addEventListener('change', () => { $('sw-values').value = SWEEP_DEFAULT[$('sw-path').value] || ''; });
  $('sw-run').addEventListener('click', runSweep);
  $('sw-path').addEventListener('change', swHint);
  $('pf-run').addEventListener('click', runPareto);
  $('ins-run').addEventListener('click', runInsight);
  $('ins-path-run').addEventListener('click', runInsightPath);
  $('ins-size-run').addEventListener('click', runInsightSizing);
  $('ins-slc-run').addEventListener('click', () => runInsightSlc(false));
  $('ins-noc-run').addEventListener('click', runInsightNoc);   // 0.299
  $('ins-dse-run').addEventListener('click', runInsightDse);   // 0.300
  $('ins-dse-report').addEventListener('click', runDesignReport);   // 0.320
  $('ins-dse-compare').addEventListener('click', runDesignCompare);   // 0.321
  $('ins-sp-run').addEventListener('click', runInsightSpeech);
  $('ins-sps-run').addEventListener('click', runInsightSpeechStreams);
  $('ins-dp-run').addEventListener('click', runInsightDispatch);
  $('ins-vec-run').addEventListener('click', runInsightVec);   // 0.529
  $('ins-kv-run').addEventListener('click', runInsightKv);   // 0.533
  $('ins-par-run').addEventListener('click', runInsightParallel);   // 0.537
  $('ins-par-chips').addEventListener('input', () => { $('ins-par-chips').dataset.touched = '1'; });
  $('ins-par-max').addEventListener('input', () => { $('ins-par-max').dataset.touched = '1'; });
  $('ins-sla-run').addEventListener('click', runInsightSla);   // 0.541
  $('ins-sla-max').addEventListener('input', () => { $('ins-sla-max').dataset.touched = '1'; });
  $('ins-quant-run').addEventListener('click', runInsightQuant);   // 0.545
  $('ins-quant-ctx').addEventListener('input', () => { $('ins-quant-ctx').dataset.touched = '1'; });
  $('ins-spec-run').addEventListener('click', runInsightSpec);   // 0.549
  $('ins-spec-accept').addEventListener('input', () => { $('ins-spec-accept').dataset.touched = '1'; });
  $('ins-spec-draft').addEventListener('change', () => { $('ins-spec-draft').dataset.touched = '1'; syncSpecHint(); });
  $('ins-spec-accept-model').addEventListener('change', () => { $('ins-spec-accept-model').dataset.touched = '1'; });
  $('ins-pd-run').addEventListener('click', runInsightPd);   // 0.553
  $('ins-pd-chips').addEventListener('input', () => { $('ins-pd-chips').dataset.touched = '1'; });
  $('ins-pd-kv').addEventListener('input', () => { $('ins-pd-kv').dataset.touched = '1'; });
  $('ins-pd-prompts').addEventListener('input', () => { $('ins-pd-prompts').dataset.touched = '1'; });
  $('ins-sram-run').addEventListener('click', runInsightSram);   // 0.557
  $('ins-sram-scales').addEventListener('input', () => { $('ins-sram-scales').dataset.touched = '1'; });
  $('ins-sram-mib').addEventListener('input', () => { $('ins-sram-mib').dataset.touched = '1'; });
  $('ins-sram-bw').addEventListener('input', () => { $('ins-sram-bw').dataset.touched = '1'; });
  $('ins-sram-batches').addEventListener('input', () => { $('ins-sram-batches').dataset.touched = '1'; });
  $('ins-sram-seqs').addEventListener('input', () => { $('ins-sram-seqs').dataset.touched = '1'; });
  $('ins-pt-run').addEventListener('click', runInsightPowerTco);   // 0.561
  $('ins-pt-batches').addEventListener('input', () => { $('ins-pt-batches').dataset.touched = '1'; });
  $('ins-pt-freq').addEventListener('input', () => { $('ins-pt-freq').dataset.touched = '1'; });
  $('ins-pt-tdp').addEventListener('input', () => { $('ins-pt-tdp').dataset.touched = '1'; });
  $('ins-pt-kwh').addEventListener('input', () => { $('ins-pt-kwh').dataset.touched = '1'; });
  $('ins-pt-util').addEventListener('input', () => { $('ins-pt-util').dataset.touched = '1'; });
  $('ins-pt-life').addEventListener('input', () => { $('ins-pt-life').dataset.touched = '1'; });
  $('ins-pt-tpot').addEventListener('input', () => { $('ins-pt-tpot').dataset.touched = '1'; });
  $('ins-pt-ttft').addEventListener('input', () => { $('ins-pt-ttft').dataset.touched = '1'; });
  $('ins-ctx-run').addEventListener('click', runInsightContext);   // 0.565
  $('ins-ctx-lens').addEventListener('input', () => { $('ins-ctx-lens').dataset.touched = '1'; });
  $('ins-ctx-tpot').addEventListener('input', () => { $('ins-ctx-tpot').dataset.touched = '1'; });
  $('ins-ctx-ttft').addEventListener('input', () => { $('ins-ctx-ttft').dataset.touched = '1'; });
  $('ins-ctx-compare').addEventListener('change', () => { $('ins-ctx-compare').dataset.touched = '1'; });
  $('ins-ctx-models').addEventListener('input', () => { $('ins-ctx-models').dataset.touched = '1'; });
  $('ins-moe-run').addEventListener('click', runInsightMoe);   // 0.569
  $('ins-moe-chips').addEventListener('input', () => { $('ins-moe-chips').dataset.touched = '1'; });
  $('ins-moe-max').addEventListener('input', () => { $('ins-moe-max').dataset.touched = '1'; });
  $('ins-moe-grid').addEventListener('input', () => { $('ins-moe-grid').dataset.touched = '1'; });
  $('ins-moe-batches').addEventListener('input', () => { $('ins-moe-batches').dataset.touched = '1'; });
  $('ins-moe-bw').addEventListener('input', () => { $('ins-moe-bw').dataset.touched = '1'; });
  $('ins-moe-skews').addEventListener('input', () => { $('ins-moe-skews').dataset.touched = '1'; });
  $('ins-omni-run').addEventListener('click', runInsightOmni);   // 0.572
  $('ins-omni-switch').addEventListener('click', omSwitchDefault);
  $('ins-omni-images').addEventListener('input', () => { $('ins-omni-images').dataset.touched = '1'; });
  $('ins-omni-res').addEventListener('input', () => { $('ins-omni-res').dataset.touched = '1'; });
  $('ins-omni-audio').addEventListener('input', () => { $('ins-omni-audio').dataset.touched = '1'; });
  $('ins-omni-tpot').addEventListener('input', () => { $('ins-omni-tpot').dataset.touched = '1'; });
  $('ins-omni-ttft').addEventListener('input', () => { $('ins-omni-ttft').dataset.touched = '1'; });
  $('ins-omni-compare').addEventListener('change', () => { $('ins-omni-compare').dataset.touched = '1'; });
  $('ins-omni-models').addEventListener('input', () => { $('ins-omni-models').dataset.touched = '1'; });
  $('ins-gen-run').addEventListener('click', runInsightGen);   // 0.574
  $('ins-gen-switch').addEventListener('click', gnSwitchDefault);
  $('ins-gen-steps').addEventListener('input', () => { $('ins-gen-steps').dataset.touched = '1'; });
  $('ins-gen-tp').addEventListener('input', () => { $('ins-gen-tp').dataset.touched = '1'; });
  $('ins-gen-cfg').addEventListener('input', () => { $('ins-gen-cfg').dataset.touched = '1'; });
  $('ins-gen-batches').addEventListener('input', () => { $('ins-gen-batches').dataset.touched = '1'; });
  $('ins-gen-res').addEventListener('input', () => { $('ins-gen-res').dataset.touched = '1'; });
  $('ins-gen-sla').addEventListener('input', () => { $('ins-gen-sla').dataset.touched = '1'; });
  $('ins-gen-compare').addEventListener('change', () => { $('ins-gen-compare').dataset.touched = '1'; });
  $('ins-gen-models').addEventListener('input', () => { $('ins-gen-models').dataset.touched = '1'; });
  $('ins-chip-run').addEventListener('click', runInsightChip);   // 0.576
  $('ins-chip-switch').addEventListener('click', chSwitchDefault);
  $('ins-chip-tp-mode').addEventListener('change', () => { $('ins-chip-tp-mode').dataset.touched = '1'; });
  $('ins-chip-tp').addEventListener('input', () => { $('ins-chip-tp').dataset.touched = '1'; });
  $('ins-chip-fleet').addEventListener('change', () => { $('ins-chip-fleet').dataset.touched = '1'; });
  $('ins-chip-ttft').addEventListener('input', () => { $('ins-chip-ttft').dataset.touched = '1'; });
  $('ins-chip-tpot').addEventListener('input', () => { $('ins-chip-tpot').dataset.touched = '1'; });
  $('ins-bio-run').addEventListener('click', runInsightBio);   // 0.578
  $('ins-bio-switch').addEventListener('click', bioSwitchDefault);
  $('ins-bio-lengths').addEventListener('input', () => { $('ins-bio-lengths').dataset.touched = '1'; });
  $('ins-bio-tp').addEventListener('input', () => { $('ins-bio-tp').dataset.touched = '1'; });
  $('ins-bio-sp').addEventListener('input', () => { $('ins-bio-sp').dataset.touched = '1'; });
  $('ins-bio-batches').addEventListener('input', () => { $('ins-bio-batches').dataset.touched = '1'; });
  $('ins-bio-sla').addEventListener('input', () => { $('ins-bio-sla').dataset.touched = '1'; });
  $('ins-bio-compare').addEventListener('change', () => { $('ins-bio-compare').dataset.touched = '1'; });
  $('ins-bio-models').addEventListener('input', () => { $('ins-bio-models').dataset.touched = '1'; });
  $('ins-rf-run').addEventListener('click', runInsightRoofline);   // 0.580
  $('ins-rf-switch').addEventListener('click', rfSwitchDefault);
  $('ins-rf-mult').addEventListener('input', () => { $('ins-rf-mult').dataset.touched = '1'; });
  $('ins-bt-run').addEventListener('click', runInsightBatch);   // 0.582
  $('ins-bt-switch').addEventListener('click', btSwitchDefault);
  $('ins-bt-batches').addEventListener('input', () => { $('ins-bt-batches').dataset.touched = '1'; });
  $('ins-bt-ttft').addEventListener('input', () => { $('ins-bt-ttft').dataset.touched = '1'; });
  $('ins-bt-tpot').addEventListener('input', () => { $('ins-bt-tpot').dataset.touched = '1'; });
  $('ins-bt-chunks').addEventListener('input', () => { $('ins-bt-chunks').dataset.touched = '1'; });
  $('ins-px-run').addEventListener('click', runInsightPrefix);   // 0.584
  $('ins-px-switch').addEventListener('click', pxSwitchDefault);
  $('ins-px-rates').addEventListener('input', () => { $('ins-px-rates').dataset.touched = '1'; });
  $('ins-px-dram').addEventListener('input', () => { $('ins-px-dram').dataset.touched = '1'; });
  $('ins-px-hostbw').addEventListener('input', () => { $('ins-px-hostbw').dataset.touched = '1'; });
  $('ins-px-nvme').addEventListener('input', () => { $('ins-px-nvme').dataset.touched = '1'; });
  $('ins-slc-cmp').addEventListener('click', () => runInsightSlc(true));
  for (const f of ['csv', 'json']) { $('ins-exp-' + f).addEventListener('click', () => doExport('ins', f)); $('ins-path-exp-' + f).addEventListener('click', () => doExport('ins-path', f)); }
  fillSweepPaths();
  renderModels();
  paintScope();
  window.__accel = { S, req, seq, EXP, expCSV, expJSON, csvCell };
  runEval();
}
init();

