'use strict';
/* Café Ledger — Frontend (เชื่อมต่อ FastAPI: OCR → LSTM → SQLite → Dashboard) */

const API = location.protocol === 'file:' ? 'http://127.0.0.1:8000/api' : '/api';
const CATS = [
  {name:'วัตถุดิบทำขนม',color:'#a98a6a',bg:'#f2e9de'},
  {name:'วัตถุดิบเครื่องดื่ม',color:'#8caa98',bg:'#eaf2ec'},
  {name:'บรรจุภัณฑ์',color:'#c5a8a4',bg:'#f6e9e7'},
  {name:'อุปกรณ์ทำความสะอาด',color:'#a5a8c1',bg:'#eeeff6'},
  {name:'อื่น ๆ',color:'#c9b27e',bg:'#f8f0db'},
];
const LOW_CONF = 0.6;
const PAGES = {dashboard:'ภาพรวมค่าใช้จ่าย',scan:'อัปโหลดใบเสร็จ',review:'ตรวจสอบและจำแนก',history:'ประวัติค่าใช้จ่าย',reports:'รายงานและสถิติ',model:'ประสิทธิภาพโมเดล'};

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const today = () => new Date().toLocaleDateString('en-CA');
const money = n => Number(n || 0).toLocaleString('th-TH', {minimumFractionDigits:2, maximumFractionDigits:2});
const pct = n => (n == null ? '—' : (n * 100).toFixed(1) + '%');
const escapeHtml = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const catOf = name => CATS.find(c => c.name === name) || CATS[4];
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

const state = {status: null, file: null, imageUrl: '', ocr: null, rows: [], currentPage: 'dashboard', historyRows: []};

/* ---------- API ---------- */
async function api(path, opts = {}) {
  const init = {...opts, headers: {...(opts.body && !(opts.body instanceof FormData) ? {'Content-Type':'application/json'} : {}), ...(opts.headers || {})}};
  if (init.body && typeof init.body !== 'string' && !(init.body instanceof FormData)) init.body = JSON.stringify(init.body);
  let res;
  try { res = await fetch(API + path, init); }
  catch { throw new Error('เชื่อมต่อ Backend ไม่ได้ — ตรวจสอบว่ารันเซิร์ฟเวอร์อยู่ที่ http://127.0.0.1:8000'); }
  if (res.status === 204) return null;
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    let msg = data?.detail;
    if (Array.isArray(msg)) msg = msg.map(d => d.msg).join(', ');
    throw new Error(msg || `เกิดข้อผิดพลาด (${res.status})`);
  }
  return data;
}

function toast(msg) { const e = $('#toast'); e.textContent = msg; e.classList.add('show'); clearTimeout(window._toastTimer); window._toastTimer = setTimeout(() => e.classList.remove('show'), 3200); }
const fail = e => toast(e.message || String(e));
function busy(btn, on) { btn.disabled = on; btn.classList.toggle('loading', on); }

/* ---------- navigation ---------- */
function go(page) {
  state.currentPage = page;
  $$('.page').forEach(e => e.classList.toggle('active', e.id === 'page-' + page));
  $$('.nav-item').forEach(e => e.classList.toggle('active', e.dataset.page === page));
  $('#crumb').textContent = PAGES[page];
  $('.sidebar').classList.remove('open');
  ({dashboard: renderDashboard, history: renderHistory, reports: renderReports, model: renderModel}[page] || (() => {}))();
  window.scrollTo({top: 0, behavior: 'smooth'});
}
$$('.nav-item').forEach(b => b.onclick = () => go(b.dataset.page));
$$('[data-go]').forEach(b => b.onclick = () => { if (b.hasAttribute('data-fresh')) startManual(); go(b.dataset.go); });
$('#menuToggle').onclick = () => $('.sidebar').classList.toggle('open');
$('#today').textContent = new Date().toLocaleDateString('th-TH', {day:'numeric', month:'long', year:'numeric'});

/* ---------- system status ---------- */
async function loadStatus() {
  try {
    const s = state.status = await api('/health');
    const ok = s.model.ready && s.ocr.ready;
    $('#statusDot').className = 'status-dot' + (ok ? '' : ' warn');
    $('#statusTitle').textContent = ok ? 'ระบบพร้อมใช้งาน' : 'ระบบพร้อมบางส่วน';
    $('#statusDetail').textContent = `OCR ${s.ocr.ready ? '✓' : '✕'} • LSTM ${s.model.ready ? '✓' : '✕'} • Database ✓`;
    if (!s.ocr.ready) $('#runOcr').title = s.ocr.error || '';
  } catch (e) {
    state.status = null;
    $('#statusDot').className = 'status-dot off';
    $('#statusTitle').textContent = 'ไม่ได้เชื่อมต่อ Backend';
    $('#statusDetail').textContent = 'รัน uvicorn แล้วเปิด http://127.0.0.1:8000';
  }
}
const modelReady = () => !!state.status?.model.ready;

/* ---------- shared UI ---------- */
const catOpts = (sel, placeholder) => (placeholder ? `<option value="">${placeholder}</option>` : '') + CATS.map(c => `<option value="${c.name}"${c.name === sel ? ' selected' : ''}>${c.name}</option>`).join('');
$('#filterCategory').innerHTML = catOpts('', 'ทุกหมวดหมู่');
$('#categoryGuide').innerHTML = CATS.map(c => `<div class="guide-row"><i class="guide-dot" style="background:${c.color}"></i>${c.name}</div>`).join('');

function metric(label, value, icon, note) { return `<div class="metric"><div class="metric-top"><span>${label}</span><span class="metric-icon">${icon}</span></div><strong>${value}</strong><small>${note}</small></div>`; }

function table(rows, actions) {
  if (!rows.length) return '<div class="empty">ยังไม่มีรายการค่าใช้จ่าย</div>';
  return `<div class="table-scroll"><table><thead><tr><th>รายการ</th><th>วันที่</th><th>หมวดหมู่</th><th>จำนวนเงิน</th>${actions ? '<th>จัดการ</th>' : ''}</tr></thead><tbody>${rows.map(x => {
    const c = catOf(x.category);
    const src = x.source === 'ocr' ? '<span class="source-pill">OCR</span>' : '';
    return `<tr><td><strong>${escapeHtml(x.name)}</strong>${src}<div class="muted">${escapeHtml(x.merchant || '—')}</div></td><td>${escapeHtml(x.date)}</td><td><span class="category-pill" style="color:${c.color};background:${c.bg}">${escapeHtml(x.category)}</span></td><td>฿${money(x.amount)}</td>${actions ? `<td><button class="tiny-btn" data-edit="${escapeHtml(x.id)}" aria-label="แก้ไข">✎ แก้ไข</button> <button class="tiny-btn danger" data-delete="${escapeHtml(x.id)}" aria-label="ลบ">✕ ลบ</button></td>` : ''}</tr>`;
  }).join('')}</tbody></table></div>`;
}

/* ---------- 1. Dashboard ---------- */
async function renderDashboard() {
  try {
    const [s, recent] = await Promise.all([api('/summary?trend_months=6'), api('/expenses?limit=5')]);
    $('#metrics').innerHTML = metric('รายจ่ายทั้งหมด', '฿' + money(s.total), '฿', 'รวมทุกช่วงเวลา')
      + metric('รายจ่ายเดือนนี้', '฿' + money(s.this_month_total), '◷', 'เดือนปัจจุบัน')
      + metric('จำนวนรายการ', s.count.toLocaleString('th-TH'), '▤', 'รายการที่บันทึกไว้')
      + metric('เฉลี่ยต่อรายการ', '฿' + money(s.average), '◈', 'คำนวณจากทุกรายการ');
    const max = Math.max(...s.monthly_trend.map(m => m.total), 1);
    $('#monthlyBars').innerHTML = s.monthly_trend.map(m => {
      const label = new Date(m.month + '-01T00:00').toLocaleDateString('th-TH', {month: 'short'});
      return `<div class="bar-group" title="${escapeHtml(m.month)}: ฿${money(m.total)}"><div class="bar-track"><div class="bar-fill" style="height:${Math.max(m.total / max * 100, 1)}%"></div></div><small>${label}</small></div>`;
    }).join('');
    let acc = 0;
    const stops = s.by_category.map(c => { const start = acc; acc += c.share * 100; return `${catOf(c.category).color} ${start}% ${acc}%`; });
    $('#donut').style.background = s.total ? `conic-gradient(${stops.join(',')})` : '#eee7de';
    $('#donutTotal').innerHTML = `฿${s.total >= 1000 ? (s.total / 1000).toFixed(1) + 'k' : money(s.total)}<small>รายจ่ายทั้งหมด</small>`;
    $('#legend').innerHTML = s.by_category.map(c => `<div class="legend-item"><i style="background:${catOf(c.category).color}"></i><span>${c.category}</span><b>${(c.share * 100).toFixed(0)}%</b></div>`).join('');
    $('#recentTable').innerHTML = table(recent, false);
  } catch (e) { $('#recentTable').innerHTML = `<div class="empty">${escapeHtml(e.message)}</div>`; }
}

/* ---------- 2. Scan receipt ---------- */
function setStep(n) { $$('.step').forEach(s => { const k = +s.dataset.step; s.classList.toggle('done', k < n); s.classList.toggle('current', k === n); }); }

function loadFile(file) {
  if (!file) return;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) { toast('รองรับเฉพาะ JPG, PNG และ WEBP'); return; }
  if (file.size > 8 * 1024 * 1024) { toast('ไฟล์ต้องไม่เกิน 8 MB'); return; }
  state.file = file;
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = URL.createObjectURL(file);
  $('#previewImage').src = state.imageUrl;
  $('#fileName').textContent = file.name;
  $('#filePreview').classList.remove('hidden');
  $('#runOcr').disabled = false;
  setStep(2);
}
$('#receiptFile').onchange = e => loadFile(e.target.files[0]);
const drop = $('#dropzone');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('drag'); });
drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('drag'); loadFile(e.dataTransfer.files[0]); });

$('#runOcr').onclick = async () => {
  if (!state.file) return;
  const btn = $('#runOcr');
  busy(btn, true);
  try {
    const fd = new FormData();
    fd.append('file', state.file);
    const r = await api('/ocr', {method: 'POST', body: fd});
    state.ocr = r;
    resetForm(false);
    $('#expenseDate').value = r.date || today();
    $('#merchant').value = r.merchant || '';
    state.rows = r.items.length ? r.items.map(i => newRow(i.name, i.amount)) : [newRow()];
    $('#reviewTag').textContent = 'OCR + AI';
    showReceiptPanel(true);
    renderRows();
    await predictRows(state.rows.filter(x => x.name));
    setStep(3);
    go('review');
    toast(r.items.length ? `อ่านได้ ${r.items.length} รายการ — กรุณาตรวจสอบก่อนบันทึก` : 'OCR ไม่พบรายการสินค้า กรุณากรอกเอง');
    if (!r.date) toast('ไม่พบวันที่ในใบเสร็จ ใช้วันที่วันนี้แทน — โปรดตรวจสอบ');
  } catch (e) { fail(e); }
  finally { busy(btn, false); }
};
$('#continueReview').onclick = () => { startManual(); go('review'); };

/* ---------- 3. Review & categorize ---------- */
let rowSeq = 0;
function newRow(name = '', amount = '', category = '') {
  return {key: ++rowSeq, name, amount, category, predicted: null, confidence: null, top: [], userSet: !!category};
}

function showReceiptPanel(on) {
  $('#reviewReceipt').classList.toggle('hidden', !on);
  if (on) { $('#reviewImage').src = state.imageUrl; $('#rawText').textContent = state.ocr?.raw_text || ''; }
}

function hintHtml(r) {
  if (r.predicted == null) return state.status && !state.status.model.ready ? '<span>เลือกหมวดหมู่ด้วยตนเอง (โมเดลยังไม่พร้อม)</span>' : '';
  const low = r.confidence < LOW_CONF;
  let h = `<span class="ai-pill${low ? ' low' : ''}">✦ AI: ${escapeHtml(r.predicted)} ${(r.confidence * 100).toFixed(0)}%${low ? ' • ควรตรวจสอบ' : ''}</span>`;
  if (r.userSet && r.category !== r.predicted) h += '<span class="ai-pill user">แก้ไขโดยผู้ใช้</span>';
  if (low && r.top[1]) h += `<button type="button" class="ai-alt" data-alt="${r.key}" data-cat="${escapeHtml(r.top[1].category)}">หรือ ${escapeHtml(r.top[1].category)}?</button>`;
  return h;
}

function renderRows() {
  const editing = !!$('#editId').value;
  $('#itemRows').innerHTML = state.rows.map(r => `
    <div class="item-row${r.predicted != null && r.confidence < LOW_CONF && !r.userSet ? ' low' : ''}" data-key="${r.key}">
      <div class="c-name"><input data-f="name" maxlength="120" placeholder="เช่น นมสด 2 ลิตร" value="${escapeHtml(r.name)}" aria-label="ชื่อสินค้า"><div class="ai-hint">${hintHtml(r)}</div></div>
      <div class="c-amt"><input data-f="amount" type="number" min="0.01" step="0.01" placeholder="0.00" value="${escapeHtml(r.amount)}" aria-label="จำนวนเงิน"></div>
      <div class="c-cat"><select data-f="category" aria-label="หมวดหมู่">${catOpts(r.category, 'เลือกหมวดหมู่')}</select></div>
      <button type="button" class="row-remove" data-remove="${r.key}" aria-label="ลบแถว" ${state.rows.length < 2 || editing ? 'disabled' : ''}>✕</button>
    </div>`).join('');
  $('#addRow').classList.toggle('hidden', editing);
  $('#saveBtn').textContent = editing ? '✓ บันทึกการแก้ไข' : `✓ บันทึก ${state.rows.length} รายการ`;
  updateSum();
}

function updateSum() {
  const sum = state.rows.reduce((s, r) => s + (Number(r.amount) || 0), 0);
  const total = state.ocr && !$('#editId').value ? state.ocr.total : null;
  let right = '';
  if (total) {
    const diff = Math.abs(total - sum) < 0.01;
    right = `<span>ยอดรวมในใบเสร็จ <b>฿${money(total)}</b> <span class="${diff ? 'ok' : 'warn'}">${diff ? '✓ ตรงกัน' : `⚠ ต่างกัน ฿${money(Math.abs(total - sum))}`}</span></span>`;
  }
  $('#sumLine').innerHTML = `<span>รวมจากรายการ <b>฿${money(sum)}</b></span>${right}`;
}

const rowByKey = k => state.rows.find(r => r.key === +k);

async function predictRows(rows) {
  rows = rows.filter(r => r.name.trim());
  if (!rows.length || !modelReady()) return;
  try {
    const {results} = await api('/predict', {method: 'POST', body: {names: rows.map(r => r.name)}});
    results.forEach((p, i) => {
      const r = rows[i];
      r.predicted = p.category; r.confidence = p.confidence; r.top = p.top;
      if (!r.userSet) r.category = p.category;
    });
  } catch (e) { fail(e); }
  rows.forEach(updateRowUI);
}
/* อัปเดตเฉพาะแถว (ไม่ re-render ทั้งตาราง เพื่อไม่ให้ช่องที่กำลังพิมพ์เสีย focus) */
function updateRowUI(r) {
  const el = document.querySelector(`.item-row[data-key="${r.key}"]`);
  if (!el) return;
  el.querySelector('.ai-hint').innerHTML = hintHtml(r);
  el.querySelector('[data-f=category]').value = r.category;
  el.classList.toggle('low', r.predicted != null && r.confidence < LOW_CONF && !r.userSet);
}
const predictLater = debounce(row => predictRows([row]), 450);

$('#itemRows').addEventListener('input', e => {
  const el = e.target, row = rowByKey(el.closest('.item-row')?.dataset.key);
  if (!row || !el.dataset.f) return;
  el.classList.remove('invalid');
  if (el.dataset.f === 'name') { row.name = el.value; if (!row.userSet) predictLater(row); }
  if (el.dataset.f === 'amount') { row.amount = el.value; updateSum(); }
});
$('#itemRows').addEventListener('change', e => {
  const el = e.target, row = rowByKey(el.closest('.item-row')?.dataset.key);
  if (row && el.dataset.f === 'category') { row.category = el.value; row.userSet = !!el.value; el.classList.remove('invalid'); updateRowUI(row); }
});
$('#itemRows').addEventListener('click', e => {
  const rm = e.target.closest('[data-remove]'), alt = e.target.closest('[data-alt]');
  if (rm) { state.rows = state.rows.filter(r => r.key !== +rm.dataset.remove); renderRows(); }
  if (alt) { const r = rowByKey(alt.dataset.alt); r.category = alt.dataset.cat; r.userSet = true; updateRowUI(r); }
});
$('#addRow').onclick = () => { state.rows.push(newRow()); renderRows(); $$('#itemRows [data-f=name]').pop()?.focus(); };
$('#predictAll').onclick = async () => {
  if (!modelReady()) { toast('โมเดล LSTM ยังไม่พร้อม — รัน python -m ml.train'); return; }
  state.rows.forEach(r => r.userSet = false);
  busy($('#predictAll'), true);
  await predictRows(state.rows);
  busy($('#predictAll'), false);
  toast('จำแนกหมวดหมู่ด้วย AI แล้ว');
};

function resetForm(full = true) {
  $('#expenseForm').reset();
  $('#editId').value = '';
  $('#expenseDate').value = today();
  $('#formTitle').textContent = 'เพิ่มรายการค่าใช้จ่าย';
  $('#reviewTag').textContent = 'Manual Review';
  if (full) { state.ocr = null; showReceiptPanel(false); }
  state.rows = [newRow()];
  renderRows();
}
function startManual() { resetForm(true); }
$('#resetForm').onclick = () => { resetForm(true); setStep(state.file ? 2 : 1); };

function validate() {
  let ok = true;
  const date = $('#expenseDate');
  if (!date.value) { date.classList.add('invalid'); ok = false; }
  $$('#itemRows .item-row').forEach(el => {
    const r = rowByKey(el.dataset.key);
    const checks = {name: r.name.trim(), amount: Number(r.amount) > 0 && Number(r.amount) <= 1e7, category: r.category};
    Object.entries(checks).forEach(([f, v]) => { if (!v) { el.querySelector(`[data-f=${f}]`).classList.add('invalid'); ok = false; } });
  });
  return ok;
}

$('#expenseForm').onsubmit = async e => {
  e.preventDefault();
  if (!validate()) { toast('กรุณากรอกข้อมูลให้ครบและถูกต้อง'); return; }
  const id = $('#editId').value, date = $('#expenseDate').value, merchant = $('#merchant').value.trim();
  const btn = $('#saveBtn');
  busy(btn, true);
  try {
    if (id) {
      const r = state.rows[0];
      await api('/expenses/' + encodeURIComponent(id), {method: 'PUT', body: {name: r.name.trim(), amount: Number(r.amount), date, category: r.category, merchant}});
      toast('บันทึกการแก้ไขเรียบร้อย');
    } else {
      const source = state.ocr ? 'ocr' : 'manual';
      const items = state.rows.map(r => ({name: r.name.trim(), amount: Number(r.amount), date, category: r.category, merchant,
        predicted_category: r.predicted, confidence: r.confidence, source}));
      await api('/expenses/bulk', {method: 'POST', body: {items}});
      toast(`บันทึก ${items.length} รายการเรียบร้อย`);
      setStep(4);
    }
    resetForm(true);
    state.file = null; $('#filePreview').classList.add('hidden'); $('#runOcr').disabled = true; $('#receiptFile').value = '';
    go('history');
  } catch (err) { fail(err); }
  finally { busy(btn, false); renderRows(); }
};

async function edit(id) {
  const x = state.historyRows.find(e => e.id === id);
  if (!x) return;
  resetForm(true);
  $('#editId').value = x.id;
  $('#expenseDate').value = x.date;
  $('#merchant').value = x.merchant || '';
  const row = newRow(x.name, x.amount, x.category);
  if (x.predicted_category) { row.predicted = x.predicted_category; row.confidence = x.confidence; }
  state.rows = [row];
  $('#formTitle').textContent = 'แก้ไขรายการค่าใช้จ่าย';
  renderRows();
  go('review');
}

/* ---------- 4. History ---------- */
function historyQuery() {
  const p = new URLSearchParams();
  const q = $('#searchInput').value.trim(), cat = $('#filterCategory').value, m = $('#filterMonth').value;
  if (q) p.set('q', q); if (cat) p.set('category', cat); if (m) p.set('month', m);
  return p.toString();
}
async function renderHistory() {
  try {
    const rows = state.historyRows = await api('/expenses?' + historyQuery());
    $('#historyTable').innerHTML = table(rows, true);
    $('#historyCount').textContent = `แสดง ${rows.length} รายการ • รวม ฿${money(rows.reduce((s, x) => s + x.amount, 0))}`;
  } catch (e) { $('#historyTable').innerHTML = `<div class="empty">${escapeHtml(e.message)}</div>`; $('#historyCount').textContent = ''; }
}
$('#historyTable').addEventListener('click', e => {
  const ed = e.target.closest('[data-edit]'), del = e.target.closest('[data-delete]');
  if (ed) edit(ed.dataset.edit);
  if (del) remove(del.dataset.delete);
});
async function remove(id) {
  const x = state.historyRows.find(e => e.id === id);
  if (!x || !confirm(`ต้องการลบรายการ “${x.name}” หรือไม่?`)) return;
  try { await api('/expenses/' + encodeURIComponent(id), {method: 'DELETE'}); toast('ลบรายการเรียบร้อย'); renderHistory(); }
  catch (e) { fail(e); }
}
$('#searchInput').addEventListener('input', debounce(renderHistory, 250));
['filterCategory', 'filterMonth'].forEach(id => $('#' + id).addEventListener('change', renderHistory));
$('#clearFilters').onclick = () => { $('#searchInput').value = ''; $('#filterCategory').value = ''; $('#filterMonth').value = ''; renderHistory(); };

/* ---------- 5. Reports ---------- */
async function renderReports() {
  const m = $('#reportMonth').value;
  try {
    const s = await api('/summary' + (m ? '?month=' + m : ''));
    $('#reportMetrics').innerHTML = metric('รายจ่ายในช่วงที่เลือก', '฿' + money(s.total), '฿', m || 'ทุกเดือน')
      + metric('จำนวนรายการ', s.count.toLocaleString('th-TH'), '▤', 'รายการ')
      + metric('หมวดหมู่ที่ใช้จ่ายสูงสุด', escapeHtml(s.top_category || '—'), '◈', 'หมวดหมู่')
      + metric('เฉลี่ยต่อรายการ', '฿' + money(s.average), '◷', 'บาทต่อรายการ');
    const max = Math.max(...s.by_category.map(c => c.total), 1);
    $('#categoryBars').innerHTML = s.by_category.map(c => `<div class="cat-bar-row"><div class="cat-bar-label"><span>${c.category} <span class="muted">(${c.count})</span></span><b>฿${money(c.total)}</b></div><div class="cat-bar-track"><div class="cat-bar-fill" style="width:${c.total / max * 100}%;background:${catOf(c.category).color}"></div></div></div>`).join('');
    $('#dailyList').innerHTML = s.daily.map(d => `<div class="daily-row"><span>${escapeHtml(d.date)}</span><b>฿${money(d.total)}</b></div>`).join('') || '<div class="empty">ไม่มีข้อมูลในช่วงที่เลือก</div>';
  } catch (e) { $('#reportMetrics').innerHTML = `<div class="empty">${escapeHtml(e.message)}</div>`; }
}
$('#reportMonth').onchange = renderReports;
$('#allMonths').onclick = () => { $('#reportMonth').value = ''; renderReports(); };

/* ---------- CSV ---------- */
function exportCsv(arr) {
  const cols = ['วันที่', 'ชื่อสินค้า', 'หมวดหมู่', 'จำนวนเงิน', 'ร้านค้า/หมายเหตุ', 'หมวดที่ AI ทำนาย', 'ความมั่นใจ', 'ที่มา'];
  const rows = arr.map(x => [x.date, x.name, x.category, x.amount, x.merchant || '', x.predicted_category || '', x.confidence ?? '', x.source]);
  // ป้องกัน CSV/Formula injection เมื่อเปิดด้วย Excel
  const quote = x => { let s = String(x ?? ''); if (/^[=+\-@\t\r]/.test(s) && isNaN(Number(s))) s = "'" + s; return '"' + s.replace(/"/g, '""') + '"'; };
  const csv = '﻿' + [cols, ...rows].map(r => r.map(quote).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  const a = document.createElement('a'); a.href = url; a.download = 'cafe-expenses-' + today() + '.csv'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast('ส่งออก CSV เรียบร้อย');
}
$('#exportCsv').onclick = () => exportCsv(state.historyRows);
$('#reportExport').onclick = async () => { const m = $('#reportMonth').value; try { exportCsv(await api('/expenses' + (m ? '?month=' + m : ''))); } catch (e) { fail(e); } };

/* ---------- 6. Model evaluation ---------- */
async function renderModel() {
  try {
    const d = await api('/model');
    const m = d.metrics, ex = d.experiments;
    if (!m) { $('#modelMetrics').innerHTML = `<div class="empty">ยังไม่มีผลการฝึก — รัน <b>python -m ml.experiments</b> แล้ว <b>python -m ml.train</b></div>`; return; }
    const t = m.test, f1Cls = t.macro_f1 >= m.target_macro_f1 ? 'score-good' : 'score-mid';
    const bust = '?t=' + encodeURIComponent(m.trained_at + (ex?.created_at || ''));
    $('#modelTag').textContent = `LSTM • ${m.chosen_optimizer.toUpperCase()} • ${m.trained_at}`;
    $('#modelMetrics').innerHTML = metric('Macro F1-score (หลัก)', `<span class="${f1Cls}">${t.macro_f1.toFixed(3)}</span>`, '◎', `เป้าหมาย ≥ ${m.target_macro_f1.toFixed(2)} • โมเดลที่ใช้งาน`)
      + metric('Accuracy', pct(t.accuracy), '✓', `ชุดทดสอบ ${m.split.test} รายการ`)
      + metric('Macro Precision', pct(t.macro_precision), '◈', 'ความแม่นของหมวดที่ทำนาย')
      + metric('Macro Recall', pct(t.macro_recall), '◷', 'ความครอบคลุมของแต่ละหมวด');

    // ก่อน vs หลัง Tuning
    if (ex) {
      const rows = [['macro_f1', 'Macro F1'], ['accuracy', 'Accuracy'], ['macro_precision', 'Macro Precision'], ['macro_recall', 'Macro Recall']];
      const ms = v => `${v.mean.toFixed(3)} <span class="muted">± ${v.sd.toFixed(3)}</span>`;
      $('#beforeAfter').innerHTML = `<div class="table-scroll"><table class="mini-table"><thead><tr><th>ตัวชี้วัด</th><th>Baseline (ก่อน)</th><th>Final (หลัง)</th><th>เปลี่ยนแปลง</th></tr></thead><tbody>${
        rows.map(([k, n]) => { const b = ex.test_before[k], a = ex.test_after[k], dlt = a.mean - b.mean;
          return `<tr><td>${n}</td><td>${ms(b)}</td><td><b>${ms(a)}</b></td><td class="${dlt >= 0 ? 'delta-up' : 'delta-down'}">${dlt >= 0 ? '+' : ''}${dlt.toFixed(3)}</td></tr>`; }).join('')
      }</tbody></table></div><div class="notice subtle">ค่าเฉลี่ย ± SD จาก ${ex.seeds.length} seeds (${ex.seeds.join(', ')}) • ชุดทดสอบใช้ครั้งเดียวหลังเลือกการตั้งค่าเสร็จ</div>`;
      $('#beforeAfterImg').src = API + '/model/plots/before_after_tuning.png' + bust;
      let stage = '';
      $('#tuningTable').innerHTML = `<div class="table-scroll"><table class="mini-table"><thead><tr><th>การตั้งค่า</th><th>Val Macro F1 (mean ± SD)</th><th>Val Accuracy</th><th>Epoch ที่ใช้</th><th>เวลา/รอบ</th><th></th></tr></thead><tbody>${
        ex.runs.map(r => { let h = '';
          if (r.stage !== stage) { stage = r.stage; h = `<tr class="stage-row"><td colspan="6">${escapeHtml(stage)}</td></tr>`; }
          return h + `<tr class="${r.chosen ? 'chosen' : ''}"><td>${escapeHtml(r.label)}</td><td><b>${r.val_f1_mean.toFixed(4)}</b> <span class="muted">± ${r.val_f1_sd.toFixed(4)}</span></td><td>${pct(r.val_acc_mean)}</td><td>${r.used_epoch_mean.toFixed(1)}</td><td>${r.seconds_mean.toFixed(0)}s</td><td>${r.chosen ? '<span class="source-pill">เลือก</span>' : ''}</td></tr>`;
        }).join('')}</tbody></table></div><div class="notice subtle">เปลี่ยนค่าเมื่อ Val Macro F1 ดีขึ้นอย่างน้อย ${ex.min_gain} เท่านั้น เพื่อไม่ให้เลือกตามความผันผวนของการสุ่ม</div>`;
      $('#stagesImg').src = API + '/model/plots/tuning_stages.png' + bust;
      $('#optImg').src = API + '/model/plots/optimizer_comparison.png' + bust;
    } else {
      $('#beforeAfter').innerHTML = $('#tuningTable').innerHTML = '<div class="empty">ยังไม่มีผลการทดลอง — รัน <b>python -m ml.experiments</b></div>';
    }

    $('#perClass').innerHTML = `<div class="table-scroll"><table class="mini-table"><thead><tr><th>หมวดหมู่</th><th>Precision</th><th>Recall</th><th>F1</th><th>จำนวน</th></tr></thead><tbody>${
      Object.entries(m.per_class).map(([c, v]) => `<tr><td><span class="category-pill" style="color:${catOf(c).color};background:${catOf(c).bg}">${escapeHtml(c)}</span></td><td>${v.precision.toFixed(2)}</td><td>${v.recall.toFixed(2)}</td><td><b>${v['f1-score'].toFixed(2)}</b></td><td>${v.support}</td></tr>`).join('')}</tbody></table></div>`;
    const cm = m.confusion_matrix, n = cm.length, mx = Math.max(...cm.flat(), 1);
    const short = ['ขนม', 'เครื่องดื่ม', 'บรรจุภัณฑ์', 'ทำความสะอาด', 'อื่น ๆ'];
    let g = `<div class="cm" style="grid-template-columns:72px repeat(${n},1fr)"><div class="h"></div>${short.map(s => `<div class="h">${s}</div>`).join('')}`;
    cm.forEach((row, i) => {
      g += `<div class="h">${short[i]}</div>` + row.map((v, j) => {
        const a = v / mx;
        const bg = i === j ? `rgba(114,83,62,${0.12 + a * 0.75})` : (v ? `rgba(201,141,125,${0.15 + a * 0.6})` : '#faf8f4');
        return `<div style="background:${bg};color:${a > .55 ? '#fff' : '#554638'}" title="จริง: ${CATS[i].name} → ทำนาย: ${CATS[j].name}">${v}</div>`;
      }).join('');
    });
    $('#confusion').innerHTML = g + '</div>';

    const c = m.config || {};
    const kv = [['Optimizer', `${(c.optimizer || '').toUpperCase()}${c.optimizer === 'sgd' ? ' + momentum ' + c.momentum : ''}`], ['Learning rate', `${c.lr} (${c.scheduler === 'none' ? 'คงที่' : c.scheduler})`],
      ['Batch size', c.batch], ['Epochs', `${c.early_stopping ? 'early stopping, patience ' + c.patience + ' (สูงสุด ' + c.epochs + ')' : c.epochs + ' (ไม่มี early stopping)'} • ใช้ epoch ${m.used_epoch}`],
      ['Dropout / L2', `${c.dropout} / ${c.weight_decay}`], ['Class weights', c.class_weights ? 'ใช้' : 'ไม่ใช้'], ['สถาปัตยกรรม', `Embedding ${c.embed} → BiLSTM ${c.hidden} → Dropout → Linear 5`]];
    $('#finalConfig').innerHTML = `<div class="kv">${kv.map(([k, v]) => `<span>${k}</span><b>${escapeHtml(v)}</b>`).join('')}</div>`;
    const u = d.usage;
    $('#splitNote').innerHTML = `แบ่งข้อมูลแบบ <b>${escapeHtml(m.split.method)}</b> (train ${m.split.train} / val ${m.split.val} / test ${m.split.test}) — ชุดทดสอบเป็นสินค้าที่โมเดลไม่เคยเห็นตอนฝึก`
      + (d.stratified_test ? `<br>เทียบกับการสุ่มแบบ stratified (สินค้าที่เคยเห็น แต่ชื่อ/ยี่ห้อ/ขนาดต่างกัน): Macro F1 = <b>${d.stratified_test.macro_f1.toFixed(3)}</b>` : '')
      + `<br>การใช้งานจริง: AI ทำนาย ${u.predicted_items} รายการ ผู้ใช้ยอมรับโดยไม่แก้ไข <b>${pct(u.agreement_rate)}</b>`;
    $('#curveImg').src = API + '/model/plots/training_curves.png' + bust;
  } catch (e) { $('#modelMetrics').innerHTML = `<div class="empty">${escapeHtml(e.message)}</div>`; }
}

/* ---------- init ---------- */
resetForm(true);
setStep(1);
loadStatus().then(() => { renderRows(); renderDashboard(); });
