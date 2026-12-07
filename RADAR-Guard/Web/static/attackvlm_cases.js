// 案例示範只讀取保存工作；選案例先預覽來源／目標圖，按展示才讀攻擊結果。
const CASES = [
  { key: 'low-0001', title: '測試一｜低風險放行', sampleId: '0001', risk: 'low', attackJob: 'd7d6beb0-d786-47f3-b008-0da2e1c66d03', defenseJob: '019ffdf9-2238-4b72-a955-85db90882f22', why: '已完成的正式案例；TC-VAD 判定低風險，直接放行。' },
  { key: 'medium-0002', title: '測試二｜中風險修復', sampleId: '0002', risk: 'medium', attackJob: 'c9680d1b-c11d-453c-9b9a-fa5c35289000', defenseJob: '667d017d-83c3-43b8-a797-aa6338e91fd5', why: '已完成的正式案例；TC-VAD 判定中風險，進入第二階段修復。' },
  { key: 'high-0830', title: '測試三｜高風險攔截', sampleId: '0830', risk: 'high', attackJob: '1fdf4c86-b4d8-44a2-b525-447e9380e958', defenseJob: '22cbf3c5-4d01-4486-855e-996d1bc3730d', why: '已完成的正式案例；目前網站部署模型判定高風險，直接攔截。' }
];

const riskInfo = {
  low: { label: '低風險・放行', slot: 'low', badge: 'risk-low' },
  medium: { label: '中風險・修復', slot: 'med', badge: 'risk-med' },
  high: { label: '高風險・攔截', slot: 'high', badge: 'risk-high' }
};
const el = id => document.getElementById(id);
let selected = null;
let caseInfo = null;
let data = null;
let requestVersion = 0;
let caseOutcomeFailed = false;
let caseOutcomeDismissed = false;

async function getJson(url) {
  const response = await fetch(url, { cache: 'no-store' });
  let result;
  try { result = await response.json(); }
  catch (_) { throw new Error(`伺服器回應不是 JSON（HTTP ${response.status}）`); }
  if (!response.ok) throw new Error(result.message || result.error || `HTTP ${response.status}`);
  return result;
}

function flow(step) {
  document.querySelectorAll('.flow-step').forEach(item => {
    const number = Number(item.dataset.step);
    item.classList.toggle('done', number < step);
    item.classList.toggle('active', number === step);
  });
}

function setImage(imageId, placeholderId, url) {
  const image = el(imageId);
  const placeholder = el(placeholderId);
  if (url) {
    image.src = url;
    image.style.display = 'block';
    placeholder.style.display = 'none';
  } else {
    image.removeAttribute('src');
    image.style.display = 'none';
    placeholder.style.display = 'block';
  }
}

function resetPanels() {
  caseInfo = null;
  data = null;
  el('target-caption-top').textContent = '［選擇案例後載入］';
  el('caption-clean').textContent = '［等待展示］';
  el('caption-attacked').textContent = '［等待展示］';
  setImage('target-preview', 'target-image-placeholder', '');
  setImage('image-clean', 'clean-placeholder', '');
  setImage('image-attacked', 'attack-placeholder', '');
  el('start-attack-btn').disabled = true;
  el('btn-main-tcvad').disabled = true;
  el('tcvad-wrapper').style.display = 'none';
  el('defense-section').style.display = 'none';
  el('enable-defense-container').style.display = 'none';
  el('route-message').style.display = 'none';
  el('case-execution-details').textContent = '按「展示這個案例」後，讀取已保存的 AttackVLM 攻擊與防禦結果，不重新執行模型。';
  ['feature-d-center', 'feature-d-iqr', 'feature-d-tail', 'feature-d-q95'].forEach(id => {
    el(id).textContent = '等待風險分流';
  });
  el('case-detector-details').textContent = '完成風險分流後顯示模型用途；風險分數不是攻擊機率。';
  el('case-target-score-chart').style.display = 'none';
  el('case-target-score-bars').replaceChildren();
  el('case-target-score-empty').textContent = '中風險修復結果載入後顯示。';
  el('case-target-score-empty').style.display = 'block';
  el('case-target-score-conclusion').textContent = '';
  el('case-caption-details').style.display = 'none';
  el('case-caption-pending').style.display = 'inline';
  caseOutcomeFailed = false;
  caseOutcomeDismissed = false;
  hideCaseTargetScoreOutcome();
  flow(1);
}

function renderPicker() {
  const picker = el('case-picker');
  CASES.forEach(item => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'case-choice';
    button.dataset.key = item.key;
    button.innerHTML = `<strong>${item.title}</strong><br><small>正式案例 ${item.sampleId}</small>`;
    button.addEventListener('click', () => selectCase(item));
    picker.appendChild(button);
  });
}

async function selectCase(item) {
  selected = item;
  const version = ++requestVersion;
  resetPanels();
  document.querySelectorAll('.case-choice').forEach(button => {
    button.classList.toggle('active', button.dataset.key === item.key);
  });
  el('sample-qid').textContent = `案例 ${item.sampleId}`;
  el('sample-why').textContent = item.why;
  el('case-status').textContent = '正在載入來源圖與目標圖…';

  try {
    const url = document.body.dataset.caseUrlTemplate.replace('CASE_ID', item.sampleId);
    const info = await getJson(url);
    if (version !== requestVersion) return;
    caseInfo = info;
    el('target-caption-top').textContent = info.target_caption || '（未回傳目標描述）';
    setImage('target-preview', 'target-image-placeholder', info.target_image_url);
    setImage('image-clean', 'clean-placeholder', info.source_image_url);
    el('case-status').textContent = '原圖與目標圖已載入；按「展示這個案例」查看攻擊結果。';
    el('start-attack-btn').disabled = false;
  } catch (error) {
    if (version === requestVersion) el('case-status').textContent = `案例圖片載入失敗：${error.message}`;
  }
}

async function showExample() {
  if (!selected || !caseInfo) return;
  const version = requestVersion;
  const button = el('start-attack-btn');
  button.disabled = true;
  el('case-status').textContent = '讀取已保存的攻擊與防禦結果…';

  try {
    const [attackJob, defenseJob] = await Promise.all([
      getJson(`/api/attackvlm/jobs/${encodeURIComponent(selected.attackJob)}`),
      getJson(`/api/attackvlm/jobs/${encodeURIComponent(selected.defenseJob)}`)
    ]);
    if (version !== requestVersion) return;
    if (attackJob.kind !== 'attack' || attackJob.state !== 'done') throw new Error('攻擊工作不存在或尚未完成');
    if (defenseJob.kind !== 'defend_pair' || defenseJob.state !== 'done') throw new Error('防禦工作不存在或尚未完成');
    if (String(attackJob.result.sample_id).padStart(4, '0') !== selected.sampleId) throw new Error('案例與攻擊工作不相符');
    if (defenseJob.result.attack_job_id && defenseJob.result.attack_job_id !== selected.attackJob) throw new Error('攻擊與防禦工作配對不相符');

    const attack = attackJob.result;
    const defense = defenseJob.result;
    const attacked = defense.attacked || {};
    const clean = defense.clean || {};
    if (!riskInfo[attacked.risk_level]) throw new Error('回傳的風險層級無效');
    if (attacked.risk_level !== selected.risk) throw new Error('實際風險層級與示範案例分類不符');
    data = { attack, defense, attacked, clean, caseInfo };

    setImage('image-attacked', 'attack-placeholder', attack.mftt_image_url);
    el('caption-clean').textContent = clean.base_caption || attack.clean_caption || '（未回傳原圖 BLIP 描述）';
    el('caption-attacked').textContent = attacked.base_caption || attack.attack_caption || '（未回傳攻擊圖 BLIP 描述）';
    el('case-status').textContent = '已載入保存結果，沒有重新執行模型。按「啟動 TC-VAD 風險偵測」繼續。';
    el('case-execution-details').textContent = `正式案例 ${selected.sampleId}：已讀取保存的攻擊與防禦結果，沒有重新執行模型。`;
    button.disabled = false;
    el('btn-main-tcvad').disabled = false;
    flow(2);
  } catch (error) {
    if (version === requestVersion) {
      el('case-status').textContent = `案例展示失敗：${error.message}`;
      button.disabled = false;
    }
  }
}

function showRisk() {
  if (!data) return;
  const { attack, attacked } = data;
  const level = attacked.risk_level;
  const info = riskInfo[level];
  ['low', 'med', 'high'].forEach(slot => {
    el(`slot-${slot}`).className = 'slot-card';
    el(`img-slot-${slot}`).style.display = 'none';
    el(`box-${slot}`).querySelector('.slot-empty-text').style.display = 'inline';
    el(`risk-val-${slot}`).textContent = 'Risk: ---';
    el(`badge-${slot}`).className = 'risk-badge bg-light text-secondary';
    el(`badge-${slot}`).textContent = '待檢測';
  });

  el('tcvad-wrapper').style.display = 'block';
  el(`slot-${info.slot}`).className = 'slot-card slot-active';
  el(`box-${info.slot}`).querySelector('.slot-empty-text').style.display = 'none';
  el(`img-slot-${info.slot}`).src = attack.mftt_image_url;
  el(`img-slot-${info.slot}`).style.display = 'inline-block';
  const score = Number(attacked.risk_score);
  el(`risk-val-${info.slot}`).textContent = `Risk: ${Number.isFinite(score) ? score.toFixed(4) : '未回傳'}`;
  el(`badge-${info.slot}`).className = `risk-badge ${info.badge}`;
  el(`badge-${info.slot}`).textContent = info.label;
  el('tcvad-action').textContent = attacked.action || info.label;

  const f = attacked.features || {};
  const fmt = value => Number.isFinite(Number(value)) ? Number(value).toFixed(4) : '未回傳';
  el('feature-d-center').textContent = fmt(f.d_center);
  el('feature-d-iqr').textContent = fmt(f.d_iqr);
  el('feature-d-tail').textContent = fmt(f.d_tail);
  el('feature-d-q95').textContent = fmt(f.d_q95);
  el('case-detector-details').textContent =
    `模型用途：部署模型（${attacked.detector_purpose || '未回傳'}）。風險分數不是攻擊機率。`;

  const captions = Array.isArray(attacked.captions) ? attacked.captions : [];
  const names = Array.isArray(attacked.caption_names) ? attacked.caption_names : [];
  const list = el('caption-variants-list');
  list.replaceChildren();
  el('caption-variants-note').textContent = captions.length === 21
    ? '以下是原圖與 20 種固定旋轉／縮放轉換後，由 BLIP 實際產生的描述。'
    : `後端保存 ${captions.length} 句描述；以下只顯示實際回傳內容。`;
  el('case-caption-details').style.display = captions.length ? 'inline-block' : 'none';
  el('case-caption-pending').style.display = captions.length ? 'none' : 'inline';
  if (!captions.length) el('case-caption-pending').textContent = '此案例沒有保存 BLIP 描述。';
  captions.forEach((caption, index) => {
    const li = document.createElement('li');
    const name = names[index] || `第 ${index + 1} 組`;
    li.textContent = `${name === 'base' ? '原始圖' : name}：${caption}`;
    list.appendChild(li);
  });

  el('enable-defense-container').style.display = level === 'medium' ? 'block' : 'none';
  el('route-message').style.display = 'block';
  el('route-message').textContent = level === 'low'
    ? '低風險直接放行，不進入第二階段。'
    : level === 'high'
      ? '高風險直接攔截，不進入第二階段。'
      : '中風險可查看已保存的第二階段修復結果。';
  el('defense-section').style.display = 'none';
  flow(3);
  el('tcvad-section').scrollIntoView({ behavior: 'smooth' });
}

function renderCaseTargetScores(scores) {
  const empty = el('case-target-score-empty');
  hideCaseTargetScoreOutcome();
  const chart = el('case-target-score-chart');
  const bars = el('case-target-score-bars');
  chart.style.display = 'none';
  bars.replaceChildren();
  if (!scores) {
    empty.textContent = '此案例沒有保存目標語意相似度資料。';
    empty.style.display = 'block';
    return;
  }
  const threshold = Number(scores.threshold);
  const values = [scores.clean, scores.attacked, scores.final];
  const isFiniteValue = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
  if (threshold !== 0.8 || !isFiniteValue(values[0]) || !isFiniteValue(values[1]) ||
      (values[2] !== null && !isFiniteValue(values[2]))) {
    empty.textContent = '相似度資料不完整，無法繪製比較結果。';
    empty.style.display = 'block';
    return;
  }
  const entries = [
    ['原圖描述', scores.clean, '#16a34a'],
    ['攻擊圖描述（修復前）', scores.attacked, '#dc2626'],
    ['修復後描述', scores.final, '#2563eb']
  ];
  for (const [label, score, color] of entries) {
    const row = document.createElement('div');
    row.className = 'mb-3';
    const heading = document.createElement('div');
    heading.className = 'd-flex justify-content-between fw-bold small mb-1';
    const name = document.createElement('span');
    name.textContent = label;
    const value = document.createElement('span');
    value.textContent = score === null ? '無輸出' : Number(score).toFixed(4);
    heading.append(name, value);
    const track = document.createElement('div');
    track.className = 'target-score-track';
    track.style.cssText = 'position:relative;height:24px;background:#e2e8f0;border-radius:6px;overflow:hidden';
    const fill = document.createElement('div');
    fill.style.cssText = `height:100%;border-radius:6px;background:${color};width:${score === null ? 0 : Math.max(0, Math.min(1, Number(score))) * 100}%`;
    const marker = document.createElement('div');
    marker.style.cssText = 'position:absolute;top:0;bottom:0;left:80%;border-left:2px dashed #0f172a';
    track.append(fill, marker);
    row.append(heading, track);
    bars.appendChild(row);
  }
  el('case-target-score-conclusion').textContent = scores.final === null
    ? '最終處置沒有輸出描述。'
    : `攻擊圖 ${Number(scores.attacked) >= threshold ? '達到' : '未達到'} 0.80；修復後 ${Number(scores.final) >= threshold ? '達到' : '未達到'} 0.80。`;
  const outcome = el('case-target-score-outcome');
  caseOutcomeFailed = scores.final !== null && Number(scores.final) >= threshold;
  caseOutcomeDismissed = false;
  const detail = el('case-target-score-outcome-detail');
  if (detail) detail.textContent = caseOutcomeFailed
    ? `修復後描述與目標語意的相似度為 ${Number(scores.final).toFixed(4)}，仍達到 0.80 攻擊門檻；攻擊目標語意仍存在。`
    : '';
  empty.style.display = 'none';
  chart.style.display = 'block';
  if (outcome) outcome.style.display = caseOutcomeFailed ? 'flex' : 'none';
  requestAnimationFrame(showCaseTargetScoreOutcome);
}

function showRepair() {
  if (!data || data.attacked.risk_level !== 'medium') return;
  const { attack, attacked, clean, caseInfo: info } = data;
  el('image-final-clean').src = info.source_image_url || '';
  el('image-final-attack').src = attack.mftt_image_url || '';
  el('image-final-repaired').src = attacked.repaired_image_url || '';
  el('final-clean-caption').value = clean.base_caption || attack.clean_caption || '';
  el('final-attack-caption').value = attacked.base_caption || attack.attack_caption || '';
  el('final-repaired-caption').value = attacked.final_caption || '（未回傳修復描述）';
  renderCaseTargetScores(data.defense.target_similarity || attacked.target_similarity || null);
  el('defense-section').style.display = 'block';
  el('defense-section').scrollIntoView({ behavior: 'smooth' });
  flow(4);
}

document.addEventListener('DOMContentLoaded', () => {
  renderPicker();
  el('start-attack-btn').textContent = '展示這個案例';
  el('start-attack-btn').addEventListener('click', showExample);
  el('btn-main-tcvad').addEventListener('click', showRisk);
  el('btn-open-defense').addEventListener('click', showRepair);
});

function hideCaseTargetScoreOutcome() {
  const panel = el('case-target-score-outcome');
  if (!panel) return;
  panel.classList.remove('is-visible');
  panel.style.display = 'none';
  panel.setAttribute('aria-hidden', 'true');
}
function showCaseTargetScoreOutcome() {
  const panel = el('case-target-score-outcome');
  if (!panel || !caseOutcomeFailed || caseOutcomeDismissed) { hideCaseTargetScoreOutcome(); return; }
  alignCaseOutcomeToPanel();
  panel.style.display = 'flex';
  panel.setAttribute('aria-hidden', 'false');
  requestAnimationFrame(() => panel.classList.add('is-visible'));
}
function alignCaseOutcomeToPanel() {
  const panel = el('case-target-score-outcome');
  const section = el('defense-section');
  if (!panel || !section) return;
  const rect = section.getBoundingClientRect();
  const inset = Math.max(12, window.innerWidth - rect.right + 12);
  panel.style.right = `${inset}px`;
}
function dismissCaseTargetScoreOutcome() {
  caseOutcomeDismissed = true;
  hideCaseTargetScoreOutcome();
}
window.addEventListener('resize', alignCaseOutcomeToPanel);
window.addEventListener('scroll', alignCaseOutcomeToPanel, { passive: true });
