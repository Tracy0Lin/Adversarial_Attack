// Only display values returned by the actual AttackVLM and BLIP defense jobs.
let attackJobId = null;
let attackData = null;
let defenseData = null;
let caseId = null;
let attackRunning = false;
let caseRequestVersion = 0;
let targetOutcomeFailed = false;
let targetOutcomeDismissed = false;

const FEATURE_CARD_IDS = {
  d_center: 'feature-d-center',
  d_iqr: 'feature-d-iqr',
  d_tail: 'feature-d-tail',
  d_q95: 'feature-d-q95'
};
function clearFeatureCards() {
  Object.values(FEATURE_CARD_IDS).forEach(id => {
    const element = document.getElementById(id);
    if (element) element.textContent = '等待風險偵測';
  });
  const note = document.getElementById('detector-details');
  if (note) note.textContent = '完成固定轉換偵測後顯示模型用途；風險分數不是攻擊機率。';
}
function renderFeatureCards(features) {
  const values = features || {};
  for (const [key, id] of Object.entries(FEATURE_CARD_IDS)) {
    const element = document.getElementById(id);
    const raw = values[key];
    const value = raw === null || raw === undefined || raw === '' ? NaN : Number(raw);
    if (element) element.textContent = Number.isFinite(value) ? value.toFixed(4) : '未回傳';
  }
}

function clearAttackCaptionVariants() {
  const details = document.getElementById('attack-caption-details');
  const list = document.getElementById('attack-caption-list');
  const note = document.getElementById('attack-caption-note');
  const pending = document.getElementById('attack-caption-pending');
  if (details) details.style.display = 'none';
  if (pending) pending.style.display = 'inline';
  if (list) list.replaceChildren();
  if (note) note.textContent = '完成風險偵測後顯示。';
}

function captionTransformLabel(name, index) {
  if (name === 'base') return '原始圖';
  const rotate = /^rotate_([mp])(\d+)$/.exec(name || '');
  if (rotate) return `旋轉 ${rotate[1] === 'm' ? '−' : '+'}${rotate[2]}°`;
  const resize = /^rescale_(\d+)$/.exec(name || '');
  if (resize) return `縮放 ${Number(resize[1])}%`;
  return name || `第 ${index + 1} 組`;
}

function renderAttackCaptionVariants(attacked) {
  const details = document.getElementById('attack-caption-details');
  const list = document.getElementById('attack-caption-list');
  const note = document.getElementById('attack-caption-note');
  if (!details || !list || !note) {
    console.error('第一階段描述區塊缺少 HTML 元素，請確認模板中的 attack-caption ID。');
    return;
  }
  const captions = Array.isArray(attacked.captions) ? attacked.captions : [];
  const names = Array.isArray(attacked.caption_names) ? attacked.caption_names : [];

  list.replaceChildren();
  details.style.display = 'block';
  const pending = document.getElementById('attack-caption-pending');
  if (pending) pending.style.display = 'none';
  if (!captions.length) {
    note.textContent = '後端沒有回傳轉換描述；請確認 defend_pair_cli.py 有回傳 captions 與 caption_names。';
    return;
  }

  note.textContent = `以下為原圖與旋轉／縮放版本由 BLIP 實際產生的 ${captions.length} 句描述。`;
  captions.forEach((caption, index) => {
    const item = document.createElement('li');
    item.className = 'mb-2';
    const label = document.createElement('strong');
    label.textContent = `${captionTransformLabel(names[index], index)}：`;
    const text = document.createElement('span');
    text.textContent = String(caption);
    item.append(label, text);
    list.appendChild(item);
  });
}

function setStatus(message, finished = false) {
  document.getElementById('opt-status').textContent = message;
  document.getElementById('opt-percent').textContent = finished ? '完成' : '處理中';
  document.getElementById('opt-progress-bar').style.width = finished ? '100%' : '0%';
}

function selectedCaseId() {
  const value = Number(document.getElementById('case-id-input').value);
  if (!Number.isInteger(value) || value < 1 || value > 1000) {
    throw new Error('案例 ID 請輸入 1 到 1000');
  }
  return String(value).padStart(4, '0');
}

async function loadFormalCase() {
  if (attackRunning) return false;
  const version = ++caseRequestVersion;
  caseId = null;
  attackJobId = attackData = defenseData = null;
  document.getElementById('start-attack-btn').disabled = true;
  document.getElementById('btn-main-tcvad').disabled = true;
  document.getElementById('tcvad-wrapper').style.display = 'none';
  clearAttackCaptionVariants();
  clearFeatureCards();
  document.getElementById('defense-section').style.display = 'none';
  document.getElementById('target-score-chart').style.display = 'none';
  targetOutcomeFailed = false;
  targetOutcomeDismissed = false;
  hideTargetScoreOutcome();
  document.getElementById('target-score-empty').textContent = '完成攻擊與防禦推論後顯示真實分數。';
  document.getElementById('matrix-target-caption').textContent = '［載入案例後顯示］';
  document.getElementById('case-status').textContent = '讀取配對圖片與描述中…';
  for (const name of ['matrix-target-img', 'original-img', 'matrix-clean-img', 'real-adv-img']) {
    document.getElementById(name).style.display = 'none';
  }
  try {
    const id = selectedCaseId();
    const url = document.body.dataset.caseUrlTemplate.replace('CASE_ID', id);
    const response = await postJob(url, { cache: 'no-store' });
    if (version !== caseRequestVersion) return false;
    caseId = response.sample_id;
    document.getElementById('matrix-target-caption').textContent = response.target_caption || '（目標描述未回傳）';
    const matrixTarget = document.getElementById('matrix-target-img');
    matrixTarget.src = response.target_image_url;
    matrixTarget.style.display = 'block';
    for (const name of ['original-img', 'matrix-clean-img']) {
      const img = document.getElementById(name);
      img.src = response.source_image_url;
      img.style.display = 'block';
    }
    document.getElementById('case-status').textContent = `已載入案例 ${caseId} 的正式配對圖與描述`;
    document.getElementById('start-attack-btn').disabled = false;
    return true;
  } catch (error) {
    if (version === caseRequestVersion) {
      document.getElementById('case-status').textContent = `案例載入失敗：${error.message}`;
    }
    return false;
  }
}

async function postJob(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || data.message || `HTTP ${response.status}`);
  return data;
}

async function waitJob(url, onState) {
  const deadline = Date.now() + 3600 * 1000;
  while (Date.now() < deadline) {
    const response = await fetch(url, { cache: 'no-store' });
    if (!response.ok) throw new Error(`查詢工作狀態失敗：HTTP ${response.status}`);
    const job = await response.json();
    if (job.state === 'done') return job.result;
    if (job.state === 'failed') throw new Error(job.error || '後端執行失敗');
    onState(job.state === 'queued' ? '等待 GPU 工作排程…' : '正式模型運算中…');
    await new Promise(resolve => setTimeout(resolve, 2500));
  }
  throw new Error('等待逾時，請檢查遠端工作狀態與 runner.log');
}

async function startFormalAttack() {
  if (attackRunning) return;
  let currentId;
  try { currentId = selectedCaseId(); } catch (error) { alert(error.message); return; }
  if (caseId !== currentId && !(await loadFormalCase())) return;
  const button = document.getElementById('start-attack-btn');
  attackRunning = true;
  button.disabled = true;
  document.getElementById('case-id-input').disabled = true;
  document.getElementById('btn-main-tcvad').disabled = true;
  document.getElementById('tcvad-wrapper').style.display = 'none';
  document.getElementById('defense-section').style.display = 'none';
  document.getElementById('target-score-chart').style.display = 'none';
  targetOutcomeFailed = false;
  targetOutcomeDismissed = false;
  hideTargetScoreOutcome();
  document.getElementById('target-score-empty').textContent = '等待本次防禦描述與目標句評分。';
  attackData = defenseData = attackJobId = null;
  document.getElementById('inf-blip').textContent = '［攻擊運算中］';
  document.getElementById('clean-blip').textContent = '［等待來源圖推論］';
  document.getElementById('real-adv-img').style.display = 'none';
  document.getElementById('attack-placeholder').style.display = 'block';
  setStatus(`排程正式配對案例 ${caseId}…`);

  try {
    const job = await postJob(document.body.dataset.attackUrl, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample_id: caseId })
    });
    attackJobId = job.job_id;
    attackData = await waitJob(job.status_url, message => setStatus(message));
    const image = document.getElementById('real-adv-img');
    image.src = attackData.mftt_image_url;
    image.style.display = 'block';
    document.getElementById('attack-placeholder').style.display = 'none';
    document.getElementById('inf-blip').textContent = attackData.attack_caption || '［攻擊描述未回傳］';
    document.getElementById('clean-blip').textContent =
      attackData.clean_caption || '［原圖描述未回傳］';
    document.getElementById('attack-details').textContent =
      'MF-ii 與 MF-tt 已執行；右側是 MF-tt 圖片。此處的攻擊描述來自原腳本選出的 caption（nucleus sampling）。單張不計算 ASR。';
    setStatus('攻擊圖片已生成，請啟動風險偵測', true);
    document.getElementById('btn-main-tcvad').disabled = false;
  } catch (error) {
    setStatus(`執行失敗：${error.message}`);
    alert(`AttackVLM 執行失敗：${error.message}`);
  } finally {
    attackRunning = false;
    document.getElementById('case-id-input').disabled = false;
    button.disabled = false;
  }
}

async function restoreCompletedAttack(jobId) {
  try {
    const job = await postJob(`/api/attackvlm/jobs/${encodeURIComponent(jobId)}`, { cache: 'no-store' });
    if (job.kind !== 'attack' || job.state !== 'done' || !job.result?.sample_id) {
      throw new Error('指定的攻擊工作尚未完成');
    }
    document.getElementById('case-id-input').value = Number(job.result.sample_id);
    if (!(await loadFormalCase())) throw new Error('無法載入原案例的來源圖');
    attackJobId = jobId;
    attackData = job.result;
    const image = document.getElementById('real-adv-img');
    image.src = attackData.mftt_image_url;
    image.style.display = 'block';
    document.getElementById('attack-placeholder').style.display = 'none';
    document.getElementById('inf-blip').textContent = attackData.attack_caption || '［描述未回傳］';
    document.getElementById('clean-blip').textContent =
      attackData.clean_caption || '［原圖描述未回傳］';
    document.getElementById('attack-details').textContent =
      `已從工作 ${jobId} 讀取 MF-tt 圖片；未重跑 GPU 攻擊。`;
    document.getElementById('btn-main-tcvad').disabled = false;
    setStatus('既有攻擊結果已載入', true);
    const defenseId = new URLSearchParams(window.location.search).get('defense_job');
    if (defenseId) {
      const saved = await postJob(`/api/attackvlm/jobs/${encodeURIComponent(defenseId)}`, { cache: 'no-store' });
      if (saved.kind !== 'defend_pair' || saved.state !== 'done' ||
          (saved.result.attack_job_id && saved.result.attack_job_id !== jobId)) {
        throw new Error('指定的防禦工作與攻擊工作不相符或尚未完成');
      }
      defenseData = saved.result;
      renderDefenseData(false);
      if (defenseData.attacked.risk_level === 'medium') {
        openDefenseSection(false);
      }
      document.getElementById('btn-main-tcvad').disabled = true;
      setStatus('既有攻擊與防禦結果已載入', true);
    }
  } catch (error) {
    document.getElementById('case-status').textContent = `讀取既有工作失敗：${error.message}`;
    if (!caseId) loadFormalCase();
  }
}

function renderTargetScores(scores, level) {
  const chart = document.getElementById('target-score-chart');
  hideTargetScoreOutcome();
  const empty = document.getElementById('target-score-empty');
  chart.style.display = 'none';
  if (!scores) {
    empty.textContent = '此舊工作尚未計算目標語意相似度，沒有可顯示的分數。';
    empty.style.display = 'block';
    return;
  }
  const threshold = Number(scores.threshold);
  const values = [scores.clean, scores.attacked, scores.final];
  if (threshold !== 0.8 || values.slice(0, 2).some(v => !Number.isFinite(v)) ||
      (values[2] !== null && !Number.isFinite(values[2]))) {
    empty.textContent = '相似度資料不完整，請檢查後端紀錄。';
    empty.style.display = 'block';
    return;
  }
  const items = [
    ['原圖描述', scores.clean, '#16a34a'],
    ['攻擊圖描述（修復前）', scores.attacked, '#dc2626'],
    [level === 'medium' ? '修復後描述' : level === 'low' ? '放行後描述' : '阻擋後描述',
     scores.final, '#2563eb']
  ];
  const bars = document.getElementById('target-score-bars');
  bars.replaceChildren();
  for (const [label, score, color] of items) {
    const row = document.createElement('div');
    row.className = 'mb-3';
    const heading = document.createElement('div');
    heading.className = 'd-flex justify-content-between fw-bold small mb-1';
    const name = document.createElement('span');
    name.textContent = label;
    const value = document.createElement('span');
    value.textContent = score === null ? '無輸出（已阻擋）' : Number(score).toFixed(4);
    heading.append(name, value);
    const track = document.createElement('div');
    track.className = 'target-score-track';
    const fill = document.createElement('div');
    fill.className = 'target-score-fill';
    fill.style.width = `${score === null ? 0 : Math.max(0, Math.min(1, Number(score))) * 100}%`;
    fill.style.backgroundColor = color;
    const line = document.createElement('div');
    line.className = 'target-score-threshold';
    track.append(fill, line);
    row.append(heading, track);
    bars.appendChild(row);
  }
  document.getElementById('target-score-conclusion').textContent =
    `攻擊圖：${scores.attacked >= threshold ? '達到' : '未達到'} 0.80；` +
    (scores.final === null ? '最終被阻擋，沒有輸出描述。' :
      `最終輸出：${scores.final >= threshold ? '仍達到' : '未達到'} 0.80。`);
  const outcome = document.getElementById('target-score-outcome');
  targetOutcomeFailed = scores.final !== null && Number(scores.final) >= threshold;
  targetOutcomeDismissed = false;
  const detail = document.getElementById('target-score-outcome-detail');
  if (detail) detail.textContent = targetOutcomeFailed
    ? `修復後描述與目標語意的相似度為 ${Number(scores.final).toFixed(4)}，仍達到 0.80 攻擊門檻；攻擊目標語意仍存在。`
    : '';
  empty.style.display = 'none';
  chart.style.display = 'block';
  if (outcome) outcome.style.display = targetOutcomeFailed ? 'flex' : 'none';
  requestAnimationFrame(showTargetScoreOutcome);
}

function renderDefenseData(scroll = true) {
  const clean = defenseData.clean;
  const attacked = defenseData.attacked;
  const level = attacked.risk_level;
  if (!['low', 'medium', 'high'].includes(level)) throw new Error('後端風險層級無效');
  document.getElementById('clean-blip').textContent = clean.base_caption;
  document.getElementById('inf-blip').textContent = attacked.base_caption;
  renderAttackCaptionVariants(attacked);
  document.getElementById('tcvad-wrapper').style.display = 'block';
  const names = { low: 'low', medium: 'med', high: 'high' };
  const texts = { low: '低風險・放行', medium: '中風險・修復', high: '高風險・阻擋' };
  const classes = { low: 'risk-low', medium: 'risk-med', high: 'risk-high' };
  for (const slot of ['low', 'med', 'high']) {
    document.getElementById(`slot-${slot}`).className = 'slot-card';
    document.getElementById(`box-${slot}`).textContent = '無樣本';
    document.getElementById(`risk-val-${slot}`).textContent = 'Risk: ---';
    const badge = document.getElementById(`badge-${slot}`);
    badge.className = 'risk-badge bg-light text-secondary';
    badge.textContent = '待檢測';
  }
  const slot = names[level];
  document.getElementById(`slot-${slot}`).className = 'slot-card slot-active';
  const box = document.getElementById(`box-${slot}`);
  const img = document.createElement('img');
  img.src = attackData.mftt_image_url;
  img.alt = '經 MF-tt 攻擊的圖片';
  box.replaceChildren(img);
  document.getElementById(`risk-val-${slot}`).textContent = `Risk: ${Number(attacked.risk_score).toFixed(4)}`;
  const badge = document.getElementById(`badge-${slot}`);
  badge.className = `risk-badge ${classes[level]}`;
  badge.textContent = texts[level];
  const f = attacked.features || {};
  renderFeatureCards(f);
  document.getElementById('detector-details').textContent =
    `流程：BLIP 描述 → CLIP ViT-B/32 → 四維統計特徵 → SVM。` +
    `用途：部署模型（${attacked.detector_purpose || '未回傳'}，與正式五折 OOF 評估分開）；風險分數不是攻擊機率。`;
  renderTargetScores(defenseData.target_similarity, level);
  const nextStep = document.getElementById('enable-defense-container');
  const nextButton = nextStep.querySelector('button');
  if (level === 'medium') {
    nextStep.style.display = 'flex';
    nextButton.textContent = '查看第二階段修復結果';
  } else {
    // Low 直接放行、High 直接攔截；兩者停在風險分流，不顯示第 5 步。
    nextStep.style.display = 'none';
    document.getElementById('defense-section').style.display = 'none';
  }
  document.getElementById('btn-main-tcvad').textContent = '風險偵測完成';
  if (scroll) document.getElementById('tcvad-section').scrollIntoView({ behavior: 'smooth' });
}

async function triggerTCVADPipeline() {
  if (!attackJobId || !attackData) return;
  const button = document.getElementById('btn-main-tcvad');
  button.disabled = true;
  button.textContent = '固定轉換與 BLIP 推論中…';
  try {
    const job = await postJob(document.body.dataset.defendUrl, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ attack_job_id: attackJobId })
    });
    defenseData = await waitJob(job.status_url, message => { button.textContent = message; });
    renderDefenseData(true);
  } catch (error) {
    button.disabled = false;
    button.textContent = '重新啟動 TC-VAD 風險偵測';
    alert(`防禦執行失敗：${error.message}`);
  }
}

function openDefenseSection(scroll = true) {
  if (!defenseData || !attackData) return;
  if (defenseData.attacked.risk_level !== 'medium') return;
  const clean = defenseData.clean;
  const attacked = defenseData.attacked;
  const section = document.getElementById('defense-section');
  const box = document.getElementById('box-defense');
  const message = document.getElementById('defense-status-msg');
  const badge = document.getElementById('defense-action-badge');
  const level = attacked.risk_level;
  box.replaceChildren();
  document.getElementById('txt-clean').value = clean.base_caption || '';
  document.getElementById('txt-attack').value = attacked.base_caption || '';
  document.getElementById('txt-final-caption').value = attacked.final_caption || '［已阻擋，不輸出描述］';
  if (level === 'medium') {
    const img = document.createElement('img');
    img.src = attacked.repaired_image_url;
    img.alt = 'bilateral_strong 修復圖';
    box.appendChild(img);
    message.textContent = '中風險：對輸入圖做雙邊濾波後重新產生描述';
    badge.textContent = 'Medium・修復';
    badge.className = 'badge bg-warning text-dark';
  } else if (level === 'low') {
    const img = document.createElement('img');
    img.src = attackData.mftt_image_url;
    img.alt = '低風險直接放行的輸入圖';
    box.appendChild(img);
    message.textContent = '低風險：原描述直接放行，未執行濾波';
    badge.textContent = 'Low・放行';
    badge.className = 'badge bg-success';
  } else {
    box.textContent = '高風險：輸入遭阻擋';
    message.textContent = '高風險：未執行修復，也不輸出描述';
    badge.textContent = 'High・阻擋';
    badge.className = 'badge bg-danger';
  }
  section.style.display = 'block';
  if (scroll) section.scrollIntoView({ behavior: 'smooth' });
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('case-id-input').addEventListener('input', () => {
    caseId = null;
    document.getElementById('start-attack-btn').disabled = true;
  });
  const completedJob = new URLSearchParams(window.location.search).get('attack_job');
  if (completedJob) restoreCompletedAttack(completedJob);
  else loadFormalCase();
});

function hideTargetScoreOutcome() {
  const panel = document.getElementById('target-score-outcome');
  if (!panel) return;
  panel.classList.remove('is-visible');
  panel.style.display = 'none';
  panel.setAttribute('aria-hidden', 'true');
}
function showTargetScoreOutcome() {
  const panel = document.getElementById('target-score-outcome');
  if (!panel || !targetOutcomeFailed || targetOutcomeDismissed) { hideTargetScoreOutcome(); return; }
  alignTargetScoreOutcomeToPanel();
  panel.style.display = 'flex';
  panel.setAttribute('aria-hidden', 'false');
  requestAnimationFrame(() => panel.classList.add('is-visible'));
}
function alignTargetScoreOutcomeToPanel() {
  const panel = document.getElementById('target-score-outcome');
  const section = document.getElementById('defense-section');
  if (!panel || !section) return;
  const rect = section.getBoundingClientRect();
  const inset = Math.max(12, window.innerWidth - rect.right + 12);
  panel.style.right = `${inset}px`;
}
function dismissTargetScoreOutcome() {
  targetOutcomeDismissed = true;
  hideTargetScoreOutcome();
}
window.addEventListener('resize', alignTargetScoreOutcomeToPanel);
window.addEventListener('scroll', alignTargetScoreOutcomeToPanel, { passive: true });
