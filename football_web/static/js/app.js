/* MatchCast — app.js */

const API = {
  status:      ()     => fetch('/api/status').then(r => r.json()),
  teams:       ()     => fetch('/api/teams').then(r => r.json()),
  predict:     (b)    => fetch('/api/predict',           { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  compare:     (b)    => fetch('/api/compare',           { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  group:       (b)    => fetch('/api/simulate/group',    { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  bracket:     (b)    => fetch('/api/simulate/bracket',  { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  history:     ()     => fetch('/api/history').then(r => r.json()),
  historySave: (b)    => fetch('/api/history/save',      { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  historyDel:  (b)    => fetch('/api/history/delete',    { method:'POST', headers:CT, body:JSON.stringify(b) }).then(r => r.json()),
  leaderboard: ()     => fetch('/api/leaderboard').then(r => r.json()),
  diagnostics: ()     => fetch('/api/diagnostics').then(r => r.json()),
};
const CT = {'Content-Type':'application/json'};

let allTeams = [];
let selectedHome = '', selectedAway = '';
let activeModel  = 'historical';
let lastPrediction = null;

// ── THEME ──────────────────────────────────────────────────
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.getElementById('theme-icon').textContent = t === 'dark' ? '☀️' : '🌙';
  localStorage.setItem('mc-theme', t);
  const src = t === 'dark' ? '/static/logo_dark.png' : '/static/logo_light.png';
  document.querySelectorAll('.mc-logo').forEach(img => img.src = src);
}
applyTheme(localStorage.getItem('mc-theme') || 'dark');
document.getElementById('theme-toggle')?.addEventListener('click', () => {
  applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
});

// ── LOADER ─────────────────────────────────────────────────
function pollStatus() {
  const overlay = document.getElementById('loader-overlay');
  const sub     = document.getElementById('loader-sub');
  const dot     = document.getElementById('badge-dot');
  const badge   = document.getElementById('badge-text');
  const msgs = ['Downloading match data…','Computing ELO ratings…','Building Bayesian model…','Sampling MCMC chains…','Almost ready…'];
  let mi = 0;
  const rot = setInterval(() => { sub.textContent = msgs[mi = (mi+1)%msgs.length]; }, 3500);

  const check = async () => {
    try {
      const d = await API.status();
      if (d.ready) {
        clearInterval(rot);
        overlay.classList.add('hidden');
        setTimeout(() => overlay.remove(), 600);
        dot.classList.add('ready');
        badge.textContent = `${d.n_teams} teams · ${d.n_matches.toLocaleString()} matches`;
        ['btn-predict','btn-compare','btn-group','btn-bracket'].forEach(id => {
          const el = document.getElementById(id);
          if (el) el.disabled = false;
        });
        await loadTeams();
        buildGroupInputs(); buildBracketInputs(4);
        initFixtureTab();
        loadFixtures();
        loadHistory();
      } else if (d.error) {
        clearInterval(rot); sub.textContent = 'Error: ' + d.error;
      } else { setTimeout(check, 2500); }
    } catch { setTimeout(check, 3000); }
  };
  check();
}

// ── TEAMS ──────────────────────────────────────────────────
async function loadTeams() {
  const d = await API.teams();
  allTeams = d.teams;
  setupAC('input-home', 'ac-home', t => { selectedHome = t; updateAdvLabels(); });
  setupAC('input-away', 'ac-away', t => { selectedAway = t; updateAdvLabels(); });
  setupAC('cmp-home', 'ac-cmp-home', t => { cmpHome = t; });
  setupAC('cmp-away', 'ac-cmp-away', t => { cmpAway = t; });
}

function setupAC(inputId, listId, onSelect) {
  const input = document.getElementById(inputId);
  const list  = document.getElementById(listId);
  if (!input || !list) return;
  let ai = -1;
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase(); onSelect('');
    if (!q) { list.classList.remove('open'); return; }
    const m = allTeams.filter(t => t.toLowerCase().includes(q)).slice(0,8);
    if (!m.length) { list.classList.remove('open'); return; }
    list.innerHTML = m.map(x => `<li>${x}</li>`).join('');
    list.classList.add('open'); ai = -1;
  });
  list.addEventListener('click', e => {
    if (e.target.tagName === 'LI') { input.value = e.target.textContent; onSelect(e.target.textContent); list.classList.remove('open'); }
  });
  input.addEventListener('keydown', e => {
    const items = list.querySelectorAll('li'); if (!items.length) return;
    if (e.key==='ArrowDown'){ai=Math.min(ai+1,items.length-1);items.forEach((el,i)=>el.classList.toggle('selected',i===ai));e.preventDefault();}
    else if(e.key==='ArrowUp'){ai=Math.max(ai-1,0);items.forEach((el,i)=>el.classList.toggle('selected',i===ai));e.preventDefault();}
    else if(e.key==='Enter'&&ai>=0){input.value=items[ai].textContent;onSelect(items[ai].textContent);list.classList.remove('open');e.preventDefault();}
    else if(e.key==='Escape') list.classList.remove('open');
  });
  document.addEventListener('click', e => {
    if (!input.contains(e.target) && !list.contains(e.target)) {
      list.classList.remove('open');
      if (allTeams.includes(input.value.trim())) onSelect(input.value.trim());
    }
  });
}

// Dynamic autocomplete for group/bracket inputs
function setupDynAC(inputId, onSelect) {
  const input = document.getElementById(inputId);
  if (!input) return;
  const listId = 'ac-' + inputId;
  let list = document.getElementById(listId);
  if (!list) {
    list = document.createElement('ul');
    list.className = 'autocomplete-list';
    list.id = listId;
    input.parentNode.appendChild(list);
  }
  setupAC(inputId, listId, onSelect);
}

function updateAdvLabels() {
  document.getElementById('label-home-missing').textContent = (selectedHome||'Home') + ' — key player missing';
  document.getElementById('label-away-missing').textContent = (selectedAway||'Away') + ' — key player missing';
}

// ── MODEL TOGGLE ───────────────────────────────────────────
document.querySelectorAll('.model-toggle-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.model-toggle-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active'); activeModel = btn.dataset.model;
    const adv = document.getElementById('advanced-options');
    adv.style.display = activeModel === 'advanced' ? 'flex' : 'none';
    resetPredPanel();
  });
});

function resetPredPanel() {
  document.getElementById('charts-grid').style.display = 'none';
  document.getElementById('empty-state').style.display = 'flex';
  document.getElementById('summary-card').style.display = 'none';
  const p = document.getElementById('charts-panel');
  p.style.alignItems = 'center'; p.style.justifyContent = 'center';
}

// ── PREDICT ────────────────────────────────────────────────
document.getElementById('btn-predict')?.addEventListener('click', async () => {
  const th = document.getElementById('input-home').value.trim();
  const ta = document.getElementById('input-away').value.trim();
  if (!selectedHome && allTeams.includes(th)) selectedHome = th;
  if (!selectedAway && allTeams.includes(ta)) selectedAway = ta;
  if (!selectedHome) return showToast('Select the home team.');
  if (!selectedAway) return showToast('Select the away team.');
  if (selectedHome === selectedAway) return showToast('Teams must be different.');

  setBtnLoading('btn-predict', 'btn-text', 'btn-spinner', 'Calculating…', true);
  resetPredPanel();
  try {
    const res = await API.predict({
      home: selectedHome, away: selectedAway,
      neutral: document.getElementById('chk-neutral').checked,
      model: activeModel,
      home_key_missing: document.getElementById('chk-home-missing').checked,
      away_key_missing: document.getElementById('chk-away-missing').checked,
    });
    if (res.error) { showToast(res.error); return; }
    lastPrediction = { ...res, home: selectedHome, away: selectedAway,
                       model: activeModel, match_date: document.getElementById('input-match-date').value };
    renderResult(res);
  } catch { showToast('Connection error.'); }
  finally { setBtnLoading('btn-predict', 'btn-text', 'btn-spinner', 'Predict', false); }
});

function renderResult(res) {
  document.getElementById('summary-teams').innerHTML = `
    <div class="team-name">${selectedHome}</div>
    <div class="vs-pill">VS</div>
    <div class="team-name">${selectedAway}</div>`;

  document.getElementById('prob-bars').innerHTML = [
    {label: selectedHome.split(' ')[0], pct: res.prob_home, color:'linear-gradient(90deg,#00d2c1,#00c0f0)'},
    {label: 'Draw',                     pct: res.prob_draw, color:'#4a6080'},
    {label: selectedAway.split(' ')[0], pct: res.prob_away, color:'linear-gradient(90deg,#0a6eff,#8b5cf6)'},
  ].map(b => `
    <div class="prob-row">
      <span class="prob-label">${b.label}</span>
      <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${b.pct}%;background:${b.color}"></div></div>
      <span class="prob-pct">${b.pct}%</span>
    </div>`).join('');

  document.getElementById('score-badge').innerHTML = `
    ${res.score_home} – ${res.score_away}
    <div class="score-sub">Most likely score · ${res.exp_home} – ${res.exp_away} expected goals</div>`;

  const extra = document.getElementById('extra-stats');
  if (activeModel === 'advanced' && res.elo_home) {
    extra.innerHTML = `
      <div class="extra-row"><span>ELO ${selectedHome}</span><strong>${res.elo_home}</strong></div>
      <div class="extra-row"><span>ELO ${selectedAway}</span><strong>${res.elo_away}</strong></div>
      <div class="extra-row"><span>${selectedHome} key scorer</span><strong>${res.dep_name_home} (${res.dep_home}%)</strong></div>
      <div class="extra-row"><span>${selectedAway} key scorer</span><strong>${res.dep_name_away} (${res.dep_away}%)</strong></div>`;
    extra.style.display = 'flex';
  } else { extra.style.display = 'none'; }

  document.getElementById('summary-card').style.display = 'flex';

  const charts = res.charts; let html = '';
  html += chartCard('Score probability matrix', charts.heatmap, true);
  html += chartCard('Goal distribution (Poisson)', charts.poisson, false);
  if (activeModel === 'historical' && charts.scatter) html += chartCard('Position among all teams', charts.scatter, false);
  if (activeModel === 'advanced') {
    if (charts.elo_hist) html += chartCard('ELO rating history', charts.elo_hist, false);
    if (charts.dep)      html += chartCard('Key player goal dependency', charts.dep, true);
  }
  const grid = document.getElementById('charts-grid');
  grid.innerHTML = html; grid.style.display = 'grid';
  document.getElementById('empty-state').style.display = 'none';
  const p = document.getElementById('charts-panel');
  p.style.alignItems = 'flex-start'; p.style.justifyContent = 'flex-start';
}

// Save prediction
document.getElementById('btn-save-pred')?.addEventListener('click', async () => {
  if (!lastPrediction) return;
  try {
    const r = await API.historySave({ ...lastPrediction, user_email: currentUser?.email || null });
    if (r.auto_resolved) {
      showToast(`Saved & resolved: ${r.actual} — ${r.outcome}!`);
    } else {
      showToast('Prediction saved to history.');
    }
    loadHistory();
  } catch { showToast('Error saving prediction.'); }
});

let cmpHome = '', cmpAway = '';

document.getElementById('btn-compare')?.addEventListener('click', async () => {
  const th = document.getElementById('cmp-home').value.trim();
  const ta = document.getElementById('cmp-away').value.trim();
  if (!cmpHome && allTeams.includes(th)) cmpHome = th;
  if (!cmpAway && allTeams.includes(ta)) cmpAway = ta;
  if (!cmpHome) return showToast('Select home team.');
  if (!cmpAway) return showToast('Select away team.');
  if (cmpHome === cmpAway) return showToast('Teams must be different.');

  const btn = document.getElementById('btn-compare');
  btn.disabled = true; btn.textContent = 'Comparing…';
  try {
    const res = await API.compare({
      home: cmpHome, away: cmpAway,
      neutral: document.getElementById('cmp-neutral').checked,
    });
    if (res.error) { showToast(res.error); return; }
    renderCompare(res, cmpHome, cmpAway);
  } catch { showToast('Error.'); }
  finally { btn.disabled = false; btn.textContent = 'Compare models'; }
});

function renderCompare(res, home, away) {
  const cards = [
    { title:'Historical (Poisson+MCMC)', data: res.historical, cls:'', scoreCls:'' },
    { title:'Advanced (ELO+Players)',    data: res.advanced,   cls:'', scoreCls:'' },
    { title:'Consensus',                 data: res.consensus,  cls:'consensus', scoreCls:'gold' },
  ];
  document.getElementById('compare-cards').innerHTML = cards.map(c => `
    <div class="compare-card ${c.cls}">
      <div class="compare-card-title">${c.title}</div>
      <div class="cmp-score ${c.scoreCls}">${c.data.score || '—'}</div>
      <div class="cmp-row"><span>Win ${home}</span><strong>${c.data.prob_home}%</strong></div>
      <div class="cmp-row"><span>Draw</span><strong>${c.data.prob_draw}%</strong></div>
      <div class="cmp-row"><span>Win ${away}</span><strong>${c.data.prob_away}%</strong></div>
      ${c.data.elo_home ? `<div class="cmp-row" style="margin-top:6px;font-size:.75rem;color:var(--ink-3)">ELO ${home}: ${c.data.elo_home} · ${away}: ${c.data.elo_away}</div>` : ''}
    </div>`).join('');

  document.getElementById('compare-chart').src = `data:image/png;base64,${res.chart}`;
  document.getElementById('compare-chart-card').style.display = 'block';

  const msgs = {
    strong:    '✅ Strong agreement — both models point in the same direction.',
    moderate:  '🔶 Moderate agreement — models broadly agree but differ in confidence.',
    divergent: '⚠️ Models diverge — different data signals lead to opposite conclusions. Treat with caution.',
  };
  const banner = document.getElementById('agreement-banner');
  banner.className = `agreement-banner ${res.agreement}`;
  banner.textContent = msgs[res.agreement];

  document.getElementById('compare-results').style.display = 'block';
}

// ── GROUP STAGE ────────────────────────────────────────────
const grpSelections = ['','','',''];

function buildGroupInputs() {
  const grid = document.getElementById('group-teams-grid');
  grid.innerHTML = '';
  for (let i = 0; i < 4; i++) {
    const wrap = document.createElement('div');
    wrap.className = 'field-group';
    wrap.innerHTML = `<label>Team ${i+1}</label><div class="team-select-wrap"><input type="text" id="grp-team-${i}" class="team-input" placeholder="Search…" autocomplete="off"/></div>`;
    grid.appendChild(wrap);
    // AC setup after DOM is ready
    setTimeout(() => setupDynAC(`grp-team-${i}`, t => { grpSelections[i] = t; }), 0);
  }
}

document.getElementById('btn-group')?.addEventListener('click', async () => {
  // Collect values
  for (let i = 0; i < 4; i++) {
    const v = document.getElementById(`grp-team-${i}`)?.value.trim();
    if (!grpSelections[i] && allTeams.includes(v)) grpSelections[i] = v;
    if (!grpSelections[i]) return showToast(`Select team ${i+1}.`);
  }
  const unique = new Set(grpSelections.filter(Boolean));
  if (unique.size < 4) return showToast('All 4 teams must be different.');

  const btn = document.getElementById('btn-group');
  btn.disabled = true; btn.textContent = 'Simulating…';
  try {
    const res = await API.group({
      teams:   grpSelections.slice(),
      neutral: document.getElementById('grp-neutral').checked,
      model:   document.getElementById('grp-model').value,
      n_sim:   3000,
    });
    if (res.error) { showToast(res.error); return; }
    renderGroup(res);
  } catch { showToast('Error.'); }
  finally { btn.disabled = false; btn.textContent = 'Simulate group'; }
});

function renderGroup(res) {
  document.getElementById('group-body').innerHTML = res.results.map((r, i) => `
    <tr>
      <td><strong>${r.team}</strong></td>
      <td>
        <div style="display:flex;align-items:center;gap:8px">
          <div class="qualify-bar-wrap"><div class="qualify-bar" style="width:${r.qualify_pct}%"></div></div>
          <span class="rank-score">${r.qualify_pct}%</span>
        </div>
      </td>
      <td class="rank-elo">${r.win_group_pct}%</td>
      <td class="rank-num">${r.avg_pts}</td>
      <td class="rank-num">${r.avg_gf}</td>
      <td class="rank-num">${r.avg_ga}</td>
    </tr>`).join('');

  document.getElementById('group-chart').src = `data:image/png;base64,${res.chart}`;

  document.getElementById('matchups-list').innerHTML =
    '<h3 style="margin-bottom:12px;">Matchups</h3>' +
    res.matchups.map(m => `<div class="matchup-pill"><strong>${m[0]}</strong> vs <strong>${m[1]}</strong></div>`).join('');

  document.getElementById('group-results').style.display = 'block';
}

// ── BRACKET ────────────────────────────────────────────────
let bracketSize = 4;
const brkSelections = new Array(8).fill('');

document.querySelectorAll('.size-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.size-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    bracketSize = parseInt(btn.dataset.size);
    buildBracketInputs(bracketSize);
  });
});

function buildBracketInputs(n) {
  const grid = document.getElementById('bracket-teams-grid');
  grid.style.gridTemplateColumns = n === 4 ? 'repeat(4,1fr)' : 'repeat(4,1fr)';
  grid.innerHTML = '';
  for (let i = 0; i < n; i++) {
    brkSelections[i] = '';
    const seed = `Seed ${i+1}`;
    const wrap = document.createElement('div');
    wrap.className = 'field-group';
    wrap.innerHTML = `<label>${seed}</label><div class="team-select-wrap"><input type="text" id="brk-team-${i}" class="team-input" placeholder="Search…" autocomplete="off"/></div>`;
    grid.appendChild(wrap);
    setTimeout(() => setupDynAC(`brk-team-${i}`, t => { brkSelections[i] = t; }), 0);
  }
}

document.getElementById('btn-bracket')?.addEventListener('click', async () => {
  for (let i = 0; i < bracketSize; i++) {
    const v = document.getElementById(`brk-team-${i}`)?.value.trim();
    if (!brkSelections[i] && allTeams.includes(v)) brkSelections[i] = v;
    if (!brkSelections[i]) return showToast(`Select seed ${i+1}.`);
  }
  const unique = new Set(brkSelections.slice(0, bracketSize).filter(Boolean));
  if (unique.size < bracketSize) return showToast('All teams must be different.');

  const btn = document.getElementById('btn-bracket');
  btn.disabled = true; btn.textContent = 'Simulating…';
  try {
    const res = await API.bracket({
      teams:   brkSelections.slice(0, bracketSize),
      neutral: document.getElementById('brk-neutral').checked,
      model:   document.getElementById('brk-model').value,
      n_sim:   3000,
    });
    if (res.error) { showToast(res.error); return; }
    renderBracket(res, brkSelections.slice(0, bracketSize));
  } catch { showToast('Error.'); }
  finally { btn.disabled = false; btn.textContent = 'Simulate bracket'; }
});

function renderBracket(res, teams) {
  document.getElementById('bracket-chart').src = `data:image/png;base64,${res.chart}`;

  document.getElementById('bracket-body').innerHTML = res.results.map((r, i) => `
    <tr>
      <td class="rank-num">${i+1}</td>
      <td><strong>${r.team}</strong></td>
      <td class="rank-score">${r.champion_pct}%</td>
      <td class="rank-elo">${r.final_pct}%</td>
      <td class="rank-num">${r.sf_pct !== null ? r.sf_pct + '%' : '—'}</td>
    </tr>`).join('');

  // Sample bracket tree
  if (res.sample_bracket) {
    const roundNames = bracketSize === 8
      ? ['Quarter-finals', 'Semi-finals', 'Final']
      : ['Semi-finals', 'Final'];
    const tree = document.getElementById('bracket-tree');
    tree.innerHTML = '';
    tree.className = 'bracket-tree';
    res.sample_bracket.forEach((round, ri) => {
      const col = document.createElement('div');
      col.className = 'bracket-round';
      col.innerHTML = `<div class="bracket-round-title">${roundNames[ri] || 'Round ' + (ri+1)}</div>`;
      round.forEach(m => {
        col.innerHTML += `
          <div class="bracket-match">
            <div class="bracket-team ${m.winner===m.home?'winner':''}">${m.home} ${m.winner===m.home?'✓':''}</div>
            <div class="bracket-team ${m.winner===m.away?'winner':''}">${m.away} ${m.winner===m.away?'✓':''}</div>
          </div>`;
      });
      tree.appendChild(col);
    });
  }

  document.getElementById('bracket-results').style.display = 'block';
  document.getElementById('bracket-tree-wrap').style.display = 'block';
}

// ── HISTORY ────────────────────────────────────────────────
async function loadHistory() {
  try {
    const d = await API.history();
    renderHistory(d);
  } catch { /* silent */ }
}

function renderHistory(d) {
  const banner = document.getElementById('accuracy-banner');
  if (d.stats.resolved > 0) {
    banner.style.display = 'flex';
    banner.innerHTML = `
      <div class="acc-stat"><div class="acc-stat-val">${d.stats.accuracy}%</div><div class="acc-stat-label">Overall accuracy</div></div>
      <div class="acc-stat"><div class="acc-stat-val">${d.stats.correct}</div><div class="acc-stat-label">Correct</div></div>
      <div class="acc-stat"><div class="acc-stat-val">${d.stats.resolved}</div><div class="acc-stat-label">Resolved</div></div>
      <div class="acc-stat"><div class="acc-stat-val">${d.stats.total}</div><div class="acc-stat-label">Total saved</div></div>`;
  } else {
    banner.style.display = 'none';
  }

  const list = document.getElementById('history-list');
  if (!d.predictions.length) {
    list.innerHTML = '<p style="color:var(--ink-3);text-align:center;padding:40px;">No predictions saved yet.</p>';
    return;
  }

  list.innerHTML = d.predictions.map(p => {
    const outcomeLabel = p.outcome || 'pending';
    const dateStr      = p.match_date ? ` · ${p.match_date}` : '';
    const actualStr    = (p.actual_home != null)
      ? `<span style="color:var(--ink-2);font-family:'DM Mono',monospace;font-size:.8rem">Actual: ${p.actual_home}–${p.actual_away}</span>`
      : '';
    return `
      <div class="history-card ${outcomeLabel}">
        <div style="flex:1;min-width:0">
          <div class="hc-teams">${p.home} vs ${p.away}</div>
          <div style="display:flex;gap:8px;margin-top:4px;flex-wrap:wrap;align-items:center;">
            <span class="hc-model">${p.model}</span>
            <span class="hc-date">${p.created_at.slice(0,10)}${dateStr}</span>
            ${actualStr}
          </div>
        </div>
        <div class="hc-probs">
          <span>${p.home.split(' ')[0]}: ${p.prob_home?.toFixed(1)}%</span>
          <span>D: ${p.prob_draw?.toFixed(1)}%</span>
          <span>${p.away.split(' ')[0]}: ${p.prob_away?.toFixed(1)}%</span>
        </div>
        <div class="hc-score">${p.score_home}–${p.score_away}</div>
        <div class="hc-outcome ${outcomeLabel}">${outcomeLabel === 'pending' ? '⏳' : outcomeLabel === 'correct' ? '✅' : '❌'} ${outcomeLabel}</div>
        <div class="hc-actions">
          <button class="hc-btn danger" onclick="deletePred(${p.id})">Delete</button>
        </div>
      </div>`;
  }).join('');
}

document.getElementById('btn-refresh-history')?.addEventListener('click', loadHistory);

async function deletePred(id) {
  await API.historyDel({ id });
  loadHistory();
}

// ── TODAY'S MATCHES ────────────────────────────────────────
let fixHome = '', fixAway = '';

function initFixtureTab() {
  setupDynAC('fix-home', t => { fixHome = t; });
  setupDynAC('fix-away', t => { fixAway = t; });
  // Set default date to today
  const today = new Date().toISOString().split('T')[0];
  const dateInput = document.getElementById('fix-date');
  if (dateInput) dateInput.value = today;
}

document.getElementById('btn-add-fixture')?.addEventListener('click', async () => {
  const fh = document.getElementById('fix-home').value.trim();
  const fa = document.getElementById('fix-away').value.trim();
  if (!fixHome && allTeams.includes(fh)) fixHome = fh;
  if (!fixAway && allTeams.includes(fa)) fixAway = fa;
  if (!fixHome) return showToast('Select home team.');
  if (!fixAway) return showToast('Select away team.');
  if (fixHome === fixAway) return showToast('Teams must be different.');

  const matchDate = document.getElementById('fix-date').value;
  if (!matchDate) return showToast('Select a match date.');

  const btn = document.getElementById('btn-add-fixture');
  btn.disabled = true; btn.textContent = 'Adding…';
  try {
    const r = await fetch('/api/fixtures', {
      method: 'POST', headers: CT,
      body: JSON.stringify({
        home: fixHome, away: fixAway,
        match_date: matchDate,
        tournament: document.getElementById('fix-tournament').value.trim(),
        neutral: document.getElementById('fix-neutral').checked,
      })
    }).then(r => r.json());
    if (r.error) { showToast(r.error); return; }
    showToast('Fixture added! Predictions running in background…');
    // Reset
    document.getElementById('fix-home').value = '';
    document.getElementById('fix-away').value = '';
    document.getElementById('fix-tournament').value = '';
    fixHome = ''; fixAway = '';
    setTimeout(loadFixtures, 2000); // give predictions time to run
  } catch { showToast('Error adding fixture.'); }
  finally { btn.disabled = false; btn.textContent = 'Add & predict'; }
});

document.getElementById('btn-refresh-today')?.addEventListener('click', loadFixtures);

async function loadFixtures() {
  const list = document.getElementById('today-fixtures-list');
  list.innerHTML = '<div class="fixture-loading"><span class="spinner">◌</span> Loading fixtures…</div>';
  try {
    const d = await fetch('/api/fixtures?days=14').then(r => r.json());
    if (!d.fixtures.length) {
      list.innerHTML = `<div class="empty-state" style="padding:48px 20px;">
        <div style="font-size:2rem;margin-bottom:12px;">📅</div>
        <p>No upcoming fixtures added yet.<br/>Use the form above to add matches.</p>
      </div>`;
      return;
    }
    list.innerHTML = `<div class="fixtures-grid">${d.fixtures.map(renderFixtureCard).join('')}</div>`;
  } catch { list.innerHTML = '<p style="color:var(--ink-3);padding:32px;text-align:center;">Error loading fixtures.</p>'; }
}

function renderFixtureCard(f) {
  const pending   = f.predicted_at === null;
  const hasResult = f.actual_home !== null;

  const miniBar = (label, pct, color) => `
    <div class="fixture-mini-row">
      <span class="fixture-mini-label">${label}</span>
      <div class="fixture-mini-track"><div class="fixture-mini-fill" style="width:${pct}%;background:${color}"></div></div>
      <span class="fixture-mini-pct" style="color:${color}">${pct}%</span>
    </div>`;

  const modelBlock = (title, ph, pd, pa, sh, sa, eh, ea, accent) => `
    <div class="fixture-model-block">
      <div class="fixture-model-label">${title}</div>
      <div class="fixture-mini-bars">
        ${miniBar(f.home.split(' ')[0], ph, accent)}
        ${miniBar('Draw', pd, '#4a6080')}
        ${miniBar(f.away.split(' ')[0], pa, '#0a6eff')}
      </div>
      <div class="fixture-score">${sh} – ${sa} <span style="font-size:.7rem;color:var(--ink-3)">(${eh}–${ea} xG)</span></div>
    </div>`;

  const predictionsHTML = pending
    ? `<div class="fixture-loading" style="padding:16px;"><span class="spinner">◌</span> Calculating predictions…</div>`
    : `<div class="fixture-models">
        ${modelBlock('Historical', f.hist_prob_home, f.hist_prob_draw, f.hist_prob_away, f.hist_score_home, f.hist_score_away, f.hist_exp_home, f.hist_exp_away, '#00d2c1')}
        ${modelBlock('Advanced',   f.adv_prob_home,  f.adv_prob_draw,  f.adv_prob_away,  f.adv_score_home,  f.adv_score_away,  f.adv_exp_home,  f.adv_exp_away,  '#00c0f0')}
      </div>`;

  const footerHTML = hasResult
    ? `<span class="fixture-result">Result: ${f.actual_home} – ${f.actual_away}</span>`
    : `<span style="color:var(--ink-3);font-size:.75rem;">No result yet</span>
       <button class="hc-btn" onclick="enterFixtureResult(${f.id}, '${f.home}', '${f.away}')">Enter result</button>`;

  return `
    <div class="fixture-card" id="fixture-${f.id}">
      <div class="fixture-card-header">
        <span class="fixture-tournament">${f.tournament || 'International'}</span>
        <span class="fixture-date">${f.match_date}</span>
      </div>
      <div class="fixture-body">
        <div class="fixture-teams">
          <span>${f.home}</span>
          <span class="fixture-vs">VS</span>
          <span>${f.away}</span>
        </div>
        ${predictionsHTML}
      </div>
      <div class="fixture-footer">
        ${footerHTML}
        <div class="fixture-actions">
          <button class="hc-btn" onclick="useFixtureForPrediction('${f.home}','${f.away}')">Predict →</button>
          <button class="hc-btn danger" onclick="deleteFixture(${f.id})">✕</button>
        </div>
      </div>
    </div>`;
}

async function deleteFixture(id) {
  await fetch(`/api/fixtures/${id}`, { method: 'DELETE' });
  loadFixtures();
}

async function enterFixtureResult(id, home, away) {
  const score = prompt(`Enter result for ${home} vs ${away} (format: 2-1):`);
  if (!score) return;
  const parts = score.split('-').map(s => parseInt(s.trim()));
  if (parts.length !== 2 || isNaN(parts[0]) || isNaN(parts[1])) {
    showToast('Invalid format. Use: 2-1'); return;
  }
  await fetch(`/api/fixtures/${id}/result`, {
    method: 'POST', headers: CT,
    body: JSON.stringify({ actual_home: parts[0], actual_away: parts[1] })
  });
  loadFixtures();
}

function useFixtureForPrediction(home, away) {
  // Switch to Prediction tab and pre-fill teams
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelector('[data-tab="predict"]').classList.add('active');
  document.getElementById('tab-predict').classList.add('active');
  document.getElementById('input-home').value = home;
  document.getElementById('input-away').value = away;
  selectedHome = home; selectedAway = away;
  updateAdvLabels();
}

// ── RANKINGS ───────────────────────────────────────────────
document.getElementById('btn-load-rankings')?.addEventListener('click', async () => {
  const btn = document.getElementById('btn-load-rankings');
  btn.textContent = 'Loading…'; btn.disabled = true;
  try {
    const d = await API.rankings();
    if (d.error) { showToast(d.error); return; }
    document.getElementById('chart-rankings').src = `data:image/png;base64,${d.chart}`;
    document.getElementById('rankings-container').style.display = 'block';
    const maxOv = Math.max(...d.top20.map(r => Math.abs(r.overall)));
    document.getElementById('top20-body').innerHTML = d.top20.map(r => `
      <tr>
        <td class="rank-num">${r.rank}</td><td>${r.team}</td>
        <td><div style="display:flex;align-items:center;gap:8px">
          <div class="rank-bar-wrap"><div class="rank-bar" style="width:${(r.overall/maxOv*100).toFixed(1)}%"></div></div>
          <span class="rank-score">${r.overall.toFixed(3)}</span>
        </div></td>
        <td class="rank-elo">${r.elo}</td>
      </tr>`).join('');
    document.getElementById('top20-wrap').style.display = 'block';
  } catch { showToast('Error loading rankings.'); }
  finally { btn.textContent = 'Refresh'; btn.disabled = false; }
});

// ── DIAGNOSTICS ────────────────────────────────────────────
document.getElementById('btn-load-diag')?.addEventListener('click', async () => {
  const btn = document.getElementById('btn-load-diag');
  btn.textContent = 'Loading…'; btn.disabled = true;
  try {
    const d = await API.diagnostics();
    if (d.error) { showToast(d.error); return; }
    document.getElementById('chart-diag').src = `data:image/png;base64,${d.chart}`;
    document.getElementById('diag-container').style.display = 'block';
    document.getElementById('mcmc-explainer').style.display = 'block';
  } catch { showToast('Error.'); }
  finally { btn.textContent = 'Refresh'; btn.disabled = false; }
});

// ── USER PROFILE ───────────────────────────────────────────
let currentUser = JSON.parse(localStorage.getItem('mc-user') || 'null');

function updateUserUI() {
  const loggedIn  = document.getElementById('user-logged-in');
  const loggedOut = document.getElementById('user-logged-out');
  const label     = document.getElementById('user-panel-label');
  if (!loggedIn || !loggedOut) return;

  if (currentUser) {
    loggedIn.style.display  = 'flex';
    loggedIn.style.flexDirection = 'column';
    loggedIn.style.gap = '10px';
    loggedOut.style.display = 'none';
    label.textContent = `👤 ${currentUser.name || currentUser.email}`;
    document.getElementById('user-greeting').textContent = `Hi, ${currentUser.name || 'there'} 👋`;
    loadUserStats();
  } else {
    loggedIn.style.display  = 'none';
    loggedOut.style.display = 'block';
    label.textContent = '👤 Sign in to track accuracy';
  }
}

async function loadUserStats() {
  if (!currentUser) return;
  try {
    const d = await fetch(`/api/user/predictions?email=${encodeURIComponent(currentUser.email)}`).then(r => r.json());
    if (d.stats) {
      const acc = d.stats.accuracy ?? '—';
      document.getElementById('user-stats').innerHTML = `
        <div class="user-stat-card"><div class="user-stat-val">${acc}%</div><div class="user-stat-label">Accuracy</div></div>
        <div class="user-stat-card"><div class="user-stat-val">${d.stats.correct}/${d.stats.total}</div><div class="user-stat-label">Correct</div></div>
        <div class="user-stat-card"><div class="user-stat-val">${d.stats.streak}</div><div class="user-stat-label">Streak 🔥</div></div>
        <div class="user-stat-card"><div class="user-stat-val">${d.stats.best_streak}</div><div class="user-stat-label">Best streak</div></div>`;
    } else {
      document.getElementById('user-stats').innerHTML = '<p style="font-size:.8rem;color:var(--ink-3)">No resolved predictions yet.</p>';
    }
  } catch {}
}

// Toggle user panel
document.getElementById('user-panel-toggle')?.addEventListener('click', () => {
  const body    = document.getElementById('user-panel-body');
  const chevron = document.getElementById('user-chevron');
  const open    = body.style.display !== 'none';
  body.style.display = open ? 'none' : 'flex';
  chevron.classList.toggle('open', !open);
});

// Register
document.getElementById('btn-register')?.addEventListener('click', async () => {
  const email = document.getElementById('reg-email').value.trim().toLowerCase();
  const name  = document.getElementById('reg-name').value.trim();
  if (!email || !email.includes('@')) return showToast('Enter a valid email.');
  try {
    const r = await API.historyDel; // reuse CT
    const res = await fetch('/api/user/register', {
      method: 'POST', headers: CT,
      body: JSON.stringify({ email, name })
    }).then(r => r.json());
    if (res.error) { showToast(res.error); return; }
    currentUser = { email, name };
    localStorage.setItem('mc-user', JSON.stringify(currentUser));
    updateUserUI();
    showToast(`Welcome, ${name || email}! Your profile is saved.`);
  } catch { showToast('Error registering.'); }
});

// Logout
document.getElementById('btn-logout')?.addEventListener('click', () => {
  currentUser = null;
  localStorage.removeItem('mc-user');
  updateUserUI();
  showToast('Logged out.');
});

updateUserUI();

// ── LEADERBOARD ────────────────────────────────────────────
async function loadLeaderboard() {
  try {
    const d = await API.leaderboard();
    const medals = ['🥇','🥈','🥉'];
    document.getElementById('lb-body').innerHTML = d.leaderboard.length
      ? d.leaderboard.map((r, i) => `
          <tr>
            <td class="rank-num">${medals[i] || i+1}</td>
            <td><strong>${r.name}</strong></td>
            <td class="lb-accuracy">${r.accuracy}%</td>
            <td class="rank-score">${r.correct}</td>
            <td class="rank-num">${r.total}</td>
            <td class="lb-streak">${r.best_streak} 🔥</td>
            <td class="rank-num">${r.streak}</td>
          </tr>`).join('')
      : '<tr><td colspan="7" style="text-align:center;color:var(--ink-3);padding:32px;">No data yet — be the first!</td></tr>';
  } catch { showToast('Error loading leaderboard.'); }
}

document.getElementById('btn-refresh-lb')?.addEventListener('click', loadLeaderboard);

document.getElementById('btn-lb-lookup')?.addEventListener('click', async () => {
  const email = document.getElementById('lb-email-input').value.trim().toLowerCase();
  if (!email) return showToast('Enter your email.');
  try {
    const d = await fetch(`/api/user/predictions?email=${encodeURIComponent(email)}`).then(r => r.json());
    const wrap = document.getElementById('lb-my-stats');
    if (d.stats) {
      wrap.style.display = 'block';
      wrap.innerHTML = `
        <div class="lb-my-card">
          <div class="user-stat-card"><div class="user-stat-val">${d.stats.accuracy ?? '—'}%</div><div class="user-stat-label">Accuracy</div></div>
          <div class="user-stat-card"><div class="user-stat-val">${d.stats.correct}/${d.stats.total}</div><div class="user-stat-label">Correct</div></div>
          <div class="user-stat-card"><div class="user-stat-val">${d.stats.streak} 🔥</div><div class="user-stat-label">Current streak</div></div>
          <div class="user-stat-card"><div class="user-stat-val">${d.stats.best_streak}</div><div class="user-stat-label">Best streak</div></div>
        </div>`;
    } else {
      wrap.style.display = 'block';
      wrap.innerHTML = '<p style="color:var(--ink-3);font-size:.88rem;">No predictions found for this email.</p>';
    }
  } catch { showToast('Error looking up stats.'); }
});

// ── NAVIGATION ─────────────────────────────────────────────
document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'history')     loadHistory();
    if (btn.dataset.tab === 'leaderboard') loadLeaderboard();
    if (btn.dataset.tab === 'today')       loadFixtures();
  });
});

// ── UTILITIES ──────────────────────────────────────────────
function chartCard(title, b64, full) {
  return `<div class="chart-card${full?' full-width':''}"><h3>${title}</h3><img class="chart-img" src="data:image/png;base64,${b64}" alt="${title}"/></div>`;
}

function setBtnLoading(btnId, textId, spinnerId, text, loading) {
  const btn = document.getElementById(btnId);
  if (btn) btn.disabled = loading;
  const t = document.getElementById(textId);
  if (t) t.textContent = text;
  const s = document.getElementById(spinnerId);
  if (s) s.style.display = loading ? 'inline-block' : 'none';
}

function showToast(msg) {
  let t = document.querySelector('.toast');
  if (!t) { t = document.createElement('div'); t.className = 'toast'; document.body.appendChild(t); }
  t.textContent = msg; t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3500);
}

// ── INIT ───────────────────────────────────────────────────
pollStatus();
