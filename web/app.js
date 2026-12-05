/* CLIP AUTO Studio — vanilla JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const main = $("#main");
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
  if (!r.ok) { const t = await r.text(); throw new Error(t.slice(0, 200)); }
  return r.json();
};
const toast = (msg, err) => {
  const t = document.createElement("div"); t.className = "toast" + (err ? " err" : ""); t.textContent = msg;
  $("#toasts").append(t); setTimeout(() => t.remove(), 3800);
};
const fmt = s => { s = Math.max(0, Math.round(s)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60; return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(x).padStart(2, "0"); };
const media = (p, bust) => p ? `/media?path=${encodeURIComponent(p)}${bust ? "&t=" + bust : ""}` : "";
const poster = (p, bust) => p ? media(p.replace(/\.[a-zA-Z0-9]+$/, ".jpg"), bust) : "";
const platformOf = l => /twitch\.tv/.test(l) ? "Twitch" : /youtu/.test(l) ? "YouTube" : /kick\.com/.test(l) ? "Kick" : /^[a-z]:\\|^\//i.test(l) ? "Local file" : "Link";
/* Line icons (24px grid, drawn with the text colour). */
const ICP = {
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  x: '<path d="M6 6l12 12M18 6L6 18"/>',
  download: '<path d="M12 4v11M7 10.5l5 5 5-5"/><path d="M5 19.5h14"/>',
  chevron: '<path d="M6 9l6 6 6-6"/>',
  edit: '<path d="M4 20h4L19 9a2.1 2.1 0 00-3-3L5 17v3z"/><path d="M14.5 7.5l3 3"/>',
  trash: '<path d="M4 7h16M10 11v6M14 11v6"/><path d="M6 7l1 12.5A1.5 1.5 0 008.5 21h7a1.5 1.5 0 001.5-1.5L18 7M9 7V4.5A1.5 1.5 0 0110.5 3h3A1.5 1.5 0 0115 4.5V7"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  send: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 15v4a1 1 0 001 1h14a1 1 0 001-1v-4"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 00-1-1H5a1 1 0 00-1 1v10a1 1 0 001 1h3"/>',
  pause: '<path d="M9 5v14M15 5v14"/>',
  play: '<path d="M8 5.5v13l10.5-6.5z"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17.5v.01"/>',
  star: '<path d="M12 3.5l2.6 5.3 5.9.9-4.3 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8L3.5 9.7l5.9-.9z"/>',
  link: '<path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1"/>',
};
const ic = (name, size = 16) => `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true">${ICP[name] || ""}</svg>`;
const SIG = { chat_rate: ["Chat speed", "#F2A93B"], chat_keywords: ["Chat words", "#ff4f8b"], streamer_loudness: ["Loudness", "#5aa8ff"], speech_energy: ["Speech", "#4CC38A"], youtube_heatmap: ["Replays", "#b78cff"] };
const STAGES = [["download", "Download"], ["transcribe", "Transcribe"], ["detect", "Find moments"], ["selection", "Review"], ["render", "Render"]];

let savedDraft = {};
try { savedDraft = JSON.parse(localStorage.getItem("clip_draft") || "{}"); } catch(e){}
const S = { jobs: [], sys: null, campaigns: [], accounts: [], bounties: [], scheduleQueue: [], route: "new", arg: null, focus: 0, clipFilter: "all", draft: savedDraft, liveSens: localStorage.getItem("clip_live_sens") || "2.2", liveQual: localStorage.getItem("clip_live_qual") || "data_saver" };
/* Live clipper sensitivity. The engine's own default is 2.2, so that is "Normal". */
const LIVE_SENS = [["1.6", "Loose (1.6)"], ["2.2", "Normal (2.2)"], ["2.5", "Picky (2.5)"]];
function nearestSens(v) {
  const x = parseFloat(v);
  if (!isFinite(x)) return "2.2";
  return LIVE_SENS.reduce((best, [k]) => Math.abs(parseFloat(k) - x) < Math.abs(parseFloat(best) - x) ? k : best, "2.2");
}

window.S = S;

/* ---------------- polling ---------------- */
let _lastSocialRefresh = 0;
async function refresh() {
  try {
    const now = Date.now();
    const needSocial = S.route === "schedule" || (now - _lastSocialRefresh > 15000);
    const promises = [
      api("/api/jobs").catch(() => []),
      needSocial ? api("/api/social/queue").catch(() => S.scheduleQueue || []) : Promise.resolve(S.scheduleQueue || []),
      needSocial ? api("/api/social/accounts").catch(() => S.accounts || []) : Promise.resolve(S.accounts || []),
      api("/api/live").catch(() => null)
    ];
    if (needSocial) _lastSocialRefresh = now;
    const [jobs, qPosts, accs, live] = await Promise.all(promises);
    S.jobs = jobs || [];
    S.scheduleQueue = qPosts || [];
    S.accounts = accs || [];
    S.live = live;
    const runningJobs = S.jobs.filter(j => ["RUNNING", "QUEUED"].includes(j.status)).length;
    const runningLive = ((live && live.sessions) || []).filter(s => s.running).length;
    const bQueue = $("#b-queue");
    if (bQueue) bQueue.textContent = (runningJobs + runningLive) || "";

    const vClipsCount = S.jobs.reduce((n, j) => n + (j.clips || []).length, 0);
    const lClipsCount = ((live && live.clips) || []).length;
    const bClips = $("#b-clips");
    if (bClips) bClips.textContent = (vClipsCount + lClipsCount) || "";

    const bSched = $("#b-schedule"); if (bSched) bSched.textContent = (qPosts || []).length || "";
    const bBounties = $("#b-bounties"); if (bBounties && S.bounties) bBounties.textContent = S.bounties.filter(b => b.status === "HOT").length ? "HOT" : "";
    if (S.route === "queue") updateQueueLive();
    if (S.route === "clips") updateClipsLive();
    if (S.route === "schedule" && !document.activeElement.matches("input,textarea,select")) renderSchedule(false);
    if (S.route === "bounties" && !document.activeElement.matches("input,textarea,select") && !BOUNTIES.adding) renderBounties(false);
  } catch (e) { /* server restarting */ }
}
async function refreshSys() {
  try {
    const s = S.sys = await api("/api/system");
    $("#sys-gpu").textContent = s.gpu.ok ? s.gpu.name.replace(/NVIDIA GeForce |Laptop GPU/g, "").trim() : "not found";
    $("#sys-vram").style.width = s.gpu.ok ? (100 * s.gpu.mem_used / s.gpu.mem_total) + "%" : "0";
    const cas = s.cascade || {};
    const prov = String(cas.active_provider || s.llm.model || "ready").toLowerCase();
    let badgeHtml = "";
    if (!s.llm.enabled) {
      badgeHtml = '<span class="muted">off</span>';
    } else if (prov.includes("nvidia") || prov.includes("nemotron")) {
      badgeHtml = '<span style="color:#76b900;font-weight:600" title="Active AI Engine: NVIDIA NIM (Nemotron 3.5)">NVIDIA NIM</span>';
    } else if (prov.includes("groq")) {
      badgeHtml = '<span style="color:#f55036;font-weight:600" title="Active AI Engine: Groq Cloud (Qwen 27B)">Groq 27B</span>';
    } else if (prov.includes("gemini")) {
      badgeHtml = '<span style="color:#4285f4;font-weight:600" title="Active AI Engine: Google Gemini (Flash)">Gemini Flash</span>';
    } else {
      badgeHtml = `<span style="color:var(--ok);font-weight:600" title="Active AI Engine: ${esc(prov)}">${esc(s.llm.model || "Local GPU")}</span>`;
    }
    $("#sys-llm").innerHTML = badgeHtml;
    $("#sys-whisper").textContent = s.whisper_model;
  } catch (e) {}
}

/* ---------------- router ---------------- */
function route() {
  const [r, arg] = (location.hash.slice(1) || "new").split("/");
  S.route = r; S.arg = arg || null; S.focus = 0; S.focusShown = false;
  $$("#nav a").forEach(a => a.classList.toggle("on", a.dataset.page === r));
  ({
    new: renderNew,
    queue: renderQueue,
    review: () => { location.hash = "#clips"; },
    clips: renderClips,
    schedule: () => renderSchedule(true),
    bounties: () => renderBounties(true),
    live: () => { S.queueFilter = "live"; location.hash = "#queue"; },
    campaigns: renderCampaigns,
    settings: renderSettings
  }[r] || renderNew)();
}
window.addEventListener("hashchange", route);

/* ---------------- HELPERS & DETECTION ---------------- */
function isLiveUrl(u) {
  if (!u) return false;
  const l = u.toLowerCase().trim();
  if (l.includes("/live/") || l.includes("youtube.com/live")) return true;
  if (l.includes("twitch.tv/") && !l.includes("/videos/") && !l.includes("/clip/") && !l.includes("/v/")) return true;
  if (l.includes("kick.com/") && !l.includes("/video/") && !l.includes("/clips/")) return true;
  return false;
}

function detectSourceType(url, mode = "auto") {
  if (mode === "live") return "live";
  if (mode === "video") return "video";
  return isLiveUrl(url) ? "live" : "video";
}

// restored: the queue list uses these (they were deleted by mistake, which blanked the Queue page)
function statusChip(j) {
  const m = { RUNNING: "ac", QUEUED: "", PAUSED: "warn", AWAITING_SELECTION: "hot", COMPLETED: "ok", FAILED: "bad", CANCELLED: "bad", INTERRUPTED: "warn" };
  const label = j.status === "AWAITING_SELECTION" ? "Needs review" : j.status.toLowerCase();
  return `<span class="chip ${m[j.status] || ""}">${label}</span>`;
}
function progressLine(j) {
  const now = Date.now() / 1000;
  const inStep = j.stage_started ? now - j.stage_started : 0;
  const quiet = j.heartbeat ? now - j.heartbeat : 0;
  const parts = [`<b style="color:var(--ac)">${esc(j.stage_details || j.status_message || "Working")}</b>`];
  if (inStep > 0) parts.push(`${fmt(inStep)} in this step`);
  if (j.eta_seconds) parts.push(`about ${fmt(j.eta_seconds)} left in this step`);
  else if (inStep > 0) parts.push(`working out time left…`);
  if (quiet > 90) parts.push(`<span style="color:var(--warn)">no update for ${fmt(quiet)}</span>`);
  return `<span data-live="${j.id}">${parts.join(" · ")}</span>`;
}
function getLiveStatusChip(status, running) {
  if (status === 'completed') return '<span class="chip ok">STREAM FINISHED (100%)</span>';
  if (!running && status !== 'draining') return '<span class="chip">stopped</span>';
  switch (status) {
    case 'draining': return '<span class="chip warn">FINISHING BUFFER</span>';
    case 'paused': return '<span class="chip warn">⏸ PAUSED</span>';
    case 'waiting_network': return '<span class="chip bad">NO INTERNET</span>';
    case 'judging': {
      const prov = (S.sys?.cascade?.active_provider || "").toLowerCase();
      const lbl = prov.includes("nvidia") ? "NVIDIA NIM" : prov.includes("groq") ? "Groq 27B" : prov.includes("gemini") ? "Gemini Flash" : "Cloud AI";
      return `<span class="chip hot">AI JUDGE (${lbl})</span>`;
    }
    case 'transcribing': return '<span class="chip warn">TRANSCRIBING</span>';
    case 'rendering': return '<span class="chip ac">RENDERING 9:16</span>';
    case 'cutting': return '<span class="chip warn">EXTRACTING</span>';
    case 'analyzing': return '<span class="chip blue">ANALYZING HYPE</span>';
    case 'buffering': return '<span class="chip warn">BUFFERING</span>';
    case 'catching_up': return '<span class="chip blue">⏩ CATCHING UP</span>';
    default: return '<span class="chip ok">LIVE LISTENING</span>';
  }
}

function getBadgeName(type) {
  switch (type) {
    case 'completed': return 'COMPLETE';
    case 'draining': return 'DRAINING';
    case 'paused': return '⏸️ PAUSED';
    case 'network_warn': return 'NETWORK';
    case 'spike': return 'SPIKE';
    case 'transcribing': return 'WHISPER';
    case 'judge_reject': return 'REJECTED';
    case 'judge_approve': return 'APPROVED';
    case 'rendered': return 'EXPORTED';
    default: return 'ℹ️ INFO';
  }
}

function fmtDuration(sec) {
  if (!sec || isNaN(sec) || sec < 0) return "0s";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function capText(p, tab) {
  if (!p) return "";
  if (tab === "youtube") return [p.youtube_title, p.youtube_description].filter(Boolean).join("\n\n");
  return { tiktok: p.tiktok_caption, reels: p.reels_caption, x: p.x_tweet }[tab] || "";
}

/* ---------------- NEW RUN ---------------- */
async function renderNew() {
  S.campaigns = await api("/api/campaigns").catch(() => []);
  const sys = S.sys || { presets: ["classic_yellow"] };
  const d = S.draft;
  d.srctype = d.srctype || "auto";
  d.count = d.count || "Auto";

  main.innerHTML = `
  <div class="composer-page">
    <h1>What should we clip?</h1>
    <div class="composer">
      <textarea id="links" rows="2" placeholder="Paste a YouTube, Twitch or Kick link (one per line for several)">${esc(d.links || "")}</textarea>
      <div class="composer-bar">
        <div class="seg acc" id="srctype">
          <button data-v="auto" class="${d.srctype === 'auto' ? 'on' : ''}">Auto</button>
          <button data-v="video" class="${d.srctype === 'video' ? 'on' : ''}">Video</button>
          <button data-v="live" class="${d.srctype === 'live' ? 'on' : ''}">Live</button>
        </div>
        <div class="links-meta" id="linkmeta"></div>
        <span class="sp"></span>
        <div id="type-detection-badge"></div>
        <button class="btn pri" id="go">Start clipping</button>
      </div>
    </div>
    <div class="composer-hint" id="gohint"></div>

    <details class="options" ${d.optsOpen ? "open" : ""} id="opts">
      <summary>Options</summary>
      <div class="formgrid">
        <div class="col">
          <span class="lbl">Campaign</span>
          <select id="camp">
            <option value="">No campaign</option>
            ${S.campaigns.map(c => `<option value="${esc(c.id)}" ${d.camp === c.id ? "selected" : ""}>${esc(c.name || c.id)}${c.streamer ? " (" + esc(c.streamer) + ")" : ""}</option>`).join("")}
          </select>
        </div>
        <div class="col">
          <span class="lbl">Caption style</span>
          <select id="preset">
            <option value="">Campaign default</option>
            ${sys.presets.map(p => `<option ${d.preset === p ? "selected" : ""}>${esc(p)}</option>`).join("")}
          </select>
        </div>
        <div class="col" style="grid-column:1/-1;display:none" id="rules-wrap">
          <span class="lbl">Campaign rules</span>
          <div id="rules" class="rules">Pick a campaign to see its rules here.</div>
        </div>
        <div class="col">
          <span class="lbl">How many clips</span>
          <div class="row" style="gap:8px;align-items:center">
            <div class="seg acc" id="count">
              ${["Auto", "3", "5", "8"].map(v => `<button data-v="${v}" class="${d.count === v ? "on" : ""}">${v}</button>`).join("")}
              <button data-v="custom" class="${(!["Auto", "3", "5", "8"].includes(d.count)) ? "on" : ""}">Custom</button>
            </div>
            <div class="count-input-wrap" id="custom-count-wrap" style="${d.count === 'Auto' ? 'display:none' : ''}">
              <span class="muted small">Up to</span>
              <input type="number" id="count-num" min="1" max="100" placeholder="5" value="${d.count === 'Auto' ? '5' : esc(d.count)}">
            </div>
          </div>
          <span class="muted small">Auto keeps every good moment it finds. A number is a ceiling, never a target: it won't pad with weak clips.</span>
        </div>
        <div class="col">
          <span class="lbl">Sensitivity</span>
          <div class="seg acc" id="sens">
            ${[["2.5", "Picky"], ["2.0", "Normal"], ["1.5", "Loose"]].map(([v, l]) => `<button data-v="${v}" class="${(d.sens || "2.0") === v ? "on" : ""}">${l}</button>`).join("")}
          </div>
          <span class="muted small">Picky suits loud streamers like Speed.</span>
        </div>
        <div class="col" style="grid-column:1/-1">
          <span class="lbl">Layout</span>
          <div class="seg acc" id="ltype">
            ${[["auto", "Auto"], ["split", "Cam + game"], ["gameplay", "Full frame"], ["irl", "Follow person"], ["face", "Cam only"]].map(([v, l]) => `<button data-v="${v}" class="${(d.ltype || "auto") === v ? "on" : ""}">${l}</button>`).join("")}
          </div>
          <span class="muted small">Auto picks per clip: a facecam gets cam + game, two cams side by side, no cam gets the full frame.</span>
        </div>
        <div class="col">
          <span class="lbl">Video quality</span>
          <select id="quality">
            <option value="1080p" ${(d.quality || "1080p") === "1080p" ? "selected" : ""}>1080p (best)</option>
            <option value="720p" ${d.quality === "720p" ? "selected" : ""}>720p (less data, faster)</option>
            <option value="480p" ${d.quality === "480p" ? "selected" : ""}>480p (least data)</option>
          </select>
        </div>
        <div class="col">
          <span class="lbl">If the GPU is busy</span>
          <label class="row small"><span class="switch"><input type="checkbox" id="cpu" ${d.cpu ? "checked" : ""}><span></span></span>Use the CPU only</label>
        </div>
      </div>
    </details>
  </div>`;
  const optsEl = $("#opts");
  if (optsEl) optsEl.ontoggle = () => { d.optsOpen = optsEl.open; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch (e) { /* ignore */ } };

  const links = $("#links"), meta = $("#linkmeta"), badge = $("#type-detection-badge");
  const upd = () => {
    const ls = links.value.split("\n").map(s => s.trim()).filter(Boolean);
    const firstUrl = ls[0] || "";
    meta.innerHTML = ls.map(l => `<span class="chip ${platformOf(l) === "Link" ? "warn" : ""}">${platformOf(l)}</span>`).join("");
    const detectedType = detectSourceType(firstUrl, d.srctype);
    if (!firstUrl) {
      badge.innerHTML = '';
      $("#go").textContent = "Start clipping";
    } else if (detectedType === "live") {
      badge.innerHTML = '<span class="muted small">Live stream</span>';
      $("#go").textContent = "Start live watching";
    } else {
      badge.innerHTML = '<span class="muted small">Video</span>';
      $("#go").textContent = ls.length > 1 ? `Start ${ls.length} runs` : "Start clipping";
    }
    d.links = links.value;
    try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
  };
  links.oninput = upd;

  $$("#srctype button").forEach(b => b.onclick = () => {
    $$("#srctype button").forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    d.srctype = b.dataset.v;
    upd();
  });
  upd();

  const countWrap = $("#custom-count-wrap");
  const countNum = $("#count-num");
  $$("#count button").forEach(b => b.onclick = () => {
    $$("#count button").forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    const v = b.dataset.v;
    if (v === "Auto") {
      d.count = "Auto";
      countWrap.style.display = "none";
    } else if (v === "custom") {
      d.count = countNum.value || "5";
      countWrap.style.display = "";
      countNum.focus();
    } else {
      d.count = v;
      countNum.value = v;
      countWrap.style.display = "";
    }
    try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
  });

  countNum.oninput = () => {
    $$("#count button").forEach(x => x.classList.remove("on"));
    const custBtn = $("#count button[data-v='custom']");
    if (custBtn) custBtn.classList.add("on");
    countWrap.style.display = "";
    const val = parseInt(countNum.value, 10);
    d.count = isNaN(val) || val <= 0 ? "5" : String(val);
    try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
  };

  const showRules = () => {
    const c = S.campaigns.find(x => x.id === $("#camp").value); d.camp = $("#camp").value;
    try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
    const acc = c && c.assigned_account_id ? S.accounts.find(a => a.id === c.assigned_account_id) : null;
    const rw = $("#rules-wrap"); if (rw) rw.style.display = c ? "" : "none";
    $("#rules").innerHTML = c ? `<b style="color:var(--tx)">${esc(c.name)}</b>${c.streamer ? " · " + esc(c.streamer) : ""}\n${acc ? "Assigned Account: " + esc(acc.name) + "\n" : ""}Length: ${c.min_clip_length || 15}–${c.max_clip_length || 180}s\nPlatforms: ${esc((c.allowed_upload_platforms || []).join(", ") || "any")}\nHashtags: ${esc((c.required_hashtags || []).join(" ") || "none")}\n${c.required_disclosure ? "Disclosure: " + esc(c.required_disclosure) + "\n" : ""}${c.rules_note ? "\n" + esc(c.rules_note) : ""}` : "Pick a campaign to see its rules here.";
  };
  $("#camp").onchange = showRules; showRules();

  $$("#sens button, #ltype button").forEach(b => b.onclick = () => {
    $$("button", b.parentNode).forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    d[{ sens: "sens", ltype: "ltype" }[b.parentNode.id]] = b.dataset.v;
    try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
  });

  $("#preset").onchange = e => { d.preset = e.target.value; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(err){} };
  $("#quality").onchange = e => { d.quality = e.target.value; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(err){} };
  $("#cpu").onchange = e => { d.cpu = e.target.checked; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(err){} };

  $("#go").onclick = async () => {
    const ls = links.value.split("\n").map(s => s.trim()).filter(Boolean);
    if (!ls.length) return toast("Paste at least one link", true);
    const firstUrl = ls[0];
    const isLive = detectSourceType(firstUrl, d.srctype) === "live";

    if (isLive) {
      const sens = parseFloat(d.sens || "2.0");
      const qual = d.quality === "1080p" ? "source" : d.quality === "480p" ? "ultra_saver" : "data_saver";
      try {
        await api("/api/live", { method: "POST", body: { url: firstUrl, campaign_id: $("#camp").value || null, sensitivity: sens, quality: qual } });
        d.links = ""; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
        toast(`Watching live stream: ${firstUrl}`);
        S.queueFilter = "live";
        location.hash = "#queue";
      } catch (e) { toast(e.message, true); }
    } else {
      const topCount = (!d.count || d.count === "Auto") ? null : parseInt(d.count, 10);
      try {
        await api("/api/jobs", {
          method: "POST",
          body: {
            links: ls,
            campaign_id: $("#camp").value || null,
            quality: $("#quality").value,
            top: topCount,
            sensitivity: +($("#sens .on")?.dataset?.v || d.sens || 2.0),
            review: false,
            preset: $("#preset").value || null,
            cpu: $("#cpu").checked,
            layout: ($("#ltype .on")?.dataset?.v || d.ltype || "auto")
          }
        });
        d.links = ""; try { localStorage.setItem("clip_draft", JSON.stringify(d)); } catch(e){}
        toast(`Queued ${ls.length} video run${ls.length > 1 ? "s" : ""}`);
        S.queueFilter = "video";
        location.hash = "#queue";
      } catch (e) { toast(e.message, true); }
    }
  };
}

/* ---------------- QUEUE ---------------- */
function renderLiveSessionCard(s) {
  const t = s.telemetry || {};
  const bufSec = t.buffer_seconds || 0;
  const anzSec = t.analyzed_seconds || 0;
  const bufMb = t.buffer_mb || 0;
  const pct = t.progress_pct != null ? t.progress_pct : (s.running ? 100 : 0);
  const status = t.status || (s.running ? 'idle' : 'stopped');
  const isPaused = t.is_paused || status === 'paused';
  const isCompleted = status === 'completed';
  const isDraining = status === 'draining';
  const qualMode = t.quality || 'data_saver';
  const activity = t.activity || (isCompleted ? 'All recorded stream buffer fully analyzed.' : s.running ? 'Listening to stream...' : 'Session stopped');
  const events = t.recent_events || [];

  return `
  <div class="live-session-card ${s.running || isDraining ? 'active' : ''}" data-sid="${esc(s.id)}">
    <div class="row" style="justify-content:space-between;align-items:center">
      <div class="row" style="gap:8px;align-items:center">
        <span class="live-status-wrap">${getLiveStatusChip(status, s.running)}</span>
        <span class="chip" style="font-size:10px;background:rgba(255,255,255,0.06);color:var(--tx)">${esc(qualMode.replace('_', ' '))}</span>
        <b class="ttl" style="max-width:440px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(s.url)}">${esc(s.url)}</b>
        <span class="muted small">since ${esc(s.started)}</span>
      </div>
      <div class="row live-act-btns" style="gap:8px;align-items:center">
        ${isCompleted
          ? `<span class="chip ok" style="padding:4px 8px;font-size:11px">100% Processed ✓</span>`
          : isDraining
          ? `<span class="chip warn" style="padding:4px 8px;font-size:11px">Finishing Buffer...</span>`
          : isPaused
          ? `<button class="btn sm ok" data-live-resume="${s.id}">Resume ▶</button>`
          : `<button class="btn sm warn" data-live-pause="${s.id}">Pause ⏸</button>`
        }
        <button class="btn sm ghost" data-live-save="${s.id}" title="Save full recorded stream buffer (.ts)">Save Recording </button>
        <button class="btn sm danger" data-live-stop="${s.id}">${isCompleted ? 'Clear ✕' : 'Stop Monitor ⏹'}</button>
      </div>
    </div>
    <div class="col" style="gap:6px">
      <div class="live-prog-track" title="Buffer Analysis Progress: ${pct}%">
        <div class="live-prog-bar ${['analyzing','judging','rendering','transcribing'].includes(status) ? 'busy' : ''}" style="width:${pct}%"></div>
      </div>
      <div class="row" style="justify-content:space-between;font-size:12px;color:var(--mu)">
        <span><b>Telemetry:</b> ${fmtDuration(bufSec)} recorded · ${fmtDuration(anzSec)} analyzed · ${bufMb.toFixed(1)} MB buffer</span>
        <span class="mono">${pct}% analyzed</span>
      </div>
    </div>
    <div class="row" style="justify-content:space-between;align-items:center;background:var(--s2);padding:7px 12px;border-radius:var(--r2);font-size:12px">
      <div class="row" style="gap:8px;align-items:center;flex:1;overflow:hidden">
        <span style="color:var(--ac);font-weight:700">LIVE ENGINE:</span>
        <span class="live-activity-msg" style="color:var(--tx);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(activity)}</span>
      </div>
      ${events.length ? `<button class="btn sm ghost" data-ev-tog="${s.id}" style="padding:2px 8px;font-size:11px">Activity Log (${events.length}) ▾</button>` : ''}
    </div>
    ${events.length ? `
      <div class="live-events-feed" id="events-${s.id}" style="display:none">
        ${events.slice(-10).reverse().map(ev => `
          <div class="live-event-row">
            <span class="live-ev-time">${esc(ev.time || '')}</span>
            <span class="live-ev-badge ${esc(ev.type || 'info')}">${getBadgeName(ev.type)}</span>
            <div class="col" style="gap:2px;flex:1">
              <span class="live-ev-msg">${esc(ev.message || '')}</span>
              ${ev.reason ? `<span class="live-ev-reason">Reason: ${esc(ev.reason)}</span>` : ''}
            </div>
          </div>
        `).join('')}
      </div>
    ` : ''}
  </div>`;
}

function renderJobCard(j) {
  const st = j.stages || {};
  const camp = j.campaign ? `<span class="chip">${esc(j.campaign.name || j.campaign.id)}</span>` : "";
  const act = [];
  if (["COMPLETED", "RUNNING"].includes(j.status) && (j.clips || []).length) {
    act.push(`<a class="btn pri sm" href="#clips">Open ${(j.clips || []).length} clips</a>`);
  }
  if (["RUNNING", "QUEUED"].includes(j.status)) {
    act.push(`<button class="btn sm" data-a="pause" data-id="${j.id}">Pause</button>`);
  }
  if (["PAUSED", "INTERRUPTED", "FAILED"].includes(j.status)) {
    act.push(`<button class="btn sm" data-a="resume" data-id="${j.id}">Resume</button>`);
  }
  if (["RUNNING", "QUEUED", "PAUSED", "AWAITING_SELECTION"].includes(j.status)) {
    act.push(`<button class="btn sm ghost danger" data-a="cancel" data-id="${j.id}">Cancel</button>`);
  } else {
    act.push(`<button class="btn sm ghost danger" data-a="delete" data-id="${j.id}">Delete</button>`);
  }

  const thumbHtml = j.thumbnail ? `<img src="${esc(j.thumbnail)}" class="source-thumb" style="width:100px;height:56px;border-radius:6px" alt="">` : '';
  const titleText = j.title || j.vod_input;

  return `
  <div class="card job" data-jid="${j.id}">
    <div style="display:flex;gap:12px;align-items:center">
      ${thumbHtml}
      <div style="min-width:0;flex:1">
        <div class="row">
          ${statusChip(j)}
          <span class="chip">${platformOf(j.vod_input)}</span>
          ${camp}
          <span class="muted small mono">#${j.id} · ${esc(j.created_at || "")}</span>
        </div>
        <div class="ttl" style="margin-top:6px;font-size:14px;font-weight:700" title="${esc(titleText)}">${esc(titleText)}</div>
        <div class="muted small mono" style="font-size:11px;margin-top:2px">${esc(j.vod_input)}</div>
      </div>
    </div>
    <div class="row">${act.join("")}</div>
    <div class="steps" style="grid-column:1/-1">
      ${STAGES.map(([k, l]) => {
        const state = st[k] || (j.status === "COMPLETED" ? "DONE" : "WAITING");
        const running = state === "RUNNING" && j.status === "RUNNING";
        const pct = state === "DONE" ? 100 : running ? (j.stage_pct || 0) : 0;
        const tail = running ? ` · ${Math.floor(pct)}%` : state === "SKIPPED" ? " · skipped" : state === "DONE" ? " ✓" : "";
        return `<div class="step ${state === "DONE" ? "done" : running ? "run" : state === "SKIPPED" ? "skip" : ""}"><div class="bar"><i style="width:${pct}%"></i></div>${l}${tail}</div>`;
      }).join("")}
    </div>
    <div class="detail" style="grid-column:1/-1">${j.status === "RUNNING" ? progressLine(j) : esc(j.error || j.stage_details || j.status_message || "")}</div>
  </div>`;
}

function renderQueueItemsHtml(showVideos, showLive) {
  const jobs = S.jobs || [];
  const liveSessions = (S.live && S.live.sessions) || [];
  const items = [];

  if (showLive && liveSessions.length) {
    items.push(...liveSessions.map(renderLiveSessionCard));
  }
  if (showVideos && jobs.length) {
    items.push(...jobs.map(renderJobCard));
  }

  if (!items.length) {
    return `<div class="empty"><b>Nothing in queue</b>Paste a link in <a href="#new" style="color:var(--ac)">New run</a> to start clipping!</div>`;
  }
  return items.join("");
}

function renderQueue(full = true) {
  S.queueFilter = S.queueFilter || "all";
  const jobs = S.jobs || [];
  const liveSessions = (S.live && S.live.sessions) || [];
  const vidCount = jobs.length;
  const liveCount = liveSessions.length;
  const allCount = vidCount + liveCount;

  const showVideos = S.queueFilter === "all" || S.queueFilter === "video";
  const showLive = S.queueFilter === "all" || S.queueFilter === "live";

  if (!full && $("#queue-items-box")) {
    const box = $("#queue-items-box");
    if (box) box.innerHTML = renderQueueItemsHtml(showVideos, showLive);
    setupQueueDelegated();
    return;
  }

  main.innerHTML = `
  <div class="head">
    <div>
      <h1>Queue & Live Monitors</h1>
      <p>Track video clipping progress and live stream capture sessions in real-time.</p>
    </div>
    <span class="sp"></span>
    <div class="filter-bar">
      <div class="seg" id="qfilt">
        <button data-f="all" class="${S.queueFilter === 'all' ? 'on' : ''}">All (${allCount})</button>
        <button data-f="video" class="${S.queueFilter === 'video' ? 'on' : ''}">Videos (${vidCount})</button>
        <button data-f="live" class="${S.queueFilter === 'live' ? 'on' : ''}">Live (${liveCount})</button>
      </div>
      <button class="btn ghost" id="clr">Clear finished</button>
      <a class="btn pri" href="#new">${ic("plus", 15)}New run</a>
    </div>
  </div>
  <div id="queue-items-box" class="col" style="gap:14px">${renderQueueItemsHtml(showVideos, showLive)}</div>`;

  $$("#qfilt button").forEach(b => b.onclick = () => {
    S.queueFilter = b.dataset.f;
    renderQueue(true);
  });
  $("#clr").onclick = async () => { await api("/api/jobs-clear-finished", { method: "POST" }); refresh(); };
  setupQueueDelegated();
}

function updateQueueLive() {
  if (S.route !== "queue") return;
  renderQueue(false);
}

function setupQueueDelegated() {
  // Video job actions
  $$("[data-a]").forEach(b => b.onclick = async () => {
    const { a, id } = b.dataset;
    if (a === "delete" && !confirm("Delete this run and its clips?")) return;
    try {
      a === "delete" ? await api(`/api/jobs/${id}`, { method: "DELETE" }) : await api(`/api/jobs/${id}/do/${a}`, { method: "POST" });
      refresh();
    } catch (e) { toast(e.message, true); }
  });

  // Live session actions
  $$("[data-live-pause]").forEach(b => b.onclick = async () => {
    try { await api(`/api/live/${b.dataset.livePause}/pause`, { method: "POST" }); toast("Live stream paused"); refresh(); } catch(e){ toast(e.message, true); }
  });
  $$("[data-live-resume]").forEach(b => b.onclick = async () => {
    try { await api(`/api/live/${b.dataset.liveResume}/resume`, { method: "POST" }); toast("Live stream resumed"); refresh(); } catch(e){ toast(e.message, true); }
  });
  $$("[data-live-stop]").forEach(b => b.onclick = async () => {
    try { await api(`/api/live/${b.dataset.liveStop}`, { method: "DELETE" }); toast("Live monitor stopped"); refresh(); } catch(e){ toast(e.message, true); }
  });
  $$("[data-live-save]").forEach(b => b.onclick = async () => {
    try { const res = await api(`/api/live/${b.dataset.liveSave}/save`, { method: "POST" }); toast(res.message || "Recording saved to downloads/"); } catch(e){ toast(e.message, true); }
  });
  $$("[data-ev-tog]").forEach(b => b.onclick = () => {
    const feed = $(`#events-${b.dataset.evTog}`);
    if (feed) feed.style.display = feed.style.display === "none" ? "flex" : "none";
  });
}

/* ---------------- REVIEW (MERGED INTO CLIPS) ---------------- */
async function renderReview() {
  location.hash = "#clips";
}

/* ---------------- CLIPS ---------------- */
function renderClips() {
  S.clipSourceFilter = S.clipSourceFilter || "all";
  S.clipStatusFilter = S.clipStatusFilter || "all";
  S.clipSearch = S.clipSearch || "";

  // 1. Gather all video sources
  const sources = [];
  for (const j of S.jobs || []) {
    const clips = j.clips || [];
    if (!clips.length) continue;
    const firstThumb = clips[0] ? poster(clips[0].path, clips[0].rendered_at) : "";
    sources.push({
      type: "video",
      id: j.id,
      title: j.title || j.vod_input,
      thumbnail: j.thumbnail || firstThumb,
      url: j.vod_input,
      created_at: j.created_at || "",
      campaign: j.campaign,
      clips: clips.map((c, i) => ({ ...c, _job: j, _jobId: j.id, _jobIndex: i, _sourceType: "video" }))
    });
  }

  // 2. Gather all live stream sources
  const liveClips = (S.live && S.live.clips) ? S.live.clips : [];
  if (liveClips.length) {
    const liveMap = {};
    for (const c of liveClips) {
      // one section per stream (two streams by the same person stay apart)
      const key = c.stream_id || c.stream_url || c.streamer_name || "live_stream";
      if (!liveMap[key]) {
        const channel = c.stream_channel || "";
        liveMap[key] = {
          type: "live",
          id: key,
          streamer: channel,
          title: c.stream_title || (channel ? `${channel} live stream` : "Live stream (title not found yet)"),
          hasTitle: !!c.stream_title,
          thumbnail: c.path ? poster(c.path, c.created_at) : "",
          url: c.stream_url || (c.streamer_platform === "twitch" && c.streamer_name ? `https://twitch.tv/${c.streamer_name}` : ""),
          platform: c.streamer_platform || "",
          created_at: c.formatted_time || "",
          clips: []
        };
      }
      const g = liveMap[key];
      if (!g.streamer && c.stream_channel) g.streamer = c.stream_channel;
      if (!g.hasTitle && c.stream_title) { g.title = c.stream_title; g.hasTitle = true; }
      g.clips.push({ ...c, _sourceType: "live" });
    }
    for (const g of Object.values(liveMap)) {
      sources.push(g);
    }
  }

  // Totals for filter badges
  const totalVideoClips = sources.filter(s => s.type === "video").reduce((sum, s) => sum + s.clips.length, 0);
  const totalLiveClips = sources.filter(s => s.type === "live").reduce((sum, s) => sum + s.clips.length, 0);
  const totalAllClips = totalVideoClips + totalLiveClips;

  // Filter sources & clips
  const sFilt = S.clipSourceFilter;
  const statusFilt = S.clipStatusFilter;
  const q = S.clipSearch.toLowerCase().trim();

  const matchingSources = sources.filter(s => {
    if (sFilt === "video" && s.type !== "video") return false;
    if (sFilt === "live" && s.type !== "live") return false;
    return true;
  }).map(s => {
    const filteredClips = s.clips.filter(c => {
      const st = (c.status || "PENDING").toLowerCase();
      if (statusFilt !== "all" && st !== statusFilt) return false;
      if (q) {
        const text = `${c.hook_title || ''} ${c.transcript || ''} ${c.suggested_title || ''} ${s.title || ''}`.toLowerCase();
        if (!text.includes(q)) return false;
      }
      return true;
    });
    return { ...s, filteredClips };
  }).filter(s => s.filteredClips.length > 0);

  const stCount = st => sources.reduce((n, s) => n + s.clips.filter(c => (c.status || "PENDING").toLowerCase() === st).length, 0);
  main.innerHTML = `
  <div class="head clips-head">
    <div>
      <h1>Clips</h1>
      <p>Every clip, grouped by the video or stream it came from.</p>
    </div>
  </div>
  <div class="clip-filters">
    <div class="seg" id="c-srcfilt" aria-label="Source">
      ${[["all", "All", totalAllClips], ["video", "Videos", totalVideoClips], ["live", "Live", totalLiveClips]].map(([k, l, n]) => `<button data-sf="${k}" class="${sFilt === k ? "on" : ""}">${l} <span class="n">${n}</span></button>`).join("")}
    </div>
    <div class="seg" id="c-stfilt" aria-label="Status">
      ${[["all", "Any status"], ["pending", "To review"], ["kept", "Kept"], ["rejected", "Rejected"]].map(([f, l]) => `<button data-stf="${f}" class="${statusFilt === f ? "on" : ""}">${l}${f === "all" ? "" : ` <span class="n">${stCount(f)}</span>`}</button>`).join("")}
    </div>
    <input type="search" id="c-search" placeholder="Search titles and words" value="${esc(S.clipSearch)}">
    <span class="sp"></span>
    <p class="muted small keys-hint" title="Keyboard shortcuts"><span class="kbd">J</span><span class="kbd">K</span> move <span class="kbd">Space</span> play <span class="kbd">Y</span> keep <span class="kbd">N</span> reject <span class="kbd">E</span> edit</p>
  </div>
  <div id="clips-sources-container">
    ${matchingSources.length ? matchingSources.map(renderSourceSectionHtml).join("") : `
      <div class="empty">
        <b>${sources.length ? 'No clips match this filter' : 'No clips yet'}</b>
        ${sources.length ? 'Try changing the source or status filter above.' : 'Start clipping a video or live stream in <a href="#new" style="color:var(--ac)">New run</a>.'}
      </div>
    `}
  </div>`;

  // Attach search & filters
  $$("#c-srcfilt button").forEach(b => b.onclick = () => { S.clipSourceFilter = b.dataset.sf; renderClipsKeepScroll(); });
  $$("#c-stfilt button").forEach(b => b.onclick = () => { S.clipStatusFilter = b.dataset.stf; renderClipsKeepScroll(); });
  const sInp = $("#c-search");
  if (sInp) {
    sInp.oninput = () => {
      S.clipSearch = sInp.value;
      renderClipsKeepScroll();
      const again = $("#c-search");  // the page was redrawn: keep typing in the new box
      if (again) { again.focus(); again.setSelectionRange(again.value.length, again.value.length); }
    };
  }

  setupClipsDelegated();
  S.keys = clipKeys;
  if (S.focusShown) markFocusCard(false);
}

function markFocusCard(scroll = true) {
  const cards = $$("#clips-sources-container .clip");
  if (!cards.length) return null;
  S.focus = Math.max(0, Math.min(cards.length - 1, S.focus || 0));
  cards.forEach((c, n) => c.classList.toggle("focus", n === S.focus));
  if (scroll) cards[S.focus].scrollIntoView({ block: "nearest", behavior: "smooth" });
  return cards[S.focus];
}

/* Clips page keys: J/K move, Space play, Y keep, N reject, E edit. */
function clipKeys(e) {
  if (e.ctrlKey || e.metaKey || e.altKey || $("#studio-editor-modal, .modal-bg")) return;
  if (e.target.closest && e.target.closest("input, textarea, select, video, [contenteditable]")) return;
  const k = e.key.toLowerCase();
  if (!["j", "k", " ", "y", "n", "e"].includes(k)) return;
  e.preventDefault();
  if (k === "j" || k === "k") {
    S.focus = (S.focus || 0) + (S.focusShown ? (k === "j" ? 1 : -1) : 0);
    S.focusShown = true;
    markFocusCard();
    return;
  }
  S.focusShown = true;
  const card = markFocusCard(false);
  if (!card) return;
  if (k === " ") { const v = $("video", card); if (v) v.paused ? v.play() : v.pause(); }
  else if (k === "y") $('[data-st="KEPT"]', card)?.click();
  else if (k === "n") $('[data-st="REJECTED"]', card)?.click();
  else if (k === "e") $("[data-open-editor]", card)?.click();
}

function renderSourceSectionHtml(source) {
  const isLive = source.type === "live";
  const keptCount = source.clips.filter(c => c.status === "KEPT").length;
  const shut = (S.closedSources || new Set()).has(source.id);
  const site = source.url ? platformOf(source.url) : ({ twitch: "Twitch", youtube: "YouTube", kick: "Kick" }[source.platform] || "");
  const bits = [isLive ? "Live" : "Video", source.streamer, site, source.created_at, `${source.clips.length} clip${source.clips.length === 1 ? "" : "s"}`]
    .filter(Boolean).map(b => `<span>${esc(b)}</span>`).join("");
  const shown = source.filteredClips.length !== source.clips.length ? ` · showing ${source.filteredClips.length}` : "";
  return `
  <section class="source-section ${shut ? "shut" : ""}" data-sid="${esc(source.id)}">
    <div class="source-card ${isLive ? "is-live" : "is-vod"}">
      <button class="ib src-toggle" data-src-toggle="${esc(source.id)}" title="${shut ? "Show clips" : "Hide clips"}" aria-expanded="${!shut}">${ic("chevron")}</button>
      ${source.thumbnail ? `<img src="${esc(source.thumbnail)}" class="source-thumb" alt="" loading="lazy">` : `<div class="source-thumb-fallback">${ic("play", 18)}</div>`}
      <div class="source-info">
        ${source.url
          ? `<a href="${esc(source.url)}" target="_blank" rel="noopener" class="source-title" title="Open the ${isLive ? "stream" : "video"}">${esc(source.title)}</a>`
          : `<span class="source-title">${esc(source.title)}</span>`}
        <div class="source-meta">${bits}${keptCount ? `<span class="kept-n">${keptCount} kept</span>` : ""}<span class="muted">${shown}</span>${source.campaign ? `<span>${esc(source.campaign.name || source.campaign.id)}</span>` : ""}</div>
      </div>
      <div class="source-actions">
        ${!isLive ? `<button class="btn sm" data-exp-job="${source.id}" ${keptCount ? "" : "disabled"} title="${keptCount ? "Copy the kept clips and captions to a folder" : "Keep some clips first"}">${ic("download", 14)}Export kept</button>` : ""}
        ${!isLive ? `<button class="ib danger" data-del-job="${source.id}" title="Delete this run and all its clips">${ic("trash")}</button>` : ""}
      </div>
    </div>
    ${shut ? "" : `<div class="clips">${source.filteredClips.map((c, n) => renderSingleClipHtml(c, n, source)).join("")}</div>`}
  </section>`;
}

/* Plain words for the automatic quality check (shown only when something looks off). */
function qcIssues(c) {
  const qc = c.qc || {};
  const out = [];
  if (qc.status && qc.status !== "PASS") out.push(...(qc.flags || []));
  if (qc.possible_music && !out.some(f => /music/i.test(f))) out.push("Might have copyrighted music in it");
  if (c.is_flagged) out.push("Has risky words: " + (c.flagged_words || []).join(", "));
  return out;
}

function renderSingleClipHtml(c, n, source) {
  const p = c.platforms || {};
  const isKept = c.status === "KEPT";
  const isRej = c.status === "REJECTED";
  const timeKey = c.rendered_at || c.created_at || "";
  const fn = c.filename || (c.path ? c.path.split(/[\\/]/).pop() : `clip_${n}`);
  const issues = qcIssues(c);
  const bad = (c.qc || {}).status === "FAIL";
  const open = (S.openCards || new Set()).has(fn);
  const title = (c.hook_title || "").trim();
  const ss = c.sub_scores;
  const rating = c.user_rating || 0;

  return `
  <div class="clip ${isKept ? "kept" : ""} ${isRej ? "rej" : ""} ${open ? "open" : ""}" data-path="${esc(c.path || "")}" data-fn="${esc(fn)}" data-jid="${esc(c._jobId || "")}" data-idx="${c._jobIndex ?? ""}" data-live="${c._sourceType === "live" ? "1" : "0"}">
    <div class="phone">
      <video src="${media(c.path, timeKey)}#t=0.001" poster="${poster(c.path, timeKey)}" controls preload="none" playsinline></video>
      <div class="ov">
        ${isKept ? `<span class="tag-st ok">${ic("check", 12)}Kept</span>` : isRej ? `<span class="tag-st">${ic("x", 12)}Rejected</span>` : ""}
        ${issues.length ? `<span class="tag-st ${bad ? "bad" : "warn"}" title="${esc(issues.join("\n"))}">${ic("alert", 12)}${issues.length === 1 ? "1 thing to check" : issues.length + " things to check"}</span>` : ""}
      </div>
      ${c.busy ? `<div class="busy"><div class="spin"></div>Re-rendering…</div>` : ""}
    </div>
    <div class="body">
      <div class="ctitle ${title ? "" : "muted"}" title="${esc(c.transcript || title)}">${esc(title || "No title yet")}</div>
      <div class="cmeta"><span title="Where it starts in the stream">${fmt(c.start_seconds || 0)}</span><span>${Math.round(c.duration || 0)}s</span><span title="How strong the moment looked, out of 10">${(+(c.hype_score || 0)).toFixed(1)} hype</span>${rating ? `<span class="rated" title="Your rating">${ic("star", 11)}${rating}</span>` : ""}${c.assigned_account ? `<span class="inplan" title="In the publish plan for ${esc(c.assigned_account)}">${ic("send", 11)}Planned</span>` : ""}</div>
      ${c.error ? `<div class="small" style="color:var(--bad)">${esc(c.error)}</div>` : ""}
      <div class="cacts">
        <button class="ib keep ${isKept ? "on" : ""}" data-st="KEPT" title="${isKept ? "Kept (click to undo)" : "Keep"} · Y">${ic("check")}</button>
        <button class="ib rej ${isRej ? "on" : ""}" data-st="REJECTED" title="${isRej ? "Rejected (click to undo)" : "Reject"} · N">${ic("x")}</button>
        <button class="btn sm pri cedit" data-open-editor title="Open in the editor · E">${ic("edit", 14)}Edit</button>
        <button class="ib more" data-more title="${open ? "Show less" : "More: download, rating, captions, publish"}" aria-expanded="${open}">${ic("chevron")}</button>
      </div>
      <div class="cmore" ${open ? "" : "hidden"}>
        ${issues.length ? `<div class="cm-sec"><span class="lbl">Things to check</span><ul class="issues">${issues.map(f => `<li>${esc(f)}</li>`).join("")}</ul></div>` : ""}
        ${ss ? `<div class="cm-sec"><span class="lbl">Scores out of 10</span><div class="scores">${[["Hook", ss.hook, "How strong the start is"], ["Flow", ss.flow, "Story and pacing"], ["Energy", ss.emotion, "The streamer's reaction"], ["Stands alone", ss.standalone, "Makes sense without the stream"]].map(([l, v, t]) => `<span title="${t}">${l} <b>${v ?? "–"}</b></span>`).join("")}</div></div>` : ""}
        <div class="cm-sec">
          <span class="lbl">Your rating <span class="muted" style="font-weight:400">(teaches the AI judge your taste)</span></span>
          <div class="row" style="gap:10px;align-items:center;flex-wrap:wrap">
            <div class="star-rating" data-fn="${esc(fn)}">${[1, 2, 3, 4, 5].map(st => `<span class="star-btn ${rating >= st ? "active" : ""}" data-star="${st}" title="${st} of 5">${ic("star", 16)}</span>`).join("")}</div>
          </div>
          <div class="row" style="gap:4px;flex-wrap:wrap">
            ${[["viral", "Great payoff"], ["reaction", "Good reaction"], ["cut_early", "Ends too early"], ["hollow", "Nothing happens"]].map(([tag, label]) => `<button class="fchip ${c.user_tag === tag ? "on" : ""}" data-tag="${tag}" data-fn="${esc(fn)}">${label}</button>`).join("")}
          </div>
        </div>
        <div class="cm-sec">
          <span class="lbl">Post captions</span>
          <div class="seg capseg" data-tabs>${[["youtube", "Shorts"], ["tiktok", "TikTok"], ["reels", "Reels"], ["x", "X"]].map(([k, l], t) => `<button data-tab="${k}" class="${t ? "" : "on"}">${l}</button>`).join("")}</div>
          <div class="capbox" data-cap>${esc(capText(p, "youtube"))}</div>
        </div>
        <div class="row cm-foot">
          <button class="btn sm" data-copy>${ic("copy", 14)}Copy caption</button>
          <a class="btn sm" href="${media(c.path)}" download="${esc(fn)}">${ic("download", 14)}Download</a>
          ${c.assigned_account ? "" : `<button class="btn sm" data-pub>${ic("send", 14)}Add to publish plan</button>`}
          ${c._sourceType === "live" ? `<button class="btn sm ghost danger" data-del-live-clip="${esc(fn)}" title="Delete this clip's video (your rating is kept)">${ic("trash", 14)}Delete</button>` : ""}
        </div>
      </div>
    </div>
  </div>`;
}

function setupClipsDelegated() {
  $$(".clip").forEach(el => {
    const isLive = el.dataset.live === "1";
    const jid = el.dataset.jid;
    const idx = parseInt(el.dataset.idx, 10);
    const fn = el.dataset.fn;

    const getClipObj = () => {
      return isLive 
        ? (S.live?.clips || []).find(c => c.filename === fn || (c.path && c.path.includes(fn)))
        : ((S.jobs || []).find(j => j.id === jid)?.clips || [])[idx];
    };

    const edBtn = $("[data-open-editor]", el);
    if (edBtn) {
      edBtn.onclick = (e) => {
        e.stopPropagation();
        const c = getClipObj();
        if (c) openStudioEditor({ ...c, _jobId: jid, _jobIndex: idx, _sourceType: isLive ? "live" : "video" });
      };
    }

    const phoneEl = $(".phone", el);
    if (phoneEl) {
      phoneEl.ondblclick = (e) => {
        e.stopPropagation();
        const c = getClipObj();
        if (c) openStudioEditor({ ...c, _jobId: jid, _jobIndex: idx, _sourceType: isLive ? "live" : "video" });
      };
    }

    $$("[data-st]", el).forEach(b => b.onclick = async () => {
      const st = b.classList.contains("on") ? "PENDING" : b.dataset.st;  // second click undoes
      try {
        if (isLive) await api(`/api/live/clips/${encodeURIComponent(fn)}/status`, { method: "POST", body: { status: st } });
        else if (jid) await api(`/api/jobs/${jid}/clips/${idx}/status`, { method: "POST", body: { status: st } });
        const c = getClipObj(); if (c) c.status = st;
        el.classList.toggle("kept", st === "KEPT"); el.classList.toggle("rej", st === "REJECTED");
        $$("[data-st]", el).forEach(x => x.classList.toggle("on", x.dataset.st === st));
        refresh();
      } catch (e) { toast(errMsg(e), true); }
    });

    const moreBtn = $("[data-more]", el);
    if (moreBtn) moreBtn.onclick = () => {
      S.openCards = S.openCards || new Set();
      const open = !S.openCards.has(fn);
      open ? S.openCards.add(fn) : S.openCards.delete(fn);
      el.classList.toggle("open", open);
      $(".cmore", el).hidden = !open;
      moreBtn.setAttribute("aria-expanded", open);
      moreBtn.title = open ? "Show less" : "More: download, rating, captions, publish";
    };

    const pubBtn = $("[data-pub]", el);
    if (pubBtn) {
      pubBtn.onclick = () => {
        PUB.picks.add(el.dataset.path);
        location.hash = "#schedule";
      };
    }

    $$("[data-tab]", el).forEach(b => b.onclick = () => {
      $$("[data-tab]", el).forEach(x => x.classList.toggle("on", x === b));
      const c = getClipObj();
      if (c) $("[data-cap]", el).textContent = capText(c.platforms || {}, b.dataset.tab);
    });

    $("[data-copy]", el).onclick = async () => {
      await navigator.clipboard.writeText($("[data-cap]", el).textContent);
      toast("Caption copied");
    };

    $$(".star-btn", el).forEach(btn => btn.onclick = async () => {
      const star = parseInt(btn.dataset.star, 10);
      try {
        await api("/api/clips/feedback", { method: "POST", body: { filename: fn, rating: star } });
        toast(`Rated ${star} of 5`);
        refresh();
      } catch (e) { toast(e.message, true); }
    });

    $$(".fchip", el).forEach(btn => btn.onclick = async () => {
      const tag = btn.dataset.tag;
      const isAlreadyOn = btn.classList.contains("on");
      const newTag = isAlreadyOn ? "" : tag;
      try {
        await api("/api/clips/feedback", { method: "POST", body: { filename: fn, rating: 0, tag: newTag } });
        if (newTag) toast(`Tagged "${btn.textContent.trim()}"`);
        refresh();
      } catch (e) { toast(e.message, true); }
    });

    const delLiveBtn = $("[data-del-live-clip]", el);
    if (delLiveBtn) {
      delLiveBtn.onclick = async () => {
        if (!confirm("Delete this live clip?")) return;
        try {
          await api(`/api/live/clips/${encodeURIComponent(delLiveBtn.dataset.delLiveClip)}`, { method: "DELETE" });
          toast("Live clip deleted");
          refresh();
        } catch (e) { toast(e.message, true); }
      };
    }
  });

  $$("[data-src-toggle]").forEach(b => b.onclick = () => {
    S.closedSources = S.closedSources || new Set();
    const id = b.dataset.srcToggle;
    S.closedSources.has(id) ? S.closedSources.delete(id) : S.closedSources.add(id);
    renderClipsKeepScroll();
  });

  // Source-level actions (Export, Delete job)
  $$("[data-exp-job]").forEach(b => b.onclick = async () => {
    try {
      const r = await api(`/api/jobs/${b.dataset.expJob}/export`, { method: "POST" });
      toast(`Exported ${r.exported} clips + captions`);
      api("/api/open-folder", { method: "POST", body: { path: r.folder } });
    } catch (e) { toast(e.message, true); }
  });

  $$("[data-del-job]").forEach(b => b.onclick = async () => {
    if (!confirm("Delete this run and all its clips?")) return;
    try {
      await api(`/api/jobs/${b.dataset.delJob}`, { method: "DELETE" });
      toast("Run deleted");
      refresh();
    } catch (e) { toast(e.message, true); }
  });
}

function renderClipsKeepScroll() {
  const y = main.scrollTop;
  renderClips();
  main.scrollTop = y;
}

/* ==========================================================================
   PHASE 2: ADVANCED STUDIO CLIP EDITOR (IN-DEPTH VISUAL EDITOR & REMAKE)
   ========================================================================== */
function detectEmojiForText(text) {
  if (!text) return null;
  const t = text.toLowerCase();
  if (/\b(sorry|please|apologize|beg)\b/.test(t)) return "🥺";
  if (/\b(fire|lit|banger|hot|burn|heat)\b/.test(t)) return "🔥";
  if (/\b(laugh|haha|hahaha|lol|lmao|funny|joke|jokes|giggle)\b/.test(t)) return "😂";
  if (/\b(dying|crack|cracked|cracking)\b/.test(t)) return "🤣";
  if (/\b(omg|wow|whoa|woah|insane|crazy|wtf|shocked|shocking|holy)\b/.test(t)) return "😱";
  if (/\b(money|dollar|dollars|cash|rich|paid|million|billions)\b/.test(t)) return "💰";
  if (/\b(dead|die|died|kill|killed|death|rip|skull)\b/.test(t)) return "💀";
  if (/\b(love|loved|heart|cute|adorable|bae)\b/.test(t)) return "❤️";
  if (/\b(win|won|victory|champion|trophy|gg)\b/.test(t)) return "🏆";
  if (/\b(cry|crying|cried|sad|tears|sob)\b/.test(t)) return "😭";
  if (/\b(angry|mad|furious|rage|pissed|hate)\b/.test(t)) return "😡";
  if (/\b(stop|wait|hold|halt)\b/.test(t)) return "✋";
  if (/\b(lets go|rocket|launch|hype)\b/.test(t)) return "🚀";
  if (/\b(gta|game|gaming|gamer|controller|play)\b/.test(t)) return "🎮";
  if (/\b(police|cop|cops|jail|prison)\b/.test(t)) return "🚓";
  if (/\b(car|cars|drive|driving|race|crash)\b/.test(t)) return "🚗";
  return null;
}

function parseAssCaptions(content) {
  if (!content) return [];
  const lines = content.split(/\r?\n/);
  const items = [];
  const pTs = s => {
    const parts = s.split(":");
    if (parts.length < 3) return 0;
    return parseFloat(parts[0]) * 3600 + parseFloat(parts[1]) * 60 + parseFloat(parts[2]);
  };

  for (const line of lines) {
    if (line.startsWith("Dialogue:")) {
      const parts = line.split(",");
      if (parts.length >= 10) {
        const style = parts[3].trim();
        if (style === "Cap") {
          const startStr = parts[1].trim();
          const endStr = parts[2].trim();
          const rawText = parts.slice(9).join(",");
          const lineStart = pTs(startStr);
          const lineEnd = pTs(endStr);

          let pos = null;
          const posMatch = rawText.match(/\\pos\((\d+),\s*(\d+)\)/);
          if (posMatch) {
            pos = { x: parseInt(posMatch[1], 10), y: parseInt(posMatch[2], 10) };
          }

          // Parse karaoke tags: {\kf<cs>}WORD or {\k<cs>}WORD
          const kfRegex = /\{\\k[fFoO]?(\d+)\}\s*([^\s\\{]+)/g;
          let match;
          const words = [];
          let curTime = lineStart;

          while ((match = kfRegex.exec(rawText)) !== null) {
            const cs = parseInt(match[1], 10);
            const wText = match[2].trim().toUpperCase();
            const wDur = Math.max(0.04, cs / 100.0);
            if (wText) {
              words.push({
                text: wText,
                start: curTime,
                end: curTime + wDur
              });
              curTime += wDur;
            }
          }

          // Fallback if no \k tags found in rawText
          if (words.length === 0) {
            const clean = rawText.replace(/\{[^}]+\}/g, "").replace(/\\N/g, " ").trim();
            if (clean) {
              const splitWords = clean.split(/\s+/).filter(Boolean);
              const wDur = splitWords.length > 0 ? (lineEnd - lineStart) / splitWords.length : 0.5;
              splitWords.forEach((w, idx) => {
                words.push({
                  text: w.toUpperCase(),
                  start: lineStart + idx * wDur,
                  end: lineStart + (idx + 1) * wDur
                });
              });
            }
          }

          if (words.length > 0) {
            const fullText = words.map(w => w.text).join(" ");
            items.push({
              start: lineStart,
              end: Math.max(lineEnd, curTime),
              text: fullText,
              words,
              pos
            });
          }
        }
      }
    }
  }
  return items;
}

function openStudioEditor(clip) {
  window.openStudioEditor = openStudioEditor;
  const prevModal = $("#studio-editor-modal");
  if (prevModal) prevModal.remove();

  const isLive = clip._sourceType === "live";
  const jid = clip._jobId;
  const idx = clip._jobIndex;
  const fn = clip.filename || (clip.path ? clip.path.split(/[\\/]/).pop() : "clip");

  const startSec = Number(clip.start_seconds || 0);
  const durSec = Number(clip.duration || 30);
  const endSec = Number(clip.end_seconds || (startSec + durSec));

  // Extract spoken words into compact 2-4 word speech cards (never large paragraphs!)
  const rawWords = (clip.transcript || clip.preview || "")
    .replace(/^Quote:\s*"|"$|\.\.\.$/g, "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  const fallbackCards = [];
  const chunkSize = 3; // 3 words max per card (e.g. "HEY BRO COME", "ON GET UP")
  for (let i = 0; i < rawWords.length; i += chunkSize) {
    fallbackCards.push(rawWords.slice(i, i + chunkSize));
  }
  const perCardDur = Math.max(0.9, (endSec - startSec) / Math.max(1, fallbackCards.length));
  let timedCaptions = fallbackCards.map((wordsArr, i) => {
    const cStart = i * perCardDur;
    const cEnd = (i + 1) * perCardDur;
    const wDur = (cEnd - cStart) / Math.max(1, wordsArr.length);
    return {
      start: cStart,
      end: cEnd,
      text: wordsArr.join(" ").toUpperCase(),
      words: wordsArr.map((w, wi) => ({
        text: w.toUpperCase(),
        start: cStart + wi * wDur,
        end: cStart + (wi + 1) * wDur
      }))
    };
  });

  let initialCaptionHtml = "";
  if (timedCaptions[0] && timedCaptions[0].words && timedCaptions[0].words.length > 0) {
    initialCaptionHtml = timedCaptions[0].words.map((w, wi) => 
      `<span class="cap-word ${wi === 0 ? 'speaking' : 'unspoken'}" data-wi="${wi}">${esc(w.text)}</span>`
    ).join(" ");
  } else {
    initialCaptionHtml = `<span class="cap-word speaking">${esc(clip.hook_title || "VIRAL CLIP")}</span>`;
  }

  const frameW = clip.frame_w || (clip.facecam && clip.facecam.frame_size && clip.facecam.frame_size[0]) || 1280;
  const frameH = clip.frame_h || (clip.facecam && clip.facecam.frame_size && clip.facecam.frame_size[1]) || 720;

  // cam section height and title band exactly as the renderer plans them (server sends both)
  const camBandH = Number(clip.cam_band_h) || 640;
  const topBand = Number(clip.top_band) || 192;
  const gameBandH = 1920 - topBand - camBandH;
  const targetGameAspect = 1080 / gameBandH; // ~0.915254

  const defGameW = Math.round(frameH * targetGameAspect);
  const defGameX = Math.max(0, Math.round((frameW - defGameW) / 2));
  const defGame = clip.crop_game ? [...clip.crop_game] : (clip.custom_game ? [...clip.custom_game] : [defGameX, 0, defGameW, frameH]);

  // the cam the detector found (what "Auto" goes back to); a drawn box is separate (custom_cam)
  const fcDet = clip.facecam || {};
  const defCam = (fcDet.cams && fcDet.cams[0] && fcDet.cams[0].rect) ? [...fcDet.cams[0].rect]
    : (fcDet.padded_box ? [...fcDet.padded_box]
    : (clip.crop_cam ? [...clip.crop_cam]
    : (clip.custom_cam ? [...clip.custom_cam]
    : [Math.round(frameW * 0.04), Math.round(frameH * 0.05), Math.round(frameH * 0.32 * 4 / 3), Math.round(frameH * 0.32)])));

  // Only pre-fill a cam box when a cam was really found (or drawn before). A guessed box on a
  // clip with no cam used to be sent back as a "real" cam and could turn Framed/IRL clips
  // into a zoomed-in corner.
  const fcInfo = clip.facecam || {};
  const hasRealCam = !!(clip.custom_cam || (fcInfo.found && ((fcInfo.cams || []).length || fcInfo.face_box)));
  const initialFacecam = clip.custom_cam !== undefined ? clip.custom_cam : (hasRealCam ? defCam : null);
  const initialGameplay = clip.custom_game !== undefined ? clip.custom_game : defGame;

  const hookPos = clip.hook_pos || {};
  const hookX = hookPos.x !== undefined ? Number(hookPos.x) : 540;
  const hookY = hookPos.y !== undefined ? Number(hookPos.y) : 140;
  const hookFontSize = hookPos.size !== undefined ? Number(hookPos.size) : 56;

  const E = {
    clip,
    isLive,
    jid,
    idx,
    fn,
    start: startSec,
    // the range of footage currently loaded in the players (changes after 'Preview new range')
    mediaStart: startSec,
    mediaEnd: endSec,
    captionShift: 0,
    end: endSec,
    duration: Math.max(1, endSec - startSec),
    layout: (clip.layout || "split").toLowerCase(),
    preset: clip.preset || "classic_yellow",
    captionsEnabled: clip.captions_enabled !== false,
    captionGlow: clip.caption_glow !== undefined ? clip.caption_glow : true,
    showOverlayBox: true,
    captionX: (clip.caption_pos && clip.caption_pos.x) || 540,
    captionY: (clip.caption_pos && clip.caption_pos.y) || 1500,
    fontSize: (clip.caption_pos && clip.caption_pos.size) || 66,
    hookTitle: clip.hook_title || "",
    hookX,
    hookY,
    hookFontSize,
    showCropGrid: true,
    title: (clip.platforms && clip.platforms.youtube_title) || clip.suggested_title || clip.hook_title || "Viral Clip",
    description: (clip.platforms && clip.platforms.youtube_description) || clip.suggested_description || "",
    hashtags: (clip.platforms && clip.platforms.hashtags) || clip.suggested_hashtags || "#shorts #gaming #viral",
    roughMedia: clip.rough_path ? media(clip.rough_path) : media(clip.path),
    verticalMedia: media(clip.path, clip.rendered_at || clip.created_at || ""),
    posterMedia: poster(clip.path, clip.rendered_at || clip.created_at || ""),
    frameW,
    frameH,
    camH: camBandH,
    gameH: gameBandH,
    topBand,
    // cam section height for a cam box of w x h: same rule as cutter.cam_band_for_box
    camBandFor: (w, h) => {
      if (!(w > 0 && h > 0)) return 640;
      let band = Math.round(1080 * h / w);
      band -= band % 2;
      return Math.max(360, Math.min(800, band));
    },
    defCam,
    defGame,
    facecamBox: initialFacecam,
    hasRealCam,
    gameplayBox: initialGameplay,
    showFacecam: initialFacecam !== null,
    showGameplay: initialGameplay !== null,
    timedCaptions,
    isInteractingWithCaption: false,
    isRemaking: false
  };

  // If facecamBox was explicitly cleared, respect that
  if (clip.custom_cam === null) {
    E.facecamBox = null;
    E.showFacecam = false;
  }
  if (clip.custom_game === null) {
    E.gameplayBox = null;
    E.showGameplay = false;
  }
  // If gameplayBox or facecamBox have mismatched aspect ratios, normalize them to exact vertical slot aspect ratio
  if (E.gameplayBox && Array.isArray(E.gameplayBox)) {
    const [gx, gy, gw, gh] = E.gameplayBox;
    const curAspect = gw / Math.max(1, gh);
    if (Math.abs(curAspect - targetGameAspect) > 0.04) {
      const correctW = Math.round(gh * targetGameAspect);
      E.gameplayBox = [Math.max(0, Math.min(E.frameW - correctW, gx)), gy, correctW, gh];
    }
  }
  // The cam box keeps whatever shape it has: the cam section of the video follows the box
  // (see camBandFor), so nothing needs forcing here.
  E.abort = new AbortController();   // removes every window listener when the editor closes
  window._studioEditor = E;

  const modal = document.createElement("div");
  modal.id = "studio-editor-modal";
  modal.className = "studio-modal-backdrop";
  modal.innerHTML = `
  <div class="studio-modal">
    <div class="studio-header">
      <div class="studio-header-title">
        <button class="btn ghost sm" id="ed-close-btn" title="Close (Esc)">✕</button>
        <span class="chip ${isLive ? 'hot' : 'ac'} nowrap">${isLive ? 'Live' : 'Video'}</span>
        <span class="studio-title-text" id="ed-top-title" title="${esc(E.hookTitle || E.fn)}">${esc(E.hookTitle || E.fn)}</span>
        <span class="chip nowrap" id="ed-header-dur-badge">${Math.round(E.duration)}s</span>
      </div>
      <button class="btn-remake" id="ed-remake-btn"><span>Save & Re-Make</span></button>
    </div>

    <div class="studio-body">
      <!-- LEFT: 9:16 PREVIEW -->
      <div class="studio-preview-pane">
        <div class="studio-preview-tools">
          <button class="btn sm ghost tog on" id="btn-toggle-live-crop" title="Show your crop boxes live (off = the rendered clip)">Live crop</button>
          <button class="btn sm ghost tog on" id="btn-toggle-overlay" title="Show the text you can drag on the preview">Text overlay</button>
        </div>
        <div class="studio-phone-wrap" id="phone-preview-wrap">
          <video id="studio-vert-video" src="${E.verticalMedia}" poster="${E.posterMedia}" playsinline loop muted class="studio-video"></video>
          <canvas id="studio-live-bg" width="270" height="480" class="studio-live-bg"></canvas>
          <canvas id="studio-live-canvas" width="540" height="960" class="studio-live-canvas"></canvas>
          
          <!-- Magnetic snapping guidelines -->
          <div class="snap-guide-v" id="snap-guide-v"></div>
          <div class="snap-guide-h" id="snap-guide-h"></div>

          <!-- Draggable & Resizable Hook Banner Overlay with delete button and 4 corner handles -->
          <div class="draggable-hook-box" id="draggable-hook" style="left:${((E.hookX || 540) / 1080) * 100}%;top:${((E.hookY || 140) / 1920) * 100}%;${E.hookTitle && E.showOverlayBox ? '' : 'display:none'}">
            <button class="hook-del-btn" id="btn-del-hook" title="Delete Hook Banner">✕</button>
            <div class="draggable-hook-text" id="hook-banner-text" style="font-size:${Math.round((E.hookFontSize || 56) * 0.28)}px">
              ${esc(E.hookTitle)}
            </div>
            <div class="hook-corner-hdl hook-hdl-nw" data-hhdl="nw"></div>
            <div class="hook-corner-hdl hook-hdl-ne" data-hhdl="ne"></div>
            <div class="hook-corner-hdl hook-hdl-se" data-hhdl="se"></div>
            <div class="hook-corner-hdl hook-hdl-sw" data-hhdl="sw"></div>
          </div>

          <!-- Draggable interactive caption box with delete button & 4 corner handles -->
          <div class="draggable-caption-box" id="draggable-caption" style="left:50%;top:78%;${E.captionsEnabled ? '' : 'display:none'}">
            <button class="caption-del-btn" id="btn-del-captions" title="Delete Captions">✕</button>
            <div class="caption-emoji-bubble" id="caption-emoji-bubble" style="display:none"></div>
            <div class="draggable-caption-text" id="caption-preview-text" style="font-size:${Math.round(E.fontSize * 0.28)}px">
              ${initialCaptionHtml}
            </div>
            <div class="caption-corner-hdl cap-hdl-nw" data-chdl="nw"></div>
            <div class="caption-corner-hdl cap-hdl-ne" data-chdl="ne"></div>
            <div class="caption-corner-hdl cap-hdl-se" data-chdl="se"></div>
            <div class="caption-corner-hdl cap-hdl-sw" data-chdl="sw"></div>
          </div>

          <div class="caption-pos-chip" id="caption-pos-chip">
            Caption: X 540 | Y 1500
          </div>
        </div>

        <div class="studio-player-bar">
          <button class="btn sm" id="ed-play-toggle">⏸ Pause</button>
          <span class="mono small muted" id="ed-time-display">${fmt(E.start)} / ${fmt(E.end)}</span>
          <button class="btn sm ghost" id="ed-mute-toggle">Unmute</button>
        </div>
      </div>

      <!-- RIGHT: TOOLS IN TABS -->
      <div class="studio-controls-pane">
        <div id="ed-remake-progress-card" class="ed-remake-progress-banner" style="display:none">
          <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
            <div class="row" style="gap:8px;align-items:center">
              <div class="spin" style="width:15px;height:15px;border-width:2px;border-top-color:var(--ac)"></div>
              <span id="ed-remake-status-txt" style="font-weight:700;color:var(--tx);font-size:13px">Rendering vertical clip on NVENC GPU...</span>
            </div>
            <div class="row" style="gap:10px;align-items:center">
              <span id="ed-remake-elapsed-txt" class="mono small muted">Elapsed: 0s</span>
              <span id="ed-remake-pct-badge" class="chip ac" style="font-weight:800;font-size:12px">0%</span>
            </div>
          </div>
          <div class="ed-progress-track">
            <div id="ed-remake-progress-bar" class="ed-progress-fill" style="width:0%"></div>
          </div>
        </div>

        <div class="studio-tabs" id="ed-tabs" role="tablist">
          <button class="on" data-tab="crop">Layout & crop</button>
          <button data-tab="captions">Captions</button>
          <button data-tab="hook">Big text</button>
          <button data-tab="post">Post text</button>
        </div>

        <!-- TAB: LAYOUT & CROP -->
        <div class="studio-tab-panel on" data-panel="crop">
          <div class="row wrap" style="justify-content:space-between;gap:8px">
            <div class="seg acc" id="ed-layout-seg">
              ${[["split", "Cam + game"], ["gameplay", "Full frame"], ["irl", "Follow person"], ["face", "Cam only"]].map(([v, l]) => `<button data-v="${v}" class="${E.layout === v ? 'on' : ''}">${l}</button>`).join("")}
            </div>
            <div class="row" style="gap:6px">
              <button class="btn sm ghost" id="btn-add-cam">+ Cam box</button>
              <button class="btn sm ghost" id="btn-add-game">+ Game box</button>
              <button class="btn sm ghost" id="btn-toggle-crop-grid" title="Show/hide the guide lines">Grid</button>
              <button class="btn sm ghost" id="btn-reset-crop" title="Go back to the automatic boxes">↺ Auto</button>
            </div>
          </div>
          <div class="crop-canvas-wrap" id="crop-canvas-wrap">
            <video id="crop-source-player" src="${E.roughMedia}" playsinline muted loop class="crop-source-video"></video>
            
            <!-- Alignment Grid Overlay (Rule-of-Thirds & Center Crosshairs) -->
            <div class="crop-grid-overlay" id="crop-grid-overlay">
              <div class="crop-grid-v1"></div>
              <div class="crop-grid-v2"></div>
              <div class="crop-grid-h1"></div>
              <div class="crop-grid-h2"></div>
              <div class="crop-grid-center-v"></div>
              <div class="crop-grid-center-h"></div>
              <div class="crop-grid-center-cross"></div>
            </div>

            <!-- Dynamic Magnetic Snapping Guides for Polygons -->
            <div class="crop-snap-guide-v" id="crop-snap-guide-v"></div>
            <div class="crop-snap-guide-h" id="crop-snap-guide-h"></div>

            <!-- Cyan Facecam Box -->
            <div class="crop-box facecam" id="crop-box-facecam">
              <span class="crop-box-badge">Facecam</span>
              <button class="crop-box-del" id="btn-del-cam-box" title="Delete Facecam Box">✕</button>
              <div class="crop-hdl crop-hdl-nw" data-hdl="nw"></div>
              <div class="crop-hdl crop-hdl-ne" data-hdl="ne"></div>
              <div class="crop-hdl crop-hdl-se" data-hdl="se"></div>
              <div class="crop-hdl crop-hdl-sw" data-hdl="sw"></div>
            </div>

            <!-- Neon Green Gameplay Box -->
            <div class="crop-box gameplay" id="crop-box-gameplay">
              <span class="crop-box-badge">Gameplay / Main</span>
              <button class="crop-box-del" id="btn-del-game-box" title="Delete Gameplay Box">✕</button>
              <div class="crop-hdl crop-hdl-nw" data-hdl="nw"></div>
              <div class="crop-hdl crop-hdl-ne" data-hdl="ne"></div>
              <div class="crop-hdl crop-hdl-se" data-hdl="se"></div>
              <div class="crop-hdl crop-hdl-sw" data-hdl="sw"></div>
            </div>
          </div>

          <div class="small muted" id="ed-layout-note" style="display:${E.layout === 'irl' ? 'block' : 'none'}">Follow person: the person is found and followed automatically when the clip is made, so there are no boxes to draw. The preview shows the middle of the frame.</div>
          <div class="row wrap" style="gap:6px;align-items:center">
            <span class="small muted">Boxes:</span>
            <div id="active-polygons-list" class="row wrap" style="gap:6px"></div>
          </div>
        </div>

        <!-- TAB: CAPTIONS -->
        <div class="studio-tab-panel" data-panel="captions">
          <div class="row wrap" style="gap:14px;align-items:center">
            <label class="row small" style="margin:0;cursor:pointer">
              <span class="switch"><input type="checkbox" id="ed-captions-toggle" ${E.captionsEnabled ? 'checked' : ''}><span></span></span>
              <span>Show captions</span>
            </label>
            <label class="row small" style="margin:0;cursor:pointer" title="Soft glow behind the word being spoken">
              <span class="switch"><input type="checkbox" id="ed-glow-toggle" ${E.captionGlow !== false ? 'checked' : ''}><span></span></span>
              <span>Glow</span>
            </label>
            <button class="btn sm ghost danger" id="btn-sec-del-captions" style="margin-left:auto">Remove captions</button>
          </div>
          <div class="studio-form-grid">
            <div class="col">
              <span class="lbl">Style</span>
              <select id="ed-preset-select">
                <option value="classic_yellow" ${E.preset === 'classic_yellow' ? 'selected' : ''}>Classic yellow</option>
                <option value="clean_white" ${E.preset === 'clean_white' ? 'selected' : ''}>Clean white</option>
                <option value="cyber_cyan" ${E.preset === 'cyber_cyan' ? 'selected' : ''}>Cyan</option>
                <option value="neon_green" ${E.preset === 'neon_green' ? 'selected' : ''}>Neon green</option>
                <option value="bounce" ${E.preset === 'bounce' ? 'selected' : ''}>Bounce (karaoke)</option>
              </select>
            </div>
            <div class="col">
              <span class="lbl">Size <span id="ed-fontsize-val" class="mono muted">${E.fontSize}px</span></span>
              <input type="range" id="ed-fontsize-range" min="40" max="95" value="${E.fontSize}">
            </div>
            <div class="col">
              <span class="lbl">Position</span>
              <div class="seg">
                <button id="btn-snap-top">Top</button>
                <button id="btn-snap-center">Middle</button>
                <button id="btn-snap-bottom">Bottom</button>
              </div>
            </div>
          </div>
          <div class="small muted">Tip: drag the caption on the preview to place it anywhere.</div>
        </div>

        <!-- TAB: BIG TEXT -->
        <div class="studio-tab-panel" data-panel="hook">
          <div class="row" style="gap:8px">
            <input type="text" id="ed-hook-input" placeholder="Big text at the top, e.g. WHAT IS HE DOING?!" value="${esc(E.hookTitle)}" style="flex:1">
            <button class="btn ghost sm" id="btn-clear-hook">Clear</button>
            <button class="btn sm ghost danger" id="btn-sec-del-hook">Remove</button>
          </div>
          <div class="studio-form-grid">
            <div class="col">
              <span class="lbl">Size <span id="ed-hook-fontsize-val" class="mono muted">${E.hookFontSize || 56}px</span></span>
              <input type="range" id="ed-hook-fontsize-range" min="32" max="96" value="${E.hookFontSize || 56}">
            </div>
            <div class="col">
              <span class="lbl">Position</span>
              <div class="seg">
                <button id="btn-hook-snap-top">Top</button>
                <button id="btn-hook-snap-center">Middle</button>
                <button id="btn-hook-snap-bottom">Bottom</button>
              </div>
            </div>
          </div>
        </div>

        <!-- TAB: POST TEXT -->
        <div class="studio-tab-panel" data-panel="post">
          <div class="row" style="justify-content:space-between;align-items:center">
            <span class="small muted">Title, description and tags used when you post or schedule this clip.</span>
            <button class="btn sm pri" id="ed-ai-write-btn">Write again with AI</button>
          </div>
          <div class="col" style="gap:4px">
            <span class="lbl">Title</span>
            <input type="text" id="ed-post-title" value="${esc(E.title)}" placeholder="Clip title">
          </div>
          <div class="col" style="gap:4px">
            <span class="lbl">Description</span>
            <textarea id="ed-post-desc" rows="3" placeholder="Description">${esc(E.description)}</textarea>
          </div>
          <div class="col" style="gap:4px">
            <span class="lbl">Hashtags</span>
            <input type="text" id="ed-post-tags" value="${esc(E.hashtags)}" placeholder="#shorts #gaming">
          </div>
        </div>
      </div>

      <!-- BOTTOM: TIMELINE (always visible) -->
      <div class="studio-timeline">
        <div class="studio-tl-bar">
          <span class="studio-tl-title">Trim</span>
          <span class="chip ok" id="ed-trim-duration-badge">${E.duration.toFixed(1)}s</span>
          <div class="row tl-grp">
            <span class="lbl">Start</span>
            <button class="btn sm ghost" id="btn-start-minus" title="0.5 s earlier">−</button>
            <input type="text" id="inp-start-sec" class="mono time-inp" value="${fmt(E.start)}" title="Type a time like 31:55 or 1915.5">
            <button class="btn sm ghost" id="btn-start-plus" title="0.5 s later">+</button>
          </div>
          <div class="row tl-grp">
            <span class="lbl">End</span>
            <button class="btn sm ghost" id="btn-end-minus" title="0.5 s earlier">−</button>
            <input type="text" id="inp-end-sec" class="mono time-inp" value="${fmt(E.end)}" title="Type a time like 32:56 or 1976">
            <button class="btn sm ghost" id="btn-end-plus" title="0.5 s later">+</button>
          </div>
          <button class="btn sm pri" id="btn-preview-range" style="display:none" title="Load the footage of the new start/end so you can see it before re-making">▶ Preview new range</button>
          <span class="tl-sp"></span>
          <button class="btn sm ghost" id="btn-reset-range" title="Back to the original clip and a 5 min window each side">↺ Reset</button>
        </div>

        <div class="filmstrip-bar-wrap" id="filmstrip-bar-wrap">
          <div class="filmstrip-thumbs" id="filmstrip-thumbs"></div>
          <div class="trim-dim-overlay" id="trim-dim-left"></div>
          <div class="trim-region-highlight" id="trim-highlight"></div>
          <div class="trim-dim-overlay" id="trim-dim-right"></div>
          <div class="trim-drag-handle" id="trim-handle-start" title="Drag to change the start"></div>
          <div class="trim-drag-handle" id="trim-handle-end" title="Drag to change the end"></div>
          <div class="trim-cur-playhead" id="trim-playhead" title="Drag to scrub">
            <div class="playhead-needle-head"></div>
            <div class="playhead-time-bubble" id="playhead-time-bubble">${fmt(E.start)}</div>
          </div>
        </div>
        <div class="row tl-foot">
          <div class="row" style="gap:8px;align-items:center;flex-wrap:nowrap">
            <button class="btn sm ext-btn" id="btn-grow-left" title="Show 1 more minute before the clip">+1 min</button>
            <span class="small muted mono" id="ed-span-info"></span>
          </div>
          <span class="small muted" id="ed-filmstrip-note" style="display:none"></span>
          <div class="row" style="gap:8px;align-items:center;flex-wrap:nowrap">
            <span class="small muted mono" id="ed-active-range-txt"></span>
            <button class="btn sm ext-btn" id="btn-grow-right" title="Show 1 more minute after the clip">+1 min</button>
          </div>
        </div>
      </div>
    </div>
  </div>`;

  document.body.appendChild(modal);

  // Initialize interactive submodules
  initEditorPlayback(E, modal);
  initCaptionDragAndSnap(E, modal);
  initCropZonesEditor(E, modal);
  initTimelineTrimScrubber(E, modal);
  initHookAndPostEditor(E, modal);
  initRemakeExecution(E, modal);

  // Tabs (the crop tab's boxes are measured from the screen, so redraw them when it shows)
  $$("#ed-tabs button", modal).forEach(b => b.onclick = () => {
    $$("#ed-tabs button", modal).forEach(x => x.classList.toggle("on", x === b));
    $$(".studio-tab-panel", modal).forEach(pn => pn.classList.toggle("on", pn.dataset.panel === b.dataset.tab));
    if (b.dataset.tab === "crop" && E.renderBoxes) requestAnimationFrame(() => E.renderBoxes());
  });

  // What the user can change, to warn before closing with unsaved edits
  const snapshot = () => JSON.stringify([E.start, E.end, E.layout, E.facecamBox, E.gameplayBox, E.showFacecam,
    E.showGameplay, E.preset, E.captionsEnabled, E.captionGlow, E.captionX, E.captionY, E.fontSize,
    E.hookTitle, E.hookX, E.hookY, E.hookFontSize,
    ($("#ed-post-title", modal) || {}).value, ($("#ed-post-desc", modal) || {}).value, ($("#ed-post-tags", modal) || {}).value]);
  E.savedState = snapshot();
  E.markSaved = () => { E.savedState = snapshot(); };

  // Close actions
  const closeModal = () => {
    const v1 = $("#studio-vert-video", modal);
    const v2 = $("#crop-source-player", modal);
    if (v1) v1.pause();
    if (v2) v2.pause();
    try { E.abort.abort(); } catch (err) { /* ignore */ }
    modal.remove();
  };
  const askClose = () => {
    if (E.isRemaking) { toast("Wait for the re-make to finish"); return; }
    if (snapshot() !== E.savedState && !confirm("You have changes that are not saved. Close anyway?")) return;
    closeModal();
  };
  $("#ed-close-btn", modal).onclick = askClose;
  // (clicking outside the editor no longer closes it: too easy to lose edits by accident)
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const tag = (document.activeElement && document.activeElement.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") { document.activeElement.blur(); return; }
    askClose();
  }, { signal: E.abort.signal });
}

/* --- Submodule 1: Playback Controls & Transcript Sync --- */
function initEditorPlayback(E, modal) {
  const vVert = $("#studio-vert-video", modal);
  const vSrc = $("#crop-source-player", modal);
  const playBtn = $("#ed-play-toggle", modal);
  const muteBtn = $("#ed-mute-toggle", modal);
  const timeDisp = $("#ed-time-display", modal);
  const capText = $("#caption-preview-text", modal);
  const emojiBubble = $("#caption-emoji-bubble", modal);

  // ONE clock drives the editor. With Live Crop on, the picture you see is drawn from the
  // source video, so the source is the clock and the hidden rendered clip stays paused (it
  // used to play too, and the two decoders kept re-seeking each other: that was the lag).
  // With Live Crop off you watch the rendered clip, so it is the clock and the source follows.
  const master = () => (E.isLiveCropActive !== false && vSrc) ? vSrc : vVert;
  const follower = () => (master() === vSrc ? vVert : vSrc);
  E.getTime = () => (master() ? (master().currentTime || 0) : 0);
  E.seekTo = (t) => {
    const m = master();
    if (!m) return;
    m.currentTime = Math.max(0, t);
    const f = follower();
    if (f) { try { f.currentTime = m.currentTime; } catch (e) {} }
  };

  const updatePlayBtn = () => {
    const m = master();
    if (playBtn && m) playBtn.textContent = m.paused ? "▶ Play" : "⏸ Pause";
  };

  const togglePlayback = async () => {
    const m = master();
    if (!m) return;
    try {
      if (m.paused) {
        if (m === vVert && vSrc) {
          // the source panel follows along when you watch the rendered clip
          vSrc.muted = true;
          if (Math.abs(vSrc.currentTime - vVert.currentTime) > 0.1) vSrc.currentTime = vVert.currentTime;
          vSrc.play().catch(() => {});
        }
        await m.play();
      } else {
        m.pause();
        const f = follower();
        if (f && !f.paused) f.pause();
      }
    } catch (err) {
      console.warn("Playback error:", err);
      m.muted = true;
      try { await m.play(); } catch (e2) {}
    }
    updatePlayBtn();
    if (typeof E.renderLivePreview === "function") E.renderLivePreview();
  };
  E.togglePlayback = togglePlayback;

  // Called when Live Crop is switched on/off: hand the clock over without a jump
  E.switchClock = (wasLive) => {
    const oldM = (wasLive !== false && vSrc) ? vSrc : vVert;
    const newM = master();
    if (!oldM || !newM || oldM === newM) { updatePlayBtn(); return; }
    const playing = !oldM.paused;
    const t = oldM.currentTime || 0;
    oldM.pause();
    newM.currentTime = t;
    if (newM === vVert && vSrc) { vSrc.currentTime = t; if (playing) vSrc.play().catch(() => {}); }
    if (playing) newM.play().catch(() => {});
    updatePlayBtn();
  };

  if (playBtn) playBtn.onclick = (e) => { e.stopPropagation(); togglePlayback(); };
  for (const v of [vVert, vSrc]) {
    if (!v) continue;
    v.onclick = (e) => { e.stopPropagation(); togglePlayback(); };
    v.addEventListener("play", updatePlayBtn);
    v.addEventListener("pause", updatePlayBtn);
    v.addEventListener("playing", updatePlayBtn);
  }

  if (muteBtn) {
    muteBtn.onclick = (e) => {
      e.stopPropagation();
      // sound always comes from the rendered clip when it is the clock, else from the source
      const m = master();
      m.muted = !m.muted;
      const f = follower();
      if (f) f.muted = true;
      muteBtn.textContent = m.muted ? "Unmute" : "Mute";
    };
  }

  // Sync compact 2-4 word dialogue cards & karaoke word-by-word animation with playback in real-time
  let activeCardIndex = -1;

  const renderCaptionForTime = (t, forceRebuild = false) => {
    if (!capText) return;
    if (E.isInteractingWithCaption) return;

    const cards = E.timedCaptions || [];
    if (cards.length === 0) return;

    let curCardIdx = cards.findIndex(c => t >= c.start && t <= c.end);
    if (curCardIdx === -1) {
      const prevIdx = cards.reduce((acc, c, idx) => (c.end <= t ? idx : acc), -1);
      if (prevIdx !== -1 && (t - cards[prevIdx].end) < 0.45) {
        curCardIdx = prevIdx;
      }
    }

    if (curCardIdx !== -1) {
      const active = cards[curCardIdx];
      if (forceRebuild || activeCardIndex !== curCardIdx) {
        activeCardIndex = curCardIdx;
        capText.innerHTML = (active.words || []).map((w, wi) => 
          `<span class="cap-word unspoken" data-wi="${wi}">${esc(w.text)}</span>`
        ).join(" ");
      }

      const spans = capText.querySelectorAll(".cap-word");
      for (let wi = 0; wi < (active.words || []).length; wi++) {
        const w = active.words[wi];
        const span = spans[wi];
        if (!span) continue;

        if (t < w.start) {
          if (!span.classList.contains("unspoken")) {
            span.className = "cap-word unspoken";
          }
        } else if (t >= w.start && t < w.end) {
          if (!span.classList.contains("speaking")) {
            span.className = "cap-word speaking";
          }
        } else {
          if (!span.classList.contains("spoken")) {
            span.className = "cap-word spoken";
          }
        }
      }
    }
  };

  E.renderCaptionForTime = renderCaptionForTime;

  // Render & playhead loop, driven by the master clock only
  let rafSyncId = null;
  const tick = (m) => {
    const t = m.currentTime || 0;
    if (m === vVert && vSrc && !vSrc.paused) {
      // the follower may lag a little; only jump when it is clearly off (no seek storms)
      const drift = vSrc.currentTime - t;
      if (Math.abs(drift) > 0.75) vSrc.currentTime = t;
    }
    if (E.isLiveCropActive !== false && typeof E.renderLivePreview === "function") E.renderLivePreview();
    if (typeof E.updatePlayhead === "function") E.updatePlayhead(E.mediaStart + t);
    renderCaptionForTime(t + (E.captionShift || 0));
  };
  const syncLoop = () => {
    const m = master();
    if (m && !m.paused && !m.ended) {
      tick(m);
      rafSyncId = requestAnimationFrame(syncLoop);
    } else {
      rafSyncId = null;
    }
  };
  const startSyncLoop = () => { if (!rafSyncId) rafSyncId = requestAnimationFrame(syncLoop); };
  const stopSyncLoop = () => {
    if (rafSyncId) { cancelAnimationFrame(rafSyncId); rafSyncId = null; }
    const m = master();
    if (m) tick(m);
  };

  const isMaster = (ev) => ev.target === master();
  for (const v of [vVert, vSrc]) {
    if (!v) continue;
    v.addEventListener("play", (ev) => { if (isMaster(ev)) startSyncLoop(); });
    v.addEventListener("playing", (ev) => { if (isMaster(ev)) startSyncLoop(); });
    v.addEventListener("pause", (ev) => {
      if (!isMaster(ev)) return;
      stopSyncLoop();
      const f = follower();
      if (f && !f.paused) f.pause();
      updatePlayBtn();
    });
    v.addEventListener("timeupdate", (ev) => {
      if (!isMaster(ev)) return;
      const t = v.currentTime || 0;
      if (timeDisp) timeDisp.textContent = `${fmt(E.mediaStart + t)} / ${fmt(E.mediaEnd)}`;
      if (!rafSyncId) tick(v);
      if (emojiBubble) {
        let emo = null;
        if (E.emojiEvents && E.emojiEvents.length > 0) {
          const ev2 = E.emojiEvents.find(e => t >= e.start && t <= e.end);
          if (ev2 && ev2.emoji) emo = ev2.emoji;
        }
        if (!emo && capText && capText.textContent) emo = detectEmojiForText(capText.textContent);
        if (emo) {
          if (emojiBubble.textContent !== emo || emojiBubble.style.display === "none") {
            emojiBubble.textContent = emo;
            emojiBubble.style.display = "block";
          }
        } else {
          emojiBubble.style.display = "none";
        }
      }
    });
    v.addEventListener("seeking", (ev) => {
      if (!isMaster(ev)) return;
      activeCardIndex = -1;
      renderCaptionForTime(v.currentTime || 0, true);
      const f = follower();
      if (f && Math.abs(f.currentTime - v.currentTime) > 0.1) { try { f.currentTime = v.currentTime; } catch (e) {} }
    });
    v.addEventListener("seeked", (ev) => { if (isMaster(ev)) tick(v); });
    v.addEventListener("loadeddata", () => { if (typeof E.renderLivePreview === "function") E.renderLivePreview(); });
    v.addEventListener("ended", (ev) => {
      if (!isMaster(ev)) return;
      activeCardIndex = -1;
      renderCaptionForTime(0, true);
      if (typeof E.updatePlayhead === "function") E.updatePlayhead(E.mediaStart);
    });
  }

  // Start muted autoplay on the clock only
  if (vVert) vVert.muted = true;
  if (vSrc) vSrc.muted = true;
  const m0 = master();
  if (m0) {
    if (m0 !== vVert && vVert) vVert.pause();
    m0.play().then(() => {
      if (m0 === vVert && vSrc) { vSrc.currentTime = vVert.currentTime; vSrc.play().catch(() => {}); }
      startSyncLoop();
      updatePlayBtn();
    }).catch(() => updatePlayBtn());
  }
}

/* --- Submodule 2: Draggable Captions with Magnetic Snapping Grid & Deletion --- */
function initCaptionDragAndSnap(E, modal) {
  const phone = $("#phone-preview-wrap", modal);
  const capBox = $("#draggable-caption", modal);
  const capText = $("#caption-preview-text", modal);
  const guideV = $("#snap-guide-v", modal);
  const guideH = $("#snap-guide-h", modal);
  const posChip = $("#caption-pos-chip", modal);
  const togBtn = $("#btn-toggle-overlay", modal);
  const capToggle = $("#ed-captions-toggle", modal);
  const fontRange = $("#ed-fontsize-range", modal);
  const fontVal = $("#ed-fontsize-val", modal);

  const phoneW = 290, phoneH = 515;
  const sx = phoneW / 1080, sy = phoneH / 1920;

  // Asynchronously fetch exact ASS dialogue lines & emoji events from server if available
  E.reloadCaptions = () => {
  if (E.clip && E.clip.ass_path) {
    fetch(media(E.clip.ass_path, Date.now()))
      .then(res => res.text())
      .then(assContent => {
        const parsed = parseAssCaptions(assContent);
        if (parsed && parsed.length > 0) {
          E.timedCaptions = parsed;
          if (parsed[0].pos) {
            E.captionX = parsed[0].pos.x;
            E.captionY = parsed[0].pos.y;
            updateCapDisplay();
          }
          if (typeof E.renderCaptionForTime === "function") {
            E.renderCaptionForTime(E.getTime ? E.getTime() : 0, true);
          }
        }
      })
      .catch(() => {});

    const emojiPath = E.clip.ass_path.replace(/\.ass$/, ".emoji.json");
    fetch(media(emojiPath, Date.now()))
      .then(res => res.json())
      .then(events => {
        if (Array.isArray(events) && events.length > 0) {
          E.emojiEvents = events;
          const emojiBubble = $("#caption-emoji-bubble", modal);
          const firstEv = events.find(e => 0 >= e.start && 0 <= e.end) || events[0];
          if (firstEv && firstEv.emoji && emojiBubble) {
            emojiBubble.textContent = firstEv.emoji;
            emojiBubble.style.display = "block";
          }
        }
      })
      .catch(() => {});
  }
  };
  E.reloadCaptions();

  const updateCapDisplay = (isSnapped = false) => {
    const px = E.captionX * sx;
    const py = E.captionY * sy;
    capBox.style.left = `${px}px`;
    capBox.style.top = `${py}px`;
    posChip.textContent = `Caption: X ${Math.round(E.captionX)} | Y ${Math.round(E.captionY)} ${isSnapped ? 'SNAPPED' : ''}`;
  };

  const applyPresetStyle = (pName) => {
    E.preset = pName;
    capText.style.paintOrder = "stroke fill";
    if (pName === "clean_white") {
      // Crisp minimal diamond white with soft frosty lunar bloom
      capText.style.setProperty("--cap-highlight", "#FFFFFF");
      capText.style.setProperty("--cap-base-color", "#94A3B8");
      capText.style.setProperty("--cap-stroke-color", "#0A0D14");
      capText.style.setProperty("--cap-stroke-width", "3.2px");
      capText.style.setProperty("--cap-glow-1", "rgba(255, 255, 255, 0.85)");
      capText.style.setProperty("--cap-glow-2", "rgba(255, 255, 255, 0.5)");
    } else if (pName === "cyber_cyan") {
      // High-tech electric cyan / neon aqua bloom
      capText.style.setProperty("--cap-highlight", "#00F2FF");
      capText.style.setProperty("--cap-base-color", "#FFFFFF");
      capText.style.setProperty("--cap-stroke-color", "#040D18");
      capText.style.setProperty("--cap-stroke-width", "3.5px");
      capText.style.setProperty("--cap-glow-1", "rgba(0, 242, 255, 0.9)");
      capText.style.setProperty("--cap-glow-2", "rgba(0, 170, 255, 0.65)");
    } else if (pName === "neon_green") {
      // Toxic lime / radioactive green bloom
      capText.style.setProperty("--cap-highlight", "#00FF66");
      capText.style.setProperty("--cap-base-color", "#FFFFFF");
      capText.style.setProperty("--cap-stroke-color", "#021206");
      capText.style.setProperty("--cap-stroke-width", "3.5px");
      capText.style.setProperty("--cap-glow-1", "rgba(0, 255, 102, 0.9)");
      capText.style.setProperty("--cap-glow-2", "rgba(20, 200, 70, 0.65)");
    } else if (pName === "bounce") {
      // Electric hot magenta / hyper pop violet
      capText.style.setProperty("--cap-highlight", "#FF2A85");
      capText.style.setProperty("--cap-base-color", "#FFFFFF");
      capText.style.setProperty("--cap-stroke-color", "#150009");
      capText.style.setProperty("--cap-stroke-width", "3.5px");
      capText.style.setProperty("--cap-glow-1", "rgba(255, 42, 133, 0.9)");
      capText.style.setProperty("--cap-glow-2", "rgba(255, 0, 110, 0.65)");
    } else {
      // Classic Yellow: High-impact sunburst gold / warm amber glow
      capText.style.setProperty("--cap-highlight", "#FFE600");
      capText.style.setProperty("--cap-base-color", "#FFFFFF");
      capText.style.setProperty("--cap-stroke-color", "#000000");
      capText.style.setProperty("--cap-stroke-width", "3.5px");
      capText.style.setProperty("--cap-glow-1", "rgba(255, 230, 0, 0.85)");
      capText.style.setProperty("--cap-glow-2", "rgba(255, 180, 0, 0.6)");
    }

    if (capBox) {
      capBox.classList.toggle("no-glow", !E.captionGlow);
    }
  };
  applyPresetStyle(E.preset);
  updateCapDisplay();

  // Caption glow toggle
  const glowToggle = $("#ed-glow-toggle", modal);
  if (glowToggle) {
    glowToggle.checked = E.captionGlow !== false;
    glowToggle.onchange = () => {
      E.captionGlow = glowToggle.checked;
      if (capBox) capBox.classList.toggle("no-glow", !E.captionGlow);
      toast(E.captionGlow ? `Text glow enabled (${E.preset})` : "Text glow disabled (clean solid outline)");
    };
  }

  // Overlay visibility toggle
  togBtn.onclick = () => {
    E.showOverlayBox = !E.showOverlayBox;
    togBtn.classList.toggle("on", !!E.showOverlayBox);
    capBox.style.display = (E.showOverlayBox && E.captionsEnabled) ? "block" : "none";
    const hookBox = $("#draggable-hook", modal);
    if (hookBox) hookBox.style.display = (E.showOverlayBox && E.hookTitle) ? "block" : "none";
    posChip.style.display = E.showOverlayBox ? "block" : "none";
  };

  // Caption deletion actions
  const deleteCaptions = () => {
    E.captionsEnabled = false;
    capBox.style.display = "none";
    if (capToggle) capToggle.checked = false;
    toast("Captions deleted. Re-make will render clean vertical video without burned subtitles.");
  };
  const btnDelCap = $("#btn-del-captions", modal);
  if (btnDelCap) {
    btnDelCap.onpointerdown = (e) => { e.stopPropagation(); };
    btnDelCap.onclick = (e) => { e.stopPropagation(); deleteCaptions(); };
  }
  $("#btn-sec-del-captions", modal).onclick = deleteCaptions;

  capToggle.onchange = (e) => {
    E.captionsEnabled = e.target.checked;
    capBox.style.display = (E.captionsEnabled && E.showOverlayBox) ? "block" : "none";
    if (!E.captionsEnabled) toast("Captions turned off for re-make");
  };

  // Dragging logic with magnetic snapping & stable text
  let dragging = false, resizing = false, hdlType = "";
  let startPtrX = 0, startPtrY = 0, startCapX = E.captionX, startCapY = E.captionY, startFontSize = E.fontSize;

  capBox.onpointerdown = (e) => {
    if (e.target.closest("#btn-del-captions")) return;
    const chdl = e.target.dataset.chdl;
    e.preventDefault();
    e.stopPropagation();
    E.isInteractingWithCaption = true;
    startPtrX = e.clientX;
    startPtrY = e.clientY;
    startCapX = E.captionX;
    startCapY = E.captionY;
    startFontSize = E.fontSize;
    if (chdl) {
      resizing = true;
      hdlType = chdl;
    } else {
      dragging = true;
      capBox.classList.add("dragging");
    }
    if (!E.isLiveCropActive) {
      E.isLiveCropActive = true;
      if (E.switchClock) E.switchClock(false);
      const btnToggleLiveCrop = $("#btn-toggle-live-crop", modal);
      if (btnToggleLiveCrop) {
        btnToggleLiveCrop.classList.add("on");
      }
      const liveCanvas = $("#studio-live-canvas", modal);
      if (liveCanvas) liveCanvas.style.display = "block";
      const liveBg = $("#studio-live-bg", modal);
      if (liveBg) liveBg.style.display = "block";
      if (typeof E.renderLivePreview === "function") E.renderLivePreview();
    }
    capBox.setPointerCapture(e.pointerId);
  };

  capBox.onpointermove = (e) => {
    if (resizing) {
      const dx = (e.clientX - startPtrX) / sx;
      const dy = (e.clientY - startPtrY) / sy;
      let factor = 0;
      if (hdlType === "se") {
        factor = (dx + dy) * 0.15;
      } else if (hdlType === "sw") {
        factor = (-dx + dy) * 0.15;
      } else if (hdlType === "ne") {
        factor = (dx - dy) * 0.15;
      } else if (hdlType === "nw") {
        factor = (-dx - dy) * 0.15;
      }
      const newSize = Math.max(36, Math.min(100, Math.round(startFontSize + factor)));
      E.fontSize = newSize;
      fontRange.value = newSize;
      fontVal.textContent = `${newSize}px`;
      capText.style.fontSize = `${Math.round(newSize * 0.28)}px`;
      return;
    }
    if (!dragging) return;
    const dx = (e.clientX - startPtrX) / sx;
    const dy = (e.clientY - startPtrY) / sy;
    let targetX = Math.max(140, Math.min(940, startCapX + dx));
    let targetY = Math.max(160, Math.min(1780, startCapY + dy));

    let snappedV = false, snappedH = false;

    // Magnetic snap to vertical center (X = 540)
    if (Math.abs(targetX - 540) < 32) {
      targetX = 540;
      snappedV = true;
      guideV.style.left = `${540 * sx}px`;
      guideV.style.display = "block";
    } else {
      guideV.style.display = "none";
    }

    // Magnetic snap to horizontal reference planes
    const snapYTargets = [420, 960, 1500]; // Upper safe, Center, Safe bottom
    for (const syTarget of snapYTargets) {
      if (Math.abs(targetY - syTarget) < 28) {
        targetY = syTarget;
        snappedH = true;
        guideH.style.top = `${syTarget * sy}px`;
        guideH.style.display = "block";
        break;
      }
    }
    if (!snappedH) guideH.style.display = "none";

    E.captionX = targetX;
    E.captionY = targetY;
    updateCapDisplay(snappedV || snappedH);
  };

  const endDrag = (e) => {
    dragging = false;
    resizing = false;
    E.isInteractingWithCaption = false;
    capBox.classList.remove("dragging");
    guideV.style.display = "none";
    guideH.style.display = "none";
    try { capBox.releasePointerCapture(e.pointerId); } catch(err){}
    updateCapDisplay(false);
    if (typeof E.renderCaptionForTime === "function") {
      E.renderCaptionForTime(E.getTime ? E.getTime() : 0, true);
    }
  };
  capBox.onpointerup = endDrag;
  capBox.onpointercancel = endDrag;

  // Font size slider
  fontRange.oninput = () => {
    E.fontSize = parseInt(fontRange.value, 10);
    fontVal.textContent = `${E.fontSize}px`;
    capText.style.fontSize = `${Math.round(E.fontSize * 0.28)}px`;
  };

  // Presets select
  $("#ed-preset-select", modal).onchange = (e) => {
    applyPresetStyle(e.target.value);
  };

  // Quick snap buttons
  $("#btn-snap-top", modal).onclick = () => {
    E.captionX = 540;
    // split: on the line between the cam and the game (where the renderer puts it)
    E.captionY = (E.layout === "split") ? (E.topBand || 192) + (E.camH || 640) : 480;
    updateCapDisplay();
  };
  $("#btn-snap-center", modal).onclick = () => {
    E.captionX = 540;
    E.captionY = 960;
    updateCapDisplay();
  };
  $("#btn-snap-bottom", modal).onclick = () => {
    E.captionX = 540;
    E.captionY = 1500;
    updateCapDisplay();
  };
}

/* --- Submodule 3: 16:9 Source & Interactive Crop Bounding Boxes (Polygons) --- */
function initCropZonesEditor(E, modal) {
  const canvasWrap = $("#crop-canvas-wrap", modal);
  const vSrc = $("#crop-source-player", modal);
  const camBox = $("#crop-box-facecam", modal);
  const gameBox = $("#crop-box-gameplay", modal);
  const polyList = $("#active-polygons-list", modal);
  const gridOverlay = $("#crop-grid-overlay", modal);
  const cropSnapV = $("#crop-snap-guide-v", modal);
  const cropSnapH = $("#crop-snap-guide-h", modal);
  const btnToggleGrid = $("#btn-toggle-crop-grid", modal);
  const liveCanvas = $("#studio-live-canvas", modal);
  const liveBg = $("#studio-live-bg", modal);
  let liveCtx = liveCanvas ? liveCanvas.getContext("2d") : null;
  let bgCtx = liveBg ? liveBg.getContext("2d") : null;
  const btnToggleLiveCrop = $("#btn-toggle-live-crop", modal);

  if (E.isLiveCropActive === undefined) {
    E.isLiveCropActive = true;
  }

  const updateLiveCropButton = () => {
    if (!btnToggleLiveCrop) return;
    btnToggleLiveCrop.classList.toggle("on", !!E.isLiveCropActive);
    if (liveCanvas) liveCanvas.style.display = E.isLiveCropActive ? "block" : "none";
    if (liveBg) liveBg.style.display = E.isLiveCropActive ? "block" : "none";
  };
  updateLiveCropButton();

  if (btnToggleLiveCrop) {
    btnToggleLiveCrop.onclick = () => {
      const wasLive = E.isLiveCropActive !== false;
      E.isLiveCropActive = !wasLive;
      if (E.switchClock) E.switchClock(wasLive);
      updateLiveCropButton();
      E.showOverlayBox = E.isLiveCropActive;
      const togBtn = $("#btn-toggle-overlay", modal);
      if (togBtn) {
        togBtn.classList.toggle("on", !!E.showOverlayBox);
      }
      const capBox = $("#draggable-caption", modal);
      if (capBox) capBox.style.display = (E.showOverlayBox && E.captionsEnabled) ? "block" : "none";
      const hookBox = $("#draggable-hook", modal);
      if (hookBox) hookBox.style.display = (E.showOverlayBox && E.hookTitle) ? "block" : "none";
      const posChip = $("#caption-pos-chip", modal);
      if (posChip) posChip.style.display = E.showOverlayBox ? "block" : "none";
      if (E.isLiveCropActive) {
        renderLivePreview();
      }
      toast(E.isLiveCropActive ? "Live interactive crop preview enabled" : "Showing rendered clip");
    };
  }

  // Draw part of the video so it FILLS the destination, cropping the middle: the same
  // "scale up, then centre-crop" the renderer does, so the preview matches the real clip.
  const drawCover = (ctx, src, sx, sy, sw, sh, dx, dy, dw, dh) => {
    if (sw < 2 || sh < 2 || dw < 2 || dh < 2) return;
    const ar = dw / dh;
    if (sw / sh > ar) { const nw = sh * ar; sx += (sw - nw) / 2; sw = nw; }
    else { const nh = sw / ar; sy += (sh - nh) / 2; sh = nh; }
    try { ctx.drawImage(src, sx, sy, sw, sh, dx, dy, dw, dh); } catch (err) { /* frame not ready */ }
  };

  const renderLivePreview = () => {
    if (!E.isLiveCropActive || !liveCanvas || !liveCtx || !vSrc || vSrc.readyState < 2) return;
    const cw = 540, ch = 960;               // canvas is the 1080x1920 output at half size
    const topPad = Math.round((E.topBand || 192) / 2);
    const camH = Math.round((E.camH || 640) / 2);
    const gameH = ch - topPad - camH;

    // blurred background (GPU CSS blur on a small canvas)
    if (bgCtx && liveBg) {
      try { bgCtx.drawImage(vSrc, 0, 0, 270, 480); liveBg.style.display = "block"; } catch (err) { /* not ready */ }
    }
    liveCtx.clearRect(0, 0, cw, ch);

    if (E.layout === "split") {
      if (E.showFacecam && E.facecamBox) {
        const [cx, cy, cwBox, chBox] = E.facecamBox;
        drawCover(liveCtx, vSrc, cx, cy, cwBox, chBox, 0, topPad, cw, camH);
      }
      // no game box drawn: the renderer picks the game area itself (E.defGame mirrors it)
      const g = (E.showGameplay && E.gameplayBox) || E.defGame;
      if (g) drawCover(liveCtx, vSrc, g[0], g[1], g[2], g[3], 0, topPad + camH, cw, gameH);
    } else if (E.layout === "framed" || E.layout === "gameplay") {
      const fgH = Math.round(cw * (9 / 16));
      const fgY = Math.round((ch - fgH) / 2);
      const g = (E.showGameplay && E.gameplayBox) || [0, 0, E.frameW, E.frameH];
      drawCover(liveCtx, vSrc, g[0], g[1], g[2], g[3], 0, fgY, cw, fgH);
    } else if (E.layout === "face" || E.layout === "irl") {
      const f = (E.showFacecam && E.facecamBox) || [Math.round((E.frameW - E.frameH * 9 / 16) / 2), 0, Math.round(E.frameH * 9 / 16), E.frameH];
      drawCover(liveCtx, vSrc, f[0], f[1], f[2], f[3], 0, 0, cw, ch);
    }
    liveCanvas.style.display = "block";
  };
  E.renderLivePreview = renderLivePreview;

  if (btnToggleGrid && gridOverlay) {
    btnToggleGrid.onclick = () => {
      E.showCropGrid = !E.showCropGrid;
      gridOverlay.style.display = E.showCropGrid ? "block" : "none";
      btnToggleGrid.classList.toggle("on", E.showCropGrid);
    };
  }

  let wrapW = 520, wrapH = 292.5;
  const updateWrapMetrics = () => {
    const rect = canvasWrap.getBoundingClientRect();
    if (rect.width > 50) {
      wrapW = rect.width;
      wrapH = rect.height;
    }
  };
  updateWrapMetrics();
  window.addEventListener("resize", () => { updateWrapMetrics(); renderBoxes(); }, { signal: E.abort.signal });

  vSrc.onloadedmetadata = () => {
    if (vSrc.videoWidth > 100) {
      const realW = vSrc.videoWidth;
      const realH = vSrc.videoHeight;
      if (Math.abs(realW - E.frameW) > 30 || Math.abs(realH - E.frameH) > 30) {
        const rx = realW / E.frameW;
        const ry = realH / E.frameH;
        E.frameW = realW;
        E.frameH = realH;
        if (E.facecamBox) {
          E.facecamBox = [Math.round(E.facecamBox[0] * rx), Math.round(E.facecamBox[1] * ry), Math.round(E.facecamBox[2] * rx), Math.round(E.facecamBox[3] * ry)];
        }
        if (E.gameplayBox) {
          E.gameplayBox = [Math.round(E.gameplayBox[0] * rx), Math.round(E.gameplayBox[1] * ry), Math.round(E.gameplayBox[2] * rx), Math.round(E.gameplayBox[3] * ry)];
        }
        if (E.defGame) {
          E.defGame = [Math.round(E.defGame[0] * rx), Math.round(E.defGame[1] * ry), Math.round(E.defGame[2] * rx), Math.round(E.defGame[3] * ry)];
        }
      }
    }
    renderBoxes();
    renderLivePreview();
  };

  const updatePolygonPills = () => {
    let pills = [];
    if (E.showFacecam && E.facecamBox) {
      pills.push(`<span class="polygon-item-pill facecam">Cam <b class="del-poly" data-del="cam" title="Remove the cam box">✕</b></span>`);
    }
    if (E.showGameplay && E.gameplayBox) {
      pills.push(`<span class="polygon-item-pill gameplay">Game <b class="del-poly" data-del="game" title="Remove the game box">✕</b></span>`);
    } else if (E.layout === "split") {
      pills.push(`<span class="polygon-item-pill auto" title="No game box drawn: the game part is picked automatically (shown dashed)">Game: auto</span>`);
    }
    if (!pills.length) {
      pills.push(`<span class="small muted">None. The whole frame is used.</span>`);
    }
    polyList.innerHTML = pills.join("");

    $$(".del-poly", polyList).forEach(b => b.onclick = (e) => {
      e.stopPropagation();
      const type = b.dataset.del;
      if (type === "cam") deleteCamBox();
      else if (type === "game") deleteGameBox();
    });
  };

  const renderBoxes = () => {
    updateWrapMetrics();
    if (E.layout === "split" && E.showFacecam && E.facecamBox) {
      E.camH = E.camBandFor(E.facecamBox[2], E.facecamBox[3]);
      E.gameH = 1920 - (E.topBand || 192) - E.camH;
    }
    const sx = wrapW / E.frameW;
    const sy = wrapH / E.frameH;

    // Facecam box
    if (E.showFacecam && E.facecamBox) {
      camBox.style.display = "block";
      camBox.style.left = `${E.facecamBox[0] * sx}px`;
      camBox.style.top = `${E.facecamBox[1] * sy}px`;
      camBox.style.width = `${E.facecamBox[2] * sx}px`;
      camBox.style.height = `${E.facecamBox[3] * sy}px`;
    } else {
      camBox.style.display = "none";
    }

    // Auto game area (split with no game box): dashed, just to show what will be used
    let autoBox = $("#crop-box-auto", canvasWrap);
    if (!autoBox) {
      autoBox = document.createElement("div");
      autoBox.id = "crop-box-auto";
      autoBox.className = "crop-box auto";
      autoBox.innerHTML = `<span class="crop-box-badge">Game · auto</span>`;
      canvasWrap.appendChild(autoBox);
    }
    const showAuto = E.layout === "split" && !(E.showGameplay && E.gameplayBox) && E.defGame;
    autoBox.style.display = showAuto ? "block" : "none";
    if (showAuto) {
      autoBox.style.left = `${E.defGame[0] * sx}px`;
      autoBox.style.top = `${E.defGame[1] * sy}px`;
      autoBox.style.width = `${E.defGame[2] * sx}px`;
      autoBox.style.height = `${E.defGame[3] * sy}px`;
    }

    // Gameplay box
    if (E.showGameplay && E.gameplayBox) {
      gameBox.style.display = "block";
      gameBox.style.left = `${E.gameplayBox[0] * sx}px`;
      gameBox.style.top = `${E.gameplayBox[1] * sy}px`;
      gameBox.style.width = `${E.gameplayBox[2] * sx}px`;
      gameBox.style.height = `${E.gameplayBox[3] * sy}px`;
    } else {
      gameBox.style.display = "none";
    }

    updatePolygonPills();
    renderLivePreview();
  };
  E.renderBoxes = renderBoxes;
  renderBoxes();

  // Fallback box calculations locked to vertical slot target aspect ratios
  // a box of the given shape centred on (cx, cy), kept inside the frame
  const boxAround = (cx, cy, aspect, h) => {
    let bh = Math.min(h, E.frameH), bw = Math.round(bh * aspect);
    if (bw > E.frameW) { bw = E.frameW; bh = Math.round(bw / aspect); }
    const bx = Math.max(0, Math.min(E.frameW - bw, Math.round(cx - bw / 2)));
    const by = Math.max(0, Math.min(E.frameH - bh, Math.round(cy - bh / 2)));
    return [bx, by, bw, bh];
  };
  const getFallbackCam = () => {
    if (E.layout === "face" || E.layout === "irl") {
      // Cam only: a full-screen 9:16 slice of the real cam if one was found, else the middle
      if (E.hasRealCam && Array.isArray(E.defCam)) {
        const [x, y, w, h] = E.defCam;
        return boxAround(x + w / 2, y + h / 2, 9 / 16, h);
      }
      return boxAround(E.frameW / 2, E.frameH / 2, 9 / 16, E.frameH);
    }
    const camH = E.camH || 640;
    const targetAspect = 1080 / camH;
    if (E.defCam && Array.isArray(E.defCam)) {
      // the detected cam exactly as found: the cam section takes its shape
      return [...E.defCam];
    }
    if (E.clip && E.clip.crop_cam) return [...E.clip.crop_cam];
    if (E.clip && E.clip.custom_cam) return [...E.clip.custom_cam];
    if (E.clip && E.clip.facecam && E.clip.facecam.cams && E.clip.facecam.cams[0] && E.clip.facecam.cams[0].rect) {
      const [x, y, w, h] = E.clip.facecam.cams[0].rect;
      const nw = Math.round(h * targetAspect);
      return [x, y, Math.min(E.frameW - x, nw), h];
    }
    const ch = Math.round(E.frameH * 0.32);
    const cw = Math.round(ch * targetAspect);
    return [Math.round(E.frameW * 0.03), Math.round(E.frameH * 0.05), cw, ch];
  };

  const getFallbackGame = () => {
    if (E.layout === "framed" || E.layout === "gameplay") {
      const gh = Math.min(E.frameH, Math.round(E.frameW * (9 / 16)));
      const gy = Math.max(0, Math.round((E.frameH - gh) / 2));
      return [0, gy, E.frameW, gh];
    }
    const camH = E.camH || 640;
    const gameH = 1920 - 100 - camH;
    const targetAspect = 1080 / gameH; // ~0.915254
    if (E.defGame && Array.isArray(E.defGame)) {
      const [x, y, w, h] = E.defGame;
      const nw = Math.round(h * targetAspect);
      return [Math.max(0, Math.min(E.frameW - nw, x)), y, nw, h];
    }
    if (E.clip && E.clip.crop_game) return [...E.clip.crop_game];
    if (E.clip && E.clip.custom_game) return [...E.clip.custom_game];
    const gh = E.frameH;
    const gw = Math.round(gh * targetAspect);
    const gx = Math.max(0, Math.round((E.frameW - gw) / 2));
    return [gx, 0, gw, gh];
  };

  // Add / Delete Box Handlers
  const deleteCamBox = () => {
    E.facecamBox = null;
    E.showFacecam = false;
    renderBoxes();
    toast("Facecam crop zone deleted");
  };
  const deleteGameBox = () => {
    E.gameplayBox = null;
    E.showGameplay = false;
    renderBoxes();
    toast("Gameplay crop zone deleted");
  };

  $("#btn-del-cam-box", modal).onclick = (e) => { e.stopPropagation(); deleteCamBox(); };
  $("#btn-del-game-box", modal).onclick = (e) => { e.stopPropagation(); deleteGameBox(); };

  $("#btn-add-cam", modal).onclick = () => {
    E.facecamBox = getFallbackCam();
    E.showFacecam = true;
    renderBoxes();
    toast("Added Facecam Box (Cyan)");
  };
  $("#btn-add-game", modal).onclick = () => {
    E.gameplayBox = getFallbackGame();
    E.showGameplay = true;
    renderBoxes();
    toast("Added Gameplay Box (Green)");
  };
  $("#btn-reset-crop", modal).onclick = () => {
    E.facecamBox = getFallbackCam();
    E.gameplayBox = getFallbackGame();
    E.showFacecam = true;
    E.showGameplay = true;
    renderBoxes();
    toast("Reset crop zones to exact positions");
  };

  // Generic box drag & resize handler with STRICT aspect ratio locking
  const bindBoxInteractions = (boxEl, boxKey) => {
    let activeDrag = false, activeResize = false, hdlType = "";
    let sPtrX = 0, sPtrY = 0, origBox = [];

    boxEl.onpointerdown = (e) => {
      if (e.target.classList.contains("crop-box-del")) return;
      const hdl = e.target.dataset.hdl;
      e.preventDefault();
      origBox = [...(E[boxKey] || [0,0,100,100])];
      sPtrX = e.clientX;
      sPtrY = e.clientY;
      if (hdl) {
        activeResize = true;
        hdlType = hdl;
      } else {
        activeDrag = true;
      }
      if (!E.isLiveCropActive) {
        E.isLiveCropActive = true;
        if (E.switchClock) E.switchClock(false);
        updateLiveCropButton();
      }
      boxEl.setPointerCapture(e.pointerId);
    };

    boxEl.onpointermove = (e) => {
      if (!activeDrag && !activeResize) return;
      if (!E[boxKey]) return;
      const sx = wrapW / E.frameW;
      const sy = wrapH / E.frameH;
      const dx = (e.clientX - sPtrX) / sx;
      const dy = (e.clientY - sPtrY) / sy;

      if (activeDrag) {
        let nx = Math.max(0, Math.min(E.frameW - origBox[2], origBox[0] + dx));
        let ny = Math.max(0, Math.min(E.frameH - origBox[3], origBox[1] + dy));

        let snappedX = false, snappedY = false;
        const centerX = E.frameW / 2;
        const boxCenterX = nx + origBox[2] / 2;

        // Snap box center to screen center (X)
        if (Math.abs(boxCenterX - centerX) < 24) {
          nx = centerX - origBox[2] / 2;
          snappedX = true;
          if (cropSnapV) {
            cropSnapV.style.left = `${(centerX / E.frameW) * 100}%`;
            cropSnapV.style.display = "block";
          }
        }

        // Snap box center to screen center (Y)
        const centerY = E.frameH / 2;
        const boxCenterY = ny + origBox[3] / 2;
        if (Math.abs(boxCenterY - centerY) < 18) {
          ny = centerY - origBox[3] / 2;
          snappedY = true;
          if (cropSnapH) {
            cropSnapH.style.top = `${(centerY / E.frameH) * 100}%`;
            cropSnapH.style.display = "block";
          }
        }

        // Screen border snapping
        if (!snappedX) {
          if (nx < 16) { nx = 0; snappedX = true; }
          else if (nx + origBox[2] > E.frameW - 16) { nx = E.frameW - origBox[2]; snappedX = true; }
        }
        if (!snappedY) {
          if (ny < 16) { ny = 0; snappedY = true; }
          else if (ny + origBox[3] > E.frameH - 16) { ny = E.frameH - origBox[3]; snappedY = true; }
        }

        if (!snappedX && cropSnapV) cropSnapV.style.display = "none";
        if (!snappedY && cropSnapH) cropSnapH.style.display = "none";

        E[boxKey][0] = Math.round(nx);
        E[boxKey][1] = Math.round(ny);
      } else if (activeResize) {
        let [x, y, w, h] = origBox;
        const isGame = (boxKey === "gameplayBox");
        const camH = E.camH || 640;
        const gameH = 1920 - (E.topBand || 192) - camH;
        let targetAspect = isGame ? (1080 / gameH) : (1080 / camH);
        if (isGame && (E.layout === "framed" || E.layout === "gameplay")) {
          targetAspect = 16 / 9; // Framed 16:9 gameplay aspect ratio
        } else if (!isGame && (E.layout === "face" || E.layout === "irl")) {
          targetAspect = 9 / 16; // Full portrait 9:16 aspect ratio
        }
        // Cam box in Cam + game: any shape (the cam section follows it). Hold Shift to keep its shape.
        const freeShape = !isGame && E.layout === "split";
        if (freeShape) {
          const MIN = 40;
          const right = origBox[0] + origBox[2], bot = origBox[1] + origBox[3];
          let nx = origBox[0], ny = origBox[1], nw = origBox[2], nh = origBox[3];
          if (hdlType.includes("e")) nw = Math.max(MIN, Math.min(E.frameW - nx, origBox[2] + dx));
          if (hdlType.includes("w")) { nx = Math.max(0, Math.min(right - MIN, origBox[0] + dx)); nw = right - nx; }
          if (hdlType.includes("s")) nh = Math.max(MIN, Math.min(E.frameH - ny, origBox[3] + dy));
          if (hdlType.includes("n")) { ny = Math.max(0, Math.min(bot - MIN, origBox[1] + dy)); nh = bot - ny; }
          if (e.shiftKey) {
            const ar = origBox[2] / Math.max(1, origBox[3]);
            if (Math.abs(nw - origBox[2]) >= Math.abs(nh - origBox[3]) * ar) nh = nw / ar; else nw = nh * ar;
            if (hdlType.includes("w")) nx = right - nw;
            if (hdlType.includes("n")) ny = bot - nh;
          }
          E[boxKey] = [Math.round(nx), Math.round(ny), Math.round(nw), Math.round(nh)];
          renderBoxes();
          return;
        }

        if (hdlType === "se") {
          let nw = Math.max(80, Math.min(E.frameW - x, origBox[2] + dx));
          let nh = nw / targetAspect;
          if (y + nh > E.frameH) {
            nh = E.frameH - y;
            nw = nh * targetAspect;
          }
          w = nw;
          h = nh;
        } else if (hdlType === "sw") {
          const right = origBox[0] + origBox[2];
          let nw = Math.max(80, Math.min(right, origBox[2] - dx));
          let nh = nw / targetAspect;
          if (y + nh > E.frameH) {
            nh = E.frameH - y;
            nw = nh * targetAspect;
          }
          w = nw;
          h = nh;
          x = right - w;
        } else if (hdlType === "ne") {
          const bot = origBox[1] + origBox[3];
          let nw = Math.max(80, Math.min(E.frameW - origBox[0], origBox[2] + dx));
          let nh = nw / targetAspect;
          if (bot - nh < 0) {
            nh = bot;
            nw = nh * targetAspect;
          }
          w = nw;
          h = nh;
          y = bot - h;
        } else if (hdlType === "nw") {
          const right = origBox[0] + origBox[2];
          const bot = origBox[1] + origBox[3];
          let nw = Math.max(80, Math.min(right, origBox[2] - dx));
          let nh = nw / targetAspect;
          if (bot - nh < 0) {
            nh = bot;
            nw = nh * targetAspect;
          }
          w = nw;
          h = nh;
          x = right - w;
          y = bot - h;
        }
        E[boxKey] = [Math.round(x), Math.round(y), Math.round(w), Math.round(h)];
      }
      renderBoxes();
    };

    const stopInteractions = (e) => {
      const wasCamResize = activeResize && boxKey === "facecamBox" && E.layout === "split";
      activeDrag = false;
      activeResize = false;
      if (wasCamResize && E.showGameplay && E.gameplayBox) {
        const ar = 1080 / Math.max(1, 1920 - (E.topBand || 192) - (E.camH || 640));
        const [gx, gy, gw, gh] = E.gameplayBox;
        let nh = gh, nw = Math.round(nh * ar);
        if (nw > E.frameW) { nw = E.frameW; nh = Math.round(nw / ar); }
        const nx = Math.max(0, Math.min(E.frameW - nw, Math.round(gx + gw / 2 - nw / 2)));
        const ny = Math.max(0, Math.min(E.frameH - nh, Math.round(gy + gh / 2 - nh / 2)));
        E.gameplayBox = [nx, ny, nw, nh];
        renderBoxes();
      }
      if (cropSnapV) cropSnapV.style.display = "none";
      if (cropSnapH) cropSnapH.style.display = "none";
      try { boxEl.releasePointerCapture(e.pointerId); } catch(err){}
    };
    boxEl.onpointerup = stopInteractions;
    boxEl.onpointercancel = stopInteractions;
  };

  bindBoxInteractions(camBox, "facecamBox");
  bindBoxInteractions(gameBox, "gameplayBox");

  // Layout switcher
  $$("#ed-layout-seg button", modal).forEach(b => b.onclick = () => {
    $$("#ed-layout-seg button", modal).forEach(x => x.classList.toggle("on", x === b));
    E.layout = b.dataset.v;
    if (E.layout === "framed" || E.layout === "gameplay") {
      E.showFacecam = false;
      E.showGameplay = true;
      E.gameplayBox = getFallbackGame();
    } else if (E.layout === "face") {
      E.showFacecam = true;
      E.showGameplay = false;
      E.facecamBox = getFallbackCam();
    } else if (E.layout === "irl") {
      // the renderer follows the person by itself and ignores boxes in this layout
      E.showFacecam = false;
      E.showGameplay = false;
    } else if (E.layout === "split") {
      E.showFacecam = true;
      E.showGameplay = true;
      E.facecamBox = getFallbackCam();
      E.gameplayBox = getFallbackGame();
    }
    const ln = $("#ed-layout-note", modal);
    if (ln) ln.style.display = E.layout === "irl" ? "block" : "none";
    renderBoxes();
    if (typeof E.renderLivePreview === "function") E.renderLivePreview();
  });
}

/* --- Submodule 4: 20-Minute Timeline Trim & Filmstrip Scrubber --- */
function initTimelineTrimScrubber(E, modal) {
  const barWrap = $("#filmstrip-bar-wrap", modal);
  const thumbsWrap = $("#filmstrip-thumbs", modal);
  const dimL = $("#trim-dim-left", modal);
  const dimR = $("#trim-dim-right", modal);
  const hl = $("#trim-highlight", modal);
  const hdlStart = $("#trim-handle-start", modal);
  const hdlEnd = $("#trim-handle-end", modal);
  const playhead = $("#trim-playhead", modal);
  const durBadge = $("#ed-trim-duration-badge", modal);
  const headDurBadge = $("#ed-header-dur-badge", modal);
  const inpStart = $("#inp-start-sec", modal);
  const inpEnd = $("#inp-end-sec", modal);
  const rangeTxt = $("#ed-active-range-txt", modal);
  const spanInfo = $("#ed-span-info", modal);
  const note = $("#ed-filmstrip-note", modal);
  const sig = { signal: E.abort.signal };
  E.editorRef = () => (E.isLive ? { live: E.fn } : { job_id: E.jid, idx: E.idx });

  const MIN_LEN = 3.0;
  const fmtP = (t) => { const r = Math.round(t * 10) / 10; const w = Math.floor(r); return fmt(w) + "." + Math.round((r - w) * 10); };
  const clipStart = Number(E.clip.start_seconds) || E.start;
  const clipEnd = Number(E.clip.end_seconds) || E.end;
  const srcEnd = Number(E.clip.source_duration) > 0 ? Number(E.clip.source_duration) : Infinity;
  // The timeline shows the clip with 5 min of stream on each side. "+1 min" on the left or
  // right end grows that side by a minute (6, 7, ... min). The clip can be stretched anywhere
  // inside what the timeline shows. Only the recorded/downloaded stream exists, so the window
  // stops at 0 and at the end of the stream. If the rest of the stream isn't available at all,
  // the window is just the clip (shortening only).
  const pad = { left: 300, right: 300 };
  let extendable = true;
  const view = { t0: 0, t1: 1 };
  const lim = { min: 0, max: 1 };
  const fitView = () => {
    if (!extendable) { view.t0 = clipStart; view.t1 = clipEnd; }
    else {
      view.t0 = Math.max(0, Math.min(E.start, clipStart - pad.left));
      view.t1 = Math.max(E.end, clipEnd + pad.right);
      if (isFinite(srcEnd)) view.t1 = Math.min(view.t1, Math.max(srcEnd, E.end));
    }
    if (view.t1 - view.t0 < 3) view.t1 = view.t0 + 3;
    lim.min = view.t0; lim.max = view.t1;
  };
  const growSide = (side, secs) => {
    if (!extendable) return;
    pad[side] = Math.max(0, pad[side] + secs);
    fitView(); renderTrim(); queueStrip();
  };
  const span = () => Math.max(1, view.t1 - view.t0);
  const pct = (t) => ((t - view.t0) / span()) * 100;

  // ---- filmstrip frames (real frames from the server; striped where none exist) ----
  let stripReq = 0;
  let stripTimer = null;
  const loadStrip = () => {
    const my = ++stripReq;
    const n = Math.max(6, Math.min(24, Math.round((barWrap.clientWidth || 800) / 80)));
    thumbsWrap.innerHTML = Array(n).fill(0).map(() => `<div class="filmstrip-frame filmstrip-empty loading"></div>`).join("");
    api("/api/editor/filmstrip", { method: "POST", body: { ...E.editorRef(), start: view.t0, end: view.t1, n } })
      .then(r => {
        if (my !== stripReq || !r || !Array.isArray(r.frames)) return;
        thumbsWrap.innerHTML = r.frames.map(f => f
          ? `<img src="${media(f)}" class="filmstrip-frame" alt="" draggable="false">`
          : `<div class="filmstrip-frame filmstrip-empty"></div>`).join("");
        E.canExtend = !!r.can_extend;
        if (!r.can_extend && extendable) {
          // nothing outside the clip exists anywhere we can reach: trimming only
          extendable = false;
          E.start = Math.max(E.start, clipStart); E.end = Math.min(E.end, clipEnd);
          fitView(); renderTrim(); loadStrip();
        }
        if (note) {
          if (r.source === "full") {
            note.style.display = "none";
          } else if (r.can_extend) {
            note.style.display = "block";
            note.textContent = "Only the clip is saved on this PC, so the timeline shows its frames only. You can still make it longer: Preview or Save & Re-Make downloads the extra part.";
          } else {
            note.style.display = "block";
            note.textContent = `This clip can only be shortened: ${r.reason || "the rest of the stream isn't saved"}.`;
          }
        }
      })
      .catch(() => {});
  };
  const queueStrip = () => { clearTimeout(stripTimer); stripTimer = setTimeout(loadStrip, 250); };

  const renderTrim = () => {
    const pStart = pct(E.start);
    const pEnd = pct(E.end);
    dimL.style.width = `${Math.max(0, pStart)}%`;
    hl.style.left = `${pStart}%`;
    hl.style.width = `${Math.max(0.5, pEnd - pStart)}%`;
    dimR.style.left = `${pEnd}%`;
    dimR.style.width = `${Math.max(0, 100 - pEnd)}%`;
    hdlStart.style.left = `calc(${pStart}% - 8px)`;
    hdlEnd.style.left = `calc(${pEnd}% - 8px)`;

    E.duration = Math.max(1, E.end - E.start);
    durBadge.textContent = `${E.duration.toFixed(1)}s`;
    durBadge.classList.toggle("warn", E.duration > 180);
    durBadge.title = E.duration > 180 ? "Longer than 3 min: too long for YouTube Shorts" : "";
    headDurBadge.textContent = `${Math.round(E.duration)}s`;
    if (document.activeElement !== inpStart) inpStart.value = fmtP(E.start);
    if (document.activeElement !== inpEnd) inpEnd.value = fmtP(E.end);
    // ends of the timeline: how much stream it shows on each side of the original clip
    spanInfo.textContent = `${fmt(view.t0)}${extendable ? ` (${Math.round((clipStart - view.t0) / 60 * 10) / 10} min before)` : ""}`;
    rangeTxt.textContent = `${extendable ? `(${Math.round((view.t1 - clipEnd) / 60 * 10) / 10} min after) ` : ""}${fmt(view.t1)}`;
    const gl = $("#btn-grow-left", modal), gr = $("#btn-grow-right", modal);
    if (gl) { gl.disabled = !extendable || view.t0 <= 0.5; gl.title = gl.disabled && extendable ? "This is the start of the stream" : "Show 1 more minute before the clip"; }
    if (gr) { gr.disabled = !extendable || (isFinite(srcEnd) && view.t1 >= srcEnd - 0.5); gr.title = gr.disabled && extendable ? "This is the end of what was recorded" : "Show 1 more minute after the clip"; }
    const pv = $("#btn-preview-range", modal);
    if (pv) pv.style.display = (Math.abs(E.start - E.mediaStart) > 0.05 || Math.abs(E.end - E.mediaEnd) > 0.05) ? "" : "none";
    if (E.updatePlayhead) E.updatePlayhead(E.mediaStart + (E.getTime ? E.getTime() : 0));
  };

  // apply a new start/end from inputs/nudges. Typing a time outside the timeline grows it.
  const setRange = (s, e) => {
    if (extendable) {
      s = Math.max(0, s);
      if (isFinite(srcEnd)) e = Math.min(srcEnd, e);
    } else {
      s = Math.max(clipStart, s); e = Math.min(clipEnd, e);
    }
    s = Math.min(s, e - MIN_LEN);
    e = Math.max(e, s + MIN_LEN);
    E.start = s; E.end = e;
    if (extendable && (s < view.t0 || e > view.t1)) {
      if (s < view.t0) pad.left = clipStart - s + 30;
      if (e > view.t1) pad.right = e - clipEnd + 30;
      fitView(); queueStrip();
    }
    renderTrim();
  };

  // 1. Playhead
  const bubble = $("#playhead-time-bubble", playhead);
  E.updatePlayhead = (absTime) => {
    const curT = Math.max(view.t0, Math.min(view.t1, absTime));
    playhead.style.left = `${pct(curT)}%`;
    if (bubble) bubble.textContent = fmt(absTime);
  };

  // Ask first what footage exists (fast), so the window is right before frames load
  fitView();
  renderTrim();
  api("/api/editor/filmstrip", { method: "POST", body: { ...E.editorRef(), start: view.t0, end: view.t1, n: 0 } })
    .then(r => {
      if (r && !r.can_extend) {
        extendable = false;
        E.start = Math.max(E.start, clipStart); E.end = Math.min(E.end, clipEnd);
        fitView(); renderTrim();
      }
      renderTrim();
    })
    .catch(() => {})
    .finally(loadStrip);

  // Load the footage of the new range into the source player (live crop draws from it)
  const pvBtn = $("#btn-preview-range", modal);
  if (pvBtn) pvBtn.onclick = async () => {
    const s0 = E.start, e0 = E.end;
    pvBtn.disabled = true;
    pvBtn.textContent = "Loading footage…";
    try {
      const r = await api("/api/editor/preview", { method: "POST", body: { ...E.editorRef(), start: s0, end: e0 } });
      const vSrc = $("#crop-source-player", modal);
      if (!vSrc || !r || !r.path) throw new Error("no preview");
      // captions were timed for the old start: shift them so words still land on the right frames
      E.captionShift = s0 - clipStart;
      E.mediaStart = s0;
      E.mediaEnd = e0;
      if (E.isLiveCropActive === false) {
        const lc = $("#btn-toggle-live-crop", modal);
        if (lc) lc.click();   // the rendered clip doesn't contain the new footage
      }
      vSrc.src = media(r.path, Date.now());
      vSrc.load();
      vSrc.play().catch(() => {});
      toast(`Showing ${fmt(s0)} → ${fmt(e0)}. Press Save & Re-Make to keep it.`);
    } catch (err) {
      toast("Preview failed: " + (err && err.message ? err.message : err));
    } finally {
      pvBtn.disabled = false;
      pvBtn.textContent = "▶ Preview new range";
      renderTrim();
    }
  };

  // 2. Scrubbing and dragging
  let drag = null;   // "start" | "end" | "head"
  let sPtrX = 0, origS = E.start, origE = E.end;

  const timeAt = (clientX) => {
    const rect = barWrap.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    return view.t0 + ratio * span();
  };
  const seekToClientX = (clientX) => {
    // you can only scrub inside the footage that is loaded in the player
    const abs = Math.max(E.mediaStart, Math.min(E.mediaEnd, timeAt(clientX)));
    const off = Math.max(0, abs - E.mediaStart);
    if (E.seekTo) E.seekTo(off);
    E.updatePlayhead(abs);
    if (typeof E.renderCaptionForTime === "function") E.renderCaptionForTime(off + (E.captionShift || 0), true);
    if (typeof E.renderLivePreview === "function") E.renderLivePreview();
    const timeDisp = $("#ed-time-display", modal);
    if (timeDisp) timeDisp.textContent = `${fmt(abs)} / ${fmt(E.mediaEnd)}`;
  };

  const begin = (kind, el) => (e) => {
    if (kind === "head" && (e.target === hdlStart || e.target === hdlEnd)) return;
    e.preventDefault(); e.stopPropagation();
    drag = kind; sPtrX = e.clientX; origS = E.start; origE = E.end;
    if (kind === "head") seekToClientX(e.clientX);
    try { el.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
  };
  hdlStart.onpointerdown = begin("start", hdlStart);
  hdlEnd.onpointerdown = begin("end", hdlEnd);
  playhead.onpointerdown = begin("head", playhead);
  barWrap.onpointerdown = begin("head", barWrap);

  const onMove = (e) => {
    if (!drag) return;
    if (drag === "head") { seekToClientX(e.clientX); return; }
    const dt = ((e.clientX - sPtrX) / Math.max(1, barWrap.clientWidth)) * span();
    // the view stays put while dragging; clamp to it (and to the limits)
    if (drag === "start") E.start = Math.max(Math.max(lim.min, view.t0), Math.min(E.end - MIN_LEN, origS + dt));
    else E.end = Math.min(Math.min(lim.max, view.t1), Math.max(E.start + MIN_LEN, origE + dt));
    renderTrim();
  };
  const onUp = () => {
    if (!drag) return;
    drag = null;
  };
  window.addEventListener("pointermove", onMove, sig);
  window.addEventListener("pointerup", onUp, sig);
  window.addEventListener("pointercancel", onUp, sig);
  window.addEventListener("resize", queueStrip, sig);

  // Typed times accept 1:23, 01:02:03 or plain seconds
  const parseTime = (v, fallback) => {
    const str = String(v || "").trim();
    if (!str) return fallback;
    if (/^\d+(\.\d+)?$/.test(str)) return parseFloat(str);
    const parts = str.split(":").map(Number);
    if (parts.some(isNaN)) return fallback;
    return parts.reduce((acc, p) => acc * 60 + p, 0);
  };
  inpStart.onchange = () => { setRange(parseTime(inpStart.value, E.start), E.end); inpStart.value = fmtP(E.start); };
  inpEnd.onchange = () => { setRange(E.start, parseTime(inpEnd.value, E.end)); inpEnd.value = fmtP(E.end); };
  $("#btn-start-minus", modal).onclick = () => setRange(E.start - 0.5, E.end);
  $("#btn-start-plus", modal).onclick = () => setRange(E.start + 0.5, E.end);
  $("#btn-end-minus", modal).onclick = () => setRange(E.start, E.end - 0.5);
  $("#btn-end-plus", modal).onclick = () => setRange(E.start, E.end + 0.5);
  // grow the timeline window on one side (the clip itself only changes when you drag/type)
  $("#btn-grow-left", modal).onclick = () => growSide("left", 60);
  $("#btn-grow-right", modal).onclick = () => growSide("right", 60);
  $("#btn-reset-range", modal).onclick = () => {
    pad.left = 300; pad.right = 300;
    E.start = clipStart; E.end = clipEnd;
    fitView(); renderTrim(); queueStrip();
  };
}

/* --- Submodule 5: Hook Banner & AI Post Text Rewriter --- */
function initHookAndPostEditor(E, modal) {
  const hookInp = $("#ed-hook-input", modal);
  const hookBox = $("#draggable-hook", modal);
  const hookTextSpan = $("#hook-banner-text", hookBox);
  const topTitle = $("#ed-top-title", modal);
  const guideV = $("#snap-guide-v", modal);
  const guideH = $("#snap-guide-h", modal);
  const hookFontRange = $("#ed-hook-fontsize-range", modal);
  const hookFontVal = $("#ed-hook-fontsize-val", modal);

  const phoneWrap = $("#phone-preview-wrap", modal);
  let pwW = 290, pwH = 515;
  const updatePhoneMetrics = () => {
    if (phoneWrap) {
      const r = phoneWrap.getBoundingClientRect();
      if (r.width > 50) { pwW = r.width; pwH = r.height; }
    }
  };
  updatePhoneMetrics();
  window.addEventListener("resize", updatePhoneMetrics, { signal: E.abort.signal });

  const updateHookPos = (snapped = false) => {
    updatePhoneMetrics();
    const sx = pwW / 1080;
    const sy = pwH / 1920;
    if (hookBox) {
      hookBox.style.left = `${(E.hookX || 540) * sx}px`;
      hookBox.style.top = `${(E.hookY || 140) * sy}px`;
      hookBox.style.display = (E.hookTitle && E.showOverlayBox) ? "block" : "none";
    }
  };
  updateHookPos();

  // Hook dragging and corner resizing
  if (hookBox) {
    let dragging = false, resizing = false, hdlType = "";
    let startPtrX = 0, startPtrY = 0;
    let startHookX = 540, startHookY = 140, startHookFontSize = 56;

    hookBox.onpointerdown = (e) => {
      if (e.target.classList.contains("hook-del-btn")) return;
      e.preventDefault();
      updatePhoneMetrics();
      const sx = pwW / 1080;
      const sy = pwH / 1920;
      startPtrX = e.clientX;
      startPtrY = e.clientY;
      startHookX = E.hookX || 540;
      startHookY = E.hookY || 140;
      startHookFontSize = E.hookFontSize || 56;

      const hhdl = e.target.dataset.hhdl;
      if (hhdl) {
        resizing = true;
        hdlType = hhdl;
      } else {
        dragging = true;
        hookBox.classList.add("dragging");
      }
      if (!E.isLiveCropActive) {
        E.isLiveCropActive = true;
        if (E.switchClock) E.switchClock(false);
        const btnToggleLiveCrop = $("#btn-toggle-live-crop", modal);
        if (btnToggleLiveCrop) {
          btnToggleLiveCrop.classList.add("on");
        }
        const liveCanvas = $("#studio-live-canvas", modal);
        if (liveCanvas) liveCanvas.style.display = "block";
        const liveBg = $("#studio-live-bg", modal);
        if (liveBg) liveBg.style.display = "block";
        if (typeof E.renderLivePreview === "function") E.renderLivePreview();
      }
      hookBox.setPointerCapture(e.pointerId);
    };

    hookBox.onpointermove = (e) => {
      const sx = pwW / 1080;
      const sy = pwH / 1920;
      if (resizing) {
        const dx = (e.clientX - startPtrX) / sx;
        const dy = (e.clientY - startPtrY) / sy;
        let factor = 0;
        if (hdlType === "se") factor = (dx + dy) * 0.15;
        else if (hdlType === "sw") factor = (-dx + dy) * 0.15;
        else if (hdlType === "ne") factor = (dx - dy) * 0.15;
        else if (hdlType === "nw") factor = (-dx - dy) * 0.15;

        const newSize = Math.max(28, Math.min(100, Math.round(startHookFontSize + factor)));
        E.hookFontSize = newSize;
        if (hookFontRange) hookFontRange.value = newSize;
        if (hookFontVal) hookFontVal.textContent = `${newSize}px`;
        if (hookTextSpan) hookTextSpan.style.fontSize = `${Math.round(newSize * 0.28)}px`;
        return;
      }

      if (!dragging) return;
      const dx = (e.clientX - startPtrX) / sx;
      const dy = (e.clientY - startPtrY) / sy;
      let targetX = Math.max(120, Math.min(960, startHookX + dx));
      let targetY = Math.max(80, Math.min(1840, startHookY + dy));

      let snappedV = false, snappedH = false;

      // Magnetic snap to center X (540)
      if (Math.abs(targetX - 540) < 32) {
        targetX = 540;
        snappedV = true;
        if (guideV) {
          guideV.style.left = `${540 * sx}px`;
          guideV.style.display = "block";
        }
      } else if (guideV) {
        guideV.style.display = "none";
      }

      // Magnetic snap to top safe, center, bottom safe
      const snapYTargets = [140, 960, 1700];
      for (const syTarget of snapYTargets) {
        if (Math.abs(targetY - syTarget) < 30) {
          targetY = syTarget;
          snappedH = true;
          if (guideH) {
            guideH.style.top = `${syTarget * sy}px`;
            guideH.style.display = "block";
          }
          break;
        }
      }
      if (!snappedH && guideH) guideH.style.display = "none";

      E.hookX = targetX;
      E.hookY = targetY;
      updateHookPos(snappedV || snappedH);
    };

    const stopHookDrag = (e) => {
      dragging = false;
      resizing = false;
      hookBox.classList.remove("dragging");
      if (guideV) guideV.style.display = "none";
      if (guideH) guideH.style.display = "none";
      try { hookBox.releasePointerCapture(e.pointerId); } catch(err){}
      updateHookPos(false);
    };
    hookBox.onpointerup = stopHookDrag;
    hookBox.onpointercancel = stopHookDrag;
  }

  // Hook font size slider
  if (hookFontRange) {
    hookFontRange.oninput = () => {
      E.hookFontSize = parseInt(hookFontRange.value, 10);
      if (hookFontVal) hookFontVal.textContent = `${E.hookFontSize}px`;
      if (hookTextSpan) hookTextSpan.style.fontSize = `${Math.round(E.hookFontSize * 0.28)}px`;
    };
  }

  // Quick snap buttons for hook banner
  const btnHookTop = $("#btn-hook-snap-top", modal);
  const btnHookCenter = $("#btn-hook-snap-center", modal);
  const btnHookBottom = $("#btn-hook-snap-bottom", modal);
  if (btnHookTop) btnHookTop.onclick = () => { E.hookX = 540; E.hookY = 140; updateHookPos(); };
  if (btnHookCenter) btnHookCenter.onclick = () => { E.hookX = 540; E.hookY = 960; updateHookPos(); };
  if (btnHookBottom) btnHookBottom.onclick = () => { E.hookX = 540; E.hookY = 1700; updateHookPos(); };

  hookInp.oninput = () => {
    E.hookTitle = hookInp.value;
    if (hookTextSpan) hookTextSpan.textContent = E.hookTitle;
    if (hookBox) hookBox.style.display = (E.hookTitle && E.showOverlayBox) ? "block" : "none";
    if (topTitle) topTitle.textContent = E.hookTitle || E.fn;
  };

  const removeHook = () => {
    hookInp.value = "";
    E.hookTitle = "";
    if (hookBox) hookBox.style.display = "none";
    if (hookTextSpan) hookTextSpan.textContent = "";
    if (topTitle) topTitle.textContent = E.fn;
    toast("Hook title banner removed");
  };

  const btnDelHook = $("#btn-del-hook", modal);
  if (btnDelHook) {
    btnDelHook.onpointerdown = (e) => { e.stopPropagation(); };
    btnDelHook.onclick = (e) => { e.stopPropagation(); removeHook(); };
  }
  const btnClearHook = $("#btn-clear-hook", modal);
  if (btnClearHook) btnClearHook.onclick = removeHook;
  const btnSecDelHook = $("#btn-sec-del-hook", modal);
  if (btnSecDelHook) btnSecDelHook.onclick = removeHook;

  const titleInp = $("#ed-post-title", modal);
  const descInp = $("#ed-post-desc", modal);
  const tagsInp = $("#ed-post-tags", modal);
  if (titleInp) titleInp.oninput = () => { E.title = titleInp.value; };
  if (descInp) descInp.oninput = () => { E.description = descInp.value; };
  if (tagsInp) tagsInp.oninput = () => { E.hashtags = tagsInp.value; };

  // AI Rewriter execution
  const aiBtn = $("#ed-ai-write-btn", modal);
  if (aiBtn) {
    aiBtn.onclick = async () => {
      const origHtml = aiBtn.innerHTML;
      aiBtn.innerHTML = '<div class="spin"></div> Rewriting with AI...';
      aiBtn.disabled = true;
      try {
        const res = await api("/api/clips/ai-rewrite", {
          method: "POST",
          body: {
            transcript: E.clip.transcript || "",
            hook_title: E.hookTitle || E.title
          }
        });
        if (res && res.title) {
          E.title = res.title;
          E.description = res.description || E.description;
          E.hashtags = res.hashtags || E.hashtags;
          if (titleInp) titleInp.value = E.title;
          if (descInp) descInp.value = E.description;
          if (tagsInp) tagsInp.value = E.hashtags;
          toast("Generated fresh viral post metadata!");
        }
      } catch (e) {
        toast("AI rewrite failed: " + e.message, true);
      } finally {
        aiBtn.innerHTML = origHtml;
        aiBtn.disabled = false;
      }
    };
  }
}

/* --- Submodule 6: Save & Re-Make Clip Execution --- */
function initRemakeExecution(E, modal) {
  const remakeBtn = $("#ed-remake-btn", modal);
  const vVert = $("#studio-vert-video", modal);
  const progCard = $("#ed-remake-progress-card", modal);
  const progTxt = $("#ed-remake-status-txt", modal);
  const progPct = $("#ed-remake-pct-badge", modal);
  const progBar = $("#ed-remake-progress-bar", modal);
  const progElapsed = $("#ed-remake-elapsed-txt", modal);

  remakeBtn.onclick = async () => {
    if (E.isRemaking) return;
    E.isRemaking = true;
    const origHtml = remakeBtn.innerHTML;
    remakeBtn.innerHTML = '<div class="spin" style="width:14px;height:14px"></div> <span>Re-making on GPU (0%)...</span>';
    remakeBtn.style.opacity = "0.9";

    if (progCard) {
      progCard.style.display = "block";
      if (progBar) progBar.style.width = "5%";
      if (progTxt) progTxt.textContent = "Starting NVENC GPU render...";
      if (progPct) progPct.textContent = "0%";
      if (progElapsed) progElapsed.textContent = "Elapsed: 0s";
    }

    const payload = {
      layout: E.layout,
      hook_title: E.hookTitle,
      hook_x: Math.round(E.hookX !== undefined ? E.hookX : 540),
      hook_y: Math.round(E.hookY !== undefined ? E.hookY : 140),
      hook_font_size: Math.round(E.hookFontSize !== undefined ? E.hookFontSize : 56),
      preset: E.preset,
      start_seconds: E.start,
      end_seconds: E.end,
      captions_enabled: E.captionsEnabled,
      caption_glow: E.captionGlow !== false,
      caption_x: Math.round(E.captionX),
      caption_y: Math.round(E.captionY),
      font_size: Math.round(E.fontSize),
      custom_cam: E.showFacecam ? E.facecamBox : null,
      custom_game: E.showGameplay ? E.gameplayBox : null,
      title: E.title,
      description: E.description,
      hashtags: E.hashtags
    };
    // Follow person ignores boxes: don't overwrite the saved ones (they come back in other layouts)
    if (E.layout === "irl") { delete payload.custom_cam; delete payload.custom_game; }
    // Cam + game with no game box drawn = let the renderer pick (same as before), not "no game"
    if (E.layout === "split" && !E.showGameplay) delete payload.custom_game;

    try {
      const endpoint = E.isLive
        ? `/api/live/clips/${encodeURIComponent(E.fn)}/rerender`
        : `/api/jobs/${E.jid}/clips/${E.idx}/rerender`;

      await api(endpoint, { method: "POST", body: payload });
      toast("Re-make started on NVENC GPU! Re-rendering in background...");

      const reqStartTime = Date.now();
      let attempts = 0;
      const pollTimer = setInterval(async () => {
        attempts++;
        const elapsed = Math.round((Date.now() - reqStartTime) / 1000);
        if (progElapsed) progElapsed.textContent = `Elapsed: ${elapsed}s`;

        try {
          let updated = null;
          if (E.isLive) {
            const lData = await api("/api/live");
            updated = (lData.clips || []).find(c => c.filename === E.fn || (c.path && c.path.includes(E.fn)));
          } else {
            const jData = await api("/api/jobs");
            const job = (jData || []).find(j => j.id === E.jid);
            updated = job ? (job.clips || [])[E.idx] : null;
          }

          if (updated) {
            const pct = typeof updated.progress === "number" ? Math.round(updated.progress) : 0;
            const statusTxt = updated.status_text || (pct > 0 ? `Rendering 9:16 vertical on NVENC GPU (${pct}%)` : `Re-making on GPU (${elapsed}s)...`);

            if (progBar) progBar.style.width = `${Math.max(5, pct)}%`;
            if (progPct) progPct.textContent = `${pct}%`;
            if (progTxt) progTxt.textContent = statusTxt;
            remakeBtn.innerHTML = `<div class="spin" style="width:14px;height:14px"></div> <span>Re-making on GPU (${pct ? pct + '%' : elapsed + 's'})...</span>`;

            if (updated.error) {
              clearInterval(pollTimer);
              remakeBtn.innerHTML = origHtml;
              remakeBtn.style.opacity = "";
              E.isRemaking = false;
              if (progCard) progCard.style.display = "none";
              toast("Re-make failed: " + updated.error, true);
              return;
            }

            // Once finished
            if (!updated.busy && attempts >= 2) {
              clearInterval(pollTimer);
              finishRemake(updated);
              return;
            }
          }
        } catch(err){}

        // Long clips, or ones that must download new footage, can take many minutes.
        // Stop watching after 30 min, but say so honestly: the server may still finish it.
        if (attempts > 1800 || !modal.isConnected) {
          clearInterval(pollTimer);
          remakeBtn.innerHTML = origHtml;
          remakeBtn.style.opacity = "";
          E.isRemaking = false;
          if (progCard) progCard.style.display = "none";
          if (modal.isConnected) toast("Still not finished after 30 min. It may still complete: check the Clips page later.", true);
        }
      }, 1000);

      const finishRemake = (updatedClip) => {
        E.isRemaking = false;
        if (E.markSaved) E.markSaved();
        remakeBtn.innerHTML = '<span>✓ Saved & Re-Made!</span>';
        remakeBtn.style.background = "var(--ok)";
        remakeBtn.style.opacity = "";
        if (progBar) progBar.style.width = "100%";
        if (progPct) progPct.textContent = "100%";
        if (progTxt) progTxt.textContent = "✓ Saved & Re-Made successfully! Reloading video...";
        toast("✓ Clip successfully re-made and rendered!");

        // Switch from live crop canvas back to freshly rendered vertical video
        const liveCanvas = $("#studio-live-canvas", modal);
        if (liveCanvas) liveCanvas.style.display = "none";
        const liveBg = $("#studio-live-bg", modal);
        if (liveBg) liveBg.style.display = "none";
        E.isLiveCropActive = false;
        const btnToggleLiveCrop = $("#btn-toggle-live-crop", modal);
        if (btnToggleLiveCrop) {
          btnToggleLiveCrop.classList.remove("on");
        }

        // Hide interactive overlays so the user views the pristine rendered video with burned text
        E.showOverlayBox = false;
        const togBtn = $("#btn-toggle-overlay", modal);
        if (togBtn) {
          togBtn.classList.remove("on");
        }
        const capBox = $("#draggable-caption", modal);
        if (capBox) capBox.style.display = "none";
        const hookBox = $("#draggable-hook", modal);
        if (hookBox) hookBox.style.display = "none";
        const posChip = $("#caption-pos-chip", modal);
        if (posChip) posChip.style.display = "none";

        // Refresh preview video with cache buster
        const updatedPath = (updatedClip && updatedClip.path) || E.clip.path;
        const vSrcEl = $("#crop-source-player", modal);
        if (vSrcEl) {
          // the rough clip may have been re-cut (new start/end): reload it too
          vSrcEl.pause();
          vSrcEl.src = media((updatedClip && updatedClip.rough_path) || E.clip.rough_path || updatedPath, Date.now());
          vSrcEl.load();
        }
        vVert.src = media(updatedPath, Date.now());
        vVert.poster = poster(updatedPath, Date.now());
        vVert.load();
        vVert.play().catch(()=>{});

        if (updatedClip) Object.assign(E.clip, updatedClip);
        // the players now hold the re-made range; captions come from the new subtitle file
        E.mediaStart = E.start;
        E.mediaEnd = E.end;
        E.captionShift = 0;
        if (typeof E.reloadCaptions === "function") E.reloadCaptions();
        refresh();

        setTimeout(() => {
          remakeBtn.innerHTML = origHtml;
          remakeBtn.style.background = "";
          if (progCard) progCard.style.display = "none";
        }, 4000);
      };

    } catch (e) {
      E.isRemaking = false;
      remakeBtn.innerHTML = origHtml;
      remakeBtn.style.opacity = "";
      if (progCard) progCard.style.display = "none";
      toast("Re-make failed: " + e.message, true);
    }
  };
}

let lastClipSig = "";
function updateClipsLive() {
  if (S.route !== "clips") return;
  if ($("#studio-editor-modal")) return;
  if (document.activeElement && document.activeElement.matches("input,textarea,select")) return;
  const activeVid = $("#main video:not([paused])");
  if (activeVid && !activeVid.ended) return; // Don't interrupt playing video
  const vLen = (S.jobs || []).reduce((n, j) => n + (j.clips || []).length, 0);
  const lLen = ((S.live && S.live.clips) || []).length;
  const sig = `${vLen}|${lLen}|${S.clipSourceFilter}|${S.clipStatusFilter}|${S.clipSearch}`;
  if (sig !== lastClipSig) {
    renderClipsKeepScroll();
  }
  lastClipSig = sig;
}

/* ---------------- PUBLISH ---------------- */
// Default way: Studio keeps the plan + captions; you post from each site's own scheduler (cloud-side, laptop can be off).
// Optional "Auto-upload" per platform lives under Advanced.
const PLATS = [["youtube", "YouTube Shorts", "▶"], ["tiktok", "TikTok", "♪"], ["instagram", "Instagram Reels", "◎"], ["facebook", "Facebook Reels", "f"]];
const SITE = { youtube: "YouTube", tiktok: "TikTok Studio", instagram: "Meta Business Suite", facebook: "Meta Business Suite" };
const PUB = { acct: null, picks: new Set(), when: "auto", day: "", mode: "auto", edit: false, adding: false, open: null, sig: "", lib: [], info: {}, slotsDraft: null };
const PSTATUS = { PLANNED: ["To post", "warn"], POSTED: ["Posted ✓", "ok"], UPLOADING: ["Uploading…", "ac"], HELD: ["Waiting for its time", "blue"],
  UPLOADED_SCHEDULED: ["Scheduled on the site ✓", "ok"], UPLOADED_PRIVATE: ["Uploaded private – publish it", "warn"], PUBLISHED: ["Live ✓", "ok"], FAILED: ["Failed", "bad"] };
const ESTATUS = { "TO POST": "warn", DONE: "ok", SCHEDULED: "ok", PARTIAL: "warn", FAILED: "bad", UPLOADING: "ac", PRIVATE: "warn" };
const pad2 = n => String(n).padStart(2, "0");
const dayKey = d => d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate());
const hm = d => pad2(d.getHours()) + ":" + pad2(d.getMinutes());
const dayLabel = key => { const t = dayKey(new Date()), tm = dayKey(new Date(Date.now() + 864e5)); return key === t ? "Today" : key === tm ? "Tomorrow" : new Date(key + "T12:00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" }); };
const timeLabel = iso => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const errMsg = e => { const m = String(e.message || e); try { return JSON.parse(m).detail || m; } catch (_) { const x = /"detail":"(.*?)"/.exec(m); return x ? x[1] : m; } };
const isActive = p => p.status !== "FAILED";

function freeSlots(acc, key) {
  const used = S.scheduleQueue.filter(p => p.account_id === acc.id && isActive(p) && dayKey(new Date(p.scheduled_time)) === key);
  const taken = new Set(used.map(p => hm(new Date(p.scheduled_time))));
  const room = (acc.max_clips_per_day || 4) - used.length;
  const soon = Date.now() + 15 * 60000;
  return (acc.schedule_slots || []).slice().sort().filter(s => !taken.has(s) && new Date(`${key}T${s}:00`).getTime() > soon).slice(0, Math.max(0, room));
}

async function handleFiles(files) {
  const list = [...files].filter(f => /\.(mp4|mov|mkv|webm)$/i.test(f.name));
  if (!list.length) return toast("Drop video files (.mp4 .mov .mkv .webm)", true);
  for (const f of list) {
    const fd = new FormData(); fd.append("file", f);
    try {
      toast("Adding " + f.name + "…");
      const r = await fetch("/api/social/upload-file", { method: "POST", body: fd });
      if (!r.ok) throw new Error(await r.text());
      PUB.picks.add((await r.json()).path);
    } catch (e) { toast(f.name + ": " + errMsg(e), true); }
  }
  PUB.sig = ""; renderSchedule(true);
}

async function renderSchedule(force = true) {
  PUB.libErr = "";
  const [accounts, queue, lib, info, profiles] = await Promise.all([
    api("/api/social/accounts").catch(() => []), api("/api/social/queue").catch(() => []),
    api("/api/social/library").catch(e => { PUB.libErr = errMsg(e); return []; }), api("/api/social/info").catch(() => ({})), api("/api/social/chrome-profiles").catch(() => [])]);
  const sig = JSON.stringify([accounts, queue, lib.length, info.has_client_secret, profiles.length]) + [...PUB.picks].join("|") + PUB.acct + PUB.edit + PUB.adding + PUB.open + PUB.when + PUB.mode;
  if (!force && sig === PUB.sig) return;
  PUB.sig = sig;
  S.accounts = accounts; S.scheduleQueue = queue; PUB.lib = lib; PUB.info = info; PUB.profiles = profiles;
  if (!accounts.find(a => a.id === PUB.acct)) PUB.acct = accounts[0] ? accounts[0].id : null;
  const acc = accounts.find(a => a.id === PUB.acct);
  const forming = PUB.adding || (PUB.edit && acc);
  const editing = PUB.adding ? { id: "", name: "", max_clips_per_day: 4, schedule_slots: ["11:00", "15:00", "19:00", "22:00"], platforms: {}, connected: {} } : acc;
  const bSched = $("#b-schedule"); if (bSched) bSched.textContent = queue.filter(p => ["TO POST", "PARTIAL"].includes(p.status)).length || "";

  const appsReady = !!(info.has_client_secret || ((info.apps || {}).tiktok || {}).ready || ((info.apps || {}).meta || {}).ready);
  main.innerHTML = `
  <div class="head"><div><h1>Publish</h1>
    <p>Connect each account once, tell it which streamers it posts, and Studio uploads to YouTube, TikTok, Instagram and Facebook on a schedule.</p></div>
    ${accounts.length ? `<div class="row" style="gap:8px"><button class="btn pri" id="auto-plan" title="Plan every kept clip that isn't planned yet onto the account made for its streamer">Auto-plan kept clips</button></div>` : ""}
  </div>

  ${uploadAppsCard(info, !appsReady)}
  <div id="autoplan-result"></div>

  <div class="row" style="margin-bottom:14px">
    ${accounts.map(a => `<button class="acc-chip ${a.id === PUB.acct && !PUB.adding ? "on" : ""}" data-acc="${esc(a.id)}"><b>${esc(a.name)}</b>
      <span class="small muted">${a.today_count}/${a.max_clips_per_day} today</span>
      <span class="quota-bar ${a.today_count >= a.max_clips_per_day ? "full" : ""}" style="width:64px"><div style="width:${Math.min(100, 100 * a.today_count / Math.max(1, a.max_clips_per_day))}%"></div></span></button>`).join("")}
    <button class="btn" id="acc-add">${ic("plus", 15)}Add account</button>
  </div>

  ${!accounts.length && !PUB.adding ? `<div class="empty"><b>No accounts yet</b>An account is one of your creator identities (for example "Kai clips"). Add the platforms it uses, and a daily limit.<br><br><button class="btn pri" id="acc-first">${ic("plus", 15)}Add your first account</button></div>` : ""}

  ${forming ? accountForm(editing) : ""}

  ${acc && !PUB.adding ? `
  <div class="card" style="margin-bottom:16px">
    <div class="row" style="justify-content:space-between;align-items:flex-start"><div class="col" style="gap:4px">
      <b style="font-size:16px">${esc(acc.name)}</b>
      <span class="small muted">${(acc.streamers || []).length ? "Posts clips of " + acc.streamers.map(esc).join(", ") : "No streamers set: Auto-plan skips this account. Press Edit to add some."}</span></div>
      <button class="btn sm" id="acc-edit">${PUB.edit ? "Close" : "Edit"}</button></div>
    ${connectionsHtml(acc, info)}
  </div>

  <div class="card" style="margin-bottom:16px">
    <div class="lbl" style="margin-bottom:8px">1 · Pick the clips for ${esc(acc.name)} <span class="muted" style="text-transform:none;letter-spacing:0">– each clip goes to one account only</span></div>
    <div class="dropzone" id="dz"><b>Drop clips from File Explorer here</b><span class="small muted">or click to choose files · .mp4 .mov .mkv .webm</span><input type="file" id="dz-in" multiple accept="video/*" hidden></div>
    <div class="lib-grid" style="margin-top:14px">${libTiles(lib)}</div>
  </div>

  <div class="card" style="margin-bottom:22px">
    <div class="lbl" style="margin-bottom:8px">2 · When</div>
    <div class="row">
      <div class="seg" id="when"><button data-w="auto" class="${PUB.when === "auto" ? "on" : ""}">Next free times</button><button data-w="day" class="${PUB.when === "day" ? "on" : ""}">Pick a day</button></div>
      ${PUB.when === "day" ? `<input type="date" id="pday" value="${esc(PUB.day || dayKey(new Date()))}" style="width:auto">` : ""}
      <span class="small muted">${PUB.when === "auto" ? `Fills ${esc(acc.name)}'s daily times${acc.next_slot ? " – next is " + dayLabel(dayKey(new Date(acc.next_slot))) + " " + timeLabel(acc.next_slot) : ""}.` : `Uses the free daily times on that day (max ${acc.max_clips_per_day}).`}</span></div>
    ${anyConnected(acc) ? `<div class="row" style="margin-top:10px"><span class="lbl">How</span><div class="seg" id="mode"><button data-m="auto" class="${PUB.mode === "auto" ? "on" : ""}">Upload for me</button><button data-m="plan" class="${PUB.mode === "plan" ? "on" : ""}">I'll post it myself</button></div></div>` : ""}
    <div class="row" style="margin-top:14px"><button class="btn pri big" id="do-add" ${PUB.picks.size ? "" : "disabled"}>Add ${PUB.picks.size || ""} clip${PUB.picks.size === 1 ? "" : "s"} to the plan</button>
      ${PUB.picks.size ? `<button class="btn ghost" id="clear-picks">Clear picks</button>` : ""}</div>
  </div>` : ""}

  <div class="lbl" style="margin-bottom:8px">Your plan</div>
  <div id="plan">${planHtml(queue)}</div>`;
  bindPublish(acc, editing, queue);
}

function anyConnected(acc) { return Object.values(acc.connected || {}).some(Boolean); }

function libTiles(lib) {
  if (!lib.length && PUB.libErr) return `<div class="empty" style="grid-column:1/-1;padding:24px"><b>Couldn't load your clips</b>${esc(PUB.libErr)}</div>`;
  if (!lib.length) return `<div class="empty" style="grid-column:1/-1;padding:24px"><b>No clips yet</b>Render a stream in Studio, or drop files above.</div>`;
  const sorted = lib.slice().sort((a, b) => (a.used - b.used) || (b.kept - a.kept));
  return sorted.map(c => `<label class="lib-tile ${c.used ? "used" : ""} ${PUB.picks.has(c.path) ? "on" : ""}" title="${esc(c.name)}">
      <video src="${media(c.path)}#t=0.001" poster="${poster(c.path)}" preload="metadata" muted playsinline></video>
      <input type="checkbox" data-pick="${esc(c.path)}" ${c.used ? "disabled" : ""} ${PUB.picks.has(c.path) ? "checked" : ""}>
      <span class="lt">${c.used ? "Already planned" : esc(c.title || c.name)}${c.streamer && !c.used ? `<br><span class="muted">${esc(c.streamer)}</span>` : ""}</span>${c.kept ? '<span class="chip ok lk">kept</span>' : ""}</label>`).join("");
}

function accountForm(a) {
  const pl = a.platforms || {};
  const slots = PUB.slotsDraft ?? (a.schedule_slots || []).join(", ");
  return `<div class="card" style="margin-bottom:16px;border-color:var(--ac)">
    <div class="lbl" style="margin-bottom:10px">${PUB.adding ? "New account" : "Edit account"}</div>
    <div class="formgrid">
      <div class="col"><span class="lbl">Account name</span><input type="text" id="a-name" value="${esc(a.name)}" placeholder="e.g. Kai clips"></div>
      <div class="col"><span class="lbl">Max clips per day</span><input type="number" id="a-max" min="1" max="10" value="${a.max_clips_per_day || 4}"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Daily posting times (24h, comma separated)</span><input type="text" id="a-slots" value="${esc(slots)}" placeholder="11:00, 15:00, 19:00, 22:00"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Streamers this account posts (comma separated)</span><input type="text" id="a-streamers" value="${esc((a.streamers || []).join(", "))}" placeholder="IShowSpeed, speed">
        <span class="small muted">Auto-plan sends a clip here when its streamer matches one of these names (the channel name from the link or the campaign).</span></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">TikTok uploads</span>
        <div class="seg" id="a-ttmode"><button data-v="direct" class="${(a.tiktok_mode || "direct") === "direct" ? "on" : ""}">Post to the profile</button><button data-v="drafts" class="${a.tiktok_mode === "drafts" ? "on" : ""}">Send to TikTok drafts</button></div>
        <span class="small muted">Until TikTok approves your app, direct posts come out private. Drafts land in the TikTok app's inbox and you tap Post there.</span></div>
    </div>
    <div class="lbl" style="margin:14px 0 6px">Login: this account's own Chrome profile</div>
    <div class="row"><select id="a-prof" style="flex:1;min-width:220px"><option value="">Normal browser (whatever is logged in)</option>${(PUB.profiles || []).map(p => `<option value="${esc(p.dir)}" ${a.chrome_profile === p.dir ? "selected" : ""}>${esc(p.name)}</option>`).join("")}</select>
      ${!PUB.adding && a.chrome_profile ? `<button class="btn" id="a-login">Open it to log in</button>` : ""}</div>
    <p class="small muted" style="margin:6px 0 0">${(PUB.profiles || []).length ? "" : "No Chrome profiles found (Studio must run on your Windows PC). "}Make one Chrome profile per account (Chrome → your picture → Add), log in there once to that account's YouTube, TikTok, Instagram and Facebook, then pick it here. Studio opens every site inside that profile, already logged in – nothing is stored in Studio.</p>
    <div class="lbl" style="margin:14px 0 6px">Platforms this account posts to</div>
    <div class="col" style="gap:8px">${PLATS.map(([k, l, ic]) => `<div class="row"><label class="row" style="width:190px;cursor:pointer"><input type="checkbox" data-pl="${k}" ${(pl[k] || {}).enabled ? "checked" : ""}> ${ic} ${l}</label>
      <input type="text" data-hd="${k}" value="${esc((pl[k] || {}).handle || "")}" placeholder="your @handle / channel name (just a label)" style="flex:1;min-width:200px"></div>`).join("")}</div>
    <div class="row" style="margin-top:16px"><button class="btn pri" id="a-save">Save account</button><button class="btn" id="a-cancel">Cancel</button>
      ${!PUB.adding ? `<span style="flex:1"></span><button class="btn danger" id="a-del">Delete account</button>` : ""}</div>
  </div>`;
}

// One-time developer apps. Each platform only lets apps post that the user registered themselves.
function uploadAppsCard(info, open) {
  const apps = info.apps || {}, tt = apps.tiktok || {}, me = apps.meta || {}, rd = info.redirects || {};
  const ok = v => v ? `<span class="chip ok">Ready</span>` : `<span class="chip">Not set up</span>`;
  return `<details class="card upload-apps" ${open ? "open" : ""} style="margin-bottom:16px">
    <summary><b>Upload apps</b> <span class="small muted">one-time setup: ${[info.has_client_secret, tt.ready, me.ready].filter(Boolean).length}/3 ready</span></summary>
    <p class="small muted" style="margin:10px 0 14px">Each platform only allows uploads from a developer app that you register yourself (free). Make one per platform, once, then every account just presses Connect.</p>
    <div class="app-row">
      <div class="app-h"><b>YouTube</b> ${ok(info.has_client_secret)}</div>
      <div class="small muted">Google Cloud Console → new project → enable <b>YouTube Data API v3</b> → OAuth consent screen → Credentials → OAuth client ID, type <b>Desktop app</b> → download the JSON.
        Uploads stay <b>private</b> until Google audits the project (YouTube API Services audit form).</div>
      ${info.has_client_secret ? "" : `<label class="btn sm filebtn">${ic("send", 14)}Upload the client JSON file<input type="file" id="yt-secret" accept=".json" hidden></label>`}
    </div>
    <div class="app-row">
      <div class="app-h"><b>TikTok</b> ${ok(tt.ready)} ${tt.audited ? '<span class="chip ok">Audited</span>' : ""}</div>
      <div class="small muted">developers.tiktok.com → Manage apps → new app → add <b>Login Kit</b> and <b>Content Posting API</b> (turn on Direct Post) → scopes user.info.basic, video.upload, video.publish → add this redirect URI:</div>
      <div class="row"><input type="text" readonly value="${esc(rd.tiktok || "")}" style="flex:1"><button class="btn sm" data-copyval="${esc(rd.tiktok || "")}">Copy</button></div>
      <div class="row"><input type="text" id="tt-ck" placeholder="Client key" value="${esc(tt.client_key || "")}" style="flex:1;min-width:160px"><input type="password" id="tt-cs" placeholder="${tt.ready ? "Client secret (saved)" : "Client secret"}" style="flex:1;min-width:160px"><button class="btn sm pri" id="tt-save">Save</button></div>
      <label class="row small" style="margin:0"><span class="switch"><input type="checkbox" id="tt-aud" ${tt.audited ? "checked" : ""}><span></span></span>TikTok approved my app (posts can be public)</label>
      <div class="small muted">Until it's approved: posts are private, only 5 accounts a day can post through the app, and those accounts must be set to private.</div>
    </div>
    <div class="app-row">
      <div class="app-h"><b>Instagram + Facebook</b> ${ok(me.ready)}</div>
      <div class="small muted">developers.facebook.com → My apps → create a Business app → add <b>Facebook Login for Business</b> and <b>Instagram</b> → add this redirect URI. Each Instagram account must be a Creator or Business account linked to a Facebook Page. While the app is in development, add each account as a tester.</div>
      <div class="row"><input type="text" readonly value="${esc(rd.meta || "")}" style="flex:1"><button class="btn sm" data-copyval="${esc(rd.meta || "")}">Copy</button></div>
      <div class="row"><input type="text" id="me-id" placeholder="App ID" value="${esc(me.app_id || "")}" style="flex:1;min-width:160px"><input type="password" id="me-sec" placeholder="${me.ready ? "App secret (saved)" : "App secret"}" style="flex:1;min-width:160px"><button class="btn sm pri" id="me-save">Save</button></div>
    </div>
  </details>`;
}

// Which real account each platform is connected to, with Connect / Disconnect
function connectionsHtml(acc, info) {
  const conn = acc.conn || {}, apps = info.apps || {};
  const on = k => (acc.platforms[k] || {}).enabled;
  const row = (k, label, btn) => {
    const c = conn[k] || {};
    return `<div class="conn-row">
      <span class="conn-name">${label}</span>
      ${c.connected ? `<span class="small">${esc(c.name || "Connected")}</span>` : `<span class="small muted">${on(k) ? "Not connected" : "Off for this account"}</span>`}
      ${c.warn ? `<span class="small" style="color:var(--warn)">${esc(c.warn)}</span>` : ""}
      <span style="flex:1"></span>
      ${c.connected ? `<button class="btn sm ghost" data-disc="${k}">Disconnect</button>` : on(k) ? btn : ""}
    </div>`;
  };
  const meta = (!(conn.instagram || {}).connected || !(conn.facebook || {}).connected) && (on("instagram") || on("facebook"))
    ? `<button class="btn sm pri" data-connect="meta" ${apps.meta && apps.meta.ready ? "" : "disabled title='Set up the Meta app first (Upload apps)'"}>Connect Facebook + Instagram</button>` : "";
  return `<div class="conns">
    ${row("youtube", "YouTube", info.has_client_secret ? `<button class="btn sm pri" id="yt-connect">Connect YouTube</button>` : `<span class="small muted">Set up the YouTube app first</span>`)}
    ${row("tiktok", "TikTok", `<button class="btn sm pri" data-connect="tiktok" ${apps.tiktok && apps.tiktok.ready ? "" : "disabled title='Set up the TikTok app first (Upload apps)'"}>Connect TikTok</button>`)}
    ${row("instagram", "Instagram", meta)}
    ${row("facebook", "Facebook", (conn.instagram || {}).connected ? meta : "")}
    <div id="meta-pages"></div>
  </div>`;
}

function planHtml(queue) {
  if (!queue.length) return `<div class="empty"><b>Nothing planned</b>Pick clips above and press "Add to the plan".</div>`;
  const days = {};
  queue.forEach(p => (days[dayKey(new Date(p.scheduled_time))] ||= []).push(p));
  return Object.keys(days).sort().map(k => `<div class="lbl" style="margin:16px 0 6px">${dayLabel(k)}</div>` + days[k].map(postCard).join("")).join("");
}

function postCard(p) {
  const late = new Date(p.scheduled_time) < Date.now() && ["TO POST", "PARTIAL"].includes(p.status);
  const plats = Object.entries(p.platforms || {});
  const openKey = PUB.open && PUB.open.startsWith(p.id + ":") ? PUB.open.split(":")[1] : null;
  return `<div class="pub-post" data-pid="${esc(p.id)}">
    <video class="q-thumb" src="${media(p.clip_path)}#t=0.001" poster="${poster(p.clip_path)}" preload="metadata" muted playsinline></video>
    <div class="col" style="gap:8px;min-width:0">
      <div class="row"><b class="ttl" style="max-width:340px">${esc(p.title)}</b><span class="chip ${ESTATUS[p.status] || ""}">${esc(p.status)}</span>
        <button class="btn sm" data-openall="${esc(p.id)}" title="Opens every site of this account in its Chrome profile and shows the file in Explorer">Open all sites + file</button>
        <span class="small ${late ? "" : "muted"}" style="${late ? "color:var(--warn)" : ""}">${esc(p.account_name || "")} · ${timeLabel(p.scheduled_time)}${late ? " · time has passed" : ""}</span></div>
      <div class="row">${plats.map(([k, s]) => { const [t, cl] = PSTATUS[s.status] || [s.status, ""]; const ic = PLATS.find(x => x[0] === k)[2];
        return `<button class="plat-btn ${openKey === k ? "on" : ""}" data-open="${esc(p.id)}:${k}" title="${esc(s.note || "")}">${ic} ${esc(PLATS.find(x => x[0] === k)[1])} <span class="chip ${cl}">${t}</span></button>`; }).join("")}</div>
      ${openKey ? platPanel(p, openKey) : ""}
    </div>
    <button class="btn sm ghost danger" data-del="${esc(p.id)}" title="Remove from the plan">✕</button></div>`;
}

function platPanel(p, k) {
  const s = p.platforms[k], label = PLATS.find(x => x[0] === k)[1];
  const when = `${dayLabel(dayKey(new Date(p.scheduled_time)))} at ${timeLabel(p.scheduled_time)}`;
  const how = k === "tiktok" ? "TikTok Studio → Upload → choose the file → paste the caption → switch on <b>Schedule</b>. (TikTok's own scheduler needs a Creator or Business account – free to switch in the TikTok app – and works up to 10 days ahead.)"
    : k === "youtube" ? "YouTube → Upload → choose the file → paste title + description → Visibility → <b>Schedule</b>."
    : "Meta Business Suite → Create reel → choose the file → paste the caption → tick Instagram and Facebook together → <b>Schedule</b>.";
  const manual = ["PLANNED", "FAILED", "UPLOADED_PRIVATE", "POSTED"].includes(s.status);
  return `<div class="pub-panel">
    ${k === "youtube" ? `<div class="row"><input type="text" readonly value="${esc(s.title)}" style="flex:1;min-width:200px"><button class="btn sm" data-copyt="${esc(p.id)}:${k}">Copy title</button></div>` : ""}
    <textarea readonly class="capbox" rows="3" style="width:100%">${esc(s.text)}</textarea>
    <div class="row"><button class="btn sm" data-copy="${esc(p.id)}:${k}">Copy ${k === "youtube" ? "description" : "caption"}</button>
      <button class="btn sm" data-site="${esc(s.link)}" data-aid="${esc(p.account_id)}">Open ${SITE[k]} ↗</button>
      <button class="btn sm" data-reveal="${esc(p.clip_path)}">Show the file</button>
      ${s.status === "FAILED" ? `<button class="btn sm" data-act="${esc(p.id)}:${k}:retry">Try again</button>` : ""}
      ${s.status === "POSTED" ? `<button class="btn sm ghost" data-act="${esc(p.id)}:${k}:unposted">Not posted yet</button>` : manual ? `<button class="btn sm pri" data-act="${esc(p.id)}:${k}:posted">I posted it ✓</button>` : ""}</div>
    ${s.status === "PLANNED" ? `<div class="small muted">Schedule it for <b style="color:var(--tx)">${when}</b>. ${how} The site then posts it by itself, even if this laptop is off.</div>` : ""}
    ${s.note && s.status !== "PLANNED" ? `<div class="small" style="color:${s.status === "FAILED" ? "var(--bad)" : "var(--mu)"}">${esc(s.note)}</div>` : ""}
    ${s.url ? `<div class="small"><a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.url)}</a></div>` : ""}
  </div>`;
}

function openSites(aid, urls) {
  urls = [...new Set(urls)];
  const acc = (S.accounts || []).find(a => a.id === aid);
  if (acc && acc.chrome_profile) {
    api("/api/social/open", { method: "POST", body: { account_id: aid, urls } }).catch(e => toast(errMsg(e), true));
  } else {
    urls.forEach(u => window.open(u, "_blank", "noopener"));
    toast("Opened in your normal browser. Pick a Chrome profile for this account (Edit) to open it already logged in.");
  }
}

function bindPublish(acc, editing) {
  const redo = () => renderSchedule(true);
  const first = $("#acc-first"); if (first) first.onclick = () => { PUB.adding = true; PUB.edit = true; PUB.slotsDraft = null; redo(); };
  $("#acc-add").onclick = () => { PUB.adding = true; PUB.edit = true; PUB.slotsDraft = null; redo(); };
  $$("[data-acc]").forEach(b => b.onclick = () => { PUB.acct = b.dataset.acc; PUB.adding = false; PUB.edit = false; PUB.picks.clear(); redo(); });
  const ed = $("#acc-edit"); if (ed) ed.onclick = () => { PUB.edit = !PUB.edit; PUB.slotsDraft = null; redo(); };
  const cancel = $("#a-cancel"); if (cancel) cancel.onclick = () => { PUB.adding = false; PUB.edit = false; redo(); };
  const sv = $("#a-save"); if (sv) sv.onclick = async () => {
    const name = $("#a-name").value.trim(); if (!name) return toast("Give the account a name", true);
    const slots = $("#a-slots").value.split(",").map(s => s.trim()).filter(Boolean);
    if (slots.some(s => !/^([01]?\d|2[0-3]):[0-5]\d$/.test(s))) return toast("Times look like 11:00, 15:30", true);
    const platforms = {}; PLATS.forEach(([k]) => platforms[k] = { enabled: $(`[data-pl="${k}"]`).checked, handle: $(`[data-hd="${k}"]`).value.trim() });
    if (!Object.values(platforms).some(p => p.enabled)) return toast("Switch on at least one platform", true);
    try {
      const tt = $("#a-ttmode button.on");
      const r = await api("/api/social/accounts", { method: "POST", body: { id: PUB.adding ? null : editing.id, name, max_clips_per_day: +$("#a-max").value || 4,
        schedule_slots: slots.map(s => s.replace(/^(\d):/, "0$1:")).sort(), platforms, chrome_profile: $("#a-prof").value,
        streamers: $("#a-streamers").value.split(",").map(x => x.trim()).filter(Boolean), tiktok_mode: tt ? tt.dataset.v : "direct" } });
      PUB.acct = r.id; PUB.adding = false; PUB.edit = false; toast("Account saved"); redo();
    } catch (e) { toast(errMsg(e), true); }
  };
  const lg = $("#a-login"); if (lg) lg.onclick = async () => { try { await api("/api/social/open", { method: "POST", body: { account_id: editing.id, login: true } }); toast("Chrome opened with that profile – log in on each tab (once)."); } catch (e) { toast(errMsg(e), true); } };
  const del = $("#a-del"); if (del) del.onclick = async () => { if (!confirm(`Delete "${editing.name}" and its saved logins? Its plan entries stay.`)) return; await api("/api/social/accounts/" + editing.id, { method: "DELETE" }); PUB.acct = null; PUB.edit = false; redo(); };

  const ytc = $("#yt-connect"); if (ytc) ytc.onclick = async () => { try { await api(`/api/social/accounts/${acc.id}/connect/youtube`, { method: "POST" }); toast("Finish signing in on the Google page that opened, then come back."); setTimeout(redo, 20000); } catch (e) { toast(errMsg(e), true); } };
  const ys = $("#yt-secret"); if (ys) ys.onchange = async () => { const fd = new FormData(); fd.append("file", ys.files[0]);
    const r = await fetch("/api/social/client-secret", { method: "POST", body: fd }); if (!r.ok) return toast(errMsg(new Error(await r.text())), true); toast("Google client file saved"); redo(); };
  $$("[data-disc]").forEach(b => b.onclick = async () => {
    if (!confirm("Disconnect this platform? Studio forgets the login; nothing is deleted on the platform.")) return;
    await api(`/api/social/accounts/${acc.id}/connect/${b.dataset.disc}`, { method: "DELETE" }); redo();
  });
  $$("[data-connect]").forEach(b => b.onclick = async () => {
    try {
      const r = await api(`/api/social/accounts/${acc.id}/connect/${b.dataset.connect}/start`);
      window.open(r.url, "_blank");
      toast("Sign in on the page that opened. Come back here when it says Connected.");
      // look for the result for a few minutes
      let n = 0; const t = setInterval(async () => {
        n++;
        const list = await api("/api/social/accounts").catch(() => []);
        const a = list.find(x => x.id === acc.id);
        const done = a && (b.dataset.connect === "tiktok" ? (a.conn.tiktok || {}).connected : ((a.conn.instagram || {}).connected || (a.conn.facebook || {}).connected));
        if (done || n > 60) { clearInterval(t); redo(); }
        if (!done && b.dataset.connect === "meta" && n % 3 === 0) {
          const pages = await api(`/api/social/accounts/${acc.id}/meta-pages`).catch(() => []);
          if (pages.length > 1) { clearInterval(t); showPagePicker(acc, pages); }
        }
      }, 3000);
    } catch (e) { toast(errMsg(e), true); }
  });
  $$("[data-copyval]").forEach(b => b.onclick = async () => { await navigator.clipboard.writeText(b.dataset.copyval); toast("Copied"); });
  const tts = $("#tt-save"); if (tts) tts.onclick = async () => {
    try { await api("/api/social/apps/tiktok", { method: "POST", body: { client_key: $("#tt-ck").value, client_secret: $("#tt-cs").value } }); toast("TikTok app saved on this PC"); redo(); }
    catch (e) { toast(errMsg(e), true); }
  };
  const tta = $("#tt-aud"); if (tta) tta.onchange = async () => { await api("/api/social/apps/tiktok", { method: "POST", body: { audited: tta.checked } }).catch(e => toast(errMsg(e), true)); redo(); };
  const mes = $("#me-save"); if (mes) mes.onclick = async () => {
    try { await api("/api/social/apps/meta", { method: "POST", body: { app_id: $("#me-id").value, app_secret: $("#me-sec").value } }); toast("Meta app saved on this PC"); redo(); }
    catch (e) { toast(errMsg(e), true); }
  };
  $$("#a-ttmode button").forEach(b => b.onclick = () => { $$("#a-ttmode button").forEach(x => x.classList.toggle("on", x === b)); });
  const ap = $("#auto-plan"); if (ap) ap.onclick = async () => {
    ap.disabled = true; ap.textContent = "Planning…";
    try {
      const r = await api("/api/social/auto-plan", { method: "POST", body: { mode: "auto" } });
      const box = $("#autoplan-result");
      box.innerHTML = `<div class="card" style="margin-bottom:16px">
        <b>${r.planned.length} clip${r.planned.length === 1 ? "" : "s"} planned</b>${r.skipped.length ? `, ${r.skipped.length} skipped` : ""}
        ${!r.planned.length && !r.skipped.length ? `<div class="small muted" style="margin-top:6px">No kept clips are waiting. Press Keep on the clips you want posted (Clips page), then run this again.</div>` : ""}
        ${r.skipped.length ? `<div class="col small muted" style="margin-top:8px;gap:2px">${r.skipped.slice(0, 12).map(x => `<span>${esc(x.clip)}: ${esc(x.why)}</span>`).join("")}</div>` : ""}
      </div>`;
      setTimeout(() => renderSchedule(true).then(() => { const b2 = $("#autoplan-result"); if (b2) b2.innerHTML = box.innerHTML; }), 50);
    } catch (e) { toast(errMsg(e), true); }
    ap.disabled = false; ap.textContent = "Auto-plan kept clips";
  };

  const dz = $("#dz"); if (dz) {
    dz.onclick = () => $("#dz-in").click(); $("#dz-in").onchange = e => handleFiles(e.target.files);
    dz.ondragover = e => { e.preventDefault(); dz.classList.add("dragover"); }; dz.ondragleave = () => dz.classList.remove("dragover");
    dz.ondrop = e => { e.preventDefault(); dz.classList.remove("dragover"); handleFiles(e.dataTransfer.files); };
  }
  $$("[data-pick]").forEach(i => i.onchange = () => { i.checked ? PUB.picks.add(i.dataset.pick) : PUB.picks.delete(i.dataset.pick); redo(); });
  $$("#when button").forEach(b => b.onclick = () => { PUB.when = b.dataset.w; redo(); });
  $$("#mode button").forEach(b => b.onclick = () => { PUB.mode = b.dataset.m; redo(); });
  const pd = $("#pday"); if (pd) { PUB.day = pd.value; pd.onchange = () => { PUB.day = pd.value; redo(); }; }
  const cp = $("#clear-picks"); if (cp) cp.onclick = () => { PUB.picks.clear(); redo(); };
  const add = $("#do-add"); if (add) add.onclick = async () => {
    const picks = [...PUB.picks].map(p => PUB.lib.find(c => c.path === p)).filter(Boolean);
    if (!picks.length) return;
    let slots = null;
    if (PUB.when === "day") {
      const day = PUB.day || dayKey(new Date()); slots = freeSlots(acc, day);
      if (slots.length < picks.length) return toast(`${acc.name} only has ${slots.length} free time(s) left on ${dayLabel(day)}`, true);
      PUB.day = day;
    }
    add.disabled = true; let ok = 0;
    for (const [i, c] of picks.entries()) {
      const body = { account_id: acc.id, clip_path: c.path, title: c.title || undefined, mode: anyConnected(acc) ? PUB.mode : "plan", meta: c.meta, source: c.source || undefined };
      if (slots) body.scheduled_time = `${PUB.day}T${slots[i]}:00`;
      try { await api("/api/social/schedule", { method: "POST", body }); ok++; PUB.picks.delete(c.path); }
      catch (e) { toast(`${c.name}: ${errMsg(e)}`, true); break; }
    }
    if (ok) toast(`${ok} clip${ok > 1 ? "s" : ""} added to the plan`);
    redo();
  };

  $$("[data-open]").forEach(b => b.onclick = () => { PUB.open = PUB.open === b.dataset.open ? null : b.dataset.open; renderSchedule(true); });
  const find = key => { const [pid, k] = key.split(":"); const p = S.scheduleQueue.find(x => x.id === pid); return p && p.platforms[k]; };
  $$("[data-copy]").forEach(b => b.onclick = async () => { await navigator.clipboard.writeText(find(b.dataset.copy).text); toast("Copied"); });
  $$("[data-copyt]").forEach(b => b.onclick = async () => { await navigator.clipboard.writeText(find(b.dataset.copyt).title); toast("Title copied"); });
  $$("[data-site]").forEach(b => b.onclick = () => openSites(b.dataset.aid, [b.dataset.site]));
  $$("[data-openall]").forEach(b => b.onclick = async () => {
    const p = S.scheduleQueue.find(x => x.id === b.dataset.openall); if (!p) return;
    api("/api/social/reveal", { method: "POST", body: { path: p.clip_path } }).catch(() => {});
    openSites(p.account_id, Object.values(p.platforms).map(s => s.link));
  });
  $$("[data-reveal]").forEach(b => b.onclick = async () => { try { await api("/api/social/reveal", { method: "POST", body: { path: b.dataset.reveal } }); } catch (e) { toast(errMsg(e), true); } });
  $$("[data-act]").forEach(b => b.onclick = async () => { const [pid, k, a] = b.dataset.act.split(":"); try { await api(`/api/social/queue/${pid}/${k}/${a}`, { method: "POST" }); renderSchedule(true); } catch (e) { toast(errMsg(e), true); } });
  $$("[data-del]").forEach(b => b.onclick = async () => { if (!confirm("Remove this post from the plan? Anything already uploaded to a site stays there.")) return; await api("/api/social/queue/" + b.dataset.del, { method: "DELETE" }); renderSchedule(true); });
}

// More than one Facebook Page in the Meta login: ask which one this account uses
function showPagePicker(acc, pages) {
  const box = $("#meta-pages"); if (!box) return;
  box.innerHTML = `<div class="row small" style="gap:8px;margin-top:8px"><span>Which Page does ${esc(acc.name)} post to?</span>
    ${pages.map(p => `<button class="btn sm" data-page="${esc(p.page_id)}">${esc(p.page_name)}${p.ig_username ? " · @" + esc(p.ig_username) : " (no Instagram)"}</button>`).join("")}</div>`;
  $$("[data-page]", box).forEach(b => b.onclick = async () => {
    try { await api(`/api/social/accounts/${acc.id}/meta-page`, { method: "POST", body: { page_id: b.dataset.page } }); toast("Connected"); renderSchedule(true); }
    catch (e) { toast(errMsg(e), true); }
  });
}

/* ---------------- LIVE ---------------- */
async function renderLive(full = true, liveData = null) {
  let st = liveData;
  if (!st) {
    st = await api("/api/live").catch(() => null);
  }
  if (!st) return;

  if (full || !S.campaigns || !S.campaigns.length) {
    S.campaigns = await api("/api/campaigns").catch(() => S.campaigns || []);
  }
  const camps = S.campaigns || [];
  const activeCount = (st.sessions || []).filter(s => s.running).length;
  const bLive = $("#b-live");
  if (bLive) bLive.textContent = activeCount ? `${activeCount} LIVE` : "";

  const fmtDuration = (sec) => {
    if (!sec || isNaN(sec) || sec < 0) return "0s";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m > 0 ? `${m}m ${s}s` : `${s}s`;
  };

  const getStatusChip = (status, running) => {
    if (status === 'completed') return '<span class="chip ok">STREAM FINISHED (100%)</span>';
    if (!running && status !== 'draining') return '<span class="chip">stopped</span>';
    switch (status) {
      case 'draining': return '<span class="chip warn">FINISHING BUFFER</span>';
      case 'paused': return '<span class="chip warn">⏸ PAUSED</span>';
      case 'waiting_network': return '<span class="chip bad">NO INTERNET</span>';
      case 'judging': {
        const prov = (S.sys?.cascade?.active_provider || "").toLowerCase();
        const lbl = prov.includes("nvidia") ? "NVIDIA NIM" : prov.includes("groq") ? "Groq 27B" : prov.includes("gemini") ? "Gemini Flash" : "Cloud AI";
        return `<span class="chip hot">AI JUDGE (${lbl})</span>`;
      }
      case 'transcribing': return '<span class="chip warn">TRANSCRIBING</span>';
      case 'rendering': return '<span class="chip ac">RENDERING 9:16</span>';
      case 'cutting': return '<span class="chip warn">EXTRACTING</span>';
      case 'analyzing': return '<span class="chip blue">ANALYZING HYPE</span>';
      case 'buffering': return '<span class="chip warn">BUFFERING</span>';
      case 'catching_up': return '<span class="chip blue">⏩ CATCHING UP</span>';
      default: return '<span class="chip ok">LIVE LISTENING</span>';
    }
  };

  const getBadgeName = (type) => {
    switch (type) {
      case 'completed': return 'COMPLETE';
      case 'draining': return 'DRAINING';
      case 'paused': return '⏸️ PAUSED';
      case 'network_warn': return 'NETWORK';
      case 'spike': return 'SPIKE';
      case 'transcribing': return 'WHISPER';
      case 'judge_reject': return 'REJECTED';
      case 'judge_approve': return 'APPROVED';
      case 'rendered': return 'EXPORTED';
      default: return 'ℹ️ INFO';
    }
  };

  const renderSingleSessionHtml = (s) => {
    const t = s.telemetry || {};
    const bufSec = t.buffer_seconds || 0;
    const anzSec = t.analyzed_seconds || 0;
    const bufMb = t.buffer_mb || 0;
    const pct = t.progress_pct != null ? t.progress_pct : (s.running ? 100 : 0);
    const status = t.status || (s.running ? 'idle' : 'stopped');
    const isPaused = t.is_paused || status === 'paused';
    const isCompleted = status === 'completed';
    const isDraining = status === 'draining';
    const qualMode = t.quality || 'data_saver';
    const activity = t.activity || (isCompleted ? 'All recorded stream buffer fully analyzed.' : s.running ? 'Listening to stream...' : 'Session stopped');
    const events = t.recent_events || [];

    return `
    <div class="live-session-card ${s.running || isDraining ? 'active' : ''}" data-sid="${esc(s.id)}">
      <div class="row" style="justify-content:space-between;align-items:center">
        <div class="row" style="gap:8px;align-items:center">
          <span class="live-status-wrap">${getStatusChip(status, s.running)}</span>
          <span class="chip" style="font-size:10px;background:rgba(255,255,255,0.06);color:var(--tx)" title="Capture Bandwidth Mode">${esc(qualMode.replace('_', ' '))}</span>
          <b class="ttl" style="max-width:440px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(s.url)}">${esc(s.title || s.url)}</b>
          <span class="muted small">since ${esc(s.started)}</span>
        </div>
        <div class="row live-act-btns" style="gap:8px;align-items:center">
          ${isCompleted
            ? `<span class="chip ok" style="padding:4px 8px;font-size:11px">100% Processed ✓</span>`
            : isDraining
            ? `<span class="chip warn" style="padding:4px 8px;font-size:11px">Finishing Buffer...</span>`
            : isPaused
            ? `<button class="btn sm ok" data-resume="${s.id}">Resume ▶</button>`
            : `<button class="btn sm warn" data-pause="${s.id}">Pause ⏸</button>`
          }
          <button class="btn sm ghost" data-saverec="${s.id}" title="Save full recorded stream buffer (.ts)">Save Recording </button>
          <button class="btn sm danger" data-stop="${s.id}">${isCompleted ? 'Clear ✕' : 'Stop Monitor ⏹'}</button>
        </div>
      </div>

      <!-- Live Buffer & Analysis Progress Bar -->
      <div class="col" style="gap:6px">
        <div class="live-prog-track" title="Buffer Analysis Progress: ${pct}%">
          <div class="live-prog-bar ${s.running && status !== 'idle' && !isPaused && !isCompleted ? 'busy' : ''}" style="width: ${Math.max(2, pct)}%"></div>
        </div>
        <div class="row" style="justify-content:space-between;font-size:12px;color:var(--mu);margin-top:2px">
          <span class="live-prog-text"><b style="color:var(--tx)">${pct}% analyzed</b> (${fmtDuration(anzSec)} of ${fmtDuration(bufSec)} buffer · ${bufMb} MB)</span>
          <span class="live-act-text" style="color:var(--ac);font-weight:600">${esc(activity)}</span>
        </div>
      </div>

      <!-- Live Activity & AI Judge Decision Feed -->
      <div class="col" style="gap:4px">
        <div class="row" style="justify-content:space-between;align-items:center">
          <span class="lbl live-ev-count" style="margin:0">Live Engine & AI Judge Activity (${events.length} events)</span>
          <span class="muted small">${events.length ? 'Real-time decision trace' : 'Waiting for first event...'}</span>
        </div>
        <div class="live-events-feed" data-evsig="${(events || []).map(e => e.time + e.type).join('|')}">
          ${events.length ? events.map(ev => `
            <div class="live-event-row">
              <span class="live-ev-time">${esc(ev.time)}</span>
              <span class="live-ev-badge ${esc(ev.type)}">${getBadgeName(ev.type)}</span>
              <div class="live-ev-msg">
                <span>${esc(ev.text)}</span>
                ${ev.reason ? `<div class="live-ev-reason">AI Judge Note: ${esc(ev.reason)}</div>` : ''}
              </div>
            </div>
          `).join('') : '<div class="muted small" style="padding:6px 0;text-align:center">Actively capturing stream buffer from start — audio scanning runs continuously...</div>'}
        </div>
      </div>
    </div>`;
  };
  const renderSessionsHtml = () => (st.sessions || []).map(renderSingleSessionHtml).join("");

  const renderSingleClipHtml = (c) => {
    const isTwitch = c.streamer_platform === "twitch" || (c.filename && c.filename.includes("twitch"));
    const isYt = c.streamer_platform === "youtube" || (c.filename && (c.filename.includes("yt_") || c.filename.includes("youtube")));
    const streamerLabel = c.streamer_name || (isTwitch ? "twitch" : isYt ? "youtube" : "stream");
    const streamerBadge = isTwitch
      ? `<span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(145,71,255,0.18);color:#bf94ff;border:1px solid rgba(145,71,255,0.3)">${esc(streamerLabel)}</span>`
      : isYt
      ? `<span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,0,0,0.15);color:#ff6b6b;border:1px solid rgba(255,0,0,0.3)">YouTube</span>`
      : `<span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,255,255,0.08);color:var(--tx)">Live</span>`;

    const timeDisplay = c.formatted_time || c.timestamp || "";

    return `
    <div class="clip" data-fn="${esc(c.filename)}">
      ${c.media_deleted ? `
        <div class="phone" style="display:flex;flex-direction:column;align-items:center;justify-content:center;background:rgba(0,0,0,0.4);border-radius:8px;aspect-ratio:9/16;text-align:center;padding:14px">
          <div style="font-size:30px;margin-bottom:8px"></div>
          <b style="font-size:12px;color:var(--ok)">Video File Removed</b>
          <span class="muted small" style="margin-top:4px">${c.freed_mb ? c.freed_mb + ' MB freed' : 'Space freed'}</span>
          <span class="small" style="color:var(--ac);font-weight:600;margin-top:8px">✓ AI Taste Preserved</span>
        </div>
      ` : `
        <div class="phone"><video src="${media(c.path)}#t=0.001" poster="${poster(c.path)}" controls preload="metadata" playsinline></video></div>
      `}
      <div class="body">
        <div class="row" style="gap:5px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
          ${streamerBadge}
          <span class="muted small mono" style="font-size:11px">${esc(timeDisplay)}</span>
          <span class="chip" style="font-size:10px;padding:1px 5px">${Math.round(c.duration || 0)}s</span>
          <span class="chip" style="font-size:10px;padding:1px 5px;background:rgba(255,215,0,0.12);color:#ffd700">★ ${(c.hype_score || 0).toFixed(1)}</span>
        </div>
        <b>${esc(c.hook_title || "")}</b>
        <span class="muted small mono">${esc(c.layout || "9:16 portrait")}</span>
        ${c.sub_scores ? `
          <div class="row" style="gap:4px;margin:3px 0 6px;flex-wrap:wrap">
            <span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,255,255,0.06);color:var(--tx)">Hook ${c.sub_scores.hook ?? "-"}</span>
            <span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,255,255,0.06);color:var(--tx)">Flow ${c.sub_scores.flow ?? "-"}</span>
            <span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,255,255,0.06);color:var(--tx)">Emo ${c.sub_scores.emotion ?? "-"}</span>
            <span class="chip" style="font-size:10px;padding:2px 6px;background:rgba(255,255,255,0.06);color:var(--tx)">Solo ${c.sub_scores.standalone ?? "-"}</span>
          </div>
        ` : ""}

        <!-- AI Training Rating Bar -->
        <div class="rating-box">
          <div class="row" style="justify-content:space-between;align-items:center">
            <span class="small" style="font-weight:600;font-size:11px;color:var(--tx)">Train AI Judge:</span>
            <div class="star-rating" data-fn="${esc(c.filename)}">
              ${[1, 2, 3, 4, 5].map(star => `
                <span class="star-btn ${(c.user_rating || 0) >= star ? 'active' : ''}" data-star="${star}" title="Rate ${star}/5 stars">★</span>
              `).join('')}
              <span class="rating-val small mono" style="margin-left:4px;color:var(--ac);font-weight:bold">${c.user_rating ? c.user_rating + '/5' : 'Rate'}</span>
            </div>
          </div>
          <div class="row" style="gap:4px;flex-wrap:wrap">
            ${[
              ["viral", "Viral Payoff"],
              ["reaction", "Good Reaction"],
              ["cut_early", "Cut Early"],
              ["hollow", "Hollow"]
            ].map(([tag, label]) => `
              <button class="fchip ${(c.user_tag === tag) ? 'on' : ''}" data-tag="${tag}" data-fn="${esc(c.filename)}">${label}</button>
            `).join('')}
          </div>
        </div>

        <div class="capbox">${esc(capText(c.platforms || {}, "tiktok"))}</div>
        <div class="row" style="margin-top:8px;justify-content:space-between;align-items:center">
          ${c.media_deleted ? `
            <span class="muted small">Saved in data/ai_feedback.json</span>
            <button class="btn sm danger" data-delclip="${esc(c.filename)}" data-purge="true" title="Remove this card from view">Remove Card ✕</button>
          ` : `
            <a class="btn sm" href="${media(c.path)}" download>Download </a>
            <button class="btn sm danger" data-delclip="${esc(c.filename)}" data-purge="false" title="Delete video file to free disk storage while keeping AI taste training data">Free Storage </button>
          `}
        </div>
      </div>
    </div>`;
  };

  const renderClipsHtml = () => st.clips.length ? st.clips.map(renderSingleClipHtml).join("") : `<div class="empty" style="grid-column:1/-1"><b>No live clips yet</b>Start watching a live stream above. Clips will automatically appear here as hype moments are clipped!</div>`;

  const updateSessionsInPlace = (sessionsBox) => {
    const sessions = st.sessions || [];
    const currentCards = [...sessionsBox.querySelectorAll(".live-session-card")];
    const currentSids = currentCards.map(c => c.dataset.sid).filter(Boolean);
    const newSids = sessions.map(s => String(s.id));
    if (currentSids.length !== newSids.length || currentSids.some((id, i) => id !== newSids[i])) {
      sessionsBox.innerHTML = renderSessionsHtml();
      return;
    }
    sessions.forEach(s => {
      const card = sessionsBox.querySelector(`.live-session-card[data-sid="${s.id}"]`);
      if (!card) return;
      const t = s.telemetry || {};
      const bufSec = t.buffer_seconds || 0;
      const anzSec = t.analyzed_seconds || 0;
      const bufMb = t.buffer_mb || 0;
      const pct = t.progress_pct != null ? t.progress_pct : (s.running ? 100 : 0);
      const status = t.status || (s.running ? 'idle' : 'stopped');
      const isPaused = t.is_paused || status === 'paused';
      const isCompleted = status === 'completed';
      const isDraining = status === 'draining';
      const activity = t.activity || (isCompleted ? 'All recorded stream buffer fully analyzed.' : s.running ? 'Listening to stream...' : 'Session stopped');
      const events = t.recent_events || [];

      card.className = `live-session-card ${s.running || isDraining ? 'active' : ''}`;
      const statusWrap = card.querySelector(".live-status-wrap");
      if (statusWrap) statusWrap.innerHTML = getStatusChip(status, s.running);

      const actBtns = card.querySelector(".live-act-btns");
      if (actBtns) {
        actBtns.innerHTML = `
          ${isCompleted
            ? `<span class="chip ok" style="padding:4px 8px;font-size:11px">100% Processed ✓</span>`
            : isDraining
            ? `<span class="chip warn" style="padding:4px 8px;font-size:11px">Finishing Buffer...</span>`
            : isPaused
            ? `<button class="btn sm ok" data-resume="${s.id}">Resume ▶</button>`
            : `<button class="btn sm warn" data-pause="${s.id}">Pause ⏸</button>`
          }
          <button class="btn sm ghost" data-saverec="${s.id}" title="Save full recorded stream buffer (.ts)">Save Recording </button>
          <button class="btn sm danger" data-stop="${s.id}">${isCompleted ? 'Clear ✕' : 'Stop Monitor ⏹'}</button>`;
      }

      const progBar = card.querySelector(".live-prog-bar");
      if (progBar) {
        progBar.style.width = Math.max(2, pct) + "%";
        progBar.className = `live-prog-bar ${s.running && status !== 'idle' && !isPaused && !isCompleted ? 'busy' : ''}`;
      }

      const progText = card.querySelector(".live-prog-text");
      if (progText) progText.innerHTML = `<b style="color:var(--tx)">${pct}% analyzed</b> (${fmtDuration(anzSec)} of ${fmtDuration(bufSec)} buffer · ${bufMb} MB)`;

      const actEl = card.querySelector(".live-act-text");
      if (actEl && actEl.textContent !== activity) actEl.textContent = activity;

      const evFeed = card.querySelector(".live-events-feed");
      const evCountEl = card.querySelector(".live-ev-count");
      if (evCountEl) evCountEl.textContent = `Live Engine & AI Judge Activity (${events.length} events)`;
      if (evFeed) {
        const evSig = (events || []).map(e => e.time + e.type).join("|");
        if (evFeed.dataset.evsig !== evSig) {
          evFeed.dataset.evsig = evSig;
          evFeed.innerHTML = events.length ? events.map(ev => `
            <div class="live-event-row">
              <span class="live-ev-time">${esc(ev.time)}</span>
              <span class="live-ev-badge ${esc(ev.type)}">${getBadgeName(ev.type)}</span>
              <div class="live-ev-msg">
                <span>${esc(ev.text)}</span>
                ${ev.reason ? `<div class="live-ev-reason">AI Judge Note: ${esc(ev.reason)}</div>` : ''}
              </div>
            </div>
          `).join('') : '<div class="muted small" style="padding:6px 0;text-align:center">Actively capturing stream buffer from start — audio scanning runs continuously...</div>';
        }
      }
    });
  };

  const updateClipsInPlace = (clipsBox) => {
    const clips = st.clips || [];
    if (!clips.length) {
      if (!clipsBox.querySelector(".empty")) {
        clipsBox.innerHTML = `<div class="empty" style="grid-column:1/-1"><b>No live clips yet</b>Start watching a live stream above. Clips will automatically appear here as hype moments are clipped!</div>`;
      }
      return;
    }
    const emptyEl = clipsBox.querySelector(".empty");
    if (emptyEl) emptyEl.remove();

    // Preserve scroll position of main scroll container
    const prevScrollTop = main ? main.scrollTop : 0;

    const existingCardMap = new Map();
    clipsBox.querySelectorAll(".clip[data-fn]").forEach(el => {
      existingCardMap.set(el.dataset.fn, el);
    });

    const newFnSet = new Set(clips.map(c => c.filename));
    existingCardMap.forEach((el, fn) => {
      if (!newFnSet.has(fn)) {
        const v = el.querySelector("video");
        if (!v || v.paused || v.ended) {
          el.remove();
        }
      }
    });

    // Reconcile and enforce strict descending chronological order without recreating or reloading existing <video> elements
    clips.forEach((c, targetIndex) => {
      let card = existingCardMap.get(c.filename);
      if (!card) {
        const temp = document.createElement("div");
        temp.innerHTML = renderSingleClipHtml(c);
        card = temp.firstElementChild;
        existingCardMap.set(c.filename, card);
        const refNode = clipsBox.children[targetIndex] || null;
        clipsBox.insertBefore(card, refNode);
      } else {
        const v = card.querySelector("video");
        const isPlaying = card.classList.contains("is-playing") || (v && !v.paused && !v.ended);

        const starRating = card.querySelector(".star-rating");
        if (starRating && !card.matches(":hover")) {
          const uRating = c.user_rating || 0;
          starRating.querySelectorAll(".star-btn").forEach(s => {
            const sVal = parseInt(s.dataset.star, 10);
            s.classList.toggle("active", sVal <= uRating);
          });
          const valEl = starRating.querySelector(".rating-val");
          if (valEl) valEl.textContent = uRating ? uRating + '/5' : 'Rate';
        }
        if (!card.matches(":hover")) {
          card.querySelectorAll(".fchip").forEach(fchip => {
            fchip.classList.toggle("on", fchip.dataset.tag === (c.user_tag || ""));
          });
        }
        if (c.media_deleted && !card.dataset.deleted) {
          card.dataset.deleted = "true";
          const phone = card.querySelector(".phone");
          if (phone) {
            phone.outerHTML = `
              <div class="phone" style="display:flex;flex-direction:column;align-items:center;justify-content:center;background:rgba(0,0,0,0.4);border-radius:8px;aspect-ratio:9/16;text-align:center;padding:14px">
                <div style="font-size:30px;margin-bottom:8px"></div>
                <b style="font-size:12px;color:var(--ok)">Video File Removed</b>
                <span class="muted small" style="margin-top:4px">${c.freed_mb ? c.freed_mb + ' MB freed' : 'Space freed'}</span>
                <span class="small" style="color:var(--ac);font-weight:600;margin-top:8px">✓ AI Taste Preserved</span>
              </div>`;
          }
          const actRow = card.querySelector(".body > .row:last-child");
          if (actRow) {
            actRow.innerHTML = `
              <span class="muted small">Saved in data/ai_feedback.json</span>
              <button class="btn sm danger" data-delclip="${esc(c.filename)}" data-purge="true" title="Remove this card from view">Remove Card ✕</button>`;
          }
        }

        // Position check: ONLY move the DOM node if it is not already at targetIndex!
        // NEVER move a card whose video is actively playing!
        const currentChildAtTarget = clipsBox.children[targetIndex];
        if (currentChildAtTarget !== card && !isPlaying) {
          clipsBox.insertBefore(card, currentChildAtTarget || null);
        }
      }
    });

    // Lock scroll position so live polling never forces scroll jump
    if (main && prevScrollTop > 0 && Math.abs(main.scrollTop - prevScrollTop) > 2) {
      main.scrollTop = prevScrollTop;
    }

    const badge = $("#live-clip-count-badge");
    if (badge) badge.textContent = `${clips.length} Clips`;
  };

  const setupDelegatedListeners = () => {
    const sessionsBox = $("#live-sessions-box");
    const clipsBox = $("#live-clips-box");

    if (clipsBox) {
      // Manage single active video playback and prevent video interruption
      clipsBox.addEventListener("play", (e) => {
        const vid = e.target;
        if (vid && vid.tagName === "VIDEO") {
          clipsBox.querySelectorAll("video").forEach(other => {
            if (other !== vid && !other.paused) other.pause();
          });
          const card = vid.closest(".clip");
          if (card) {
            clipsBox.querySelectorAll(".clip.is-playing").forEach(c => c.classList.remove("is-playing"));
            card.classList.add("is-playing");
          }
        }
      }, true);

      clipsBox.addEventListener("pause", (e) => {
        const vid = e.target;
        if (vid && vid.tagName === "VIDEO") {
          const card = vid.closest(".clip");
          if (card) card.classList.remove("is-playing");
        }
      }, true);

      clipsBox.addEventListener("ended", (e) => {
        const vid = e.target;
        if (vid && vid.tagName === "VIDEO") {
          const card = vid.closest(".clip");
          if (card) card.classList.remove("is-playing");
        }
      }, true);
    }

    if (sessionsBox) {
      sessionsBox.onclick = async (e) => {
        const pauseBtn = e.target.closest("[data-pause]");
        if (pauseBtn) {
          try {
            await api(`/api/live/${pauseBtn.dataset.pause}/pause`, { method: "POST" });
            toast("Session paused (progress safely saved)");
            renderLive(false);
          } catch (err) { toast(err.message, true); }
          return;
        }
        const resumeBtn = e.target.closest("[data-resume]");
        if (resumeBtn) {
          try {
            await api(`/api/live/${resumeBtn.dataset.resume}/resume`, { method: "POST" });
            toast("Session resumed · Continuing live capture");
            renderLive(false);
          } catch (err) { toast(err.message, true); }
          return;
        }
        const saveRecBtn = e.target.closest("[data-saverec]");
        if (saveRecBtn) {
          try {
            toast("Saving full stream recording to clips/recordings/...");
            const res = await api(`/api/live/${saveRecBtn.dataset.saverec}/save`, { method: "POST" });
            toast(`Full recording saved: ${res.filename} (${res.size_mb} MB) ✓`);
          } catch (err) { toast(err.message, true); }
          return;
        }
        const stopBtn = e.target.closest("[data-stop]");
        if (stopBtn) {
          if (!confirm("Stop monitoring this live stream? Buffer and clips are kept safely.")) return;
          const sid = stopBtn.dataset.stop;
          try {
            await api("/api/live/" + sid, { method: "DELETE" });
            toast("Monitoring stopped · Recording buffer & clips safely kept ✓");
            if (S.live && S.live.sessions) {
              S.live.sessions = S.live.sessions.filter(s => String(s.id) !== String(sid));
            }
            await renderLive(true);
          } catch (err) {
            toast(err.message, true);
          }
          return;
        }
      };
    }

    if (clipsBox) {
      clipsBox.onclick = async (e) => {
        const starBtn = e.target.closest(".star-btn");
        if (starBtn) {
          const parent = starBtn.closest(".star-rating");
          const fn = parent.dataset.fn;
          const star = parseInt(starBtn.dataset.star, 10);
          parent.querySelectorAll(".star-btn").forEach(s => {
            const sVal = parseInt(s.dataset.star, 10);
            s.classList.toggle("active", sVal <= star);
          });
          const valEl = parent.querySelector(".rating-val");
          if (valEl) valEl.textContent = star + "/5";
          const clipObj = (st.clips || []).find(c => c.filename === fn);
          if (clipObj) clipObj.user_rating = star;
          try {
            await api("/api/clips/feedback", { method: "POST", body: { filename: fn, rating: star } });
            toast(`Rated ${star}/5 · AI judge trained with feedback!`);
          } catch (err) { toast(err.message, true); }
          return;
        }
        const fchip = e.target.closest(".fchip");
        if (fchip) {
          const fn = fchip.dataset.fn;
          const tag = fchip.dataset.tag;
          const isAlreadyOn = fchip.classList.contains("on");
          const card = fchip.closest(".clip");
          if (card) {
            card.querySelectorAll(`.fchip[data-fn="${fn}"]`).forEach(c => c.classList.remove("on"));
          }
          if (!isAlreadyOn) fchip.classList.add("on");
          const newTag = isAlreadyOn ? "" : tag;
          const clipObj = (st.clips || []).find(c => c.filename === fn);
          if (clipObj) clipObj.user_tag = newTag;
          try {
            await api("/api/clips/feedback", { method: "POST", body: { filename: fn, rating: 0, tag: newTag } });
            if (newTag) toast(`Tagged "${fchip.textContent.trim()}" · AI feedback recorded!`);
          } catch (err) { toast(err.message, true); }
          return;
        }
        const delBtn = e.target.closest("[data-delclip]");
        if (delBtn) {
          const fn = delBtn.dataset.delclip;
          const isPurge = delBtn.dataset.purge === "true";
          const promptMsg = isPurge
            ? "Remove this card from view?"
            : "Delete video media to free storage space? Your AI training rating and feedback will be permanently preserved.";
          if (!confirm(promptMsg)) return;
          try {
            await api("/api/live/clips/" + fn + (isPurge ? "?purge=true" : ""), { method: "DELETE" });
            toast(isPurge ? "Card removed" : "Video file deleted · AI taste feedback safely preserved in ai_feedback.json ✓");
            renderLive(false);
          } catch (err) { toast(err.message, true); }
          return;
        }
      };
    }
  };

  if (!full && $("#live-sessions-box") && $("#live-clips-box")) {
    updateSessionsInPlace($("#live-sessions-box"));
    updateClipsInPlace($("#live-clips-box"));
    return;
  }

  const curSens = S.liveSens || (st.sensitivity != null ? String(st.sensitivity) : "2.2");
  main.innerHTML = `
  <div class="head">
    <div>
      <h1>Live Stream Clipper</h1>
      <p>Records a live stream and auto-clips viral hype moments in real-time. Clips land here automatically.</p>
    </div>
  </div>
  <div class="card col" style="margin-bottom:18px;gap:12px">
    <div class="row" style="gap:10px">
      <input type="text" id="lurl" placeholder="https://www.youtube.com/live/... or https://twitch.tv/..." style="flex:2;min-width:260px">
      <select id="lcamp" style="flex:1;min-width:160px"><option value="">No campaign</option>${camps.map(c => `<option value="${esc(c.id)}">${esc(c.name || c.id)}</option>`).join("")}</select>
      <button class="btn pri" id="lgo">Start watching</button>
    </div>
    <div class="row" style="gap:14px;align-items:center;flex-wrap:wrap">
      <span class="lbl" style="margin:0">Bandwidth Mode:</span>
      <div class="seg acc" id="lqual">
        ${[
          ["data_saver", "Data Saver (720p) · ~75% less data"],
          ["ultra_saver", "Ultra Saver (480p) · ~90% less data"],
          ["source", "Full Quality (1080p source)"]
        ].map(([v, l]) =>
          `<button data-v="${v}" class="${(S.liveQual || 'data_saver') === v ? "on" : ""}">${l}</button>`
        ).join("")}
      </div>
      <span class="muted small">Data Saver cuts 36 GB down to ~8 GB while rendering 1080x1920 mobile clips.</span>
    </div>
    <div class="row" style="gap:14px;align-items:center;flex-wrap:wrap">
      <span class="lbl" style="margin:0">Sensitivity:</span>
      <div class="seg acc" id="lsens">
        ${LIVE_SENS.map(([v, l]) =>
          `<button data-v="${v}" class="${nearestSens(curSens) === v ? "on" : ""}">${l}</button>`
        ).join("")}
      </div>
      <span class="muted small">"Picky" stops filler clips and strictly waits for screaming, massive reactions, or genuine hype spikes.</span>
    </div>
  </div>
  <div id="live-sessions-box">${renderSessionsHtml()}</div>
  <div class="row" style="justify-content:space-between;align-items:center;margin:28px 0 12px">
    <div class="row" style="gap:10px;align-items:center">
      <h3 style="margin:0;font-size:18px;font-weight:700">Live Generated Clips</h3>
      <span class="chip ok" id="live-clip-count-badge" style="font-size:12px;font-weight:600">${st.clips.length} Clips</span>
      <span class="muted small">Chronological order (Newest first)</span>
    </div>
  </div>
  <div class="clips" id="live-clips-box" data-count="${st.clips.length}" data-sig="${(st.clips || []).map(c => `${c.filename}:${c.hook_title || ''}:${c.duration || 0}`).join('|')}" style="margin-top:4px">${renderClipsHtml()}</div>`;

  $$("#lqual button").forEach(b => b.onclick = () => {
    $$("#lqual button").forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    S.liveQual = b.dataset.v;
    localStorage.setItem("clip_live_qual", b.dataset.v);
  });

  $$("#lsens button").forEach(b => b.onclick = async () => {
    $$("#lsens button").forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    S.liveSens = b.dataset.v;
    localStorage.setItem("clip_live_sens", b.dataset.v);
    try {
      const res = await api("/api/live/sensitivity", { method: "POST", body: { sensitivity: parseFloat(b.dataset.v) } });
      const n = res.sessions_updated || 0;
      toast(`Sensitivity saved: ${b.textContent.trim()} (${b.dataset.v})${n > 0 ? ` · ${n} live stream(s) updated` : ""}`);
    } catch (e) {
      toast(`Sensitivity saved: ${b.textContent.trim()}`);
    }
  });

  $("#lgo").onclick = async () => {
    const url = $("#lurl").value.trim();
    if (!url) return toast("Paste a stream link", true);
    const sens = parseFloat($("#lsens .on")?.dataset?.v || S.liveSens || "2.2");
    const qual = $("#lqual .on")?.dataset?.v || S.liveQual || "data_saver";
    try {
      await api("/api/live", { method: "POST", body: { url, campaign_id: $("#lcamp").value || null, sensitivity: sens, quality: qual } });
      toast("Watching " + url + ` (${qual.replace('_', ' ')} · Sens: ${sens})`);
      renderLive(true);
    } catch (e) { toast(e.message, true); }
  };
  setupDelegatedListeners();
}

/* ---------------- CAMPAIGNS ---------------- */
async function renderCampaigns() {
  const [camps, accs] = await Promise.all([
    api("/api/campaigns").catch(() => []),
    api("/api/social/accounts").catch(() => [])
  ]);
  S.campaigns = camps;
  S.accounts = accs;
  const cur = S.campaigns.find(c => c.id === S.arg) || (S.arg === "new" ? {} : S.campaigns[0] || {});
  const list = v => (v || []).join(", ");
  const ov = cur.overlay || {};
  main.innerHTML = `
  <div class="head"><div><h1>Campaigns</h1><p>Each campaign's rules get applied to every clip automatically.</p></div><span class="sp"></span><a class="btn pri" href="#campaigns/new">${ic("plus", 15)}New campaign</a></div>
  <div class="grid2" style="grid-template-columns:280px 1fr">
    <div class="camp-list">${S.campaigns.map(c => {
      const a = S.accounts.find(x => x.id === c.assigned_account_id);
      return `<a href="#campaigns/${c.id}" class="${c.id === cur.id ? "on" : ""}"><b>${esc(c.name || c.id)}</b><small>${esc(c.streamer || "")} ${c.platform ? "· " + esc(c.platform) : ""}${a ? " · " + esc(a.name) : ""}</small></a>`;
    }).join("") || '<div class="empty">No campaigns yet</div>'}</div>
    <div class="card"><div class="formgrid">
      <div class="col"><span class="lbl">Campaign name</span><input type="text" id="c-name" value="${esc(cur.name)}" placeholder="e.g. Streamer GTA 6 clipping"></div>
      <div class="col"><span class="lbl">Streamer</span><input type="text" id="c-streamer" value="${esc(cur.streamer)}"></div>
      <div class="col"><span class="lbl">Platform</span><select id="c-platform">${["twitch", "youtube", "kick"].map(p => `<option ${cur.platform === p ? "selected" : ""}>${p}</option>`).join("")}</select></div>
      <div class="col"><span class="lbl">Caption style</span><select id="c-preset">${((S.sys || {}).presets || ["classic_yellow"]).map(p => `<option ${cur.preset === p ? "selected" : ""}>${p}</option>`).join("")}</select></div>
      <div class="col"><span class="lbl">Min length (s)</span><input type="number" id="c-min" value="${cur.min_clip_length ?? 15}"></div>
      <div class="col"><span class="lbl">Max length (s)</span><input type="number" id="c-max" value="${cur.max_clip_length ?? 180}"></div>
      <div class="col"><span class="lbl">Required hashtags</span><input type="text" id="c-tags" value="${esc(list(cur.required_hashtags))}" placeholder="#ad, #streamer"></div>
      <div class="col"><span class="lbl">Allowed platforms</span><input type="text" id="c-plats" value="${esc(list(cur.allowed_upload_platforms))}" placeholder="tiktok, youtube, instagram, x"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Assigned Creator Account</span>
        <select id="c-acct">
          <option value="">-- No Account Linked --</option>
          ${S.accounts.map(a => `<option value="${esc(a.id)}" ${cur.assigned_account_id === a.id ? "selected" : ""}>${esc(a.name)}</option>`).join("")}
        </select>
      </div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Required disclosure</span><input type="text" id="c-disc" value="${esc(cur.required_disclosure)}"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Rules from the campaign brief</span><textarea id="c-rules" style="font-family:inherit;min-height:90px">${esc(cur.rules_note)}</textarea></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Campaign overlay image (PNG path, optional)</span><input type="text" id="c-ov" value="${esc(ov.image_path)}" placeholder="C:\\path\\to\\campaign_sticker.png"></div>
      <div class="col"><span class="lbl">Overlay X</span><input type="text" id="c-ox" value="${esc(ov.x ?? "(W-w)/2")}"></div>
      <div class="col"><span class="lbl">Overlay Y / width</span><div class="row"><input type="text" id="c-oy" value="${esc(ov.y ?? 120)}" style="flex:1"><input type="text" id="c-ow" value="${esc(ov.width ?? 300)}" style="flex:1"></div></div>
    </div><hr><div class="row"><button class="btn pri" id="c-save">Save campaign</button>${cur.id ? `<button class="btn danger" id="c-del">Delete</button>` : ""}</div></div>
  </div>`;
  const csv = id => $(id).value.split(",").map(s => s.trim()).filter(Boolean);
  $("#c-save").onclick = async () => {
    if (!$("#c-name").value.trim()) return toast("Give it a name", true);
    const body = { id: cur.id || null, name: $("#c-name").value.trim(), streamer: $("#c-streamer").value.trim(), platform: $("#c-platform").value, preset: $("#c-preset").value,
      min_clip_length: +$("#c-min").value || 15, max_clip_length: +$("#c-max").value || 180, required_hashtags: csv("#c-tags"), allowed_upload_platforms: csv("#c-plats"),
      assigned_account_id: $("#c-acct").value || null,
      required_disclosure: $("#c-disc").value.trim(), rules_note: $("#c-rules").value, risk_words: cur.risk_words,
      overlay: $("#c-ov").value.trim() ? { image_path: $("#c-ov").value.trim(), x: $("#c-ox").value, y: $("#c-oy").value, width: +$("#c-ow").value || -1 } : null };
    try { const r = await api("/api/campaigns", { method: "POST", body }); toast("Saved"); location.hash = "#campaigns/" + r.id; renderCampaigns(); } catch (e) { toast(e.message, true); }
  };
  if ($("#c-del")) $("#c-del").onclick = async () => { if (!confirm("Delete this campaign?")) return; await api("/api/campaigns/" + cur.id, { method: "DELETE" }); location.hash = "#campaigns"; };
}

/* ---------------- BOUNTIES ---------------- */
const BOUNTIES = { filter: "all", adding: false, sig: "" };

function renderAccountHandlesPreview(acc) {
  if (!acc) return '<span class="small muted">No account selected</span>';
  const pl = acc.platforms || {};
  const activeHandles = PLATS.filter(([k]) => (pl[k] || {}).enabled && (pl[k] || {}).handle).map(([k, l, ic]) => {
    return `<span class="plat-pill active" style="padding:2px 8px;font-size:11px" title="${l}: ${esc(pl[k].handle)}">${ic} ${esc(pl[k].handle)}</span>`;
  });
  if (!activeHandles.length) {
    return `<div class="small muted" style="margin-top:2px"><span style="color:var(--warn)">No handles configured</span> · <a href="#schedule" style="color:var(--ac);text-decoration:underline">Configure @handles in Publish</a></div>`;
  }
  return `<div class="row small" style="gap:4px;flex-wrap:wrap;margin-top:4px">${activeHandles.join("")}</div>`;
}

async function renderBounties(force = true) {
  const [bounties, accounts, camps] = await Promise.all([
    api("/api/bounties").catch(() => []),
    api("/api/social/accounts").catch(() => []),
    api("/api/campaigns").catch(() => [])
  ]);
  S.bounties = bounties;
  S.accounts = accounts;
  S.campaigns = camps;

  const bBounties = $("#b-bounties");
  if (bBounties) bBounties.textContent = bounties.filter(b => b.status === "HOT").length ? "HOT" : "";

  const f = BOUNTIES.filter;
  let filtered = bounties;
  if (f === "hot") filtered = bounties.filter(b => b.status === "HOT");
  else if (f === "vyro") filtered = bounties.filter(b => b.source === "vyro");
  else if (f === "whop") filtered = bounties.filter(b => b.source === "whop");
  else if (f === "discord") filtered = bounties.filter(b => b.source === "discord");
  else if (f === "cliptech") filtered = bounties.filter(b => b.source === "cliptech");
  else if (f === "linked") filtered = bounties.filter(b => b.assigned_account_id);

  const totalPool = bounties.reduce((acc, b) => {
    const m = (b.pool_size || "").match(/\$([\d,]+)/);
    return acc + (m ? parseInt(m[1].replace(/,/g, ""), 10) : 0);
  }, 0);

  main.innerHTML = `
  <div class="head">
    <div>
      <h1>Bounties & Creator Rewards</h1>
      <p>Keep track of clipping reward pools (Vyro, Whop, streamer Discords). Link each one to your creator account so clips post under the right name.</p>
    </div>
    <div class="row" style="gap:8px">
      <button class="btn ${BOUNTIES.adding ? "" : "pri"}" id="bounty-toggle-add">${BOUNTIES.adding ? "Close form" : `${ic("plus", 15)}Add bounty`}</button>
      <a class="btn" href="#schedule">Manage Accounts (${accounts.length})</a>
    </div>
  </div>


  ${!accounts.length ? `
  <div class="card" style="border-color:var(--warn);background:rgba(255,180,0,0.06);margin-bottom:16px">
    <div class="row" style="justify-content:space-between;align-items:center">
      <div>
        <b style="color:var(--warn)">No Creator Accounts Configured Yet</b>
        <div class="small muted" style="margin-top:2px">Set up your creator accounts (YouTube channel, TikTok handle, IG reels, FB page) in Publish & Schedule so you can link them to these bounties.</div>
      </div>
      <a class="btn sm pri" href="#schedule">${ic("plus", 15)}Add Your First Account</a>
    </div>
  </div>` : `
  <div class="row small muted" style="margin-bottom:14px;gap:12px;align-items:center;flex-wrap:wrap;background:var(--s1);padding:10px 14px;border-radius:var(--r);border:1px solid var(--line)">
    <span><b>${bounties.length}</b> Opportunities Available</span>
    <span>•</span>
    <span><b>$${totalPool.toLocaleString()}+</b> in Tracked Reward Pools</span>
    <span>•</span>
    <span><b>${accounts.length}</b> Account Profile${accounts.length === 1 ? "" : "s"} Ready</span>
    <span style="flex:1"></span>
    <span class="small">Link bounties below to auto-route clips into that account's schedule.</span>
  </div>`}

  ${BOUNTIES.adding ? bountyAddForm(accounts) : ""}

  <div class="row" style="margin-bottom:18px;gap:8px;flex-wrap:wrap">
    <div class="seg" id="bounty-filters">
      ${[
        ["all", "All Bounties (" + bounties.length + ")"],
        ["hot", "Hot Pools (" + bounties.filter(b => b.status === "HOT").length + ")"],
        ["vyro", "Vyro"],
        ["discord", "Streamer Discords"],
        ["whop", "Whop Rewards"],
        ["cliptech", "Clip.tech"],
        ["linked", "My Linked Bounties (" + bounties.filter(b => b.assigned_account_id).length + ")"]
      ].map(([k, label]) => `<button data-bf="${k}" class="${BOUNTIES.filter === k ? "on" : ""}">${label}</button>`).join("")}
    </div>
  </div>

  <div class="bounties-grid">
    ${filtered.length ? filtered.map(b => bountyCardHtml(b, accounts)).join("") : `<div class="empty" style="grid-column:1/-1;padding:32px"><b>No bounties in this category</b>Try switching the filter above or click "Add Custom Bounty".</div>`}
  </div>`;

  bindBounties(accounts);
}

function bountyAddForm(accounts) {
  return `<div class="card" style="margin-bottom:20px;border-color:var(--ac)">
    <div class="lbl" style="margin-bottom:12px">Add Custom Streamer Bounty / Discord Announcement</div>
    <div class="formgrid">
      <div class="col"><span class="lbl">Bounty Title</span><input type="text" id="b-title" placeholder="e.g. Kai Cenat Monthly Clipper Rewards"></div>
      <div class="col"><span class="lbl">Streamer or Organization</span><input type="text" id="b-streamer" placeholder="e.g. Kai Cenat, AMP, Adin Ross"></div>
      <div class="col"><span class="lbl">Source Type</span>
        <select id="b-source">
          <option value="discord">Streamer Discord Pool</option>
          <option value="vyro">Vyro Creator Campaign</option>
          <option value="whop">Whop Content Rewards</option>
          <option value="cliptech">Clip.tech Bounty</option>
          <option value="kick">Kick Creator Pool</option>
          <option value="custom">Other / Custom</option>
        </select>
      </div>
      <div class="col"><span class="lbl">Source Display Name</span><input type="text" id="b-sourcename" placeholder="e.g. Adin Discord, Kick Bounty"></div>
      <div class="col"><span class="lbl">Payout Rate</span><input type="text" id="b-payout" placeholder="e.g. $3.00 CPM or $15,000 Leaderboard"></div>
      <div class="col"><span class="lbl">Total Pool Size</span><input type="text" id="b-pool" placeholder="e.g. $10,000 Monthly Pool"></div>
      <div class="col"><span class="lbl">Budget Remaining</span><input type="text" id="b-budget" placeholder="e.g. Active this month / $18k left"></div>
      <div class="col"><span class="lbl">Status</span>
        <select id="b-status">
          <option value="HOT">HOT (Active / High Reward)</option>
          <option value="ACTIVE">ACTIVE (Open)</option>
        </select>
      </div>
      <div class="col"><span class="lbl">Source Stream Platform</span>
        <select id="b-platform">
          <option value="twitch">Twitch</option>
          <option value="kick">Kick</option>
          <option value="youtube">YouTube</option>
        </select>
      </div>
      <div class="col"><span class="lbl">Allowed Upload Platforms (comma-separated)</span><input type="text" id="b-plats" value="tiktok, youtube, instagram" placeholder="tiktok, youtube, instagram, facebook"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Required Hashtags (comma-separated)</span><input type="text" id="b-tags" placeholder="#kaicenat, #amp, #twitchclips"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Bounty / Discord Link</span><input type="text" id="b-url" placeholder="https://discord.gg/... or https://vyro.com/..."></div>
      <div class="col"><span class="lbl">Min Clip Length (s)</span><input type="number" id="b-min" value="15"></div>
      <div class="col"><span class="lbl">Max Clip Length (s)</span><input type="number" id="b-max" value="60"></div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Link to Creator Account</span>
        <select id="b-acct">
          <option value="">-- No Account Linked Yet --</option>
          ${accounts.map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("")}
        </select>
      </div>
      <div class="col" style="grid-column:1/-1"><span class="lbl">Rules / Submission Notes</span>
        <textarea id="b-rules" style="font-family:inherit;min-height:70px" placeholder="Submission instructions, view verification rules, bot commands..."></textarea>
      </div>
    </div>
    <div class="row" style="margin-top:14px;gap:8px">
      <button class="btn pri" id="bounty-save">Save Bounty</button>
      <button class="btn" id="bounty-cancel">Cancel</button>
    </div>
  </div>`;
}

function bountyCardHtml(b, accounts) {
  const linkedAcc = accounts.find(a => a.id === b.assigned_account_id);

  return `<div class="bounty-card ${b.status === "HOT" ? "hot" : ""} ${b.assigned_account_id ? "linked" : ""}">
    <div class="row" style="justify-content:space-between;align-items:flex-start;flex-wrap:nowrap">
      <div class="row" style="gap:6px;flex-wrap:wrap;min-width:0">
        <span class="chip ${b.source === "discord" ? "acc" : "ok"}">${esc(b.source_name || b.source)}</span>
        ${b.status === "HOT" ? '<span class="chip warn">HOT</span>' : '<span class="chip ok">Active</span>'}
        ${b.is_imported ? '<span class="chip ac" title="Imported as local campaign preset">Campaign Ready</span>' : ""}
      </div>
      <button class="btn sm ghost danger" data-del-bounty="${esc(b.id)}" title="Delete bounty">✕</button>
    </div>

    <div>
      <div class="small muted" style="margin-bottom:2px">${esc(b.streamer || "")} · ${esc(b.platform || "stream")}</div>
      <b style="font-size:16px;color:var(--tx);line-height:1.3">${esc(b.title)}</b>
    </div>

    <div>
      <div class="bounty-payout">${esc(b.payout_rate || "Payout not added")}</div>
      <div class="bounty-pool">${esc(b.pool_size || "") + (b.budget_remaining ? " · " + esc(b.budget_remaining) : "")}</div>
    </div>

    <div class="col" style="gap:6px">
      <div class="row small" style="gap:4px;flex-wrap:wrap">
        ${(b.allowed_platforms || []).map(p => `<span class="plat-pill active" style="padding:2px 8px;font-size:11px">${p === "youtube" ? "▶ Shorts" : p === "tiktok" ? "♪ TikTok" : p === "instagram" ? "◎ Reels" : p === "facebook" ? "f Reels" : p}</span>`).join("")}
      </div>
      <div class="row small" style="gap:4px;flex-wrap:wrap">
        ${(b.required_hashtags || []).map(h => `<span class="chip" style="font-size:11px">${esc(h)}</span>`).join("")}
      </div>
    </div>

    <div class="small muted" style="background:var(--s2);padding:8px 10px;border-radius:6px;max-height:64px;overflow-y:auto;white-space:pre-wrap;line-height:1.4">${esc(b.rules_note || "Follow streamer rules and submit posted links.")}</div>

    <div class="bounty-acct-box">
      <div class="row" style="justify-content:space-between;align-items:center">
        <span class="lbl" style="margin:0">Assigned Creator Account</span>
        ${linkedAcc ? `<span class="small ok" style="color:var(--ac);font-weight:700">✓ Linked to ${esc(linkedAcc.name)}</span>` : `<span class="small muted">Not linked</span>`}
      </div>
      <div class="row" style="gap:6px">
        <select class="bounty-acct-sel" data-bid="${esc(b.id)}" style="flex:1">
          <option value="">-- No Account Linked --</option>
          ${accounts.map(a => `<option value="${esc(a.id)}" ${b.assigned_account_id === a.id ? "selected" : ""}>${esc(a.name)}</option>`).join("")}
        </select>
        ${b.assigned_account_id ? `<button class="btn sm ghost" data-unlink="${esc(b.id)}" title="Unlink account">✕</button>` : ""}
      </div>
      ${renderAccountHandlesPreview(linkedAcc)}
    </div>

    <div class="row" style="justify-content:space-between;margin-top:auto;padding-top:12px;border-top:1px solid var(--line);gap:8px">
      <a class="btn sm ghost" href="${esc(b.url || "#")}" target="_blank" rel="noopener">Open Bounty ↗</a>
      <div class="row" style="gap:6px">
        <button class="btn sm ${b.is_imported ? "ghost" : ""}" data-import-bounty="${esc(b.id)}">${b.is_imported ? "Re-import" : "Import Campaign"}</button>
        <button class="btn sm pri" data-clip-bounty="${esc(b.id)}">Start Clipping </button>
      </div>
    </div>
  </div>`;
}

function bindBounties(accounts) {
  const tog = $("#bounty-toggle-add");
  if (tog) tog.onclick = () => { BOUNTIES.adding = !BOUNTIES.adding; renderBounties(true); };
  const can = $("#bounty-cancel");
  if (can) can.onclick = () => { BOUNTIES.adding = false; renderBounties(true); };

  $$("#bounty-filters button").forEach(b => {
    b.onclick = () => {
      BOUNTIES.filter = b.dataset.bf;
      renderBounties(true);
    };
  });

  const sv = $("#bounty-save");
  if (sv) {
    sv.onclick = async () => {
      const title = $("#b-title").value.trim();
      if (!title) return toast("Give the bounty a title", true);
      const csv = id => $(id).value.split(",").map(s => s.trim()).filter(Boolean);
      const body = {
        title,
        streamer: $("#b-streamer").value.trim(),
        source: $("#b-source").value,
        source_name: $("#b-sourcename").value.trim() || $("#b-source").value,
        payout_rate: $("#b-payout").value.trim(),
        pool_size: $("#b-pool").value.trim(),
        budget_remaining: $("#b-budget").value.trim(),
        status: $("#b-status").value,
        platform: $("#b-platform").value,
        allowed_platforms: csv("#b-plats").map(s => s.toLowerCase()),
        required_hashtags: csv("#b-tags"),
        min_clip_length: +$("#b-min").value || 15,
        max_clip_length: +$("#b-max").value || 180,
        url: $("#b-url").value.trim(),
        rules_note: $("#b-rules").value.trim(),
        assigned_account_id: $("#b-acct").value || null,
      };
      try {
        await api("/api/bounties", { method: "POST", body });
        BOUNTIES.adding = false;
        toast("Custom bounty added!");
        renderBounties(true);
      } catch (e) {
        toast(e.message || "Failed to save bounty", true);
      }
    };
  }

  $$(".bounty-acct-sel").forEach(sel => {
    sel.onchange = async () => {
      const bid = sel.dataset.bid;
      const acctId = sel.value || null;
      try {
        await api(`/api/bounties/${bid}/link-account`, { method: "POST", body: { account_id: acctId } });
        const b = (S.bounties || []).find(x => x.id === bid);
        if (b) b.assigned_account_id = acctId;
        const acc = accounts.find(a => a.id === acctId);
        toast(acctId ? `Linked to ${acc ? acc.name : acctId}` : "Account unlinked");
        renderBounties(true);
      } catch (e) {
        toast(e.message || "Failed to link account", true);
      }
    };
  });

  $$("[data-unlink]").forEach(btn => {
    btn.onclick = async () => {
      const bid = btn.dataset.unlink;
      try {
        await api(`/api/bounties/${bid}/link-account`, { method: "POST", body: { account_id: null } });
        toast("Account unlinked");
        renderBounties(true);
      } catch (e) {
        toast(e.message || "Failed to unlink account", true);
      }
    };
  });

  $$("[data-import-bounty]").forEach(btn => {
    btn.onclick = async () => {
      const bid = btn.dataset.importBounty;
      const b = (S.bounties || []).find(x => x.id === bid);
      btn.disabled = true;
      try {
        await api(`/api/bounties/${bid}/import`, { method: "POST", body: { account_id: b ? b.assigned_account_id : null } });
        toast(`Imported "${b ? b.title : bid}" as campaign preset!`);
        renderBounties(true);
      } catch (e) {
        toast(e.message || "Failed to import", true);
        btn.disabled = false;
      }
    };
  });

  $$("[data-clip-bounty]").forEach(btn => {
    btn.onclick = async () => {
      const bid = btn.dataset.clipBounty;
      const b = (S.bounties || []).find(x => x.id === bid);
      btn.disabled = true;
      btn.textContent = "Setting up…";
      try {
        if (!b.is_imported) {
          await api(`/api/bounties/${bid}/import`, { method: "POST", body: { account_id: b.assigned_account_id || null } });
        }
        S.draft.camp = bid;
        if (b.assigned_account_id) {
          PUB.acct = b.assigned_account_id;
        }
        toast(`Campaign "${b.title}" selected! Ready to clip.`);
        location.hash = "#new";
      } catch (e) {
        toast(e.message || "Failed to start clipping", true);
        btn.disabled = false;
        btn.textContent = "Start Clipping ";
      }
    };
  });

  $$("[data-del-bounty]").forEach(btn => {
    btn.onclick = async () => {
      const bid = btn.dataset.delBounty;
      if (!confirm("Delete this bounty?")) return;
      try {
        await api(`/api/bounties/${bid}`, { method: "DELETE" });
        toast("Bounty removed");
        renderBounties(true);
      } catch (e) {
        toast(e.message || "Failed to delete", true);
      }
    };
  });
}

/* ---------------- SETTINGS ---------------- */
async function renderSettings() {
  const s = S.sys = await api("/api/system");
  const models = s.ollama.models || [];
  const curSens = s.default_sensitivity || localStorage.getItem("clip_default_sens") || "Medium";
  const curLiveSens = s.live_sensitivity != null ? String(s.live_sensitivity) : (localStorage.getItem("clip_live_sens") || "2.2");
  const cas = s.cascade || {};
  const localOnlyModels = models.filter(m => !m.startsWith("groq-") && !m.startsWith("nvidia-") && !m.startsWith("gemini-"));
  const engineOptions = [
    { id: "nvidia-nemotron", name: "NVIDIA NIM (Nemotron 3.5 & MiniMax Flash · Priority)" },
    { id: "groq-qwen27b", name: "Groq Cloud (Qwen 27B · Instant ~0.8s Priority)" },
    { id: "gemini-flash", name: "Google Gemini (Gemini 3.8 Flash Priority)" },
    { id: "auto", name: "Auto Cascade (Fastest Available · Groq -> NVIDIA -> Gemini -> Local)" },
    ...localOnlyModels.map(m => ({ id: m, name: `Local GPU: ${m}` }))
  ];
  const curModel = s.llm.model || "nvidia-nemotron";
  main.innerHTML = `
  <div class="head"><div><h1>Settings</h1><p>Saved to config/user_overrides.yaml. Your main config file is never rewritten.</p></div></div>
  <div class="grid2">
    <div class="card col" style="gap:16px">
      <div class="row" style="justify-content:space-between"><div><b>Cloud AI Cascade Judge</b><div class="muted small">Uses free ultra-fast cloud models (Groq LPU ~0.8s, NVIDIA Nemotron, Gemini) with seamless offline local GPU fallback.</div></div>
        <label class="switch"><input type="checkbox" id="s-llm" ${s.llm.enabled ? "checked" : ""}><span></span></label></div>
      <div class="row" style="gap:6px;flex-wrap:wrap;margin:-4px 0 6px">
        <span class="chip ${cas.providers_configured?.groq ? 'ok' : 'warn'}">Groq Cloud: ${cas.providers_configured?.groq ? 'Connected' : 'No key'}</span>
        <span class="chip ${cas.providers_configured?.nvidia ? 'ok' : 'warn'}">NVIDIA NIM: ${cas.providers_configured?.nvidia ? 'Connected' : 'No key'}</span>
        <span class="chip ${cas.providers_configured?.gemini ? 'ok' : 'warn'}">Google Gemini: ${cas.providers_configured?.gemini ? 'Connected' : 'No key'}</span>
        <span class="chip ok">Local GPU: Ready</span>
      </div>
      <div class="col"><span class="lbl">Primary AI Judge Engine</span>
        <select id="s-model">
          ${engineOptions.map(opt => `<option value="${esc(opt.id)}" ${opt.id === curModel ? "selected" : ""}>${esc(opt.name)}</option>`).join("")}
        </select>
        <span class="small muted">Your selected AI engine is prioritized. If busy or rate-limited, CLIP AUTO automatically cascades to the other tiers so no clips are lost.</span></div>
      <hr>
      <div class="col"><span class="lbl">Whisper model</span><select id="s-whisper">${["large-v3", "large-v3-turbo", "distil-large-v3", "medium"].map(m => `<option ${m === s.whisper_model ? "selected" : ""}>${m}</option>`).join("")}</select>
        <span class="muted small">large-v3 = most accurate. large-v3-turbo = much faster, nearly as good. Good pick for launch day.</span></div>
      <hr>
      <div class="col"><span class="lbl">Default Run Sensitivity</span>
        <div class="seg acc" id="s-defsens">${[["High", "Loose (1.5)"], ["Medium", "Normal (2.0)"], ["Low", "Picky (2.5)"]].map(([v, l]) => `<button data-v="${v}" class="${curSens === v ? "on" : ""}">${l}</button>`).join("")}</div>
        <span class="muted small">Default hype spike threshold used when starting new VOD runs.</span></div>
    </div>
    <div class="card col" style="gap:16px">
      <div class="row" style="justify-content:space-between"><div><b>Progress bar</b><div class="muted small">Thin bar along the bottom that fills as the clip plays. Keeps people watching to the end.</div></div>
        <label class="switch"><input type="checkbox" id="s-bar" ${s.polish.progress_bar ? "checked" : ""}><span></span></label></div>
      <div class="col"><span class="lbl">Framed layout zoom</span><div class="seg acc" id="s-asp">${[["16:9", "Full frame"], ["4:3", "Slight zoom"], ["1:1", "Big zoom"]].map(([v, l]) => `<button data-v="${v}" class="${s.gameplay_aspect === v ? "on" : ""}">${l}</button>`).join("")}</div>
        <span class="muted small">How much of the 16:9 game frame to keep in the gameplay layout. More zoom = bigger on a phone.</span></div>
      <hr>
      <div class="col"><span class="lbl">Live Stream Clipper Sensitivity</span>
        <div class="seg acc" id="s-livesens">${LIVE_SENS.map(([v, l]) => `<button data-v="${v}" class="${nearestSens(curLiveSens) === v ? "on" : ""}">${l}</button>`).join("")}</div>
        <span class="muted small">Sensitivity for live stream monitoring. Updates running live monitors immediately.</span></div>
      <hr><button class="btn pri" id="s-save">Save settings ✓</button>
    </div>
  </div>`;

  const doSave = async (silent = false) => {
    const aspBtn = $("#s-asp .on");
    const defSensBtn = $("#s-defsens .on");
    const liveSensBtn = $("#s-livesens .on");
    const payload = {
      llm_enabled: $("#s-llm").checked,
      llm_model: $("#s-model").value,
      whisper_model: $("#s-whisper").value,
      progress_bar: $("#s-bar").checked,
      gameplay_aspect: aspBtn ? aspBtn.dataset.v : "16:9",
      default_sensitivity: defSensBtn ? defSensBtn.dataset.v : "Medium",
      live_sensitivity: liveSensBtn ? parseFloat(liveSensBtn.dataset.v) : 2.2,
    };
    if (liveSensBtn) {
      localStorage.setItem("clip_live_sens", liveSensBtn.dataset.v);
      S.liveSens = liveSensBtn.dataset.v;
    }
    if (defSensBtn) {
      localStorage.setItem("clip_default_sens", defSensBtn.dataset.v);
    }
    try {
      await api("/api/settings", { method: "POST", body: payload });
      toast(silent ? "Setting saved" : "Settings saved ✓");
      refreshSys();
    } catch (e) {
      toast(e.message, true);
    }
  };

  $("#s-llm").onchange = () => doSave(true);
  $("#s-model").onchange = () => doSave(true);
  $("#s-whisper").onchange = () => doSave(true);
  $("#s-bar").onchange = () => doSave(true);
  $$("#s-asp button").forEach(b => b.onclick = () => {
    $$("#s-asp button").forEach(x => x.classList.toggle("on", x === b));
    doSave(true);
  });
  $$("#s-defsens button").forEach(b => b.onclick = () => {
    $$("#s-defsens button").forEach(x => x.classList.toggle("on", x === b));
    doSave(true);
  });
  $$("#s-livesens button").forEach(b => b.onclick = () => {
    $$("#s-livesens button").forEach(x => x.classList.toggle("on", x === b));
    doSave(true);
  });
  $("#s-save").onclick = () => doSave(false);
}

/* ---------------- boot ---------------- */
document.addEventListener("keydown", e => S.keys && ["review", "clips"].includes(S.route) && S.keys(e));
document.addEventListener("play", e => {
  if (e.target && e.target.tagName === "VIDEO") {
    const isModal = e.target.closest("#studio-editor-modal");
    document.querySelectorAll("video").forEach(v => {
      if (isModal) {
        if (!v.closest("#studio-editor-modal") && !v.paused) v.pause();
      } else {
        if (v !== e.target && !v.closest("#studio-editor-modal") && !v.paused) v.pause();
      }
    });
  }
}, true);
(async () => { await Promise.all([refresh(), refreshSys()]); route(); setInterval(refresh, 2000); setInterval(refreshSys, 10000); })();
