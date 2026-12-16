(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const RESOURCES = ["wood", "brick", "sheep", "wheat", "ore"];
  const RES = {
    wood:  { name: "Wood",  hi: "#37963e", lo: "#1d5d24", icon: "i-wood" },
    brick: { name: "Brick", hi: "#e06740", lo: "#b44120", icon: "i-brick" },
    sheep: { name: "Sheep", hi: "#97d24a", lo: "#6ca525", icon: "i-sheep" },
    wheat: { name: "Wheat", hi: "#f6c940", lo: "#d59a18", icon: "i-wheat" },
    ore:   { name: "Ore",   hi: "#8d9ba8", lo: "#5b6976", icon: "i-ore" },
    desert:{ name: "Desert",hi: "#ebd6a0", lo: "#ceb372", icon: "i-desert" },
  };
  const PLAYER = {
    red:  { hi: "#f14f46", lo: "#be261f", name: "Red" },
    blue: { hi: "#2e96f0", lo: "#1462b0", name: "Blue" },
  };
  const DEV = {
    KNIGHT: { name: "Knight", icon: "i-knight" },
    YEAR_OF_PLENTY: { name: "Year of Plenty", icon: "i-yop" },
    MONOPOLY: { name: "Monopoly", icon: "i-monopoly" },
    ROAD_BUILDING: { name: "Road Building", icon: "i-road" },
    VICTORY_POINT: { name: "Victory Point", icon: "i-vp" },
  };
  const DEV_ORDER = ["KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING", "VICTORY_POINT"];
  const COSTS = {
    road: ["wood", "brick"],
    settlement: ["wood", "brick", "sheep", "wheat"],
    city: ["wheat", "wheat", "ore", "ore", "ore"],
    dev: ["sheep", "wheat", "ore"],
  };
  const SQRT3 = Math.sqrt(3);

  const state = {
    snap: null,
    pendingMatch: null,
    user: null,
    stats: null,
    authMode: "login",
    busy: false,
    starting: false,
    mode: null,
    discardNeed: -1,
    discardSelected: {},
    picker: null,
    toastTimer: null,
    winnerId: null,
    lastRevision: -1,
    board: null,
    timerKind: null,
    timerEndsAt: 0,
    timerTotal: 0,
    timerExpiredRev: -1,
    wasMovingRobber: false,
    robberReadyAt: 0,
    presets: [],
    selectedPreset: 0,
  };

  // ---------------------------------------------------------------- fetch/poll

  async function api(path, body) {
    const init = body === undefined ? { credentials: "same-origin" } : {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    };
    const response = await fetch(path, init);
    let data = null;
    try { data = await response.json(); } catch (_) {}
    if (!response.ok || (data && data.error && response.status >= 400)) {
      throw new Error((data && data.error) || `${response.status} ${response.statusText}`);
    }
    return data;
  }

  function toast(text, bad = false) {
    const node = $("#toast");
    node.textContent = text;
    node.classList.toggle("bad", bad);
    node.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => node.classList.remove("show"), 3000);
  }

  function gameId() { return state.snap && state.snap.id; }

  async function sendAction(index, clearMode = true, expectedType = null) {
    if (state.busy || !state.snap) return;
    const rev = state.snap.revision;
    const matched = (state.snap.actions || []).find((a) => a.index === index);
    const expType = expectedType || (matched ? matched.type : null);
    state.busy = true;
    renderControls();
    renderDice();
    try {
      const payload = { game: gameId(), index, revision: rev };
      if (expType) payload.expectedType = expType;
      const snap = await api("/api/action", payload);
      if (clearMode) state.mode = null;
      applySnapshot(snap);
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      renderControls();
      renderDice();
    }
  }

  async function resignGame() {
    if (state.busy || !state.snap || state.snap.turn.over) return;
    const match = state.snap.match || {};
    const msg = match.paired && match.leg === 1
      ? "Resign Game 1? This counts as a loss for Game 1 and moves you to Game 2 on the same board."
      : "Resign this game? This counts as a loss.";
    if (!window.confirm(msg)) return;
    state.busy = true;
    try {
      const snap = await api("/api/resign", { game: gameId() });
      applySnapshot(snap);
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      renderControls();
    }
  }

  // ---------------------------------------------------------------- auth & stats

  async function refreshMe() {
    try {
      const data = await api("/api/me");
      state.user = data.user || null;
      state.stats = data.stats || null;
    } catch (_) {
      state.user = null;
      state.stats = null;
    }
    renderAccountUI();
  }

  function renderAccountUI() {
    const btn = $("#accountBtn");
    const label = $("#accountBtnText");
    if (state.user) {
      const g = (state.stats && state.stats.games) || { wins: 0, losses: 0 };
      btn.classList.add("signed-in");
      label.textContent = `${state.user.username} (${g.wins}–${g.losses})`;
    } else {
      btn.classList.remove("signed-in");
      label.textContent = "Sign in";
    }
    if ($("#statsModal").classList.contains("open") && state.user) {
      renderStatsModal();
    }
    updateWinnerRecordBanner();
  }

  function setAuthMode(mode) {
    state.authMode = mode;
    for (const tab of $$("[data-auth-tab]")) {
      tab.classList.toggle("active", tab.dataset.authTab === mode);
    }
    const isReg = mode === "register";
    $("#authHeading").textContent = isReg ? "Create account" : "Sign in";
    $("#authSubmitBtn").textContent = isReg ? "Create account" : "Sign in";
    $("#authPassword").setAttribute("autocomplete", isReg ? "new-password" : "current-password");
    $("#authError").textContent = "";
  }

  function openAuthModal(mode = "login") {
    setAuthMode(mode);
    $("#authError").textContent = "";
    $("#authModal").classList.add("open");
    setTimeout(() => $("#authUsername").focus(), 40);
  }

  async function submitAuth(event) {
    event.preventDefault();
    const username = $("#authUsername").value.trim();
    const password = $("#authPassword").value;
    const endpoint = state.authMode === "register" ? "/api/register" : "/api/login";
    const btn = $("#authSubmitBtn");
    const prev = btn.textContent;
    btn.disabled = true;
    btn.textContent = state.authMode === "register" ? "Creating…" : "Signing in…";
    $("#authError").textContent = "";
    try {
      const data = await api(endpoint, { username, password });
      state.user = data.user;
      state.stats = data.stats;
      $("#authPassword").value = "";
      $("#authModal").classList.remove("open");
      renderAccountUI();
      await resumeOrStartMatch();
    } catch (error) {
      $("#authError").textContent = error.message;
    } finally {
      btn.disabled = false;
      btn.textContent = prev;
    }
  }

  async function logout() {
    const oldId = gameId();
    try {
      await api("/api/logout", {});
    } catch (_) {}
    if (oldId) api("/api/close", { game: oldId }).catch(() => {});
    state.user = null;
    state.stats = null;
    state.snap = null;
    state.pendingMatch = null;
    state.winnerId = null;
    closeAllModals();
    renderAccountUI();
    openAuthModal("login");
  }

  async function openStatsModal() {
    if (!state.user) return openAuthModal("login");
    await refreshMe();
    renderStatsModal();
    $("#statsModal").classList.add("open");
  }

  function renderStatsModal() {
    if (!state.user) return;
    const stats = state.stats || {
      games: { wins: 0, losses: 0, total: 0, winRate: null },
      seat0: { wins: 0, losses: 0, total: 0 },
      seat1: { wins: 0, losses: 0, total: 0 },
      recentGames: [],
    };
    $("#statsUsername").textContent = state.user.username;
    const wr = stats.games.winRate != null ? `${Math.round(stats.games.winRate * 1000) / 10}%` : "—";
    $("#statsKpis").innerHTML = `
      <div class="kpi-card">
        <span>Record</span>
        <b>${stats.games.wins}–${stats.games.losses}</b>
        <small>${stats.games.total} game${stats.games.total === 1 ? "" : "s"}</small>
      </div>
      <div class="kpi-card">
        <span>Win rate</span>
        <b>${wr}</b>
        <small>All opponents</small>
      </div>
      <div class="kpi-card">
        <span>As Red</span>
        <b>${stats.seat0.wins}–${stats.seat0.losses}</b>
        <small>1st seat</small>
      </div>
      <div class="kpi-card">
        <span>As Blue</span>
        <b>${stats.seat1.wins}–${stats.seat1.losses}</b>
        <small>2nd seat</small>
      </div>`;

    const pendingBox = $("#statsPending");
    const pending = stats.pendingMatch || null;
    const playingPendingLeg2 = Boolean(
      pending && state.snap && state.snap.match
      && state.snap.match.id === pending.id
      && state.snap.match.leg === 2
      && !state.snap.turn.over
    );
    if (pendingBox) {
      if (pending && pending.leg1 && !playingPendingLeg2) {
        const l1 = pending.leg1;
        const l1Text = l1.humanWon ? "You won Game 1" : `${opponentName(pending.search)} won Game 1`;
        pendingBox.innerHTML = `
          <div class="pending-match-banner">
            <div class="pending-match-copy">
              <b>Game 2 of 2 waiting</b>
              <span>${l1Text} (${l1.humanVp}–${l1.botVp}) · Same board, flipped seats</span>
            </div>
            <button type="button" class="primary" id="statsResumeLeg2Btn">Play Game 2</button>
          </div>`;
        $("#statsResumeLeg2Btn").onclick = () => playNextLeg({ matchId: pending.id });
      } else {
        pendingBox.innerHTML = "";
      }
    }

    const history = $("#statsHistory");
    const games = stats.recentGames || [];
    if (!games.length) {
      history.innerHTML = `<div class="empty-note">No completed games yet.</div>`;
      return;
    }
    history.innerHTML = games.map((g) => {
      const badgeClass = g.humanWon ? "badge-win" : "badge-loss";
      const badgeText = g.humanWon ? "Win" : "Loss";
      const seat = g.humanSeat === 0 ? "Red (1st)" : "Blue (2nd)";
      const when = new Date(g.finishedAt * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
      const detail = `${seat}${g.resigned ? " · resigned" : ""}`;
      return `<div class="history-row">
        <span class="badge ${badgeClass}">${badgeText}</span>
        <div class="history-main">
          <div class="history-title">You ${g.humanVp} – ${g.botVp} ${escapeHtml(g.versionShort)}</div>
          <div class="history-sub">${detail}</div>
        </div>
        <div><span class="muted" style="font-size:11px">${when}</span></div>
      </div>`;
    }).join("");
  }

  // ---------------------------------------------------------------- presets

  async function loadConfig() {
    try {
      const cfg = await api("/api/config");
      state.presets = Array.isArray(cfg.presets) ? cfg.presets : [];
      renderPresetSelect();
    } catch (_) {}
  }

  function renderPresetSelect() {
    const sel = $("#presetSelect");
    if (!sel || !state.presets.length) return;
    sel.innerHTML = state.presets.map((p, idx) =>
      `<option value="${idx}" title="${escapeHtml(p.note || p.name)}">${escapeHtml(p.short || p.name)}</option>`
    ).join("");
    sel.value = String(state.selectedPreset);
  }

  function syncPresetFromSnap(snap) {
    if (!snap || !snap.config || !state.presets.length) return;
    const idx = state.presets.findIndex((p) => p.search === snap.config.search);
    if (idx >= 0) {
      state.selectedPreset = idx;
      const sel = $("#presetSelect");
      if (sel) sel.value = String(idx);
    }
  }

  function activePreset() {
    return state.presets[state.selectedPreset] || state.presets[0] || null;
  }

  // ---------------------------------------------------------------- match lifecycle

  function opponentName(search = state.snap?.config.search) {
    return search === "immunity" ? "Immunity" : "Clairo";
  }

  function showLoadingBoard(message = "Setting up match…") {
    $("#turnPillText").textContent = message;
    $("#promptPanel").innerHTML = `
      <div class="prompt-top">
        <span class="prompt-kicker">${opponentName(activePreset()?.search || "immunity")} · 1v1</span>
        <span class="prompt-sub">2-game paired board</span>
      </div>
      <div class="prompt-title">${escapeHtml(message)}</div>`;
    $("#controlsPanel").innerHTML = `<div class="dock-note"><span class="spin"></span> ${escapeHtml(message)}</div>`;
  }

  async function resumeOrStartMatch() {
    if (state.starting) return;
    if (!state.user) return openAuthModal("login");
    state.starting = true;
    showLoadingBoard("Loading game…");
    try {
      const data = await api("/api/active");
      state.pendingMatch = (data && data.pendingMatch) || null;
      if (data && data.game) {
        closeAllModals();
        state.winnerId = null;
        state.mode = null;
        state.discardNeed = -1;
        state.discardSelected = {};
        applySnapshot(data.game);
        return;
      }
      if (state.pendingMatch && state.pendingMatch.leg1) {
        closeAllModals();
        state.snap = null;
        state.winnerId = null;
        state.mode = null;
        state.discardNeed = -1;
        state.discardSelected = {};
        renderPendingMatch(state.pendingMatch);
        return;
      }
    } catch (_) {
      // Fall through to starting a new match if restore fails.
    } finally {
      state.starting = false;
    }
    await startMatch();
  }

  async function startMatch() {
    if (state.starting) return;
    if (!state.user) return openAuthModal("login");
    state.starting = true;
    const oldId = gameId();
    closeAllModals();
    showLoadingBoard("Dealing board…");
    try {
      const payload = { paired: true };
      const preset = activePreset();
      if (preset) {
        payload.search = preset.search;
        payload.opening = preset.opening;
      }
      if (oldId) payload.reuseBotFrom = oldId;
      const snap = await api("/api/new", payload);
      state.pendingMatch = null;
      state.winnerId = null;
      state.mode = null;
      state.discardNeed = -1;
      state.discardSelected = {};
      if (oldId && oldId !== snap.id) {
        api("/api/close", { game: oldId }).catch(() => {});
      }
      applySnapshot(snap);
      toast("Game 1 of 2 — you play Red and go first.");
    } catch (error) {
      toast(error.message, true);
      $("#turnPillText").textContent = "Could not start match";
    } finally {
      state.starting = false;
    }
  }

  async function requestNewMatch() {
    if (!state.user) return openAuthModal("login");
    if (state.snap && !state.snap.turn.over) {
      if (!window.confirm("Start a new match? The current unfinished game will not be recorded.")) {
        return;
      }
    } else if ((state.snap && state.snap.match && state.snap.match.canNextLeg) || state.pendingMatch) {
      if (!window.confirm("You have Game 2 of your paired match waiting (same board, flipped seats). Start a new match instead? You can still finish Game 2 later from Record.")) {
        return;
      }
    }
    await startMatch();
  }

  async function playNextLeg({ game = null, matchId = null } = {}) {
    if (state.busy || state.starting) return;
    state.busy = true;
    const btn = $("#nextLegBtn");
    const prevText = btn ? btn.textContent : "";
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = `<span class="spin"></span> Starting Game 2…`;
    }
    try {
      const payload = {};
      if (game) payload.game = game;
      if (matchId) payload.matchId = matchId;
      const snap = await api("/api/next-leg", payload);
      closeAllModals();
      state.pendingMatch = null;
      state.winnerId = null;
      state.mode = null;
      state.discardNeed = -1;
      state.discardSelected = {};
      applySnapshot(snap);
      const seatCopy = snap.humanSeat === 1 ? `${opponentName()} goes first as Red.` : "You go first as Red.";
      toast(`Game 2 of 2 — same board, seats flipped. ${seatCopy}`);
    } catch (error) {
      toast(error.message, true);
    } finally {
      state.busy = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = prevText || "Play Game 2 (Flipped)";
      }
    }
  }

  // ---------------------------------------------------------------- snapshot

  function syncTimerFromSnap(snap) {
    const t = snap && snap.turn && snap.turn.timer;
    if (t && snap.turn.humanTurn && !snap.turn.over) {
      state.timerKind = t.kind;
      state.timerTotal = Number(t.total) || (t.kind === "roll" ? 20 : 60);
      state.timerEndsAt = performance.now() + Math.max(0, Number(t.remaining) || 0) * 1000;
    } else {
      state.timerKind = null;
      state.timerTotal = 0;
      state.timerEndsAt = 0;
    }
  }

  function applySnapshot(snap) {
    if (!snap) return;
    const changed = !state.snap || state.snap.id !== snap.id || state.snap.revision !== snap.revision;
    const nowRobber = Boolean(snap.turn && snap.turn.humanTurn && snap.turn.movingRobber && !snap.turn.over);
    if (nowRobber && !state.wasMovingRobber) {
      // Brief touch-guard after rolling a 7 or playing Knight so stray double-taps / layout shifts
      // cannot accidentally place the robber on your own tile.
      state.robberReadyAt = performance.now() + 400;
    }
    state.wasMovingRobber = nowRobber;
    state.snap = snap;
    syncPresetFromSnap(snap);
    syncTimerFromSnap(snap);
    if (!changed) {
      renderTurnPill();
      renderTimer();
      return;
    }
    state.lastRevision = snap.revision;
    state.timerExpiredRev = -1;
    if (!snap.turn.humanTurn || snap.turn.over) {
      state.mode = null;
      $("#tradeModal").classList.remove("open");
      $("#pickerModal").classList.remove("open");
    }
    renderAll();
  }

  async function poll() {
    if (!state.snap || state.snap.turn.over || state.busy || state.starting || $("#authModal").classList.contains("open")) return;
    try {
      const snap = await api(`/api/state?game=${encodeURIComponent(state.snap.id)}`);
      applySnapshot(snap);
    } catch (error) {
      if (/gone away|404/.test(error.message)) {
        state.snap = null;
        if (state.user) resumeOrStartMatch();
      }
    }
  }

  function renderAll() {
    renderPlayers();
    renderDice();
    renderLog();
    renderBoard();
    renderHand();
    renderPrompt();
    renderControls();
    renderTurnPill();
    renderMatchPill();
    renderTimer();
    renderDiscard();
    renderWinner();
  }

  // ---------------------------------------------------------------- players / dice / log

  function renderPlayers() {
    const snap = state.snap;
    if (!snap) return;
    const active = snap.turn.currentSeat;
    $("#playersPanel").innerHTML = `
      <div class="players-list">
        ${snap.players.map((player) => {
          const palette = PLAYER[player.color] || PLAYER.red;
          const knights = (player.playedCards && player.playedCards[0]) || 0;
          const awards = [
            player.hasRoad ? `<span class="award"><svg><use href="#i-road"/></svg>Longest Road (${player.longestRoad})</span>` : "",
            player.hasArmy ? `<span class="award"><svg><use href="#i-crown"/></svg>Largest Army (${knights})</span>` : "",
          ].join("");
          const displayName = !player.isBot && state.user ? state.user.username : player.name;
          const initial = player.isBot ? "C" : (displayName[0] || "Y").toUpperCase();
          return `<div class="player-card ${player.color} ${player.seat === active ? "active" : ""}">
            <div class="avatar ${player.color}">${escapeHtml(initial)}</div>
            <div class="player-info">
              <div class="player-name">${escapeHtml(displayName)} <span class="tag">${escapeHtml(player.seatOrder)} · ${palette.name}</span></div>
              <div class="player-counters">
                <span class="p-stat" title="Resource cards"><svg><use href="#i-card"/></svg>${player.resourceCount}</span>
                <span class="p-stat" title="Development cards"><svg><use href="#i-vp"/></svg>${player.devCount}</span>
                <span class="p-stat ${player.hasArmy ? "highlight" : ""}" title="Knights played"><svg><use href="#i-knight"/></svg>${knights}</span>
                <span class="p-stat ${player.hasRoad ? "highlight" : ""}" title="Longest road"><svg><use href="#i-road"/></svg>${player.longestRoad}</span>
              </div>
              ${awards ? `<div class="awards">${awards}</div>` : ""}
            </div>
            <div class="player-vp"><b>${player.vp}</b><span>/ 15 VP</span></div>
          </div>`;
        }).join("")}
      </div>`;
  }

  const DIE_PIPS = {
    1: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    2: [1, 0, 0, 0, 0, 0, 0, 0, 1],
    3: [1, 0, 0, 0, 1, 0, 0, 0, 1],
    4: [1, 0, 1, 0, 0, 0, 1, 0, 1],
    5: [1, 0, 1, 0, 1, 0, 1, 0, 1],
    6: [1, 0, 1, 1, 0, 1, 1, 0, 1],
  };

  function splitDicePair(total, seed) {
    if (total == null || total < 2 || total > 12) return [3, 4];
    const pairs = [];
    for (let a = 1; a <= 6; a += 1) {
      const b = total - a;
      if (b >= 1 && b <= 6) pairs.push([a, b]);
    }
    return pairs[Math.abs(seed || 0) % pairs.length] || [3, 4];
  }

  function renderDieFace(value, isSeven, idle = false) {
    const mask = DIE_PIPS[value] || DIE_PIPS[1];
    return `<div class="die-cube${isSeven ? " seven" : ""}${idle ? " idle" : ""}">${mask.map((on) =>
      `<span class="die-pip${on ? "" : " off"}"></span>`).join("")}</div>`;
  }

  function renderDice() {
    const snap = state.snap;
    if (!snap) return;
    const dock = $("#dicePanel");
    const total = snap.turn.dice;
    const roll = snap.turn.humanTurn && !snap.turn.over && !state.busy ? actionOf("ROLL") : null;
    const [d1, d2] = splitDicePair(total, snap.turn.rawTurns);
    const isSeven = total === 7;
    const hot = total === 6 || total === 8 || total === 7;
    dock.classList.toggle("clickable", Boolean(roll));
    dock.title = roll ? "Tap to roll dice (Space)" : (total != null ? `Last roll: ${total}` : "Dice");
    dock.onclick = roll ? () => sendAction(roll.index, true, "ROLL") : null;
    dock.innerHTML = `
      ${total == null ? renderDieFace(5, false, true) + renderDieFace(2, false, true) : renderDieFace(d1, isSeven) + renderDieFace(d2, isSeven)}
      <div class="dice-sum-badge">
        <span>${roll ? "Roll" : "Last"}</span>
        <b class="${hot ? "hot" : ""}">${total == null ? "—" : total}</b>
      </div>`;
  }

  function renderLogCards(cards) {
    if (!Array.isArray(cards) || !cards.length) return "";
    return `<span class="log-cards">${cards.map((res) => {
      const palette = RES[res];
      if (!palette) return "";
      return `<span class="log-card" style="background:${palette.lo}" title="${palette.name}"><svg><use href="#${palette.icon}"/></svg></span>`;
    }).join("")}</span>`;
  }

  function renderLog() {
    const snap = state.snap;
    if (!snap) return;
    const human = snap.players.find((p) => !p.isBot);
    const bot = snap.players.find((p) => p.isBot);
    const humanColor = human ? human.color : "red";
    const botColor = bot ? bot.color : "blue";
    const humanMark = state.user ? state.user.username[0].toUpperCase() : "Y";
    const log = $("#log");
    const events = snap.events.slice(-80);
    log.innerHTML = events.map((event) => {
      const actor = event.actor || "game";
      const cls = actor === "human" ? `human-${humanColor}` : actor === "bot" ? `bot-${botColor}` : actor;
      const mark = actor === "human" ? humanMark : actor === "bot" ? "C" : actor === "error" ? "!" : "•";
      let body = escapeHtml(event.text);
      if (event.give && event.get) {
        body += ` ${renderLogCards(event.give)}<span class="log-arrow">→</span>${renderLogCards(event.get)}`;
      } else if (event.cards) {
        body += ` ${renderLogCards(event.cards)}`;
      }
      return `<div class="log-row"><span class="log-mark ${cls}">${escapeHtml(mark)}</span><span class="log-text">${body}</span></div>`;
    }).join("");
    log.scrollTop = log.scrollHeight;
  }

  // ---------------------------------------------------------------- board

  function tileCenter(coord) {
    const [q, r] = coord;
    return { x: SQRT3 * (q + r / 2), y: 1.5 * r };
  }

  function vertex(center, index) {
    const angle = (30 - index * 60) * Math.PI / 180;
    return { x: center.x + Math.cos(angle), y: center.y + Math.sin(angle) };
  }

  function edgeKey(edge) { return `${edge[0]}-${edge[1]}`; }

  function coordKey(coord) { return coord.join(","); }

  function computeBoard(board) {
    const land = board.tiles.filter((tile) => tile.kind === "land");
    const centers = new Map();
    const nodeAcc = new Map();
    const tiles = [];
    for (const tile of land) {
      const center = tileCenter(tile.coord);
      centers.set(coordKey(tile.coord), center);
      const corners = tile.nodes.map((_, index) => vertex(center, index));
      tile.nodes.forEach((node, index) => {
        const point = corners[index];
        const acc = nodeAcc.get(node) || { x: 0, y: 0, n: 0 };
        acc.x += point.x; acc.y += point.y; acc.n += 1;
        nodeAcc.set(node, acc);
      });
      tiles.push({ tile, center, corners });
    }
    const nodes = new Map();
    for (const [id, acc] of nodeAcc) nodes.set(id, { x: acc.x / acc.n, y: acc.y / acc.n });
    const edges = new Map();
    for (const edge of board.edges) {
      const a = nodes.get(edge[0]), b = nodes.get(edge[1]);
      if (a && b) edges.set(edgeKey(edge), { a, b, edge });
    }
    const ports = board.ports.map((port) => {
      const center = tileCenter(port.coord);
      const a = nodes.get(port.edge[0]), b = nodes.get(port.edge[1]);
      if (!a || !b) return null;
      const coast = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
      const dx = center.x - coast.x, dy = center.y - coast.y;
      const length = Math.hypot(dx, dy) || 1;
      const outward = { x: dx / length, y: dy / length };
      const point = { x: coast.x + outward.x * 0.96, y: coast.y + outward.y * 0.96 };
      return { ...port, center, a, b, coast, point, outward };
    }).filter(Boolean);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const { center } of tiles) {
      minX = Math.min(minX, center.x - 1.24); maxX = Math.max(maxX, center.x + 1.24);
      minY = Math.min(minY, center.y - 1.24); maxY = Math.max(maxY, center.y + 1.24);
    }
    for (const port of ports) {
      minX = Math.min(minX, port.point.x - .52); maxX = Math.max(maxX, port.point.x + .52);
      minY = Math.min(minY, port.point.y - .52); maxY = Math.max(maxY, port.point.y + .52);
    }
    const pad = 0.28;
    return { tiles, nodes, edges, ports, centers, minX: minX - pad, minY: minY - pad,
             width: maxX - minX + pad * 2, height: maxY - minY + pad * 2 };
  }

  function svgElement(tag, attrs = {}, inner = "") {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) {
      if (value != null) node.setAttribute(key, value);
    }
    if (inner) node.innerHTML = inner;
    return node;
  }

  function pointsAttr(points) {
    return points.map((point) => `${round(point.x)},${round(point.y)}`).join(" ");
  }

  function round(value) { return Math.round(value * 10000) / 10000; }

  function renderBoard() {
    const snap = state.snap;
    if (!snap) return;
    const board = snap.board;
    const geo = computeBoard(board);
    state.board = geo;
    const svg = $("#board");
    svg.setAttribute("viewBox", `${geo.minX} ${geo.minY} ${geo.width} ${geo.height}`);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    svg.innerHTML = "";

    const defs = svgElement("defs");
    defs.innerHTML = `
      <linearGradient id="tileShine" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#ffffff" stop-opacity=".24"/>
        <stop offset=".52" stop-color="#ffffff" stop-opacity=".03"/>
        <stop offset="1" stop-color="#000000" stop-opacity=".1"/>
      </linearGradient>
      <radialGradient id="robberGlow">
        <stop offset="0" stop-color="#0b0d10" stop-opacity=".34"/>
        <stop offset="1" stop-color="#0b0d10" stop-opacity="0"/>
      </radialGradient>
      ${Object.entries(RES).map(([key, palette]) => `<linearGradient id="g-${key}" x1="0" y1="0" x2=".2" y2="1">
        <stop offset="0" stop-color="${palette.hi}"/><stop offset="1" stop-color="${palette.lo}"/>
      </linearGradient>`).join("")}`;
    svg.append(defs);

    const coastLayer = svgElement("g");
    const portLayer = svgElement("g");
    const tileLayer = svgElement("g");
    const numberLayer = svgElement("g");
    const roadLayer = svgElement("g");
    const buildingLayer = svgElement("g");
    const robberLayer = svgElement("g");
    const human = snap.players.find((p) => !p.isBot);
    const humanPalette = PLAYER[(human && human.color) || "red"] || PLAYER.red;
    const hitLayer = svgElement("g", { style: `--target-color:${humanPalette.hi}` });

    // Colonist.io shallow-water turquoise halo + warm sandy beach coastline
    const scalePts = (center, corners, s) => corners.map((p) => ({
      x: center.x + (p.x - center.x) * s,
      y: center.y + (p.y - center.y) * s,
    }));
    for (const { center, corners } of geo.tiles) {
      coastLayer.append(svgElement("polygon", {
        class: "island-shallows", points: pointsAttr(scalePts(center, corners, 1.24)),
      }));
    }
    for (const { center, corners } of geo.tiles) {
      coastLayer.append(svgElement("polygon", {
        class: "island-sand", points: pointsAttr(scalePts(center, corners, 1.115)),
      }));
    }

    const robberKey = board.robber ? coordKey(board.robber) : null;

    for (const { tile, center, corners } of geo.tiles) {
      const resource = tile.resource || "desert";
      const group = svgElement("g");
      group.append(svgElement("polygon", {
        class: "hex", points: pointsAttr(corners),
        fill: `url(#g-${resource})`, "data-tile": coordKey(tile.coord),
      }));
      group.append(svgElement("polygon", {
        class: "hex-shine", points: pointsAttr(scalePts(center, corners, .93)),
      }));
      group.append(svgElement("polygon", {
        class: "hex-inner-ring", points: pointsAttr(scalePts(center, corners, .955)),
      }));
      const sceneSize = 1.48;
      group.append(svgElement("use", {
        href: `#tile-${resource}`, class: "hex-scene",
        x: round(center.x - sceneSize / 2), y: round(center.y - sceneSize * .56),
        width: sceneSize, height: sceneSize,
      }));
      tileLayer.append(group);

      if (tile.number != null) {
        const hot = tile.number === 6 || tile.number === 8;
        const robbed = robberKey === coordKey(tile.coord);
        const rolled = snap.turn.dice != null && snap.turn.dice !== 7 && tile.number === snap.turn.dice && !robbed;
        const number = svgElement("g", {
          class: `number-token${hot ? " hot" : ""}${robbed ? " robbed" : ""}${rolled ? " rolled" : ""}`,
          transform: `translate(${round(center.x)} ${round(center.y + .14)})`,
        });
        number.append(svgElement("circle", { class: "chit-bg", cx: 0, cy: 0, r: .345 }));
        number.append(svgElement("circle", { class: "chit-ring", cx: 0, cy: 0, r: .31 }));
        const text = svgElement("text", { x: 0, y: 7, transform: "scale(0.01)" });
        text.textContent = String(tile.number);
        number.append(text);
        const pips = 6 - Math.abs(7 - tile.number);
        for (let i = 0; i < pips; i += 1) {
          const x = (i - (pips - 1) / 2) * .055;
          number.append(svgElement("circle", { class: "pip", cx: round(x), cy: .205, r: .022 }));
        }
        numberLayer.append(number);
      }
    }

    // Colonist.io Twin-Pier Ports connecting directly to the exact 2 coastal vertices
    for (const port of geo.ports) {
      const palette = port.resource ? RES[port.resource] : RES.ore;
      const group = svgElement("g", { class: "port" });
      for (const v of [port.a, port.b]) {
        group.append(svgElement("line", {
          class: "port-pier-shadow",
          x1: round(v.x), y1: round(v.y), x2: round(port.point.x), y2: round(port.point.y),
        }));
        group.append(svgElement("line", {
          class: "port-pier",
          x1: round(v.x), y1: round(v.y), x2: round(port.point.x), y2: round(port.point.y),
        }));
        group.append(svgElement("line", {
          class: "port-pier-hi",
          x1: round(v.x), y1: round(v.y), x2: round(port.point.x), y2: round(port.point.y),
        }));
      }
      const coin = svgElement("g", {
        class: "port-coin",
        transform: `translate(${round(port.point.x)} ${round(port.point.y)})`,
      });
      coin.append(svgElement("circle", { class: "port-shadow", cx: 0, cy: .05, r: .42 }));
      coin.append(svgElement("circle", { class: "port-outer", cx: 0, cy: 0, r: .41 }));
      coin.append(svgElement("circle", { class: "port-rim", cx: 0, cy: 0, r: .36 }));
      const iconSize = .34;
      coin.append(svgElement("use", {
        href: port.resource ? `#${palette.icon}` : "#i-port",
        x: round(-iconSize / 2), y: -.30, width: iconSize, height: iconSize,
        style: `color:${port.resource ? palette.lo : "#5a452a"}`,
      }));
      const text = svgElement("text", { x: 0, y: 24, transform: "scale(0.01)" });
      text.textContent = `${port.rate}:1`;
      coin.append(text);
      group.append(coin);
      portLayer.append(group);
    }

    // Crisp Colonist beveled roads
    for (const [key, color] of Object.entries(board.roads)) {
      const edge = geo.edges.get(key);
      if (!edge) continue;
      const palette = PLAYER[color] || PLAYER.red;
      roadLayer.append(svgElement("line", {
        class: "road-outline", x1: round(edge.a.x), y1: round(edge.a.y),
        x2: round(edge.b.x), y2: round(edge.b.y),
      }));
      roadLayer.append(svgElement("line", {
        class: "road-body", stroke: palette.hi,
        x1: round(edge.a.x), y1: round(edge.a.y), x2: round(edge.b.x), y2: round(edge.b.y),
      }));
      roadLayer.append(svgElement("line", {
        class: "road-sheen",
        x1: round(edge.a.x), y1: round(edge.a.y), x2: round(edge.b.x), y2: round(edge.b.y),
      }));
    }

    // Crisp Colonist settlements & cities
    for (const [nodeText, building] of Object.entries(board.buildings)) {
      const point = geo.nodes.get(Number(nodeText));
      if (!point) continue;
      const palette = PLAYER[building.color] || PLAYER.red;
      const city = building.kind === "city";
      const group = svgElement("g", {
        class: "building-group",
        transform: `translate(${round(point.x)} ${round(point.y)}) scale(1.26)`,
      });
      if (city) {
        group.append(svgElement("path", {
          class: "building-stroke",
          d: "M-.22 .15 L-.22 -.10 L-.07 -.23 L.07 -.10 L.07 -.02 L.22 -.02 L.22 .15 Z",
          fill: palette.hi,
        }));
        group.append(svgElement("path", {
          d: "M.06 .14 L.06 -.01 L.21 -.01 L.21 .14 Z",
          fill: palette.lo, opacity: .45,
        }));
        group.append(svgElement("rect", {
          x: -.11, y: -.06, width: .07, height: .09, rx: .015, fill: "#ffffff", opacity: .45,
        }));
        group.append(svgElement("rect", {
          x: .10, y: .03, width: .065, height: .07, rx: .012, fill: "#ffffff", opacity: .4,
        }));
      } else {
        group.append(svgElement("path", {
          class: "building-stroke",
          d: "M-.16 .14 L-.16 -.07 L0 -.21 L.16 -.07 L.16 .14 Z",
          fill: palette.hi,
        }));
        group.append(svgElement("path", {
          d: "M0 -.19 L.145 -.065 L.145 .125 L0 .125 Z",
          fill: palette.lo, opacity: .32,
        }));
        group.append(svgElement("rect", {
          x: -.042, y: .015, width: .084, height: .115, rx: .015, fill: "#ffffff", opacity: .38,
        }));
      }
      buildingLayer.append(group);
    }

    if (board.robber) {
      const center = geo.centers.get(coordKey(board.robber));
      if (center) {
        const group = svgElement("g", { transform: `translate(${round(center.x)} ${round(center.y + .06)})` });
        group.append(svgElement("ellipse", { class: "robber-base", cx: 0, cy: .20, rx: .24, ry: .09 }));
        group.append(svgElement("use", {
          href: "#i-pawn", class: "robber-piece",
          x: -.34, y: -.46, width: .68, height: .68,
        }));
        robberLayer.append(group);
      }
    }

    const turn = snap.turn;
    const targets = snap.targets || { settlements: [], cities: [], roads: [], robber: [] };
    const initial = turn.initial && turn.humanTurn;
    const showSettlements = initial ? turn.phase === "BUILD_INITIAL_SETTLEMENT"
      : turn.humanTurn && state.mode === "settlement";
    const showCities = turn.humanTurn && state.mode === "city";
    const showRoads = initial ? turn.phase === "BUILD_INITIAL_ROAD"
      : turn.humanTurn && (state.mode === "road" || turn.roadBuilding);
    const nodeTargets = showSettlements ? targets.settlements : showCities ? targets.cities : [];
    for (const node of nodeTargets) {
      const point = geo.nodes.get(node);
      if (!point) continue;
      const group = svgElement("g", { class: "legal-node" });
      const r = showCities ? .19 : .145;
      group.append(svgElement("circle", { class: "halo-outer", cx: round(point.x), cy: round(point.y), r }));
      group.append(svgElement("circle", { class: "halo-core", cx: round(point.x), cy: round(point.y), r: round(r * .56) }));
      group.append(svgElement("circle", {
        class: "hit hit-node", cx: round(point.x), cy: round(point.y), r: .28,
        "data-kind": "node", "data-node": node,
      }));
      hitLayer.append(group);
    }
    if (showRoads) {
      for (const edge of targets.roads) {
        const line = geo.edges.get(edgeKey(edge));
        if (!line) continue;
        const group = svgElement("g", { class: "legal-edge" });
        group.append(svgElement("line", {
          class: "edge-glow", x1: round(line.a.x), y1: round(line.a.y),
          x2: round(line.b.x), y2: round(line.b.y),
        }));
        group.append(svgElement("line", {
          class: "edge-inner", x1: round(line.a.x), y1: round(line.a.y),
          x2: round(line.b.x), y2: round(line.b.y),
        }));
        group.append(svgElement("line", {
          class: "hit hit-edge", x1: round(line.a.x), y1: round(line.a.y),
          x2: round(line.b.x), y2: round(line.b.y),
          "data-kind": "edge", "data-edge": `${edge[0]}-${edge[1]}`,
        }));
        hitLayer.append(group);
      }
    }
    if (turn.humanTurn && turn.movingRobber) {
      const legalRobberKeys = new Set(targets.robber.map((t) => coordKey(t.coordinate)));
      for (const { tile, corners } of geo.tiles) {
        if (!legalRobberKeys.has(coordKey(tile.coord))) {
          hitLayer.append(svgElement("polygon", {
            class: "robber-blocked-scrim",
            points: pointsAttr(corners),
          }));
        }
      }
      const humanColor = human && human.color;
      for (const target of targets.robber) {
        const key = coordKey(target.coordinate);
        const entry = geo.tiles.find((t) => coordKey(t.tile.coord) === key);
        if (!entry) continue;
        const { center, corners } = entry;
        const canSteal = target.victimIndex != null;
        const touchesHuman = Boolean(
          humanColor && (entry.tile.nodes || []).some((nid) => {
            const b = board.buildings[String(nid)];
            return b && b.color === humanColor;
          })
        );
        const selfOnly = touchesHuman && !canSteal;
        const group = svgElement("g", {
          class: `hit robber-target${canSteal ? " steal" : selfOnly ? " self-block" : ""}`,
          "data-kind": "hex",
          "data-key": key,
          "data-index": target.victimIndex ?? target.noVictimIndex,
        });
        const inset = corners.map((p) => ({
          x: center.x + (p.x - center.x) * 0.94,
          y: center.y + (p.y - center.y) * 0.94,
        }));
        group.append(svgElement("polygon", {
          class: "robber-hex-fill",
          points: pointsAttr(inset),
        }));
        const badgeY = entry.tile.number != null ? center.y - 0.44 : center.y;
        const badge = svgElement("g", {
          class: "robber-badge",
          transform: `translate(${round(center.x)} ${round(badgeY)})`,
        });
        badge.append(svgElement("circle", { cx: 0, cy: 0, r: 0.225 }));
        badge.append(svgElement("use", {
          href: "#i-pawn",
          x: -0.145,
          y: -0.16,
          width: 0.29,
          height: 0.29,
        }));
        group.append(badge);
        hitLayer.append(group);
      }
    }

    svg.append(coastLayer, portLayer, tileLayer, numberLayer, roadLayer, buildingLayer, robberLayer, hitLayer);
  }

  // ---------------------------------------------------------------- hand

  const DEV_PLAY_ACTION = {
    KNIGHT: "PLAY_KNIGHT_CARD",
    YEAR_OF_PLENTY: "PLAY_YEAR_OF_PLENTY",
    MONOPOLY: "PLAY_MONOPOLY",
    ROAD_BUILDING: "PLAY_ROAD_BUILDING",
  };
  const DEV_SHORT = {
    KNIGHT: "Knight",
    YEAR_OF_PLENTY: "Plenty",
    MONOPOLY: "Monopoly",
    ROAD_BUILDING: "2 Roads",
    VICTORY_POINT: "+1 VP",
  };

  function playDevCard(actionType) {
    if (actionType === "PLAY_YEAR_OF_PLENTY") return openYearOfPlenty();
    if (actionType === "PLAY_MONOPOLY") return openMonopoly();
    const action = actionOf(actionType);
    if (action) sendAction(action.index);
  }

  function renderHand() {
    const snap = state.snap;
    if (!snap) return;
    const human = snap.players.find((player) => !player.isBot);
    const resources = human.resources || [0, 0, 0, 0, 0];
    const tradableSet = new Set(
      (snap.turn.humanTurn && !snap.turn.over && !snap.turn.initial && !snap.turn.discarding && !snap.turn.movingRobber)
        ? (snap.trades || []).map((t) => t.give)
        : []
    );
    const cards = RESOURCES.map((resource, index) => {
      const palette = RES[resource];
      const count = resources[index] || 0;
      const tradable = tradableSet.has(resource);
      return `<div class="resource-card ${count ? "" : "empty"}${tradable ? " tradable" : ""}"
        ${tradable ? `data-hand-trade="${resource}"` : ""}
        style="--card-hi:${palette.hi};--card-lo:${palette.lo}"
        title="${palette.name}: ${count}${tradable ? " — click to bank trade" : ""}">
        <span class="rc-count">${count}</span>
        <svg class="rc-icon"><use href="#${palette.icon}"/></svg>
        <span class="rc-name">${palette.name}</span>
      </div>`;
    }).join("");
    const devs = [];
    (human.devCards || []).forEach((count, index) => {
      if (!count) return;
      const key = DEV_ORDER[index];
      const card = DEV[key];
      if (!card) return;
      const playType = DEV_PLAY_ACTION[key];
      const canPlay = Boolean(playType && snap.turn.humanTurn && !snap.turn.over && hasAction(playType));
      const isVp = key === "VICTORY_POINT";
      devs.push(`<button type="button" class="dev-mini-card${isVp ? " vp" : ""}${canPlay ? " playable" : ""}"
        ${canPlay ? `data-hand-dev="${playType}"` : "disabled"}
        title="${card.name}${canPlay ? " — click to play" : ""}">
        <span class="dev-mini-count">${count}</span>
        <svg><use href="#${card.icon}"/></svg>
        ${canPlay ? `<span class="dev-play-tag">Play</span>` : ""}
        <span class="dev-mini-name">${DEV_SHORT[key] || card.name}</span>
      </button>`);
    });
    $("#handPanel").innerHTML = `
      <div class="resource-cards">${cards}</div>
      <div class="hand-devs${devs.length ? " has-devs" : ""}">
        ${devs.length ? devs.join("") : `<div class="hand-devs-empty"><svg><use href="#i-card"/></svg><span>No Dev</span></div>`}
      </div>`;
    for (const btn of $$("[data-hand-dev]")) {
      btn.onclick = () => playDevCard(btn.dataset.handDev);
    }
    for (const card of $$("[data-hand-trade]")) {
      card.onclick = () => openTrade(card.dataset.handTrade);
    }
  }

  // ---------------------------------------------------------------- prompt / controls

  function renderPrompt() {
    const snap = state.snap;
    if (!snap) return;
    const turn = snap.turn;
    const match = snap.match || {};
    const human = snap.players.find((player) => !player.isBot);
    const vp = human ? human.vp : 0;
    const filled = Math.max(0, Math.min(15, vp));
    const meter = Array.from({ length: 15 }, (_, index) =>
      `<i class="${index < filled ? "on" : ""}"></i>`).join("");
    const legPrefix = match.paired ? `Game ${match.leg} of 2 · ` : "";
    const kicker = turn.over
      ? `${legPrefix}Final score`
      : `${legPrefix}${turn.humanTurn ? "Your turn" : `${opponentName()}'s turn`}`;
    const sub = turn.over
      ? `${vp} / 15 VP`
      : `Turn ${turn.number} · ${human.color === "red" ? "Red (1st)" : "Blue (2nd)"}`;
    $("#promptPanel").innerHTML = `
      <div class="prompt-top">
        <span class="prompt-kicker">${escapeHtml(kicker)}</span>
        <span class="prompt-sub">${escapeHtml(sub)}</span>
      </div>
      <div class="prompt-title">${escapeHtml(turn.text)}</div>
      <div class="turn-meter">${meter}</div>`;
  }

  function formatClock(seconds, kind) {
    const secs = Math.max(0, Math.ceil(seconds));
    if (kind === "roll") return `${secs}s`;
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function renderTimer() {
    const snap = state.snap;
    const bar = $("#clockBar");
    if (!snap || snap.turn.over) {
      if (bar) bar.classList.add("hidden");
      return;
    }
    if (!snap.turn.humanTurn) {
      const prog = snap.bot && snap.bot.thinking && snap.bot.progress != null ? Number(snap.bot.progress) : null;
      if (bar && prog != null) {
        const pct = Math.max(0, Math.min(100, Math.round(prog * 100)));
        bar.classList.remove("hidden", "roll", "warn", "urgent");
        bar.classList.add("thinking");
        $("#clockLabel").textContent = opponentName();
        $("#clockText").textContent = `${pct}%`;
        $("#clockFill").style.width = `${pct}%`;
      } else if (bar) {
        bar.classList.add("hidden");
      }
      const waitPct = $("#waitPct");
      if (waitPct && prog != null) {
        waitPct.textContent = ` ${Math.round(prog * 100)}%`;
      }
      return;
    }
    if (!state.timerKind) {
      if (bar) bar.classList.add("hidden");
      return;
    }
    const rem = Math.max(0, (state.timerEndsAt - performance.now()) / 1000);
    const total = state.timerTotal || (state.timerKind === "roll" ? 20 : 60);
    const pct = Math.max(0, Math.min(100, (rem / total) * 100));
    const formatted = formatClock(rem, state.timerKind);

    if (bar) {
      bar.classList.remove("hidden", "roll", "warn", "urgent", "thinking");
      if (state.timerKind === "roll") {
        bar.classList.add("roll");
      } else if (rem <= 10) {
        bar.classList.add("urgent");
      } else if (rem <= 20) {
        bar.classList.add("warn");
      }
      $("#clockLabel").textContent = state.timerKind === "roll" ? "Auto-roll" : "Time left";
      $("#clockText").textContent = formatted;
      $("#clockFill").style.width = `${pct.toFixed(1)}%`;
    }

    const pillText = $("#turnPillText");
    if (pillText) {
      const modeLabel = state.mode === "road" ? "Place road (Esc)"
        : state.mode === "settlement" ? "Place settlement (Esc)"
        : state.mode === "city" ? "Upgrade to city (Esc)" : null;
      pillText.textContent = modeLabel || snap.turn.text || (state.timerKind === "roll" ? "Roll the dice" : "Your turn");
    }

    const rollLabel = $("#rollBtnLabel");
    if (rollLabel && state.timerKind === "roll") {
      rollLabel.textContent = `Roll dice (${formatted})`;
    }

    if (rem <= 0.02) {
      const now = performance.now();
      if (!state.lastExpirePoll || now - state.lastExpirePoll > 260) {
        state.lastExpirePoll = now;
        setTimeout(poll, 50);
      }
    }
  }

  function hasAction(type) {
    return state.snap && state.snap.actions.some((action) => action.type === type);
  }

  function actionOf(type) {
    return state.snap && state.snap.actions.find((action) => action.type === type);
  }

  function targetCount(type) {
    const targets = state.snap.targets;
    if (type === "BUILD_SETTLEMENT") return targets.settlements.length;
    if (type === "BUILD_CITY") return targets.cities.length;
    if (type === "BUILD_ROAD") return targets.roads.length;
    return 0;
  }

  function costIcons(resources) {
    return resources.map((resource) =>
      `<span class="cost-dot" style="background:${RES[resource].hi}" title="${RES[resource].name}"></span>`).join("");
  }

  function buildButton(kind, title, cls, remaining) {
    const type = kind === "road" ? "BUILD_ROAD" : kind === "settlement" ? "BUILD_SETTLEMENT" : "BUILD_CITY";
    const disabled = !hasAction(type) || !targetCount(type);
    const icon = kind === "road" ? "i-road" : kind === "settlement" ? "i-house" : "i-city";
    return `<button class="col-btn ${cls} ${state.mode === kind ? "active" : ""}" data-build="${kind}" ${disabled ? "disabled" : ""}
      title="Build ${title} (${remaining} left)">
      <span class="cb-left">${remaining}</span>
      <svg><use href="#${icon}"/></svg>
      <span class="cb-lbl">${title}</span>
      <span class="cb-cost">${costIcons(COSTS[kind])}</span>
    </button>`;
  }

  function syncSidebarResign() {
    const btn = $("#sidebarResignBtn");
    if (!btn) return;
    const show = Boolean(state.snap && !state.snap.turn.over);
    btn.classList.toggle("hidden", !show);
  }

  function renderControls() {
    const snap = state.snap;
    if (!snap) return;
    syncSidebarResign();
    const turn = snap.turn;
    const panel = $("#controlsPanel");
    if (turn.over) {
      if (snap.match && snap.match.canNextLeg) {
        panel.innerHTML = `<button class="col-cta" id="panelNextLegBtn">Play Game 2 (Flipped)</button>`;
        $("#panelNextLegBtn").onclick = () => playNextLeg({ game: snap.id });
      } else {
        panel.innerHTML = `<button class="col-cta" id="panelNewMatchBtn">New game</button>`;
        $("#panelNewMatchBtn").onclick = startMatch;
      }
      return;
    }
    if (!turn.humanTurn) {
      const pct = snap.bot.thinking && snap.bot.progress != null ? ` ${Math.round(snap.bot.progress * 100)}%` : "";
      panel.innerHTML = `<div class="dock-note">${snap.bot.thinking
        ? `<span class="spin"></span> ${escapeHtml(turn.text)}…<b id="waitPct">${pct}</b>`
        : escapeHtml(turn.text)}</div>`;
      return;
    }
    if (turn.discarding) {
      panel.innerHTML = `<button class="col-cta" id="openDiscard">Discard ${turn.remainingDiscards} card${turn.remainingDiscards === 1 ? "" : "s"}</button>`;
      $("#openDiscard").onclick = () => openDiscard();
      return;
    }
    if (turn.movingRobber) {
      panel.innerHTML = `<div class="dock-note">Click a highlighted hex to move the robber</div>`;
      return;
    }
    if (turn.phase === "DECIDE_TRADE") {
      const response = snap.actions.find((action) => action.type === "ACCEPT_TRADE") ||
                       snap.actions.find((action) => action.type === "REJECT_TRADE");
      const counts = response && Array.isArray(response.value) ? response.value : null;
      const offers = counts ? counts.slice(0, 5) : [];
      const asks = counts ? counts.slice(5, 10) : [];
      const side = (list, fallback) => {
        const parts = list.map((count, index) => count ? `${count} ${RESOURCES[index]}` : null).filter(Boolean);
        return parts.length ? parts.join(", ") : fallback;
      };
      panel.innerHTML = `
        <div class="dock-note">${opponentName()} offers <b>${side(offers, "nothing")}</b> → <b>${side(asks, "nothing")}</b></div>
        <button class="col-cta green" data-trade-reply="ACCEPT_TRADE">Accept</button>
        <button class="col-cta neutral" data-trade-reply="REJECT_TRADE">Decline</button>`;
      for (const button of $$("[data-trade-reply]")) {
        button.onclick = () => {
          const action = actionOf(button.dataset.tradeReply);
          if (action) sendAction(action.index);
        };
      }
      return;
    }
    if (turn.initial) {
      const step = turn.phase === "BUILD_INITIAL_SETTLEMENT" ? "settlement" : "road";
      panel.innerHTML = `<div class="dock-note">${step === "settlement"
        ? "Click a highlighted intersection to place your settlement"
        : "Click a highlighted edge to place your road"}</div>`;
      return;
    }

    const roll = actionOf("ROLL");
    if (roll) {
      const knight = actionOf("PLAY_KNIGHT_CARD");
      panel.innerHTML = `
        ${knight ? `<button class="col-cta dark" id="preRollKnight" ${state.busy ? "disabled" : ""}><svg><use href="#i-knight"/></svg> Knight</button>` : ""}
        <button class="col-cta" id="rollBtn" ${state.busy ? "disabled" : ""}><svg><use href="#i-dice"/></svg> <span id="rollBtnLabel">Roll dice</span></button>`;
      $("#rollBtn").onclick = () => sendAction(roll.index, true, "ROLL");
      if (knight) $("#preRollKnight").onclick = () => sendAction(knight.index, true, "PLAY_KNIGHT_CARD");
      return;
    }

    const human = snap.players.find((p) => !p.isBot) || { roads: 0, settlements: 0, cities: 0 };
    const end = actionOf("END_TURN");
    const parts = [];
    if (turn.roadBuilding) {
      parts.push(`<span class="dock-free-tag">${turn.freeRoads} free road${turn.freeRoads === 1 ? "" : "s"}</span>`);
    }
    parts.push(`
      <button class="col-btn trade-btn" id="tradeBtn" ${snap.trades.length ? "" : "disabled"} title="Bank / port trade">
        <svg><use href="#i-trade"/></svg>
        <span class="cb-lbl">Trade</span>
      </button>
      <button class="col-btn dev-btn" id="buyDev" ${hasAction("BUY_DEVELOPMENT_CARD") ? "" : "disabled"} title="Buy development card">
        <svg><use href="#i-card"/></svg>
        <span class="cb-lbl">Dev</span>
        <span class="cb-cost">${costIcons(COSTS.dev)}</span>
      </button>
      ${buildButton("road", "Road", "road-btn", human.roads)}
      ${buildButton("settlement", "Settle", "sett-btn", human.settlements)}
      ${buildButton("city", "City", "city-btn", human.cities)}
      <button class="col-btn end-btn" id="endTurn" ${end ? "" : "disabled"} title="End turn">
        <svg><use href="#i-check"/></svg>
        <span class="cb-lbl">End</span>
      </button>`);
    panel.innerHTML = parts.join("");

    for (const button of $$("[data-build]")) {
      button.onclick = () => {
        const mode = button.dataset.build;
        state.mode = state.mode === mode ? null : mode;
        renderBoard();
        renderControls();
      };
    }
    $("#buyDev").onclick = () => {
      const action = actionOf("BUY_DEVELOPMENT_CARD");
      if (action) sendAction(action.index);
    };
    $("#tradeBtn").onclick = () => openTrade();
    if ($("#endTurn")) $("#endTurn").onclick = () => { if (end) sendAction(end.index); };
  }

  function renderTurnPill() {
    const snap = state.snap;
    if (!snap) return;
    const pill = $("#turnPill");
    const text = $("#turnPillText");
    pill.classList.toggle("bot", !snap.turn.humanTurn && !snap.turn.over);
    pill.classList.toggle("over", snap.turn.over);
    const pct = !snap.turn.humanTurn && !snap.turn.over && snap.bot.thinking && snap.bot.progress != null
      ? ` · ${Math.round(snap.bot.progress * 100)}%` : "";
    text.textContent = snap.turn.over
      ? (snap.turn.humanWon ? "You win" : `${opponentName()} wins`)
      : snap.turn.humanTurn ? "Your turn" : snap.bot.thinking ? `${opponentName()} is thinking${pct}` : `${opponentName()}'s turn`;
  }

  function renderMatchPill() {
    const snap = state.snap;
    const pill = $("#matchPill");
    if (!snap) {
      pill.classList.add("hidden");
      return;
    }
    const human = snap.players.find((p) => !p.isBot);
    const color = human ? human.color : "red";
    const order = human ? human.seatOrder : "1st";
    const match = snap.match || {};
    const label = match.paired
      ? `Game ${match.leg} of 2 · ${PLAYER[color].name} (${order})`
      : `${PLAYER[color].name} (${order})`;
    pill.classList.remove("hidden");
    pill.innerHTML = `<span class="seat-dot ${color}"></span><span>${escapeHtml(label)}</span>`;
  }

  // ---------------------------------------------------------------- interaction

  function onBoardClick(event) {
    const hit = event.target.closest("[data-kind]");
    if (!hit) {
      if (state.mode) {
        state.mode = null;
        renderBoard();
        renderControls();
        renderTimer();
      }
      return;
    }
    if (!state.snap || state.busy) return;
    const kind = hit.dataset.kind;
    if (kind === "node") {
      const node = Number(hit.dataset.node);
      const turn = state.snap.turn;
      const type = turn.initial ? "BUILD_SETTLEMENT" : state.mode === "city" ? "BUILD_CITY" : "BUILD_SETTLEMENT";
      const action = state.snap.actions.find((item) => item.type === type && item.value === node);
      if (action) sendAction(action.index);
    } else if (kind === "edge") {
      const edge = hit.dataset.edge.split("-").map(Number);
      const action = state.snap.actions.find((item) => item.type === "BUILD_ROAD" &&
        item.value[0] === edge[0] && item.value[1] === edge[1]);
      if (action) sendAction(action.index);
    } else if (kind === "hex") {
      if (performance.now() < state.robberReadyAt) return;
      const index = Number(hit.dataset.index);
      if (Number.isFinite(index)) sendAction(index, true, "MOVE_ROBBER");
    }
  }

  // ---------------------------------------------------------------- discard

  function openDiscard() {
    $("#discardModal").classList.add("open");
    renderDiscard(true);
  }

  function renderDiscard(force = false) {
    const snap = state.snap;
    if (!snap) return;
    const turn = snap.turn;
    const modal = $("#discardModal");
    if (!turn.humanTurn || !turn.discarding || turn.remainingDiscards <= 0) {
      modal.classList.remove("open");
      state.discardNeed = -1;
      return;
    }
    if (!modal.classList.contains("open")) {
      if (!force) modal.classList.add("open");
    }
    if (state.discardNeed !== turn.remainingDiscards) {
      state.discardNeed = turn.remainingDiscards;
      state.discardSelected = {};
    }
    const human = snap.players.find((player) => !player.isBot);
    const resources = human.resources || [0, 0, 0, 0, 0];
    const selectedTotal = Object.values(state.discardSelected).reduce((a, b) => a + b, 0);
    $("#discardHint").textContent = `A seven was rolled. Click cards below to discard ${turn.remainingDiscards} card${turn.remainingDiscards === 1 ? "" : "s"}.`;
    $("#discardCards").innerHTML = RESOURCES.map((resource, index) => {
      const palette = RES[resource];
      const have = resources[index] || 0;
      const picked = state.discardSelected[resource] || 0;
      const canAdd = have > picked && selectedTotal < turn.remainingDiscards;
      return `<div class="pick-card ${picked ? "selected" : ""} ${have ? "" : "disabled"}"
        ${canAdd ? `data-discard-card="${resource}"` : ""}
        style="--card-hi:${palette.hi};--card-lo:${palette.lo}"
        title="${canAdd ? `Click to discard 1 ${palette.name}` : palette.name}">
        ${picked ? `<button type="button" class="minus" data-minus="${resource}" aria-label="Remove ${palette.name}">−</button>` : ""}
        <svg class="rc-icon"><use href="#${palette.icon}"/></svg>
        <div class="pick-name">${palette.name}</div>
        <div class="pick-count">${picked} / ${have}</div>
      </div>`;
    }).join("");
    for (const card of $$("[data-discard-card]")) {
      card.onclick = (e) => {
        if (e.target.closest("[data-minus]")) return;
        const resource = card.dataset.discardCard;
        const selected = Object.values(state.discardSelected).reduce((a, b) => a + b, 0);
        if (selected < turn.remainingDiscards) {
          state.discardSelected[resource] = (state.discardSelected[resource] || 0) + 1;
          renderDiscard();
        }
      };
    }
    for (const button of $$("[data-minus]")) {
      button.onclick = (e) => {
        e.stopPropagation();
        const resource = button.dataset.minus;
        state.discardSelected[resource] = Math.max(0, (state.discardSelected[resource] || 0) - 1);
        renderDiscard();
      };
    }
    $("#discardCount").textContent = `${selectedTotal} / ${turn.remainingDiscards} selected`;
    $("#discardBtn").disabled = selectedTotal !== turn.remainingDiscards;
    $("#discardBtn").onclick = async () => {
      const resources = [];
      for (const resource of RESOURCES) {
        for (let i = 0; i < (state.discardSelected[resource] || 0); i += 1) resources.push(resource);
      }
      state.busy = true;
      try {
        const snap = await api("/api/discard", { game: gameId(), resources, revision: state.snap.revision });
        state.discardNeed = -1;
        state.discardSelected = {};
        modal.classList.remove("open");
        applySnapshot(snap);
      } catch (error) {
        toast(error.message, true);
      } finally {
        state.busy = false;
        renderControls();
      }
    };
  }

  // ---------------------------------------------------------------- pickers

  function openYearOfPlenty() {
    const actions = state.snap.actions.filter((action) => action.type === "PLAY_YEAR_OF_PLENTY");
    if (!actions.length) return;
    const seen = new Map();
    let targetCount = 2;
    for (const action of actions) {
      const vals = Array.isArray(action.value) ? action.value : [action.value];
      targetCount = Math.max(targetCount, vals.length);
      const key = [...vals].sort().join("+");
      if (!seen.has(key)) seen.set(key, action);
    }
    // If bank only had 1 card total, targetCount matches available actions
    const maxActionLen = Math.max(...actions.map((a) => (Array.isArray(a.value) ? a.value.length : 1)));
    targetCount = maxActionLen;

    state.picker = { kind: "yop", picked: [], seen, targetCount };
    $("#pickerTitle").textContent = "Year of Plenty";
    $("#pickerHint").textContent = `Click ${targetCount === 1 ? "a card" : "two cards"} below to add to your pile (click a chosen card to remove it).`;
    $("#pickerChoices").classList.add("cards-layout");
    renderYearOfPlenty();
    $("#pickerModal").classList.add("open");
  }

  function renderYearOfPlenty() {
    const p = state.picker;
    if (!p || p.kind !== "yop") return;
    const { picked, seen, targetCount } = p;
    const canAdd = (res) => {
      if (picked.length >= targetCount) return false;
      const next = [...picked, res];
      if (next.length === targetCount) {
        return seen.has([...next].sort().join("+"));
      }
      // Still room for more picks: check if any legal action contains all items in `next`
      const need = {};
      for (const r of next) need[r] = (need[r] || 0) + 1;
      for (const key of seen.keys()) {
        const have = {};
        for (const r of key.split("+")) have[r] = (have[r] || 0) + 1;
        if (Object.entries(need).every(([r, c]) => (have[r] || 0) >= c)) return true;
      }
      return false;
    };

    const slotsHtml = Array.from({ length: targetCount }, (_, i) => {
      const res = picked[i];
      if (!res) {
        return `<div class="yop-slot"><span>Card ${i + 1}</span></div>`;
      }
      const pal = RES[res];
      return `<button type="button" class="yop-slot filled" data-yop-remove="${i}"
        style="--card-hi:${pal.hi};--card-lo:${pal.lo}" title="Click to remove ${pal.name}">
        <span class="slot-remove">×</span>
        <svg><use href="#${pal.icon}"/></svg>
        <span class="slot-name">${pal.name}</span>
      </button>`;
    }).join(`<span class="yop-plus">+</span>`);

    const countOf = (res) => picked.filter((r) => r === res).length;
    const cardsHtml = RESOURCES.map((res) => {
      const pal = RES[res];
      const cnt = countOf(res);
      const ok = canAdd(res);
      return `<button type="button" class="picker-card-btn${cnt ? " selected" : ""}" data-yop-add="${res}"
        style="--card-hi:${pal.hi};--card-lo:${pal.lo}" ${ok ? "" : "disabled"}
        title="Add ${pal.name}">
        ${cnt ? `<span class="pc-badge">+${cnt}</span>` : ""}
        <svg><use href="#${pal.icon}"/></svg>
        <span class="pc-name">${pal.name}</span>
      </button>`;
    }).join("");

    const matched = picked.length === targetCount ? seen.get([...picked].sort().join("+")) : null;
    $("#pickerChoices").innerHTML = `
      <div class="yop-tray">${slotsHtml}</div>
      <div class="card-picker-5">${cardsHtml}</div>
      <div class="yop-footer">
        <button type="button" class="ghost small-dark" id="yopClearBtn" ${picked.length ? "" : "disabled"}>Clear</button>
        <button type="button" class="yop-confirm" id="yopConfirmBtn" ${matched ? "" : "disabled"}>
          Take ${targetCount === 1 ? "card" : "2 cards"}
        </button>
      </div>`;

    for (const btn of $$("[data-yop-add]")) {
      btn.onclick = () => {
        p.picked.push(btn.dataset.yopAdd);
        renderYearOfPlenty();
      };
    }
    for (const btn of $$("[data-yop-remove]")) {
      btn.onclick = () => {
        p.picked.splice(Number(btn.dataset.yopRemove), 1);
        renderYearOfPlenty();
      };
    }
    $("#yopClearBtn").onclick = () => {
      p.picked = [];
      renderYearOfPlenty();
    };
    $("#yopConfirmBtn").onclick = () => {
      if (!matched) return;
      $("#pickerModal").classList.remove("open");
      sendAction(matched.index);
    };
  }

  function openMonopoly() {
    const actions = state.snap.actions.filter((action) => action.type === "PLAY_MONOPOLY");
    const seen = new Map();
    for (const action of actions) if (!seen.has(action.value)) seen.set(action.value, action);
    state.picker = { kind: "monopoly" };
    $("#pickerTitle").textContent = "Monopoly";
    $("#pickerHint").textContent = `Pick a resource to take all of ${opponentName()}'s cards of that type.`;
    $("#pickerChoices").classList.add("cards-layout");
    $("#pickerChoices").innerHTML = `<div class="card-picker-5">${RESOURCES.map((resource) => {
      const action = seen.get(resource);
      const pal = RES[resource];
      return `<button type="button" class="picker-card-btn" ${action ? `data-index="${action.index}"` : "disabled"}
        style="--card-hi:${pal.hi};--card-lo:${pal.lo}" title="Monopoly on ${pal.name}">
        <svg><use href="#${pal.icon}"/></svg>
        <span class="pc-name">${pal.name}</span>
      </button>`;
    }).join("")}</div>`;
    bindPicker();
    $("#pickerModal").classList.add("open");
  }

  function bindPicker() {
    for (const button of $$("#pickerChoices [data-index]")) {
      button.onclick = () => {
        $("#pickerModal").classList.remove("open");
        sendAction(Number(button.dataset.index));
      };
    }
  }

  // ---------------------------------------------------------------- trade

  function matchTradePairs(gives, gets, tradeMap) {
    if (gives.length !== gets.length) return null;
    const used = new Array(gets.length).fill(false);
    const pairs = [];
    function dfs(i) {
      if (i === gives.length) return true;
      const g = gives[i];
      const row = tradeMap.get(g);
      if (!row) return false;
      const allowed = new Set(row.get.map((x) => x.resource));
      for (let j = 0; j < gets.length; j += 1) {
        if (used[j]) continue;
        const t = gets[j];
        if (t === g || !allowed.has(t)) continue;
        used[j] = true;
        pairs.push([g, t]);
        if (dfs(i + 1)) return true;
        pairs.pop();
        used[j] = false;
      }
      return false;
    }
    return dfs(0) ? pairs : null;
  }

  function canCompleteTrade(gives, gets, tradeMap) {
    if (gets.length > gives.length) return false;
    // Check that current `gets` can be matched to distinct entries of `gives`
    const usedG = new Array(gives.length).fill(false);
    function dfs(j) {
      if (j === gets.length) return true;
      const t = gets[j];
      for (let i = 0; i < gives.length; i += 1) {
        if (usedG[i]) continue;
        const g = gives[i];
        const row = tradeMap.get(g);
        if (!row || g === t) continue;
        if (!row.get.some((x) => x.resource === t)) continue;
        usedG[i] = true;
        if (dfs(j + 1)) return true;
        usedG[i] = false;
      }
      return false;
    }
    return dfs(0);
  }

  function playerPortRates(snap) {
    const rates = { wood: 4, brick: 4, sheep: 4, wheat: 4, ore: 4 };
    const human = snap && snap.players && snap.players.find((p) => !p.isBot);
    if (!human || !snap.board) return rates;
    const bld = snap.board.buildings || {};
    for (const port of (snap.board.ports || [])) {
      const owns = (port.edge || []).some((node) => {
        const b = bld[String(node)];
        return b && b.color === human.color;
      });
      if (!owns) continue;
      if (port.resource && rates[port.resource] != null) {
        rates[port.resource] = Math.min(rates[port.resource], port.rate || 2);
      } else {
        for (const r of RESOURCES) rates[r] = Math.min(rates[r], port.rate || 3);
      }
    }
    return rates;
  }

  function openTrade(preselectGive = null) {
    const rows = state.snap.trades || [];
    const tradeMap = new Map(rows.map((r) => [r.give, r]));
    state.trade = { gives: [], gets: [], tradeMap };
    if (preselectGive && tradeMap.has(preselectGive)) {
      state.trade.gives.push(preselectGive);
    } else if (rows.length === 1) {
      state.trade.gives.push(rows[0].give);
    }
    renderTrade();
    $("#tradeModal").classList.add("open");
  }

  function renderTrade() {
    const body = $("#tradeBody");
    const snap = state.snap;
    const t = state.trade;
    if (!snap || !t) return;
    const rows = snap.trades || [];
    const tradeMap = new Map(rows.map((r) => [r.give, r]));
    t.tradeMap = tradeMap;

    if (!rows.length) {
      body.innerHTML = `<div class="empty-note">No bank or port trade is available right now.</div>`;
      return;
    }

    const human = snap.players.find((p) => !p.isBot) || { resources: [0, 0, 0, 0, 0] };
    const hand = human.resources || [0, 0, 0, 0, 0];
    const usedCards = (res) => {
      const row = tradeMap.get(res);
      if (!row) return 0;
      return t.gives.filter((g) => g === res).length * row.count;
    };

    const givePileHtml = t.gives.length
      ? t.gives.map((res, idx) => {
          const pal = RES[res];
          const row = tradeMap.get(res);
          const qty = row ? row.count : 4;
          return `<button type="button" class="trade-pile-card" data-trade-rm-give="${idx}"
            style="--card-hi:${pal.hi};--card-lo:${pal.lo}" title="Click to remove ${qty} × ${pal.name}">
            <span class="tpc-qty">${qty}×</span>
            <span class="tpc-rm">×</span>
            <svg><use href="#${pal.icon}"/></svg>
            <span class="tpc-name">${pal.name}</span>
          </button>`;
        }).join("")
      : `<div class="trade-pile-empty">Add cards to give</div>`;

    const needGets = t.gives.length;
    const getSlotsHtml = needGets === 0
      ? `<div class="trade-pile-empty">Select give first</div>`
      : Array.from({ length: needGets }, (_, idx) => {
          const res = t.gets[idx];
          if (!res) return `<div class="trade-pile-empty">Pick ${idx + 1}</div>`;
          const pal = RES[res];
          return `<button type="button" class="trade-pile-card" data-trade-rm-get="${idx}"
            style="--card-hi:${pal.hi};--card-lo:${pal.lo}" title="Click to remove ${pal.name}">
            <span class="tpc-qty">1×</span>
            <span class="tpc-rm">×</span>
            <svg><use href="#${pal.icon}"/></svg>
            <span class="tpc-name">${pal.name}</span>
          </button>`;
        }).join("");

    const portRates = playerPortRates(snap);
    const giveCardsHtml = RESOURCES.map((res, idx) => {
      const pal = RES[res];
      const have = hand[idx] || 0;
      const row = tradeMap.get(res);
      const rate = row ? row.count : portRates[res];
      const used = usedCards(res);
      const remaining = have - used;
      const canAdd = Boolean(row && remaining >= rate);
      const lots = t.gives.filter((g) => g === res).length;
      return `<button type="button" class="picker-card-btn${lots ? " selected" : ""}" data-trade-add-give="${res}"
        style="--card-hi:${pal.hi};--card-lo:${pal.lo}" ${canAdd ? "" : "disabled"}
        title="${row ? `Give ${rate} ${pal.name} (${remaining} left in hand)` : `Need ${rate} ${pal.name} to trade (have ${have})`}">
        <span class="pc-rate${rate < 4 ? " port" : ""}">${rate}:1</span>
        ${lots ? `<span class="pc-badge">-${lots * rate}</span>` : `<span class="pc-badge" style="background:#334155;color:#fff">${have}</span>`}
        <svg><use href="#${pal.icon}"/></svg>
        <span class="pc-name">${pal.name}</span>
      </button>`;
    }).join("");

    const getCardsHtml = RESOURCES.map((res) => {
      const pal = RES[res];
      const canAdd = needGets > 0 && t.gets.length < needGets && canCompleteTrade(t.gives, [...t.gets, res], tradeMap);
      const canSwap = needGets === 1 && t.gets.length === 1 && t.gets[0] !== res && canCompleteTrade(t.gives, [res], tradeMap);
      const ok = canAdd || canSwap;
      const pickedCnt = t.gets.filter((g) => g === res).length;
      return `<button type="button" class="picker-card-btn${pickedCnt ? " selected" : ""}" data-trade-add-get="${res}"
        style="--card-hi:${pal.hi};--card-lo:${pal.lo}" ${ok ? "" : "disabled"}
        title="${canSwap ? `Switch to ${pal.name}` : canAdd ? `Receive 1 ${pal.name}` : pickedCnt ? `Selected: ${pal.name}` : "Add cards to give first"}">
        ${pickedCnt ? `<span class="pc-badge">+${pickedCnt}</span>` : ""}
        <svg><use href="#${pal.icon}"/></svg>
        <span class="pc-name">${pal.name}</span>
      </button>`;
    }).join("");

    const pairs = needGets > 0 && t.gets.length === needGets ? matchTradePairs(t.gives, t.gets, tradeMap) : null;

    body.innerHTML = `
      <div class="trade-tray">
        <div class="trade-side">
          <span class="trade-side-lbl">You give</span>
          <div class="trade-pile">${givePileHtml}</div>
        </div>
        <div class="trade-arrow-lg">→</div>
        <div class="trade-side">
          <span class="trade-side-lbl">You get ${needGets ? `(${t.gets.length}/${needGets})` : ""}</span>
          <div class="trade-pile">${getSlotsHtml}</div>
        </div>
      </div>

      <div class="trade-section-lbl">
        <span>1. Add cards to trade</span>
        <small>Click a card to add your port rate</small>
      </div>
      <div class="card-picker-5">${giveCardsHtml}</div>

      <div class="trade-section-lbl">
        <span>2. Choose what you get</span>
        <small>${needGets ? `Pick ${needGets} card${needGets === 1 ? "" : "s"} from the bank` : "Add cards above first"}</small>
      </div>
      <div class="card-picker-5">${getCardsHtml}</div>

      <div class="yop-footer">
        <button type="button" class="ghost small-dark" id="tradeClearBtn" ${t.gives.length || t.gets.length ? "" : "disabled"}>Clear</button>
        <button type="button" class="yop-confirm" id="tradeConfirmBtn" ${pairs ? "" : "disabled"}>
          ${pairs ? `Confirm trade (${pairs.length}×)` : "Confirm trade"}
        </button>
      </div>`;

    for (const btn of $$("[data-trade-add-give]")) {
      btn.onclick = () => {
        t.gives.push(btn.dataset.tradeAddGive);
        renderTrade();
      };
    }
    for (const btn of $$("[data-trade-rm-give]")) {
      btn.onclick = () => {
        t.gives.splice(Number(btn.dataset.tradeRmGive), 1);
        while (t.gets.length > t.gives.length || !canCompleteTrade(t.gives, t.gets, t.tradeMap)) {
          if (!t.gets.length) break;
          t.gets.pop();
        }
        renderTrade();
      };
    }
    for (const btn of $$("[data-trade-add-get]")) {
      btn.onclick = () => {
        const res = btn.dataset.tradeAddGet;
        if (t.gives.length === 1 && t.gets.length === 1) {
          t.gets[0] = res;
        } else {
          t.gets.push(res);
        }
        renderTrade();
      };
    }
    for (const btn of $$("[data-trade-rm-get]")) {
      btn.onclick = () => {
        t.gets.splice(Number(btn.dataset.tradeRmGet), 1);
        renderTrade();
      };
    }
    $("#tradeClearBtn").onclick = () => {
      t.gives = [];
      t.gets = [];
      renderTrade();
    };
    $("#tradeConfirmBtn").onclick = async () => {
      if (!pairs || state.busy) return;
      const btn = $("#tradeConfirmBtn");
      btn.disabled = true;
      btn.textContent = "Trading…";
      state.busy = true;
      try {
        for (const [giveRes, getRes] of pairs) {
          const freshRows = (state.snap && state.snap.trades) || [];
          const row = freshRows.find((r) => r.give === giveRes);
          const ask = row && row.get.find((x) => x.resource === getRes);
          if (!ask) break;
          const nextSnap = await api("/api/action", {
            game: gameId(),
            index: ask.index,
            revision: state.snap.revision,
            expectedType: "MARITIME_TRADE",
          });
          state.mode = null;
          applySnapshot(nextSnap);
        }
        $("#tradeModal").classList.remove("open");
      } catch (error) {
        toast(error.message, true);
      } finally {
        state.busy = false;
        renderControls();
      }
    };
  }

  // ---------------------------------------------------------------- winner

  function updateWinnerRecordBanner() {
    const el = $("#winnerRecord");
    if (!el || !$("#winnerModal").classList.contains("open")) return;
    if (state.user && state.stats) {
      const g = state.stats.games;
      const wr = g.winRate != null ? ` (${Math.round(g.winRate * 1000) / 10}%)` : "";
      el.textContent = `Overall record: ${g.wins}–${g.losses}${wr}`;
      el.classList.remove("hidden");
      $("#winnerStatsBtn").classList.remove("hidden");
    } else {
      el.classList.add("hidden");
      $("#winnerStatsBtn").classList.add("hidden");
    }
  }

  function renderPendingMatch(match) {
    if (!match || !match.leg1) return;
    state.pendingMatch = match;
    state.winnerId = `pending:${match.id}`;
    const l1 = match.leg1;
    const humanColor = l1.humanSeat === 0 ? "red" : "blue";
    const botColor = l1.humanSeat === 0 ? "blue" : "red";
    const nextSeatCopy = l1.humanSeat === 0
      ? `${opponentName(match.search)} goes first as Red.`
      : "You go first as Red.";
    const nextLegBtn = $("#nextLegBtn");
    const rematchBtn = $("#rematchBtn");

    $("#turnPillText").textContent = "Game 2 of 2 waiting";
    $("#promptPanel").innerHTML = `
      <div class="prompt-top">
        <span class="prompt-kicker">${opponentName(match.search)} · 1v1</span>
        <span class="prompt-sub">Paired match · Game 2 of 2</span>
      </div>
      <div class="prompt-title">Game 2 is waiting</div>`;
    $("#controlsPanel").innerHTML = `<div class="dock-note">Finish Game 2 on the same board with flipped seats.</div>`;

    $("#winnerScore").innerHTML = `
      <div class="score-box ${humanColor}"><span>You (Game 1 · ${PLAYER[humanColor].name})</span><b>${l1.humanVp}</b></div>
      <div class="score-box ${botColor}"><span>${opponentName(match.search)} (Game 1 · ${PLAYER[botColor].name})</span><b>${l1.botVp}</b></div>`;
    $("#winnerTitle").textContent = "Game 2 of 2 waiting";
    $("#winnerSub").textContent = `Your paired match is waiting on the same board with flipped seats — ${nextSeatCopy}`;
    nextLegBtn.textContent = "Play Game 2 (Flipped)";
    nextLegBtn.classList.remove("hidden");
    rematchBtn.classList.add("hidden");
    $("#winnerModal").classList.add("open");
    refreshMe();
  }

  function renderWinner() {
    const snap = state.snap;
    if (!snap) return;
    if (!snap.turn.over) {
      $("#winnerModal").classList.remove("open");
      state.winnerId = null;
      return;
    }
    if (state.winnerId === snap.id) return;
    state.winnerId = snap.id;
    const human = snap.players.find((player) => !player.isBot);
    const bot = snap.players.find((player) => player.isBot);
    const won = Boolean(snap.turn.humanWon);
    const match = snap.match || {};
    const nextLegBtn = $("#nextLegBtn");
    const rematchBtn = $("#rematchBtn");

    $("#winnerScore").innerHTML = `
      <div class="score-box ${human.color}"><span>You (${PLAYER[human.color].name})</span><b>${human.vp}</b></div>
      <div class="score-box ${bot.color}"><span>${escapeHtml(bot.name)} (${PLAYER[bot.color].name})</span><b>${bot.vp}</b></div>`;

    $("#winnerTitle").textContent = won
      ? "You win"
      : (snap.turn.afkForfeited ? "Forfeited (AFK)" : (snap.turn.resigned ? "Game resigned" : `${bot.name} wins`));

    if (match.canNextLeg) {
      const nextSeatCopy = human.seat === 0 ? `${bot.name} goes first as Red.` : "You go first as Red.";
      $("#winnerSub").textContent = `Next game uses the same board with flipped seats — ${nextSeatCopy}`;
      nextLegBtn.textContent = "Play Game 2 (Flipped)";
      nextLegBtn.classList.remove("hidden");
      rematchBtn.classList.add("hidden");
    } else {
      $("#winnerSub").textContent = match.paired && match.leg === 2
        ? "Both sides of this board are complete."
        : "";
      nextLegBtn.classList.add("hidden");
      rematchBtn.textContent = "New game";
      rematchBtn.classList.remove("hidden");
    }

    $("#winnerModal").classList.add("open");
    refreshMe();
  }

  // ---------------------------------------------------------------- modal helpers

  function closeAllModals() {
    for (const modal of $$(".modal")) modal.classList.remove("open");
  }

  function escapeHtml(text) {
    return String(text == null ? "" : text)
      .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;").replaceAll("'", "&#039;");
  }

  // ---------------------------------------------------------------- boot

  function bind() {
    $("#authForm").addEventListener("submit", submitAuth);
    for (const tab of $$("[data-auth-tab]")) {
      tab.onclick = () => setAuthMode(tab.dataset.authTab);
    }
    $("#accountBtn").onclick = () => (state.user ? openStatsModal() : openAuthModal("login"));
    $("#logoutBtn").onclick = logout;
    $("#newGameBtn").onclick = requestNewMatch;
    if ($("#presetSelect")) {
      $("#presetSelect").addEventListener("change", async (e) => {
        const nextIdx = Number(e.target.value);
        const nextPreset = state.presets[nextIdx];
        if (!nextPreset) return;
        const prevIdx = state.selectedPreset;
        if (state.snap && !state.snap.turn.over) {
          if (!window.confirm(`Switch bot to ${nextPreset.name} and start a new match? The current unfinished game will not be recorded.`)) {
            e.target.value = String(prevIdx);
            return;
          }
        }
        state.selectedPreset = nextIdx;
        if (state.user) await startMatch();
      });
    }
    $("#rematchBtn").onclick = startMatch;
    $("#nextLegBtn").onclick = () => {
      const game = state.snap ? state.snap.id : null;
      const matchId = (state.snap && state.snap.match && state.snap.match.id)
        || (state.pendingMatch && state.pendingMatch.id)
        || null;
      if (game || matchId) playNextLeg({ game, matchId });
    };
    $("#winnerStatsBtn").onclick = openStatsModal;
    $("#board").addEventListener("click", onBoardClick);
    if ($("#sidebarResignBtn")) $("#sidebarResignBtn").onclick = resignGame;
    if ($("#costsBtn") && $("#costsPopover")) {
      $("#costsBtn").onclick = () => $("#costsPopover").classList.toggle("hidden");
      if ($("#closeCostsBtn")) $("#closeCostsBtn").onclick = () => $("#costsPopover").classList.add("hidden");
      document.addEventListener("pointerdown", (e) => {
        const pop = $("#costsPopover");
        if (!pop.classList.contains("hidden") && !pop.contains(e.target) && !$("#costsBtn").contains(e.target)) {
          pop.classList.add("hidden");
        }
      });
    }

    for (const button of $$("[data-close]")) {
      button.onclick = () => $("#" + button.dataset.close).classList.remove("open");
    }
    for (const modal of $$(".modal")) {
      modal.addEventListener("pointerdown", (event) => {
        if (event.target === modal && !["winnerModal", "authModal"].includes(modal.id)) {
          modal.classList.remove("open");
        }
      });
    }

    // Colonist-style keyboard shortcuts (Space Roll/End, R/S/C Build, T Trade, D Dev, K Knight, Esc Cancel)
    document.addEventListener("keydown", (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      const tag = (event.target && event.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (event.key === "Escape") {
        let handled = false;
        for (const id of ["tradeModal", "pickerModal", "statsModal"]) {
          const m = $("#" + id);
          if (m && m.classList.contains("open")) { m.classList.remove("open"); handled = true; }
        }
        if ($("#costsPopover") && !$("#costsPopover").classList.contains("hidden")) {
          $("#costsPopover").classList.add("hidden");
          handled = true;
        }
        if (!handled && state.mode) {
          state.mode = null;
          renderBoard();
          renderControls();
          renderTimer();
        }
        return;
      }
      if ($$(".modal.open").length > 0 || !state.snap || !state.snap.turn.humanTurn || state.snap.turn.over || state.busy) return;
      const key = event.key.toLowerCase();
      if (event.code === "Space") {
        const roll = actionOf("ROLL");
        if (roll) { event.preventDefault(); sendAction(roll.index); return; }
        const end = !state.mode ? actionOf("END_TURN") : null;
        if (end) { event.preventDefault(); sendAction(end.index); return; }
      } else if (key === "r" && hasAction("BUILD_ROAD") && targetCount("BUILD_ROAD")) {
        state.mode = state.mode === "road" ? null : "road";
        renderBoard(); renderControls(); renderTimer();
      } else if (key === "s" && hasAction("BUILD_SETTLEMENT") && targetCount("BUILD_SETTLEMENT")) {
        state.mode = state.mode === "settlement" ? null : "settlement";
        renderBoard(); renderControls(); renderTimer();
      } else if (key === "c" && hasAction("BUILD_CITY") && targetCount("BUILD_CITY")) {
        state.mode = state.mode === "city" ? null : "city";
        renderBoard(); renderControls(); renderTimer();
      } else if (key === "t" && state.snap.trades && state.snap.trades.length) {
        openTrade();
      } else if (key === "d" && hasAction("BUY_DEVELOPMENT_CARD")) {
        const buy = actionOf("BUY_DEVELOPMENT_CARD");
        if (buy) sendAction(buy.index);
      } else if (key === "k" && hasAction("PLAY_KNIGHT_CARD")) {
        const knight = actionOf("PLAY_KNIGHT_CARD");
        if (knight) sendAction(knight.index);
      }
    });
  }

  async function boot() {
    bind();
    await loadConfig();
    await refreshMe();
    if (!state.user) {
      openAuthModal("login");
    } else {
      await resumeOrStartMatch();
    }
    const pollLoop = async () => {
      await poll();
      const fast = state.snap && state.snap.bot && state.snap.bot.thinking;
      setTimeout(pollLoop, fast ? 380 : 850);
    };
    setTimeout(pollLoop, 450);
    setInterval(renderTimer, 100);
  }

  boot();
})();
