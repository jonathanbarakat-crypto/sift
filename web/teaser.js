/* SIFT Interactive Synthetic Gauntlet Teaser (pure client-side).
   Zero network calls, zero vendor data, zero tickers, zero directional arrows.
   Displays deterministic seeded survival facts only — SIFT does not trade. */
(function () {
  "use strict";

  // Deterministic 32-bit PRNG (Mulberry32) for reproducible synthetic metrics.
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function buildPresets() {
    // Seeded jitter stays inside narrow, honest ranges matching each scenario's outcome.
    var r1 = mulberry32(10104);
    var r2 = mulberry32(20209);
    var r3 = mulberry32(30317);
    var r4 = mulberry32(40423);

    return [
      {
        id: "coint_pair",
        kicker: "SYNTHETIC · PAIRS",
        title: "Planted Cointegrated Pair",
        subtitle: "Survives S0 through S4 at the 10Y horizon",
        familyLabel: "Pairs (synthetic stationary spread)",
        horizonLabel: "10Y · 2,520 bars",
        trialRef: "SYN-P-" + String(1000 + Math.floor(r1() * 8999)),
        outcome: "green",
        badgeClass: "ok",
        badgeText: "SURVIVOR · VALIDATED-GREEN",
        verdictTitle: "Survived S0–S4 at 10Y (validated-green)",
        verdictBody: "Every pre-registered gate cleared on the stated 10Y horizon. This certifies statistical durability in the synthetic window — nothing about what to do with it. SIFT shows evidence; you make the calls.",
        progressPct: 100,
        ceremony: [
          { id: "flicker", state: "is-pass", note: "S0–S2 calibration, screen, and block-permutation null cleared." },
          { id: "amber", state: "is-pass", note: "Multiplicity checks (DSR and BH-FDR) cleared at the 10Y stratum." },
          { id: "s5", state: "is-pass", note: "Horizon validation confirmed (CSCV PBO well below 0.50 cap)." }
        ],
        stages: [
          { code: "S0", label: "Calibration", state: "pass", text: "PASS · finite half-life" },
          { code: "S1", label: "Screen", state: "pass", text: "PASS · |t| " + (3.65 + r1() * 0.35).toFixed(2) },
          { code: "S2", label: "Perm null", state: "pass", text: "PASS · p = " + (0.001 + r1() * 0.004).toFixed(4) },
          { code: "S3", label: "DSR / BH", state: "pass", text: "PASS · DSR " + (0.972 + r1() * 0.022).toFixed(3) },
          { code: "S4", label: "Walk-fwd", state: "pass", text: "PASS · |t_rob| " + (3.42 + r1() * 0.38).toFixed(2) }
        ],
        facts: [
          { k: "S2 Perm p-val", v: (0.001 + r1() * 0.004).toFixed(4) + " (B=1000)" },
          { k: "S3 DSR (N_eff)", v: (0.972 + r1() * 0.021).toFixed(3) + " (>= 0.95)" },
          { k: "S4 |t_rob| vs 3.30", v: (3.48 + r1() * 0.25).toFixed(2) + " / 3.30" },
          { k: "CSCV PBO (S=12)", v: (0.14 + r1() * 0.14).toFixed(2) + " (<= 0.50)" }
        ],
        details: [
          "Sub-window consistency: 4 of 5 equal 2Y blocks cleared; max single-block share 0.36 (<= 0.50).",
          "Minimum track record length satisfied inside 2,520 discovery bars (synthetic).",
          "Scope stratum kept strictly isolated from other horizons — zero denominator pooling."
        ]
      },
      {
        id: "random_walk",
        kicker: "SYNTHETIC · NULL",
        title: "Pure Random Walk (Null)",
        subtitle: "Killed at S1 — the gauntlet working as designed",
        familyLabel: "Pairs (synthetic independent walks)",
        horizonLabel: "5Y · 1,260 bars",
        trialRef: "SYN-N-" + String(1000 + Math.floor(r2() * 8999)),
        outcome: "killed",
        badgeClass: "err",
        badgeText: "KILLED · STAGE S1",
        verdictTitle: "Killed at stage S1 — this is the product working",
        verdictBody: "Most candidates do not survive the pre-registered stress test. S1 halted the trial immediately before downstream scoring, and recording the kill keeps the public denominator honest.",
        progressPct: 33,
        ceremony: [
          { id: "flicker", state: "seg-killed", note: "Halted in S1: discovery |t| fell below the pre-registered 2.00 gate." },
          { id: "amber", state: "", note: "Not entered — halted at S1; kill logged to the denominator." },
          { id: "s5", state: "", note: "Not entered — nothing minted, no card emitted." }
        ],
        stages: [
          { code: "S0", label: "Calibration", state: "pass", text: "PASS · harness ok" },
          { code: "S1", label: "Screen", state: "fail", text: "KILL · |t| " + (0.42 + r2() * 0.78).toFixed(2) + " < 2.00" },
          { code: "S2", label: "Perm null", state: "pending", text: "SKIP · killed at S1" },
          { code: "S3", label: "DSR / BH", state: "pending", text: "SKIP · killed at S1" },
          { code: "S4", label: "Walk-fwd", state: "pending", text: "SKIP · killed at S1" }
        ],
        facts: [
          { k: "S1 |t| vs 2.00", v: (0.48 + r2() * 0.65).toFixed(2) + " / 2.00" },
          { k: "S2 Perm null", v: "not run (halted)" },
          { k: "Ledger status", v: "logged as kill" },
          { k: "Card minted", v: "none (0 emitted)" }
        ],
        details: [
          "Pre-registered kill gate triggered cleanly at S1 (|t| < 2.00).",
          "Failed trial increments total_trials and total_killed in its isolated 5Y stratum.",
          "Zero parameter retries or silent window trimming permitted after registration."
        ]
      },
      {
        id: "regime_break",
        kicker: "SYNTHETIC · REGIME BREAK",
        title: "Regime-Break Pair (Edge Decays)",
        subtitle: "Passes 5Y screen; attenuated on deeper 25Y horizon",
        familyLabel: "Pairs (synthetic structural shift)",
        horizonLabel: "5Y screen vs 25Y depth",
        trialRef: "SYN-R-" + String(1000 + Math.floor(r3() * 8999)),
        outcome: "amber",
        badgeClass: "warn",
        badgeText: "ON-WATCH-AMBER",
        verdictTitle: "Passed 5Y screen; attenuated over deeper 25Y horizon",
        verdictBody: "Evidence looks passable inside the narrow 5Y window, then weakens sharply when tested across the full 25Y horizon. Status stays provisional (on-watch-amber) rather than validated-green — SIFT shows evidence; you make the calls.",
        progressPct: 72,
        ceremony: [
          { id: "flicker", state: "is-pass", note: "S0–S2 cleared inside the narrow 5Y synthetic window." },
          { id: "amber", state: "active-amber", note: "On-watch-amber: deeper horizon exposes structural attenuation." },
          { id: "s5", state: "active-amber", note: "25Y hurdle missed and sub-window concentration tripped." }
        ],
        stages: [
          { code: "S0", label: "Calibration", state: "pass", text: "PASS · finite half-life" },
          { code: "S1", label: "Screen", state: "pass", text: "PASS · 5Y |t| " + (2.55 + r3() * 0.4).toFixed(2) },
          { code: "S2", label: "Perm null", state: "pass", text: "PASS · 5Y p = " + (0.018 + r3() * 0.018).toFixed(3) },
          { code: "S3", label: "DSR / BH", state: "amber", text: "WATCH · DSR " + (0.71 + r3() * 0.14).toFixed(3) },
          { code: "S4", label: "Walk-fwd", state: "amber", text: "ATTEN · 25Y |t| " + (1.42 + r3() * 0.55).toFixed(2) }
        ],
        facts: [
          { k: "5Y Screen |t|", v: (2.62 + r3() * 0.35).toFixed(2) + " (hurdle 3.74)" },
          { k: "25Y Depth |t|", v: (1.51 + r3() * 0.45).toFixed(2) + " (hurdle 3.00)" },
          { k: "DSR (25Y stratum)", v: (0.68 + r3() * 0.16).toFixed(3) + " (< 0.95)" },
          { k: "Sub-window share", v: (0.69 + r3() * 0.12).toFixed(2) + " (> 0.60 cap)" }
        ],
        details: [
          "Single-regime burst concentrated 69%+ of positive block activity into 1 of 5 blocks.",
          "Deeper 25Y check keeps the card out of validated-green and caps survivor class at on-watch-amber.",
          "Horizon-specific denominators stay separate; 5Y and 25Y trials never pool."
        ]
      },
      {
        id: "lead_lag",
        kicker: "SYNTHETIC · LEAD-LAG",
        title: "Directed Lead-Lag (Lag 2d)",
        subtitle: "Passes S0–S2; Berger IUT and Bronze anti-flood floor",
        familyLabel: "Lead-Lag (synthetic directed, lag 2d)",
        horizonLabel: "10Y · 2,520 bars",
        trialRef: "SYN-L-" + String(1000 + Math.floor(r4() * 8999)),
        outcome: "amber",
        badgeClass: "warn",
        badgeText: "BRONZE FLOOR · IUT ILLUSTRATION",
        verdictTitle: "Cleared S0–S2; gated by Berger IUT & Bronze anti-flood floor",
        verdictBody: "Illustrates how directed lead-lag candidates must clear both forward predictability and reverse-direction exclusion under the Berger intersection-union test (IUT). Clearing S0–S2 alone is not enough for Silver: the Bronze anti-flood floor requires S2 p_perm <= 0.01 and strictly positive after-cost standardized strength.",
        progressPct: 82,
        ceremony: [
          { id: "flicker", state: "is-pass", note: "S0–S2 cleared on synthetic lag 2d structure (zero stale-quote breach)." },
          { id: "amber", state: "active-amber", note: "Berger IUT evaluated forward versus reverse null; capped below Silver." },
          { id: "s5", state: "active-amber", note: "Bronze anti-flood check enforces p_perm <= 0.01 and after-cost > 0." }
        ],
        stages: [
          { code: "S0", label: "Calibration", state: "pass", text: "PASS · lag 2d ok" },
          { code: "S1", label: "Screen", state: "pass", text: "PASS · |t| " + (2.35 + r4() * 0.45).toFixed(2) },
          { code: "S2", label: "Perm null", state: "pass", text: "PASS · p = " + (0.006 + r4() * 0.003).toFixed(4) },
          { code: "S3", label: "Berger IUT", state: "amber", text: "CHECK · max(p) " + (0.014 + r4() * 0.012).toFixed(3) },
          { code: "S4", label: "Anti-flood", state: "amber", text: "FLOOR · Bronze cap" }
        ],
        facts: [
          { k: "Lag / Hold (W=H)", v: "2 bars (pre-registered)" },
          { k: "S2 Perm p-val", v: (0.006 + r4() * 0.003).toFixed(4) + " (<= 0.01 floor)" },
          { k: "Berger IUT max(p)", v: (0.016 + r4() * 0.010).toFixed(3) + " (fwd vs rev)" },
          { k: "CSCV PBO (S=12)", v: (0.38 + r4() * 0.16).toFixed(2) + " (near 0.50 cap)" }
        ],
        details: [
          "Berger IUT rejects the composite null only when the WORST leg p clears threshold.",
          "Bronze anti-flood floor prevents noisy S0–S2 passers from crowding the public registry.",
          "No tickers and no directional instructions appear on public artifacts — survival facts only."
        ]
      }
    ];
  }

  function makeEl(tag, cls, text) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function clearEl(el) {
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function init() {
    var root = document.getElementById("teaser-app");
    if (!root) return;

    var presets = buildPresets();
    var presetById = {};
    presets.forEach(function (p) { presetById[p.id] = p; });

    var activeId = presets[0].id;
    var timers = [];
    var reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function cancelTimers() {
      while (timers.length) {
        window.clearTimeout(timers.pop());
      }
    }

    var presetGrid = document.getElementById("teaser-presets");
    var metaTitle = document.getElementById("teaser-meta-title");
    var metaSub = document.getElementById("teaser-meta-sub");
    var runBtn = document.getElementById("teaser-run-btn");
    var progressFill = document.getElementById("teaser-progress-fill");
    var segFlicker = document.getElementById("teaser-seg-flicker");
    var segAmber = document.getElementById("teaser-seg-amber");
    var segS5 = document.getElementById("teaser-seg-s5");
    var segFlickerNote = document.getElementById("teaser-seg-flicker-note");
    var segAmberNote = document.getElementById("teaser-seg-amber-note");
    var segS5Note = document.getElementById("teaser-seg-s5-note");
    var stagesWrap = document.getElementById("teaser-stages");
    var horizonTag = document.getElementById("teaser-horizon-tag");
    var verdictBox = document.getElementById("teaser-verdict-box");
    var verdictTitle = document.getElementById("teaser-verdict-title");
    var verdictBadge = document.getElementById("teaser-verdict-badge");
    var verdictBody = document.getElementById("teaser-verdict-body");
    var factsGrid = document.getElementById("teaser-facts-grid");
    var detailList = document.getElementById("teaser-detail-list");

    function renderPresetButtons() {
      clearEl(presetGrid);
      presets.forEach(function (p) {
        var btn = makeEl("button", "teaser-preset-btn" + (p.id === activeId ? " active" : ""));
        btn.type = "button";
        btn.setAttribute("data-preset-id", p.id);
        btn.setAttribute("aria-pressed", p.id === activeId ? "true" : "false");

        var kicker = makeEl("span", "preset-kicker", p.kicker);
        var title = makeEl("span", "preset-title", p.title);
        var sub = makeEl("span", "preset-sub", p.subtitle);
        btn.appendChild(kicker);
        btn.appendChild(title);
        btn.appendChild(sub);

        btn.addEventListener("click", function () {
          selectPreset(p.id, false);
        });
        presetGrid.appendChild(btn);
      });
    }

    function resetVisual(preset) {
      metaTitle.textContent = preset.title;
      metaSub.textContent = preset.familyLabel + " · " + preset.horizonLabel + " · Ref " + preset.trialRef;
      horizonTag.textContent = preset.horizonLabel;

      progressFill.style.width = "0%";
      progressFill.className = "teaser-progress-fill";

      segFlicker.className = "ceremony-seg";
      segAmber.className = "ceremony-seg";
      segS5.className = "ceremony-seg";
      segFlickerNote.textContent = "Awaiting synthetic run";
      segAmberNote.textContent = "Awaiting synthetic run";
      segS5Note.textContent = "Awaiting synthetic run";

      clearEl(stagesWrap);
      preset.stages.forEach(function (st) {
        stagesWrap.appendChild(makeEl("span", "stage pending", st.code + " · " + st.label));
      });

      verdictBox.className = "verdict-box";
      verdictTitle.textContent = "Ready to run synthetic gauntlet";
      verdictBadge.className = "pill inf";
      verdictBadge.textContent = "SYNTHETIC · IDLE";
      verdictBody.textContent = "Select any preset above and click Run synthetic teaser to step through the three-segment ceremony and inspect deterministic survival facts.";
      clearEl(factsGrid);
      clearEl(detailList);
    }

    function applyCompleted(preset) {
      progressFill.style.width = preset.progressPct + "%";
      progressFill.className = "teaser-progress-fill" +
        (preset.outcome === "killed" ? " is-killed" : preset.outcome === "amber" ? " is-amber" : "");

      segFlicker.className = "ceremony-seg" + (preset.ceremony[0].state ? " " + preset.ceremony[0].state : "");
      segAmber.className = "ceremony-seg" + (preset.ceremony[1].state ? " " + preset.ceremony[1].state : "");
      segS5.className = "ceremony-seg" + (preset.ceremony[2].state ? " " + preset.ceremony[2].state : "");
      segFlickerNote.textContent = preset.ceremony[0].note;
      segAmberNote.textContent = preset.ceremony[1].note;
      segS5Note.textContent = preset.ceremony[2].note;

      clearEl(stagesWrap);
      preset.stages.forEach(function (st) {
        var cls = st.state === "pass" ? "pass" : st.state === "fail" ? "fail" : st.state === "amber" ? "amber" : "pending";
        stagesWrap.appendChild(makeEl("span", "stage " + cls, st.code + " · " + st.text));
      });

      verdictBox.className = "verdict-box " + preset.outcome;
      verdictTitle.textContent = preset.verdictTitle;
      verdictBadge.className = "pill " + preset.badgeClass;
      verdictBadge.textContent = preset.badgeText;
      verdictBody.textContent = preset.verdictBody;

      clearEl(factsGrid);
      preset.facts.forEach(function (f) {
        var tile = makeEl("div", "teaser-fact");
        tile.appendChild(makeEl("span", "teaser-fact-k", f.k));
        tile.appendChild(makeEl("span", "teaser-fact-v", f.v));
        factsGrid.appendChild(tile);
      });

      clearEl(detailList);
      preset.details.forEach(function (line) {
        detailList.appendChild(makeEl("li", "", line));
      });
      runBtn.disabled = false;
      runBtn.textContent = "Run synthetic teaser";
    }

    function updateStageChip(index, cls, text) {
      var chip = stagesWrap.children[index];
      if (!chip) return;
      chip.className = "stage " + cls;
      chip.textContent = text;
    }

    function runCeremony(preset) {
      cancelTimers();
      resetVisual(preset);

      if (reducedMotion) {
        applyCompleted(preset);
        return;
      }

      runBtn.disabled = true;
      runBtn.textContent = "Running ceremony…";

      // Segment 1: Flicker (S0-S2)
      progressFill.style.width = "16%";
      segFlicker.className = "ceremony-seg is-running";
      segFlickerNote.textContent = "Running S0 calibration, S1 screen, and S2 block-permutation null…";
      verdictBadge.className = "pill inf";
      verdictBadge.textContent = "1 · FLICKER";
      verdictTitle.textContent = "Running synthetic stage checks (S0–S2)";
      verdictBody.textContent = "Pre-registered gates execute strictly in sequence on synthetic inputs.";
      updateStageChip(0, "running", "S0 · checking…");

      timers.push(window.setTimeout(function () {
        updateStageChip(0, "pass", preset.stages[0].code + " · " + preset.stages[0].text);
        updateStageChip(1, "running", "S1 · checking…");
        progressFill.style.width = "28%";
      }, 280));

      timers.push(window.setTimeout(function () {
        if (preset.outcome === "killed") {
          applyCompleted(preset);
          return;
        }
        updateStageChip(1, "pass", preset.stages[1].code + " · " + preset.stages[1].text);
        updateStageChip(2, "running", "S2 · permuting…");
        progressFill.style.width = "44%";
      }, 620));

      // Segment 2: Amber control (multiplicity / Berger IUT)
      timers.push(window.setTimeout(function () {
        updateStageChip(2, "pass", preset.stages[2].code + " · " + preset.stages[2].text);
        segFlicker.className = "ceremony-seg is-pass";
        segFlickerNote.textContent = preset.ceremony[0].note;
        segAmber.className = "ceremony-seg active-amber";
        segAmberNote.textContent = "Checking multiplicity stratum & control gates…";
        verdictBadge.className = "pill warn";
        verdictBadge.textContent = "2 · AMBER CONTROL";
        verdictTitle.textContent = "Holding at amber control check";
        updateStageChip(3, "running", preset.stages[3].code + " · scoring…");
        progressFill.style.width = "64%";
      }, 980));

      // Segment 3: Horizon validation
      timers.push(window.setTimeout(function () {
        var s3Cls = preset.stages[3].state === "pass" ? "pass" : "amber";
        updateStageChip(3, s3Cls, preset.stages[3].code + " · " + preset.stages[3].text);
        segAmber.className = "ceremony-seg" + (preset.ceremony[1].state ? " " + preset.ceremony[1].state : "");
        segAmberNote.textContent = preset.ceremony[1].note;
        segS5.className = "ceremony-seg is-running";
        segS5Note.textContent = "Running horizon walk-forward & CSCV PBO verification…";
        verdictBadge.className = "pill inf";
        verdictBadge.textContent = "3 · HORIZON VALIDATION";
        verdictTitle.textContent = "Completing horizon validation";
        updateStageChip(4, "running", preset.stages[4].code + " · verifying…");
        progressFill.style.width = "84%";
      }, 1360));

      timers.push(window.setTimeout(function () {
        applyCompleted(preset);
      }, 1780));
    }

    function selectPreset(id, autoRun) {
      if (!presetById[id]) return;
      cancelTimers();
      activeId = id;
      var buttons = presetGrid.querySelectorAll(".teaser-preset-btn");
      for (var i = 0; i < buttons.length; i += 1) {
        var isActive = buttons[i].getAttribute("data-preset-id") === activeId;
        buttons[i].classList.toggle("active", isActive);
        buttons[i].setAttribute("aria-pressed", isActive ? "true" : "false");
      }
      runBtn.disabled = false;
      runBtn.textContent = "Run synthetic teaser";
      var preset = presetById[activeId];
      if (autoRun) {
        runCeremony(preset);
      } else {
        resetVisual(preset);
      }
    }

    runBtn.addEventListener("click", function () {
      runCeremony(presetById[activeId]);
    });

    renderPresetButtons();
    resetVisual(presetById[activeId]);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
