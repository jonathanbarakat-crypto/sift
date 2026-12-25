/* SIFT Multi-Horizon Decks (S6) UI module (v4.2 §4-§5 + v4.4 §5-§6).
   Self-contained IIFE attaching to #tab-decks. All deck labels, rank phrases,
   horizon labels, explainers, caveats, warnings, and glossary entries come
   strictly from server responses built in sift/decks/copy.py.
   Zero innerHTML, zero raw market data, zero tickers. */
(function () {
  "use strict";

  var state = {
    initialized: false,
    buckets: null,
    cards: [],
    decks: [],
    selectedCustomIds: {},
    selectedDeckId: null
  };

  function $(id) { return document.getElementById(id); }

  function clearEl(el) {
    while (el && el.firstChild) { el.removeChild(el.firstChild); }
  }

  function renderEmptyState(container, title, body, cue) {
    var box = mk("div", { className: "empty-state", role: "status" });
    box.appendChild(mk("p", { className: "empty-state-title" }, title));
    box.appendChild(mk("p", { className: "empty-state-body" }, body));
    if (cue) box.appendChild(mk("p", { className: "empty-state-cue" }, cue));
    container.appendChild(box);
  }

  function mk(tag, attrs, text) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === "className") el.className = attrs[k];
        else if (k === "checked") el.checked = !!attrs[k];
        else if (k === "disabled") el.disabled = !!attrs[k];
        else el.setAttribute(k, attrs[k]);
      });
    }
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function setMsg(el, text, kind) {
    if (!el) return;
    el.textContent = text || "";
    el.className = "form-msg" + (kind ? " " + kind : "");
  }

  function api(url, opts) {
    var cfg = Object.assign({ credentials: "same-origin", headers: {} }, opts || {});
    if (cfg.body && typeof cfg.body === "object") {
      cfg.headers["Content-Type"] = "application/json";
      cfg.body = JSON.stringify(cfg.body);
    }
    cfg.headers["Accept"] = "application/json";
    return fetch(url, cfg).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        return { ok: res.ok, status: res.status, data: data };
      });
    });
  }

  function fmtVal(v) {
    if (v === null || v === undefined || v === "") return "—";
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
    return String(v);
  }

  function shortId(id) {
    var s = String(id || "");
    if (s.length <= 18) return s;
    return s.slice(0, 12) + "…" + s.slice(-4);
  }

  function formatSectorLabel(sec) {
    return String(sec || "all").replace(/_/g, " ");
  }

  function ensureShell() {
    var root = $("tab-decks");
    if (!root) return null;
    if (state.initialized && $("decks-ranked-form")) return root;
    clearEl(root);

    var grid = mk("div", { className: "dash-grid" });

    // ---- Left column: Ranked Builder, Custom Builder, Owned Decks ----
    var left = mk("div", { style: "display:grid;gap:18px" });

    // Ranked Bucket Builder
    var rankedBox = mk("div", { className: "panel-box" });
    rankedBox.appendChild(mk("p", { className: "eyebrow" }, "Pre-registered bucket grid · S6 portfolio gauntlet"));
    rankedBox.appendChild(mk("h2", { style: "margin-top:6px" }, "Multi-Horizon Ranked Decks"));
    rankedBox.appendChild(mk("p", { className: "fine-print serif", id: "decks-candidates-line" }));
    rankedBox.appendChild(mk("p", { className: "fine-print", id: "decks-caveat-line" }));

    var countsWrap = mk("div", { id: "decks-eligible-counts", className: "rows", style: "margin-top:10px" });
    rankedBox.appendChild(countsWrap);

    var rForm = mk("form", { id: "decks-ranked-form", style: "margin-top:14px" });
    var rGrid = mk("div", { className: "config-grid" });

    var scWrap = mk("div");
    scWrap.appendChild(mk("label", { className: "field-label", for: "decks-ranked-scope" }, "Scope"));
    scWrap.appendChild(mk("select", { className: "input mono", id: "decks-ranked-scope" }));
    rGrid.appendChild(scWrap);

    var hWrap = mk("div");
    hWrap.appendChild(mk("label", { className: "field-label", for: "decks-ranked-horizon" }, "Horizon bucket"));
    hWrap.appendChild(mk("select", { className: "input mono", id: "decks-ranked-horizon" }));
    rGrid.appendChild(hWrap);

    var szWrap = mk("div");
    szWrap.appendChild(mk("label", { className: "field-label", for: "decks-ranked-size" }, "Bucket size (K)"));
    szWrap.appendChild(mk("select", { className: "input mono", id: "decks-ranked-size" }));
    rGrid.appendChild(szWrap);

    var secWrap = mk("div");
    secWrap.appendChild(mk("label", { className: "field-label", for: "decks-ranked-sector" }, "Sector split"));
    secWrap.appendChild(mk("select", { className: "input", id: "decks-ranked-sector" }));
    rGrid.appendChild(secWrap);

    rForm.appendChild(rGrid);

    var famField = mk("div", { className: "field-group" });
    famField.appendChild(mk("div", { className: "field-label" }, "Family mix"));
    famField.appendChild(mk("div", { id: "decks-ranked-families", style: "display:flex;gap:14px;flex-wrap:wrap" }));
    rForm.appendChild(famField);

    var rRunLbl = mk("label", { className: "tos-row", for: "decks-ranked-run-s6" });
    rRunLbl.appendChild(mk("input", { type: "checkbox", id: "decks-ranked-run-s6", checked: true }));
    rRunLbl.appendChild(mk("span", {}, "Run S6 portfolio gauntlet immediately"));
    rForm.appendChild(rRunLbl);

    var rBtns = mk("div", { style: "margin-top:12px;display:flex;gap:8px;flex-wrap:wrap" });
    rBtns.appendChild(mk("button", { type: "submit", className: "btn btn-primary", id: "decks-ranked-submit" }, "Register ranked deck"));
    var refBtn = mk("button", { type: "button", className: "btn btn-ghost btn-sm", id: "decks-refresh-btn" }, "Refresh");
    refBtn.addEventListener("click", refreshAll);
    rBtns.appendChild(refBtn);
    rForm.appendChild(rBtns);
    rForm.appendChild(mk("p", { className: "form-msg", id: "decks-ranked-msg", role: "status", "aria-live": "polite" }));
    rankedBox.appendChild(rForm);
    left.appendChild(rankedBox);

    // Custom Hand-Picked Deck Builder
    var customBox = mk("div", { className: "panel-box" });
    customBox.appendChild(mk("p", { className: "eyebrow" }, "Sandbox · Unranked · Unshareable"));
    customBox.appendChild(mk("h3", { style: "margin-top:6px" }, "Custom Hand-Picked Deck"));
    customBox.appendChild(mk("p", { className: "fine-print serif", id: "decks-custom-warning-line" }));

    var cForm = mk("form", { id: "decks-custom-form", style: "margin-top:10px" });
    var cScopeWrap = mk("div", { className: "field-group" });
    cScopeWrap.appendChild(mk("label", { className: "field-label", for: "decks-custom-scope" }, "Scope"));
    cScopeWrap.appendChild(mk("select", { className: "input mono", id: "decks-custom-scope" }));
    cForm.appendChild(cScopeWrap);

    cForm.appendChild(mk("div", { className: "field-label" }, "Select cards (grouped by opaque connection key)"));
    cForm.appendChild(mk("p", { className: "fine-print", id: "decks-dup-hint" }));
    cForm.appendChild(mk("div", { className: "rows", id: "decks-custom-cards", style: "max-height:260px;overflow:auto;margin-top:8px" }));

    var cRunLbl = mk("label", { className: "tos-row", for: "decks-custom-run-s6", style: "margin-top:12px" });
    cRunLbl.appendChild(mk("input", { type: "checkbox", id: "decks-custom-run-s6", checked: true }));
    cRunLbl.appendChild(mk("span", {}, "Run S6 portfolio telemetry immediately"));
    cForm.appendChild(cRunLbl);

    cForm.appendChild(mk("button", { type: "submit", className: "btn btn-brass", id: "decks-custom-submit", style: "margin-top:10px" }, "Register custom deck"));
    cForm.appendChild(mk("p", { className: "form-msg", id: "decks-custom-msg", role: "status", "aria-live": "polite" }));
    customBox.appendChild(cForm);
    left.appendChild(customBox);

    // Owned Decks List
    var listBox = mk("div", { className: "panel-box" });
    listBox.appendChild(mk("p", { className: "eyebrow" }, "Non-transferable custody · Append-only deck ledger"));
    listBox.appendChild(mk("h3", { style: "margin-top:6px" }, "Your Decks"));
    listBox.appendChild(mk("div", { className: "rows", id: "decks-list", style: "margin-top:10px" }));
    left.appendChild(listBox);

    grid.appendChild(left);

    // ---- Right column: Deck Face / S6 Telemetry Panel + Glossary ----
    var right = mk("div", { id: "decks-face-panel" });
    var emptyCard = mk("div", { className: "panel-box" });
    emptyCard.appendChild(mk("p", { className: "eyebrow" }, "Server-rendered deck face & S6 telemetry"));
    emptyCard.appendChild(mk("h3", { className: "heading-gap" }, "Select a deck to inspect"));
    emptyCard.appendChild(mk("p", { className: "fine-print serif" }, "Ranked deck faces display server-checked evidence labels, effective overlap horizon, and S6 telemetry only."));
    right.appendChild(emptyCard);
    grid.appendChild(right);

    root.appendChild(grid);

    rForm.addEventListener("submit", onSubmitRanked);
    cForm.addEventListener("submit", onSubmitCustom);
    state.initialized = true;
    return root;
  }

  function fillSelect(el, values, labelFn) {
    if (!el) return;
    var prev = el.value;
    clearEl(el);
    (values || []).forEach(function (v) {
      var opt = mk("option", { value: String(v) }, labelFn ? labelFn(v) : String(v));
      if (prev && String(v) === prev) opt.selected = true;
      el.appendChild(opt);
    });
  }

  function renderBucketsMeta() {
    var b = state.buckets;
    if (!b) return;
    if ($("decks-candidates-line")) $("decks-candidates-line").textContent = b.cards_are_candidates || "";
    if ($("decks-caveat-line")) $("decks-caveat-line").textContent = b.telemetry_caveat || "";
    if ($("decks-custom-warning-line")) $("decks-custom-warning-line").textContent = b.custom_warning || "";

    fillSelect($("decks-ranked-scope"), b.scopes || []);
    fillSelect($("decks-custom-scope"), b.scopes || []);
    fillSelect($("decks-ranked-horizon"), b.horizons || []);
    fillSelect($("decks-ranked-size"), b.sizes || []);
    fillSelect($("decks-ranked-sector"), b.sectors || [], formatSectorLabel);

    var famWrap = $("decks-ranked-families");
    if (famWrap) {
      clearEl(famWrap);
      (b.families || []).forEach(function (fam) {
        var lbl = mk("label", { className: "tos-row", style: "margin:0" });
        lbl.appendChild(mk("input", {
          type: "checkbox",
          value: String(fam),
          "data-deck-family": String(fam),
          checked: fam === "pairs"
        }));
        lbl.appendChild(mk("span", { className: "mono" }, String(fam)));
        famWrap.appendChild(lbl);
      });
    }

    var countsEl = $("decks-eligible-counts");
    if (countsEl) {
      clearEl(countsEl);
      var ec = b.eligible_counts || {};
      (b.horizons || []).forEach(function (h) {
        var rowData = ec[h] || {};
        var row = mk("div", { className: "row" });
        row.appendChild(mk("span", { className: "mono" }, String(h).toUpperCase()));
        var pills = mk("div", { style: "display:flex;gap:6px;flex-wrap:wrap" });
        (b.families || []).forEach(function (f) {
          pills.appendChild(mk("span", { className: "tag" }, f + ": " + fmtVal(rowData[f] || 0)));
        });
        pills.appendChild(mk("span", { className: "pill inf" }, "unique total: " + fmtVal(rowData.mixed_families || 0)));
        row.appendChild(pills);
        countsEl.appendChild(row);
      });
    }
  }

  function renderCustomCards() {
    var wrap = $("decks-custom-cards");
    var hint = $("decks-dup-hint");
    if (!wrap) return;
    clearEl(wrap);

    var cards = state.cards || [];
    if (!cards.length) {
      renderEmptyState(
        wrap,
        "No eligible cards yet",
        "With a roughly 99.94% empirical kill rate, building a pool requires repeated pre-registered runs. At most one card per opaque connection group key can enter a deck.",
        "Next step: run candidates in Guided First Run & Mining to accumulate surviving cards."
      );
      if (hint) hint.textContent = "";
      return;
    }

    var byGroup = {};
    var selectedGroups = {};
    cards.forEach(function (c) {
      var gk = c.connection_group_key || ("ungrouped:" + c.card_id);
      if (!byGroup[gk]) byGroup[gk] = [];
      byGroup[gk].push(c);
      if (state.selectedCustomIds[c.card_id] && c.connection_group_key) {
        selectedGroups[c.connection_group_key] = (selectedGroups[c.connection_group_key] || 0) + 1;
      }
    });

    var dupSelected = Object.keys(selectedGroups).some(function (k) { return selectedGroups[k] > 1; });
    if (hint) {
      hint.textContent = dupSelected
        ? "Duplicate underlying connection selected across horizons — server will refuse until only one card per connection group is checked."
        : "At most one card per opaque connection group key may enter the same deck.";
      hint.className = dupSelected ? "form-msg err" : "fine-print";
    }

    Object.keys(byGroup).sort().forEach(function (gk) {
      var group = byGroup[gk];
      var shared = group.length > 1;
      group.forEach(function (c) {
        var row = mk("label", { className: "row clickable", style: "margin:0" });
        var left = mk("div", { style: "display:flex;gap:8px;align-items:center;flex-wrap:wrap" });
        var cb = mk("input", {
          type: "checkbox",
          value: c.card_id,
          checked: !!state.selectedCustomIds[c.card_id]
        });
        cb.addEventListener("change", function () {
          if (cb.checked) state.selectedCustomIds[c.card_id] = true;
          else delete state.selectedCustomIds[c.card_id];
          renderCustomCards();
        });
        left.appendChild(cb);
        left.appendChild(mk("span", { className: "mono" }, shortId(c.card_id)));
        left.appendChild(mk("span", { className: "tag" }, c.family));
        if (c.horizon_years) left.appendChild(mk("span", { className: "tag" }, c.horizon_years + "Y"));
        if (c.tier) left.appendChild(mk("span", { className: "tag" }, c.tier));
        if (c.kind === "ghost") left.appendChild(mk("span", { className: "pill warn" }, "ghost"));
        row.appendChild(left);

        var right = mk("div", { style: "display:flex;gap:6px;align-items:center;flex-wrap:wrap" });
        if (c.connection_group_key) {
          right.appendChild(mk("span", { className: shared ? "pill warn" : "tag" },
            shortId(c.connection_group_key) + (shared ? " (" + group.length + " horizons)" : "")
          ));
        }
        row.appendChild(right);
        wrap.appendChild(row);
      });
    });
  }

  function renderDecksList() {
    var wrap = $("decks-list");
    if (!wrap) return;
    clearEl(wrap);
    if (!state.decks.length) {
      renderEmptyState(
        wrap,
        "No ranked or custom decks registered",
        "Ranked S6 decks require k ≥ 5 eligible cards in the selected bucket and stay empty until that threshold is met.",
        "Next step: check eligible counts above, then register a ranked bucket (at k ≥ 5) or a custom sandbox deck."
      );
      return;
    }

    state.decks.forEach(function (d) {
      var row = mk("div", { className: "row" });
      var meta = mk("div", { style: "display:grid;gap:4px" });
      var top = mk("div", { style: "display:flex;gap:6px;align-items:center;flex-wrap:wrap" });
      top.appendChild(mk("span", { className: "mono" }, shortId(d.deck_id)));
      top.appendChild(mk("span", { className: d.kind === "custom" ? "pill warn" : "pill inf" },
        d.kind === "custom" ? "custom (unranked)" : ("rank " + (d.rank || "F"))
      ));
      if (d.s6_pass === true) top.appendChild(mk("span", { className: "pill ok" }, "S6 pass"));
      else if (d.s6_pass === false) top.appendChild(mk("span", { className: "pill warn" }, "S6 fail"));
      else top.appendChild(mk("span", { className: "tag" }, "S6 pending"));
      meta.appendChild(top);

      var sub = mk("div", { className: "fine-print mono", style: "margin:0" },
        (d.horizon_label || d.horizon) + " · K=" + d.size + " · " + formatSectorLabel(d.sector) + " · " + (d.family_mix || []).join(",")
      );
      meta.appendChild(sub);
      row.appendChild(meta);

      var actions = mk("div", { style: "display:flex;gap:6px;flex-wrap:wrap" });
      var runBtn = mk("button", { type: "button", className: "btn btn-ghost btn-sm" }, "Run S6");
      runBtn.addEventListener("click", function () { runDeckS6(d.deck_id, runBtn); });
      actions.appendChild(runBtn);

      var faceBtn = mk("button", { type: "button", className: "btn btn-primary btn-sm" }, "Inspect Deck Face");
      faceBtn.addEventListener("click", function () { inspectDeckFace(d); });
      actions.appendChild(faceBtn);

      row.appendChild(actions);
      wrap.appendChild(row);
    });
  }

  function appendTelemetryGrid(parent, s6) {
    if (!s6) return;
    var items = [
      ["pbo", s6.pbo],
      ["pbo_S", s6.pbo_S],
      ["n_eff", s6.n_eff],
      ["name_overlap_mean", s6.name_overlap_mean],
      ["half_spread_bps_used", s6.half_spread_bps_used],
      ["cost_source", s6.cost_source],
      ["dsr", s6.dsr],
      ["t_net", s6.t_net],
      ["min_trl", s6.min_trl],
      ["T_scope", s6.T_scope],
      ["rebalance_cadence", s6.rebalance_cadence],
      ["effective_scope_id", s6.effective_scope_id]
    ];
    var grid = mk("div", { className: "config-grid" });
    items.forEach(function (pair) {
      var cell = mk("div", { className: "panel-box", style: "padding:8px 10px" });
      cell.appendChild(mk("div", { className: "field-label", style: "margin-bottom:2px;font-size:0.74rem" }, pair[0]));
      cell.appendChild(mk("div", { className: "mono", style: "font-size:0.84rem" }, fmtVal(pair[1])));
      grid.appendChild(cell);
    });
    parent.appendChild(grid);
  }

  function appendGlossary(parent) {
    var gloss = state.buckets && state.buckets.decks_glossary;
    if (!gloss || !Object.keys(gloss).length) return;
    var gBox = mk("div", { className: "glossary-list", style: "margin-top:12px" });
    gBox.appendChild(mk("div", { className: "field-label" }, "Deck glossary"));
    Object.keys(gloss).forEach(function (term) {
      var det = mk("details");
      det.appendChild(mk("summary", {}, term));
      det.appendChild(mk("p", {}, gloss[term]));
      gBox.appendChild(det);
    });
    parent.appendChild(gBox);
  }

  function renderTelemetryPanel(deck, faceData, errorText) {
    var panel = $("decks-face-panel");
    if (!panel) return;
    clearEl(panel);

    var card = mk("div", { className: "tcard" });
    var band = mk("div", { className: "band" });
    band.appendChild(mk("span", {}, deck.kind === "custom" ? "Informational Sandbox Deck" : "Ranked Deck Artifact"));
    band.appendChild(mk("span", { className: deck.kind === "custom" ? "pill warn" : "pill inf" },
      deck.kind === "custom" ? "UNRANKED" : ("RANK " + (deck.rank || "F"))
    ));
    card.appendChild(band);

    var body = mk("div", { className: "body" });
    var rankLabel = (faceData && faceData.rank_label) || deck.rank_label || "";
    var horizonLabel = (faceData && faceData.horizon_label) || deck.horizon_label || "";
    body.appendChild(mk("p", { className: "mono", style: "margin:0 0 6px;color:var(--ink)" }, rankLabel));
    if (horizonLabel) body.appendChild(mk("p", { className: "tag", style: "margin:0 0 10px" }, horizonLabel));

    if (errorText) {
      body.appendChild(mk("p", { className: "form-msg err", style: "margin-top:0" }, errorText));
    }
    if (faceData && faceData.explainer) {
      body.appendChild(mk("p", { className: "explainer" }, faceData.explainer));
    }
    if (deck.kind === "custom" && state.buckets && state.buckets.custom_warning) {
      body.appendChild(mk("p", { className: "pill warn", style: "white-space:normal;border-radius:8px;padding:8px 10px;margin-bottom:10px" }, state.buckets.custom_warning));
    } else if (state.buckets && state.buckets.telemetry_caveat) {
      body.appendChild(mk("p", { className: "fine-print serif", style: "margin-top:0" }, state.buckets.telemetry_caveat));
    }

    var s6 = (faceData && faceData.stage_stats && Object.keys(faceData.stage_stats).length)
      ? faceData.stage_stats
      : deck.s6_summary;
    appendTelemetryGrid(body, s6);

    if (faceData && faceData.candidates_line) {
      body.appendChild(mk("p", { className: "fine-print serif" }, faceData.candidates_line));
    }
    if (faceData && faceData.disclaimer) {
      body.appendChild(mk("p", { className: "fine-print" }, faceData.disclaimer));
    }
    appendGlossary(body);

    card.appendChild(body);
    panel.appendChild(card);
  }

  function inspectDeckFace(deck) {
    state.selectedDeckId = deck.deck_id;
    api("/api/decks/" + encodeURIComponent(deck.deck_id) + "/face").then(function (r) {
      if (r.ok && r.data && r.data.face) {
        renderTelemetryPanel(deck, r.data.face, null);
      } else {
        renderTelemetryPanel(deck, null, (r.data && r.data.error) || "Deck face unavailable.");
      }
    });
  }

  function runDeckS6(deckId, btn) {
    if (btn) btn.disabled = true;
    api("/api/decks/" + encodeURIComponent(deckId) + "/run-s6", { method: "POST" })
      .then(function (r) {
        if (r.ok && r.data && r.data.deck) {
          refreshDecks();
          renderTelemetryPanel(r.data.deck, null, null);
        } else {
          setMsg($("decks-ranked-msg"), (r.data && r.data.error) || "Unable to evaluate deck.", "err");
        }
      })
      .finally(function () { if (btn) btn.disabled = false; });
  }

  function onSubmitRanked(ev) {
    ev.preventDefault();
    var msg = $("decks-ranked-msg");
    var submit = $("decks-ranked-submit");
    var famMix = [];
    document.querySelectorAll("[data-deck-family]:checked").forEach(function (cb) {
      famMix.push(cb.value);
    });
    if (!famMix.length) {
      setMsg(msg, "Select at least one family.", "err");
      return;
    }
    submit.disabled = true;
    setMsg(msg, "Registering ranked deck…", "");
    api("/api/decks/ranked", {
      method: "POST",
      body: {
        scope_id: $("decks-ranked-scope").value,
        horizon: $("decks-ranked-horizon").value,
        size: Number($("decks-ranked-size").value),
        sector: $("decks-ranked-sector").value,
        family_mix: famMix,
        run_s6: !!$("decks-ranked-run-s6").checked
      }
    }).then(function (r) {
      if (r.ok && r.data && r.data.deck) {
        setMsg(msg, "Ranked deck saved.", "ok");
        refreshDecks();
        renderTelemetryPanel(r.data.deck, null, null);
      } else {
        setMsg(msg, (r.data && r.data.error) || "Ranked deck request refused.", "err");
      }
    }).finally(function () { submit.disabled = false; });
  }

  function onSubmitCustom(ev) {
    ev.preventDefault();
    var msg = $("decks-custom-msg");
    var submit = $("decks-custom-submit");
    var ids = Object.keys(state.selectedCustomIds);
    if (!ids.length) {
      setMsg(msg, "Select at least one card.", "err");
      return;
    }
    submit.disabled = true;
    setMsg(msg, "Registering custom deck…", "");
    api("/api/decks/custom", {
      method: "POST",
      body: {
        scope_id: $("decks-custom-scope").value,
        member_card_ids: ids,
        run_s6: !!$("decks-custom-run-s6").checked
      }
    }).then(function (r) {
      if (r.ok && r.data && r.data.deck) {
        setMsg(msg, (r.data && r.data.custom_warning) || "Custom deck saved (informational only).", "ok");
        state.selectedCustomIds = {};
        renderCustomCards();
        refreshDecks();
        renderTelemetryPanel(r.data.deck, null, null);
      } else {
        setMsg(msg, (r.data && r.data.error) || "Custom deck request refused.", "err");
      }
    }).finally(function () { submit.disabled = false; });
  }

  function refreshBuckets() {
    return api("/api/decks/buckets").then(function (r) {
      if (r.ok && r.data && r.data.ok) {
        state.buckets = r.data;
        renderBucketsMeta();
      } else {
        setMsg($("decks-ranked-msg"), (r.data && r.data.error) || "Deck layer is unavailable.", "err");
      }
    });
  }

  function refreshDecks() {
    return api("/api/decks").then(function (r) {
      if (r.ok && r.data && Array.isArray(r.data.decks)) {
        state.decks = r.data.decks;
        renderDecksList();
      }
    });
  }

  function refreshCards() {
    return api("/api/cards").then(function (r) {
      if (r.ok && r.data && Array.isArray(r.data.cards)) {
        state.cards = r.data.cards;
        renderCustomCards();
      }
    });
  }

  function refreshAll() {
    if (!ensureShell()) return;
    refreshBuckets();
    refreshCards();
    refreshDecks();
  }

  function clearPrivateState() {
    state.buckets = null;
    state.cards = [];
    state.decks = [];
    state.selectedCustomIds = {};
    state.selectedDeckId = null;
    state.initialized = false;
    var root = $("tab-decks");
    if (root) clearEl(root);
  }

  document.addEventListener("sift:app-shown", function () {
    ensureShell();
  });
  document.addEventListener("sift:tab-decks", function () {
    refreshAll();
  });
  document.addEventListener("sift:auth-shown", function () {
    clearPrivateState();
  });
})();
