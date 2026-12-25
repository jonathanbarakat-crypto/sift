/* Public read-only discovery page for anonymized SIFT card faces.
   Safe DOM construction only (createElement + textContent; zero innerHTML). */
(function () {
  "use strict";

  var ALL_STAGES = ["s0", "s1", "s2", "s3", "s4", "s5"];

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function mk(tag, attrs, text) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (attrs[k] === undefined || attrs[k] === null) {
          return;
        }
        if (k === "className") {
          el.className = attrs[k];
        } else {
          el.setAttribute(k, String(attrs[k]));
        }
      });
    }
    if (text !== undefined && text !== null) {
      el.textContent = String(text);
    }
    return el;
  }

  function parseCardId(pathname) {
    var mFace = pathname.match(/^\/cards\/([^/]+)\/face\/?$/);
    if (mFace) {
      return decodeURIComponent(mFace[1]);
    }
    var mShort = pathname.match(/^\/c\/([^/]+)\/?$/);
    if (mShort) {
      return decodeURIComponent(mShort[1]);
    }
    return null;
  }

  function renderError(root, msg) {
    clearEl(root);
    var box = mk("div", { className: "panel-box" });
    box.appendChild(mk("p", { className: "eyebrow" }, "Public Card Face"));
    box.appendChild(mk("h2", { style: "margin-top:6px" }, "Card unavailable"));
    box.appendChild(mk("p", { className: "form-msg err" }, msg));
    var actions = mk("div", { style: "margin-top:16px" });
    actions.appendChild(mk("a", { className: "btn btn-ghost btn-sm", href: "/" }, "Back to SIFT"));
    box.appendChild(actions);
    root.appendChild(box);
  }

  function renderCard(root, payload) {
    clearEl(root);
    var f = payload.face || {};
    var tier = String(f.tier || "bronze").toLowerCase();
    var pngUrl = payload.png_url || ("/api/public/cards/" + encodeURIComponent(f.card_id || "") + "/face.png");

    var card = mk("div", { className: "tcard t-" + tier });

    var band = mk("div", { className: "band" });
    var bandTitle = tier + " card";
    if (f.ghost_no) {
      bandTitle += " · ghost #" + f.ghost_no;
    }
    band.appendChild(mk("span", {}, bandTitle));
    var bandRight = mk("div", { style: "display:flex;gap:8px;align-items:center;flex-wrap:wrap" });
    if (f.horizon_badge) {
      bandRight.appendChild(mk("span", { className: "pill inf" }, f.horizon_badge + " horizon"));
    }
    if (f.survivor_class) {
      bandRight.appendChild(mk("span", { className: "mono", style: "font-size:0.75rem" }, f.survivor_class));
    }
    band.appendChild(bandRight);
    card.appendChild(band);

    var body = mk("div", { className: "body" });
    body.appendChild(
      mk(
        "div",
        { className: "mono fine-print", style: "margin:0 0 6px" },
        (f.card_id || "") + " · " + (f.family || "") + " · " + (f.scope_id || "")
      )
    );
    if (f.history_status_label) {
      body.appendChild(
        mk("div", { className: "mono fine-print", style: "margin:0 0 12px" }, "Depth: " + f.history_status_label)
      );
    }

    var img = mk("img", {
      className: "card-png",
      src: pngUrl,
      alt: "Anonymized SIFT card face",
      style: "max-width:480px;margin:12px auto 16px"
    });
    body.appendChild(img);

    // Stage survival pips (S0..S5)
    var passedMap = {};
    var passedList = (f.gauntlet_stats && f.gauntlet_stats.stages_passed) || [];
    passedList.forEach(function (st) {
      passedMap[String(st).toLowerCase()] = true;
    });
    body.appendChild(mk("div", { className: "field-label" }, "Gauntlet survival stages"));
    var stagesWrap = mk("div", { className: "stages" });
    ALL_STAGES.forEach(function (st) {
      var ok = Boolean(passedMap[st]);
      stagesWrap.appendChild(
        mk(
          "span",
          { className: "stage " + (ok ? "pass" : "pending") },
          st.toUpperCase() + (ok ? " pass" : " —")
        )
      );
    });
    body.appendChild(stagesWrap);

    if (f.explainer) {
      body.appendChild(mk("p", { className: "explainer", style: "margin-top:14px" }, f.explainer));
    }

    if (f.gauge && f.gauge.band) {
      body.appendChild(mk("div", { className: "field-label" }, "Magnitude: " + (f.gauge.label || f.gauge.band)));
      var g = mk("div", { className: "gauge" });
      ["compressed", "normal", "stretched"].forEach(function (b) {
        var cls = "gband" + (f.gauge.band === b ? (" on-" + b) : "");
        g.appendChild(mk("span", { className: cls }, b));
      });
      body.appendChild(g);
    }

    if (f.health && f.health.phrase) {
      body.appendChild(
        mk("p", { style: "margin:14px 0 6px;color:var(--ink)" }, "Health: " + f.health.phrase)
      );
    }

    if (f.disclaimer) {
      body.appendChild(mk("p", { className: "fine-print", style: "margin-top:16px" }, f.disclaimer));
    }

    var links = mk("div", { style: "display:flex;gap:10px;flex-wrap:wrap;margin-top:18px" });
    links.appendChild(mk("a", { className: "btn btn-primary btn-sm", href: pngUrl }, "Open PNG image"));
    links.appendChild(mk("a", { className: "btn btn-ghost btn-sm", href: "/" }, "Back to SIFT"));
    body.appendChild(links);

    card.appendChild(body);
    root.appendChild(card);
  }

  function init() {
    var root = document.getElementById("public-card-root");
    if (!root) {
      return;
    }
    var cardId = parseCardId(window.location.pathname || "");
    if (!cardId) {
      renderError(root, "No card identifier found in this address.");
      return;
    }
    fetch("/api/public/cards/" + encodeURIComponent(cardId) + "/face", {
      method: "GET",
      credentials: "omit",
      headers: { Accept: "application/json" }
    })
      .then(function (resp) {
        return resp
          .json()
          .catch(function () {
            return {};
          })
          .then(function (data) {
            if (!resp.ok || !data || !data.ok) {
              renderError(root, (data && data.error) || "Could not load this public card face.");
              return;
            }
            renderCard(root, data);
          });
      })
      .catch(function () {
        renderError(root, "Network error while loading this public card face.");
      });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
