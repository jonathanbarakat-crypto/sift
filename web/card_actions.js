/* Authenticated card actions widget: PNG download, public share link,
   share-for-capacity submission, per-card notification channel, RSS tokens,
   and webhook registration/revocation.
   Safe DOM construction only (createElement + textContent; zero innerHTML). */
(function () {
  "use strict";

  var widgetState = {
    authenticated: false,
    cardId: null,
    shareStatus: null,
    notifySettings: null
  };

  function clearEl(el) {
    while (el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function renderEmptyState(container, title, cue) {
    var box = mk("div", { className: "empty-state empty-state-compact", role: "status" });
    box.appendChild(mk("p", { className: "empty-state-body" }, title));
    if (cue) {
      box.appendChild(mk("p", { className: "empty-state-cue" }, cue));
    }
    container.appendChild(box);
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

  function setMsg(el, text, cls) {
    if (!el) {
      return;
    }
    el.textContent = text || "";
    el.className = "form-msg" + (cls ? (" " + cls) : "");
  }

  function api(url, opts) {
    opts = opts || {};
    var headers = { Accept: "application/json" };
    var init = {
      method: opts.method || "GET",
      credentials: "same-origin",
      headers: headers
    };
    if (opts.body !== undefined) {
      headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    return fetch(url, init).then(function (resp) {
      return resp
        .json()
        .catch(function () {
          return {};
        })
        .then(function (data) {
          return { ok: resp.ok, status: resp.status, data: data };
        });
    });
  }

  function findPrefForCard(cardId) {
    var cards = (widgetState.notifySettings && widgetState.notifySettings.cards) || [];
    for (var i = 0; i < cards.length; i++) {
      if (cards[i].card_id === cardId) {
        return cards[i];
      }
    }
    return { card_id: cardId, channel: "email", quiet_start: null, quiet_end: null };
  }

  function loadAll(cardId) {
    return Promise.all([
      api("/api/share/status"),
      api("/api/notifications/settings")
    ]).then(function (results) {
      if (results[0].ok && results[0].data) {
        widgetState.shareStatus = results[0].data;
      }
      if (results[1].ok && results[1].data) {
        widgetState.notifySettings = results[1].data;
      }
      if (cardId && widgetState.cardId === cardId) {
        renderSlot();
      }
    });
  }

  function renderSlot() {
    var slot = document.getElementById("card-actions-slot");
    if (!slot) {
      return;
    }
    clearEl(slot);
    if (!widgetState.authenticated || !widgetState.cardId) {
      return;
    }

    var cardId = widgetState.cardId;
    var sharePath = "/cards/" + encodeURIComponent(cardId) + "/face";
    var shareFull = window.location.origin + sharePath;
    var pngHref = "/api/cards/" + encodeURIComponent(cardId) + "/face.png?scale=2";

    var wrap = mk("div", { className: "panel-box card-actions-panel" });
    wrap.appendChild(mk("p", { className: "eyebrow" }, "Share, export & signal delivery"));

    // --- Export & copy link ---
    var exportRow = mk("div", { style: "display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 14px" });
    exportRow.appendChild(
      mk(
        "a",
        {
          className: "btn btn-ghost btn-sm",
          href: pngHref,
          download: cardId + ".png"
        },
        "Download PNG (2x)"
      )
    );
    var copyBtn = mk("button", { type: "button", className: "btn btn-ghost btn-sm" }, "Copy Public Share Link");
    var exportMsg = mk("p", { className: "form-msg", role: "status", "aria-live": "polite" });
    copyBtn.addEventListener("click", function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(shareFull).then(
          function () {
            setMsg(exportMsg, "Copied public share link: " + shareFull, "ok");
          },
          function () {
            setMsg(exportMsg, "Public share link: " + shareFull, "ok");
          }
        );
      } else {
        setMsg(exportMsg, "Public share link: " + shareFull, "ok");
      }
    });
    exportRow.appendChild(copyBtn);
    exportRow.appendChild(mk("a", { className: "btn btn-ghost btn-sm", href: sharePath }, "Open Public Page"));
    wrap.appendChild(exportRow);
    wrap.appendChild(exportMsg);

    // --- Share-for-capacity ---
    var shareBox = mk("div", { className: "panel-divider" });
    var ss = widgetState.shareStatus || { share_slots: 0, max_share_slots: 5, attribution_tag: "#SIFT" };
    shareBox.appendChild(mk("h3", {}, "Share-for-capacity"));
    shareBox.appendChild(
      mk(
        "p",
        { className: "mono fine-print", style: "margin:2px 0 6px" },
        "Slots used: " + ss.share_slots + " / " + ss.max_share_slots + " · Tag: " + (ss.attribution_tag || "#SIFT")
      )
    );
    shareBox.appendChild(
      mk(
        "p",
        { className: "fine-print serif", style: "margin:0 0 8px" },
        "Post your anonymized public link with #SIFT on a public page, then submit the post address below to request +1 permanent vault slot."
      )
    );
    var shareForm = mk("form", { className: "field-row" });
    var postInput = mk("input", {
      className: "input mono",
      type: "url",
      placeholder: "https://example.org/post-with-sift-link",
      required: "required",
      "aria-label": "Public post address"
    });
    var shareSubmit = mk("button", { type: "submit", className: "btn btn-brass btn-sm" }, "Submit share");
    var shareMsg = mk("p", { className: "form-msg", role: "status", "aria-live": "polite" });
    shareForm.appendChild(postInput);
    shareForm.appendChild(shareSubmit);
    shareForm.addEventListener("submit", function (ev) {
      ev.preventDefault();
      setMsg(shareMsg, "Checking share submission…", "");
      api("/api/cards/" + encodeURIComponent(cardId) + "/share", {
        method: "POST",
        body: { post_url: postInput.value.trim() }
      }).then(function (r) {
        if (!r.ok) {
          setMsg(shareMsg, (r.data && r.data.error) || "Share request refused.", "err");
          return;
        }
        if (r.data && r.data.granted) {
          setMsg(shareMsg, "Slot granted. Total share slots: " + r.data.slots + " / 5.", "ok");
        } else {
          setMsg(
            shareMsg,
            "Not granted (" + ((r.data && r.data.reason) || "unverifiable") + "). Slots: " + (r.data ? r.data.slots : 0) + " / 5.",
            "err"
          );
        }
        loadAll(cardId);
      });
    });
    shareBox.appendChild(shareForm);
    shareBox.appendChild(shareMsg);
    wrap.appendChild(shareBox);

    // --- Per-card notification channel ---
    var pref = findPrefForCard(cardId);
    var chanBox = mk("div", { className: "panel-divider" });
    chanBox.appendChild(mk("h3", {}, "Signal notification channel"));
    var chanForm = mk("form", { className: "config-grid" });

    var chanField = mk("div");
    chanField.appendChild(mk("label", { className: "field-label", for: "notify-channel-select" }, "Channel"));
    var chanSelect = mk("select", { id: "notify-channel-select", className: "input mono" });
    ["email", "rss", "api"].forEach(function (ch) {
      var opt = mk("option", { value: ch }, ch);
      if (pref.channel === ch) {
        opt.selected = true;
      }
      chanSelect.appendChild(opt);
    });
    chanField.appendChild(chanSelect);
    chanForm.appendChild(chanField);

    var qsField = mk("div");
    qsField.appendChild(mk("label", { className: "field-label", for: "notify-quiet-start" }, "Quiet start (UTC sec)"));
    var qsInput = mk("input", {
      id: "notify-quiet-start",
      className: "input mono",
      type: "number",
      min: "0",
      max: "86399",
      placeholder: "e.g. 79200",
      value: pref.quiet_start !== null && pref.quiet_start !== undefined ? String(pref.quiet_start) : ""
    });
    qsField.appendChild(qsInput);
    chanForm.appendChild(qsField);

    var qeField = mk("div");
    qeField.appendChild(mk("label", { className: "field-label", for: "notify-quiet-end" }, "Quiet end (UTC sec)"));
    var qeInput = mk("input", {
      id: "notify-quiet-end",
      className: "input mono",
      type: "number",
      min: "0",
      max: "86399",
      placeholder: "e.g. 25200",
      value: pref.quiet_end !== null && pref.quiet_end !== undefined ? String(pref.quiet_end) : ""
    });
    qeField.appendChild(qeInput);
    chanForm.appendChild(qeField);

    var chanBtnWrap = mk("div", { className: "cluster-end" });
    chanBtnWrap.appendChild(mk("button", { type: "submit", className: "btn btn-primary btn-sm" }, "Save channel"));
    chanForm.appendChild(chanBtnWrap);

    var chanMsg = mk("p", { className: "form-msg", role: "status", "aria-live": "polite" });
    chanForm.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var qsVal = qsInput.value.trim() === "" ? null : parseInt(qsInput.value.trim(), 10);
      var qeVal = qeInput.value.trim() === "" ? null : parseInt(qeInput.value.trim(), 10);
      api("/api/notifications/cards/" + encodeURIComponent(cardId) + "/channel", {
        method: "PUT",
        body: { channel: chanSelect.value, quiet_start: qsVal, quiet_end: qeVal }
      }).then(function (r) {
        if (!r.ok) {
          setMsg(chanMsg, (r.data && r.data.error) || "Could not update channel.", "err");
          return;
        }
        setMsg(chanMsg, "Saved channel: " + r.data.pref.channel + ".", "ok");
        loadAll(cardId);
      });
    });
    chanBox.appendChild(chanForm);
    chanBox.appendChild(chanMsg);
    wrap.appendChild(chanBox);

    // --- RSS tokens ---
    var rssBox = mk("div", { className: "panel-divider" });
    var rssHead = mk("div", { className: "cluster-between" });
    rssHead.appendChild(mk("h3", { className: "m-0" }, "RSS feeds"));
    var issueBtn = mk("button", { type: "button", className: "btn btn-ghost btn-sm" }, "Issue RSS token");
    var rssMsg = mk("p", { className: "form-msg", role: "status", "aria-live": "polite" });
    issueBtn.addEventListener("click", function () {
      api("/api/notifications/rss-tokens", { method: "POST" }).then(function (r) {
        if (!r.ok) {
          setMsg(rssMsg, (r.data && r.data.error) || "Could not issue RSS token.", "err");
          return;
        }
        setMsg(rssMsg, "Issued RSS feed: " + r.data.feed_url, "ok");
        loadAll(cardId);
      });
    });
    rssHead.appendChild(issueBtn);
    rssBox.appendChild(rssHead);
    var rssList = mk("div", { className: "rows mt-sm" });
    var tokens = (widgetState.notifySettings && widgetState.notifySettings.rss_tokens) || [];
    if (!tokens.length) {
      renderEmptyState(rssList, "No RSS tokens issued yet.", "Select Issue RSS token to generate a private feed link.");
    } else {
      tokens.forEach(function (t) {
        var row = mk("div", { className: "row" });
        var info = mk("span", { className: "mono text-xs break-all" }, t.feed_url + (t.revoked ? " (revoked)" : ""));
        row.appendChild(info);
        if (!t.revoked) {
          var revBtn = mk("button", { type: "button", className: "btn btn-danger btn-sm" }, "Revoke");
          revBtn.addEventListener("click", function () {
            api("/api/notifications/rss-tokens/" + encodeURIComponent(t.rss_token), { method: "DELETE" }).then(function (r) {
              if (!r.ok) {
                setMsg(rssMsg, (r.data && r.data.error) || "Could not revoke token.", "err");
                return;
              }
              setMsg(rssMsg, "RSS token revoked.", "ok");
              loadAll(cardId);
            });
          });
          row.appendChild(revBtn);
        }
        rssList.appendChild(row);
      });
    }
    rssBox.appendChild(rssList);
    rssBox.appendChild(rssMsg);
    wrap.appendChild(rssBox);

    // --- Webhooks ---
    var whBox = mk("div", { className: "panel-divider" });
    whBox.appendChild(mk("h3", {}, "Signed webhooks"));
    var whForm = mk("form", { className: "field-row" });
    var whUrlInput = mk("input", {
      className: "input mono",
      type: "url",
      placeholder: "https://hooks.example.org/sift",
      required: "required",
      "aria-label": "Webhook address"
    });
    var whSecretInput = mk("input", {
      className: "input mono",
      type: "password",
      placeholder: "Optional signing key",
      "aria-label": "Optional webhook signing key"
    });
    var whBtn = mk("button", { type: "submit", className: "btn btn-ghost btn-sm" }, "Register webhook");
    var whMsg = mk("p", { className: "form-msg", role: "status", "aria-live": "polite" });
    whForm.appendChild(whUrlInput);
    whForm.appendChild(whSecretInput);
    whForm.appendChild(whBtn);
    whForm.addEventListener("submit", function (ev) {
      ev.preventDefault();
      var body = { url: whUrlInput.value.trim() };
      if (whSecretInput.value) {
        body.secret = whSecretInput.value;
      }
      api("/api/notifications/webhooks", { method: "POST", body: body }).then(function (r) {
        if (!r.ok) {
          setMsg(whMsg, (r.data && r.data.error) || "Webhook refused.", "err");
          return;
        }
        whUrlInput.value = "";
        whSecretInput.value = "";
        setMsg(whMsg, "Registered webhook #" + r.data.webhook.hook_id + ".", "ok");
        loadAll(cardId);
      });
    });
    whBox.appendChild(whForm);
    var whList = mk("div", { className: "rows mt-sm" });
    var hooks = (widgetState.notifySettings && widgetState.notifySettings.webhooks) || [];
    if (!hooks.length) {
      renderEmptyState(whList, "No active webhooks registered.", "Enter an HTTPS endpoint above to receive signed signal deliveries.");
    } else {
      hooks.forEach(function (w) {
        var row = mk("div", { className: "row" });
        row.appendChild(mk("span", { className: "mono text-xs break-all" }, "#" + w.hook_id + " · " + w.webhook_url));
        var delBtn = mk("button", { type: "button", className: "btn btn-danger btn-sm" }, "Revoke");
        delBtn.addEventListener("click", function () {
          api("/api/notifications/webhooks/" + encodeURIComponent(String(w.hook_id)), { method: "DELETE" }).then(function (r) {
            if (!r.ok) {
              setMsg(whMsg, (r.data && r.data.error) || "Could not revoke webhook.", "err");
              return;
            }
            setMsg(whMsg, "Webhook revoked.", "ok");
            loadAll(cardId);
          });
        });
        row.appendChild(delBtn);
        whList.appendChild(row);
      });
    }
    whBox.appendChild(whList);
    whBox.appendChild(whMsg);
    wrap.appendChild(whBox);

    slot.appendChild(wrap);
  }

  window.addEventListener("sift:app-shown", function () {
    widgetState.authenticated = true;
    loadAll(widgetState.cardId);
  });

  window.addEventListener("sift:auth-shown", function () {
    widgetState.authenticated = false;
    widgetState.cardId = null;
    widgetState.shareStatus = null;
    widgetState.notifySettings = null;
    var slot = document.getElementById("card-actions-slot");
    if (slot) {
      clearEl(slot);
    }
  });

  window.addEventListener("sift:card-selected", function (ev) {
    var detail = (ev && ev.detail) || {};
    widgetState.authenticated = true;
    widgetState.cardId = detail.cardId || null;
    renderSlot();
    if (widgetState.cardId) {
      loadAll(widgetState.cardId);
    }
  });
})();
