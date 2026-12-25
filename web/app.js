/* SIFT waitlist form — progressive enhancement.
   Submits to POST /api/waitlist (see web/api/waitlist.py for the local stub).
   With JS disabled the form still POSTs (plain HTML form), so the page works
   on any static host plus the tiny endpoint, or any host that maps /api/waitlist. */
(function () {
  "use strict";

  var form = document.getElementById("waitlist-form");
  var msg = document.getElementById("form-msg");
  var input = document.getElementById("email");
  var tos = document.getElementById("tos-accepted");
  var button = form.querySelector("button[type=submit]");

  var EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

  function setMsg(text, kind) {
    msg.textContent = text;
    msg.className = "form-msg" + (kind ? " " + kind : "");
  }

  // Onboarding copy (first-run): fetched from GET /api/onboarding when the
  // endpoint is up; the static HTML already carries the same statement, so
  // the page is correct with JS disabled or on a pure static host.
  fetch("/api/onboarding", { headers: { "Accept": "application/json" } })
    .then(function (res) { return res.ok ? res.json() : null; })
    .then(function (body) {
      if (body && body.ok && body.onboarding) {
        var el = document.getElementById("onboarding-statement");
        if (el && body.onboarding.statement) { el.textContent = body.onboarding.statement; }
      }
    })
    .catch(function () { /* static copy already in the HTML — nothing to do */ });

  // Public registry kill-counter strip (progressive enhancement):
  // stays hidden on pure static hosts, 404s, or malformed payloads.
  var killStrip = document.getElementById("registry-kill-strip");
  if (killStrip) {
    fetch("/api/registry/stats", { headers: { "Accept": "application/json" } })
      .then(function (res) { return res.ok ? res.json() : null; })
      .then(function (body) {
        if (!body) return;
        var stats = (body.stats && typeof body.stats === "object") ? body.stats : body;
        var total = Number(stats.total_trials);
        var killed = Number(stats.total_killed);
        var survivors = Number(stats.total_survivors);
        var rateRaw = stats.overall_kill_rate;
        var hasCounts = Number.isFinite(total) && total >= 0 &&
                        Number.isFinite(killed) && killed >= 0 &&
                        Number.isFinite(survivors) && survivors >= 0;
        if (!hasCounts) return;
        var rateText = "0.0%";
        if (typeof rateRaw === "number" && Number.isFinite(rateRaw) && rateRaw >= 0) {
          var pct = rateRaw <= 1 ? rateRaw * 100 : rateRaw;
          rateText = pct.toFixed(1) + "%";
        } else if (total > 0) {
          rateText = ((killed / total) * 100).toFixed(1) + "%";
        }
        var elTotal = document.getElementById("ks-total-trials");
        var elKilled = document.getElementById("ks-total-killed");
        var elSurvivors = document.getElementById("ks-total-survivors");
        var elRate = document.getElementById("ks-kill-rate");
        if (elTotal) elTotal.textContent = Math.trunc(total).toLocaleString();
        if (elKilled) elKilled.textContent = Math.trunc(killed).toLocaleString();
        if (elSurvivors) elSurvivors.textContent = Math.trunc(survivors).toLocaleString();
        if (elRate) elRate.textContent = rateText;
        killStrip.classList.remove("hidden");
      })
      .catch(function () { /* keep strip hidden on static host or endpoint error */ });
  }

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var email = input.value.trim();

    if (!EMAIL_RE.test(email)) {
      setMsg("Please enter a valid email address.", "err");
      input.focus();
      return;
    }
    // Day-one ToS acceptance is mandatory (fail closed server-side too).
    if (!tos || !tos.checked) {
      setMsg("Please accept the terms to join the waitlist.", "err");
      if (tos) { tos.focus(); }
      return;
    }

    button.disabled = true;
    setMsg("Sending…", "");

    fetch(form.action, {
      method: "POST",
      headers: { "Content-Type": "application/json", "Accept": "application/json" },
      body: JSON.stringify({ email: email, tos_accepted: tos ? tos.checked : false })
    })
      .then(function (res) {
        return res.json().then(function (body) {
          return { ok: res.ok, body: body };
        });
      })
      .then(function (r) {
        if (r.ok && r.body && r.body.ok) {
          setMsg("You're on the list — invite waves go out as beta capacity opens.", "ok");
          form.reset();
        } else {
          setMsg((r.body && r.body.error) || "Something went wrong. Please try again.", "err");
        }
      })
      .catch(function () {
        // Endpoint stub may not be running on a pure static host — fall back to a
        // plain form POST so the email still reaches the server-side store.
        var fd = new FormData();
        fd.append("email", email);
        if (tos) { fd.append("tos_accepted", tos.checked ? "yes" : ""); }
        fetch(form.action, { method: "POST", body: fd })
          .then(function (res) {
            if (res.ok) {
              setMsg("You're on the list — invite waves go out as beta capacity opens.", "ok");
              form.reset();
            } else {
              setMsg("Could not reach the waitlist endpoint. Email-only sign-ups need the endpoint running — see README.", "err");
            }
          })
          .catch(function () {
            setMsg("Could not reach the waitlist endpoint. Email-only sign-ups need the endpoint running — see README.", "err");
          });
      })
      .finally(function () {
        button.disabled = false;
      });
  });
})();
