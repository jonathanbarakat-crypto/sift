/* SIFT Standalone Browser DSR / MinTRL / PBO Calculator (dual-mode).
   Works in-browser with zero network calls AND exports pure math functions
   via CommonJS module.exports for automated Node parity verification against
   sift/gauntlet/stats.py and sift/gauntlet/config.py. */
(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.SiftCalc = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var EULER_GAMMA = 0.5772156649015329;
  var BARS_PER_YEAR = 252;
  var HORIZON_ANCHOR_YEARS = 25.0;
  var HORIZON_PRIOR_SIGMA = 0.50;
  var HORIZON_PRIOR_YEARS = 1.0 / (HORIZON_PRIOR_SIGMA * HORIZON_PRIOR_SIGMA); // 4.0

  var HORIZON_YEARS = {
    horizon_5y_top1k: 5,
    horizon_10y_top1k: 10,
    horizon_15y_top1k: 15,
    horizon_25y_top1k: 25,
    synthetic_horizon_5y: 5,
    synthetic_horizon_10y: 10,
    synthetic_horizon_15y: 15,
    synthetic_horizon_25y: 25
  };

  var HORIZON_CSCV_S = {
    5: 10,
    10: 12,
    15: 16,
    25: 16
  };

  // High-precision erf(x) and erfc(x) (error < 1e-14 across the full real line):
  // - |x| < 3.5: non-negative Maclaurin series for erf (zero cancellation)
  // - |x| >= 3.5: Laplace continued fraction via modified Lentz for erfc
  var INV_SQRT_PI = 1.0 / Math.sqrt(Math.PI);

  function erfcCF(z) {
    // Valid for z >= 1.5; all terms positive.
    var b = z;
    var f = b;
    var c = 1e300;
    var d = 1.0 / b;
    f = d;
    for (var i = 1; i <= 120; i += 1) {
      var a = i * 0.5;
      d = b + a * d;
      if (Math.abs(d) < 1e-300) d = 1e-300;
      c = b + a / c;
      if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1.0 / d;
      var delta = c * d;
      f *= delta;
      if (Math.abs(delta - 1.0) < 1e-15) break;
    }
    return Math.exp(-z * z) * INV_SQRT_PI * f;
  }

  function erf(x) {
    if (!Number.isFinite(x)) {
      if (x > 0) return 1.0;
      if (x < 0) return -1.0;
      return NaN;
    }
    var sign = x < 0 ? -1.0 : 1.0;
    var ax = Math.abs(x);
    if (ax === 0) return 0.0;
    if (ax >= 3.5) {
      return sign * (1.0 - erfcCF(ax));
    }
    var x2 = ax * ax;
    var term = ax;
    var sum = term;
    for (var n = 1; n <= 120; n += 1) {
      term *= (2.0 * x2) / (2.0 * n + 1.0);
      sum += term;
      if (term <= sum * 1e-16) break;
    }
    return sign * (2.0 * INV_SQRT_PI) * Math.exp(-x2) * sum;
  }

  function normPdf(x) {
    return Math.exp(-0.5 * x * x) / Math.sqrt(2.0 * Math.PI);
  }

  function normCdf(x) {
    if (!Number.isFinite(x)) {
      if (x > 0) return 1.0;
      if (x < 0) return 0.0;
      return NaN;
    }
    var z = x / Math.SQRT2;
    if (z <= -3.5) {
      return 0.5 * erfcCF(-z);
    }
    if (z >= 3.5) {
      return 1.0 - 0.5 * erfcCF(z);
    }
    return 0.5 * (1.0 + erf(z));
  }

  function normPpf(p) {
    if (!(p > 0.0 && p < 1.0)) {
      throw new RangeError("p must be in (0, 1)");
    }
    // Acklam rational approximation coefficients matching sift/gauntlet/stats.py
    var a = [
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00
    ];
    var b = [
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01
    ];
    var c = [
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00
    ];
    var d = [
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00
    ];
    var plow = 0.02425;
    var phigh = 1.0 - plow;
    var q, r, x;
    if (p < plow) {
      q = Math.sqrt(-2.0 * Math.log(p));
      x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
          ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p > phigh) {
      q = Math.sqrt(-2.0 * Math.log(1.0 - p));
      x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else {
      q = p - 0.5;
      r = q * q;
      x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
          (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    // Two Newton-Raphson refinement steps for < 1e-13 accuracy
    for (var k = 0; k < 2; k += 1) {
      var pdf = normPdf(x);
      if (!(pdf > 0.0) || !Number.isFinite(pdf)) break;
      var z = x / Math.SQRT2;
      var err = z >= 3.5
        ? ((1.0 - p) - 0.5 * erfcCF(z))
        : (normCdf(x) - p);
      x -= err / pdf;
    }
    return x;
  }

  function impliedIndependentN(mTrials, avgCorr) {
    var m = Math.trunc(Number(mTrials));
    if (!Number.isFinite(m) || m < 1) {
      throw new RangeError("M must be >= 1");
    }
    var rhoRaw = Number(avgCorr);
    if (!Number.isFinite(rhoRaw)) {
      throw new RangeError("avgCorr must be finite");
    }
    var rho = Math.min(Math.max(rhoRaw, 0.0), 1.0 - 1e-12);
    return rho + (1.0 - rho) * m;
  }

  function expectedMaxSharpe(nTrials, varSharpe) {
    var n = Number(nTrials);
    var v = Number(varSharpe);
    if (!Number.isFinite(n) || n < 1) {
      throw new RangeError("N must be >= 1");
    }
    if (!Number.isFinite(v) || v < 0) {
      throw new RangeError("varSharpe must be >= 0");
    }
    var g = EULER_GAMMA;
    var nEff = Math.max(n, 2.0);
    return Math.sqrt(v) * (
      (1.0 - g) * normPpf(1.0 - 1.0 / nEff) +
      g * normPpf(1.0 - 1.0 / (nEff * Math.E))
    );
  }

  function assertSrUnitsConsistent(srStar, srHat, barsPerYear, maxPerBarSrStar) {
    var bpy = barsPerYear === undefined ? BARS_PER_YEAR : barsPerYear;
    var cap = maxPerBarSrStar === undefined ? 1.0 : maxPerBarSrStar;
    if (!Number.isFinite(srStar) || !Number.isFinite(srHat)) {
      throw new Error("Non-finite benchmark or Sharpe estimate.");
    }
    if (srStar < 0) {
      throw new Error("Negative benchmark sr_star.");
    }
    if (srStar > cap) {
      throw new Error(
        "Unit mismatch: per-bar sr_star (" + srStar.toFixed(4) +
        ") exceeds bound " + cap.toFixed(2) +
        " (~" + (srStar / Math.sqrt(bpy)).toFixed(4) + " if divided by sqrt(" + bpy +
        ")). Check that V matches the selected Sharpe unit."
      );
    }
  }

  function psr(srHat, srStar, T, skew, kurt, tEff) {
    var sk = skew === undefined || skew === null ? 0.0 : Number(skew);
    var ku = kurt === undefined || kurt === null ? 3.0 : Number(kurt);
    var tNum = Number(T);
    if (!Number.isFinite(tNum) || tNum < 2) {
      throw new RangeError("T must be >= 2");
    }
    var nEff = (tEff === null || tEff === undefined || tEff === "") ? tNum : Number(tEff);
    if (!Number.isFinite(nEff) || nEff < 2) {
      throw new RangeError("t_eff must be >= 2");
    }
    var inner = 1.0 - sk * srHat + (ku - 1.0) * srHat * srHat / 4.0;
    if (!(inner > 0.0)) {
      return srHat < srStar ? 0.0 : 1.0;
    }
    var denom = Math.sqrt(inner);
    return normCdf((srHat - srStar) * Math.sqrt(nEff - 1.0) / denom);
  }

  function dsr(srHat, T, nStratum, vStratum, skew, kurt, varFloor, tEff, nEff) {
    var sk = skew === undefined || skew === null ? 0.0 : Number(skew);
    var ku = kurt === undefined || kurt === null ? 3.0 : Number(kurt);
    var sr = Number(srHat);
    var tNum = Number(T);
    var nRaw = Number(nStratum);
    var v = Number(vStratum);
    if (!Number.isFinite(tNum) || tNum < 2) {
      throw new RangeError("T must be >= 2");
    }
    var floor = (varFloor === null || varFloor === undefined)
      ? (1.0 + (sr * sr) / 2.0) / tNum
      : Number(varFloor);
    if (v < floor) {
      v = floor;
    }
    var nUsed = (nEff !== null && nEff !== undefined)
      ? Math.max(Number(nEff), 1.0)
      : nRaw;
    var srStar = expectedMaxSharpe(nUsed, v);
    assertSrUnitsConsistent(srStar, sr);
    var tEffNorm = (tEff === undefined || tEff === "") ? null : tEff;
    var d = psr(sr, srStar, tNum, sk, ku, tEffNorm);
    return {
      dsr: d,
      sr_star: srStar,
      sr_hat: sr,
      T: tNum,
      n_stratum: nRaw,
      n_eff: nUsed,
      v_stratum: v,
      skew: sk,
      kurt: ku,
      t_eff: tEffNorm
    };
  }

  function minTrl(sr, skew, kurt, alpha) {
    var srNum = Number(sr);
    var sk = skew === undefined || skew === null ? 0.0 : Number(skew);
    var ku = kurt === undefined || kurt === null ? 3.0 : Number(kurt);
    var a = alpha === undefined || alpha === null ? 0.05 : Number(alpha);
    if (srNum <= 0.0) {
      return Infinity;
    }
    var z = normPpf(1.0 - a);
    var q = z / srNum;
    return 1.0 + (1.0 - sk * srNum + (ku - 1.0) * srNum * srNum / 4.0) * q * q;
  }

  function resolveHorizonYears(scopeOrYears) {
    if (typeof scopeOrYears === "number" && Number.isFinite(scopeOrYears) && scopeOrYears > 0) {
      return scopeOrYears;
    }
    if (typeof scopeOrYears === "string") {
      if (Object.prototype.hasOwnProperty.call(HORIZON_YEARS, scopeOrYears)) {
        return HORIZON_YEARS[scopeOrYears];
      }
      var m = /^(?:horizon_)?(\d+)y(?:_top1k)?$/i.exec(scopeOrYears.trim());
      if (m) {
        var parsed = Number(m[1]);
        if (parsed === 5 || parsed === 10 || parsed === 15 || parsed === 25) {
          return parsed;
        }
      }
    }
    return null;
  }

  function horizonTHurdle(baseT, scopeOrYears) {
    var b = Number(baseT);
    var y = resolveHorizonYears(scopeOrYears);
    if (y === null) {
      return b;
    }
    var num = 1.0 + HORIZON_PRIOR_YEARS / y;
    var den = 1.0 + HORIZON_PRIOR_YEARS / HORIZON_ANCHOR_YEARS;
    return b * Math.sqrt(num / den);
  }

  // Seedable PRNG (Mulberry32) used only if C(S, S/2) > maxCombos.
  function mulberry32(seed) {
    var a = (Number(seed) || 0) >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function nChooseK(n, k) {
    if (k < 0 || k > n) return 0;
    var kk = Math.min(k, n - k);
    var num = 1;
    var den = 1;
    for (var i = 1; i <= kk; i += 1) {
      num *= (n - kk + i);
      den *= i;
    }
    return Math.round(num / den);
  }

  function validateMatrix(matrix) {
    if (!Array.isArray(matrix) || matrix.length === 0 || !Array.isArray(matrix[0])) {
      return null;
    }
    var T = matrix.length;
    var N = matrix[0].length;
    for (var r = 0; r < T; r += 1) {
      if (!Array.isArray(matrix[r]) || matrix[r].length !== N) {
        return null;
      }
    }
    return { T: T, N: N };
  }

  function cscvPboDetails(matrix, S, seed, maxCombos) {
    var sCount = S === undefined || S === null ? 16 : Math.trunc(Number(S));
    var cap = maxCombos === undefined || maxCombos === null ? 20000 : Math.trunc(Number(maxCombos));
    var dims = validateMatrix(matrix);
    if (!dims) return null;
    var T = dims.T;
    var N = dims.N;
    if (sCount < 2 || sCount % 2 !== 0 || T < sCount || N < 2) {
      return null;
    }
    var b = Math.floor(T / sCount);
    var usedT = b * sCount;
    for (var r = 0; r < usedT; r += 1) {
      for (var c = 0; c < N; c += 1) {
        if (typeof matrix[r][c] !== "number" || !Number.isFinite(matrix[r][c])) {
          return null;
        }
      }
    }

    // Per-block sums and sum-of-squares matching sift/gauntlet/stats.py::cscv_pbo
    var s1 = new Array(sCount);
    var s2 = new Array(sCount);
    for (var bi = 0; bi < sCount; bi += 1) {
      var rowSum = new Array(N);
      var rowSq = new Array(N);
      for (var j = 0; j < N; j += 1) {
        var acc1 = 0.0;
        var acc2 = 0.0;
        var start = bi * b;
        var end = start + b;
        for (var t = start; t < end; t += 1) {
          var v = matrix[t][j];
          acc1 += v;
          acc2 += v * v;
        }
        rowSum[j] = acc1;
        rowSq[j] = acc2;
      }
      s1[bi] = rowSum;
      s2[bi] = rowSq;
    }

    var K = Math.floor(sCount / 2);
    var M = K * b;

    function subsetSharpe(indices) {
      var out = new Array(N);
      for (var j = 0; j < N; j += 1) {
        var sum1 = 0.0;
        for (var p = 0; p < K; p += 1) {
          sum1 += s1[indices[p]][j];
        }
        var mean = sum1 / M;
        if (M < 2) {
          out[j] = mean;
          continue;
        }
        var sum2 = 0.0;
        for (var q = 0; q < K; q += 1) {
          sum2 += s2[indices[q]][j];
        }
        var variance = Math.max((sum2 - (sum1 * sum1) / M) / (M - 1.0), 0.0);
        var std = Math.sqrt(variance);
        out[j] = std > 1e-12 ? (mean / std) : mean;
      }
      return out;
    }

    var colTotals = new Array(N).fill(0.0);
    for (var biSum = 0; biSum < sCount; biSum += 1) {
      for (var cj = 0; cj < N; cj += 1) {
        colTotals[cj] += s1[biSum][cj];
      }
    }
    var maxColMean = -Infinity;
    for (var cm = 0; cm < N; cm += 1) {
      var cMean = colTotals[cm] / usedT;
      if (cMean > maxColMean) maxColMean = cMean;
    }
    var hasPositiveCol = maxColMean > 0.0;

    var logits = [];
    var overfitCount = 0.0;
    var inTrain = new Uint8Array(sCount);
    var testIdx = new Array(K);

    function evalSplit(trainIdx) {
      inTrain.fill(0);
      for (var p = 0; p < K; p += 1) {
        inTrain[trainIdx[p]] = 1;
      }
      var ti = 0;
      for (var idx = 0; idx < sCount; idx += 1) {
        if (!inTrain[idx]) {
          testIdx[ti] = idx;
          ti += 1;
        }
      }
      var isSr = subsetSharpe(trainIdx);
      var winner = 0;
      var best = isSr[0];
      for (var j = 1; j < N; j += 1) {
        if (isSr[j] > best) {
          best = isSr[j];
          winner = j;
        }
      }
      var oosSr = subsetSharpe(testIdx);
      var oosW = oosSr[winner];
      var nBetter = 0;
      var nTied = 0;
      for (var m = 0; m < N; m += 1) {
        if (oosSr[m] > oosW) nBetter += 1;
        else if (oosSr[m] === oosW) nTied += 1;
      }
      var rank = nBetter + 0.5 * (nTied - 1);
      var lam = Math.log((rank + 0.5) / (N - rank - 0.5));
      logits.push(lam);
      var twoRankPlus1 = 2 * nBetter + nTied;
      if (twoRankPlus1 > N) {
        overfitCount += 1.0;
      } else if (twoRankPlus1 === N) {
        overfitCount += nTied === 1 ? 0.5 : 1.0;
      }
    }

    var totalCombos = nChooseK(sCount, K);
    var exact = totalCombos <= cap;

    if (exact) {
      var cur = new Array(K);
      var recurse = function (start, depth) {
        if (depth === K) {
          evalSplit(cur);
          return;
        }
        var limit = sCount - (K - depth);
        for (var i = start; i <= limit; i += 1) {
          cur[depth] = i;
          recurse(i + 1, depth + 1);
        }
      };
      recurse(0, 0);
    } else {
      var rng = mulberry32(seed === undefined ? 0 : seed);
      var pool = new Array(sCount);
      for (var si = 0; si < sCount; si += 1) pool[si] = si;
      for (var draw = 0; draw < cap; draw += 1) {
        // Fisher-Yates partial shuffle for deterministic K-subset
        for (var i = 0; i < K; i += 1) {
          var j = i + Math.floor(rng() * (sCount - i));
          var tmp = pool[i];
          pool[i] = pool[j];
          pool[j] = tmp;
        }
        var sample = pool.slice(0, K).sort(function (x, y) { return x - y; });
        evalSplit(sample);
      }
    }

    if (logits.length === 0) return null;
    return {
      pbo: overfitCount / logits.length,
      combos: logits.length,
      exact: exact,
      S: sCount,
      N: N,
      T: usedT,
      blockSize: b,
      hasPositiveCol: hasPositiveCol,
      maxColMean: maxColMean,
      logits: logits
    };
  }

  function cscvPbo(matrix, S, seed, maxCombos) {
    var res = cscvPboDetails(matrix, S, seed, maxCombos);
    return res ? res.pbo : null;
  }

  // Deterministic synthetic CSV matrix generators for the browser PBO simulator.
  function generateSyntheticCsv(kind, rows, cols) {
    var T = rows || 64;
    var K = cols || 6;
    var rng = mulberry32(kind === "edge" ? 77113 : 99123);

    function randNorm() {
      var u1 = Math.max(rng(), 1e-12);
      var u2 = rng();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }

    var header = [];
    for (var c = 0; c < K; c += 1) {
      header.push("c" + c);
    }
    var lines = [header.join(",")];
    for (var t = 0; t < T; t += 1) {
      var row = [];
      for (var j = 0; j < K; j += 1) {
        var drift = 0.0;
        if (kind === "edge" && j === 2) {
          drift = 0.65;
        } else if (kind === "edge" && j === 4) {
          drift = 0.25;
        }
        row.push((drift + randNorm()).toFixed(4));
      }
      lines.push(row.join(","));
    }
    return lines.join("\n");
  }

  function parseCsvMatrix(text) {
    var lines = String(text || "").trim().split(/\r?\n/).filter(function (ln) {
      return ln.trim().length > 0;
    });
    if (lines.length === 0) {
      throw new Error("Paste a CSV grid with at least 2 numeric columns.");
    }
    var rows = [];
    var expectedCols = null;
    for (var i = 0; i < lines.length; i += 1) {
      var parts = lines[i].split(/[,\t;]+/).map(function (s) { return s.trim(); });
      if (i === 0) {
        var allNum = parts.every(function (p) {
          return p !== "" && Number.isFinite(Number(p));
        });
        if (!allNum) {
          continue; // skip header row
        }
      }
      var nums = parts.map(function (p) {
        var v = Number(p);
        if (p === "" || !Number.isFinite(v)) {
          throw new Error("Non-numeric cell on line " + (i + 1) + ".");
        }
        return v;
      });
      if (expectedCols === null) {
        expectedCols = nums.length;
      } else if (nums.length !== expectedCols) {
        throw new Error("Row " + (i + 1) + " has " + nums.length + " columns; expected " + expectedCols + ".");
      }
      rows.push(nums);
    }
    if (rows.length < 4 || expectedCols < 2) {
      throw new Error("Need at least 2 columns and S numeric rows.");
    }
    return rows;
  }

  // ---------------- Browser UI controller ----------------
  function initBrowserUi() {
    if (typeof document === "undefined") return;
    var dsrForm = document.getElementById("dsr-calc-form");
    if (!dsrForm) return;

    var state = { unit: "annualized" };
    var unitBtns = dsrForm.querySelectorAll("[data-unit-mode]");
    var horizonBtns = document.querySelectorAll("[data-horizon-bars]");

    var elSr = document.getElementById("calc-sr");
    var elT = document.getElementById("calc-t");
    var elM = document.getElementById("calc-m");
    var elRho = document.getElementById("calc-rho");
    var elV = document.getElementById("calc-v");
    var elSkew = document.getElementById("calc-skew");
    var elKurt = document.getElementById("calc-kurt");
    var elTEff = document.getElementById("calc-teff");
    var elSig = document.getElementById("calc-sig");

    var lblSr = document.getElementById("lbl-sr");
    var helpSr = document.getElementById("help-sr");
    var lblV = document.getElementById("lbl-v");
    var helpV = document.getElementById("help-v");
    var errBox = document.getElementById("calc-error");

    var heroBox = document.getElementById("out-dsr-hero");
    var outDsr = document.getElementById("out-dsr");
    var outDsrBadge = document.getElementById("out-dsr-badge");
    var outDsrSub = document.getElementById("out-dsr-sub");
    var outPsr0 = document.getElementById("out-psr0");
    var outSrStar = document.getElementById("out-sr-star");
    var outSrStarNote = document.getElementById("out-sr-star-note");
    var outNEff = document.getElementById("out-neff");
    var outNEffNote = document.getElementById("out-neff-note");
    var outVUsed = document.getElementById("out-v-used");
    var outVUsedNote = document.getElementById("out-v-used-note");
    var outMinTrl = document.getElementById("out-mintrl");
    var outMinTrlNote = document.getElementById("out-mintrl-note");
    var outSrHat = document.getElementById("out-sr-hat");
    var outSrHatNote = document.getElementById("out-sr-hat-note");
    var hurdleBody = document.getElementById("hurdle-table-body");

    function renderHurdleTable(currentT) {
      while (hurdleBody.firstChild) hurdleBody.removeChild(hurdleBody.firstChild);
      var rows = [
        { y: 5, bars: 1260, cscvS: 10 },
        { y: 10, bars: 2520, cscvS: 12 },
        { y: 15, bars: 3780, cscvS: 16 },
        { y: 25, bars: 6300, cscvS: 16 }
      ];
      rows.forEach(function (r) {
        var tr = document.createElement("tr");
        if (Math.abs(currentT - r.bars) < 5) {
          tr.className = "is-selected";
        }
        var tSG = horizonTHurdle(3.0, r.y);
        var tPlat = horizonTHurdle(4.0, r.y);
        var minSrSG = tSG / Math.sqrt(r.y);
        var minSrPlat = tPlat / Math.sqrt(r.y);
        var cells = [
          r.y + "Y (" + r.bars.toLocaleString() + " bars)",
          tSG.toFixed(3),
          minSrSG.toFixed(3),
          tPlat.toFixed(3),
          minSrPlat.toFixed(3),
          String(r.cscvS)
        ];
        cells.forEach(function (text) {
          var td = document.createElement("td");
          td.textContent = text;
          tr.appendChild(td);
        });
        hurdleBody.appendChild(tr);
      });
    }

    function setUnit(nextUnit) {
      if (nextUnit === state.unit) return;
      var srVal = Number(elSr.value);
      var vVal = Number(elV.value);
      var sqrtBpy = Math.sqrt(BARS_PER_YEAR);
      if (Number.isFinite(srVal)) {
        elSr.value = (nextUnit === "per_bar" ? srVal / sqrtBpy : srVal * sqrtBpy).toFixed(nextUnit === "per_bar" ? 4 : 3);
      }
      if (Number.isFinite(vVal)) {
        elV.value = (nextUnit === "per_bar" ? vVal / BARS_PER_YEAR : vVal * BARS_PER_YEAR).toFixed(nextUnit === "per_bar" ? 6 : 4);
      }
      state.unit = nextUnit;
      for (var i = 0; i < unitBtns.length; i += 1) {
        var active = unitBtns[i].getAttribute("data-unit-mode") === nextUnit;
        unitBtns[i].classList.toggle("active", active);
        unitBtns[i].setAttribute("aria-pressed", active ? "true" : "false");
      }
      if (nextUnit === "annualized") {
        lblSr.textContent = "Annualized Sharpe (SR_ann)";
        helpSr.textContent = "Auto-converted internally to per-bar: SR_ann / sqrt(252).";
        lblV.textContent = "Stratum Sharpe variance (V_ann)";
        helpV.textContent = "Variance of annualized SR across trials (e.g. 0.25 = std 0.50). Converted internally by / 252.";
      } else {
        lblSr.textContent = "Per-bar Sharpe (SR_bar)";
        helpSr.textContent = "Daily per-bar Sharpe directly (annualized = SR_bar * sqrt(252)).";
        lblV.textContent = "Stratum Sharpe variance (V_bar)";
        helpV.textContent = "Variance of per-bar SR across trials (matching SR_bar units directly).";
      }
      recompute();
    }

    function recompute() {
      errBox.classList.add("hidden");
      errBox.textContent = "";
      try {
        var srIn = Number(elSr.value);
        var T = Math.trunc(Number(elT.value));
        var M = Math.trunc(Number(elM.value));
        var rho = Number(elRho.value);
        var vIn = Number(elV.value);
        var skew = Number(elSkew.value);
        var kurt = Number(elKurt.value);
        var sig = Number(elSig.value);
        var tEffRaw = elTEff.value.trim();
        var tEff = tEffRaw === "" ? null : Number(tEffRaw);

        if (!Number.isFinite(srIn) || !Number.isFinite(vIn) || vIn < 0) {
          throw new Error("Enter finite Sharpe and non-negative variance parameters.");
        }
        if (!(sig > 0 && sig < 1)) {
          throw new Error("Significance level must be strictly between 0 and 1.");
        }

        var sqrtBpy = Math.sqrt(BARS_PER_YEAR);
        var srBar = state.unit === "annualized" ? srIn / sqrtBpy : srIn;
        var vBar = state.unit === "annualized" ? vIn / BARS_PER_YEAR : vIn;
        var nEff = impliedIndependentN(M, rho);
        var floorBar = (1.0 + (srBar * srBar) / 2.0) / T;
        var floorActive = vBar < floorBar;

        var res = dsr(srBar, T, M, vBar, skew, kurt, null, tEff, nEff);
        var psrZero = psr(srBar, 0.0, T, skew, kurt, tEff);
        var mtrlBar = minTrl(srBar, skew, kurt, sig);

        var pass = res.dsr >= 0.95;
        heroBox.className = "calc-kpi-hero " + (pass ? "is-pass" : "is-fail");
        outDsr.textContent = (res.dsr * 100.0).toFixed(2) + "%";
        outDsrBadge.className = "pill " + (pass ? "ok" : "err");
        outDsrBadge.textContent = pass ? "PASS >= 95.0%" : "BELOW 95.0% BAR";
        outDsrSub.textContent = "DSR = " + res.dsr.toFixed(6) + " · T_used = " + (tEff === null ? T : tEff).toLocaleString();

        outPsr0.textContent = psrZero.toFixed(6);
        outSrStar.textContent = res.sr_star.toFixed(5) + " / bar";
        outSrStarNote.textContent = "Annualized eq: " + (res.sr_star * sqrtBpy).toFixed(3);
        outNEff.textContent = res.n_eff.toFixed(2);
        outNEffNote.textContent = "From M = " + M.toLocaleString() + " at rho_bar = " + Math.min(Math.max(rho, 0), 1).toFixed(2);
        outVUsed.textContent = res.v_stratum.toExponential(4);
        outVUsedNote.textContent = floorActive
          ? "Floor active: (1 + sr^2/2)/T"
          : "Stratum V above floor (" + floorBar.toExponential(3) + ")";

        if (!Number.isFinite(mtrlBar)) {
          outMinTrl.textContent = "Infinity";
          outMinTrlNote.textContent = "Requires SR > 0";
        } else {
          var mtrlYears = mtrlBar / BARS_PER_YEAR;
          var tLimit = tEff === null ? T : Math.min(tEff, T);
          outMinTrl.textContent = Math.ceil(mtrlBar).toLocaleString() + " bars";
          outMinTrlNote.textContent = mtrlYears.toFixed(2) + " yrs · " + (mtrlBar <= tLimit ? "within sample" : "exceeds sample");
        }

        outSrHat.textContent = srBar.toFixed(5) + " / bar";
        outSrHatNote.textContent = "Annualized eq: " + (srBar * sqrtBpy).toFixed(3);

        for (var h = 0; h < horizonBtns.length; h += 1) {
          var hb = Number(horizonBtns[h].getAttribute("data-horizon-bars"));
          horizonBtns[h].classList.toggle("active", hb === T);
        }
        renderHurdleTable(T);
      } catch (err) {
        errBox.textContent = err.message || String(err);
        errBox.classList.remove("hidden");
      }
    }

    for (var i = 0; i < unitBtns.length; i += 1) {
      unitBtns[i].addEventListener("click", function (ev) {
        setUnit(ev.currentTarget.getAttribute("data-unit-mode"));
      });
    }
    for (var j = 0; j < horizonBtns.length; j += 1) {
      horizonBtns[j].addEventListener("click", function (ev) {
        elT.value = ev.currentTarget.getAttribute("data-horizon-bars");
        recompute();
      });
    }

    [elSr, elT, elM, elRho, elV, elSkew, elKurt, elTEff, elSig].forEach(function (inp) {
      inp.addEventListener("input", recompute);
    });

    // ---------------- CSCV PBO Simulator UI ----------------
    var pboInput = document.getElementById("pbo-csv");
    var pboS = document.getElementById("pbo-s");
    var pboRunBtn = document.getElementById("pbo-run-btn");
    var pboLoadNoise = document.getElementById("pbo-load-noise");
    var pboLoadEdge = document.getElementById("pbo-load-edge");
    var pboErr = document.getElementById("pbo-error");
    var pboOut = document.getElementById("out-pbo");
    var pboBadge = document.getElementById("out-pbo-badge");
    var pboMeta = document.getElementById("out-pbo-meta");
    var pboSvg = document.getElementById("pbo-hist-svg");

    function renderLogitHistogram(logits) {
      while (pboSvg.firstChild) pboSvg.removeChild(pboSvg.firstChild);
      if (!logits || logits.length === 0) return;

      var minL = logits[0];
      var maxL = logits[0];
      for (var i = 1; i < logits.length; i += 1) {
        if (logits[i] < minL) minL = logits[i];
        if (logits[i] > maxL) maxL = logits[i];
      }
      var lo = Math.min(minL, -2.5);
      var hi = Math.max(maxL, 2.5);
      var bins = 12;
      var counts = new Array(bins).fill(0);
      var span = hi - lo || 1.0;
      logits.forEach(function (l) {
        var idx = Math.floor(((l - lo) / span) * bins);
        if (idx >= bins) idx = bins - 1;
        if (idx < 0) idx = 0;
        counts[idx] += 1;
      });
      var maxC = Math.max.apply(null, counts) || 1;
      var W = 480;
      var H = 132;
      var padL = 12;
      var padR = 12;
      var padT = 14;
      var padB = 26;
      var plotW = W - padL - padR;
      var plotH = H - padT - padB;
      var bw = plotW / bins;
      var ns = "http://www.w3.org/2000/svg";

      for (var bIdx = 0; bIdx < bins; bIdx += 1) {
        var mid = lo + ((bIdx + 0.5) / bins) * span;
        var barH = (counts[bIdx] / maxC) * plotH;
        var rect = document.createElementNS(ns, "rect");
        rect.setAttribute("x", (padL + bIdx * bw + 2).toFixed(1));
        rect.setAttribute("y", (padT + plotH - barH).toFixed(1));
        rect.setAttribute("width", Math.max(bw - 4, 2).toFixed(1));
        rect.setAttribute("height", barH.toFixed(1));
        rect.setAttribute("rx", "2");
        rect.setAttribute("fill", mid >= 0 ? "#E06C5B" : "#7FB4C9");
        rect.setAttribute("opacity", "0.88");
        pboSvg.appendChild(rect);
      }

      // Zero threshold line (lambda >= 0 counts toward PBO)
      var zeroX = padL + ((0 - lo) / span) * plotW;
      var line = document.createElementNS(ns, "line");
      line.setAttribute("x1", zeroX.toFixed(1));
      line.setAttribute("x2", zeroX.toFixed(1));
      line.setAttribute("y1", String(padT - 4));
      line.setAttribute("y2", String(padT + plotH + 4));
      line.setAttribute("stroke", "#F0D49A");
      line.setAttribute("stroke-width", "1.5");
      line.setAttribute("stroke-dasharray", "3 3");
      pboSvg.appendChild(line);

      var labels = [
        { x: padL, anchor: "start", text: lo.toFixed(1) },
        { x: zeroX, anchor: "middle", text: "0.0" },
        { x: W - padR, anchor: "end", text: hi.toFixed(1) }
      ];
      labels.forEach(function (lbl) {
        var t = document.createElementNS(ns, "text");
        t.setAttribute("x", lbl.x.toFixed(1));
        t.setAttribute("y", String(H - 6));
        t.setAttribute("text-anchor", lbl.anchor);
        t.setAttribute("fill", "#9AA4B8");
        t.setAttribute("font-size", "10");
        t.setAttribute("font-family", "IBM Plex Mono, monospace");
        t.textContent = lbl.text;
        pboSvg.appendChild(t);
      });
    }

    function runPbo() {
      pboErr.classList.add("hidden");
      pboErr.textContent = "";
      try {
        var mat = parseCsvMatrix(pboInput.value);
        var sCount = Math.trunc(Number(pboS.value));
        var res = cscvPboDetails(mat, sCount, 0, 20000);
        if (!res) {
          throw new Error("Undefined CSCV design: ensure even S >= 2, columns K >= 2, rows T >= S, and finite cells.");
        }
        var nonPositive = !res.hasPositiveCol;
        var pass = !nonPositive && res.pbo <= 0.5;
        pboOut.textContent = (res.pbo * 100.0).toFixed(2) + "%";
        if (nonPositive) {
          pboOut.style.color = "var(--warn)";
          pboBadge.className = "pill warn";
          pboBadge.textContent = "NON-POSITIVE SHARPE";
        } else {
          pboOut.style.color = pass ? "var(--lime)" : "var(--danger)";
          pboBadge.className = "pill " + (pass ? "ok" : "err");
          pboBadge.textContent = pass ? "PASS <= 50.0%" : "ABOVE 50.0% CAP";
        }
        pboMeta.textContent =
          "PBO = " + res.pbo.toFixed(4) +
          " · " + res.combos.toLocaleString() + (res.exact ? " exact splits" : " seeded splits") +
          " · " + res.N + " cols x " + res.T + " rows (block " + res.blockSize + ")";
        renderLogitHistogram(res.logits);
      } catch (err) {
        pboErr.textContent = err.message || String(err);
        pboErr.classList.remove("hidden");
      }
    }

    pboLoadNoise.addEventListener("click", function () {
      pboInput.value = generateSyntheticCsv("noise", 64, 6);
      runPbo();
    });
    pboLoadEdge.addEventListener("click", function () {
      pboInput.value = generateSyntheticCsv("edge", 64, 6);
      runPbo();
    });
    pboRunBtn.addEventListener("click", runPbo);
    pboS.addEventListener("change", runPbo);

    // Initial render
    recompute();
    pboInput.value = generateSyntheticCsv("noise", 64, 6);
    runPbo();
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initBrowserUi);
    } else {
      initBrowserUi();
    }
  }

  return {
    EULER_GAMMA: EULER_GAMMA,
    BARS_PER_YEAR: BARS_PER_YEAR,
    HORIZON_ANCHOR_YEARS: HORIZON_ANCHOR_YEARS,
    HORIZON_PRIOR_SIGMA: HORIZON_PRIOR_SIGMA,
    HORIZON_PRIOR_YEARS: HORIZON_PRIOR_YEARS,
    HORIZON_YEARS: HORIZON_YEARS,
    HORIZON_CSCV_S: HORIZON_CSCV_S,
    erf: erf,
    normCdf: normCdf,
    normPpf: normPpf,
    impliedIndependentN: impliedIndependentN,
    expectedMaxSharpe: expectedMaxSharpe,
    assertSrUnitsConsistent: assertSrUnitsConsistent,
    psr: psr,
    dsr: dsr,
    minTrl: minTrl,
    horizonTHurdle: horizonTHurdle,
    cscvPbo: cscvPbo,
    cscvPboDetails: cscvPboDetails,
    parseCsvMatrix: parseCsvMatrix,
    generateSyntheticCsv: generateSyntheticCsv
  };
});
