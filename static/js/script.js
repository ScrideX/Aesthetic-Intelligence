(() => {
    "use strict";

    // ---------- Config (server values replace these defaults) ----------
    const cfg = { max_files: 50, max_file_mb: 10, cooldown_seconds: 900, large_batch: 10, large_batch_extra_seconds: 900, accept_threshold: 5, consensus: [1.45, 1.6] };
    const mins = (sec) => Math.round(sec / 60);

    const $ = (sel, root = document) => root.querySelector(sel);
    const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
    const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

    const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const canHover = matchMedia("(hover: hover)").matches;
    const touch = matchMedia("(pointer: coarse)").matches;

    const portal = $("#drop-zone");
    const input = $("#file-input");
    const statusEl = $("#status");
    const titleEl = $("#portal-title");
    const subEl = $("#portal-sub");
    const metaEl = $("#portal-meta");
    const resultsEl = $("#results");
    const grid = $("#grid");
    const summaryEl = $("#summary");

    const PHRASES = ["Reading the light", "Weighing composition", "Tracing colour harmony", "Finding the subject", "Polling the crowd"];

    const HINT = touch ? "Tap to choose from your gallery" : "or click to browse &middot; paste with <kbd>Ctrl</kbd>+<kbd>V</kbd>";
    subEl.innerHTML = HINT;
    if (touch) titleEl.textContent = "Add your photos";

    let items = [];           // { id, name, url, order, state: pending|done|error, result, error, el }
    let nextId = 0;
    let busy = false;
    let cooldownUntil = 0;
    let cooldownTimer = null;
    let cooldownWhy = "";
    const COOLDOWN_KEY = "ai-cooldown";
    let filter = "all";
    let sortBy = "score";

    // ---------- Server config ----------
    fetch("config").then((r) => (r.ok ? r.json() : null)).then((c) => {
        if (!c) return;
        Object.assign(cfg, c);
        $$("[data-cfg]").forEach((el) => {
            const v = cfg[el.dataset.cfg];
            if (v != null && v !== 0) el.textContent = typeof v === "number" ? v.toLocaleString("en") : v;
        });
        metaEl.innerHTML = metaText();
        $$("[data-cfg-min]").forEach((el) => {
            const v = cfg[el.dataset.cfgMin];
            if (v) el.textContent = mins(v);
        });
        $$("[data-cfg-sum]").forEach((el) => { el.textContent = mins(cfg.cooldown_seconds + cfg.large_batch_extra_seconds); });
    }).catch(() => {});

    function metaText() {
        return `Up to ${cfg.max_files} images &middot; ${cfg.max_file_mb} MB each &middot; then a ${mins(cfg.cooldown_seconds)}-minute break (${mins(cfg.cooldown_seconds + cfg.large_batch_extra_seconds)} after more than ${cfg.large_batch})`;
    }
    metaEl.innerHTML = metaText();

    // ---------- Status ----------
    function setStatus(msg, isError = false) {
        statusEl.textContent = msg || "";
        statusEl.classList.toggle("error", !!isError);
    }

    // ---------- Score helpers ----------
    function scoreColor(s) {
        // rose at 3.5 and below, through gold at 5, to jade at 6.5+
        let h, sat, l;
        if (s <= 3.5) { h = 9; sat = 70; l = 70; }
        else if (s <= 5) { const t = (s - 3.5) / 1.5; h = 9 + 28 * t; sat = 70; l = 70 - 5 * t; }
        else if (s <= 6.5) { const t = (s - 5) / 1.5; h = 37 + 109 * t; sat = 69 - 23 * t; l = 65 + 5 * t; }
        else { h = 146; sat = 46; l = 70; }
        return `hsl(${h.toFixed(0)} ${sat.toFixed(0)}% ${l.toFixed(0)}%)`;
    }
    function consensus(std) {
        if (std < cfg.consensus[0]) return "Raters would broadly agree.";
        if (std < cfg.consensus[1]) return "Opinion would be somewhat split.";
        return "Raters would disagree.";
    }
    function describe(s) {
        if (s >= 8) return "Exceptional. Only about 2 in 100 rated photos reach this.";
        if (s >= 6.5) return "Striking. This frame holds the eye.";
        if (s >= 5) return "Pleasing and deliberate. A keeper.";
        if (s >= 3.5) return "An everyday snapshot. Fine, but forgettable.";
        return "Struggles. Check focus, exposure and subject.";
    }
    function beats(r) {
        if (r.percentile == null) return "";
        const p = r.percentile;
        return p >= 50 ? `Top ${Math.max(1, Math.ceil(100 - p))}%` : `Bottom ${Math.max(1, Math.ceil(p))}%`;
    }
    function waitText(sec) {
        if (sec < 90) return `${sec}s`;
        const m = Math.floor(sec / 60), s = sec % 60;
        return `${m}:${String(s).padStart(2, "0")}`;
    }
    const RING_C = 2 * Math.PI * 30;

    function countUp(el, to, ms = 1200) {
        if (reduceMotion) { el.textContent = to.toFixed(2); return; }
        const t0 = performance.now();
        const step = (t) => {
            const k = Math.min(1, (t - t0) / ms);
            const e = 1 - Math.pow(1 - k, 4);
            el.textContent = (to * e).toFixed(2);
            if (k < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }

    function distHTML(dist) {
        const max = Math.max(...dist);
        const peak = dist.indexOf(max);
        const bars = dist.map((p, i) => `<span data-h="${((p / max) * 100).toFixed(1)}"${i === peak ? ' class="peak"' : ""} title="${i + 1}: ${(p * 100).toFixed(1)}%"></span>`).join("");
        return `<div class="dist" aria-hidden="true">${bars}</div><div class="dist-axis" aria-hidden="true"><span>1</span><span>5</span><span>10</span></div>`;
    }
    function growBars(root) {
        requestAnimationFrame(() => requestAnimationFrame(() => {
            $$(".dist span", root).forEach((b) => { b.style.height = b.dataset.h + "%"; });
        }));
    }

    // ---------- Cards ----------
    function cardShell(item) {
        const el = document.createElement("article");
        el.className = "card pending";
        el.dataset.id = item.id;
        el.innerHTML = `
            <div class="card-media"><div class="frame"><img src="${item.url}" alt="" loading="lazy" /></div></div>
            <div class="card-body">
                <div class="card-name"></div>
                <div class="card-line"><span class="shimmer">${PHRASES[item.id % PHRASES.length]}&hellip;</span></div>
            </div>`;
        $(".card-name", el).textContent = item.name;
        $("img", el).alt = item.name;
        return el;
    }

    function fillCard(item) {
        const el = item.el;
        el.classList.remove("pending");
        if (item.state === "error") {
            el.className = "card error";
            el.innerHTML = `
                <div class="card-media"><div class="frame"><img src="${item.url}" alt="" /></div><span class="verdict">Not scored</span></div>
                <div class="card-body"><div class="card-name"></div><div class="card-error"></div></div>`;
            $(".card-name", el).textContent = item.name;
            $(".card-error", el).textContent = item.error;
            $("img", el).alt = item.name;
            $("img", el).onerror = function () { this.remove(); };
            return;
        }
        const r = item.result;
        const color = scoreColor(r.score);
        const keep = r.status === "accepted";
        el.className = `card ${r.status}`;
        el.style.setProperty("--score-color", color);
        el.tabIndex = 0;
        el.setAttribute("role", "button");
        el.setAttribute("aria-label", `${item.name}: score ${r.score.toFixed(2)}, ${keep ? "keeper" : "skip"}. Open details.`);
        el.innerHTML = `
            <div class="card-media">
                <div class="frame"><img src="${item.url}" alt="" /></div>
                <span class="verdict">${keep ? "Keeper" : "Skip"}</span>
                <span class="rank" hidden></span>
                <div class="ring" aria-hidden="true">
                    <div class="ring-bg"></div>
                    <svg viewBox="0 0 72 72"><circle class="track" cx="36" cy="36" r="30"/><circle class="fill" cx="36" cy="36" r="30"/></svg>
                    <div class="ring-val">0.00</div>
                </div>
            </div>
            <div class="card-body">
                <div class="card-name"></div>
                <div class="card-line">${r.percentile != null ? `<b class="beats">${beats(r)}</b> &middot; ` : ""}${esc(consensus(r.std_score))}</div>
                ${distHTML(r.distribution)}
            </div>`;
        $(".card-name", el).textContent = item.name;
        $("img", el).alt = item.name;
        requestAnimationFrame(() => requestAnimationFrame(() => {
            $(".ring .fill", el).style.strokeDashoffset = RING_C * (1 - (r.score - 1) / 9);
        }));
        countUp($(".ring-val", el), r.score);
        growBars(el);
    }

    function scored() { return items.filter((i) => i.state === "done"); }

    function arrange() {
        const ordered = [...items].sort((a, b) => {
            if (sortBy === "order") return a.order - b.order;
            const sa = a.state === "done" ? a.result.score : a.state === "pending" ? 99 : -1;
            const sb = b.state === "done" ? b.result.score : b.state === "pending" ? 99 : -1;
            return sb - sa || a.order - b.order;
        });
        // rank badges for the top three
        const ranked = scored().sort((a, b) => b.result.score - a.result.score);
        ranked.forEach((it, idx) => {
            const badge = $(".rank", it.el);
            if (!badge) return;
            badge.hidden = !(idx < 3 && ranked.length > 1);
            badge.textContent = `#${idx + 1}`;
        });
        ordered.forEach((it) => {
            grid.appendChild(it.el);
            const hide = filter !== "all" && !(it.state === "done" && it.result.status === filter);
            it.el.classList.toggle("hide", hide);
        });
    }

    function renderSummary() {
        const s = scored();
        if (!s.length) { summaryEl.innerHTML = ""; return; }
        const avg = s.reduce((t, i) => t + i.result.score, 0) / s.length;
        const keepers = s.filter((i) => i.result.status === "accepted").length;
        const best = s.reduce((a, b) => (b.result.score > a.result.score ? b : a));
        summaryEl.innerHTML = `
            <div class="stat"><b>${s.length}</b><span>Scored</span></div>
            <div class="stat"><b>${avg.toFixed(2)}</b><span>Average</span></div>
            <div class="stat"><b>${keepers}<small style="font-size:.6em;color:var(--muted)"> / ${s.length}</small></b><span>Keepers</span></div>
            <div class="stat best"><b></b><span>Top pick &middot; ${best.result.score.toFixed(2)}</span></div>`;
        $(".stat.best b", summaryEl).textContent = best.name;
    }

    // ---------- Upload ----------
    function isImage(f) {
        return (f.type && f.type.startsWith("image/")) || /\.(jpe?g|png|webp|avif|gif|bmp|tiff?|heic|heif)$/i.test(f.name);
    }

    function inCooldown() { return Date.now() < cooldownUntil; }

    // The model only looks at a 299-pixel square, so each photo is shrunk here, in the browser, before it's sent:
    // uploads are about 100 KB instead of several MB, and only that small copy ever leaves the device.
    // Anything the browser can't decode, or that the server should explain (tiny, very long), goes as it is.
    const SHRINK_TO = 1000;     // short side, in pixels (the server then reads it much like the original)
    const MAX_UPLOAD_MB = 150;  // whole batch; the proxy refuses more
    async function shrink(file) {
        if (!window.createImageBitmap) return null;
        let bmp;
        try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); } catch (_) { return null; }
        try {
            const short = Math.min(bmp.width, bmp.height);
            if (short < 64 || Math.max(bmp.width, bmp.height) / short > 10) return null;
            const k = Math.min(1, SHRINK_TO / short);
            const heic = /\.(heic|heif)$/i.test(file.name) || /hei[cf]/.test(file.type);
            if (k === 1 && !heic && file.size < 2 * 1048576) return null;  // already small: send it untouched
            const w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
            const canvas = document.createElement("canvas");
            canvas.width = w; canvas.height = h;
            const ctx = canvas.getContext("2d");
            ctx.fillStyle = "#fff";  // transparent areas count as white, as on the server
            ctx.fillRect(0, 0, w, h);
            ctx.imageSmoothingEnabled = true;
            ctx.imageSmoothingQuality = "high";
            ctx.drawImage(bmp, 0, 0, w, h);
            const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.95));
            return blob && blob.size ? blob : null;
        } catch (_) {
            return null;
        } finally {
            if (bmp.close) bmp.close();
        }
    }

    function startCooldown(seconds, why = "") {
        cooldownUntil = Date.now() + seconds * 1000;
        cooldownWhy = why || (seconds > cfg.cooldown_seconds ? "big" : "batch");
        try { localStorage.setItem(COOLDOWN_KEY, JSON.stringify({ until: cooldownUntil, why: cooldownWhy })); } catch (_) { /* private mode */ }
        portal.classList.add("cooldown");
        clearInterval(cooldownTimer);
        const tick = () => {
            const left = Math.ceil((cooldownUntil - Date.now()) / 1000);
            if (left <= 0) {
                clearInterval(cooldownTimer);
                portal.classList.remove("cooldown");
                titleEl.textContent = items.length ? (touch ? "Add more photos" : "Drop more images") : (touch ? "Add your photos" : "Drop images here");
                subEl.innerHTML = HINT;
                return;
            }
            titleEl.textContent = `Next batch in ${waitText(left)}`;
            subEl.textContent = cooldownWhy === "traffic" ? "The server is busy. Waiting for a free slot"
                : cooldownWhy === "big" ? `A longer break after more than ${cfg.large_batch} images`
                : `One batch every ${mins(cfg.cooldown_seconds)} minutes keeps it free for everyone`;
        };
        tick();
        cooldownTimer = setInterval(tick, 250);
    }

    function blocked() {
        if (busy) { setStatus("Still scoring the last batch…"); return true; }
        if (inCooldown()) {
            const left = waitText(Math.ceil((cooldownUntil - Date.now()) / 1000));
            setStatus(cooldownWhy === "traffic"
                ? `The server is busy right now. Please try again in ${left}.`
                : `You can score your next batch in ${left}. The break keeps the service free and fast for everyone.`, true);
            return true;
        }
        return false;
    }

    async function handleFiles(fileList) {
        if (blocked()) return;
        let files = Array.from(fileList || []);
        if (!files.length) return;

        const notes = [];
        const nonImg = files.filter((f) => !isImage(f));
        if (nonImg.length) notes.push(`${nonImg.length} non-image file${nonImg.length > 1 ? "s" : ""} skipped`);
        files = files.filter(isImage);
        const big = files.filter((f) => f.size > cfg.max_file_mb * 1024 * 1024);
        if (big.length === 1) notes.push(`"${big[0].name}" is ${(big[0].size / 1048576).toFixed(1)} MB, over the ${cfg.max_file_mb} MB limit, so it was skipped`);
        else if (big.length) notes.push(`${big.length} files over the ${cfg.max_file_mb} MB limit were skipped`);
        files = files.filter((f) => !big.includes(f));
        if (files.length > cfg.max_files) {
            notes.push(`only the first ${cfg.max_files} were taken`);
            files = files.slice(0, cfg.max_files);
        }
        if (!files.length) { setStatus(capital(notes.join("; ")) + ".", true); return; }

        busy = true;
        portal.classList.add("busy");
        titleEl.textContent = `Preparing ${files.length} image${files.length > 1 ? "s" : ""}…`;
        subEl.textContent = "Shrinking them on your device first";
        setStatus("");

        // Shrink each photo on this device (one at a time, to keep memory low)
        let uploads = [];
        const heicFailed = [];
        for (const f of files) {
            const small = await shrink(f);
            const heic = /\.(heic|heif)$/i.test(f.name) || /hei[cf]/.test(f.type);
            if (!small && heic) { heicFailed.push(f); continue; }  // this browser can't open HEIC, and neither can the server
            uploads.push({ file: f, body: small || f });
        }
        if (heicFailed.length) notes.push(`${heicFailed.length === 1 ? "an iPhone HEIC photo" : heicFailed.length + " iPhone HEIC photos"} couldn't be opened in this browser, so export ${heicFailed.length === 1 ? "it" : "them"} as JPEG (or use Safari)`);
        let total = 0;
        const fits = uploads.filter((u) => (total += u.body.size) <= MAX_UPLOAD_MB * 1048576);
        if (fits.length < uploads.length) notes.push(`only the first ${fits.length} fit in one upload; send the rest next`);
        uploads = fits;
        if (!uploads.length) {
            busy = false;
            portal.classList.remove("busy");
            titleEl.textContent = touch ? "Add your photos" : "Drop images here";
            subEl.innerHTML = HINT;
            setStatus(capital(notes.join("; ")) + ".", true);
            return;
        }
        files = uploads.map((u) => u.file);
        titleEl.textContent = `Scoring ${files.length} image${files.length > 1 ? "s" : ""}…`;
        subEl.textContent = `About ${Math.max(2, Math.round(files.length * 0.9))} seconds`;
        setStatus(notes.length ? capital(notes.join("; ")) + "." : "");

        const batch = uploads.map((u) => {
            const f = u.file;
            const item = { id: nextId++, name: f.name || "pasted image", url: URL.createObjectURL(u.body), order: nextId, state: "pending" };
            item.el = cardShell(item);
            items.push(item);
            return item;
        });
        resultsEl.hidden = false;
        arrange();
        if (batch[0]) requestAnimationFrame(() => resultsEl.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" }));

        const form = new FormData();
        uploads.forEach((u, i) => form.append("files", u.body, batch[i].name));

        let cooldown = 0, why = "";
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 300000);
        try {
            const res = await fetch("curate/", { method: "POST", body: form, signal: ctrl.signal });
            let data = null;
            try { data = await res.json(); } catch (_) { /* non-JSON error page */ }
            if ((res.status === 429 || res.status === 503) && data && data.detail) {
                cooldown = parseInt(res.headers.get("Retry-After") || "30", 10);
                if (res.status === 503) why = "traffic";
                batch.forEach((it) => { it.el.remove(); URL.revokeObjectURL(it.url); });
                items = items.filter((it) => !batch.includes(it));
                setStatus((data && data.detail) || "Too many requests. Please wait a moment.", true);
            } else if (!res.ok || !Array.isArray(data)) {
                const msg = httpError(res.status, data);
                batch.forEach((it) => { it.state = "error"; it.error = msg; fillCard(it); });
                setStatus(msg, true);
            } else {
                batch.forEach((it, i) => {
                    const r = data[i];
                    if (r && r.status !== "error" && typeof r.score === "number") { it.state = "done"; it.result = r; }
                    else { it.state = "error"; it.error = (r && r.error) || "Couldn't score this image."; }
                    fillCard(it);
                });
                const ok = batch.filter((b) => b.state === "done").length;
                const bad = batch.length - ok;
                const told = parseInt(res.headers.get("X-Cooldown-Seconds") || "", 10);
                cooldown = Number.isFinite(told) ? told : ok ? cfg.cooldown_seconds + (ok > cfg.large_batch ? cfg.large_batch_extra_seconds : 0) : 0;
                const parts = [];
                if (ok) parts.push(`${ok} image${ok > 1 ? "s" : ""} scored. ${touch ? "Tap" : "Click"} any card for the full breakdown.`);
                if (bad) parts.push(bad === 1 && batch.length === 1 ? batch[0].error : `${bad} couldn't be scored: each card says why.`);
                if (notes.length) parts.push(capital(notes.join("; ")) + ".");
                if (cooldown) parts.push(`Your next batch can go in ${mins(cooldown)} minutes.`);
                setStatus(parts.join(" "), bad > 0 && !ok);
            }
        } catch (err) {
            const msg = err && err.name === "AbortError"
                ? "Scoring took too long and was stopped. The server may be very busy: try again in a minute, or with fewer images."
                : !navigator.onLine
                    ? "You seem to be offline. Check your connection and try again."
                    : "Couldn't reach the server: the connection dropped or the upload was blocked. Check your connection and try again.";
            batch.forEach((it) => { it.state = "error"; it.error = msg; fillCard(it); });
            setStatus(msg, true);
        } finally {
            clearTimeout(timer);
            busy = false;
            portal.classList.remove("busy");
            subEl.innerHTML = HINT;
            if (!items.length) resultsEl.hidden = true;
            arrange();
            renderSummary();
            if (cooldown > 0) startCooldown(cooldown, why);
        }
    }

    const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

    // A clear reason for every way a request can fail
    function httpError(status, data) {
        const detail = data && data.detail;
        if (status === 400 && detail) return detail;
        if (status === 413) return "That batch is too big to upload in one go. Try fewer or smaller images.";
        if (status === 503) return detail || "The server is busy right now. Please try again in a minute.";
        if (status === 429) return detail || "Please wait a little before scoring more images.";
        if (status === 500) return detail || "Something failed on our side. It's been reported, so please try again in a moment.";
        if (status === 502 || status === 504) return "The server is busy or restarting. Please try again in a minute.";
        if (detail) return detail;
        return `The server answered with an unexpected error (${status}). Please try again.`;
    }

    // A break started before a reload still applies (the server enforces it too)
    try {
        const saved = JSON.parse(localStorage.getItem(COOLDOWN_KEY) || "null");
        if (saved && saved.until > Date.now()) startCooldown(Math.ceil((saved.until - Date.now()) / 1000), saved.why);
    } catch (_) { /* nothing saved */ }

    // ---------- Input wiring ----------
    portal.addEventListener("click", (e) => {
        if (blocked()) e.preventDefault();
    });
    portal.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); portal.click(); }
    });
    input.addEventListener("change", () => { handleFiles(input.files); input.value = ""; });

    // Drop anywhere on the page
    let dragDepth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
    window.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; dragDepth++; portal.classList.add("dragover"); });
    window.addEventListener("dragleave", (e) => { if (!hasFiles(e)) return; if (--dragDepth <= 0) { dragDepth = 0; portal.classList.remove("dragover"); } });
    window.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener("drop", (e) => {
        if (!hasFiles(e)) return;
        e.preventDefault();
        dragDepth = 0;
        portal.classList.remove("dragover");
        handleFiles(e.dataTransfer.files);
    });

    // Paste from clipboard
    window.addEventListener("paste", (e) => {
        const files = Array.from((e.clipboardData && e.clipboardData.files) || []).filter(isImage);
        if (files.length) { e.preventDefault(); handleFiles(files); }
    });

    // Filters, sort, clear
    $$("[data-filter]").forEach((b) => b.addEventListener("click", () => {
        filter = b.dataset.filter;
        $$("[data-filter]").forEach((x) => x.classList.toggle("active", x === b));
        arrange();
    }));
    $$("[data-sort]").forEach((b) => b.addEventListener("click", () => {
        sortBy = b.dataset.sort;
        $$("[data-sort]").forEach((x) => x.classList.toggle("active", x === b));
        arrange();
    }));
    $("#clear-btn").addEventListener("click", () => {
        if (busy) return;
        items.forEach((it) => { URL.revokeObjectURL(it.url); it.el.remove(); });
        items = [];
        renderSummary();
        resultsEl.hidden = true;
        setStatus("");
        if (!inCooldown()) titleEl.textContent = touch ? "Add your photos" : "Drop images here";
        document.getElementById("studio").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
    });

    // ---------- Lightbox ----------
    const lb = $("#lightbox");
    function openLightbox(item) {
        const r = item.result;
        $("#lb-img").src = item.url;
        $("#lb-img").alt = item.name;
        const info = $("#lb-info");
        info.style.setProperty("--score-color", scoreColor(r.score));
        const keep = r.status === "accepted";
        info.innerHTML = `
            <h3 id="lb-name"></h3>
            <div class="lb-score"><span class="lb-num">0.00</span> <small>/ 10</small></div>
            <span class="verdict" style="--tone:${keep ? "var(--good)" : "var(--bad)"}">${keep ? "Keeper" : "Skip"}</span>
            <p style="margin-top:18px;color:var(--ink)">${esc(describe(r.score))}</p>
            ${r.percentile != null ? `<p class="lb-rank">Better than <b>${Math.round(r.percentile)}%</b> of ${cfg.reference_photos ? cfg.reference_photos.toLocaleString() : "the"} photos people rated</p>` : ""}
            ${distHTML(r.distribution)}
            <p>How a panel of photographers would likely vote, from 1 to 10. Their average would be ${r.panel_mean.toFixed(2)}, with a spread of &plusmn;&nbsp;${r.std_score.toFixed(2)}. ${esc(consensus(r.std_score))}</p>
            <p>Most likely vote: <b style="color:var(--ink)">${r.distribution.indexOf(Math.max(...r.distribution)) + 1}</b> &middot; keeper line: ${Number(cfg.accept_threshold).toFixed(1)}</p>`;
        $("#lb-name", info).textContent = item.name;
        lb.showModal();
        countUp($(".lb-num", info), r.score, 900);
        growBars(info);
    }
    grid.addEventListener("click", (e) => {
        const card = e.target.closest(".card");
        const item = card && items.find((i) => String(i.id) === card.dataset.id);
        if (item && item.state === "done") openLightbox(item);
    });
    grid.addEventListener("keydown", (e) => {
        if ((e.key === "Enter" || e.key === " ") && e.target.classList.contains("card")) { e.preventDefault(); e.target.click(); }
    });
    $("#lb-close").addEventListener("click", () => lb.close());
    lb.addEventListener("click", (e) => { if (e.target === lb) lb.close(); });

    // ---------- Immersion ----------
    // Spotlight follows the pointer
    if (canHover && !reduceMotion) {
        let raf = 0, mx = 0, my = 0;
        window.addEventListener("pointermove", (e) => {
            mx = e.clientX; my = e.clientY;
            if (!raf) raf = requestAnimationFrame(() => {
                document.documentElement.style.setProperty("--mx", mx + "px");
                document.documentElement.style.setProperty("--my", my + "px");
                raf = 0;
            });
        }, { passive: true });

        // Gentle 3D tilt on cards
        grid.addEventListener("pointermove", (e) => {
            const card = e.target.closest(".card:not(.pending):not(.error)");
            if (!card) return;
            const r = card.getBoundingClientRect();
            const x = (e.clientX - r.left) / r.width - 0.5;
            const y = (e.clientY - r.top) / r.height - 0.5;
            card.style.setProperty("--ry", (x * 7).toFixed(2) + "deg");
            card.style.setProperty("--rx", (-y * 7).toFixed(2) + "deg");
        });
        grid.addEventListener("pointerout", (e) => {
            const card = e.target.closest(".card");
            if (card && !card.contains(e.relatedTarget)) { card.style.removeProperty("--rx"); card.style.removeProperty("--ry"); }
        });

        // Glow that follows the pointer inside step cards
        $$(".step").forEach((s) => s.addEventListener("pointermove", (e) => {
            const r = s.getBoundingClientRect();
            s.style.setProperty("--px", e.clientX - r.left + "px");
            s.style.setProperty("--py", e.clientY - r.top + "px");
        }));
    }

    // Nav: solid on scroll, active section highlight
    const nav = $("#nav");
    const onScroll = () => nav.classList.toggle("scrolled", window.scrollY > 24);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    const links = $$(".nav-links a");
    const spy = new IntersectionObserver((entries) => {
        entries.forEach((en) => {
            if (en.isIntersecting) links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + en.target.id));
        });
    }, { rootMargin: "-45% 0px -50% 0px" });
    ["studio", "how", "scale", "faq"].forEach((id) => { const s = document.getElementById(id); if (s) spy.observe(s); });

    // Reveal on scroll
    const revealer = new IntersectionObserver((entries) => {
        entries.forEach((en) => {
            if (!en.isIntersecting) return;
            const el = en.target;
            const siblings = $$("[data-reveal]", el.parentElement);
            el.style.transitionDelay = Math.min(siblings.indexOf(el), 6) * 70 + "ms";
            el.classList.add("in");
            revealer.unobserve(el);
        });
    }, { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });
    $$("[data-reveal]").forEach((el) => revealer.observe(el));

    // ---------- FAQ: smooth open/close + structured data ----------
    $$(".faq details").forEach((d) => {
        const summary = $("summary", d);
        const answer = $(".answer", d);
        summary.addEventListener("click", (e) => {
            if (reduceMotion || !answer.animate) return;
            e.preventDefault();
            const opts = { duration: 420, easing: "cubic-bezier(0.22, 1, 0.36, 1)" };
            if (!d.open) {
                d.open = true;
                const h = answer.scrollHeight;
                answer.animate([{ height: "0px", opacity: 0 }, { height: h + "px", opacity: 1 }], opts);
            } else {
                const anim = answer.animate([{ height: answer.offsetHeight + "px", opacity: 1 }, { height: "0px", opacity: 0 }], opts);
                anim.onfinish = () => { d.open = false; };
            }
        });
    });

    const ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        mainEntity: $$(".faq details").map((d) => ({
            "@type": "Question",
            name: $("summary", d).textContent.trim(),
            acceptedAnswer: { "@type": "Answer", text: $(".answer", d).textContent.replace(/\s+/g, " ").trim() },
        })),
    };
    const s = document.createElement("script");
    s.type = "application/ld+json";
    s.textContent = JSON.stringify(ld);
    document.head.appendChild(s);
})();
