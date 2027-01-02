/* ── Bad Apple!! ASCII player ───────────────────────────
   Decodes the video frame-by-frame into a character grid and
   paints it on a canvas. No pre-rendered frames, no server.
   ─────────────────────────────────────────────────────── */
(() => {
    'use strict';

    const RAMP = ' .,:;i1tfLCG08@';           // dark → bright
    const PALETTES = [
        { name: 'phosphor', fg: '#00ff00' },
        { name: 'amber',    fg: '#ffb000' },
        { name: 'ice',      fg: '#e8f8ff' },
        { name: 'mono',     fg: '#ffffff' }
    ];

    const video  = document.getElementById('src');
    const canvas = document.getElementById('ascii');
    const stage  = document.getElementById('stage');
    const overlay = document.getElementById('overlay');
    const startBtn = document.getElementById('startBtn');
    const overlayNote = document.getElementById('overlayNote');
    const btnPlay = document.getElementById('btnPlay');
    const btnPalette = document.getElementById('btnPalette');
    const btnCrt = document.getElementById('btnCrt');
    const btnFs = document.getElementById('btnFs');
    const seek = document.getElementById('seek');
    const curTime = document.getElementById('curTime');
    const durTime = document.getElementById('durTime');
    const densityBtns = Array.from(document.querySelectorAll('[data-cols]'));

    const ctx = canvas.getContext('2d', { alpha: false });

    const textCanvas = document.createElement('canvas');
    const tctx = textCanvas.getContext('2d');

    const sampleCanvas = document.createElement('canvas');
    const sctx = sampleCanvas.getContext('2d', { willReadFrequently: true });

    const bloomCanvas = document.createElement('canvas');
    const bctx = bloomCanvas.getContext('2d');

    const state = {
        cols: 0, rows: 0,
        cellW: 0, cellH: 0,          // CSS px
        cellWpx: 0, cellHpx: 0,      // device px
        fontPx: 16,
        W: 0, H: 0,
        dpr: Math.min(window.devicePixelRatio || 1, 2),
        palette: 0,
        crt: true,
        density: 0,                  // 0 = auto
        energy: 0,
        started: false,
        seeking: false
    };

    let scanPattern = null;
    let vignette = null;

    /* ── Audio analysis (drives the bloom) ─────────── */
    let actx = null, analyser = null, freqData = null;

    function initAudio() {
        if (actx) { if (actx.state === 'suspended') actx.resume(); return; }
        try {
            const AC = window.AudioContext || window.webkitAudioContext;
            actx = new AC();
            const source = actx.createMediaElementSource(video);
            analyser = actx.createAnalyser();
            analyser.fftSize = 512;
            analyser.smoothingTimeConstant = 0.72;
            source.connect(analyser);
            analyser.connect(actx.destination);
            freqData = new Uint8Array(analyser.frequencyBinCount);
        } catch (err) {
            console.warn('Audio graph unavailable, bloom stays static.', err);
            actx = null; analyser = null;
        }
    }

    /* ── Layout ────────────────────────────────────── */
    function computeLayout() {
        const isFs = document.fullscreenElement === stage;
        const box = stage.parentElement || stage;
        // measure the container, not the stage (the stage shrinks to fit the art)
        const availW = Math.max(200, (isFs ? window.innerWidth : box.clientWidth - 32));
        const availH = isFs
            ? window.innerHeight
            : Math.max(220, Math.round(window.innerHeight * 0.68));

        const vw = video.videoWidth || 480;
        const vh = video.videoHeight || 360;
        const ADV = 0.6;                       // Courier advance / em

        // fit the whole block inside the box, keeping the video aspect
        const displayW = Math.min(availW, availH * (vw / vh));
        const displayH = displayW * (vh / vw);

        // one character cell ≈ 6.5 CSS px wide by default
        let cols = state.density || Math.round(displayW / 6.5);
        cols = Math.max(36, Math.min(240, cols));

        const cellW = displayW / cols;
        const cellH = cellW / ADV;
        const rows = Math.max(12, Math.round(displayH / cellH));

        const dpr = state.dpr;
        const cssW = cols * cellW;
        const cssH = rows * cellH;

        state.cols = cols;
        state.rows = rows;
        state.cellW = cellW;
        state.cellH = cellH;
        state.cellWpx = cellW * dpr;
        state.cellHpx = cellH * dpr;
        state.fontPx = cellH * dpr;
        state.W = Math.max(1, Math.round(cssW * dpr));
        state.H = Math.max(1, Math.round(cssH * dpr));

        if (!isFs) stage.style.width = Math.round(cssW + 4) + 'px';

        canvas.style.width = cssW + 'px';
        canvas.style.height = cssH + 'px';
        canvas.width = state.W;
        canvas.height = state.H;

        textCanvas.width = state.W;
        textCanvas.height = state.H;

        sampleCanvas.width = cols;
        sampleCanvas.height = rows;

        bloomCanvas.width = Math.max(1, Math.round(state.W / 5));
        bloomCanvas.height = Math.max(1, Math.round(state.H / 5));

        buildOverlays();
    }

    function buildOverlays() {
        // scanlines: one dark line every 3 device px
        const sc = document.createElement('canvas');
        sc.width = 1;
        sc.height = 3;
        const scx = sc.getContext('2d');
        scx.fillStyle = 'rgba(0,0,0,0.42)';
        scx.fillRect(0, 2, 1, 1);
        scanPattern = ctx.createPattern(sc, 'repeat');

        // vignette
        const g = ctx.createRadialGradient(
            state.W / 2, state.H / 2, Math.min(state.W, state.H) * 0.28,
            state.W / 2, state.H / 2, Math.max(state.W, state.H) * 0.78
        );
        g.addColorStop(0, 'rgba(0,0,0,0)');
        g.addColorStop(1, 'rgba(0,0,0,0.62)');
        vignette = g;
    }

    /* ── Frame render ──────────────────────────────── */
    function drawFrame() {
        if (!state.cols || video.readyState < 2) return;

        const { cols, rows, W, H, fontPx, cellHpx, cellWpx } = state;
        const pal = PALETTES[state.palette];

        // 1. sample the video down to one pixel per character cell
        sctx.drawImage(video, 0, 0, cols, rows);
        let data;
        try {
            data = sctx.getImageData(0, 0, cols, rows).data;
        } catch (err) {
            return;                       // tainted canvas (shouldn't happen)
        }

        // 2. rasterise the character grid
        tctx.clearRect(0, 0, W, H);
        tctx.font = fontPx + 'px "Courier New", Courier, monospace';
        tctx.textBaseline = 'top';
        tctx.fillStyle = pal.fg;

        const top = RAMP.length - 1;
        for (let r = 0; r < rows; r++) {
            let line = '';
            const rowBase = r * cols * 4;
            for (let c = 0; c < cols; c++) {
                const i = rowBase + c * 4;
                let lum = (data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114) / 255;
                lum = lum < 0.02 ? 0 : Math.pow(lum, 0.82);
                line += RAMP[(lum * top + 0.5) | 0];
            }
            tctx.fillText(line, 0, r * cellHpx);
        }

        // 3. composite
        ctx.globalCompositeOperation = 'source-over';
        ctx.globalAlpha = 1;
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, W, H);
        ctx.drawImage(textCanvas, 0, 0);

        if (state.crt) {
            // cheap bloom: downscale → upscale additively
            bctx.clearRect(0, 0, bloomCanvas.width, bloomCanvas.height);
            bctx.drawImage(textCanvas, 0, 0, bloomCanvas.width, bloomCanvas.height);
            ctx.globalCompositeOperation = 'lighter';
            ctx.globalAlpha = 0.26 + state.energy * 0.62;
            ctx.drawImage(bloomCanvas, 0, 0, W, H);

            ctx.globalCompositeOperation = 'source-over';
            ctx.globalAlpha = 1;

            if (scanPattern) {
                ctx.fillStyle = scanPattern;
                ctx.fillRect(0, 0, W, H);
            }
            if (vignette) {
                ctx.fillStyle = vignette;
                ctx.fillRect(0, 0, W, H);
            }
        }
    }

    /* ── Playback loop ─────────────────────────────── */
    let rafId = 0;
    let lastTime = -1;

    function loop() {
        rafId = requestAnimationFrame(loop);

        if (video.readyState < 2 || video.seeking) return;

        const t = video.currentTime;
        if (t === lastTime) return;
        lastTime = t;

        if (analyser) {
            analyser.getByteFrequencyData(freqData);
            const n = Math.min(28, freqData.length);
            let sum = 0;
            for (let i = 0; i < n; i++) sum += freqData[i];
            const target = Math.min(1, (sum / (n * 255)) * 1.7);
            state.energy += (target - state.energy) * 0.28;
        }

        drawFrame();

        if (!state.seeking) {
            const d = video.duration || 1;
            seek.value = String(Math.round((t / d) * 1000));
            curTime.textContent = fmt(t);
        }
    }

    function startLoop() {
        if (rafId) return;
        rafId = requestAnimationFrame(loop);
    }

    /* ── Helpers ───────────────────────────────────── */
    function fmt(s) {
        s = Math.max(0, Math.floor(s || 0));
        const m = Math.floor(s / 60);
        const r = s % 60;
        return m + ':' + (r < 10 ? '0' : '') + r;
    }

    function setPlaying(playing) {
        btnPlay.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;';
    }

    function hideOverlay() {
        overlay.classList.add('ba-hidden');
    }

    function showOverlay(label) {
        overlay.classList.remove('ba-hidden');
        startBtn.innerHTML = '<span class="ba-play-icon">&#9654;</span> ' + (label || 'PLAY');
        overlayNote.textContent = 'audio on · ' + fmt(video.duration || 220);
    }

    async function play() {
        initAudio();
        try {
            await video.play();
        } catch (err) {
            showOverlay('PLAY');   // resets the note, so set the error afterwards
            overlayNote.textContent = 'playback blocked — press PLAY again';
            return;
        }
        state.started = true;
        hideOverlay();
        setPlaying(true);
        startLoop();
    }

    function toggle() {
        if (video.paused || video.ended) {
            if (video.ended) video.currentTime = 0;
            play();
        } else {
            video.pause();
            setPlaying(false);
        }
    }

    /* ── Events ────────────────────────────────────── */
    startBtn.addEventListener('click', play);

    btnPlay.addEventListener('click', toggle);

    video.addEventListener('loadedmetadata', () => {
        durTime.textContent = fmt(video.duration);
        computeLayout();
        // nudge to a non-black frame for the poster
        if (!state.started) {
            try { video.currentTime = 0.1; } catch (e) { /* ignore */ }
        }
    });

    video.addEventListener('loadeddata', () => {
        computeLayout();
        drawFrame();
    });

    video.addEventListener('seeked', () => {
        drawFrame();
        state.seeking = false;
    });

    video.addEventListener('play', () => { setPlaying(true); startLoop(); });
    video.addEventListener('pause', () => setPlaying(false));

    video.addEventListener('ended', () => {
        setPlaying(false);
        showOverlay('REPLAY ? ');
        overlayNote.textContent = 'that was the whole thing · 3:40 of characters';
    });

    video.addEventListener('error', () => {
        overlayNote.textContent = 'video failed to load — check badapple.mp4';
    });

    seek.addEventListener('pointerdown', () => { state.seeking = true; });
    seek.addEventListener('input', () => {
        const d = video.duration || 0;
        if (d) {
            video.currentTime = (Number(seek.value) / 1000) * d;
            curTime.textContent = fmt(video.currentTime);
        }
    });
    seek.addEventListener('pointerup', () => { state.seeking = false; });
    seek.addEventListener('change', () => { state.seeking = false; });

    densityBtns.forEach((btn) => {
        btn.addEventListener('click', () => {
            densityBtns.forEach((b) => b.classList.remove('ba-btn--on'));
            btn.classList.add('ba-btn--on');
            state.density = Number(btn.dataset.cols) || 0;
            computeLayout();
            drawFrame();
        });
    });

    btnPalette.addEventListener('click', () => {
        state.palette = (state.palette + 1) % PALETTES.length;
        btnPalette.textContent = PALETTES[state.palette].name.toUpperCase();
        drawFrame();
    });

    btnCrt.addEventListener('click', () => {
        state.crt = !state.crt;
        btnCrt.classList.toggle('ba-btn--on', state.crt);
        drawFrame();
    });

    btnFs.addEventListener('click', () => {
        if (document.fullscreenElement) {
            document.exitFullscreen();
        } else if (stage.requestFullscreen) {
            stage.requestFullscreen().catch(() => {});
        }
    });

    document.addEventListener('fullscreenchange', () => {
        requestAnimationFrame(() => { computeLayout(); drawFrame(); });
    });

    document.addEventListener('keydown', (e) => {
        const t = e.target;
        if (t && (t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
        /* range/checkbox/button inputs keep shortcuts alive (the seek slider keeps focus after a drag) */
        if (t instanceof HTMLInputElement && ['range', 'checkbox', 'radio', 'button', 'submit'].indexOf((t.type || '').toLowerCase()) === -1) return;
        const k = e.key.toLowerCase();
        if (k === ' ' || k === 'k') { e.preventDefault(); toggle(); }
        else if (k === 'p') { btnPalette.click(); }
        else if (k === 'c') { btnCrt.click(); }
        else if (k === 'f') { btnFs.click(); }
        else if (k === 'arrowright') { video.currentTime = Math.min(video.duration || 0, video.currentTime + 5); }
        else if (k === 'arrowleft') { video.currentTime = Math.max(0, video.currentTime - 5); }
    });

    let resizeTimer = 0;
    window.addEventListener('resize', () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => { computeLayout(); drawFrame(); }, 140);
    });

    /* ── Boot ──────────────────────────────────────── */
    btnPalette.textContent = PALETTES[0].name.toUpperCase();
    overlayNote.textContent = 'audio on · 3:40';

    if (video.readyState >= 1) {
        durTime.textContent = fmt(video.duration);
        computeLayout();
        drawFrame();
    }
})();
