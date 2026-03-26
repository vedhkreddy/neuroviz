/* ============================================
   NeuroViz — Diffusion Model Visualization
   Interactive forward/reverse diffusion process
   with noise schedules, score fields, and
   step-by-step denoising animation
   ============================================ */

NeuroViz.register({
    id: 'diffusion',
    name: 'Diffusion Model',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- Canvas ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;

        // ---- State ----
        let numTimesteps = 50;
        let scheduleType = 'linear'; // 'linear' or 'cosine'
        let currentStep = 0; // 0 = clean, numTimesteps = pure noise
        let direction = 'forward'; // 'forward' or 'reverse'
        let animating = false;
        let animSpeed = 1;
        let time = 0;
        let animStepAccum = 0;

        // Data points at each timestep (precomputed)
        let cleanPoints = [];
        let noisyStates = []; // array of arrays, one per timestep
        let numPoints = 120;

        // Noise schedule values
        let betas = [];
        let alphas = [];
        let alphasCumprod = [];

        // Score/noise prediction field
        let scoreField = []; // grid of predicted vectors
        let scoreFieldRes = 14;

        // Layout regions
        let mainRegion, scheduleRegion, scoreRegion, pipelineRegion, infoRegion;

        // ---- Noise Schedule ----
        function computeSchedule() {
            betas = [];
            alphas = [];
            alphasCumprod = [];

            for (let t = 0; t < numTimesteps; t++) {
                let beta;
                if (scheduleType === 'linear') {
                    beta = 0.0001 + (0.02 - 0.0001) * (t / (numTimesteps - 1));
                } else {
                    // Cosine schedule
                    const s = 0.008;
                    const f = (tt) => Math.cos(((tt / numTimesteps + s) / (1 + s)) * Math.PI / 2) ** 2;
                    const alphaBar = f(t) / f(0);
                    const alphaBarPrev = t > 0 ? f(t - 1) / f(0) : 1;
                    beta = math.clamp(1 - alphaBar / alphaBarPrev, 0, 0.999);
                }
                betas.push(beta);
                alphas.push(1 - beta);
            }

            // Cumulative product
            let prod = 1;
            for (let t = 0; t < numTimesteps; t++) {
                prod *= alphas[t];
                alphasCumprod.push(prod);
            }
        }

        // ---- Generate clean data (target distribution) ----
        function generateCleanData() {
            cleanPoints = [];
            // Two-ring distribution
            for (let i = 0; i < numPoints; i++) {
                const ring = i < numPoints * 0.6 ? 0 : 1;
                const angle = Math.random() * Math.PI * 2;
                const r = ring === 0 ? 0.5 + math.gaussianRandom() * 0.05 : 0.9 + math.gaussianRandom() * 0.05;
                cleanPoints.push({
                    x: Math.cos(angle) * r,
                    y: Math.sin(angle) * r,
                    ring: ring
                });
            }
        }

        // ---- Forward diffusion: compute noisy state at timestep t ----
        function computeNoisyState(t) {
            if (t === 0) return cleanPoints.map(p => ({ ...p }));

            const aBarT = alphasCumprod[Math.min(t - 1, alphasCumprod.length - 1)];
            const sqrtAbar = Math.sqrt(aBarT);
            const sqrtOneMinusAbar = Math.sqrt(1 - aBarT);

            return cleanPoints.map(p => ({
                x: sqrtAbar * p.x + sqrtOneMinusAbar * math.gaussianRandom(),
                y: sqrtAbar * p.y + sqrtOneMinusAbar * math.gaussianRandom(),
                ring: p.ring
            }));
        }

        // ---- Precompute all noisy states ----
        function precomputeStates() {
            noisyStates = [];
            for (let t = 0; t <= numTimesteps; t++) {
                noisyStates.push(computeNoisyState(t));
            }
        }

        // ---- Score function approximation ----
        // For visualization, we approximate the score as pointing from noisy toward clean
        function computeScoreField() {
            scoreField = [];
            const range = 1.5;
            const step = (2 * range) / (scoreFieldRes - 1);

            for (let i = 0; i < scoreFieldRes; i++) {
                scoreField[i] = [];
                for (let j = 0; j < scoreFieldRes; j++) {
                    const x = -range + i * step;
                    const y = -range + j * step;

                    // Compute "score": average direction toward nearest clean points
                    let dx = 0, dy = 0, totalW = 0;
                    for (const p of cleanPoints) {
                        const dist2 = (x - p.x) ** 2 + (y - p.y) ** 2;
                        const w = Math.exp(-dist2 * 2);
                        dx += (p.x - x) * w;
                        dy += (p.y - y) * w;
                        totalW += w;
                    }
                    if (totalW > 0.001) {
                        dx /= totalW;
                        dy /= totalW;
                    }

                    // Scale by noise level at current step
                    const noiseScale = currentStep > 0 ? Math.sqrt(1 - alphasCumprod[Math.min(currentStep - 1, alphasCumprod.length - 1)]) : 0.01;
                    const scale = noiseScale * 0.8;

                    scoreField[i][j] = { x: dx * scale, y: dy * scale };
                }
            }
        }

        // ---- Layout ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;

            const mainSize = Math.min(W * 0.52, H * 0.62);
            mainRegion = { x: 15, y: 50, w: mainSize, h: mainSize };

            const rightX = mainRegion.x + mainRegion.w + 15;
            const rightW = W - rightX - 15;

            scheduleRegion = { x: rightX, y: 20, w: rightW, h: 150 };
            scoreRegion = { x: rightX, y: 180, w: Math.min(rightW, 250), h: Math.min(250, H - 250) };
            pipelineRegion = { x: 15, y: mainRegion.y + mainRegion.h + 10, w: W - 30, h: Math.max(80, H - mainRegion.y - mainRegion.h - 20) };
            infoRegion = { x: rightX + Math.min(rightW, 250) + 10, y: 180, w: Math.max(100, rightW - Math.min(rightW, 250) - 10), h: 200 };
        }

        // ---- Drawing: Main Visualization ----
        function drawMainView() {
            const r = mainRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            const stepLabel = direction === 'forward' ? 'FORWARD (NOISING)' : 'REVERSE (DENOISING)';
            draw.text(ctx, `${stepLabel}  \u2014  t = ${currentStep} / ${numTimesteps}`, r.x + r.w / 2, r.y + 14, {
                color: direction === 'forward' ? colors.orange : colors.green, size: 10, weight: '700', mono: true, align: 'center'
            });

            const pad = 30;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2 - 8;

            function toSX(v) { return r.x + pad + ((v + 1.5) / 3) * plotW; }
            function toSY(v) { return r.y + pad + 8 + plotH - ((v + 1.5) / 3) * plotH; }

            // Grid
            ctx.strokeStyle = 'rgba(255,255,255,0.03)';
            ctx.lineWidth = 0.5;
            for (let i = 0; i <= 6; i++) {
                const x = r.x + pad + (i / 6) * plotW;
                const y = r.y + pad + 8 + (i / 6) * plotH;
                ctx.beginPath(); ctx.moveTo(x, r.y + pad + 8); ctx.lineTo(x, r.y + pad + 8 + plotH); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(r.x + pad, y); ctx.lineTo(r.x + pad + plotW, y); ctx.stroke();
            }

            // Get current points
            const points = noisyStates[math.clamp(currentStep, 0, numTimesteps)] || cleanPoints;

            // Draw score field arrows (in reverse mode)
            if (direction === 'reverse' && currentStep > 0) {
                const range = 1.5;
                const step = (2 * range) / (scoreFieldRes - 1);
                for (let i = 0; i < scoreFieldRes; i++) {
                    for (let j = 0; j < scoreFieldRes; j++) {
                        const x = -range + i * step;
                        const y = -range + j * step;
                        const s = scoreField[i] ? scoreField[i][j] : null;
                        if (!s) continue;

                        const mag = Math.sqrt(s.x * s.x + s.y * s.y);
                        if (mag < 0.01) continue;

                        const sx = toSX(x);
                        const sy = toSY(y);
                        const ex = toSX(x + s.x * 0.6);
                        const ey = toSY(y + s.y * 0.6);

                        const alpha = math.clamp(mag * 3, 0.1, 0.6);
                        const hue = math.clamp(mag * 200, 0, 120);
                        ctx.save();
                        draw.arrow(ctx, sx, sy, ex, ey, {
                            color: `hsla(${hue}, 80%, 60%, ${alpha})`,
                            width: 1,
                            headSize: 3
                        });
                        ctx.restore();
                    }
                }
            }

            // Draw data points
            for (const p of points) {
                const sx = toSX(p.x);
                const sy = toSY(p.y);
                if (sx < r.x + pad || sx > r.x + r.w - pad || sy < r.y + pad + 8 || sy > r.y + r.h - pad) continue;

                // Color based on noise level
                const noiseT = currentStep / numTimesteps;
                if (direction === 'forward') {
                    // Clean = cyan, noisy = dim white
                    const cr = Math.round(math.lerp(0, 120, noiseT));
                    const cg = Math.round(math.lerp(229, 120, noiseT));
                    const cb = Math.round(math.lerp(255, 140, noiseT));
                    const glowR = Math.max(3 - noiseT * 2, 1);
                    draw.glowCircle(ctx, sx, sy, 3, `rgb(${cr},${cg},${cb})`, 0.8 - noiseT * 0.4, glowR);
                } else {
                    // Noisy = dim, clean = green
                    const cleanT = 1 - noiseT;
                    const cr = Math.round(math.lerp(120, 0, cleanT));
                    const cg = Math.round(math.lerp(120, 230, cleanT));
                    const cb = Math.round(math.lerp(140, 118, cleanT));
                    const glowR = Math.max(1 + cleanT * 2, 1);
                    draw.glowCircle(ctx, sx, sy, 3, `rgb(${cr},${cg},${cb})`, 0.4 + cleanT * 0.5, glowR);
                }
            }

            // Animated noise particles being added (forward mode)
            if (direction === 'forward' && animating && currentStep > 0 && currentStep < numTimesteps) {
                const numParticles = 15;
                for (let i = 0; i < numParticles; i++) {
                    const angle = time * 2 + i * (Math.PI * 2 / numParticles);
                    const radius = 0.3 + Math.sin(time * 3 + i) * 0.2;
                    const px = toSX(Math.cos(angle) * radius * (currentStep / numTimesteps));
                    const py = toSY(Math.sin(angle) * radius * (currentStep / numTimesteps));
                    ctx.globalAlpha = 0.2 + Math.sin(time * 5 + i * 0.7) * 0.15;
                    draw.circle(ctx, px, py, 1.5, 'rgba(255,200,100,0.4)');
                    ctx.globalAlpha = 1;
                }
            }

            // Noise level indicator
            const noiseLevel = currentStep > 0 ? (1 - alphasCumprod[Math.min(currentStep - 1, alphasCumprod.length - 1)]) : 0;
            draw.text(ctx, `Noise: ${(noiseLevel * 100).toFixed(1)}%`, r.x + r.w - pad - 5, r.y + r.h - 8, {
                color: '#778899', size: 9, mono: true, align: 'right'
            });

            // \u03B1\u0304_t value
            const aBar = currentStep > 0 ? alphasCumprod[Math.min(currentStep - 1, alphasCumprod.length - 1)] : 1;
            draw.text(ctx, `\u03B1\u0304_t = ${aBar.toFixed(4)}`, r.x + pad + 5, r.y + r.h - 8, {
                color: '#778899', size: 9, mono: true
            });

            ctx.restore();
        }

        // ---- Drawing: Noise Schedule ----
        function drawSchedule() {
            const r = scheduleRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.85)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, `NOISE SCHEDULE (${scheduleType.toUpperCase()})`, r.x + r.w / 2, r.y + 13, {
                color: '#8899aa', size: 9, weight: '600', mono: true, align: 'center'
            });

            const pad = 30;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2 - 15;
            const baseY = r.y + pad + 15;

            // Draw axes
            ctx.strokeStyle = 'rgba(255,255,255,0.1)';
            ctx.lineWidth = 0.5;
            ctx.beginPath();
            ctx.moveTo(r.x + pad, baseY);
            ctx.lineTo(r.x + pad, baseY + plotH);
            ctx.lineTo(r.x + pad + plotW, baseY + plotH);
            ctx.stroke();

            // Labels
            draw.text(ctx, 't', r.x + pad + plotW + 8, baseY + plotH, { color: '#667', size: 8, mono: true });
            draw.text(ctx, '0', r.x + pad - 6, baseY + plotH + 8, { color: '#556', size: 7, mono: true });
            draw.text(ctx, 'T', r.x + pad + plotW, baseY + plotH + 8, { color: '#556', size: 7, mono: true, align: 'right' });
            draw.text(ctx, '1', r.x + pad - 8, baseY + 2, { color: '#556', size: 7, mono: true, align: 'right' });

            // Plot \u03B2_t (orange)
            ctx.beginPath();
            ctx.strokeStyle = colors.orange;
            ctx.lineWidth = 1.5;
            for (let t = 0; t < numTimesteps; t++) {
                const x = r.x + pad + (t / (numTimesteps - 1)) * plotW;
                const y = baseY + plotH - betas[t] * plotH * 20; // Scale for visibility
                if (t === 0) ctx.moveTo(x, math.clamp(y, baseY, baseY + plotH));
                else ctx.lineTo(x, math.clamp(y, baseY, baseY + plotH));
            }
            ctx.stroke();

            // Plot \u03B1\u0304_t (cyan)
            ctx.beginPath();
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 1.5;
            for (let t = 0; t < numTimesteps; t++) {
                const x = r.x + pad + (t / (numTimesteps - 1)) * plotW;
                const y = baseY + plotH - alphasCumprod[t] * plotH;
                if (t === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();

            // Plot \u03B1_t (green, dashed)
            ctx.beginPath();
            ctx.strokeStyle = colors.green;
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 3]);
            for (let t = 0; t < numTimesteps; t++) {
                const x = r.x + pad + (t / (numTimesteps - 1)) * plotW;
                const y = baseY + plotH - alphas[t] * plotH;
                if (t === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
            ctx.setLineDash([]);

            // Current timestep indicator
            const curX = r.x + pad + (currentStep / numTimesteps) * plotW;
            ctx.strokeStyle = colors.yellow;
            ctx.lineWidth = 1;
            ctx.globalAlpha = 0.6;
            ctx.beginPath();
            ctx.moveTo(curX, baseY);
            ctx.lineTo(curX, baseY + plotH);
            ctx.stroke();
            ctx.globalAlpha = 1;
            draw.glowCircle(ctx, curX, baseY + plotH, 3, colors.yellow, 1.0, 5);

            // Legend
            const legX = r.x + pad + 5;
            const legY = baseY + 4;
            ctx.fillStyle = colors.orange; ctx.fillRect(legX, legY, 12, 2);
            draw.text(ctx, '\u03B2_t', legX + 16, legY + 3, { color: colors.orange, size: 7, mono: true });
            ctx.fillStyle = colors.cyan; ctx.fillRect(legX + 40, legY, 12, 2);
            draw.text(ctx, '\u03B1\u0304_t', legX + 56, legY + 3, { color: colors.cyan, size: 7, mono: true });
            ctx.fillStyle = colors.green; ctx.fillRect(legX + 80, legY, 12, 2);
            draw.text(ctx, '\u03B1_t', legX + 96, legY + 3, { color: colors.green, size: 7, mono: true });

            ctx.restore();
        }

        // ---- Drawing: Score / Vector Field ----
        function drawScoreField() {
            const r = scoreRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.85)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, 'PREDICTED NOISE / SCORE FIELD', r.x + r.w / 2, r.y + 13, {
                color: '#8899aa', size: 8, weight: '600', mono: true, align: 'center'
            });

            const pad = 20;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2 - 12;
            const range = 1.5;
            const step = (2 * range) / (scoreFieldRes - 1);

            function toSX(v) { return r.x + pad + ((v + range) / (2 * range)) * plotW; }
            function toSY(v) { return r.y + pad + 12 + plotH - ((v + range) / (2 * range)) * plotH; }

            // Draw vectors
            for (let i = 0; i < scoreFieldRes; i++) {
                for (let j = 0; j < scoreFieldRes; j++) {
                    const x = -range + i * step;
                    const y = -range + j * step;
                    const s = scoreField[i] ? scoreField[i][j] : null;
                    if (!s) continue;

                    const mag = Math.sqrt(s.x * s.x + s.y * s.y);
                    if (mag < 0.005) continue;

                    const sx = toSX(x);
                    const sy = toSY(y);
                    // Normalize and scale for display
                    const normMag = math.clamp(mag, 0, 1);
                    const displayLen = normMag * (plotW / scoreFieldRes) * 0.9;
                    const nx = s.x / mag;
                    const ny = s.y / mag;
                    const ex = sx + nx * displayLen;
                    const ey = sy - ny * displayLen;

                    // Color by magnitude
                    const hue = math.clamp(120 - mag * 200, 0, 120);
                    const alpha = math.clamp(mag * 4, 0.15, 0.8);

                    draw.arrow(ctx, sx, sy, ex, ey, {
                        color: `hsla(${hue}, 80%, 60%, ${alpha})`,
                        width: 1.2,
                        headSize: 2.5
                    });
                }
            }

            // Overlay clean data as small dots
            for (const p of cleanPoints) {
                const sx = toSX(p.x);
                const sy = toSY(p.y);
                if (sx >= r.x + pad && sx <= r.x + r.w - pad && sy >= r.y + pad + 12 && sy <= r.y + r.h - pad) {
                    ctx.fillStyle = 'rgba(0,229,255,0.15)';
                    ctx.beginPath();
                    ctx.arc(sx, sy, 1.5, 0, Math.PI * 2);
                    ctx.fill();
                }
            }

            draw.text(ctx, currentStep > 0 ? `Noise at t=${currentStep}` : 'Clean data (t=0)', r.x + r.w / 2, r.y + r.h - 5, {
                color: '#667', size: 7, mono: true, align: 'center'
            });

            ctx.restore();
        }

        // ---- Drawing: Full Pipeline ----
        function drawPipeline() {
            const r = pipelineRegion;
            if (r.h < 30) return;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.7)', 'rgba(255,255,255,0.04)');

            draw.text(ctx, 'DIFFUSION PIPELINE', r.x + r.w / 2, r.y + 12, {
                color: '#8899aa', size: 8, weight: '600', mono: true, align: 'center'
            });

            // Show snapshots at key timesteps
            const snapshots = [0, Math.floor(numTimesteps * 0.25), Math.floor(numTimesteps * 0.5), Math.floor(numTimesteps * 0.75), numTimesteps];
            const snapW = Math.min(70, (r.w - 80) / snapshots.length);
            const snapH = Math.min(snapW, r.h - 30);
            const totalW = snapshots.length * (snapW + 12) - 12;
            const startX = r.x + (r.w - totalW) / 2;
            const snapY = r.y + 22;

            for (let s = 0; s < snapshots.length; s++) {
                const t = snapshots[s];
                const sx = startX + s * (snapW + 12);
                const points = noisyStates[t] || cleanPoints;

                // Mini scatter plot
                draw.roundRect(ctx, sx, snapY, snapW, snapH, 4, 'rgba(10,10,20,0.8)', 'rgba(255,255,255,0.05)');

                // Highlight current step's nearest snapshot
                if (Math.abs(t - currentStep) <= numTimesteps * 0.13) {
                    ctx.strokeStyle = colors.yellow;
                    ctx.lineWidth = 1.5;
                    ctx.strokeRect(sx - 1, snapY - 1, snapW + 2, snapH + 2);
                }

                // Draw points
                for (let i = 0; i < Math.min(points.length, 40); i++) {
                    const p = points[i * 3] || points[i];
                    const px = sx + ((p.x + 1.5) / 3) * snapW;
                    const py = snapY + snapH - ((p.y + 1.5) / 3) * snapH;
                    if (px >= sx && px <= sx + snapW && py >= snapY && py <= snapY + snapH) {
                        const noiseT = t / numTimesteps;
                        const cr = Math.round(math.lerp(0, 100, noiseT));
                        const cg = Math.round(math.lerp(229, 100, noiseT));
                        const cb = Math.round(math.lerp(255, 120, noiseT));
                        ctx.fillStyle = `rgba(${cr},${cg},${cb},${0.8 - noiseT * 0.4})`;
                        ctx.beginPath();
                        ctx.arc(px, py, 1.5, 0, Math.PI * 2);
                        ctx.fill();
                    }
                }

                // Label
                draw.text(ctx, `t=${t}`, sx + snapW / 2, snapY + snapH + 9, {
                    color: '#667', size: 7, mono: true, align: 'center'
                });

                // Arrow between snapshots
                if (s < snapshots.length - 1) {
                    const arrowColor = direction === 'forward' ? colors.orange : colors.green;
                    const arrowDir = direction === 'forward' ? 1 : -1;
                    const ax = sx + snapW + 2;
                    const ay = snapY + snapH / 2;
                    draw.arrow(ctx, ax, ay, ax + 8 * arrowDir, ay, {
                        color: arrowColor, width: 1, headSize: 3
                    });
                }
            }

            // Direction labels
            if (direction === 'forward') {
                draw.text(ctx, 'Clean \u2192 Noise', r.x + r.w / 2, snapY + snapH + 20, {
                    color: colors.orange, size: 8, mono: true, align: 'center'
                });
            } else {
                draw.text(ctx, 'Noise \u2192 Clean', r.x + r.w / 2, snapY + snapH + 20, {
                    color: colors.green, size: 8, mono: true, align: 'center'
                });
            }

            ctx.restore();
        }

        // ---- Main Render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            drawMainView();
            drawSchedule();
            drawScoreField();
            drawPipeline();

            // Animation logic
            if (animating) {
                animStepAccum += 0.02 * animSpeed;
                if (animStepAccum >= 1) {
                    animStepAccum = 0;
                    if (direction === 'forward') {
                        currentStep = Math.min(currentStep + 1, numTimesteps);
                        if (currentStep >= numTimesteps) {
                            animating = false;
                            playback._setPlaying(false);
                        }
                    } else {
                        currentStep = Math.max(currentStep - 1, 0);
                        if (currentStep <= 0) {
                            animating = false;
                            playback._setPlaying(false);
                        }
                    }
                    computeScoreField();
                    stepSlider._setValue(currentStep);
                }
            }
        }

        // ---- Mouse interaction for schedule hover ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const sr = scheduleRegion;
            const pad = 30;
            if (mx >= sr.x + pad && mx <= sr.x + sr.w - pad &&
                my >= sr.y + pad + 15 && my <= sr.y + sr.h - pad) {
                const plotW = sr.w - pad * 2;
                const t = Math.round(((mx - sr.x - pad) / plotW) * (numTimesteps - 1));
                if (t >= 0 && t < numTimesteps) {
                    tooltip.show(e.clientX, e.clientY, `Timestep t=${t}`,
                        `\\beta_t = ${betas[t].toFixed(5)},\\; \\bar{\\alpha}_t = ${alphasCumprod[t].toFixed(4)},\\; \\alpha_t = ${alphas[t].toFixed(5)}`
                    );
                    return;
                }
            }
            tooltip.hide();
        });

        // ---- Controls ----
        const schedSection = ui.section('Noise Schedule');
        const schedSelect = ui.select('Schedule', {
            options: [
                { value: 'linear', label: 'Linear' },
                { value: 'cosine', label: 'Cosine' }
            ],
            value: scheduleType,
            onChange: v => {
                scheduleType = v;
                computeSchedule();
                precomputeStates();
                computeScoreField();
            }
        });
        const tsSlider = ui.slider('Timesteps', {
            min: 10, max: 200, value: numTimesteps, step: 10,
            onChange: v => {
                numTimesteps = v;
                currentStep = math.clamp(currentStep, 0, numTimesteps);
                computeSchedule();
                precomputeStates();
                computeScoreField();
                stepSlider._setValue(currentStep);
            }
        });
        schedSection.append(schedSelect, tsSlider);

        const navSection = ui.section('Navigation');
        const stepSlider = ui.slider('Current Step', {
            min: 0, max: numTimesteps, value: currentStep, step: 1,
            onChange: v => {
                currentStep = v;
                computeScoreField();
            }
        });
        const dirSelect = ui.select('Direction', {
            options: [
                { value: 'forward', label: 'Forward (Noising)' },
                { value: 'reverse', label: 'Reverse (Denoising)' }
            ],
            value: direction,
            onChange: v => {
                direction = v;
                if (v === 'forward') currentStep = 0;
                else currentStep = numTimesteps;
                stepSlider._setValue(currentStep);
                computeScoreField();
            }
        });
        const speedSlider = ui.slider('Speed', {
            min: 0.5, max: 5, value: animSpeed, step: 0.5,
            onChange: v => { animSpeed = v; }
        });
        navSection.append(stepSlider, dirSelect, speedSlider);

        const trainSection = ui.section('Animation');
        const playback = ui.playback({
            onPlay: () => { animating = true; },
            onPause: () => { animating = false; },
            onStep: () => {
                if (direction === 'forward') {
                    currentStep = Math.min(currentStep + 1, numTimesteps);
                } else {
                    currentStep = Math.max(currentStep - 1, 0);
                }
                stepSlider._setValue(currentStep);
                computeScoreField();
            },
            onReset: () => {
                animating = false;
                playback._setPlaying(false);
                if (direction === 'forward') currentStep = 0;
                else currentStep = numTimesteps;
                stepSlider._setValue(currentStep);
                precomputeStates();
                computeScoreField();
            }
        });
        trainSection.append(playback);

        controls.append(schedSection, navSection, trainSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Diffusion Models</strong> learn to generate data by reversing a gradual noising process. Starting from pure noise, the model iteratively denoises to produce clean data, guided by a learned score function.',
            [
                {
                    title: 'Forward Process (Noising)',
                    content: 'The forward process gradually adds Gaussian noise to data over T timesteps, following a fixed noise schedule. At t=T, the data becomes indistinguishable from pure Gaussian noise.'
                },
                {
                    title: 'Reverse Process (Denoising)',
                    list: [
                        'A neural network learns to predict the noise added at each step',
                        'Starting from pure noise, the model iteratively removes predicted noise',
                        'Each step recovers a slightly cleaner version of the data',
                        'The predicted noise vectors form a "score field" pointing toward clean data'
                    ]
                },
                {
                    title: 'Noise Schedule',
                    content: 'The noise schedule (\u03B2_t) controls how much noise is added at each step. Linear schedules add noise uniformly; cosine schedules preserve more information in early steps, leading to better results.'
                },
                {
                    title: 'Score Matching',
                    content: 'The model learns the score function \u2207_x log p(x_t), which points toward higher-probability regions. This is equivalent to predicting the noise \u03B5 that was added.'
                },
                {
                    title: 'Comparison to GANs/VAEs',
                    list: [
                        'More stable training than GANs (no adversarial dynamics)',
                        'Higher quality outputs than VAEs',
                        'Slower sampling (requires many denoising steps)',
                        'Foundation of DALL-E 2, Stable Diffusion, Midjourney'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Switch between forward/reverse to see noising and denoising',
                        'Use the step slider to scrub through the diffusion process',
                        'Compare linear vs cosine noise schedules',
                        'Hover over the schedule chart to see exact values at each timestep',
                        'Watch the score field arrows guide points back to the clean distribution'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Forward Process',
            'q(x_t | x_{t-1}) = \\mathcal{N}(x_t; \\sqrt{1-\\beta_t}\\, x_{t-1},\\; \\beta_t \\mathbf{I})',
            'Each step adds a small amount of Gaussian noise controlled by \u03B2_t.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Closed-Form Noising',
            'q(x_t | x_0) = \\mathcal{N}(x_t; \\sqrt{\\bar{\\alpha}_t}\\, x_0,\\; (1-\\bar{\\alpha}_t) \\mathbf{I})',
            'We can jump directly to any timestep: x_t = \u221A\u03B1\u0304_t x_0 + \u221A(1-\u03B1\u0304_t) \u03B5, where \u03B1\u0304_t = \u220F \u03B1_s.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Reverse Process',
            'p_\\theta(x_{t-1} | x_t) = \\mathcal{N}(x_{t-1}; \\mu_\\theta(x_t, t),\\; \\sigma_t^2 \\mathbf{I})',
            'The model learns to reverse each noising step. The mean \u03BC_\u03B8 is parameterized via noise prediction.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Training Objective (Simplified)',
            '\\mathcal{L} = \\mathbb{E}_{t, x_0, \\epsilon} \\left[ \\| \\epsilon - \\epsilon_\\theta(x_t, t) \\|^2 \\right]',
            'The model simply learns to predict the noise \u03B5 that was added to get from x_0 to x_t.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Noise Schedule',
            '\\bar{\\alpha}_t = \\prod_{s=1}^{t} \\alpha_s = \\prod_{s=1}^{t} (1 - \\beta_s)',
            'The cumulative product \u03B1\u0304_t determines the total noise level at timestep t.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Score Function Connection',
            '\\nabla_{x_t} \\log p(x_t) \\approx -\\frac{\\epsilon_\\theta(x_t, t)}{\\sqrt{1-\\bar{\\alpha}_t}}',
            'The predicted noise is proportional to the score function, connecting diffusion to score-based models.'
        ));

        // ---- Init ----
        computeSchedule();
        generateCleanData();
        precomputeStates();
        computeScoreField();
        doResize();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },
    resize() {}
});
