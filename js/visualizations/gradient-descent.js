/* ============================================
   NeuroViz — Gradient Descent Visualization
   Interactive optimizer race with contour plots,
   multiple optimizers, and learning rate effects
   ============================================ */

NeuroViz.register({
    id: 'gradient-descent',
    name: 'Gradient Descent',
    category: 'core-concepts',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        // Loss function
        let lossFnName = 'quadratic';
        let learningRate = 0.01;
        let momentum = 0.9;
        let beta1 = 0.9, beta2 = 0.999;
        let speed = 1;
        let running = false;
        let showAllOptimizers = false;
        let showGradientField = true;
        let activeOptimizer = 'adam';

        // Contour range
        const xRange = [-2, 2];
        const yRange = [-2, 2];

        // Optimizers state
        let optimizers = {};

        // ---- Loss Functions and Gradients ----
        const lossFunctions = {
            quadratic: {
                name: 'Quadratic Bowl',
                fn: (x, y) => 0.5 * (x * x + 5 * y * y),
                grad: (x, y) => [x, 5 * y],
                minima: [{ x: 0, y: 0 }],
                range: [-2, 2]
            },
            rosenbrock: {
                name: 'Rosenbrock',
                fn: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
                grad: (x, y) => [
                    -2 * (1 - x) + 200 * (y - x * x) * (-2 * x),
                    200 * (y - x * x)
                ],
                minima: [{ x: 1, y: 1 }],
                range: [-2, 2]
            },
            beale: {
                name: 'Beale',
                fn: (x, y) => (1.5 - x + x * y) ** 2 + (2.25 - x + x * y * y) ** 2 + (2.625 - x + x * y * y * y) ** 2,
                grad: (x, y) => {
                    const a = 1.5 - x + x * y;
                    const b = 2.25 - x + x * y * y;
                    const c = 2.625 - x + x * y * y * y;
                    return [
                        2 * a * (-1 + y) + 2 * b * (-1 + y * y) + 2 * c * (-1 + y * y * y),
                        2 * a * x + 2 * b * (2 * x * y) + 2 * c * (3 * x * y * y)
                    ];
                },
                minima: [{ x: 3, y: 0.5 }],
                range: [-2, 2]
            },
            himmelblau: {
                name: 'Himmelblau',
                fn: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
                grad: (x, y) => [
                    4 * x * (x * x + y - 11) + 2 * (x + y * y - 7),
                    2 * (x * x + y - 11) + 4 * y * (x + y * y - 7)
                ],
                minima: [
                    { x: 3, y: 2 }, { x: -2.805, y: 3.131 },
                    { x: -3.779, y: -3.283 }, { x: 3.584, y: -1.848 }
                ],
                range: [-5, 5]
            },
            saddle: {
                name: 'Saddle Point',
                fn: (x, y) => x * x - y * y + 0.5 * x * x * x * x + 0.5 * y * y * y * y,
                grad: (x, y) => [2 * x + 2 * x * x * x, -2 * y + 2 * y * y * y],
                minima: [{ x: 0, y: 1 }, { x: 0, y: -1 }],
                range: [-2, 2]
            }
        };

        function getLossFn() { return lossFunctions[lossFnName]; }

        // ---- Optimizer Implementations ----
        function createOptimizer(type, x0, y0) {
            const opt = {
                type,
                x: x0, y: y0,
                path: [{ x: x0, y: y0 }],
                vx: 0, vy: 0,         // velocity (momentum)
                mx: 0, my: 0,         // first moment (Adam)
                vvx: 0, vvy: 0,       // second moment (Adam/RMSprop)
                sx: 0, sy: 0,         // cache (RMSprop)
                t: 0,                 // timestep
                converged: false,
                color: {
                    'sgd': colors.cyan,
                    'momentum': colors.magenta,
                    'rmsprop': colors.yellow,
                    'adam': colors.green
                }[type] || colors.cyan,
                label: {
                    'sgd': 'SGD',
                    'momentum': 'Momentum',
                    'rmsprop': 'RMSprop',
                    'adam': 'Adam'
                }[type] || 'SGD'
            };
            return opt;
        }

        function stepOptimizer(opt) {
            if (opt.converged) return;
            const loss = getLossFn();
            const [gx, gy] = loss.grad(opt.x, opt.y);

            // Clip gradients
            const gNorm = Math.sqrt(gx * gx + gy * gy);
            const maxGrad = 100;
            let cgx = gx, cgy = gy;
            if (gNorm > maxGrad) {
                cgx = gx / gNorm * maxGrad;
                cgy = gy / gNorm * maxGrad;
            }

            opt.t++;
            const lr = learningRate;
            const eps = 1e-8;

            switch (opt.type) {
                case 'sgd': {
                    opt.x -= lr * cgx;
                    opt.y -= lr * cgy;
                    break;
                }
                case 'momentum': {
                    opt.vx = momentum * opt.vx - lr * cgx;
                    opt.vy = momentum * opt.vy - lr * cgy;
                    opt.x += opt.vx;
                    opt.y += opt.vy;
                    break;
                }
                case 'rmsprop': {
                    opt.sx = 0.9 * opt.sx + 0.1 * cgx * cgx;
                    opt.sy = 0.9 * opt.sy + 0.1 * cgy * cgy;
                    opt.x -= lr * cgx / (Math.sqrt(opt.sx) + eps);
                    opt.y -= lr * cgy / (Math.sqrt(opt.sy) + eps);
                    break;
                }
                case 'adam': {
                    opt.mx = beta1 * opt.mx + (1 - beta1) * cgx;
                    opt.my = beta1 * opt.my + (1 - beta1) * cgy;
                    opt.vvx = beta2 * opt.vvx + (1 - beta2) * cgx * cgx;
                    opt.vvy = beta2 * opt.vvy + (1 - beta2) * cgy * cgy;
                    // Bias correction
                    const mxHat = opt.mx / (1 - Math.pow(beta1, opt.t));
                    const myHat = opt.my / (1 - Math.pow(beta1, opt.t));
                    const vxHat = opt.vvx / (1 - Math.pow(beta2, opt.t));
                    const vyHat = opt.vvy / (1 - Math.pow(beta2, opt.t));
                    opt.x -= lr * mxHat / (Math.sqrt(vxHat) + eps);
                    opt.y -= lr * myHat / (Math.sqrt(vyHat) + eps);
                    break;
                }
            }

            // Clamp to range
            const r = getLossFn().range;
            opt.x = math.clamp(opt.x, r[0], r[1]);
            opt.y = math.clamp(opt.y, r[0], r[1]);

            opt.path.push({ x: opt.x, y: opt.y });

            // Check convergence
            if (gNorm < 0.001 && opt.path.length > 5) {
                opt.converged = true;
            }

            // Limit trail length
            if (opt.path.length > 500) {
                opt.path = opt.path.slice(-500);
            }
        }

        function initOptimizers(x0, y0) {
            if (x0 === undefined) x0 = -1.5;
            if (y0 === undefined) y0 = 1.5;

            optimizers = {
                sgd: createOptimizer('sgd', x0, y0),
                momentum: createOptimizer('momentum', x0, y0),
                rmsprop: createOptimizer('rmsprop', x0, y0),
                adam: createOptimizer('adam', x0, y0)
            };
        }

        function getActiveOptimizers() {
            if (showAllOptimizers) return Object.values(optimizers);
            return optimizers[activeOptimizer] ? [optimizers[activeOptimizer]] : [];
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            const r = getLossFn().range;
            tf = createTransform(W, H, { xRange: r, yRange: r, padding: 50 });
        }

        // ---- Contour Cache ----
        let contourCache = null;
        let contourCacheFn = '';
        let contourImageData = null;

        function buildContourCache() {
            if (contourCacheFn === lossFnName && contourCache) return;
            contourCacheFn = lossFnName;

            const loss = getLossFn();
            const res = 200;
            const r = loss.range;
            contourCache = new Float64Array(res * res);
            let minVal = Infinity, maxVal = -Infinity;

            for (let i = 0; i < res; i++) {
                for (let j = 0; j < res; j++) {
                    const x = r[0] + (i / (res - 1)) * (r[1] - r[0]);
                    const y = r[0] + (j / (res - 1)) * (r[1] - r[0]);
                    let val = loss.fn(x, y);
                    // Log scale for better visualization of some functions
                    val = Math.log(1 + val);
                    contourCache[j * res + i] = val;
                    if (val < minVal) minVal = val;
                    if (val > maxVal) maxVal = val;
                }
            }

            // Build image data
            const canvas2 = document.createElement('canvas');
            canvas2.width = res;
            canvas2.height = res;
            const ctx2 = canvas2.getContext('2d');
            contourImageData = ctx2.createImageData(res, res);
            const data = contourImageData.data;

            for (let i = 0; i < res; i++) {
                for (let j = 0; j < res; j++) {
                    const val = contourCache[j * res + i];
                    const t = (val - minVal) / (maxVal - minVal + 1e-10);

                    // Cool-to-warm colormap
                    let r_, g_, b_;
                    if (t < 0.25) {
                        const s = t / 0.25;
                        r_ = Math.round(math.lerp(4, 20, s));
                        g_ = Math.round(math.lerp(4, 60, s));
                        b_ = Math.round(math.lerp(30, 140, s));
                    } else if (t < 0.5) {
                        const s = (t - 0.25) / 0.25;
                        r_ = Math.round(math.lerp(20, 0, s));
                        g_ = Math.round(math.lerp(60, 180, s));
                        b_ = Math.round(math.lerp(140, 80, s));
                    } else if (t < 0.75) {
                        const s = (t - 0.5) / 0.25;
                        r_ = Math.round(math.lerp(0, 220, s));
                        g_ = Math.round(math.lerp(180, 180, s));
                        b_ = Math.round(math.lerp(80, 0, s));
                    } else {
                        const s = (t - 0.75) / 0.25;
                        r_ = Math.round(math.lerp(220, 255, s));
                        g_ = Math.round(math.lerp(180, 60, s));
                        b_ = Math.round(math.lerp(0, 30, s));
                    }

                    const idx = (j * res + i) * 4;
                    data[idx] = r_;
                    data[idx + 1] = g_;
                    data[idx + 2] = b_;
                    data[idx + 3] = 180;
                }
            }

            // Store as a canvas
            ctx2.putImageData(contourImageData, 0, 0);
            contourCache = canvas2;
        }

        // ---- Drawing: Contour Plot ----
        function drawContourPlot() {
            buildContourCache();

            if (contourCache instanceof HTMLCanvasElement) {
                ctx.drawImage(contourCache, tf.padding, tf.padding, tf.plotW, tf.plotH);
            }

            // Draw contour lines
            const loss = getLossFn();
            const r = loss.range;
            const res = 60;
            let maxVal = 0;
            const grid = [];

            for (let j = 0; j < res; j++) {
                grid[j] = [];
                for (let i = 0; i < res; i++) {
                    const x = r[0] + (i / (res - 1)) * (r[1] - r[0]);
                    const y = r[0] + (j / (res - 1)) * (r[1] - r[0]);
                    const val = Math.log(1 + loss.fn(x, y));
                    grid[j][i] = val;
                    if (val > maxVal) maxVal = val;
                }
            }

            // Simple marching-squares contour lines
            const numLevels = 15;
            ctx.save();
            ctx.strokeStyle = 'rgba(255,255,255,0.12)';
            ctx.lineWidth = 0.5;

            for (let level = 1; level < numLevels; level++) {
                const threshold = (level / numLevels) * maxVal;
                for (let j = 0; j < res - 1; j++) {
                    for (let i = 0; i < res - 1; i++) {
                        const v00 = grid[j][i] >= threshold;
                        const v10 = grid[j][i + 1] >= threshold;
                        const v01 = grid[j + 1][i] >= threshold;
                        const v11 = grid[j + 1][i + 1] >= threshold;
                        const code = (v00 ? 8 : 0) | (v10 ? 4 : 0) | (v11 ? 2 : 0) | (v01 ? 1 : 0);

                        if (code === 0 || code === 15) continue;

                        const sx = tf.padding + (i / (res - 1)) * tf.plotW;
                        const sy = tf.padding + (j / (res - 1)) * tf.plotH;
                        const sw = tf.plotW / (res - 1);
                        const sh = tf.plotH / (res - 1);

                        // Simple interpolation for cell edges
                        const getT = (a, b) => (threshold - a) / (b - a + 1e-10);

                        const top = sx + getT(grid[j][i], grid[j][i + 1]) * sw;
                        const bottom = sx + getT(grid[j + 1][i], grid[j + 1][i + 1]) * sw;
                        const left = sy + getT(grid[j][i], grid[j + 1][i]) * sh;
                        const right = sy + getT(grid[j][i + 1], grid[j + 1][i + 1]) * sh;

                        ctx.beginPath();
                        if (code === 1 || code === 14) { ctx.moveTo(sx, left); ctx.lineTo(bottom, sy + sh); }
                        else if (code === 2 || code === 13) { ctx.moveTo(bottom, sy + sh); ctx.lineTo(sx + sw, right); }
                        else if (code === 3 || code === 12) { ctx.moveTo(sx, left); ctx.lineTo(sx + sw, right); }
                        else if (code === 4 || code === 11) { ctx.moveTo(top, sy); ctx.lineTo(sx + sw, right); }
                        else if (code === 5) {
                            ctx.moveTo(top, sy); ctx.lineTo(sx, left);
                            ctx.moveTo(bottom, sy + sh); ctx.lineTo(sx + sw, right);
                        }
                        else if (code === 6 || code === 9) { ctx.moveTo(top, sy); ctx.lineTo(bottom, sy + sh); }
                        else if (code === 7 || code === 8) { ctx.moveTo(top, sy); ctx.lineTo(sx, left); }
                        else if (code === 10) {
                            ctx.moveTo(top, sy); ctx.lineTo(sx + sw, right);
                            ctx.moveTo(sx, left); ctx.lineTo(bottom, sy + sh);
                        }
                        ctx.stroke();
                    }
                }
            }
            ctx.restore();

            // Draw minima
            for (const m of loss.minima) {
                if (m.x >= r[0] && m.x <= r[1] && m.y >= r[0] && m.y <= r[1]) {
                    const sx = tf.toScreenX(m.x);
                    const sy = tf.toScreenY(m.y);

                    // Star/target marker
                    const pulse = 0.7 + Math.sin(Date.now() * 0.004) * 0.3;
                    ctx.beginPath();
                    ctx.arc(sx, sy, 8, 0, Math.PI * 2);
                    ctx.strokeStyle = `rgba(255,255,255,${pulse * 0.6})`;
                    ctx.lineWidth = 1.5;
                    ctx.stroke();

                    ctx.beginPath();
                    ctx.arc(sx, sy, 3, 0, Math.PI * 2);
                    ctx.fillStyle = `rgba(255,255,255,${pulse})`;
                    ctx.fill();
                }
            }
        }

        // ---- Drawing: Gradient Field ----
        function drawGradientField() {
            if (!showGradientField) return;

            const loss = getLossFn();
            const r = loss.range;
            const gridSize = 12;
            const step = (r[1] - r[0]) / gridSize;

            for (let i = 0; i <= gridSize; i++) {
                for (let j = 0; j <= gridSize; j++) {
                    const x = r[0] + i * step;
                    const y = r[0] + j * step;
                    const [gx, gy] = loss.grad(x, y);

                    const gNorm = Math.sqrt(gx * gx + gy * gy);
                    if (gNorm < 0.001) continue;

                    const sx = tf.toScreenX(x);
                    const sy = tf.toScreenY(y);

                    // Normalize and scale arrow length
                    const maxLen = 15;
                    const len = Math.min(maxLen, Math.log(1 + gNorm) * 5);
                    const nx = -gx / gNorm * len;  // negative gradient direction
                    const ny = gy / gNorm * len;    // flip y for screen coords

                    const alpha = math.clamp(0.15 + gNorm * 0.02, 0.1, 0.35);

                    ctx.beginPath();
                    ctx.moveTo(sx, sy);
                    ctx.lineTo(sx + nx, sy + ny);
                    ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
                    ctx.lineWidth = 1;
                    ctx.stroke();

                    // Arrowhead
                    const headLen = 3;
                    const angle = Math.atan2(ny, nx);
                    ctx.beginPath();
                    ctx.moveTo(sx + nx, sy + ny);
                    ctx.lineTo(sx + nx - headLen * Math.cos(angle - 0.5), sy + ny - headLen * Math.sin(angle - 0.5));
                    ctx.moveTo(sx + nx, sy + ny);
                    ctx.lineTo(sx + nx - headLen * Math.cos(angle + 0.5), sy + ny - headLen * Math.sin(angle + 0.5));
                    ctx.stroke();
                }
            }
        }

        // ---- Drawing: Optimizer Paths ----
        function drawOptimizerPaths(timestamp) {
            const active = getActiveOptimizers();

            for (const opt of active) {
                if (opt.path.length < 2) continue;

                // Draw trail with glow
                ctx.beginPath();
                for (let i = 0; i < opt.path.length; i++) {
                    const p = opt.path[i];
                    const sx = tf.toScreenX(p.x);
                    const sy = tf.toScreenY(p.y);
                    if (i === 0) ctx.moveTo(sx, sy);
                    else ctx.lineTo(sx, sy);
                }
                // Glow
                ctx.strokeStyle = opt.color + '30';
                ctx.lineWidth = 6;
                ctx.stroke();
                // Main line
                ctx.strokeStyle = opt.color + 'CC';
                ctx.lineWidth = 2;
                ctx.stroke();

                // Draw step dots (fading)
                const maxDots = Math.min(opt.path.length, 30);
                for (let i = Math.max(0, opt.path.length - maxDots); i < opt.path.length; i++) {
                    const p = opt.path[i];
                    const sx = tf.toScreenX(p.x);
                    const sy = tf.toScreenY(p.y);
                    const age = (opt.path.length - 1 - i) / maxDots;
                    const alpha = 1 - age * 0.8;
                    const r = math.lerp(4, 1.5, age);

                    ctx.beginPath();
                    ctx.arc(sx, sy, r, 0, Math.PI * 2);
                    ctx.fillStyle = opt.color + Math.round(alpha * 255).toString(16).padStart(2, '0');
                    ctx.fill();
                }

                // Current position with glow
                const curr = opt.path[opt.path.length - 1];
                const csx = tf.toScreenX(curr.x);
                const csy = tf.toScreenY(curr.y);

                const glowSize = 15 + Math.sin(timestamp * 0.005) * 3;
                const grad = ctx.createRadialGradient(csx, csy, 0, csx, csy, glowSize);
                grad.addColorStop(0, opt.color + '80');
                grad.addColorStop(1, opt.color + '00');
                ctx.beginPath();
                ctx.arc(csx, csy, glowSize, 0, Math.PI * 2);
                ctx.fillStyle = grad;
                ctx.fill();

                ctx.beginPath();
                ctx.arc(csx, csy, 5, 0, Math.PI * 2);
                ctx.fillStyle = opt.color;
                ctx.fill();
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1.5;
                ctx.stroke();

                // Label
                draw.text(ctx, opt.label, csx + 12, csy - 12, {
                    color: opt.color, size: 10, mono: true, weight: '700'
                });

                // Show velocity vector for momentum
                if (opt.type === 'momentum' && (Math.abs(opt.vx) > 0.001 || Math.abs(opt.vy) > 0.001)) {
                    const vScale = 50;
                    const vex = csx + (-opt.vx) * vScale;
                    const vey = csy + opt.vy * vScale;
                    ctx.beginPath();
                    ctx.setLineDash([3, 3]);
                    ctx.moveTo(csx, csy);
                    ctx.lineTo(vex, vey);
                    ctx.strokeStyle = opt.color + '60';
                    ctx.lineWidth = 1.5;
                    ctx.stroke();
                    ctx.setLineDash([]);

                    draw.text(ctx, 'v', vex + 5, vey - 5, {
                        color: opt.color + '80', size: 8, mono: true
                    });
                }

                // Convergence marker
                if (opt.converged) {
                    ctx.beginPath();
                    ctx.arc(csx, csy, 12, 0, Math.PI * 2);
                    ctx.strokeStyle = colors.green + '80';
                    ctx.lineWidth = 2;
                    ctx.stroke();
                }
            }
        }

        // ---- Drawing: 1D Cross-Section ----
        function draw1DCrossSection() {
            const active = getActiveOptimizers();
            if (active.length === 0) return;
            const opt = active[0];
            if (opt.path.length < 1) return;

            const chartW = 180, chartH = 100;
            const chartX = W - chartW - 15;
            const chartY = H - chartH - 15;
            const pad = 20;

            draw.roundRect(ctx, chartX, chartY, chartW, chartH, 8, 'rgba(6,6,15,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, '1D LOSS PROFILE', chartX + chartW / 2, chartY + 12, {
                color: 'rgba(255,255,255,0.5)', size: 8, mono: true, weight: '600'
            });

            const loss = getLossFn();
            const [gx, gy] = loss.grad(opt.x, opt.y);
            const gNorm = Math.sqrt(gx * gx + gy * gy);
            if (gNorm < 1e-6) return;

            // Sample along gradient direction
            const dirX = -gx / gNorm;
            const dirY = -gy / gNorm;
            const samples = 50;
            const sRange = 1.0;
            const values = [];
            let minV = Infinity, maxV = -Infinity;

            for (let i = 0; i < samples; i++) {
                const t = -sRange + (2 * sRange * i / (samples - 1));
                const sx = opt.x + dirX * t;
                const sy = opt.y + dirY * t;
                const v = loss.fn(sx, sy);
                values.push(v);
                if (v < minV) minV = v;
                if (v > maxV) maxV = v;
            }

            // Draw the curve
            const plotW = chartW - pad * 2;
            const plotH = chartH - pad * 2 - 5;
            const range = maxV - minV || 1;

            ctx.beginPath();
            for (let i = 0; i < samples; i++) {
                const x = chartX + pad + (i / (samples - 1)) * plotW;
                const y = chartY + pad + plotH - ((values[i] - minV) / range) * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = opt.color + 'CC';
            ctx.lineWidth = 1.5;
            ctx.stroke();

            // Current position marker (at center)
            const centerX = chartX + pad + plotW / 2;
            const currentV = loss.fn(opt.x, opt.y);
            const centerY = chartY + pad + plotH - ((currentV - minV) / range) * plotH;
            ctx.beginPath();
            ctx.arc(centerX, centerY, 4, 0, Math.PI * 2);
            ctx.fillStyle = opt.color;
            ctx.fill();
        }

        // ---- Drawing: Legend & Status ----
        function drawLegend() {
            if (!showAllOptimizers) return;

            const legendX = 15;
            const legendY = 15;
            const lineH = 18;
            const types = ['sgd', 'momentum', 'rmsprop', 'adam'];

            draw.roundRect(ctx, legendX, legendY, 150, types.length * lineH + 16, 8, 'rgba(6,6,15,0.9)', 'rgba(255,255,255,0.08)');

            for (let i = 0; i < types.length; i++) {
                const opt = optimizers[types[i]];
                if (!opt) continue;
                const y = legendY + 12 + i * lineH;

                // Color dot
                ctx.beginPath();
                ctx.arc(legendX + 12, y + 2, 4, 0, Math.PI * 2);
                ctx.fillStyle = opt.color;
                ctx.fill();

                const steps = opt.path.length - 1;
                const lossVal = getLossFn().fn(opt.x, opt.y);
                const label = `${opt.label}: ${steps}s, L=${lossVal.toFixed(2)}`;

                draw.text(ctx, label, legendX + 22, y + 2, {
                    color: opt.converged ? colors.green : 'rgba(255,255,255,0.6)',
                    size: 9, mono: true, align: 'left'
                });
            }
        }

        function drawStatus() {
            const active = getActiveOptimizers();
            if (active.length === 0) return;

            const opt = active[0];
            const loss = getLossFn();
            const lossVal = loss.fn(opt.x, opt.y);
            const [gx, gy] = loss.grad(opt.x, opt.y);
            const gNorm = Math.sqrt(gx * gx + gy * gy);

            const infoY = showAllOptimizers ? 15 + 4 * 18 + 30 : 20;

            draw.text(ctx, `Loss: ${lossVal.toFixed(4)}`, 80, infoY, {
                color: colors.orange, size: 11, mono: true
            });
            draw.text(ctx, `|grad|: ${gNorm.toFixed(4)}`, 80, infoY + 16, {
                color: 'rgba(255,255,255,0.5)', size: 10, mono: true
            });
            draw.text(ctx, `Steps: ${opt.path.length - 1}`, 80, infoY + 32, {
                color: 'rgba(255,255,255,0.5)', size: 10, mono: true
            });
            draw.text(ctx, `Pos: (${opt.x.toFixed(3)}, ${opt.y.toFixed(3)})`, 80, infoY + 48, {
                color: 'rgba(255,255,255,0.4)', size: 9, mono: true
            });

            if (active.some(o => o.converged)) {
                const pulse = 0.6 + Math.sin(Date.now() * 0.005) * 0.4;
                draw.text(ctx, 'CONVERGED', W / 2, 25, {
                    color: `rgba(0,230,118,${pulse})`, size: 14, mono: true, weight: '700'
                });
            }
        }

        // ---- Drawing: Learning Rate Indicator ----
        function drawLRIndicator() {
            let lrLabel = 'OK';
            let lrColor = colors.green;
            if (learningRate > 0.1) { lrLabel = 'HIGH'; lrColor = colors.magenta; }
            else if (learningRate < 0.001) { lrLabel = 'LOW'; lrColor = colors.cyan; }

            draw.text(ctx, `LR: ${learningRate.toFixed(4)} [${lrLabel}]`, W - 15, H - 130, {
                color: lrColor, size: 9, mono: true, align: 'right'
            });
        }

        // ---- Main Render ----
        let frameCount = 0;

        function render(timestamp) {
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            // Contour plot
            drawContourPlot();

            // Gradient field
            drawGradientField();

            // Axes
            const r = getLossFn().range;
            draw.axes(ctx, tf.padding + tf.plotW / 2, tf.padding + tf.plotH / 2, tf.plotW, tf.plotH, {
                xLabel: 'x', yLabel: 'y', range: r
            });

            // Optimizer paths
            drawOptimizerPaths(timestamp);

            // 1D cross-section
            draw1DCrossSection();

            // Legend
            drawLegend();

            // Status
            drawStatus();

            // LR indicator
            drawLRIndicator();

            // Function name
            draw.text(ctx, getLossFn().name, W / 2, H - 10, {
                color: 'rgba(255,255,255,0.3)', size: 10, mono: true
            });

            // Step if running
            if (running) {
                frameCount++;
                const stepsPerFrame = Math.ceil(speed);
                if (frameCount % Math.max(1, Math.round(3 / speed)) === 0) {
                    for (let s = 0; s < stepsPerFrame; s++) {
                        for (const opt of getActiveOptimizers()) {
                            stepOptimizer(opt);
                        }
                    }
                }
            }
        }

        // ---- Controls ----
        const fnSection = ui.section('Loss Function');
        const fnSelect = ui.select('Function', {
            options: [
                { value: 'quadratic', label: 'Quadratic Bowl' },
                { value: 'rosenbrock', label: 'Rosenbrock' },
                { value: 'beale', label: 'Beale' },
                { value: 'himmelblau', label: 'Himmelblau' },
                { value: 'saddle', label: 'Saddle Point' }
            ],
            value: lossFnName,
            onChange: v => {
                lossFnName = v;
                contourCacheFn = '';
                doResize();
                initOptimizers();
            }
        });
        fnSection.append(fnSelect);

        const optSection = ui.section('Optimizer');
        const optSelect = ui.select('Algorithm', {
            options: [
                { value: 'sgd', label: 'SGD' },
                { value: 'momentum', label: 'Momentum' },
                { value: 'rmsprop', label: 'RMSprop' },
                { value: 'adam', label: 'Adam' }
            ],
            value: activeOptimizer,
            onChange: v => { activeOptimizer = v; }
        });
        const allToggle = ui.toggle('Show All Optimizers', {
            value: showAllOptimizers,
            onChange: v => { showAllOptimizers = v; }
        });
        const gradToggle = ui.toggle('Gradient Field', {
            value: showGradientField,
            onChange: v => { showGradientField = v; }
        });
        optSection.append(optSelect, allToggle, gradToggle);

        const paramSection = ui.section('Hyperparameters');
        const lrSlider = ui.slider('Learning Rate', {
            min: 0.0001, max: 0.5, value: learningRate, step: 0.0001,
            onChange: v => { learningRate = v; }
        });
        const momSlider = ui.slider('Momentum (beta)', {
            min: 0, max: 0.99, value: momentum, step: 0.01,
            onChange: v => { momentum = v; }
        });
        const b1Slider = ui.slider('Adam beta_1', {
            min: 0, max: 0.999, value: beta1, step: 0.001,
            onChange: v => { beta1 = v; }
        });
        const b2Slider = ui.slider('Adam beta_2', {
            min: 0.9, max: 0.9999, value: beta2, step: 0.0001,
            onChange: v => { beta2 = v; }
        });
        const speedSlider = ui.slider('Speed', {
            min: 0.5, max: 5, value: speed, step: 0.1,
            onChange: v => { speed = v; }
        });
        paramSection.append(lrSlider, momSlider, b1Slider, b2Slider, speedSlider);

        const trainSection = ui.section('Control');
        const playback = ui.playback({
            onPlay: () => { running = true; },
            onPause: () => { running = false; },
            onStep: () => {
                running = false;
                for (const opt of getActiveOptimizers()) {
                    stepOptimizer(opt);
                }
            },
            onReset: () => {
                running = false;
                initOptimizers();
            }
        });
        trainSection.append(playback);

        controls.append(fnSection, optSection, paramSection, trainSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Gradient Descent</strong> is the workhorse optimization algorithm of machine learning. It iteratively moves in the direction of steepest descent (negative gradient) to find the minimum of a loss function.',
            [
                {
                    title: 'How It Works',
                    list: [
                        'Compute the gradient (slope) of the loss at current position',
                        'Take a step in the negative gradient direction',
                        'Step size is controlled by the learning rate',
                        'Repeat until convergence (gradient near zero)'
                    ]
                },
                {
                    title: 'Optimizers Compared',
                    list: [
                        'SGD: vanilla gradient descent, can oscillate in ravines',
                        'Momentum: accumulates velocity, smooths oscillations',
                        'RMSprop: adapts learning rate per-parameter',
                        'Adam: combines momentum + RMSprop, most popular in practice'
                    ]
                },
                {
                    title: 'Learning Rate',
                    content: 'The learning rate is the most critical hyperparameter. <strong>Too large</strong> causes oscillation or divergence. <strong>Too small</strong> leads to slow convergence. Modern optimizers like Adam are more robust to LR choice.'
                },
                {
                    title: 'Challenges',
                    list: [
                        'Local minima: gradient descent can get stuck (try Himmelblau)',
                        'Saddle points: flat regions slow convergence (try Saddle)',
                        'Ravines: elongated valleys cause oscillation (try Rosenbrock)',
                        'Learning rate: requires careful tuning for each problem'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click anywhere to set the starting point',
                        'Toggle "Show All Optimizers" to race them',
                        'Try extreme learning rates to see divergence',
                        'Switch loss functions to see different landscapes',
                        'Use Step mode for one-step-at-a-time analysis'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'SGD Update Rule',
            '\\theta_{t+1} = \\theta_t - \\eta \\nabla_{\\theta} \\mathcal{L}(\\theta_t)',
            'Vanilla stochastic gradient descent. Step in the negative gradient direction scaled by learning rate eta.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Momentum',
            '\\begin{aligned} \\mathbf{v}_t &= \\beta \\mathbf{v}_{t-1} - \\eta \\nabla \\mathcal{L}(\\theta_t) \\\\ \\theta_{t+1} &= \\theta_t + \\mathbf{v}_t \\end{aligned}',
            'Accumulates a "velocity" that smooths the path and helps escape shallow local minima.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'RMSprop',
            '\\begin{aligned} s_t &= \\gamma s_{t-1} + (1-\\gamma)(\\nabla \\mathcal{L})^2 \\\\ \\theta_{t+1} &= \\theta_t - \\frac{\\eta}{\\sqrt{s_t + \\epsilon}} \\nabla \\mathcal{L} \\end{aligned}',
            'Adapts the learning rate for each parameter based on recent gradient magnitudes.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Adam (Adaptive Moment Estimation)',
            '\\begin{aligned} m_t &= \\beta_1 m_{t-1} + (1-\\beta_1) g_t \\\\ v_t &= \\beta_2 v_{t-1} + (1-\\beta_2) g_t^2 \\\\ \\hat{m}_t &= \\frac{m_t}{1-\\beta_1^t}, \\quad \\hat{v}_t = \\frac{v_t}{1-\\beta_2^t} \\\\ \\theta_{t+1} &= \\theta_t - \\frac{\\eta}{\\sqrt{\\hat{v}_t}+\\epsilon} \\hat{m}_t \\end{aligned}',
            'Combines momentum (first moment m) and RMSprop (second moment v) with bias correction. Default: beta_1=0.9, beta_2=0.999.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Gradient',
            '\\nabla \\mathcal{L} = \\left[ \\frac{\\partial \\mathcal{L}}{\\partial x}, \\frac{\\partial \\mathcal{L}}{\\partial y} \\right]',
            'The gradient vector points in the direction of steepest ascent. We follow the negative gradient to descend.'
        ));

        // ---- Canvas Interaction ----
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            const r = getLossFn().range;

            if (dx >= r[0] && dx <= r[1] && dy >= r[0] && dy <= r[1]) {
                initOptimizers(dx, dy);
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);
            const r = getLossFn().range;

            if (dx >= r[0] && dx <= r[1] && dy >= r[0] && dy <= r[1]) {
                canvas.style.cursor = 'crosshair';
                const loss = getLossFn();
                const lossVal = loss.fn(dx, dy);
                const [gx, gy] = loss.grad(dx, dy);
                tooltip.show(e.clientX, e.clientY,
                    `(${dx.toFixed(2)}, ${dy.toFixed(2)})`,
                    `\\mathcal{L} = ${lossVal.toFixed(3)},\\; |\\nabla| = ${Math.sqrt(gx*gx+gy*gy).toFixed(3)}`
                );
            } else {
                canvas.style.cursor = 'default';
                tooltip.hide();
            }
        });

        canvas.addEventListener('mouseleave', () => {
            tooltip.hide();
        });

        // ---- Init ----
        doResize();
        initOptimizers();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },
    resize() {}
});
