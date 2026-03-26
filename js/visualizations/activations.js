/* ============================================
   NeuroViz — Activation Functions Visualization
   Interactive plots, derivatives, neuron sim,
   dead neuron demo, comparison table
   ============================================ */

NeuroViz.register({
    id: 'activations',
    name: 'Activation Functions',
    category: 'core-concepts',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;
        let time = 0;

        // Plot range
        const xRange = [-5, 5];
        const yRange = [-2, 2];

        // Active functions
        const functionDefs = {
            sigmoid:   { label: 'Sigmoid',    color: colors.cyan,    active: true,  fn: x => 1 / (1 + Math.exp(-x)), deriv: x => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); } },
            tanh:      { label: 'Tanh',       color: colors.magenta, active: true,  fn: x => Math.tanh(x), deriv: x => 1 - Math.tanh(x) ** 2 },
            relu:      { label: 'ReLU',       color: colors.yellow,  active: true,  fn: x => Math.max(0, x), deriv: x => x > 0 ? 1 : 0 },
            leakyRelu: { label: 'Leaky ReLU', color: colors.green,   active: false, fn: x => x > 0 ? x : 0.01 * x, deriv: x => x > 0 ? 1 : 0.01 },
            elu:       { label: 'ELU',        color: colors.purple,  active: false, fn: x => x > 0 ? x : Math.exp(x) - 1, deriv: x => x > 0 ? 1 : Math.exp(x) },
            gelu:      { label: 'GELU',       color: colors.orange,  active: true,  fn: x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))), deriv: null },
            swish:     { label: 'Swish/SiLU', color: '#ff6ec7',      active: false, fn: x => x / (1 + Math.exp(-x)), deriv: null },
            softplus:  { label: 'Softplus',   color: '#7dffff',      active: false, fn: x => Math.log(1 + Math.exp(x)), deriv: x => 1 / (1 + Math.exp(-x)) },
            mish:      { label: 'Mish',       color: '#ffdd57',      active: false, fn: x => x * Math.tanh(Math.log(1 + Math.exp(x))), deriv: null }
        };

        // Compute numerical derivatives for functions without analytical forms
        for (const key of Object.keys(functionDefs)) {
            if (!functionDefs[key].deriv) {
                const fn = functionDefs[key].fn;
                functionDefs[key].deriv = x => {
                    const eps = 1e-5;
                    return (fn(x + eps) - fn(x - eps)) / (2 * eps);
                };
            }
        }

        let showDerivatives = false;
        let hoverX = null; // data x coordinate under cursor
        let mouseScreenX = null;
        let mouseScreenY = null;
        let explorerX = 0; // slider value

        // View mode
        let viewMode = 'plot'; // 'plot', 'neuron', 'comparison'

        // Neuron simulation state
        let neuronWeights = [0.8, -0.5, 0.3];
        let neuronInputs = [1.0, 0.5, -0.3];
        let neuronActivation = 'sigmoid';
        let neuronBias = 0.1;
        let neuronTransition = 0;
        let neuronPrevAct = 'sigmoid';

        // Dead neuron demo
        let deadNeuronBias = 0.5;

        // ---- Transform ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;

            const plotH = showDerivatives ? H * 0.45 : H * 0.7;
            tf = createTransform(W, plotH, { xRange, yRange, padding: 55 });
        }

        // ---- Drawing: Function Plots ----
        function drawFunctionPlots() {
            const plotH = showDerivatives ? H * 0.42 : H * 0.68;
            const plotY = 0;

            // Axes
            const padL = 55, padR = 20, padT = 40, padB = 35;
            const areaW = W - padL - padR;
            const areaH = plotH - padT - padB;

            function toSX(dx) { return padL + ((dx - xRange[0]) / (xRange[1] - xRange[0])) * areaW; }
            function toSY(dy) { return padT + ((yRange[1] - dy) / (yRange[1] - yRange[0])) * areaH; }
            function toDataX(sx) { return xRange[0] + ((sx - padL) / areaW) * (xRange[1] - xRange[0]); }

            // Grid
            ctx.save();
            ctx.strokeStyle = 'rgba(255,255,255,0.05)';
            ctx.lineWidth = 1;
            for (let gx = Math.ceil(xRange[0]); gx <= xRange[1]; gx++) {
                const sx = toSX(gx);
                ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + areaH); ctx.stroke();
                draw.text(ctx, gx.toString(), sx, padT + areaH + 16, { color: '#555', size: 9, mono: true });
            }
            for (let gy = Math.ceil(yRange[0]); gy <= yRange[1]; gy++) {
                const sy = toSY(gy);
                ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + areaW, sy); ctx.stroke();
                draw.text(ctx, gy.toString(), padL - 18, sy + 3, { color: '#555', size: 9, mono: true });
            }
            ctx.restore();

            // Zero axes
            draw.line(ctx, toSX(xRange[0]), toSY(0), toSX(xRange[1]), toSY(0), 'rgba(255,255,255,0.15)', 1);
            draw.line(ctx, toSX(0), toSY(yRange[0]), toSX(0), toSY(yRange[1]), 'rgba(255,255,255,0.15)', 1);

            // Plot functions
            const step = (xRange[1] - xRange[0]) / (areaW * 0.5);
            const activeKeys = Object.keys(functionDefs).filter(k => functionDefs[k].active);

            for (const key of activeKeys) {
                const def = functionDefs[key];
                const fn = def.fn;

                ctx.save();
                ctx.shadowColor = def.color;
                ctx.shadowBlur = 10;
                ctx.strokeStyle = def.color;
                ctx.lineWidth = 2.5;
                ctx.beginPath();

                let started = false;
                for (let dx = xRange[0]; dx <= xRange[1]; dx += step) {
                    const dy = fn(dx);
                    const sx = toSX(dx);
                    const sy = toSY(math.clamp(dy, yRange[0] - 0.5, yRange[1] + 0.5));
                    if (!started) { ctx.moveTo(sx, sy); started = true; }
                    else ctx.lineTo(sx, sy);
                }
                ctx.stroke();
                ctx.shadowBlur = 0;
                ctx.restore();
            }

            // Labels in a legend
            let legendY = padT + 8;
            for (const key of Object.keys(functionDefs)) {
                const def = functionDefs[key];
                if (!def.active) continue;
                ctx.fillStyle = def.color;
                ctx.fillRect(W - 130, legendY - 5, 12, 12);
                draw.text(ctx, def.label, W - 112, legendY + 2, {
                    color: def.color, size: 10, mono: true, align: 'left'
                });
                legendY += 18;
            }

            // Hover line
            if (hoverX !== null && mouseScreenX >= padL && mouseScreenX <= padL + areaW) {
                const sx = toSX(hoverX);
                draw.line(ctx, sx, padT, sx, padT + areaH, 'rgba(255,255,255,0.3)', 1);

                // Show values for each active function
                let labelY = padT + 20;
                for (const key of activeKeys) {
                    const def = functionDefs[key];
                    const val = def.fn(hoverX);
                    const sy = toSY(math.clamp(val, yRange[0], yRange[1]));

                    // Dot on curve
                    draw.glowCircle(ctx, sx, sy, 4, def.color, 1, 10);

                    // Value tooltip
                    draw.text(ctx, `${def.label}: ${val.toFixed(4)}`, sx + 12, labelY, {
                        color: def.color, size: 10, mono: true, align: 'left'
                    });
                    labelY += 16;
                }

                // x value
                draw.text(ctx, `x = ${hoverX.toFixed(2)}`, sx, padT + areaH + 30, {
                    color: '#aaa', size: 10, mono: true
                });
            }

            // Title
            draw.text(ctx, 'ACTIVATION FUNCTIONS', W / 2, 18, {
                color: colors.cyan, size: 13, weight: '600', mono: true
            });

            // ---- Derivative plots (below) ----
            if (showDerivatives) {
                const dPlotY = plotH + 10;
                const dPlotH = H * 0.38;
                const dAreaH = dPlotH - padT - padB;
                const dYRange = [-0.5, 1.5];

                function toDSY(dy) { return dPlotY + padT + ((dYRange[1] - dy) / (dYRange[1] - dYRange[0])) * dAreaH; }

                // Background label
                draw.text(ctx, 'DERIVATIVES', W / 2, dPlotY + 16, {
                    color: colors.magenta, size: 11, weight: '600', mono: true
                });

                // Grid
                ctx.strokeStyle = 'rgba(255,255,255,0.04)';
                for (let gy = 0; gy <= 1; gy += 0.25) {
                    const sy = toDSY(gy);
                    ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + areaW, sy); ctx.stroke();
                    draw.text(ctx, gy.toFixed(2), padL - 22, sy + 3, { color: '#444', size: 8, mono: true });
                }
                draw.line(ctx, toSX(xRange[0]), toDSY(0), toSX(xRange[1]), toDSY(0), 'rgba(255,255,255,0.12)', 1);

                // Plot derivatives
                for (const key of activeKeys) {
                    const def = functionDefs[key];
                    const derivFn = def.deriv;

                    ctx.save();
                    ctx.shadowColor = def.color;
                    ctx.shadowBlur = 8;
                    ctx.strokeStyle = def.color + 'bb';
                    ctx.lineWidth = 2;
                    ctx.setLineDash([4, 3]);
                    ctx.beginPath();

                    let started = false;
                    for (let dx = xRange[0]; dx <= xRange[1]; dx += step) {
                        const dy = derivFn(dx);
                        const sx = toSX(dx);
                        const sy = toDSY(math.clamp(dy, dYRange[0] - 0.2, dYRange[1] + 0.2));
                        if (!started) { ctx.moveTo(sx, sy); started = true; }
                        else ctx.lineTo(sx, sy);
                    }
                    ctx.stroke();
                    ctx.shadowBlur = 0;
                    ctx.restore();
                }

                // Hover on derivative plot
                if (hoverX !== null && mouseScreenX >= padL && mouseScreenX <= padL + areaW) {
                    const sx = toSX(hoverX);
                    draw.line(ctx, sx, dPlotY + padT, sx, dPlotY + padT + dAreaH, 'rgba(255,255,255,0.2)', 1);

                    let labelY = dPlotY + padT + 20;
                    for (const key of activeKeys) {
                        const def = functionDefs[key];
                        const dval = def.deriv(hoverX);
                        const sy = toDSY(math.clamp(dval, dYRange[0], dYRange[1]));
                        draw.glowCircle(ctx, sx, sy, 3, def.color, 0.8, 8);
                        draw.text(ctx, `${def.label}': ${dval.toFixed(4)}`, sx + 12, labelY, {
                            color: def.color + 'cc', size: 9, mono: true, align: 'left'
                        });
                        labelY += 14;
                    }
                }
            }

            // ---- Input Explorer bar chart (bottom) ----
            drawInputExplorer(toSX, toSY);
        }

        // ---- Input Explorer ----
        function drawInputExplorer(toSX, toSY) {
            const barAreaY = H - 100;
            const barAreaH = 85;
            const barAreaX = 55;
            const barAreaW = W - 70;

            draw.roundRect(ctx, barAreaX - 10, barAreaY - 12, barAreaW + 20, barAreaH + 18, 8, 'rgba(6,6,20,0.9)', 'rgba(255,255,255,0.06)');

            draw.text(ctx, `INPUT EXPLORER   x = ${explorerX.toFixed(2)}`, barAreaX + barAreaW / 2, barAreaY - 2, {
                color: colors.yellow, size: 10, weight: '600', mono: true
            });

            const activeKeys = Object.keys(functionDefs).filter(k => functionDefs[k].active);
            if (activeKeys.length === 0) return;

            const barW = Math.min((barAreaW - 20) / activeKeys.length - 4, 50);
            const barSpacing = (barAreaW - 20) / activeKeys.length;
            const maxVal = 2;

            for (let i = 0; i < activeKeys.length; i++) {
                const key = activeKeys[i];
                const def = functionDefs[key];
                const val = def.fn(explorerX);
                const derivVal = def.deriv(explorerX);

                const barH = Math.abs(val) / maxVal * (barAreaH - 30);
                const bx = barAreaX + 10 + i * barSpacing + (barSpacing - barW) / 2;
                const baseY = barAreaY + barAreaH - 15;
                const by = val >= 0 ? baseY - barH : baseY;
                const bh = barH;

                // Bar
                ctx.save();
                ctx.shadowColor = def.color;
                ctx.shadowBlur = 8;
                ctx.fillStyle = def.color + '70';
                ctx.fillRect(bx, by, barW, bh);
                ctx.fillStyle = def.color;
                ctx.fillRect(bx + 1, by + 1, barW - 2, bh - 2);
                ctx.shadowBlur = 0;
                ctx.restore();

                // Value label
                draw.text(ctx, val.toFixed(3), bx + barW / 2, by - 8, {
                    color: def.color, size: 8, mono: true
                });

                // Function name
                draw.text(ctx, def.label.substring(0, 6), bx + barW / 2, baseY + 12, {
                    color: '#888', size: 7, mono: true
                });
            }
        }

        // ---- Drawing: Neuron Simulation ----
        function drawNeuronSimulation() {
            draw.text(ctx, 'SINGLE NEURON SIMULATION', W / 2, 24, {
                color: colors.cyan, size: 13, weight: '600', mono: true
            });

            const cx = W / 2;
            const cy = H * 0.35;
            const neuronR = 40;

            // Compute pre-activation
            let z = neuronBias;
            for (let i = 0; i < neuronWeights.length; i++) {
                z += neuronWeights[i] * neuronInputs[i];
            }

            const actFn = functionDefs[neuronActivation];
            const a = actFn ? actFn.fn(z) : 0;

            // Draw input neurons
            const inputPositions = [];
            for (let i = 0; i < neuronInputs.length; i++) {
                const iy = cy - 80 + i * 80;
                const ix = cx - 200;
                inputPositions.push({ x: ix, y: iy });

                draw.neuron(ctx, ix, iy, 20, {
                    activation: Math.abs(neuronInputs[i]), color: colors.cyan, label: `x${i + 1}`, glow: true
                });

                // Connection with weight
                const wColor = neuronWeights[i] >= 0 ? colors.cyan : colors.magenta;
                const thickness = Math.abs(neuronWeights[i]) * 3 + 0.5;
                draw.connection(ctx, ix + 22, iy, cx - neuronR - 2, cy, {
                    weight: neuronWeights[i], color: wColor,
                    pulse: true,
                    pulseProgress: (time * 0.3 + i * 0.2) % 1
                });

                // Weight label
                const mx = (ix + 22 + cx - neuronR) / 2;
                const my = (iy + cy) / 2 - 10;
                draw.text(ctx, `w${i + 1}=${neuronWeights[i].toFixed(2)}`, mx, my, {
                    color: wColor, size: 9, mono: true
                });

                // Input value
                draw.text(ctx, neuronInputs[i].toFixed(2), ix, iy + 28, {
                    color: '#aaa', size: 10, mono: true
                });
            }

            // Main neuron
            ctx.save();
            ctx.shadowColor = colors.yellow;
            ctx.shadowBlur = 20;
            ctx.beginPath();
            ctx.arc(cx, cy, neuronR, 0, Math.PI * 2);
            ctx.fillStyle = '#0a0a1a';
            ctx.fill();
            ctx.strokeStyle = colors.yellow;
            ctx.lineWidth = 3;
            ctx.stroke();
            ctx.shadowBlur = 0;
            ctx.restore();

            // Activation label inside
            const actLabel = neuronActivation === 'leakyRelu' ? 'LReLU' : (actFn ? actFn.label : '');
            draw.text(ctx, actLabel, cx, cy - 5, { color: colors.yellow, size: 12, weight: 'bold' });
            draw.text(ctx, `σ(z)`, cx, cy + 12, { color: '#999', size: 9, mono: true });

            // Output neuron
            const ox = cx + 180;
            const oy = cy;
            draw.connection(ctx, cx + neuronR + 2, cy, ox - 22, oy, {
                weight: 1, color: colors.green,
                pulse: true, pulseProgress: (time * 0.3 + 0.5) % 1
            });
            draw.neuron(ctx, ox, oy, 20, {
                activation: Math.abs(a), color: colors.green, label: 'out', glow: true
            });

            // Pre-activation z
            draw.text(ctx, `z = ${z.toFixed(4)}`, cx, cy + neuronR + 24, {
                color: colors.yellow, size: 12, mono: true
            });

            // Post-activation a
            draw.text(ctx, `a = σ(z) = ${a.toFixed(4)}`, cx, cy + neuronR + 44, {
                color: colors.green, size: 12, mono: true, weight: 'bold'
            });

            // Bias
            draw.text(ctx, `bias = ${neuronBias.toFixed(2)}`, cx, cy - neuronR - 16, {
                color: colors.purple, size: 10, mono: true
            });

            // ---- Dead Neuron Demo (below) ----
            drawDeadNeuronDemo(cy + neuronR + 80);
        }

        // ---- Dead Neuron Demo ----
        function drawDeadNeuronDemo(startY) {
            const panelX = 30;
            const panelW = W - 60;
            const panelH = H - startY - 20;

            draw.roundRect(ctx, panelX, startY, panelW, panelH, 10, 'rgba(6,6,20,0.92)', 'rgba(255,45,120,0.12)');

            draw.text(ctx, 'DEAD NEURON DEMO (ReLU)', panelX + panelW / 2, startY + 20, {
                color: colors.magenta, size: 11, weight: '600', mono: true
            });

            // Simple demo: z = w*x + bias, with ReLU
            // Show that large negative bias kills the neuron
            const demoW = 1.0;
            const numSamples = 40;
            const plotX = panelX + 40;
            const plotW = panelW - 80;
            const plotY = startY + 40;
            const plotH = panelH - 70;

            // Draw ReLU output for various inputs
            let allDead = true;
            const maxAbsOutput = 3;

            for (let i = 0; i < numSamples; i++) {
                const x = -3 + (i / (numSamples - 1)) * 6;
                const z = demoW * x + deadNeuronBias;
                const out = Math.max(0, z);
                if (out > 0) allDead = false;

                const sx = plotX + (i / (numSamples - 1)) * plotW;
                const normalizedOut = out / maxAbsOutput;
                const barH = normalizedOut * (plotH - 10);

                const baseY = plotY + plotH;
                ctx.fillStyle = out > 0 ? colors.green + '90' : colors.magenta + '40';
                ctx.fillRect(sx - 2, baseY - barH, 4, barH);
            }

            // Status
            const statusColor = allDead ? colors.magenta : colors.green;
            const statusText = allDead ? 'NEURON IS DEAD — All outputs = 0, gradient = 0' : 'NEURON IS ALIVE — Some outputs > 0';
            draw.text(ctx, statusText, panelX + panelW / 2, startY + plotH + 50, {
                color: statusColor, size: 11, mono: true, weight: 'bold'
            });

            draw.text(ctx, `bias = ${deadNeuronBias.toFixed(2)}`, panelX + panelW / 2, startY + plotH + 68, {
                color: '#aaa', size: 10, mono: true
            });

            // Axis
            draw.line(ctx, plotX, plotY + plotH, plotX + plotW, plotY + plotH, 'rgba(255,255,255,0.15)', 1);
            draw.text(ctx, 'input x', plotX + plotW / 2, plotY + plotH + 14, { color: '#666', size: 9, mono: true });
        }

        // ---- Drawing: Comparison Table ----
        function drawComparisonTable() {
            draw.text(ctx, 'ACTIVATION FUNCTION COMPARISON', W / 2, 24, {
                color: colors.yellow, size: 13, weight: '600', mono: true
            });

            const tableX = 25;
            const tableY = 50;
            const tableW = W - 50;
            const rowH = 32;
            const cols = ['Function', 'Range', 'Monotonic', 'Smooth', 'Vanishing', 'Cost'];
            const colWidths = [0.2, 0.16, 0.14, 0.14, 0.18, 0.18];

            const tableData = [
                { name: 'Sigmoid',    range: '(0, 1)',    mono: 'Yes', smooth: 'Yes', vanish: 'High',   cost: 'exp',      color: colors.cyan },
                { name: 'Tanh',       range: '(-1, 1)',   mono: 'Yes', smooth: 'Yes', vanish: 'Medium', cost: 'exp',      color: colors.magenta },
                { name: 'ReLU',       range: '[0, ∞)',    mono: 'Yes', smooth: 'No',  vanish: 'Low*',   cost: 'Very Low', color: colors.yellow },
                { name: 'Leaky ReLU', range: '(-∞, ∞)',   mono: 'Yes', smooth: 'No',  vanish: 'Low',    cost: 'Very Low', color: colors.green },
                { name: 'ELU',        range: '(-1, ∞)',   mono: 'Yes', smooth: 'Yes', vanish: 'Low',    cost: 'exp',      color: colors.purple },
                { name: 'GELU',       range: '(-0.17, ∞)',mono: 'No',  smooth: 'Yes', vanish: 'Low',    cost: 'Moderate', color: colors.orange },
                { name: 'Swish',      range: '(-0.28, ∞)',mono: 'No',  smooth: 'Yes', vanish: 'Low',    cost: 'Moderate', color: '#ff6ec7' },
                { name: 'Softplus',   range: '(0, ∞)',    mono: 'Yes', smooth: 'Yes', vanish: 'Low',    cost: 'exp',      color: '#7dffff' },
                { name: 'Mish',       range: '(-0.31, ∞)',mono: 'No',  smooth: 'Yes', vanish: 'Low',    cost: 'High',     color: '#ffdd57' }
            ];

            // Header row
            draw.roundRect(ctx, tableX, tableY, tableW, rowH, 6, 'rgba(255,255,255,0.06)', 'rgba(255,255,255,0.08)');
            let cx = tableX;
            for (let c = 0; c < cols.length; c++) {
                const cw = colWidths[c] * tableW;
                draw.text(ctx, cols[c], cx + cw / 2, tableY + rowH / 2 + 1, {
                    color: '#aaa', size: 10, weight: '600', mono: true
                });
                cx += cw;
            }

            // Data rows
            for (let r = 0; r < tableData.length; r++) {
                const row = tableData[r];
                const ry = tableY + (r + 1) * rowH;
                const bgAlpha = r % 2 === 0 ? '08' : '03';

                draw.roundRect(ctx, tableX, ry, tableW, rowH, 0, `rgba(255,255,255,0.${bgAlpha})`, 'transparent');

                cx = tableX;
                const vals = [row.name, row.range, row.mono, row.smooth, row.vanish, row.cost];
                const valColors = [
                    row.color,
                    '#ccc',
                    row.mono === 'Yes' ? colors.green : colors.yellow,
                    row.smooth === 'Yes' ? colors.green : colors.magenta,
                    row.vanish === 'Low' ? colors.green : row.vanish === 'Medium' ? colors.yellow : colors.magenta,
                    '#ccc'
                ];
                for (let c = 0; c < vals.length; c++) {
                    const cw = colWidths[c] * tableW;
                    draw.text(ctx, vals[c], cx + cw / 2, ry + rowH / 2 + 1, {
                        color: valColors[c], size: 10, mono: true
                    });
                    cx += cw;
                }
            }

            // Note
            draw.text(ctx, '* ReLU has zero vanishing gradient for positive inputs, but suffers from "dying ReLU" — dead neurons output 0 forever.', W / 2, tableY + (tableData.length + 1.5) * rowH + 10, {
                color: '#666', size: 9, mono: true
            });
        }

        // ---- Main render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            if (viewMode === 'plot') {
                drawFunctionPlots();
            } else if (viewMode === 'neuron') {
                drawNeuronSimulation();
            } else if (viewMode === 'comparison') {
                drawComparisonTable();
            }
        }

        // ---- Canvas interaction ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            mouseScreenX = e.clientX - rect.left;
            mouseScreenY = e.clientY - rect.top;

            if (viewMode === 'plot') {
                const padL = 55, padR = 20;
                const areaW = W - padL - padR;
                if (mouseScreenX >= padL && mouseScreenX <= padL + areaW) {
                    hoverX = xRange[0] + ((mouseScreenX - padL) / areaW) * (xRange[1] - xRange[0]);
                } else {
                    hoverX = null;
                }
            }
        });

        canvas.addEventListener('mouseleave', () => {
            hoverX = null;
            mouseScreenX = null;
            mouseScreenY = null;
        });

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewBtns = ui.buttonGroup([
            ui.button('Function Plots', {
                onClick: () => { viewMode = 'plot'; },
                variant: 'primary'
            }),
            ui.button('Neuron Sim', {
                onClick: () => { viewMode = 'neuron'; },
                variant: 'default'
            }),
            ui.button('Comparison', {
                onClick: () => { viewMode = 'comparison'; },
                variant: 'default'
            })
        ]);
        viewSection.append(viewBtns);

        const fnSection = ui.section('Toggle Functions');
        for (const key of Object.keys(functionDefs)) {
            const def = functionDefs[key];
            const toggle = ui.toggle(def.label, {
                value: def.active,
                color: def.color,
                onChange: v => { def.active = v; }
            });
            fnSection.append(toggle);
        }

        const derivSection = ui.section('Derivatives');
        const derivToggle = ui.toggle('Show Derivatives', {
            value: showDerivatives,
            onChange: v => { showDerivatives = v; doResize(); }
        });
        derivSection.append(derivToggle);

        const explorerSection = ui.section('Input Explorer');
        const explorerSlider = ui.slider('x value', {
            min: -5, max: 5, value: explorerX, step: 0.05,
            onChange: v => { explorerX = v; }
        });
        explorerSection.append(explorerSlider);

        const neuronSection = ui.section('Neuron Simulation');
        const neuronActSelect = ui.select('Activation', {
            options: Object.keys(functionDefs).map(k => ({ value: k, label: functionDefs[k].label })),
            value: neuronActivation,
            onChange: v => { neuronPrevAct = neuronActivation; neuronActivation = v; neuronTransition = 0; }
        });
        const w1Slider = ui.slider('Weight 1', { min: -3, max: 3, value: neuronWeights[0], step: 0.1, onChange: v => { neuronWeights[0] = v; } });
        const w2Slider = ui.slider('Weight 2', { min: -3, max: 3, value: neuronWeights[1], step: 0.1, onChange: v => { neuronWeights[1] = v; } });
        const w3Slider = ui.slider('Weight 3', { min: -3, max: 3, value: neuronWeights[2], step: 0.1, onChange: v => { neuronWeights[2] = v; } });
        const biasSlider = ui.slider('Bias', { min: -3, max: 3, value: neuronBias, step: 0.1, onChange: v => { neuronBias = v; } });
        neuronSection.append(neuronActSelect, w1Slider, w2Slider, w3Slider, biasSlider);

        const deadSection = ui.section('Dead Neuron Demo');
        const deadBiasSlider = ui.slider('ReLU Bias', {
            min: -5, max: 5, value: deadNeuronBias, step: 0.1,
            onChange: v => { deadNeuronBias = v; }
        });
        deadSection.append(deadBiasSlider);

        controls.append(viewSection, fnSection, derivSection, explorerSection, neuronSection, deadSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Activation Functions</strong> introduce nonlinearity into neural networks, enabling them to learn complex patterns beyond simple linear transformations.',
            [
                {
                    title: 'Why Nonlinearity?',
                    content: 'Without activation functions, stacking linear layers would collapse to a single linear transformation. Nonlinearity lets networks approximate any continuous function (Universal Approximation Theorem).'
                },
                {
                    title: 'Saturation & Vanishing Gradients',
                    content: 'Sigmoid and tanh saturate for large |x| — their derivatives approach zero, causing gradients to vanish during backpropagation. This makes deep networks very hard to train.'
                },
                {
                    title: 'Dying ReLU',
                    content: 'If a ReLU neuron gets a large negative bias, it always outputs 0 and its gradient is always 0. The neuron "dies" and never recovers. Leaky ReLU and ELU fix this.'
                },
                {
                    title: 'Modern Activations',
                    list: [
                        'GELU: used in Transformers (BERT, GPT) — smooth approximation of ReLU',
                        'SiLU/Swish: used in EfficientNet, vision models — x·σ(x)',
                        'Mish: self-regularizing, used in YOLOv4',
                        'All have smooth, non-monotonic derivatives'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Toggle functions on/off to compare shapes',
                        'Enable derivatives to see gradient behavior',
                        'Hover over plots to see exact values',
                        'Use the neuron simulator to see activation effects',
                        'Try making a ReLU neuron "die" with large negative bias'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Sigmoid',
            '\\sigma(x) = \\frac{1}{1 + e^{-x}}, \\quad \\sigma\'(x) = \\sigma(x)(1 - \\sigma(x))',
            'Range (0,1). Max derivative 0.25. Historically popular but causes vanishing gradients.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Tanh',
            '\\tanh(x) = \\frac{e^x - e^{-x}}{e^x + e^{-x}}, \\quad \\tanh\'(x) = 1 - \\tanh^2(x)',
            'Range (-1,1). Zero-centered (better than sigmoid). Still saturates.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'ReLU',
            '\\text{ReLU}(x) = \\max(0, x), \\quad \\text{ReLU}\'(x) = \\mathbb{1}[x > 0]',
            'Simple, fast, no vanishing gradient for x>0. Can cause dead neurons.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'GELU',
            '\\text{GELU}(x) = x \\cdot \\Phi(x) \\approx 0.5x\\left(1 + \\tanh\\left[\\sqrt{\\frac{2}{\\pi}}(x + 0.044715x^3)\\right]\\right)',
            'Gaussian Error Linear Unit. Smooth, non-monotonic. Default in Transformers.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Swish / SiLU',
            '\\text{Swish}(x) = x \\cdot \\sigma(x) = \\frac{x}{1 + e^{-x}}',
            'Self-gated activation. Smooth, non-monotonic. Discovered via neural architecture search.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Mish',
            '\\text{Mish}(x) = x \\cdot \\tanh(\\text{softplus}(x)) = x \\cdot \\tanh(\\ln(1 + e^x))',
            'Self-regularizing. Smooth and non-monotonic. Computationally expensive.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Softmax (for comparison)',
            '\\text{softmax}(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}',
            'Not a single-input activation — used for multi-class output layers. Outputs sum to 1.'
        ));

        // ---- Init ----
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
