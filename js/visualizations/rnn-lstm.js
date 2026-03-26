/* ============================================
   RNN / LSTM Visualization
   ============================================ */
NeuroViz.register({
    id: 'rnn-lstm',
    name: 'RNN / LSTM',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { colors, draw, ui, math, tooltip, ease, createCanvas, animate } = NeuroViz;

        // ---- State ----
        let state = {
            cellType: 'lstm',       // rnn | lstm | gru
            seqLength: 8,
            hiddenSize: 6,
            view: 'unrolled',       // unrolled | cell | sequence | gradient
            playing: true,
            speed: 1,
            animTime: 0,
            animPhase: 0,
            currentStep: 0,         // active time step in animation
            selectedGate: null,     // for LSTM cell click
            // Computed data
            inputs: [],
            hiddenStates: [],
            cellStates: [],
            outputs: [],
            predictions: [],
            gateValues: [],         // per-step gate activations
            gradients: [],          // gradient magnitudes per step (backprop)
            lstmGradients: []
        };

        // ---- Canvas ----
        const cv = createCanvas(container);
        let { canvas, ctx } = cv;
        let W, H;

        function resizeCanvas() {
            const dims = cv.resize();
            W = dims.width;
            H = dims.height;
            ctx = canvas.getContext('2d');
        }
        resizeCanvas();

        // ---- Generate sequence data ----
        function generateSequence() {
            const N = state.seqLength;
            const hs = state.hiddenSize;

            // Input: sin wave pattern for sequence prediction
            state.inputs = [];
            for (let t = 0; t < N; t++) {
                const val = Math.sin(t * 0.8) * 0.5 + 0.5;
                state.inputs.push(val);
            }

            // Simulate forward pass
            state.hiddenStates = [new Array(hs).fill(0)]; // h_0
            state.cellStates = [new Array(hs).fill(0)];   // c_0
            state.outputs = [];
            state.predictions = [];
            state.gateValues = [];

            // Random but seeded-ish weights
            const Wh = [], Wx = [], bh = [];
            for (let i = 0; i < hs; i++) {
                const row = [];
                for (let j = 0; j < hs; j++) row.push(math.gaussianRandom() * 0.3);
                Wh.push(row);
                Wx.push(math.gaussianRandom() * 0.5);
                bh.push(math.gaussianRandom() * 0.1);
            }

            for (let t = 0; t < N; t++) {
                const x_t = state.inputs[t];
                const h_prev = state.hiddenStates[t];
                const c_prev = state.cellStates[t];
                const h_new = new Array(hs).fill(0);
                const c_new = new Array(hs).fill(0);
                const gates = { forget: [], input: [], cell: [], output: [] };

                if (state.cellType === 'rnn') {
                    // Simple RNN: h_t = tanh(W_h * h_{t-1} + W_x * x_t + b)
                    for (let i = 0; i < hs; i++) {
                        let sum = Wx[i] * x_t + bh[i];
                        for (let j = 0; j < hs; j++) sum += Wh[i][j] * h_prev[j];
                        h_new[i] = Math.tanh(sum);
                    }
                    for (let i = 0; i < hs; i++) c_new[i] = 0;
                    gates.forget = new Array(hs).fill(0);
                    gates.input = new Array(hs).fill(1);
                    gates.cell = h_new.slice();
                    gates.output = new Array(hs).fill(1);
                } else if (state.cellType === 'lstm') {
                    // LSTM gates
                    for (let i = 0; i < hs; i++) {
                        let f_sum = Wx[i] * x_t * 0.8 + bh[i] + 1; // bias toward remembering
                        let i_sum = Wx[i] * x_t * 1.2 + bh[i];
                        let c_sum = Wx[i] * x_t + bh[i];
                        let o_sum = Wx[i] * x_t * 0.9 + bh[i];

                        for (let j = 0; j < hs; j++) {
                            f_sum += Wh[i][j] * h_prev[j] * 0.5;
                            i_sum += Wh[i][j] * h_prev[j] * 0.7;
                            c_sum += Wh[i][j] * h_prev[j];
                            o_sum += Wh[i][j] * h_prev[j] * 0.6;
                        }

                        gates.forget.push(math.sigmoid(f_sum));
                        gates.input.push(math.sigmoid(i_sum));
                        gates.cell.push(Math.tanh(c_sum));
                        gates.output.push(math.sigmoid(o_sum));

                        c_new[i] = gates.forget[i] * c_prev[i] + gates.input[i] * gates.cell[i];
                        h_new[i] = gates.output[i] * Math.tanh(c_new[i]);
                    }
                } else {
                    // GRU: z = update gate, r = reset gate
                    const z = [], r = [];
                    for (let i = 0; i < hs; i++) {
                        let z_sum = Wx[i] * x_t + bh[i];
                        let r_sum = Wx[i] * x_t * 0.8 + bh[i] * 0.5;
                        for (let j = 0; j < hs; j++) {
                            z_sum += Wh[i][j] * h_prev[j] * 0.6;
                            r_sum += Wh[i][j] * h_prev[j] * 0.4;
                        }
                        z.push(math.sigmoid(z_sum));
                        r.push(math.sigmoid(r_sum));
                    }
                    for (let i = 0; i < hs; i++) {
                        let h_tilde_sum = Wx[i] * x_t + bh[i];
                        for (let j = 0; j < hs; j++) h_tilde_sum += Wh[i][j] * (r[i] * h_prev[j]);
                        const h_tilde = Math.tanh(h_tilde_sum);
                        h_new[i] = (1 - z[i]) * h_prev[i] + z[i] * h_tilde;
                    }
                    gates.forget = z.map(v => 1 - v); // conceptual
                    gates.input = z;
                    gates.cell = h_new.slice();
                    gates.output = r;
                    for (let i = 0; i < hs; i++) c_new[i] = 0;
                }

                state.hiddenStates.push(h_new);
                state.cellStates.push(c_new);
                state.gateValues.push(gates);

                // Output = linear(h_t) -> prediction
                const out = h_new.reduce((s, v) => s + v, 0) / hs;
                state.outputs.push(out);
                state.predictions.push(math.sigmoid(out));
            }

            // Simulate gradient magnitudes (backprop through time)
            state.gradients = [];
            state.lstmGradients = [];
            const gradDecay = state.cellType === 'rnn' ? 0.55 : 0.92;
            const lstmDecay = 0.92;

            for (let t = N - 1; t >= 0; t--) {
                const dist = N - 1 - t;
                state.gradients.push(Math.pow(state.cellType === 'rnn' ? 0.55 : gradDecay, dist));
                state.lstmGradients.push(Math.pow(lstmDecay, dist));
            }
            state.gradients.reverse();
            state.lstmGradients.reverse();
        }

        generateSequence();

        // ---- Drawing Functions ----

        function drawUnrolledView() {
            const N = state.seqLength;
            const margin = 40;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, `Unrolled ${state.cellType.toUpperCase()} — ${N} Time Steps`, W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Layout: each time step is a column
            const colW = Math.min(100, (W - margin * 2) / N);
            const startX = margin + (W - margin * 2 - colW * N) / 2;
            const inputY = H * 0.75;
            const hiddenY = H * 0.45;
            const outputY = H * 0.18;
            const cellR = Math.min(22, colW * 0.28);

            const activeStep = Math.floor(state.currentStep) % N;

            for (let t = 0; t < N; t++) {
                const cx = startX + t * colW + colW / 2;
                const revealed = phase > t / N;
                if (!revealed) continue;

                const isActive = t === activeStep;
                const stepAlpha = isActive ? 1 : 0.6;
                ctx.globalAlpha = stepAlpha;

                // Input node
                const inputVal = state.inputs[t];
                draw.neuron(ctx, cx, inputY, cellR * 0.7, {
                    activation: inputVal, color: colors.yellow,
                    label: inputVal.toFixed(1), glow: isActive
                });
                draw.text(ctx, `x${t}`, cx, inputY + cellR + 12, {
                    color: colors.yellow, size: 9, mono: true
                });

                // Hidden state node
                const hVal = state.hiddenStates[t + 1] ?
                    state.hiddenStates[t + 1].reduce((s, v) => s + v, 0) / state.hiddenSize : 0;
                const cellColor = state.cellType === 'lstm' ? colors.cyan :
                    state.cellType === 'gru' ? colors.purple : colors.green;
                draw.neuron(ctx, cx, hiddenY, cellR, {
                    activation: hVal, color: cellColor,
                    label: state.cellType.toUpperCase(), glow: isActive, selected: isActive
                });
                draw.text(ctx, `h${t}`, cx, hiddenY - cellR - 10, {
                    color: cellColor, size: 9, mono: true
                });

                // Output node
                if (state.outputs[t] !== undefined) {
                    draw.neuron(ctx, cx, outputY, cellR * 0.7, {
                        activation: state.predictions[t], color: colors.magenta,
                        label: state.predictions[t].toFixed(1), glow: isActive
                    });
                    draw.text(ctx, `y${t}`, cx, outputY - cellR - 8, {
                        color: colors.magenta, size: 9, mono: true
                    });
                }

                // Input → Hidden connection
                draw.connection(ctx, cx, inputY - cellR * 0.7, cx, hiddenY + cellR, {
                    weight: 0.5, color: colors.yellow,
                    pulse: isActive, pulseProgress: (state.animTime * state.speed * 2) % 1
                });

                // Hidden → Output connection
                draw.connection(ctx, cx, hiddenY - cellR, cx, outputY + cellR * 0.7, {
                    weight: 0.5, color: colors.magenta,
                    pulse: isActive, pulseProgress: (state.animTime * state.speed * 2 + 0.3) % 1
                });

                // Hidden → Hidden (recurrent) connection
                if (t < N - 1) {
                    const nx = startX + (t + 1) * colW + colW / 2;
                    const isRecurrentActive = isActive || t + 1 === activeStep;

                    ctx.save();
                    ctx.strokeStyle = cellColor;
                    ctx.lineWidth = isRecurrentActive ? 3 : 1.5;
                    ctx.globalAlpha = isRecurrentActive ? 0.9 : 0.35;
                    if (isRecurrentActive) {
                        ctx.shadowColor = cellColor;
                        ctx.shadowBlur = 12;
                    }

                    // Draw thick arrow
                    const arrowY = hiddenY;
                    ctx.beginPath();
                    ctx.moveTo(cx + cellR + 2, arrowY);
                    ctx.lineTo(nx - cellR - 2, arrowY);
                    ctx.stroke();
                    ctx.restore();

                    // Arrowhead
                    draw.arrow(ctx, nx - cellR - 12, arrowY, nx - cellR - 2, arrowY, cellColor, 1.5, 6);

                    // Pulse along recurrent connection
                    if (isActive) {
                        const pulseP = (state.animTime * state.speed * 1.5) % 1;
                        const px = math.lerp(cx + cellR, nx - cellR, pulseP);
                        draw.glowCircle(ctx, px, arrowY, 5, cellColor, 15, 0.9);
                    }
                }

                // Cell state highway (LSTM only)
                if (state.cellType === 'lstm' && t < N - 1) {
                    const nx = startX + (t + 1) * colW + colW / 2;
                    const cellY = hiddenY - cellR - 25;

                    ctx.save();
                    ctx.strokeStyle = colors.green;
                    ctx.lineWidth = 3;
                    ctx.globalAlpha = 0.3;
                    ctx.beginPath();
                    ctx.moveTo(cx + cellR, cellY);
                    ctx.lineTo(nx - cellR, cellY);
                    ctx.stroke();
                    ctx.restore();

                    draw.text(ctx, 'c', (cx + nx) / 2, cellY - 8, {
                        color: colors.green, size: 8, mono: true
                    });

                    if (isActive) {
                        const pulseP = (state.animTime * state.speed * 1.2) % 1;
                        const px = math.lerp(cx + cellR, nx - cellR, pulseP);
                        draw.glowCircle(ctx, px, cellY, 4, colors.green, 10, 0.8);
                    }
                }

                ctx.globalAlpha = 1;
            }

            // Time labels
            draw.text(ctx, 'Time →', W / 2, H - 15, {
                color: colors.muted, size: 11, weight: '600'
            });

            // Legend
            const legY = H - 40;
            const legX = margin;
            draw.circle(ctx, legX, legY, 5, colors.yellow);
            draw.text(ctx, 'Input', legX + 12, legY, { color: colors.yellow, size: 9, align: 'left' });
            draw.circle(ctx, legX + 60, legY, 5, cellColor);
            draw.text(ctx, 'Hidden', legX + 72, legY, { color: cellColor, size: 9, align: 'left' });
            draw.circle(ctx, legX + 130, legY, 5, colors.magenta);
            draw.text(ctx, 'Output', legX + 142, legY, { color: colors.magenta, size: 9, align: 'left' });
        }

        function drawLSTMCellView() {
            const margin = 30;
            const phase = math.clamp(state.animPhase, 0, 1);

            const title = state.cellType === 'lstm' ? 'LSTM Cell Detail' :
                state.cellType === 'gru' ? 'GRU Cell Detail' : 'Simple RNN Cell';
            draw.text(ctx, title, W / 2, 22, {
                color: colors.cyan, size: 16, weight: '700'
            });

            if (state.cellType === 'rnn') {
                drawSimpleRNNCell(margin, phase);
                return;
            }
            if (state.cellType === 'gru') {
                drawGRUCell(margin, phase);
                return;
            }

            // LSTM Cell
            const cx = W * 0.45;
            const cy = H * 0.5;
            const cellW = Math.min(400, W * 0.55);
            const cellH = Math.min(320, H * 0.65);

            // Cell border
            draw.roundRect(ctx, cx - cellW / 2, cy - cellH / 2, cellW, cellH, 12,
                'rgba(12,12,36,0.6)', 'rgba(255,255,255,0.08)');

            // Cell state highway (top)
            const highwayY = cy - cellH / 2 + 35;
            draw.glowLine(ctx, cx - cellW / 2 + 10, highwayY, cx + cellW / 2 - 10, highwayY,
                colors.green, 4, 8);
            draw.text(ctx, 'Cell State (c_t)', cx, highwayY - 15, {
                color: colors.green, size: 11, weight: '600'
            });

            // Gate positions
            const gateR = Math.min(30, cellW * 0.07);
            const gateY = cy + 20;
            const gateSpacing = cellW / 5;
            const step = Math.floor(state.currentStep) % state.seqLength;
            const gates = state.gateValues[step] || { forget: [], input: [], cell: [], output: [] };

            const gateConfigs = [
                { key: 'forget', label: 'Forget\nGate', sym: 'f_t', color: '#ff5252', x: cx - gateSpacing * 1.3, fn: 'σ', desc: 'What to forget from cell state' },
                { key: 'input', label: 'Input\nGate', sym: 'i_t', color: '#ffc72c', x: cx - gateSpacing * 0.4, fn: 'σ', desc: 'What new info to store' },
                { key: 'cell', label: 'Cell\nCandidate', sym: 'c̃_t', color: '#00e676', x: cx + gateSpacing * 0.4, fn: 'tanh', desc: 'New candidate values' },
                { key: 'output', label: 'Output\nGate', sym: 'o_t', color: '#b388ff', x: cx + gateSpacing * 1.3, fn: 'σ', desc: 'What to output' }
            ];

            gateConfigs.forEach((g, idx) => {
                const reveal = phase > idx / 4;
                if (!reveal) return;

                const isSelected = state.selectedGate === g.key;
                const avgVal = g.key === 'forget' ? gates.forget : g.key === 'input' ? gates.input :
                    g.key === 'cell' ? gates.cell : gates.output;
                const mean = avgVal.length > 0 ? avgVal.reduce((s, v) => s + v, 0) / avgVal.length : 0;

                // Gate circle
                ctx.save();
                if (isSelected) {
                    ctx.shadowColor = g.color;
                    ctx.shadowBlur = 25;
                }

                // Background circle
                ctx.beginPath();
                ctx.arc(g.x, gateY, gateR, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(12,12,36,0.9)';
                ctx.fill();

                // Fill proportional to gate value
                ctx.beginPath();
                ctx.arc(g.x, gateY, gateR - 2, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.abs(mean));
                ctx.lineTo(g.x, gateY);
                ctx.closePath();
                ctx.fillStyle = g.color;
                ctx.globalAlpha = 0.3;
                ctx.fill();
                ctx.globalAlpha = 1;

                // Border
                ctx.beginPath();
                ctx.arc(g.x, gateY, gateR, 0, Math.PI * 2);
                ctx.strokeStyle = g.color;
                ctx.lineWidth = isSelected ? 3 : 2;
                ctx.stroke();
                ctx.restore();

                // Function label inside
                draw.text(ctx, g.fn, g.x, gateY, {
                    color: g.color, size: 13, weight: '700', mono: true
                });

                // Gate name below
                const lines = g.label.split('\n');
                lines.forEach((line, li) => {
                    draw.text(ctx, line, g.x, gateY + gateR + 14 + li * 14, {
                        color: g.color, size: 10, weight: '600'
                    });
                });

                // Value
                draw.text(ctx, mean.toFixed(2), g.x, gateY - gateR - 10, {
                    color: g.color, size: 10, mono: true, weight: '700'
                });

                // Connection to cell state highway
                ctx.save();
                ctx.strokeStyle = g.color;
                ctx.lineWidth = 1.5;
                ctx.globalAlpha = 0.5;
                ctx.setLineDash([3, 3]);
                ctx.beginPath();
                ctx.moveTo(g.x, gateY - gateR);
                ctx.lineTo(g.x, highwayY + 5);
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.restore();

                // Operator symbols on highway
                if (g.key === 'forget') {
                    draw.text(ctx, '×', g.x, highwayY, {
                        color: g.color, size: 16, weight: '700'
                    });
                } else if (g.key === 'input') {
                    draw.text(ctx, '×', (g.x + gateConfigs[2].x) / 2 - 15, highwayY, {
                        color: g.color, size: 16, weight: '700'
                    });
                    draw.text(ctx, '+', (gateConfigs[0].x + g.x) / 2 + 10, highwayY, {
                        color: colors.green, size: 16, weight: '700'
                    });
                } else if (g.key === 'output') {
                    draw.text(ctx, '× tanh', g.x + gateR + 10, highwayY, {
                        color: g.color, size: 10, weight: '600', align: 'left', mono: true
                    });
                }
            });

            // Input arrows (from bottom)
            const inputY = cy + cellH / 2 - 15;
            draw.text(ctx, 'h_{t-1}, x_t', cx, inputY + 15, {
                color: colors.muted, size: 11, mono: true
            });
            gateConfigs.forEach(g => {
                draw.arrow(ctx, g.x, inputY - 5, g.x, gateY + gateR + 2, 'rgba(255,255,255,0.15)', 1, 5);
            });

            // Output: h_t arrow
            draw.arrow(ctx, cx + cellW / 2 - 10, highwayY, cx + cellW / 2 + 30, highwayY, colors.cyan, 2, 8);
            draw.text(ctx, 'h_t', cx + cellW / 2 + 45, highwayY, {
                color: colors.cyan, size: 12, weight: '700', mono: true
            });

            // c_{t-1} arrow
            draw.arrow(ctx, cx - cellW / 2 - 30, highwayY, cx - cellW / 2 + 10, highwayY, colors.green, 2, 8);
            draw.text(ctx, 'c_{t-1}', cx - cellW / 2 - 50, highwayY, {
                color: colors.green, size: 11, mono: true
            });

            // Selected gate detail panel
            if (state.selectedGate) {
                const detailX = cx + cellW / 2 + 60;
                const detailY = cy - cellH / 2;
                const detailW = W - detailX - margin;

                if (detailW > 120) {
                    drawGateDetail(detailX, detailY, detailW, state.selectedGate, step, gates);
                }
            }

            // Gate opening animation
            const animGate = Math.floor((state.animTime * 0.5) % 4);
            const animConfig = gateConfigs[animGate];
            if (animConfig) {
                const pulse = 0.5 + 0.5 * Math.sin(state.animTime * 4);
                ctx.save();
                ctx.beginPath();
                ctx.arc(animConfig.x, gateY, gateR + 4, 0, Math.PI * 2);
                ctx.strokeStyle = animConfig.color;
                ctx.lineWidth = 1;
                ctx.globalAlpha = pulse * 0.4;
                ctx.stroke();
                ctx.restore();
            }
        }

        function drawSimpleRNNCell(margin, phase) {
            const cx = W * 0.4;
            const cy = H * 0.5;
            const r = Math.min(50, W * 0.1);

            // Single tanh unit
            ctx.save();
            ctx.shadowColor = colors.green;
            ctx.shadowBlur = 20;
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(12,12,36,0.9)';
            ctx.fill();
            ctx.strokeStyle = colors.green;
            ctx.lineWidth = 3;
            ctx.stroke();
            ctx.restore();

            draw.text(ctx, 'tanh', cx, cy, {
                color: colors.green, size: 18, weight: '700', mono: true
            });

            // Input arrows
            draw.arrow(ctx, cx - r - 80, cy + 40, cx - r - 5, cy + 5, colors.yellow, 2, 8);
            draw.text(ctx, 'x_t', cx - r - 90, cy + 50, {
                color: colors.yellow, size: 13, mono: true, weight: '700'
            });

            draw.arrow(ctx, cx - r - 80, cy - 40, cx - r - 5, cy - 5, colors.cyan, 2, 8);
            draw.text(ctx, 'h_{t-1}', cx - r - 100, cy - 50, {
                color: colors.cyan, size: 13, mono: true, weight: '700'
            });

            // Output
            draw.arrow(ctx, cx + r + 5, cy, cx + r + 80, cy, colors.magenta, 2, 8);
            draw.text(ctx, 'h_t', cx + r + 95, cy, {
                color: colors.magenta, size: 13, mono: true, weight: '700'
            });

            // Recurrent loop
            ctx.save();
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.globalAlpha = 0.5;
            ctx.beginPath();
            ctx.moveTo(cx + r + 40, cy);
            ctx.quadraticCurveTo(cx + r + 60, cy - 100, cx, cy - r - 60);
            ctx.quadraticCurveTo(cx - r - 60, cy - 100, cx - r - 60, cy - 40);
            ctx.stroke();
            ctx.restore();
            draw.text(ctx, 'recurrent', cx, cy - r - 72, {
                color: colors.cyan, size: 9, mono: true
            });

            // Equation
            const eqY = H * 0.8;
            draw.text(ctx, 'h_t = tanh(W_h · h_{t-1} + W_x · x_t + b)', W / 2, eqY, {
                color: colors.white, size: 14, mono: true, weight: '600'
            });
            draw.text(ctx, 'Simple but suffers from vanishing gradients for long sequences', W / 2, eqY + 25, {
                color: colors.muted, size: 11
            });
        }

        function drawGRUCell(margin, phase) {
            const cx = W * 0.4;
            const cy = H * 0.5;
            const gateR = Math.min(30, W * 0.06);

            draw.roundRect(ctx, cx - 160, cy - 120, 320, 240, 12,
                'rgba(12,12,36,0.6)', 'rgba(255,255,255,0.08)');

            // Update gate
            ctx.beginPath();
            ctx.arc(cx - 60, cy - 30, gateR, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(12,12,36,0.9)';
            ctx.fill();
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.stroke();
            draw.text(ctx, 'σ', cx - 60, cy - 30, { color: colors.cyan, size: 14, weight: '700', mono: true });
            draw.text(ctx, 'Update (z_t)', cx - 60, cy - 30 - gateR - 12, {
                color: colors.cyan, size: 10, weight: '600'
            });

            // Reset gate
            ctx.beginPath();
            ctx.arc(cx + 60, cy - 30, gateR, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(12,12,36,0.9)';
            ctx.fill();
            ctx.strokeStyle = colors.magenta;
            ctx.lineWidth = 2;
            ctx.stroke();
            draw.text(ctx, 'σ', cx + 60, cy - 30, { color: colors.magenta, size: 14, weight: '700', mono: true });
            draw.text(ctx, 'Reset (r_t)', cx + 60, cy - 30 - gateR - 12, {
                color: colors.magenta, size: 10, weight: '600'
            });

            // Candidate
            ctx.beginPath();
            ctx.arc(cx, cy + 50, gateR, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(12,12,36,0.9)';
            ctx.fill();
            ctx.strokeStyle = colors.green;
            ctx.lineWidth = 2;
            ctx.stroke();
            draw.text(ctx, 'tanh', cx, cy + 50, { color: colors.green, size: 11, weight: '700', mono: true });
            draw.text(ctx, 'Candidate (h̃_t)', cx, cy + 50 + gateR + 12, {
                color: colors.green, size: 10, weight: '600'
            });

            // Connections
            draw.line(ctx, cx - 60, cy - 30 + gateR, cx - 60, cy + 50 - gateR, 'rgba(0,229,255,0.3)', 1.5, [3, 3]);
            draw.line(ctx, cx + 60, cy - 30 + gateR, cx + 30, cy + 50 - gateR, 'rgba(255,45,120,0.3)', 1.5, [3, 3]);

            // Equation
            const eqY = H * 0.85;
            draw.text(ctx, 'h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ h̃_t', W / 2, eqY, {
                color: colors.white, size: 14, mono: true, weight: '600'
            });
            draw.text(ctx, 'GRU: Simpler than LSTM with only 2 gates (update + reset)', W / 2, eqY + 25, {
                color: colors.muted, size: 11
            });
        }

        function drawGateDetail(x, y, w, key, step, gates) {
            draw.roundRect(ctx, x, y, w, 250, 8, 'rgba(12,12,36,0.95)', 'rgba(255,255,255,0.08)');

            const px = x + 12;
            let py = y + 25;

            const info = {
                forget: {
                    title: 'Forget Gate (f_t)',
                    eq: 'f_t = σ(W_f·[h_{t-1}, x_t] + b_f)',
                    color: '#ff5252',
                    desc: 'Controls what to discard from cell state.\nValues near 0 = forget, near 1 = remember.',
                    vals: gates.forget
                },
                input: {
                    title: 'Input Gate (i_t)',
                    eq: 'i_t = σ(W_i·[h_{t-1}, x_t] + b_i)',
                    color: '#ffc72c',
                    desc: 'Controls what new information to add.\nModulates the candidate cell state.',
                    vals: gates.input
                },
                cell: {
                    title: 'Cell Candidate (c̃_t)',
                    eq: 'c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c)',
                    color: '#00e676',
                    desc: 'Proposes new candidate values for\nthe cell state.',
                    vals: gates.cell
                },
                output: {
                    title: 'Output Gate (o_t)',
                    eq: 'o_t = σ(W_o·[h_{t-1}, x_t] + b_o)',
                    color: '#b388ff',
                    desc: 'Controls what parts of cell state\nbecome the hidden state output.',
                    vals: gates.output
                }
            };

            const g = info[key];
            if (!g) return;

            draw.text(ctx, g.title, px, py, {
                color: g.color, size: 12, weight: '700', align: 'left'
            });
            py += 25;

            draw.text(ctx, g.eq, px, py, {
                color: colors.white, size: 10, align: 'left', mono: true
            });
            py += 25;

            g.desc.split('\n').forEach(line => {
                draw.text(ctx, line, px, py, {
                    color: colors.muted, size: 10, align: 'left'
                });
                py += 16;
            });
            py += 10;

            // Value bars
            draw.text(ctx, `Step ${step} values:`, px, py, {
                color: colors.muted, size: 9, align: 'left', mono: true
            });
            py += 16;

            const barMaxW = w - 40;
            g.vals.forEach((v, i) => {
                if (i >= 6) return;
                const barW = Math.abs(v) * barMaxW;
                draw.roundRect(ctx, px, py, barW, 10, 3, g.color);
                draw.text(ctx, v.toFixed(3), px + barW + 6, py + 5, {
                    color: g.color, size: 8, align: 'left', mono: true
                });
                py += 16;
            });
        }

        function drawSequenceView() {
            const N = state.seqLength;
            const margin = 50;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, 'Sequence Processing & Hidden State Evolution', W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            // Top: Input / prediction plot
            const plotX = margin;
            const plotY = 50;
            const plotW = W - margin * 2;
            const plotH = H * 0.3;

            draw.roundRect(ctx, plotX, plotY, plotW, plotH, 8, 'rgba(12,12,36,0.6)', 'rgba(255,255,255,0.05)');

            // Axes
            draw.line(ctx, plotX + 30, plotY + plotH - 20, plotX + plotW - 10, plotY + plotH - 20, 'rgba(255,255,255,0.1)', 1);
            draw.line(ctx, plotX + 30, plotY + 10, plotX + 30, plotY + plotH - 20, 'rgba(255,255,255,0.1)', 1);

            const stepW = (plotW - 50) / N;
            const chartH = plotH - 40;
            const chartBase = plotY + plotH - 25;

            for (let t = 0; t < N; t++) {
                const x = plotX + 35 + t * stepW + stepW / 2;
                const revealT = phase > t / N;
                if (!revealT) continue;

                // Input (bar)
                const inH = state.inputs[t] * chartH * 0.9;
                ctx.globalAlpha = 0.5;
                draw.roundRect(ctx, x - stepW * 0.15, chartBase - inH, stepW * 0.3, inH, 2, colors.yellow);
                ctx.globalAlpha = 1;

                // Prediction (dot + line)
                if (state.predictions[t] !== undefined) {
                    const predY = chartBase - state.predictions[t] * chartH * 0.9;
                    draw.glowCircle(ctx, x + stepW * 0.15, predY, 4, colors.magenta, 8, 0.7);

                    if (t > 0 && state.predictions[t - 1] !== undefined) {
                        const prevX = plotX + 35 + (t - 1) * stepW + stepW / 2 + stepW * 0.15;
                        const prevY = chartBase - state.predictions[t - 1] * chartH * 0.9;
                        draw.line(ctx, prevX, prevY, x + stepW * 0.15, predY, colors.magenta, 1.5);
                    }
                }

                // Time label
                draw.text(ctx, `t=${t}`, x, chartBase + 12, {
                    color: colors.muted, size: 8, mono: true
                });
            }

            // Legend
            draw.circle(ctx, plotX + plotW - 120, plotY + 15, 4, colors.yellow);
            draw.text(ctx, 'Input', plotX + plotW - 108, plotY + 15, { color: colors.yellow, size: 9, align: 'left' });
            draw.circle(ctx, plotX + plotW - 60, plotY + 15, 4, colors.magenta);
            draw.text(ctx, 'Pred', plotX + plotW - 48, plotY + 15, { color: colors.magenta, size: 9, align: 'left' });

            // Bottom: Hidden state heatmap
            const hmY = plotY + plotH + 35;
            draw.text(ctx, 'Hidden State Evolution (h_t)', W / 2, hmY - 10, {
                color: colors.green, size: 12, weight: '600'
            });

            const hs = state.hiddenSize;
            const hmCellW = Math.min(40, (plotW - 60) / N);
            const hmCellH = Math.min(30, (H - hmY - 60) / hs);
            const hmX = (W - hmCellW * N) / 2;
            const hmStartY = hmY + 10;

            // Dimension labels
            for (let i = 0; i < hs; i++) {
                draw.text(ctx, `h[${i}]`, hmX - 8, hmStartY + i * hmCellH + hmCellH / 2, {
                    color: colors.muted, size: 8, align: 'right', mono: true
                });
            }

            // Time labels
            for (let t = 0; t < N; t++) {
                draw.text(ctx, `t${t}`, hmX + t * hmCellW + hmCellW / 2, hmStartY - 8, {
                    color: colors.muted, size: 8, mono: true
                });
            }

            for (let t = 0; t < N; t++) {
                const revealT = phase > t / N;
                if (!revealT) continue;
                const h = state.hiddenStates[t + 1];
                if (!h) continue;

                for (let i = 0; i < hs; i++) {
                    const val = (h[i] + 1) / 2; // normalize tanh output to 0-1
                    draw.heatmapCell(ctx, hmX + t * hmCellW, hmStartY + i * hmCellH,
                        hmCellW - 1, hmCellH - 1, math.clamp(val, 0, 1), {
                            colormap: 'coolwarm', border: true
                        });
                }
            }

            // Active step highlight
            const activeStep = Math.floor(state.currentStep) % N;
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.strokeRect(hmX + activeStep * hmCellW - 1, hmStartY - 1,
                hmCellW + 1, hs * hmCellH + 1);
        }

        function drawGradientView() {
            const N = state.seqLength;
            const margin = 50;
            const phase = math.clamp(state.animPhase, 0, 1);

            draw.text(ctx, 'Vanishing Gradient Problem', W / 2, 20, {
                color: colors.cyan, size: 16, weight: '700'
            });

            draw.text(ctx, 'Gradient magnitude during backpropagation through time', W / 2, 42, {
                color: colors.muted, size: 11
            });

            // Bar chart comparing RNN vs LSTM gradients
            const plotX = margin + 30;
            const plotY = 70;
            const plotW = W - margin * 2 - 30;
            const plotH = H * 0.35;
            const barGroupW = plotW / N;
            const barW = barGroupW * 0.3;

            // Axes
            draw.line(ctx, plotX, plotY + plotH, plotX + plotW, plotY + plotH, 'rgba(255,255,255,0.15)', 1);
            draw.line(ctx, plotX, plotY, plotX, plotY + plotH, 'rgba(255,255,255,0.15)', 1);

            // Y-axis labels
            for (let i = 0; i <= 4; i++) {
                const val = i / 4;
                const y = plotY + plotH - val * plotH;
                draw.text(ctx, val.toFixed(1), plotX - 15, y, {
                    color: colors.muted, size: 8, mono: true
                });
                if (i > 0) {
                    draw.line(ctx, plotX, y, plotX + plotW, y, 'rgba(255,255,255,0.04)', 1);
                }
            }

            draw.text(ctx, '|∇|', plotX - 25, plotY + plotH / 2, {
                color: colors.muted, size: 10, mono: true
            });

            for (let t = 0; t < N; t++) {
                const revealT = phase > t / N;
                if (!revealT) continue;

                const gx = plotX + t * barGroupW + barGroupW * 0.15;

                // RNN gradient (fading)
                const rnnGrad = state.gradients[t];
                const rnnH = rnnGrad * plotH;
                const rnnAlpha = math.clamp(rnnGrad, 0.15, 1);

                ctx.save();
                ctx.globalAlpha = rnnAlpha;
                ctx.shadowColor = '#ff5252';
                ctx.shadowBlur = rnnGrad * 10;
                draw.roundRect(ctx, gx, plotY + plotH - rnnH, barW, rnnH, 3, '#ff5252');
                ctx.restore();

                // LSTM gradient (staying strong)
                const lstmGrad = state.lstmGradients[t];
                const lstmH = lstmGrad * plotH;

                ctx.save();
                ctx.shadowColor = colors.cyan;
                ctx.shadowBlur = lstmGrad * 10;
                draw.roundRect(ctx, gx + barW + 4, plotY + plotH - lstmH, barW, lstmH, 3, colors.cyan);
                ctx.restore();

                // Time step label
                draw.text(ctx, `t=${t}`, gx + barW, plotY + plotH + 14, {
                    color: colors.muted, size: 9, mono: true
                });
            }

            // Legend
            const legY = plotY - 5;
            draw.roundRect(ctx, W / 2 - 100, legY - 8, 16, 10, 2, '#ff5252');
            draw.text(ctx, `Simple RNN`, W / 2 - 80, legY - 3, {
                color: '#ff5252', size: 10, align: 'left', weight: '600'
            });
            draw.roundRect(ctx, W / 2 + 20, legY - 8, 16, 10, 2, colors.cyan);
            draw.text(ctx, 'LSTM', W / 2 + 42, legY - 3, {
                color: colors.cyan, size: 10, align: 'left', weight: '600'
            });

            // Animated gradient flow visualization
            const flowY = plotY + plotH + 50;
            draw.text(ctx, 'Gradient Flow Through Time (backpropagation)', W / 2, flowY, {
                color: colors.yellow, size: 12, weight: '600'
            });

            const flowStartY = flowY + 25;
            const cellR = 20;
            const cellSpacing = (plotW - cellR * 2) / (N - 1);

            // RNN gradient flow (top row)
            draw.text(ctx, 'RNN:', plotX - 25, flowStartY + cellR, {
                color: '#ff5252', size: 10, align: 'right', weight: '600'
            });

            for (let t = 0; t < N; t++) {
                const cx = plotX + t * cellSpacing + cellR;
                const rnnGrad = state.gradients[t];
                const fadeAlpha = math.clamp(rnnGrad, 0.1, 1);

                ctx.globalAlpha = fadeAlpha;
                draw.neuron(ctx, cx, flowStartY + cellR, cellR, {
                    activation: rnnGrad, color: '#ff5252', label: `h${t}`
                });
                ctx.globalAlpha = 1;

                // Arrow showing gradient magnitude
                if (t > 0) {
                    const prevX = plotX + (t - 1) * cellSpacing + cellR;
                    const arrowAlpha = math.clamp(rnnGrad, 0.05, 0.8);
                    ctx.globalAlpha = arrowAlpha;
                    draw.arrow(ctx, cx - cellR - 2, flowStartY + cellR,
                        prevX + cellR + 2, flowStartY + cellR, '#ff5252',
                        math.clamp(rnnGrad * 3, 0.5, 3), 5);
                    ctx.globalAlpha = 1;
                }
            }

            // LSTM gradient flow (bottom row)
            const lstmFlowY = flowStartY + cellR * 2 + 30;
            draw.text(ctx, 'LSTM:', plotX - 25, lstmFlowY + cellR, {
                color: colors.cyan, size: 10, align: 'right', weight: '600'
            });

            for (let t = 0; t < N; t++) {
                const cx = plotX + t * cellSpacing + cellR;
                const lstmGrad = state.lstmGradients[t];

                draw.neuron(ctx, cx, lstmFlowY + cellR, cellR, {
                    activation: lstmGrad, color: colors.cyan, label: `h${t}`, glow: true
                });

                if (t > 0) {
                    const prevX = plotX + (t - 1) * cellSpacing + cellR;
                    ctx.globalAlpha = math.clamp(lstmGrad, 0.3, 0.9);
                    draw.arrow(ctx, cx - cellR - 2, lstmFlowY + cellR,
                        prevX + cellR + 2, lstmFlowY + cellR, colors.cyan,
                        math.clamp(lstmGrad * 3, 1, 3), 5);
                    ctx.globalAlpha = 1;
                }
            }

            // Backprop direction
            draw.text(ctx, '← Gradient flows backward', plotX + plotW / 2, lstmFlowY + cellR * 2 + 20, {
                color: colors.muted, size: 10
            });

            // Explanation
            const expY = lstmFlowY + cellR * 2 + 45;
            draw.roundRect(ctx, margin, expY, W - margin * 2, 50, 6, 'rgba(12,12,36,0.8)', 'rgba(255,255,255,0.05)');
            draw.text(ctx, 'RNN gradients vanish exponentially — LSTM cell state acts as a gradient highway,', W / 2, expY + 18, {
                color: colors.muted, size: 10
            });
            draw.text(ctx, 'allowing gradients to flow unimpeded through the forget gate.', W / 2, expY + 34, {
                color: colors.muted, size: 10
            });
        }

        // ---- Main render ----
        function render(time) {
            state.animTime = time * 0.001;
            if (state.playing) {
                state.animPhase = math.clamp(state.animPhase + 0.006 * state.speed, 0, 1.5);
                state.currentStep += 0.015 * state.speed;
            }

            draw.clear(ctx);
            draw.grid(ctx, W, H, 50, 'rgba(255,255,255,0.015)');

            switch (state.view) {
                case 'unrolled': drawUnrolledView(); break;
                case 'cell': drawLSTMCellView(); break;
                case 'sequence': drawSequenceView(); break;
                case 'gradient': drawGradientView(); break;
            }
        }

        // ---- Mouse interaction ----
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;

            if (state.view === 'cell' && state.cellType === 'lstm') {
                // Check gate clicks
                const cx = W * 0.45;
                const cy = H * 0.5;
                const cellW = Math.min(400, W * 0.55);
                const gateR = Math.min(30, cellW * 0.07);
                const gateY = cy + 20;
                const gateSpacing = cellW / 5;

                const gatePositions = [
                    { key: 'forget', x: cx - gateSpacing * 1.3 },
                    { key: 'input', x: cx - gateSpacing * 0.4 },
                    { key: 'cell', x: cx + gateSpacing * 0.4 },
                    { key: 'output', x: cx + gateSpacing * 1.3 }
                ];

                state.selectedGate = null;
                for (const g of gatePositions) {
                    const dx = x - g.x;
                    const dy = y - gateY;
                    if (dx * dx + dy * dy < (gateR + 10) * (gateR + 10)) {
                        state.selectedGate = g.key;

                        const step = Math.floor(state.currentStep) % state.seqLength;
                        const gates = state.gateValues[step];
                        if (gates) {
                            const vals = gates[g.key];
                            const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
                            const eqs = {
                                forget: `f_t = \\sigma(W_f [h_{t-1}, x_t] + b_f) = ${mean.toFixed(3)}`,
                                input: `i_t = \\sigma(W_i [h_{t-1}, x_t] + b_i) = ${mean.toFixed(3)}`,
                                cell: `\\tilde{c}_t = \\tanh(W_c [h_{t-1}, x_t] + b_c) = ${mean.toFixed(3)}`,
                                output: `o_t = \\sigma(W_o [h_{t-1}, x_t] + b_o) = ${mean.toFixed(3)}`
                            };
                            tooltip.show(e.clientX, e.clientY, g.key + ' gate', eqs[g.key]);
                        }
                        break;
                    }
                }
                if (!state.selectedGate) {
                    tooltip.hide();
                }
            }
        });

        canvas.addEventListener('mouseleave', () => {
            tooltip.hide();
        });

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewBtns = ui.buttonGroup([
            ui.button('Unrolled', { onClick: () => { state.view = 'unrolled'; state.animPhase = 0; }, variant: 'primary' }),
            ui.button('Cell', { onClick: () => { state.view = 'cell'; state.animPhase = 0; state.selectedGate = null; } }),
            ui.button('Sequence', { onClick: () => { state.view = 'sequence'; state.animPhase = 0; } }),
            ui.button('Gradient', { onClick: () => { state.view = 'gradient'; state.animPhase = 0; } })
        ]);
        viewSection.appendChild(viewBtns);
        controls.appendChild(viewSection);

        const cellSection = ui.section('Cell Type');
        cellSection.appendChild(ui.select('Architecture', {
            options: [
                { label: 'LSTM', value: 'lstm' },
                { label: 'Simple RNN', value: 'rnn' },
                { label: 'GRU', value: 'gru' }
            ],
            value: 'lstm',
            onChange: v => { state.cellType = v; state.selectedGate = null; generateSequence(); state.animPhase = 0; }
        }));
        controls.appendChild(cellSection);

        const paramSection = ui.section('Parameters');
        paramSection.appendChild(ui.slider('Sequence Length', {
            min: 3, max: 12, value: 8, step: 1,
            onChange: v => { state.seqLength = Math.round(v); generateSequence(); state.animPhase = 0; }
        }));
        paramSection.appendChild(ui.slider('Hidden Size', {
            min: 2, max: 12, value: 6, step: 1,
            onChange: v => { state.hiddenSize = Math.round(v); generateSequence(); state.animPhase = 0; }
        }));
        paramSection.appendChild(ui.slider('Speed', {
            min: 0.2, max: 3, value: 1, step: 0.1,
            onChange: v => { state.speed = v; }
        }));
        controls.appendChild(paramSection);

        const playSection = ui.section('Playback');
        const playback = ui.playback({
            onPlay: () => { state.playing = true; },
            onPause: () => { state.playing = false; },
            onStep: () => {
                state.currentStep += 1;
                state.animPhase = math.clamp(state.animPhase + 0.15, 0, 1.5);
            },
            onReset: () => {
                state.animPhase = 0;
                state.currentStep = 0;
                generateSequence();
            }
        });
        playSection.appendChild(playback);
        controls.appendChild(playSection);

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Simple RNN',
            'h_t = \\tanh(W_h h_{t-1} + W_x x_t + b)',
            'Hidden state is a nonlinear combination of previous hidden state and current input.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'LSTM — Forget Gate',
            'f_t = \\sigma(W_f \\cdot [h_{t-1}, x_t] + b_f)',
            'Controls what information to discard from the cell state. Values near 0 mean "forget".'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'LSTM — Input Gate',
            'i_t = \\sigma(W_i \\cdot [h_{t-1}, x_t] + b_i)',
            'Controls what new information to store in the cell state.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'LSTM — Cell Update',
            'c_t = f_t \\odot c_{t-1} + i_t \\odot \\tilde{c}_t',
            'Cell state is updated by forgetting old info and adding new candidate values.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'LSTM — Output Gate',
            'o_t = \\sigma(W_o \\cdot [h_{t-1}, x_t] + b_o), \\quad h_t = o_t \\odot \\tanh(c_t)',
            'Output gate filters the cell state to produce the hidden state.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'GRU — Update & Reset',
            'z_t = \\sigma(W_z x_t + U_z h_{t-1}), \\quad r_t = \\sigma(W_r x_t + U_r h_{t-1})',
            'GRU uses only two gates — update (z) and reset (r) — making it simpler than LSTM.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'GRU — Hidden State',
            'h_t = (1 - z_t) \\odot h_{t-1} + z_t \\odot \\tilde{h}_t',
            'Update gate interpolates between previous and candidate hidden state.'
        ));

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Recurrent Neural Networks</strong> process sequential data by maintaining a hidden state that is updated at each time step, giving the network a form of memory.', [
                {
                    title: 'Sequential Data',
                    content: 'RNNs are designed for sequences: text, time series, audio, video. The hidden state accumulates information from all previous time steps, enabling context-aware processing.'
                },
                {
                    title: 'The Vanishing Gradient Problem',
                    list: [
                        'In simple RNNs, gradients shrink exponentially during backpropagation through time',
                        'After ~10-20 steps, gradients effectively vanish — the network cannot learn long-range dependencies',
                        'This is because repeated multiplication by the weight matrix causes exponential decay (or explosion)'
                    ]
                },
                {
                    title: 'LSTM: The Solution',
                    list: [
                        'The <strong>cell state</strong> acts as a gradient highway — information flows with minimal transformation',
                        'The <strong>forget gate</strong> learns when to clear old information',
                        'The <strong>input gate</strong> learns when to write new information',
                        'The <strong>output gate</strong> learns when to expose internal state',
                        'Additive cell state updates (not multiplicative) preserve gradients'
                    ]
                },
                {
                    title: 'GRU: A Simplification',
                    content: 'The Gated Recurrent Unit merges the forget and input gates into a single "update" gate and merges the cell/hidden state. Fewer parameters, often comparable performance to LSTM.'
                },
                {
                    title: 'Modern Context',
                    content: 'While Transformers have largely replaced RNNs for NLP, LSTM/GRU remain important for streaming data, low-latency applications, and when sequence length is unbounded. State-space models (Mamba, S4) combine benefits of both architectures.'
                }
            ]
        ));

        // ---- Animation ----
        const stopAnim = animate(render);

        return { stopAnim };
    },

    destroy() {
        if (this._stopAnim) this._stopAnim();
        NeuroViz.tooltip.hide();
    },

    resize() {
        // handled in render loop
    }
});
