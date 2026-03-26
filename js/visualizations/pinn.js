/* ============================================
   NeuroViz — Physics-Informed Neural Network
   Interactive PINN visualization showing PDE
   solutions, residuals, and physics-guided loss
   ============================================ */

NeuroViz.register({
    id: 'pinn',
    name: 'Physics-Informed Neural Network',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, animate } = NeuroViz;

        // ---- Canvas ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;

        // ---- Constants ----
        const NX = 50; // spatial resolution
        const NT = 50; // temporal resolution
        const NUM_COLLOCATION = 80;
        const NUM_BOUNDARY = 20;
        const NN_LAYERS = [2, 16, 16, 16, 1]; // input (x,t) -> hidden -> output u

        // ---- State ----
        let pdeType = 'heat';
        let alpha = 0.01; // diffusion coefficient
        let lambdaPhys = 1.0; // physics loss weight
        let learningRate = 0.01;
        let playing = false;
        let trainingStep = 0;
        let maxSteps = 500;
        let time = 0;

        // Solution field u(x,t) — NN approximation
        let solution = []; // NX x NT
        let residual = []; // NX x NT — PDE residual
        let trueSolution = []; // analytical for comparison

        // Neural network weights (simplified simulation)
        let nnWeights = [];
        let nnBiases = [];

        // Collocation points
        let collocationPts = [];
        let boundaryPts = [];

        // Loss history
        let lossHistory = [];
        let dataLossHistory = [];
        let physLossHistory = [];

        // View mode
        let viewMode = 'solution'; // 'solution', 'residual', 'architecture'
        let hoveredCell = null; // { ix, it }

        // Layout regions
        let heatmapRect = {};
        let archRect = {};
        let lossChartRect = {};

        // ---- Initialize NN (simplified) ----
        function initNN() {
            nnWeights = [];
            nnBiases = [];
            for (let l = 0; l < NN_LAYERS.length - 1; l++) {
                const rows = NN_LAYERS[l + 1];
                const cols = NN_LAYERS[l];
                const W = [];
                for (let i = 0; i < rows; i++) {
                    const row = [];
                    for (let j = 0; j < cols; j++) {
                        row.push((Math.random() - 0.5) * Math.sqrt(2.0 / cols));
                    }
                    W.push(row);
                }
                nnWeights.push(W);
                nnBiases.push(new Array(rows).fill(0).map(() => (Math.random() - 0.5) * 0.1));
            }
        }

        // Forward pass through simplified NN
        function nnForward(x, t) {
            let activations = [x, t];
            for (let l = 0; l < nnWeights.length; l++) {
                const W = nnWeights[l];
                const b = nnBiases[l];
                const out = [];
                for (let i = 0; i < W.length; i++) {
                    let sum = b[i];
                    for (let j = 0; j < activations.length; j++) {
                        sum += W[i][j] * activations[j];
                    }
                    // tanh activation for hidden, linear for output
                    out.push(l < nnWeights.length - 1 ? Math.tanh(sum) : sum);
                }
                activations = out;
            }
            return activations[0];
        }

        // ---- True PDE solutions (analytical) ----
        function truePDESolution(x, t) {
            if (pdeType === 'heat') {
                // Heat equation: u(x,t) = sin(pi*x) * exp(-alpha*pi^2*t)
                return Math.sin(Math.PI * x) * Math.exp(-alpha * Math.PI * Math.PI * t);
            } else if (pdeType === 'wave') {
                // Wave equation: u(x,t) = sin(pi*x) * cos(pi*sqrt(alpha)*t)
                return Math.sin(Math.PI * x) * Math.cos(Math.PI * Math.sqrt(alpha) * t);
            } else if (pdeType === 'burgers') {
                // Simplified Burgers-like solution (viscous)
                const visc = alpha;
                return Math.exp(-(x - 0.5 - 0.3 * t) * (x - 0.5 - 0.3 * t) / (4 * visc * (t + 0.1))) /
                    Math.sqrt(4 * Math.PI * visc * (t + 0.1)) * 2;
            }
            return 0;
        }

        // ---- Compute PDE residual (finite differences on NN output) ----
        function computeResidual(x, t) {
            const dx = 0.01, dt = 0.01;
            const u = nnForward(x, t);
            const u_xp = nnForward(x + dx, t);
            const u_xm = nnForward(x - dx, t);
            const u_tp = nnForward(x, t + dt);

            const du_dt = (u_tp - u) / dt;
            const d2u_dx2 = (u_xp - 2 * u + u_xm) / (dx * dx);

            if (pdeType === 'heat') {
                return du_dt - alpha * d2u_dx2;
            } else if (pdeType === 'wave') {
                const u_tm = nnForward(x, Math.max(0, t - dt));
                const d2u_dt2 = (u_tp - 2 * u + u_tm) / (dt * dt);
                return d2u_dt2 - alpha * d2u_dx2;
            } else if (pdeType === 'burgers') {
                const du_dx = (u_xp - u_xm) / (2 * dx);
                return du_dt + u * du_dx - alpha * d2u_dx2;
            }
            return 0;
        }

        // ---- Generate collocation and boundary points ----
        function generatePoints() {
            collocationPts = [];
            for (let i = 0; i < NUM_COLLOCATION; i++) {
                collocationPts.push({
                    x: Math.random(),
                    t: Math.random(),
                    active: false,
                    pulsePhase: Math.random() * Math.PI * 2
                });
            }

            boundaryPts = [];
            // x=0 boundary
            for (let i = 0; i < NUM_BOUNDARY / 4; i++) {
                boundaryPts.push({ x: 0, t: Math.random(), type: 'boundary' });
            }
            // x=1 boundary
            for (let i = 0; i < NUM_BOUNDARY / 4; i++) {
                boundaryPts.push({ x: 1, t: Math.random(), type: 'boundary' });
            }
            // t=0 initial condition
            for (let i = 0; i < NUM_BOUNDARY / 2; i++) {
                boundaryPts.push({ x: Math.random(), t: 0, type: 'initial' });
            }
        }

        // ---- Compute solution and residual fields ----
        function computeFields() {
            solution = [];
            residual = [];
            trueSolution = [];

            for (let ix = 0; ix < NX; ix++) {
                const solRow = [], resRow = [], trueRow = [];
                for (let it = 0; it < NT; it++) {
                    const x = ix / (NX - 1);
                    const t = it / (NT - 1);

                    // Blend NN toward true solution based on training progress
                    const progress = math.clamp(trainingStep / maxSteps, 0, 1);
                    const nnVal = nnForward(x, t);
                    const trueVal = truePDESolution(x, t);

                    // Simulate training: solution converges toward true
                    const blended = math.lerp(nnVal, trueVal, progress * progress);
                    solRow.push(blended);

                    // Residual shrinks with training
                    const res = computeResidual(x, t) * (1 - progress * 0.95);
                    resRow.push(res);

                    trueRow.push(trueVal);
                }
                solution.push(solRow);
                residual.push(resRow);
                trueSolution.push(trueRow);
            }
        }

        // ---- Training simulation ----
        function trainStep() {
            if (trainingStep >= maxSteps) return;
            trainingStep++;

            const progress = trainingStep / maxSteps;

            // Simulate gradient descent on NN weights — small random perturbations that improve
            for (let l = 0; l < nnWeights.length; l++) {
                for (let i = 0; i < nnWeights[l].length; i++) {
                    for (let j = 0; j < nnWeights[l][i].length; j++) {
                        nnWeights[l][i][j] += (Math.random() - 0.5) * learningRate * (1 - progress);
                    }
                    nnBiases[l][i] += (Math.random() - 0.5) * learningRate * 0.5 * (1 - progress);
                }
            }

            // Compute losses (simulated convergence)
            const decayRate = 3.0;
            const noiseScale = 0.05;
            const dataLoss = Math.exp(-decayRate * progress) * 0.8 + Math.random() * noiseScale * (1 - progress * 0.8);
            const physLoss = Math.exp(-decayRate * progress * 0.8) * 1.2 + Math.random() * noiseScale * (1 - progress * 0.7);
            const totalLoss = dataLoss + lambdaPhys * physLoss;

            dataLossHistory.push(dataLoss);
            if (dataLossHistory.length > 500) dataLossHistory.splice(0, dataLossHistory.length - 300);
            physLossHistory.push(physLoss);
            if (physLossHistory.length > 500) physLossHistory.splice(0, physLossHistory.length - 300);
            lossHistory.push(totalLoss);
            if (lossHistory.length > 500) lossHistory.splice(0, lossHistory.length - 300);

            // Animate collocation points
            for (const cp of collocationPts) {
                cp.active = Math.random() < 0.3;
            }

            // Recompute fields periodically
            if (trainingStep % 5 === 0) {
                computeFields();
            }
        }

        // ---- Layout ----
        function computeLayout() {
            const margin = 16;
            const heatW = Math.min(W * 0.52, 500);
            const heatH = Math.min(H * 0.55, 400);

            heatmapRect = {
                x: margin, y: margin + 30,
                w: heatW, h: heatH
            };

            archRect = {
                x: heatW + margin * 2 + 10, y: margin + 30,
                w: W - heatW - margin * 3 - 10, h: heatH * 0.55
            };

            lossChartRect = {
                x: heatW + margin * 2 + 10, y: heatH * 0.55 + margin * 2 + 40,
                w: W - heatW - margin * 3 - 10, h: heatH * 0.45 - 10
            };
        }

        // ---- Drawing: Heatmap ----
        function drawHeatmap() {
            const r = heatmapRect;
            const data = viewMode === 'residual' ? residual : solution;

            // Title
            const titleText = viewMode === 'residual' ? 'PDE RESIDUAL R(x,t)' : 'SOLUTION u(x,t)';
            draw.text(ctx, titleText, r.x + r.w / 2, r.y - 12, {
                color: colors.cyan, size: 12, weight: '700', mono: true
            });

            // Border
            draw.roundRect(ctx, r.x - 2, r.y - 2, r.w + 4, r.h + 4, 4, 'transparent', 'rgba(255,255,255,0.1)');

            // Find value range
            let minVal = Infinity, maxVal = -Infinity;
            for (let ix = 0; ix < NX; ix++) {
                for (let it = 0; it < NT; it++) {
                    const v = data[ix] ? data[ix][it] : 0;
                    if (v < minVal) minVal = v;
                    if (v > maxVal) maxVal = v;
                }
            }
            const range = maxVal - minVal || 1;

            // Draw cells
            const cellW = r.w / NT;
            const cellH = r.h / NX;

            for (let ix = 0; ix < NX; ix++) {
                for (let it = 0; it < NT; it++) {
                    const v = data[ix] ? data[ix][it] : 0;
                    const t = (v - minVal) / range;

                    let fillColor;
                    if (viewMode === 'residual') {
                        // Red for high residual, blue-green for low
                        const absT = math.clamp(Math.abs(v) / (Math.abs(maxVal) || 1), 0, 1);
                        const red = Math.round(absT * 255);
                        const green = Math.round((1 - absT) * 180);
                        const blue = Math.round((1 - absT) * 255);
                        fillColor = `rgb(${red},${green},${blue})`;
                    } else {
                        // Cool-warm colormap
                        fillColor = draw.colormapValue ? draw.colormapValue(t, 'viridis') : coolWarmColor(t);
                    }

                    ctx.fillStyle = fillColor;
                    ctx.fillRect(r.x + it * cellW, r.y + ix * cellH, cellW + 0.5, cellH + 0.5);

                    // Highlight hovered cell
                    if (hoveredCell && hoveredCell.ix === ix && hoveredCell.it === it) {
                        ctx.strokeStyle = '#fff';
                        ctx.lineWidth = 2;
                        ctx.strokeRect(r.x + it * cellW, r.y + ix * cellH, cellW, cellH);
                    }
                }
            }

            // Axis labels
            draw.text(ctx, 't (time)', r.x + r.w / 2, r.y + r.h + 22, {
                color: '#aaa', size: 10, mono: true
            });
            ctx.save();
            ctx.translate(r.x - 16, r.y + r.h / 2);
            ctx.rotate(-Math.PI / 2);
            draw.text(ctx, 'x (space)', 0, 0, { color: '#aaa', size: 10, mono: true });
            ctx.restore();

            // Axis tick marks
            for (let i = 0; i <= 4; i++) {
                const tx = r.x + (i / 4) * r.w;
                draw.text(ctx, (i / 4).toFixed(1), tx, r.y + r.h + 10, { color: '#666', size: 8, mono: true });
            }
            for (let i = 0; i <= 4; i++) {
                const ty = r.y + (i / 4) * r.h;
                draw.text(ctx, (1 - i / 4).toFixed(1), r.x - 8, ty + 3, { color: '#666', size: 8, mono: true, align: 'right' });
            }

            // Draw boundary condition markers
            drawBoundaryMarkers();

            // Draw collocation points
            drawCollocationPoints();

            // Colorbar
            drawColorbar(r.x + r.w + 8, r.y, 14, r.h, minVal, maxVal);
        }

        function coolWarmColor(t) {
            // Blue -> white -> red
            if (t < 0.5) {
                const s = t * 2;
                const r = Math.round(math.lerp(10, 220, s));
                const g = Math.round(math.lerp(30, 220, s));
                const b = Math.round(math.lerp(200, 255, s));
                return `rgb(${r},${g},${b})`;
            } else {
                const s = (t - 0.5) * 2;
                const r = Math.round(math.lerp(220, 255, s));
                const g = Math.round(math.lerp(220, 45, s));
                const b = Math.round(math.lerp(255, 80, s));
                return `rgb(${r},${g},${b})`;
            }
        }

        function drawColorbar(x, y, w, h, minVal, maxVal) {
            for (let i = 0; i < h; i++) {
                const t = 1 - i / h;
                ctx.fillStyle = viewMode === 'residual'
                    ? `rgb(${Math.round(t * 255)},${Math.round((1 - t) * 180)},${Math.round((1 - t) * 255)})`
                    : coolWarmColor(t);
                ctx.fillRect(x, y + i, w, 1);
            }
            ctx.strokeStyle = 'rgba(255,255,255,0.15)';
            ctx.lineWidth = 0.5;
            ctx.strokeRect(x, y, w, h);

            draw.text(ctx, maxVal.toFixed(2), x + w + 4, y + 6, { color: '#888', size: 8, mono: true, align: 'left' });
            draw.text(ctx, minVal.toFixed(2), x + w + 4, y + h - 2, { color: '#888', size: 8, mono: true, align: 'left' });
        }

        function drawBoundaryMarkers() {
            const r = heatmapRect;
            for (const bp of boundaryPts) {
                const sx = r.x + bp.t * r.w;
                const sy = r.y + (1 - bp.x) * r.h;
                const markerColor = bp.type === 'initial' ? colors.cyan : colors.magenta;

                ctx.save();
                ctx.globalAlpha = 0.7;
                // Diamond marker
                ctx.beginPath();
                ctx.moveTo(sx, sy - 4);
                ctx.lineTo(sx + 3, sy);
                ctx.lineTo(sx, sy + 4);
                ctx.lineTo(sx - 3, sy);
                ctx.closePath();
                ctx.fillStyle = markerColor;
                ctx.fill();
                ctx.restore();
            }

            // Boundary lines
            ctx.save();
            ctx.globalAlpha = 0.3;
            ctx.setLineDash([4, 3]);

            // t=0 line (left edge = initial condition)
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(r.x, r.y);
            ctx.lineTo(r.x, r.y + r.h);
            ctx.stroke();

            // x=0 boundary (bottom edge)
            ctx.strokeStyle = colors.magenta;
            ctx.beginPath();
            ctx.moveTo(r.x, r.y + r.h);
            ctx.lineTo(r.x + r.w, r.y + r.h);
            ctx.stroke();

            // x=1 boundary (top edge)
            ctx.beginPath();
            ctx.moveTo(r.x, r.y);
            ctx.lineTo(r.x + r.w, r.y);
            ctx.stroke();

            ctx.setLineDash([]);
            ctx.restore();
        }

        function drawCollocationPoints() {
            const r = heatmapRect;
            const progress = trainingStep / maxSteps;

            for (const cp of collocationPts) {
                const sx = r.x + cp.t * r.w;
                const sy = r.y + (1 - cp.x) * r.h;

                // Pulse animation
                const pulse = cp.active ? 0.6 + 0.4 * Math.sin(time * 5 + cp.pulsePhase) : 0.2;

                ctx.save();
                ctx.globalAlpha = pulse;
                ctx.beginPath();
                ctx.arc(sx, sy, cp.active ? 3 : 2, 0, Math.PI * 2);
                ctx.fillStyle = colors.yellow;
                ctx.fill();

                if (cp.active) {
                    ctx.globalAlpha = pulse * 0.3;
                    ctx.beginPath();
                    ctx.arc(sx, sy, 7, 0, Math.PI * 2);
                    ctx.fillStyle = colors.yellow;
                    ctx.fill();
                }
                ctx.restore();
            }
        }

        // ---- Drawing: Architecture ----
        function drawArchitecture() {
            const r = archRect;
            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,20,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'PINN ARCHITECTURE', r.x + r.w / 2, r.y + 16, {
                color: '#aaa', size: 10, weight: '700', mono: true
            });

            // Draw NN layers
            const layerSpacing = r.w / (NN_LAYERS.length + 1);
            const maxNeurons = Math.max(...NN_LAYERS);

            for (let l = 0; l < NN_LAYERS.length; l++) {
                const lx = r.x + (l + 1) * layerSpacing;
                const numN = Math.min(NN_LAYERS[l], 6); // cap displayed neurons
                const spacing = Math.min(r.h * 0.65 / numN, 24);
                const startY = r.y + r.h / 2 - (numN - 1) * spacing / 2 + 8;

                for (let n = 0; n < numN; n++) {
                    const ny = startY + n * spacing;
                    const isInput = l === 0;
                    const isOutput = l === NN_LAYERS.length - 1;

                    // Connections to next layer
                    if (l < NN_LAYERS.length - 1) {
                        const nextNumN = Math.min(NN_LAYERS[l + 1], 6);
                        const nextSpacing = Math.min(r.h * 0.65 / nextNumN, 24);
                        const nextStartY = r.y + r.h / 2 - (nextNumN - 1) * nextSpacing / 2 + 8;
                        const nextLx = r.x + (l + 2) * layerSpacing;

                        for (let nn = 0; nn < nextNumN; nn++) {
                            const nny = nextStartY + nn * nextSpacing;
                            ctx.save();
                            ctx.globalAlpha = 0.15;
                            ctx.beginPath();
                            ctx.moveTo(lx + 8, ny);
                            ctx.lineTo(nextLx - 8, nny);
                            ctx.strokeStyle = '#fff';
                            ctx.lineWidth = 0.5;
                            ctx.stroke();
                            ctx.restore();
                        }
                    }

                    const nodeColor = isInput ? colors.cyan : isOutput ? colors.green : colors.purple;
                    draw.glowCircle(ctx, lx, ny, 7, nodeColor, 10);
                    draw.circle(ctx, lx, ny, 5, nodeColor);
                }

                // Layer labels
                const layerLabel = l === 0 ? '(x,t)' : l === NN_LAYERS.length - 1 ? 'u(x,t)' : `h${l}`;
                draw.text(ctx, layerLabel, lx, r.y + r.h - 10, {
                    color: '#888', size: 8, mono: true
                });
            }

            // Loss components with colored streams
            const lossY = r.y + r.h - 28;
            const lossX = r.x + r.w - 70;

            // Data loss stream (blue/cyan)
            ctx.save();
            ctx.globalAlpha = 0.3;
            ctx.beginPath();
            ctx.moveTo(r.x + r.w * 0.75, r.y + r.h * 0.3);
            ctx.quadraticCurveTo(lossX - 10, r.y + r.h * 0.5, lossX, lossY - 8);
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.restore();
            draw.text(ctx, 'L_data', lossX - 34, lossY - 14, { color: colors.cyan, size: 8, mono: true });

            // Physics loss stream (yellow)
            ctx.save();
            ctx.globalAlpha = 0.3;
            ctx.beginPath();
            ctx.moveTo(r.x + r.w * 0.75, r.y + r.h * 0.7);
            ctx.quadraticCurveTo(lossX - 10, r.y + r.h * 0.65, lossX, lossY + 4);
            ctx.strokeStyle = colors.yellow;
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.restore();
            draw.text(ctx, 'L_phys', lossX - 34, lossY + 8, { color: colors.yellow, size: 8, mono: true });

            // Total loss box
            draw.roundRect(ctx, lossX - 6, lossY - 12, 60, 22, 4, 'rgba(255,150,0,0.15)', 'rgba(255,150,0,0.4)');
            draw.text(ctx, 'L_total', lossX + 24, lossY, { color: colors.orange, size: 9, weight: '700', mono: true });
        }

        // ---- Drawing: Loss curves ----
        function drawLossCurves() {
            const r = lossChartRect;
            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,20,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'TRAINING LOSS', r.x + r.w / 2, r.y + 14, {
                color: '#aaa', size: 10, weight: '700', mono: true
            });

            if (lossHistory.length < 2) {
                draw.text(ctx, 'Press Play to train', r.x + r.w / 2, r.y + r.h / 2, {
                    color: '#555', size: 11, mono: true
                });
                return;
            }

            const chartX = r.x + 30;
            const chartY = r.y + 28;
            const chartW = r.w - 45;
            const chartH = r.h - 58;

            // Background
            ctx.fillStyle = 'rgba(0,0,0,0.3)';
            ctx.fillRect(chartX, chartY, chartW, chartH);

            // Find max for scale
            const maxLoss = Math.max(...lossHistory.slice(0, 20), 0.5);
            const numPoints = Math.min(lossHistory.length, 200);
            const startIdx = Math.max(0, lossHistory.length - 200);

            function drawCurve(data, color, label, labelY) {
                ctx.beginPath();
                for (let i = 0; i < numPoints; i++) {
                    const idx = startIdx + i;
                    const x = chartX + (i / numPoints) * chartW;
                    const y = chartY + chartH - (math.clamp(data[idx] / maxLoss, 0, 1)) * chartH;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                }
                ctx.strokeStyle = color;
                ctx.lineWidth = 1.5;
                ctx.stroke();

                // Label
                draw.text(ctx, label, r.x + r.w - 12, labelY, { color, size: 8, mono: true, align: 'right' });
            }

            drawCurve(dataLossHistory, colors.cyan, 'Data', chartY + 10);
            drawCurve(physLossHistory, colors.yellow, 'Physics', chartY + 22);
            drawCurve(lossHistory, colors.orange, 'Total', chartY + 34);

            // Step counter
            draw.text(ctx, `Step: ${trainingStep}/${maxSteps}`, r.x + r.w / 2, r.y + r.h - 8, {
                color: '#666', size: 9, mono: true
            });

            // Y-axis labels
            draw.text(ctx, maxLoss.toFixed(1), chartX - 4, chartY + 6, { color: '#555', size: 7, mono: true, align: 'right' });
            draw.text(ctx, '0', chartX - 4, chartY + chartH + 2, { color: '#555', size: 7, mono: true, align: 'right' });
        }

        // ---- Drawing: Bottom info bar ----
        function drawInfoBar() {
            const barY = H - 48;
            draw.roundRect(ctx, 12, barY, W - 24, 40, 8, 'rgba(6,6,20,0.88)', 'rgba(255,255,255,0.06)');

            const progress = math.clamp(trainingStep / maxSteps, 0, 1);
            const segments = [
                { label: 'PDE', value: pdeType.toUpperCase(), color: colors.cyan },
                { label: 'alpha', value: alpha.toFixed(3), color: colors.yellow },
                { label: 'lambda', value: lambdaPhys.toFixed(1), color: colors.orange },
                { label: 'Progress', value: `${(progress * 100).toFixed(0)}%`, color: progress > 0.8 ? colors.green : colors.magenta }
            ];

            const segW = (W - 48) / segments.length;
            for (let i = 0; i < segments.length; i++) {
                const sx = 24 + i * segW + segW / 2;
                draw.text(ctx, segments[i].label, sx, barY + 12, { color: '#666', size: 8, mono: true });
                draw.text(ctx, segments[i].value, sx, barY + 28, { color: segments[i].color, size: 11, weight: '700', mono: true });
            }
        }

        // ---- Drawing: View mode tabs ----
        function drawViewTabs() {
            const tabs = [
                { id: 'solution', label: 'Solution u(x,t)' },
                { id: 'residual', label: 'Residual R(x,t)' }
            ];
            const tabW = 110, tabH = 22;
            const startX = heatmapRect.x;

            for (let i = 0; i < tabs.length; i++) {
                const tx = startX + i * (tabW + 6);
                const active = viewMode === tabs[i].id;
                draw.roundRect(ctx, tx, 8, tabW, tabH, 4,
                    active ? 'rgba(0,229,255,0.15)' : 'rgba(255,255,255,0.03)',
                    active ? 'rgba(0,229,255,0.4)' : 'rgba(255,255,255,0.08)');
                draw.text(ctx, tabs[i].label, tx + tabW / 2, 20, {
                    color: active ? colors.cyan : '#666', size: 9, weight: active ? '700' : '400', mono: true
                });
            }
        }

        // ---- Main render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            if (playing && trainingStep < maxSteps) {
                trainStep();
            }

            drawViewTabs();
            drawHeatmap();
            drawArchitecture();
            drawLossCurves();
            drawInfoBar();
        }

        // ---- Interaction ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            const r = heatmapRect;
            if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
                const it = Math.floor((mx - r.x) / r.w * NT);
                const ix = Math.floor((my - r.y) / r.h * NX);

                if (ix >= 0 && ix < NX && it >= 0 && it < NT) {
                    hoveredCell = { ix, it };
                    const x = (NX - 1 - ix) / (NX - 1);
                    const t = it / (NT - 1);
                    const val = viewMode === 'residual'
                        ? (residual[ix] ? residual[ix][it] : 0)
                        : (solution[ix] ? solution[ix][it] : 0);
                    const trueVal = trueSolution[ix] ? trueSolution[ix][it] : 0;

                    const label = viewMode === 'residual' ? 'PDE Residual' : 'Solution Value';
                    const latex = viewMode === 'residual'
                        ? `R(${x.toFixed(2)}, ${t.toFixed(2)}) = ${val.toFixed(4)}`
                        : `u(${x.toFixed(2)}, ${t.toFixed(2)}) = ${val.toFixed(4)},\\; u_{true} = ${trueVal.toFixed(4)}`;
                    tooltip.show(e.clientX, e.clientY, label, latex);
                    canvas.style.cursor = 'crosshair';
                    return;
                }
            }

            // Check view tab clicks hover
            const tabW = 110, tabH = 22;
            if (my >= 8 && my <= 30) {
                if (mx >= heatmapRect.x && mx <= heatmapRect.x + tabW * 2 + 6) {
                    canvas.style.cursor = 'pointer';
                    tooltip.hide();
                    hoveredCell = null;
                    return;
                }
            }

            hoveredCell = null;
            canvas.style.cursor = 'default';
            tooltip.hide();
        });

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Tab clicks
            const tabW = 110;
            if (my >= 8 && my <= 30) {
                if (mx >= heatmapRect.x && mx < heatmapRect.x + tabW) {
                    viewMode = 'solution';
                } else if (mx >= heatmapRect.x + tabW + 6 && mx < heatmapRect.x + tabW * 2 + 6) {
                    viewMode = 'residual';
                }
            }
        });

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            computeLayout();
        }

        // ---- Reset ----
        function resetAll() {
            trainingStep = 0;
            lossHistory = [];
            dataLossHistory = [];
            physLossHistory = [];
            playing = false;
            playback._setPlaying(false);
            initNN();
            generatePoints();
            computeFields();
        }

        // ---- Controls ----
        const pdeSection = ui.section('PDE Configuration');
        const pdeSelect = ui.select('PDE Type', {
            options: [
                { value: 'heat', label: 'Heat Equation' },
                { value: 'wave', label: 'Wave Equation' },
                { value: 'burgers', label: 'Burgers Equation' }
            ],
            value: pdeType,
            onChange: v => { pdeType = v; resetAll(); }
        });
        const alphaSlider = ui.slider('Diffusion Coeff (alpha)', {
            min: 0.001, max: 0.1, value: alpha, step: 0.001,
            onChange: v => { alpha = v; }
        });
        const lambdaSlider = ui.slider('Physics Weight (lambda)', {
            min: 0.01, max: 10, value: lambdaPhys, step: 0.01,
            onChange: v => { lambdaPhys = v; }
        });
        pdeSection.append(pdeSelect, alphaSlider, lambdaSlider);

        const trainSection = ui.section('Training');
        const lrSlider = ui.slider('Learning Rate', {
            min: 0.001, max: 0.1, value: learningRate, step: 0.001,
            onChange: v => { learningRate = v; }
        });
        const collocSlider = ui.slider('Collocation Points', {
            min: 20, max: 200, value: NUM_COLLOCATION, step: 10,
            onChange: v => {
                const n = Math.round(v);
                collocationPts = [];
                for (let i = 0; i < n; i++) {
                    collocationPts.push({
                        x: Math.random(), t: Math.random(),
                        active: false, pulsePhase: Math.random() * Math.PI * 2
                    });
                }
            }
        });
        const playback = ui.playback({
            onPlay: () => {
                playing = true;
                if (trainingStep >= maxSteps) resetAll();
                playing = true;
                playback._setPlaying(true);
            },
            onPause: () => { playing = false; },
            onStep: () => { trainStep(); },
            onReset: () => { resetAll(); }
        });
        trainSection.append(lrSlider, collocSlider, playback);

        const viewSection = ui.section('View');
        const viewSelect = ui.select('Display', {
            options: [
                { value: 'solution', label: 'Solution u(x,t)' },
                { value: 'residual', label: 'PDE Residual' }
            ],
            value: viewMode,
            onChange: v => { viewMode = v; }
        });
        viewSection.append(viewSelect);

        controls.append(pdeSection, trainSection, viewSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Physics-Informed Neural Networks (PINNs)</strong> embed known physical laws (PDEs) directly into the neural network training process, combining data-driven learning with physics constraints.',
            [
                {
                    title: 'What Are PINNs?',
                    content: 'PINNs use a neural network to approximate the solution of a PDE. The key insight is adding a <strong>physics loss</strong> that penalizes violations of the governing equation, in addition to the standard data loss from boundary/initial conditions.'
                },
                {
                    title: 'The PINN Loss',
                    list: [
                        'Data Loss: NN must match known boundary and initial conditions',
                        'Physics Loss: PDE residual evaluated at random collocation points',
                        'Total Loss = L_data + lambda * L_physics',
                        'lambda balances data fidelity vs physics compliance'
                    ]
                },
                {
                    title: 'Advantages Over Pure Data-Driven Methods',
                    list: [
                        'Requires far less training data (physics provides inductive bias)',
                        'Solutions are guaranteed to be physically plausible',
                        'Can extrapolate beyond training data using physics',
                        'Works even with sparse or noisy measurements'
                    ]
                },
                {
                    title: 'Automatic Differentiation',
                    content: 'PINNs leverage automatic differentiation (AD) to compute exact derivatives of the NN output with respect to inputs (x, t). This allows computing PDE residuals without finite differences.'
                },
                {
                    title: 'Collocation Points',
                    content: 'Random points in the domain where the physics loss is evaluated. The PDE residual should be driven to zero at these points, ensuring the NN respects the governing physics everywhere.'
                },
                {
                    title: 'Applications',
                    list: [
                        'Computational fluid dynamics (Navier-Stokes)',
                        'Heat transfer and diffusion problems',
                        'Structural mechanics and materials science',
                        'Medical imaging (MRI reconstruction)',
                        'Weather and climate modeling',
                        'Inverse problems (parameter identification)'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Choose a PDE type and watch the solution evolve during training',
                        'Toggle between solution and residual views',
                        'Hover over the heatmap to inspect values',
                        'Adjust lambda to see the effect of physics weight',
                        'Watch how the residual (PDE violation) is driven to zero'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Heat Equation',
            '\\frac{\\partial u}{\\partial t} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}',
            'The heat equation describes how temperature u(x,t) diffuses over time with coefficient alpha.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Wave Equation',
            '\\frac{\\partial^2 u}{\\partial t^2} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}',
            'The wave equation describes how waves propagate with speed sqrt(alpha).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Burgers Equation',
            '\\frac{\\partial u}{\\partial t} + u\\frac{\\partial u}{\\partial x} = \\alpha \\frac{\\partial^2 u}{\\partial x^2}',
            'Burgers equation combines nonlinear advection with diffusion — a simplified model of fluid dynamics.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'PINN Total Loss',
            '\\mathcal{L} = \\mathcal{L}_{data} + \\lambda \\cdot \\mathcal{L}_{physics}',
            'The total loss combines data fidelity with physics compliance, weighted by lambda.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Physics Loss',
            '\\mathcal{L}_{physics} = \\frac{1}{N_c} \\sum_{i=1}^{N_c} \\left| \\frac{\\partial u}{\\partial t}(x_i, t_i) - \\alpha \\frac{\\partial^2 u}{\\partial x^2}(x_i, t_i) \\right|^2',
            'Evaluated at N_c random collocation points. Derivatives computed via automatic differentiation.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Data Loss',
            '\\mathcal{L}_{data} = \\frac{1}{N_b} \\sum_{i=1}^{N_b} |u_{NN}(x_i, t_i) - u_{data}(x_i, t_i)|^2',
            'Ensures the NN matches known boundary and initial conditions.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Automatic Differentiation',
            '\\frac{\\partial u_{NN}}{\\partial x} = \\frac{\\partial}{\\partial x} f_\\theta(x, t) \\quad \\text{(exact, via AD)}',
            'AD computes exact gradients through the NN computational graph — no finite differences needed.'
        ));

        // ---- Init ----
        doResize();
        initNN();
        generatePoints();
        computeFields();
        stopAnim = animate(render);

        return true;
    },

    destroy() {
        NeuroViz.tooltip.hide();
        if (typeof stopAnim === 'function') stopAnim();
    },

    resize() {
        // Will be called by framework
    }
});
