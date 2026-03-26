/* ============================================
   NeuroViz — Generative Adversarial Network
   Interactive GAN training visualization with
   distribution matching, decision boundary, and
   latent space exploration
   ============================================ */

NeuroViz.register({
    id: 'gan',
    name: 'Generative Adversarial Network',
    category: 'neural-networks',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- Canvas ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        // ---- State ----
        let learningRate = 0.03;
        let latentDim = 2;
        let targetDist = 'ring';
        let trainSpeed = 1;
        let trainingActive = false;
        let epoch = 0;
        let time = 0;

        // Network weights (simplified 2-layer nets)
        // Generator: z(latentDim) -> hidden(16) -> output(2)
        let gWeights1, gBias1, gWeights2, gBias2;
        // Discriminator: input(2) -> hidden(16) -> output(1)
        let dWeights1, dBias1, dWeights2, dBias2;
        const hiddenSize = 16;

        // Data
        let realPoints = [];
        let genPoints = [];
        let gLossHistory = [];
        let dLossHistory = [];
        let dHeatmap = null;
        let heatmapRes = 40;

        // Latent space explorer
        let latentDrag = null; // {x, y} in latent space
        let latentMapped = null; // where generator maps it

        // Architecture animation
        let dataFlowT = 0;
        let archAnimPhase = 0; // 0: G forward, 1: D forward

        // Layout regions
        let archRegion, distRegion, heatmapRegion, lossRegion, latentRegion;

        // ---- Matrix ops ----
        function createMatrix(rows, cols) {
            const m = [];
            for (let i = 0; i < rows; i++) {
                m[i] = new Float64Array(cols);
                for (let j = 0; j < cols; j++) {
                    m[i][j] = math.gaussianRandom() * Math.sqrt(2.0 / cols);
                }
            }
            return m;
        }

        function createBias(size) {
            return new Float64Array(size);
        }

        function matVec(mat, vec) {
            const out = new Float64Array(mat.length);
            for (let i = 0; i < mat.length; i++) {
                let s = 0;
                for (let j = 0; j < vec.length; j++) s += mat[i][j] * vec[j];
                out[i] = s;
            }
            return out;
        }

        function addVec(a, b) {
            const out = new Float64Array(a.length);
            for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
            return out;
        }

        function leakyRelu(x) { return x > 0 ? x : 0.2 * x; }
        function leakyReluDeriv(x) { return x > 0 ? 1 : 0.2; }

        function applyLeakyRelu(vec) {
            const out = new Float64Array(vec.length);
            for (let i = 0; i < vec.length; i++) out[i] = leakyRelu(vec[i]);
            return out;
        }

        function sigmoid(x) { return 1 / (1 + Math.exp(-math.clamp(x, -20, 20))); }

        // ---- Generator forward ----
        function generatorForward(z) {
            const h = applyLeakyRelu(addVec(matVec(gWeights1, z), gBias1));
            const out = addVec(matVec(gWeights2, h), gBias2);
            // tanh output to keep in [-1.5, 1.5]
            return [Math.tanh(out[0]) * 1.4, Math.tanh(out[1]) * 1.4];
        }

        // ---- Discriminator forward ----
        function discriminatorForward(x) {
            const inp = new Float64Array([x[0], x[1]]);
            const h = applyLeakyRelu(addVec(matVec(dWeights1, inp), dBias1));
            const out = addVec(matVec(dWeights2, h), dBias2);
            return sigmoid(out[0]);
        }

        // ---- Numerical gradient helper ----
        function numericalGradient(params, lossFunc, eps) {
            eps = eps || 0.001;
            const grad = [];
            for (let i = 0; i < params.length; i++) {
                if (Array.isArray(params[i]) || params[i] instanceof Float64Array) {
                    grad[i] = new Float64Array(params[i].length);
                    for (let j = 0; j < params[i].length; j++) {
                        const orig = params[i][j];
                        params[i][j] = orig + eps;
                        const lPlus = lossFunc();
                        params[i][j] = orig - eps;
                        const lMinus = lossFunc();
                        params[i][j] = orig;
                        grad[i][j] = (lPlus - lMinus) / (2 * eps);
                    }
                } else {
                    // Matrix (array of arrays)
                    grad[i] = [];
                    for (let r = 0; r < params[i].length; r++) {
                        grad[i][r] = new Float64Array(params[i][r].length);
                        for (let c = 0; c < params[i][r].length; c++) {
                            const orig = params[i][r][c];
                            params[i][r][c] = orig + eps;
                            const lPlus = lossFunc();
                            params[i][r][c] = orig - eps;
                            const lMinus = lossFunc();
                            params[i][r][c] = orig;
                            grad[i][r][c] = (lPlus - lMinus) / (2 * eps);
                        }
                    }
                }
            }
            return grad;
        }

        // ---- Simplified training step using backprop ----
        function trainStep() {
            const batchSize = 8;
            const eps = 1e-7;

            // --- Train Discriminator ---
            for (let dStep = 0; dStep < 2; dStep++) {
                // Real samples
                const realBatch = [];
                for (let i = 0; i < batchSize; i++) {
                    realBatch.push(realPoints[Math.floor(Math.random() * realPoints.length)]);
                }
                // Fake samples
                const fakeBatch = [];
                const zBatch = [];
                for (let i = 0; i < batchSize; i++) {
                    const z = sampleLatent();
                    zBatch.push(z);
                    fakeBatch.push(generatorForward(z));
                }

                // Backprop through discriminator numerically (simplified for 2D)
                // D loss = -mean[log(D(real)) + log(1-D(fake))]
                const dLossFunc = () => {
                    let loss = 0;
                    for (let i = 0; i < batchSize; i++) {
                        const dr = discriminatorForward(realBatch[i]);
                        const df = discriminatorForward(fakeBatch[i]);
                        loss += -Math.log(dr + eps) - Math.log(1 - df + eps);
                    }
                    return loss / batchSize;
                };

                // Update D weights using numerical gradients on a subset
                updateDiscriminatorNumerical(dLossFunc, learningRate);
            }

            // --- Train Generator ---
            const zGen = [];
            for (let i = 0; i < batchSize; i++) zGen.push(sampleLatent());

            const gLossFunc = () => {
                let loss = 0;
                for (let i = 0; i < batchSize; i++) {
                    const fake = generatorForward(zGen[i]);
                    const df = discriminatorForward(fake);
                    loss += -Math.log(df + eps);
                }
                return loss / batchSize;
            };

            updateGeneratorNumerical(gLossFunc, learningRate);

            // Record losses
            let gLoss = 0, dLoss = 0;
            for (let i = 0; i < Math.min(20, realPoints.length); i++) {
                const rp = realPoints[Math.floor(Math.random() * realPoints.length)];
                const z = sampleLatent();
                const fp = generatorForward(z);
                const dr = discriminatorForward(rp);
                const df = discriminatorForward(fp);
                dLoss += -Math.log(dr + eps) - Math.log(1 - df + eps);
                gLoss += -Math.log(df + eps);
            }
            gLossHistory.push(math.clamp(gLoss / 20, 0, 5));
            if (gLossHistory.length > 500) gLossHistory.splice(0, gLossHistory.length - 300);
            dLossHistory.push(math.clamp(dLoss / 20, 0, 5));
            if (dLossHistory.length > 500) dLossHistory.splice(0, dLossHistory.length - 300);

            epoch++;

            // Regenerate points
            regenerateGenPoints();

            // Update heatmap periodically
            if (epoch % 3 === 0) updateHeatmap();
        }

        function updateDiscriminatorNumerical(lossFunc, lr) {
            const epsGrad = 0.005;
            // Update a random subset of weights for speed
            const numUpdates = 20;
            for (let u = 0; u < numUpdates; u++) {
                // Pick random weight
                const layerChoice = Math.random() < 0.6 ? 1 : 2;
                if (layerChoice === 1) {
                    const r = Math.floor(Math.random() * dWeights1.length);
                    const c = Math.floor(Math.random() * dWeights1[0].length);
                    const orig = dWeights1[r][c];
                    dWeights1[r][c] = orig + epsGrad;
                    const lP = lossFunc();
                    dWeights1[r][c] = orig - epsGrad;
                    const lM = lossFunc();
                    dWeights1[r][c] = orig - lr * (lP - lM) / (2 * epsGrad);
                } else {
                    const r = Math.floor(Math.random() * dWeights2.length);
                    const c = Math.floor(Math.random() * dWeights2[0].length);
                    const orig = dWeights2[r][c];
                    dWeights2[r][c] = orig + epsGrad;
                    const lP = lossFunc();
                    dWeights2[r][c] = orig - epsGrad;
                    const lM = lossFunc();
                    dWeights2[r][c] = orig - lr * (lP - lM) / (2 * epsGrad);
                }
            }
            // Biases
            for (let i = 0; i < dBias1.length; i++) {
                const orig = dBias1[i];
                dBias1[i] = orig + epsGrad;
                const lP = lossFunc();
                dBias1[i] = orig - epsGrad;
                const lM = lossFunc();
                dBias1[i] = orig - lr * (lP - lM) / (2 * epsGrad);
            }
        }

        function updateGeneratorNumerical(lossFunc, lr) {
            const epsGrad = 0.005;
            const numUpdates = 20;
            for (let u = 0; u < numUpdates; u++) {
                const layerChoice = Math.random() < 0.6 ? 1 : 2;
                if (layerChoice === 1) {
                    const r = Math.floor(Math.random() * gWeights1.length);
                    const c = Math.floor(Math.random() * gWeights1[0].length);
                    const orig = gWeights1[r][c];
                    gWeights1[r][c] = orig + epsGrad;
                    const lP = lossFunc();
                    gWeights1[r][c] = orig - epsGrad;
                    const lM = lossFunc();
                    gWeights1[r][c] = orig - lr * (lP - lM) / (2 * epsGrad);
                } else {
                    const r = Math.floor(Math.random() * gWeights2.length);
                    const c = Math.floor(Math.random() * gWeights2[0].length);
                    const orig = gWeights2[r][c];
                    gWeights2[r][c] = orig + epsGrad;
                    const lP = lossFunc();
                    gWeights2[r][c] = orig - epsGrad;
                    const lM = lossFunc();
                    gWeights2[r][c] = orig - lr * (lP - lM) / (2 * epsGrad);
                }
            }
            for (let i = 0; i < gBias1.length; i++) {
                const orig = gBias1[i];
                gBias1[i] = orig + epsGrad;
                const lP = lossFunc();
                gBias1[i] = orig - epsGrad;
                const lM = lossFunc();
                gBias1[i] = orig - lr * (lP - lM) / (2 * epsGrad);
            }
            for (let i = 0; i < gBias2.length; i++) {
                const orig = gBias2[i];
                gBias2[i] = orig + epsGrad;
                const lP = lossFunc();
                gBias2[i] = orig - epsGrad;
                const lM = lossFunc();
                gBias2[i] = orig - lr * (lP - lM) / (2 * epsGrad);
            }
        }

        // ---- Latent sampling ----
        function sampleLatent() {
            const z = new Float64Array(latentDim);
            for (let i = 0; i < latentDim; i++) z[i] = math.gaussianRandom();
            return z;
        }

        // ---- Target distributions ----
        function generateRealData() {
            realPoints = [];
            const n = 200;
            switch (targetDist) {
                case 'ring':
                    for (let i = 0; i < n; i++) {
                        const angle = Math.random() * Math.PI * 2;
                        const r = 0.8 + math.gaussianRandom() * 0.08;
                        realPoints.push([Math.cos(angle) * r, Math.sin(angle) * r]);
                    }
                    break;
                case 'blobs':
                    for (let i = 0; i < n; i++) {
                        const cluster = Math.random() < 0.5 ? [-0.6, 0.5] : [0.6, -0.5];
                        realPoints.push([
                            cluster[0] + math.gaussianRandom() * 0.15,
                            cluster[1] + math.gaussianRandom() * 0.15
                        ]);
                    }
                    break;
                case 'spiral':
                    for (let i = 0; i < n; i++) {
                        const t = (i / n) * 3 * Math.PI;
                        const r = 0.15 + t * 0.12;
                        const arm = i % 2 === 0 ? 1 : -1;
                        realPoints.push([
                            arm * Math.cos(t) * r * 0.5 + math.gaussianRandom() * 0.05,
                            arm * Math.sin(t) * r * 0.5 + math.gaussianRandom() * 0.05
                        ]);
                    }
                    break;
                case 'grid':
                    for (let i = 0; i < n; i++) {
                        const gx = Math.floor(Math.random() * 4) - 1.5;
                        const gy = Math.floor(Math.random() * 4) - 1.5;
                        realPoints.push([
                            gx * 0.5 + math.gaussianRandom() * 0.06,
                            gy * 0.5 + math.gaussianRandom() * 0.06
                        ]);
                    }
                    break;
            }
        }

        function regenerateGenPoints() {
            genPoints = [];
            for (let i = 0; i < 150; i++) {
                const z = sampleLatent();
                genPoints.push(generatorForward(z));
            }
        }

        function updateHeatmap() {
            dHeatmap = [];
            const range = 1.5;
            for (let i = 0; i < heatmapRes; i++) {
                dHeatmap[i] = [];
                for (let j = 0; j < heatmapRes; j++) {
                    const x = -range + (i / (heatmapRes - 1)) * 2 * range;
                    const y = -range + (j / (heatmapRes - 1)) * 2 * range;
                    dHeatmap[i][j] = discriminatorForward([x, y]);
                }
            }
        }

        // ---- Initialize networks ----
        function initNetworks() {
            gWeights1 = createMatrix(hiddenSize, latentDim);
            gBias1 = createBias(hiddenSize);
            gWeights2 = createMatrix(2, hiddenSize);
            gBias2 = createBias(2);

            dWeights1 = createMatrix(hiddenSize, 2);
            dBias1 = createBias(hiddenSize);
            dWeights2 = createMatrix(1, hiddenSize);
            dBias2 = createBias(1);
        }

        function resetAll() {
            epoch = 0;
            gLossHistory = [];
            dLossHistory = [];
            trainingActive = false;
            playback._setPlaying(false);
            initNetworks();
            generateRealData();
            regenerateGenPoints();
            updateHeatmap();
            latentDrag = null;
            latentMapped = null;
        }

        // ---- Layout ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;

            // Main distribution view
            const mainSize = Math.min(W * 0.55, H * 0.65);
            distRegion = { x: 20, y: 50, w: mainSize, h: mainSize };
            tf = createTransform(distRegion.w, distRegion.h, {
                xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 30
            });

            // Architecture region (top right)
            archRegion = { x: distRegion.x + distRegion.w + 20, y: 20, w: W - distRegion.w - 60, h: 180 };

            // Heatmap region (below arch)
            const hmSize = Math.min(archRegion.w * 0.48, 200);
            heatmapRegion = { x: archRegion.x, y: archRegion.y + archRegion.h + 15, w: hmSize, h: hmSize };

            // Latent space region (right of heatmap)
            latentRegion = { x: heatmapRegion.x + heatmapRegion.w + 15, y: heatmapRegion.y, w: hmSize, h: hmSize };

            // Loss charts region (bottom)
            lossRegion = { x: 20, y: distRegion.y + distRegion.h + 10, w: distRegion.w, h: H - distRegion.y - distRegion.h - 20 };
        }

        // ---- Drawing: Architecture Diagram ----
        function drawArchitecture() {
            const r = archRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 10, 'rgba(6,6,15,0.85)', 'rgba(255,255,255,0.06)');

            draw.text(ctx, 'GAN ARCHITECTURE', r.x + r.w / 2, r.y + 14, {
                color: colors.cyan, size: 10, weight: '700', mono: true, align: 'center'
            });

            // Generator side
            const gx = r.x + r.w * 0.25;
            const gy = r.y + r.h * 0.55;
            const layerGap = 50;

            // Noise input
            draw.neuron(ctx, gx - layerGap * 1.5, gy - 15, 10, { activation: 0.3, color: colors.purple, label: 'z' });
            draw.neuron(ctx, gx - layerGap * 1.5, gy + 15, 10, { activation: 0.5, color: colors.purple, label: 'z' });

            // G hidden layer
            const gHiddenY = [-30, -10, 10, 30];
            for (let i = 0; i < 4; i++) {
                const ny = gy + gHiddenY[i];
                const pulse = dataFlowT > 0.1 && dataFlowT < 0.5;
                draw.neuron(ctx, gx, ny, 8, {
                    activation: pulse ? Math.sin(time * 3 + i) * 0.5 + 0.5 : 0.2,
                    color: colors.magenta
                });
                // Connections from input
                draw.connection(ctx, gx - layerGap * 1.5 + 10, gy - 15, gx - 8, ny, {
                    weight: 0.3, color: 'rgba(179,136,255,0.3)',
                    pulse: pulse, pulseProgress: math.clamp((dataFlowT - 0.1) * 2.5, 0, 1)
                });
                draw.connection(ctx, gx - layerGap * 1.5 + 10, gy + 15, gx - 8, ny, {
                    weight: 0.3, color: 'rgba(179,136,255,0.3)',
                    pulse: pulse, pulseProgress: math.clamp((dataFlowT - 0.1) * 2.5, 0, 1)
                });
            }

            // G output
            draw.neuron(ctx, gx + layerGap, gy - 10, 10, { activation: 0.7, color: colors.magenta, label: 'x\u0302' });
            draw.neuron(ctx, gx + layerGap, gy + 10, 10, { activation: 0.6, color: colors.magenta });
            for (let i = 0; i < 4; i++) {
                const pulse2 = dataFlowT > 0.4 && dataFlowT < 0.7;
                draw.connection(ctx, gx + 8, gy + gHiddenY[i], gx + layerGap - 10, gy - 10, {
                    weight: 0.2, color: 'rgba(255,45,120,0.3)',
                    pulse: pulse2, pulseProgress: math.clamp((dataFlowT - 0.4) * 3.3, 0, 1)
                });
                draw.connection(ctx, gx + 8, gy + gHiddenY[i], gx + layerGap - 10, gy + 10, {
                    weight: 0.2, color: 'rgba(255,45,120,0.3)',
                    pulse: pulse2, pulseProgress: math.clamp((dataFlowT - 0.4) * 3.3, 0, 1)
                });
            }

            draw.text(ctx, 'GENERATOR', gx, r.y + r.h - 12, {
                color: colors.magenta, size: 9, mono: true, align: 'center'
            });

            // Arrow between G and D
            const midX = r.x + r.w * 0.5;
            draw.arrow(ctx, gx + layerGap + 15, gy, midX - 5, gy, {
                color: colors.yellow, width: 2, headSize: 6
            });
            draw.text(ctx, 'fake', midX - 25, gy - 12, { color: colors.yellow, size: 8, mono: true });

            // Discriminator side
            const dx = r.x + r.w * 0.75;

            // D input
            draw.neuron(ctx, midX + 15, gy - 10, 10, { activation: 0.5, color: colors.cyan, label: 'x' });
            draw.neuron(ctx, midX + 15, gy + 10, 10, { activation: 0.4, color: colors.cyan });

            // D hidden
            const dHiddenY = [-30, -10, 10, 30];
            for (let i = 0; i < 4; i++) {
                const ny = gy + dHiddenY[i];
                const pulse3 = dataFlowT > 0.6 && dataFlowT < 0.9;
                draw.neuron(ctx, dx, ny, 8, {
                    activation: pulse3 ? Math.sin(time * 3 + i + 2) * 0.5 + 0.5 : 0.2,
                    color: colors.cyan
                });
                draw.connection(ctx, midX + 25, gy - 10, dx - 8, ny, {
                    weight: 0.3, color: 'rgba(0,229,255,0.3)',
                    pulse: pulse3, pulseProgress: math.clamp((dataFlowT - 0.6) * 3.3, 0, 1)
                });
                draw.connection(ctx, midX + 25, gy + 10, dx - 8, ny, {
                    weight: 0.3, color: 'rgba(0,229,255,0.3)',
                    pulse: pulse3, pulseProgress: math.clamp((dataFlowT - 0.6) * 3.3, 0, 1)
                });
            }

            // D output
            const dOutX = dx + layerGap;
            draw.neuron(ctx, dOutX, gy, 12, { activation: 0.5, color: colors.green, label: 'P' });
            for (let i = 0; i < 4; i++) {
                draw.connection(ctx, dx + 8, gy + dHiddenY[i], dOutX - 12, gy, {
                    weight: 0.3, color: 'rgba(0,230,118,0.3)',
                    pulse: dataFlowT > 0.85,
                    pulseProgress: math.clamp((dataFlowT - 0.85) * 6.7, 0, 1)
                });
            }

            draw.text(ctx, 'DISCRIMINATOR', dx, r.y + r.h - 12, {
                color: colors.cyan, size: 9, mono: true, align: 'center'
            });

            // Real data arrow
            draw.text(ctx, 'real', midX + 5, gy - 30, { color: colors.green, size: 8, mono: true });
            draw.arrow(ctx, midX + 5, gy - 25, midX + 15, gy - 15, {
                color: colors.green, width: 1.5, headSize: 4
            });

            draw.text(ctx, epoch > 0 ? `Epoch ${epoch}` : 'Ready', dOutX, gy + 22, {
                color: colors.green, size: 9, mono: true, align: 'center'
            });

            ctx.restore();
        }

        // ---- Drawing: 2D Distribution ----
        function drawDistribution() {
            const r = distRegion;
            ctx.save();
            ctx.translate(r.x, r.y);

            draw.roundRect(ctx, 0, 0, r.w, r.h, 10, 'rgba(6,6,15,0.6)', 'rgba(255,255,255,0.04)');

            draw.text(ctx, '2D DISTRIBUTION MATCHING', r.w / 2, 14, {
                color: '#8899aa', size: 10, weight: '600', mono: true, align: 'center'
            });

            // Draw axes
            const pad = 30;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2;

            // Light grid
            ctx.strokeStyle = 'rgba(255,255,255,0.03)';
            ctx.lineWidth = 0.5;
            for (let i = 0; i <= 6; i++) {
                const x = pad + (i / 6) * plotW;
                const y = pad + (i / 6) * plotH;
                ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, pad + plotH); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + plotW, y); ctx.stroke();
            }

            function toSX(v) { return pad + ((v + 1.5) / 3) * plotW; }
            function toSY(v) { return pad + plotH - ((v + 1.5) / 3) * plotH; }

            // Draw discriminator heatmap (subtle)
            if (dHeatmap) {
                const cellW = plotW / heatmapRes;
                const cellH = plotH / heatmapRes;
                for (let i = 0; i < heatmapRes; i++) {
                    for (let j = 0; j < heatmapRes; j++) {
                        const val = dHeatmap[i][j];
                        const color = draw.colormapValue(val, 'coolwarm');
                        ctx.globalAlpha = 0.12;
                        ctx.fillStyle = color;
                        ctx.fillRect(pad + i * cellW, pad + (heatmapRes - 1 - j) * cellH, cellW + 1, cellH + 1);
                    }
                }
                ctx.globalAlpha = 1;
            }

            // Real points (cyan)
            for (const p of realPoints) {
                const sx = toSX(p[0]);
                const sy = toSY(p[1]);
                if (sx >= pad && sx <= pad + plotW && sy >= pad && sy <= pad + plotH) {
                    draw.glowCircle(ctx, sx, sy, 3, colors.cyan, 0.6, 4);
                }
            }

            // Generated points (magenta)
            for (const p of genPoints) {
                const sx = toSX(p[0]);
                const sy = toSY(p[1]);
                if (sx >= pad && sx <= pad + plotW && sy >= pad && sy <= pad + plotH) {
                    draw.glowCircle(ctx, sx, sy, 3, colors.magenta, 0.7, 5);
                }
            }

            // Latent mapped point
            if (latentMapped) {
                const sx = toSX(latentMapped[0]);
                const sy = toSY(latentMapped[1]);
                draw.glowCircle(ctx, sx, sy, 7, colors.yellow, 1.0, 12);
                draw.text(ctx, 'G(z)', sx + 12, sy - 8, { color: colors.yellow, size: 10, mono: true });
            }

            // Legend
            draw.glowCircle(ctx, pad + 10, pad + plotH + 14, 4, colors.cyan, 0.8, 3);
            draw.text(ctx, 'Real', pad + 22, pad + plotH + 17, { color: colors.cyan, size: 9, mono: true });
            draw.glowCircle(ctx, pad + 65, pad + plotH + 14, 4, colors.magenta, 0.8, 3);
            draw.text(ctx, 'Generated', pad + 77, pad + plotH + 17, { color: colors.magenta, size: 9, mono: true });

            ctx.restore();
        }

        // ---- Drawing: Discriminator Heatmap Detail ----
        function drawHeatmapDetail() {
            const r = heatmapRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, 'D(x) DECISION BOUNDARY', r.x + r.w / 2, r.y + 12, {
                color: '#8899aa', size: 8, weight: '600', mono: true, align: 'center'
            });

            if (dHeatmap) {
                const pad = 20;
                const plotW = r.w - pad * 2;
                const plotH = r.h - pad * 2 - 8;
                const cellW = plotW / heatmapRes;
                const cellH = plotH / heatmapRes;

                for (let i = 0; i < heatmapRes; i++) {
                    for (let j = 0; j < heatmapRes; j++) {
                        const val = dHeatmap[i][j];
                        draw.heatmapCell(ctx,
                            r.x + pad + i * cellW,
                            r.y + pad + 8 + (heatmapRes - 1 - j) * cellH,
                            cellW + 1, cellH + 1, val, 'coolwarm');
                    }
                }

                // Labels
                draw.text(ctx, 'Real (1)', r.x + r.w - pad, r.y + r.h - 4, {
                    color: '#ff6666', size: 7, mono: true, align: 'right'
                });
                draw.text(ctx, 'Fake (0)', r.x + pad, r.y + r.h - 4, {
                    color: '#6666ff', size: 7, mono: true
                });
            }

            ctx.restore();
        }

        // ---- Drawing: Latent Space Explorer ----
        function drawLatentSpace() {
            const r = latentRegion;
            ctx.save();

            draw.roundRect(ctx, r.x, r.y, r.w, r.h, 8, 'rgba(6,6,15,0.8)', 'rgba(255,255,255,0.05)');

            draw.text(ctx, 'LATENT SPACE (z)', r.x + r.w / 2, r.y + 12, {
                color: '#8899aa', size: 8, weight: '600', mono: true, align: 'center'
            });

            const pad = 20;
            const plotW = r.w - pad * 2;
            const plotH = r.h - pad * 2 - 8;
            const cx = r.x + pad + plotW / 2;
            const cy = r.y + pad + 8 + plotH / 2;

            // Draw grid of sampled points mapped through G
            const gridRes = 8;
            for (let i = 0; i < gridRes; i++) {
                for (let j = 0; j < gridRes; j++) {
                    const zx = -2 + (i / (gridRes - 1)) * 4;
                    const zy = -2 + (j / (gridRes - 1)) * 4;
                    const sx = r.x + pad + (i / (gridRes - 1)) * plotW;
                    const sy = r.y + pad + 8 + (j / (gridRes - 1)) * plotH;

                    // Color based on where G maps this point
                    const mapped = generatorForward(new Float64Array([zx, zy]));
                    const hue = (Math.atan2(mapped[1], mapped[0]) / Math.PI + 1) * 180;
                    const mag = Math.sqrt(mapped[0] * mapped[0] + mapped[1] * mapped[1]);
                    ctx.fillStyle = `hsla(${hue}, 70%, 60%, ${math.clamp(mag * 0.5, 0.15, 0.6)})`;
                    ctx.beginPath();
                    ctx.arc(sx, sy, 3, 0, Math.PI * 2);
                    ctx.fill();
                }
            }

            // Gaussian distribution circle guides
            ctx.strokeStyle = 'rgba(255,255,255,0.08)';
            ctx.lineWidth = 0.5;
            for (let ring = 1; ring <= 2; ring++) {
                const radius = (ring / 2) * (plotW / 4);
                ctx.beginPath();
                ctx.arc(cx, cy, radius, 0, Math.PI * 2);
                ctx.stroke();
            }

            // Draggable point
            if (latentDrag) {
                const sx = r.x + pad + ((latentDrag.x + 2) / 4) * plotW;
                const sy = r.y + pad + 8 + ((latentDrag.y + 2) / 4) * plotH;
                draw.glowCircle(ctx, sx, sy, 7, colors.yellow, 1.0, 15);
                draw.text(ctx, `z=(${latentDrag.x.toFixed(1)}, ${latentDrag.y.toFixed(1)})`, sx + 10, sy - 10, {
                    color: colors.yellow, size: 8, mono: true
                });
            }

            // Axes
            ctx.strokeStyle = 'rgba(255,255,255,0.1)';
            ctx.lineWidth = 0.5;
            ctx.beginPath();
            ctx.moveTo(r.x + pad, cy); ctx.lineTo(r.x + pad + plotW, cy);
            ctx.moveTo(cx, r.y + pad + 8); ctx.lineTo(cx, r.y + pad + 8 + plotH);
            ctx.stroke();

            ctx.restore();
        }

        // ---- Drawing: Loss Charts ----
        function drawLossCharts() {
            const r = lossRegion;
            if (r.h < 30) return;

            ctx.save();
            const chartW = Math.min(160, r.w / 2 - 10);
            const chartH = Math.min(80, r.h - 10);

            if (gLossHistory.length > 2) {
                ctx.save();
                ctx.translate(r.x, r.y);
                draw.miniChart(ctx, gLossHistory.slice(-120), {
                    width: chartW, height: chartH, color: colors.magenta, label: 'G LOSS'
                });
                ctx.restore();
            }

            if (dLossHistory.length > 2) {
                ctx.save();
                ctx.translate(r.x + chartW + 15, r.y);
                draw.miniChart(ctx, dLossHistory.slice(-120), {
                    width: chartW, height: chartH, color: colors.cyan, label: 'D LOSS'
                });
                ctx.restore();
            }

            // Epoch counter
            draw.text(ctx, `Epoch: ${epoch}`, r.x + r.w / 2, r.y + chartH + 8, {
                color: '#667788', size: 10, mono: true, align: 'center'
            });

            ctx.restore();
        }

        // ---- Main Render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            // Update data flow animation
            dataFlowT += 0.005;
            if (dataFlowT > 1.2) dataFlowT = 0;

            drawArchitecture();
            drawDistribution();
            drawHeatmapDetail();
            drawLatentSpace();
            drawLossCharts();

            // Title
            draw.text(ctx, 'GENERATIVE ADVERSARIAL NETWORK', W / 2, 14, {
                color: 'rgba(255,255,255,0.15)', size: 11, weight: '700', mono: true, align: 'center'
            });

            // Training
            if (trainingActive) {
                for (let i = 0; i < trainSpeed; i++) trainStep();
            }
        }

        // ---- Mouse Interaction ----
        canvas.addEventListener('mousedown', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check latent space region
            const lr = latentRegion;
            const pad = 20;
            if (mx >= lr.x + pad && mx <= lr.x + lr.w - pad &&
                my >= lr.y + pad + 8 && my <= lr.y + lr.h - pad) {
                const plotW = lr.w - pad * 2;
                const plotH = lr.h - pad * 2 - 8;
                const zx = ((mx - lr.x - pad) / plotW) * 4 - 2;
                const zy = ((my - lr.y - pad - 8) / plotH) * 4 - 2;
                latentDrag = { x: zx, y: zy };
                latentMapped = generatorForward(new Float64Array([zx, zy]));
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (latentDrag) {
                const lr = latentRegion;
                const pad = 20;
                const plotW = lr.w - pad * 2;
                const plotH = lr.h - pad * 2 - 8;
                const zx = math.clamp(((mx - lr.x - pad) / plotW) * 4 - 2, -2.5, 2.5);
                const zy = math.clamp(((my - lr.y - pad - 8) / plotH) * 4 - 2, -2.5, 2.5);
                latentDrag = { x: zx, y: zy };
                latentMapped = generatorForward(new Float64Array([zx, zy]));
            }

            // Tooltip on heatmap
            const hr = heatmapRegion;
            if (dHeatmap && mx >= hr.x + 20 && mx <= hr.x + hr.w - 20 &&
                my >= hr.y + 28 && my <= hr.y + hr.h - 20) {
                const plotW = hr.w - 40;
                const plotH = hr.h - 48;
                const i = Math.floor(((mx - hr.x - 20) / plotW) * heatmapRes);
                const j = heatmapRes - 1 - Math.floor(((my - hr.y - 28) / plotH) * heatmapRes);
                if (i >= 0 && i < heatmapRes && j >= 0 && j < heatmapRes) {
                    const val = dHeatmap[i][j];
                    tooltip.show(e.clientX, e.clientY, 'D(x)', `P(\\text{real}) = ${val.toFixed(3)}`);
                    return;
                }
            }

            if (!latentDrag) tooltip.hide();
        });

        canvas.addEventListener('mouseup', () => {
            // Keep latentDrag visible but stop dragging behavior for future moves
        });

        // ---- Controls ----
        const paramSection = ui.section('Training Parameters');
        const lrSlider = ui.slider('Learning Rate', {
            min: 0.001, max: 0.1, value: learningRate, step: 0.001,
            onChange: v => { learningRate = v; }
        });
        const speedSlider = ui.slider('Train Speed', {
            min: 1, max: 5, value: trainSpeed, step: 1,
            onChange: v => { trainSpeed = v; }
        });
        paramSection.append(lrSlider, speedSlider);

        const distSection = ui.section('Target Distribution');
        const distSelect = ui.select('Distribution', {
            options: [
                { value: 'ring', label: 'Ring' },
                { value: 'blobs', label: 'Two Blobs' },
                { value: 'spiral', label: 'Spiral' },
                { value: 'grid', label: 'Grid' }
            ],
            value: targetDist,
            onChange: v => { targetDist = v; resetAll(); }
        });
        distSection.append(distSelect);

        const trainSection = ui.section('Training');
        const playback = ui.playback({
            onPlay: () => { trainingActive = true; },
            onPause: () => { trainingActive = false; },
            onStep: () => { trainStep(); },
            onReset: () => { resetAll(); }
        });
        trainSection.append(playback);

        controls.append(paramSection, distSection, trainSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            'A <strong>Generative Adversarial Network (GAN)</strong> consists of two neural networks \u2014 a Generator and a Discriminator \u2014 that compete in a minimax game. The Generator creates fake data to fool the Discriminator, while the Discriminator tries to tell real from fake.',
            [
                {
                    title: 'Adversarial Training',
                    content: 'The Generator and Discriminator are trained simultaneously. The Discriminator learns to classify real vs. fake data, while the Generator learns to produce data that fools the Discriminator. This adversarial dynamic drives both networks to improve.'
                },
                {
                    title: 'How It Works',
                    list: [
                        'Generator takes random noise z and maps it to data space',
                        'Discriminator receives real and generated data, outputs probability of "real"',
                        'D is trained to maximize log D(x) + log(1-D(G(z)))',
                        'G is trained to minimize log(1-D(G(z))) (or maximize log D(G(z)))',
                        'At Nash equilibrium, G produces perfect fakes and D outputs 0.5 everywhere'
                    ]
                },
                {
                    title: 'Mode Collapse',
                    content: 'A common failure mode where the Generator produces only a few types of outputs instead of the full diversity of the target distribution. The Generator finds a "safe" output that fools the Discriminator and stops exploring.'
                },
                {
                    title: 'Training Instability',
                    content: 'GANs are notoriously hard to train. The loss curves often oscillate rather than converge smoothly. Techniques like Wasserstein loss, gradient penalty, and spectral normalization help stabilize training.'
                },
                {
                    title: 'Applications',
                    list: [
                        'Image generation (StyleGAN, BigGAN)',
                        'Image-to-image translation (pix2pix, CycleGAN)',
                        'Super-resolution (SRGAN)',
                        'Style transfer and data augmentation'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Select a target distribution and press play to watch training',
                        'Drag in the latent space to see where the Generator maps noise',
                        'Hover over the heatmap to see the Discriminator\'s confidence',
                        'Watch the generated (magenta) points converge to real (cyan) points'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'GAN Objective',
            '\\min_G \\max_D \\; \\mathbb{E}_{x \\sim p_{data}}[\\log D(x)] + \\mathbb{E}_{z \\sim p_z}[\\log(1 - D(G(z)))]',
            'The Generator minimizes while the Discriminator maximizes this objective.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Discriminator Loss',
            '\\mathcal{L}_D = -\\mathbb{E}[\\log D(x)] - \\mathbb{E}[\\log(1 - D(G(z)))]',
            'D is trained to correctly classify real data (output 1) and fake data (output 0).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Generator Loss',
            '\\mathcal{L}_G = -\\mathbb{E}[\\log D(G(z))]',
            'In practice, G maximizes log D(G(z)) instead of minimizing log(1-D(G(z))) for better gradients.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Nash Equilibrium',
            'p_g = p_{data}, \\quad D^*(x) = \\frac{1}{2} \\; \\forall x',
            'At the optimal solution, the Generator perfectly matches the real data distribution, and the Discriminator cannot distinguish real from fake (outputs 0.5 everywhere).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Optimal Discriminator',
            'D^*_G(x) = \\frac{p_{data}(x)}{p_{data}(x) + p_g(x)}',
            'For a fixed Generator, the optimal Discriminator is the density ratio.'
        ));

        // ---- Init ----
        initNetworks();
        generateRealData();
        regenerateGenPoints();
        updateHeatmap();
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
