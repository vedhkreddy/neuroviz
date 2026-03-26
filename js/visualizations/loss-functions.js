/* ============================================
   NeuroViz — Loss Functions Visualization
   MSE/MAE/Huber comparison, cross-entropy,
   multi-class CE, contrastive loss, loss landscape
   ============================================ */

NeuroViz.register({
    id: 'loss-functions',
    name: 'Loss Functions',
    category: 'core-concepts',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H;
        let stopAnim = null;
        let time = 0;

        // View mode
        let viewMode = 'regression'; // 'regression', 'crossentropy', 'multiclass', 'contrastive', 'landscape'

        // Hover state
        let hoverX = null;
        let mouseScreenX = null, mouseScreenY = null;

        // Regression losses
        let showMSE = true, showMAE = true, showHuber = true;
        let huberDelta = 1.0;
        let showGradients = false;
        let yTrue = 0;

        // Cross-entropy
        let cePredicted = 0.7;

        // Multi-class
        let numClasses = 4;
        let trueClass = 0;
        let classProbabilities = [0.6, 0.2, 0.1, 0.1];
        let dragClassIdx = -1;

        // Contrastive / Triplet
        let anchorPos = { x: 0, y: 0 };
        let positivePos = { x: 0.8, y: 0.5 };
        let negativePos = { x: -1.2, y: -0.8 };
        let tripletMargin = 1.0;
        let draggingPoint = null; // 'anchor', 'positive', 'negative'

        // Loss landscape
        let landscapeSlope = 1.0;
        let landscapeIntercept = 0.5;
        let landscapeDataPoints = [];

        // Generate simple linear data for landscape
        function generateLandscapeData() {
            landscapeDataPoints = [];
            const trueSlope = 2.0, trueIntercept = -0.5;
            for (let i = 0; i < 20; i++) {
                const x = -2 + (i / 19) * 4;
                const y = trueSlope * x + trueIntercept + (Math.random() - 0.5) * 0.8;
                landscapeDataPoints.push({ x, y });
            }
        }
        generateLandscapeData();

        // ---- Loss function definitions ----
        function mse(error) { return error * error; }
        function mae(error) { return Math.abs(error); }
        function huber(error, delta) {
            const absErr = Math.abs(error);
            return absErr <= delta ? 0.5 * error * error : delta * (absErr - 0.5 * delta);
        }

        function mseDeriv(error) { return 2 * error; }
        function maeDeriv(error) { return error > 0 ? 1 : error < 0 ? -1 : 0; }
        function huberDeriv(error, delta) {
            return Math.abs(error) <= delta ? error : delta * Math.sign(error);
        }

        function binaryCE(y, p) {
            p = math.clamp(p, 1e-7, 1 - 1e-7);
            return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
        }

        function multiClassCE(probs, trueIdx) {
            return -Math.log(math.clamp(probs[trueIdx], 1e-7, 1));
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
        }

        // ---- Drawing: Regression Losses ----
        function drawRegressionLosses() {
            const padL = 65, padR = 25, padT = 50, padB = 40;
            const plotH = showGradients ? H * 0.42 : H * 0.72;
            const areaW = W - padL - padR;
            const areaH = plotH - padT - padB;

            const xRange = [-4, 4];
            const yMax = showGradients ? 8 : 10;
            const yRange = [0, yMax];

            function toSX(dx) { return padL + ((dx - xRange[0]) / (xRange[1] - xRange[0])) * areaW; }
            function toSY(dy) { return padT + ((yRange[1] - dy) / (yRange[1] - yRange[0])) * areaH; }
            function toDX(sx) { return xRange[0] + ((sx - padL) / areaW) * (xRange[1] - xRange[0]); }

            // Title
            draw.text(ctx, 'REGRESSION LOSS FUNCTIONS', W / 2, 22, {
                color: colors.yellow, size: 13, weight: '600', mono: true
            });
            draw.text(ctx, `y_true = ${yTrue.toFixed(1)}   |   error = y_pred - y_true`, W / 2, 38, {
                color: '#888', size: 10, mono: true
            });

            // Grid
            ctx.strokeStyle = 'rgba(255,255,255,0.05)';
            for (let gx = Math.ceil(xRange[0]); gx <= xRange[1]; gx++) {
                const sx = toSX(gx);
                ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + areaH); ctx.stroke();
                draw.text(ctx, gx.toString(), sx, padT + areaH + 16, { color: '#555', size: 9, mono: true });
            }
            for (let gy = 0; gy <= yMax; gy += yMax > 5 ? 2 : 1) {
                const sy = toSY(gy);
                ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + areaW, sy); ctx.stroke();
                draw.text(ctx, gy.toString(), padL - 20, sy + 3, { color: '#555', size: 9, mono: true });
            }

            // Zero axis
            draw.line(ctx, toSX(0), padT, toSX(0), padT + areaH, 'rgba(255,255,255,0.15)', 1);
            draw.line(ctx, padL, toSY(0), padL + areaW, toSY(0), 'rgba(255,255,255,0.15)', 1);

            // x-axis label
            draw.text(ctx, 'error (y_pred - y_true)', padL + areaW / 2, padT + areaH + 32, {
                color: '#666', size: 10, mono: true
            });

            // Plot loss curves
            const step = (xRange[1] - xRange[0]) / (areaW * 0.5);
            const lossDefs = [];
            if (showMSE) lossDefs.push({ label: 'MSE', fn: e => mse(e), color: colors.cyan });
            if (showMAE) lossDefs.push({ label: 'MAE', fn: e => mae(e), color: colors.magenta });
            if (showHuber) lossDefs.push({ label: `Huber (δ=${huberDelta.toFixed(1)})`, fn: e => huber(e, huberDelta), color: colors.yellow });

            for (const ldef of lossDefs) {
                ctx.save();
                ctx.shadowColor = ldef.color;
                ctx.shadowBlur = 10;
                ctx.strokeStyle = ldef.color;
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                let started = false;
                for (let dx = xRange[0]; dx <= xRange[1]; dx += step) {
                    const dy = ldef.fn(dx);
                    const sx = toSX(dx);
                    const sy = toSY(math.clamp(dy, 0, yMax + 1));
                    if (!started) { ctx.moveTo(sx, sy); started = true; }
                    else ctx.lineTo(sx, sy);
                }
                ctx.stroke();
                ctx.shadowBlur = 0;
                ctx.restore();
            }

            // Huber delta markers
            if (showHuber) {
                const leftD = toSX(-huberDelta);
                const rightD = toSX(huberDelta);
                ctx.setLineDash([4, 4]);
                draw.line(ctx, leftD, padT, leftD, padT + areaH, colors.yellow + '50', 1);
                draw.line(ctx, rightD, padT, rightD, padT + areaH, colors.yellow + '50', 1);
                ctx.setLineDash([]);
                draw.text(ctx, '-δ', leftD, padT + areaH + 16, { color: colors.yellow + '88', size: 8, mono: true });
                draw.text(ctx, '+δ', rightD, padT + areaH + 16, { color: colors.yellow + '88', size: 8, mono: true });
            }

            // Legend
            let ly = padT + 10;
            for (const ldef of lossDefs) {
                ctx.fillStyle = ldef.color;
                ctx.fillRect(padL + 15, ly - 5, 14, 3);
                draw.text(ctx, ldef.label, padL + 38, ly - 2, { color: ldef.color, size: 10, mono: true, align: 'left' });
                ly += 18;
            }

            // Hover
            if (mouseScreenX !== null && mouseScreenX >= padL && mouseScreenX <= padL + areaW && mouseScreenY < plotH) {
                const hx = toDX(mouseScreenX);
                const sx = toSX(hx);
                draw.line(ctx, sx, padT, sx, padT + areaH, 'rgba(255,255,255,0.3)', 1);

                let labelY = padT + 20;
                for (const ldef of lossDefs) {
                    const val = ldef.fn(hx);
                    const sy = toSY(math.clamp(val, 0, yMax));
                    draw.glowCircle(ctx, sx, sy, 4, ldef.color, 1, 10);
                    draw.text(ctx, `${ldef.label}: ${val.toFixed(4)}`, sx + 12, labelY, {
                        color: ldef.color, size: 10, mono: true, align: 'left'
                    });
                    labelY += 16;
                }
                draw.text(ctx, `error = ${hx.toFixed(2)}`, sx, padT + areaH + 28, {
                    color: '#aaa', size: 9, mono: true
                });
            }

            // ---- Gradient plots (below) ----
            if (showGradients) {
                const gPlotY = plotH + 15;
                const gPlotH = H - gPlotY - 10;
                const gAreaH = gPlotH - 35;
                const gYRange = [-5, 5];

                function toGSY(dy) { return gPlotY + 20 + ((gYRange[1] - dy) / (gYRange[1] - gYRange[0])) * gAreaH; }

                draw.text(ctx, 'GRADIENTS', W / 2, gPlotY + 10, {
                    color: colors.green, size: 11, weight: '600', mono: true
                });

                draw.line(ctx, padL, toGSY(0), padL + areaW, toGSY(0), 'rgba(255,255,255,0.15)', 1);

                const gradDefs = [];
                if (showMSE) gradDefs.push({ label: 'MSE', fn: e => mseDeriv(e), color: colors.cyan });
                if (showMAE) gradDefs.push({ label: 'MAE', fn: e => maeDeriv(e), color: colors.magenta });
                if (showHuber) gradDefs.push({ label: 'Huber', fn: e => huberDeriv(e, huberDelta), color: colors.yellow });

                for (const gdef of gradDefs) {
                    ctx.save();
                    ctx.shadowColor = gdef.color;
                    ctx.shadowBlur = 8;
                    ctx.strokeStyle = gdef.color + 'bb';
                    ctx.lineWidth = 2;
                    ctx.setLineDash([5, 3]);
                    ctx.beginPath();
                    let started = false;
                    for (let dx = xRange[0]; dx <= xRange[1]; dx += step) {
                        const dy = gdef.fn(dx);
                        const sx = toSX(dx);
                        const sy = toGSY(math.clamp(dy, gYRange[0], gYRange[1]));
                        if (!started) { ctx.moveTo(sx, sy); started = true; }
                        else ctx.lineTo(sx, sy);
                    }
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.shadowBlur = 0;
                    ctx.restore();
                }

                // Annotations
                draw.text(ctx, 'MSE: gradient grows with error', padL + 20, gPlotY + gAreaH + 36, {
                    color: colors.cyan + 'aa', size: 9, mono: true, align: 'left'
                });
                draw.text(ctx, 'MAE: constant magnitude ±1', W / 2, gPlotY + gAreaH + 36, {
                    color: colors.magenta + 'aa', size: 9, mono: true
                });
            }
        }

        // ---- Drawing: Binary Cross-Entropy ----
        function drawCrossEntropy() {
            const padL = 65, padR = 25, padT = 50, padB = 40;
            const plotH = H * 0.55;
            const areaW = W - padL - padR;
            const areaH = plotH - padT - padB;

            const xRange = [0.01, 0.99];
            const yRange = [0, 6];

            function toSX(dx) { return padL + ((dx - xRange[0]) / (xRange[1] - xRange[0])) * areaW; }
            function toSY(dy) { return padT + ((yRange[1] - dy) / (yRange[1] - yRange[0])) * areaH; }

            draw.text(ctx, 'BINARY CROSS-ENTROPY', W / 2, 22, {
                color: colors.magenta, size: 13, weight: '600', mono: true
            });

            // Grid
            ctx.strokeStyle = 'rgba(255,255,255,0.05)';
            for (let gx = 0; gx <= 1; gx += 0.2) {
                const sx = toSX(gx);
                ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + areaH); ctx.stroke();
                draw.text(ctx, gx.toFixed(1), sx, padT + areaH + 16, { color: '#555', size: 9, mono: true });
            }
            for (let gy = 0; gy <= 6; gy++) {
                const sy = toSY(gy);
                ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + areaW, sy); ctx.stroke();
                draw.text(ctx, gy.toString(), padL - 18, sy + 3, { color: '#555', size: 9, mono: true });
            }

            draw.text(ctx, 'predicted probability p', padL + areaW / 2, padT + areaH + 32, {
                color: '#666', size: 10, mono: true
            });
            draw.text(ctx, 'loss', padL - 40, padT + areaH / 2, {
                color: '#666', size: 10, mono: true
            });

            // Plot loss when y=1: -log(p)
            const step = 0.005;
            ctx.save();
            ctx.shadowColor = colors.cyan;
            ctx.shadowBlur = 10;
            ctx.strokeStyle = colors.cyan;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            let started = false;
            for (let p = 0.01; p <= 0.99; p += step) {
                const loss = -Math.log(p);
                const sx = toSX(p);
                const sy = toSY(math.clamp(loss, 0, 6));
                if (!started) { ctx.moveTo(sx, sy); started = true; }
                else ctx.lineTo(sx, sy);
            }
            ctx.stroke();
            ctx.shadowBlur = 0;
            ctx.restore();

            // Plot loss when y=0: -log(1-p)
            ctx.save();
            ctx.shadowColor = colors.magenta;
            ctx.shadowBlur = 10;
            ctx.strokeStyle = colors.magenta;
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            started = false;
            for (let p = 0.01; p <= 0.99; p += step) {
                const loss = -Math.log(1 - p);
                const sx = toSX(p);
                const sy = toSY(math.clamp(loss, 0, 6));
                if (!started) { ctx.moveTo(sx, sy); started = true; }
                else ctx.lineTo(sx, sy);
            }
            ctx.stroke();
            ctx.shadowBlur = 0;
            ctx.restore();

            // Legend
            draw.text(ctx, 'y=1: -log(p)', padL + 30, padT + 14, {
                color: colors.cyan, size: 11, mono: true, align: 'left'
            });
            draw.text(ctx, 'y=0: -log(1-p)', padL + 30, padT + 30, {
                color: colors.magenta, size: 11, mono: true, align: 'left'
            });

            // Interactive predicted probability line
            const predSX = toSX(cePredicted);
            draw.line(ctx, predSX, padT, predSX, padT + areaH, 'rgba(255,255,255,0.4)', 2);

            const lossY1 = binaryCE(1, cePredicted);
            const lossY0 = binaryCE(0, cePredicted);
            draw.glowCircle(ctx, predSX, toSY(math.clamp(lossY1, 0, 6)), 6, colors.cyan, 1, 12);
            draw.glowCircle(ctx, predSX, toSY(math.clamp(lossY0, 0, 6)), 6, colors.magenta, 1, 12);

            // Value labels
            draw.text(ctx, `p = ${cePredicted.toFixed(3)}`, predSX, padT - 10, {
                color: colors.yellow, size: 11, mono: true, weight: 'bold'
            });

            // Info panel below
            const infoY = plotH + 20;
            draw.roundRect(ctx, 20, infoY, W - 40, H - infoY - 15, 10, 'rgba(6,6,20,0.92)', 'rgba(255,255,255,0.06)');

            draw.text(ctx, `Predicted: p = ${cePredicted.toFixed(3)}`, W / 2, infoY + 25, {
                color: colors.yellow, size: 13, mono: true, weight: 'bold'
            });

            const colW = (W - 80) / 2;

            // y=1 case
            draw.text(ctx, 'If true label y = 1:', 50 + colW / 2, infoY + 55, {
                color: colors.cyan, size: 11, mono: true, weight: '600'
            });
            draw.text(ctx, `Loss = -log(${cePredicted.toFixed(3)}) = ${lossY1.toFixed(4)}`, 50 + colW / 2, infoY + 78, {
                color: colors.cyan, size: 11, mono: true
            });
            const y1Verdict = cePredicted > 0.5 ? 'Correct & confident' : cePredicted > 0.2 ? 'Uncertain' : 'Confidently WRONG';
            const y1Color = cePredicted > 0.5 ? colors.green : cePredicted > 0.2 ? colors.yellow : colors.magenta;
            draw.text(ctx, y1Verdict, 50 + colW / 2, infoY + 98, {
                color: y1Color, size: 11, mono: true, weight: 'bold'
            });

            // y=0 case
            draw.text(ctx, 'If true label y = 0:', 50 + colW + colW / 2, infoY + 55, {
                color: colors.magenta, size: 11, mono: true, weight: '600'
            });
            draw.text(ctx, `Loss = -log(${(1 - cePredicted).toFixed(3)}) = ${lossY0.toFixed(4)}`, 50 + colW + colW / 2, infoY + 78, {
                color: colors.magenta, size: 11, mono: true
            });
            const y0Verdict = cePredicted < 0.5 ? 'Correct & confident' : cePredicted < 0.8 ? 'Uncertain' : 'Confidently WRONG';
            const y0Color = cePredicted < 0.5 ? colors.green : cePredicted < 0.8 ? colors.yellow : colors.magenta;
            draw.text(ctx, y0Verdict, 50 + colW + colW / 2, infoY + 98, {
                color: y0Color, size: 11, mono: true, weight: 'bold'
            });

            // Key insight
            draw.text(ctx, 'Key insight: CE punishes confident wrong predictions exponentially more than uncertain ones.', W / 2, infoY + 130, {
                color: '#888', size: 10, mono: true
            });
        }

        // ---- Drawing: Multi-Class Cross-Entropy ----
        function drawMultiClassCE() {
            draw.text(ctx, 'MULTI-CLASS CROSS-ENTROPY', W / 2, 22, {
                color: colors.orange, size: 13, weight: '600', mono: true
            });

            const classLabels = ['Cat', 'Dog', 'Bird', 'Fish'];
            const classColors = [colors.cyan, colors.magenta, colors.yellow, colors.green];

            // Softmax probabilities
            const probs = [...classProbabilities];
            const sum = probs.reduce((a, b) => a + b, 0);
            for (let i = 0; i < probs.length; i++) probs[i] /= sum;

            // Bar chart of probabilities
            const barAreaX = 60;
            const barAreaW = W - 120;
            const barAreaY = 70;
            const barAreaH = H * 0.35;
            const barW = barAreaW / numClasses - 20;

            // CE loss
            const ceLoss = multiClassCE(probs, trueClass);

            for (let i = 0; i < numClasses; i++) {
                const bx = barAreaX + i * (barAreaW / numClasses) + 10;
                const barH = probs[i] * barAreaH;
                const by = barAreaY + barAreaH - barH;

                // Background
                ctx.fillStyle = classColors[i] + '15';
                ctx.fillRect(bx, barAreaY, barW, barAreaH);

                // Bar
                ctx.save();
                ctx.shadowColor = classColors[i];
                ctx.shadowBlur = i === trueClass ? 15 : 5;
                ctx.fillStyle = classColors[i] + (i === trueClass ? 'cc' : '70');
                ctx.fillRect(bx + 2, by, barW - 4, barH);
                ctx.shadowBlur = 0;
                ctx.restore();

                // True class indicator
                if (i === trueClass) {
                    draw.text(ctx, 'TRUE', bx + barW / 2, barAreaY - 14, {
                        color: colors.green, size: 10, weight: 'bold', mono: true
                    });
                    ctx.strokeStyle = colors.green;
                    ctx.lineWidth = 2;
                    ctx.strokeRect(bx - 2, barAreaY - 2, barW + 4, barAreaH + 4);
                }

                // Probability label
                draw.text(ctx, `${(probs[i] * 100).toFixed(1)}%`, bx + barW / 2, by - 10, {
                    color: classColors[i], size: 12, mono: true, weight: 'bold'
                });

                // Class label
                draw.text(ctx, classLabels[i], bx + barW / 2, barAreaY + barAreaH + 18, {
                    color: '#aaa', size: 11, mono: true
                });

                // One-hot target
                const targetVal = i === trueClass ? '1' : '0';
                draw.text(ctx, `t=${targetVal}`, bx + barW / 2, barAreaY + barAreaH + 34, {
                    color: i === trueClass ? colors.green : '#555', size: 10, mono: true
                });
            }

            // Drag instruction
            draw.text(ctx, 'Adjust probabilities with sliders below', W / 2, barAreaY + barAreaH + 54, {
                color: '#666', size: 9, mono: true
            });

            // Loss value
            const lossY = barAreaY + barAreaH + 80;
            draw.roundRect(ctx, W * 0.2, lossY, W * 0.6, 80, 10, 'rgba(6,6,20,0.92)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'Cross-Entropy Loss', W / 2, lossY + 22, {
                color: '#aaa', size: 11, mono: true
            });
            draw.text(ctx, `L = -log(p_true) = -log(${probs[trueClass].toFixed(4)}) = ${ceLoss.toFixed(4)}`, W / 2, lossY + 45, {
                color: colors.orange, size: 14, mono: true, weight: 'bold'
            });

            // Color code the loss
            const lossColor = ceLoss < 0.5 ? colors.green : ceLoss < 2 ? colors.yellow : colors.magenta;
            draw.text(ctx, ceLoss < 0.5 ? 'LOW LOSS — Good prediction!' : ceLoss < 2 ? 'MODERATE LOSS' : 'HIGH LOSS — Wrong prediction!', W / 2, lossY + 66, {
                color: lossColor, size: 11, mono: true, weight: 'bold'
            });
        }

        // ---- Drawing: Contrastive/Triplet Loss ----
        function drawContrastiveLoss() {
            draw.text(ctx, 'TRIPLET LOSS', W / 2, 22, {
                color: colors.purple, size: 13, weight: '600', mono: true
            });

            const plotCX = W / 2;
            const plotCY = H * 0.4;
            const plotScale = Math.min(W, H) * 0.18;

            function toSX(dx) { return plotCX + dx * plotScale; }
            function toSY(dy) { return plotCY - dy * plotScale; }
            function toDX(sx) { return (sx - plotCX) / plotScale; }
            function toDY(sy) { return (plotCY - sy) / plotScale; }

            // Light grid
            ctx.strokeStyle = 'rgba(255,255,255,0.04)';
            for (let g = -3; g <= 3; g++) {
                ctx.beginPath(); ctx.moveTo(toSX(g), toSY(-3)); ctx.lineTo(toSX(g), toSY(3)); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(toSX(-3), toSY(g)); ctx.lineTo(toSX(3), toSY(g)); ctx.stroke();
            }

            // Distances
            const dAP = math.dist(anchorPos.x, anchorPos.y, positivePos.x, positivePos.y);
            const dAN = math.dist(anchorPos.x, anchorPos.y, negativePos.x, negativePos.y);
            const tripletLoss = Math.max(0, dAP - dAN + tripletMargin);

            // Draw distance lines
            draw.glowLine(ctx, toSX(anchorPos.x), toSY(anchorPos.y), toSX(positivePos.x), toSY(positivePos.y),
                colors.green, 2, 10);
            draw.glowLine(ctx, toSX(anchorPos.x), toSY(anchorPos.y), toSX(negativePos.x), toSY(negativePos.y),
                colors.magenta, 2, 10);

            // Distance labels on lines
            const apMidX = (anchorPos.x + positivePos.x) / 2;
            const apMidY = (anchorPos.y + positivePos.y) / 2;
            draw.text(ctx, `d+ = ${dAP.toFixed(3)}`, toSX(apMidX) - 5, toSY(apMidY) - 15, {
                color: colors.green, size: 10, mono: true
            });

            const anMidX = (anchorPos.x + negativePos.x) / 2;
            const anMidY = (anchorPos.y + negativePos.y) / 2;
            draw.text(ctx, `d- = ${dAN.toFixed(3)}`, toSX(anMidX) + 10, toSY(anMidY) - 15, {
                color: colors.magenta, size: 10, mono: true
            });

            // Margin circle around anchor
            ctx.save();
            ctx.setLineDash([6, 4]);
            ctx.strokeStyle = colors.yellow + '40';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(toSX(anchorPos.x), toSY(anchorPos.y), tripletMargin * plotScale, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.restore();
            draw.text(ctx, `margin = ${tripletMargin.toFixed(1)}`, toSX(anchorPos.x) + tripletMargin * plotScale + 10, toSY(anchorPos.y), {
                color: colors.yellow + '88', size: 9, mono: true, align: 'left'
            });

            // Draw points
            const pointDefs = [
                { pos: anchorPos, label: 'Anchor', color: colors.yellow, id: 'anchor' },
                { pos: positivePos, label: 'Positive', color: colors.green, id: 'positive' },
                { pos: negativePos, label: 'Negative', color: colors.magenta, id: 'negative' }
            ];

            for (const pd of pointDefs) {
                const sx = toSX(pd.pos.x);
                const sy = toSY(pd.pos.y);
                const isDragging = draggingPoint === pd.id;
                draw.glowCircle(ctx, sx, sy, isDragging ? 14 : 10, pd.color, 1, isDragging ? 25 : 15);
                draw.text(ctx, pd.label, sx, sy - 20, { color: pd.color, size: 10, mono: true, weight: 'bold' });
                draw.text(ctx, `(${pd.pos.x.toFixed(1)}, ${pd.pos.y.toFixed(1)})`, sx, sy + 20, {
                    color: '#888', size: 9, mono: true
                });
            }

            // Loss panel
            const lossY = H * 0.72;
            draw.roundRect(ctx, W * 0.1, lossY, W * 0.8, H - lossY - 20, 10, 'rgba(6,6,20,0.92)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'Triplet Loss = max(0, d(a,p) - d(a,n) + margin)', W / 2, lossY + 22, {
                color: '#aaa', size: 10, mono: true
            });
            draw.text(ctx, `= max(0, ${dAP.toFixed(3)} - ${dAN.toFixed(3)} + ${tripletMargin.toFixed(1)})`, W / 2, lossY + 44, {
                color: '#ccc', size: 11, mono: true
            });

            const lossColor = tripletLoss === 0 ? colors.green : tripletLoss < 1 ? colors.yellow : colors.magenta;
            draw.text(ctx, `= ${tripletLoss.toFixed(4)}`, W / 2, lossY + 68, {
                color: lossColor, size: 16, mono: true, weight: 'bold'
            });

            const verdict = tripletLoss === 0 ? 'SATISFIED — Negative is farther than positive + margin' : 'VIOLATED — Need to push negative away or pull positive closer';
            draw.text(ctx, verdict, W / 2, lossY + 92, {
                color: lossColor, size: 10, mono: true
            });

            // Interaction hint
            draw.text(ctx, 'Drag the points to see the loss change', W / 2, lossY + 114, {
                color: '#555', size: 9, mono: true
            });

            // Store transform for mouse handling
            canvas._tripletToSX = toSX;
            canvas._tripletToSY = toSY;
            canvas._tripletToDX = toDX;
            canvas._tripletToDY = toDY;
        }

        // ---- Drawing: Loss Landscape ----
        function drawLossLandscape() {
            draw.text(ctx, 'LOSS LANDSCAPE (MSE for Linear Regression)', W / 2, 22, {
                color: colors.green, size: 13, weight: '600', mono: true
            });

            // Left: data plot with regression line
            const leftW = W * 0.45;
            const rightX = W * 0.52;
            const rightW = W * 0.45;
            const plotY = 50;
            const plotH = H - 80;

            // ---- Left: scatter + line ----
            const dataXRange = [-2.5, 2.5];
            const dataYRange = [-6, 6];
            const padL = 45, padT = 10, padB = 30;
            const areaW = leftW - padL - 10;
            const areaH = plotH - padT - padB;

            function toSX(dx) { return padL + ((dx - dataXRange[0]) / (dataXRange[1] - dataXRange[0])) * areaW; }
            function toSY(dy) { return plotY + padT + ((dataYRange[1] - dy) / (dataYRange[1] - dataYRange[0])) * areaH; }

            // Axes
            draw.line(ctx, toSX(dataXRange[0]), toSY(0), toSX(dataXRange[1]), toSY(0), 'rgba(255,255,255,0.12)', 1);
            draw.line(ctx, toSX(0), toSY(dataYRange[0]), toSX(0), toSY(dataYRange[1]), 'rgba(255,255,255,0.12)', 1);

            // Data points
            for (const pt of landscapeDataPoints) {
                const sx = toSX(pt.x);
                const sy = toSY(pt.y);
                draw.glowCircle(ctx, sx, sy, 4, colors.cyan, 0.8, 8);
            }

            // Regression line
            const lineY1 = landscapeSlope * dataXRange[0] + landscapeIntercept;
            const lineY2 = landscapeSlope * dataXRange[1] + landscapeIntercept;
            draw.glowLine(ctx, toSX(dataXRange[0]), toSY(lineY1), toSX(dataXRange[1]), toSY(lineY2), colors.yellow, 2.5, 12);

            // Residuals
            for (const pt of landscapeDataPoints) {
                const pred = landscapeSlope * pt.x + landscapeIntercept;
                const sx = toSX(pt.x);
                draw.line(ctx, sx, toSY(pt.y), sx, toSY(pred), colors.magenta + '60', 1);
            }

            // MSE value
            let mseLoss = 0;
            for (const pt of landscapeDataPoints) {
                const pred = landscapeSlope * pt.x + landscapeIntercept;
                mseLoss += (pt.y - pred) ** 2;
            }
            mseLoss /= landscapeDataPoints.length;

            draw.text(ctx, `MSE = ${mseLoss.toFixed(3)}`, leftW / 2, plotY + plotH - 5, {
                color: colors.yellow, size: 12, mono: true, weight: 'bold'
            });
            draw.text(ctx, `y = ${landscapeSlope.toFixed(2)}x + ${landscapeIntercept.toFixed(2)}`, leftW / 2, plotY + 6, {
                color: colors.yellow, size: 10, mono: true
            });

            // ---- Right: contour plot of loss surface ----
            const slopeRange = [-1, 4];
            const intRange = [-3, 3];
            const contourPad = 10;
            const contourW = rightW - 2 * contourPad;
            const contourH = plotH - 20;
            const contourRes = 60;

            function toContourSX(s) { return rightX + contourPad + ((s - slopeRange[0]) / (slopeRange[1] - slopeRange[0])) * contourW; }
            function toContourSY(i) { return plotY + 10 + ((intRange[1] - i) / (intRange[1] - intRange[0])) * contourH; }

            // Compute loss for each (slope, intercept) pair
            const cellW = contourW / contourRes;
            const cellH = contourH / contourRes;
            let maxLoss = 0;

            // First pass to find max
            for (let gy = 0; gy < contourRes; gy++) {
                for (let gx = 0; gx < contourRes; gx++) {
                    const s = slopeRange[0] + (gx / contourRes) * (slopeRange[1] - slopeRange[0]);
                    const interc = intRange[1] - (gy / contourRes) * (intRange[1] - intRange[0]);
                    let loss = 0;
                    for (const pt of landscapeDataPoints) {
                        loss += (pt.y - (s * pt.x + interc)) ** 2;
                    }
                    loss /= landscapeDataPoints.length;
                    if (loss > maxLoss) maxLoss = loss;
                }
            }

            // Render heatmap
            for (let gy = 0; gy < contourRes; gy++) {
                for (let gx = 0; gx < contourRes; gx++) {
                    const s = slopeRange[0] + (gx / contourRes) * (slopeRange[1] - slopeRange[0]);
                    const interc = intRange[1] - (gy / contourRes) * (intRange[1] - intRange[0]);
                    let loss = 0;
                    for (const pt of landscapeDataPoints) {
                        loss += (pt.y - (s * pt.x + interc)) ** 2;
                    }
                    loss /= landscapeDataPoints.length;

                    const t = math.clamp(loss / Math.max(maxLoss, 1), 0, 1);
                    // Color: low loss = dark blue/green, high loss = bright magenta
                    const logT = Math.log(t + 0.01) / Math.log(1.01);
                    const normalized = math.clamp((logT + 4.6) / 4.6, 0, 1);
                    const r = Math.round(normalized * 255);
                    const g = Math.round((1 - normalized) * 60);
                    const b = Math.round((1 - normalized) * 120 + normalized * 80);

                    ctx.fillStyle = `rgb(${r},${g},${b})`;
                    const sx = rightX + contourPad + gx * cellW;
                    const sy = plotY + 10 + gy * cellH;
                    ctx.fillRect(sx, sy, cellW + 1, cellH + 1);
                }
            }

            // Contour lines
            const contourLevels = [0.5, 1, 2, 4, 8, 16];
            for (const level of contourLevels) {
                if (level > maxLoss) continue;
                ctx.strokeStyle = 'rgba(255,255,255,0.15)';
                ctx.lineWidth = 0.5;
                // Simple marching — just draw threshold boundaries
                for (let gy = 0; gy < contourRes - 1; gy++) {
                    for (let gx = 0; gx < contourRes - 1; gx++) {
                        const s1 = slopeRange[0] + (gx / contourRes) * (slopeRange[1] - slopeRange[0]);
                        const i1 = intRange[1] - (gy / contourRes) * (intRange[1] - intRange[0]);
                        const s2 = slopeRange[0] + ((gx + 1) / contourRes) * (slopeRange[1] - slopeRange[0]);
                        const i2 = intRange[1] - ((gy + 1) / contourRes) * (intRange[1] - intRange[0]);

                        let l1 = 0, l2 = 0;
                        for (const pt of landscapeDataPoints) {
                            l1 += (pt.y - (s1 * pt.x + i1)) ** 2;
                            l2 += (pt.y - (s2 * pt.x + i1)) ** 2;
                        }
                        l1 /= landscapeDataPoints.length;
                        l2 /= landscapeDataPoints.length;

                        if ((l1 < level) !== (l2 < level)) {
                            const sx = rightX + contourPad + (gx + 0.5) * cellW;
                            const sy = plotY + 10 + gy * cellH;
                            ctx.fillStyle = 'rgba(255,255,255,0.3)';
                            ctx.fillRect(sx, sy, 1, cellH);
                        }
                    }
                }
            }

            // Current position on landscape
            const posSX = toContourSX(landscapeSlope);
            const posSY = toContourSY(landscapeIntercept);
            draw.glowCircle(ctx, posSX, posSY, 7, colors.yellow, 1, 18);
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 2;
            ctx.beginPath();
            // Crosshair
            ctx.moveTo(posSX - 10, posSY); ctx.lineTo(posSX + 10, posSY);
            ctx.moveTo(posSX, posSY - 10); ctx.lineTo(posSX, posSY + 10);
            ctx.stroke();

            // Labels
            draw.text(ctx, 'slope', rightX + rightW / 2, plotY + contourH + 24, {
                color: '#888', size: 10, mono: true
            });
            draw.text(ctx, 'intercept', rightX + contourPad - 8, plotY + contourH / 2 + 10, {
                color: '#888', size: 10, mono: true, angle: -Math.PI / 2
            });

            // Scale labels
            draw.text(ctx, slopeRange[0].toString(), rightX + contourPad, plotY + contourH + 14, { color: '#555', size: 8, mono: true });
            draw.text(ctx, slopeRange[1].toString(), rightX + contourPad + contourW, plotY + contourH + 14, { color: '#555', size: 8, mono: true });
            draw.text(ctx, intRange[1].toString(), rightX + contourPad - 18, plotY + 14, { color: '#555', size: 8, mono: true });
            draw.text(ctx, intRange[0].toString(), rightX + contourPad - 18, plotY + contourH + 6, { color: '#555', size: 8, mono: true });
        }

        // ---- Main render ----
        function render(timestamp) {
            time = timestamp * 0.001;
            draw.clear(ctx);
            draw.grid(ctx, W, H, 50);

            switch (viewMode) {
                case 'regression': drawRegressionLosses(); break;
                case 'crossentropy': drawCrossEntropy(); break;
                case 'multiclass': drawMultiClassCE(); break;
                case 'contrastive': drawContrastiveLoss(); break;
                case 'landscape': drawLossLandscape(); break;
            }
        }

        // ---- Canvas interaction ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            mouseScreenX = e.clientX - rect.left;
            mouseScreenY = e.clientY - rect.top;

            if (viewMode === 'contrastive' && draggingPoint) {
                const toDX = canvas._tripletToDX;
                const toDY = canvas._tripletToDY;
                if (toDX && toDY) {
                    const dx = toDX(mouseScreenX);
                    const dy = toDY(mouseScreenY);
                    if (draggingPoint === 'anchor') { anchorPos.x = dx; anchorPos.y = dy; }
                    else if (draggingPoint === 'positive') { positivePos.x = dx; positivePos.y = dy; }
                    else if (draggingPoint === 'negative') { negativePos.x = dx; negativePos.y = dy; }
                }
            }
        });

        canvas.addEventListener('mousedown', (e) => {
            if (viewMode !== 'contrastive') return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const toSX = canvas._tripletToSX;
            const toSY = canvas._tripletToSY;
            if (!toSX || !toSY) return;

            const pts = [
                { pos: anchorPos, id: 'anchor' },
                { pos: positivePos, id: 'positive' },
                { pos: negativePos, id: 'negative' }
            ];
            for (const p of pts) {
                if (math.dist(mx, my, toSX(p.pos.x), toSY(p.pos.y)) < 20) {
                    draggingPoint = p.id;
                    canvas.style.cursor = 'grabbing';
                    return;
                }
            }
        });

        canvas.addEventListener('mouseup', () => {
            draggingPoint = null;
            canvas.style.cursor = 'default';
        });

        canvas.addEventListener('mouseleave', () => {
            mouseScreenX = null;
            mouseScreenY = null;
            draggingPoint = null;
        });

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewBtns = ui.buttonGroup([
            ui.button('Regression', { onClick: () => { viewMode = 'regression'; }, variant: 'primary' }),
            ui.button('Cross-Entropy', { onClick: () => { viewMode = 'crossentropy'; }, variant: 'default' }),
            ui.button('Multi-Class', { onClick: () => { viewMode = 'multiclass'; }, variant: 'default' }),
            ui.button('Triplet Loss', { onClick: () => { viewMode = 'contrastive'; }, variant: 'default' }),
            ui.button('Landscape', { onClick: () => { viewMode = 'landscape'; }, variant: 'default' })
        ]);
        viewSection.append(viewBtns);

        const regSection = ui.section('Regression Losses');
        const mseToggle = ui.toggle('MSE', { value: showMSE, color: colors.cyan, onChange: v => { showMSE = v; } });
        const maeToggle = ui.toggle('MAE', { value: showMAE, color: colors.magenta, onChange: v => { showMAE = v; } });
        const huberToggle = ui.toggle('Huber', { value: showHuber, color: colors.yellow, onChange: v => { showHuber = v; } });
        const gradToggle = ui.toggle('Show Gradients', { value: showGradients, onChange: v => { showGradients = v; } });
        const deltaSlider = ui.slider('Huber Delta', {
            min: 0.1, max: 3, value: huberDelta, step: 0.1,
            onChange: v => { huberDelta = v; }
        });
        const yTrueSlider = ui.slider('y_true', {
            min: -3, max: 3, value: yTrue, step: 0.1,
            onChange: v => { yTrue = v; }
        });
        regSection.append(mseToggle, maeToggle, huberToggle, gradToggle, deltaSlider, yTrueSlider);

        const ceSection = ui.section('Cross-Entropy');
        const cePredSlider = ui.slider('Predicted p', {
            min: 0.01, max: 0.99, value: cePredicted, step: 0.01,
            onChange: v => { cePredicted = v; }
        });
        ceSection.append(cePredSlider);

        const mcSection = ui.section('Multi-Class');
        const trueClassSelect = ui.select('True Class', {
            options: [
                { value: '0', label: 'Cat' },
                { value: '1', label: 'Dog' },
                { value: '2', label: 'Bird' },
                { value: '3', label: 'Fish' }
            ],
            value: '0',
            onChange: v => { trueClass = parseInt(v); }
        });
        const prob0Slider = ui.slider('P(Cat)', { min: 0.01, max: 1, value: 0.6, step: 0.01, onChange: v => { classProbabilities[0] = v; } });
        const prob1Slider = ui.slider('P(Dog)', { min: 0.01, max: 1, value: 0.2, step: 0.01, onChange: v => { classProbabilities[1] = v; } });
        const prob2Slider = ui.slider('P(Bird)', { min: 0.01, max: 1, value: 0.1, step: 0.01, onChange: v => { classProbabilities[2] = v; } });
        const prob3Slider = ui.slider('P(Fish)', { min: 0.01, max: 1, value: 0.1, step: 0.01, onChange: v => { classProbabilities[3] = v; } });
        mcSection.append(trueClassSelect, prob0Slider, prob1Slider, prob2Slider, prob3Slider);

        const tripletSection = ui.section('Triplet Loss');
        const marginSlider = ui.slider('Margin', {
            min: 0.1, max: 3, value: tripletMargin, step: 0.1,
            onChange: v => { tripletMargin = v; }
        });
        tripletSection.append(marginSlider);

        const landscapeSection = ui.section('Loss Landscape');
        const slopeSlider = ui.slider('Slope', {
            min: -1, max: 4, value: landscapeSlope, step: 0.05,
            onChange: v => { landscapeSlope = v; }
        });
        const interceptSlider = ui.slider('Intercept', {
            min: -3, max: 3, value: landscapeIntercept, step: 0.05,
            onChange: v => { landscapeIntercept = v; }
        });
        const newDataBtn = ui.button('New Data', {
            onClick: () => { generateLandscapeData(); },
            variant: 'default'
        });
        landscapeSection.append(slopeSlider, interceptSlider, newDataBtn);

        controls.append(viewSection, regSection, ceSection, mcSection, tripletSection, landscapeSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Loss Functions</strong> measure how far a model\'s predictions are from the true values. Choosing the right loss function is critical — it shapes the optimization landscape and determines what the model learns.',
            [
                {
                    title: 'Regression vs Classification',
                    list: [
                        'Regression: predict continuous values — use MSE, MAE, Huber',
                        'Classification: predict probabilities — use cross-entropy',
                        'Metric learning: learn embeddings — use contrastive/triplet loss'
                    ]
                },
                {
                    title: 'Robustness to Outliers',
                    content: 'MSE penalizes large errors quadratically — outliers dominate training. MAE is more robust (constant gradient magnitude). Huber loss gets the best of both: quadratic for small errors, linear for large ones.'
                },
                {
                    title: 'Gradient Properties',
                    list: [
                        'MSE gradient grows with error — large errors get corrected fast, but can overshoot',
                        'MAE gradient is constant (±1) — stable but slow near the optimum',
                        'Cross-entropy gradient is proportional to (p - y) — naturally balanced'
                    ]
                },
                {
                    title: 'Why Cross-Entropy for Classification?',
                    content: 'CE punishes confident wrong predictions exponentially. Predicting 0.01 when the true label is 1 gives loss of 4.6, while 0.5 gives only 0.69. This forces the model to be both correct and confident.'
                },
                {
                    title: 'When to Use Each Loss',
                    list: [
                        'MSE: standard regression, when outliers are rare',
                        'MAE: when data has outliers you want to ignore',
                        'Huber: best of both — robust yet differentiable',
                        'Binary CE: binary classification (spam/not spam)',
                        'Categorical CE: multi-class classification (ImageNet)',
                        'Triplet/Contrastive: face recognition, similarity learning'
                    ]
                },
                {
                    title: 'Interaction',
                    list: [
                        'Hover over plots to see exact loss values',
                        'Adjust Huber delta to see the transition from quadratic to linear',
                        'Drag predicted probability to see CE behavior',
                        'Drag anchor/positive/negative points for triplet loss',
                        'Move slope/intercept to explore the loss landscape'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Mean Squared Error',
            '\\text{MSE} = \\frac{1}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)^2',
            'Penalizes large errors quadratically. Gradient: 2(y_hat - y). Sensitive to outliers.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Mean Absolute Error',
            '\\text{MAE} = \\frac{1}{N} \\sum_{i=1}^{N} |y_i - \\hat{y}_i|',
            'Constant gradient magnitude. Robust to outliers. Not differentiable at 0.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Huber Loss',
            'L_\\delta(a) = \\begin{cases} \\frac{1}{2}a^2 & |a| \\leq \\delta \\\\ \\delta(|a| - \\frac{1}{2}\\delta) & |a| > \\delta \\end{cases}',
            'Quadratic for small errors, linear for large. Delta controls the transition point.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Binary Cross-Entropy',
            '\\text{BCE} = -[y \\log(p) + (1-y) \\log(1-p)]',
            'Measures divergence between true label y and predicted probability p. Punishes confident mistakes severely.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Multi-Class Cross-Entropy',
            '\\text{CE} = -\\sum_{c=1}^{C} t_c \\log(p_c)',
            'Where t is the one-hot target and p = softmax(logits). Equivalent to -log(p_true_class).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Triplet Loss',
            'L = \\max(0, \\|f(a) - f(p)\\|_2 - \\|f(a) - f(n)\\|_2 + \\alpha)',
            'Pushes positive samples closer and negative samples farther than a margin alpha.'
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
