/* ============================================
   Support Vector Machine Visualization
   ============================================ */
NeuroViz.register({
    id: 'svm',
    name: 'Support Vector Machines',
    category: 'classical-ml',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, ease, tooltip, createCanvas, createTransform } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W = canvasObj.width, H = canvasObj.height;
        let transform = createTransform(W, H, { xRange: [-2, 2], yRange: [-2, 2], padding: 50 });

        let points = [];
        let C = 1.0;
        let kernelType = 'linear';
        let gamma = 1.0;
        let polyDegree = 2;
        let datasetType = 'linear';

        // SVM model state
        let svmModel = null; // { w, b, supportVectors, alphas }
        let boundaryImage = null;
        let boundaryDirty = true;
        const GRID_RES = 60;

        // Interaction
        let dragIdx = -1;
        let mouseX = -1, mouseY = -1;
        let isMouseInCanvas = false;
        let currentClass = 0;
        let isTraining = false;
        let trainProgress = 0;
        let trainAnimW = [0, 0];
        let trainAnimB = 0;
        let targetW = [0, 0];
        let targetB = 0;
        let supportVectorPulse = 0;

        // ---- Kernel functions ----
        function linearKernel(x1, x2) {
            return x1[0] * x2[0] + x1[1] * x2[1];
        }
        function polyKernel(x1, x2) {
            return Math.pow(1 + x1[0] * x2[0] + x1[1] * x2[1], polyDegree);
        }
        function rbfKernel(x1, x2) {
            const d = (x1[0] - x2[0]) ** 2 + (x1[1] - x2[1]) ** 2;
            return Math.exp(-gamma * d);
        }
        function getKernel() {
            switch (kernelType) {
                case 'poly': return polyKernel;
                case 'rbf': return rbfKernel;
                default: return linearKernel;
            }
        }

        // ---- Simplified SMO-like SVM solver ----
        function trainSVM() {
            if (points.length < 2) { svmModel = null; return; }

            const n = points.length;
            const labels = points.map(p => p.label === 0 ? -1 : 1);
            const kernel = getKernel();

            // Precompute kernel matrix
            const K_mat = [];
            for (let i = 0; i < n; i++) {
                K_mat[i] = [];
                for (let j = 0; j < n; j++) {
                    K_mat[i][j] = kernel([points[i].x, points[i].y], [points[j].x, points[j].y]);
                }
            }

            // Simple SMO
            const alphas = new Array(n).fill(0);
            let b = 0;
            const tol = 1e-3;
            const maxIter = 500;

            for (let iter = 0; iter < maxIter; iter++) {
                let changed = 0;
                for (let i = 0; i < n; i++) {
                    let Ei = -labels[i];
                    for (let k = 0; k < n; k++) Ei += alphas[k] * labels[k] * K_mat[k][i];
                    Ei += b * 0; // b handled separately
                    // Recompute with b
                    Ei = 0;
                    for (let k = 0; k < n; k++) Ei += alphas[k] * labels[k] * K_mat[k][i];
                    Ei += b - labels[i];

                    if ((labels[i] * Ei < -tol && alphas[i] < C) ||
                        (labels[i] * Ei > tol && alphas[i] > 0)) {
                        // Pick random j != i
                        let j = i;
                        while (j === i) j = Math.floor(Math.random() * n);

                        let Ej = 0;
                        for (let k = 0; k < n; k++) Ej += alphas[k] * labels[k] * K_mat[k][j];
                        Ej += b - labels[j];

                        const ai_old = alphas[i];
                        const aj_old = alphas[j];

                        let L, Hi;
                        if (labels[i] !== labels[j]) {
                            L = Math.max(0, alphas[j] - alphas[i]);
                            Hi = Math.min(C, C + alphas[j] - alphas[i]);
                        } else {
                            L = Math.max(0, alphas[i] + alphas[j] - C);
                            Hi = Math.min(C, alphas[i] + alphas[j]);
                        }
                        if (Math.abs(L - Hi) < 1e-10) continue;

                        const eta = 2 * K_mat[i][j] - K_mat[i][i] - K_mat[j][j];
                        if (eta >= 0) continue;

                        alphas[j] = aj_old - labels[j] * (Ei - Ej) / eta;
                        alphas[j] = Math.min(Hi, Math.max(L, alphas[j]));

                        if (Math.abs(alphas[j] - aj_old) < 1e-5) continue;

                        alphas[i] = ai_old + labels[i] * labels[j] * (aj_old - alphas[j]);

                        const b1 = b - Ei - labels[i] * (alphas[i] - ai_old) * K_mat[i][i] -
                                    labels[j] * (alphas[j] - aj_old) * K_mat[i][j];
                        const b2 = b - Ej - labels[i] * (alphas[i] - ai_old) * K_mat[i][j] -
                                    labels[j] * (alphas[j] - aj_old) * K_mat[j][j];

                        if (alphas[i] > 0 && alphas[i] < C) b = b1;
                        else if (alphas[j] > 0 && alphas[j] < C) b = b2;
                        else b = (b1 + b2) / 2;

                        changed++;
                    }
                }
                if (changed === 0) break;
            }

            // Find support vectors
            const svIndices = [];
            for (let i = 0; i < n; i++) {
                if (alphas[i] > 1e-5) svIndices.push(i);
            }

            // For linear kernel, compute w
            let w = [0, 0];
            if (kernelType === 'linear') {
                for (let i = 0; i < n; i++) {
                    w[0] += alphas[i] * labels[i] * points[i].x;
                    w[1] += alphas[i] * labels[i] * points[i].y;
                }
            }

            svmModel = { alphas, b, w, labels, supportVectors: svIndices, kernel };
            targetW = [...w];
            targetB = b;
        }

        // Decision function value
        function decisionFunction(px, py) {
            if (!svmModel || points.length < 2) return 0;
            const kernel = getKernel();
            let val = svmModel.b;
            for (let i = 0; i < points.length; i++) {
                if (svmModel.alphas[i] > 1e-8) {
                    val += svmModel.alphas[i] * svmModel.labels[i] *
                           kernel([points[i].x, points[i].y], [px, py]);
                }
            }
            return val;
        }

        // ---- Boundary computation ----
        function computeBoundary() {
            if (!svmModel || points.length < 2) { boundaryImage = null; return; }
            const offscreen = document.createElement('canvas');
            offscreen.width = GRID_RES;
            offscreen.height = GRID_RES;
            const octx = offscreen.getContext('2d');
            const imgData = octx.createImageData(GRID_RES, GRID_RES);

            const { xRange, yRange } = transform;
            for (let gy = 0; gy < GRID_RES; gy++) {
                for (let gx = 0; gx < GRID_RES; gx++) {
                    const dx = xRange[0] + (gx / (GRID_RES - 1)) * (xRange[1] - xRange[0]);
                    const dy = yRange[1] - (gy / (GRID_RES - 1)) * (yRange[1] - yRange[0]);
                    const val = decisionFunction(dx, dy);
                    const cls = val >= 0 ? 1 : 0;
                    const rgb = colors.classColorsRGB[cls % 6];
                    const confidence = Math.min(1, Math.abs(val) * 0.5);
                    const idx = (gy * GRID_RES + gx) * 4;
                    imgData.data[idx] = rgb[0];
                    imgData.data[idx + 1] = rgb[1];
                    imgData.data[idx + 2] = rgb[2];
                    imgData.data[idx + 3] = Math.floor(20 + confidence * 30);
                }
            }
            octx.putImageData(imgData, 0, 0);
            boundaryImage = offscreen;
            boundaryDirty = false;
        }

        // ---- Dataset loading ----
        function loadDataset(type) {
            datasetType = type;
            switch (type) {
                case 'linear': points = data.linear(80, 0.12); break;
                case 'blobs': {
                    const raw = data.blobs(40, [[-0.6, -0.6], [0.6, 0.6]], 0.3);
                    points = raw.map(p => ({ ...p, label: Math.min(p.label, 1) }));
                    break;
                }
                case 'circles': points = data.circles(60, 0.08); break;
                case 'moons': points = data.moons(50, 0.1); break;
                case 'xor': points = data.xor(40, 0.12); break;
                default: points = data.linear(80, 0.12);
            }
            // Ensure binary classes
            points = points.map(p => ({ ...p, label: Math.min(p.label, 1) }));
            retrain();
        }

        function retrain() {
            trainSVM();
            boundaryDirty = true;
            supportVectorPulse = 1.0;
        }

        // ---- Draw hyperplane (linear kernel) ----
        function drawHyperplane() {
            if (!svmModel || kernelType !== 'linear') return;

            const { toScreenX, toScreenY, xRange } = transform;
            const w = trainAnimW;
            const b = trainAnimB;
            const wNorm = Math.sqrt(w[0] * w[0] + w[1] * w[1]);
            if (wNorm < 1e-10) return;

            // Hyperplane: w·x + b = 0
            // Margin lines: w·x + b = ±1
            function getLinePoints(offset) {
                // w[0]*x + w[1]*y + b = offset => y = (offset - b - w[0]*x) / w[1]
                if (Math.abs(w[1]) > 1e-10) {
                    const x1 = xRange[0], x2 = xRange[1];
                    const y1 = (offset - b - w[0] * x1) / w[1];
                    const y2 = (offset - b - w[0] * x2) / w[1];
                    return [toScreenX(x1), toScreenY(y1), toScreenX(x2), toScreenY(y2)];
                } else {
                    const x = (offset - b) / w[0];
                    return [toScreenX(x), toScreenY(-2), toScreenX(x), toScreenY(2)];
                }
            }

            // Margin shading
            const margin1 = getLinePoints(1);
            const margin2 = getLinePoints(-1);
            ctx.save();
            ctx.globalAlpha = 0.06;
            ctx.fillStyle = colors.cyan;
            ctx.beginPath();
            ctx.moveTo(margin1[0], margin1[1]);
            ctx.lineTo(margin1[2], margin1[3]);
            ctx.lineTo(margin2[2], margin2[3]);
            ctx.lineTo(margin2[0], margin2[1]);
            ctx.closePath();
            ctx.fill();
            ctx.restore();

            // Margin lines (dashed)
            const m1 = getLinePoints(1);
            const m2 = getLinePoints(-1);
            draw.line(ctx, m1[0], m1[1], m1[2], m1[3], colors.cyan, 1, [5, 5]);
            draw.line(ctx, m2[0], m2[1], m2[2], m2[3], colors.magenta, 1, [5, 5]);

            // Hyperplane (solid, glowing)
            const hp = getLinePoints(0);
            draw.glowLine(ctx, hp[0], hp[1], hp[2], hp[3], colors.yellow, 2, 12);

            // Margin width annotation
            const marginWidth = 2 / wNorm;
            const midX = (xRange[0] + xRange[1]) / 2;
            const midY = (-b - w[0] * midX) / (Math.abs(w[1]) > 1e-10 ? w[1] : 1);
            const sx = toScreenX(midX);
            const sy = toScreenY(midY);
            draw.text(ctx, `margin: ${marginWidth.toFixed(2)}`, sx, sy - 20, {
                size: 10, mono: true, color: 'rgba(255,255,255,0.5)'
            });
        }

        // ---- 3D kernel projection view ----
        function draw3DProjection() {
            if (kernelType === 'linear') return;

            const boxW = 160, boxH = 120;
            const bx = W - boxW - 15, by = 15;

            // Background
            draw.roundRect(ctx, bx, by, boxW, boxH, 8, 'rgba(4,4,16,0.9)', 'rgba(255,255,255,0.1)');
            draw.text(ctx, 'Kernel Projection', bx + boxW / 2, by + 12, {
                size: 9, mono: true, color: '#55557a'
            });

            // Simple 3D projection
            const cx = bx + boxW / 2;
            const cy = by + boxH / 2 + 10;
            const scale = 30;

            // Draw axes
            ctx.save();
            ctx.globalAlpha = 0.3;
            draw.line(ctx, cx - 40, cy + 20, cx + 40, cy - 20, '#55557a', 1);
            draw.line(ctx, cx, cy + 30, cx, cy - 40, '#55557a', 1);
            draw.line(ctx, cx - 30, cy - 10, cx + 50, cy + 10, '#55557a', 1);
            ctx.restore();

            // Project points to higher dimension
            points.forEach(p => {
                let z = 0;
                if (kernelType === 'rbf') {
                    z = Math.exp(-gamma * (p.x * p.x + p.y * p.y));
                } else if (kernelType === 'poly') {
                    z = Math.pow(1 + p.x * p.x + p.y * p.y, polyDegree / 2) * 0.3;
                }
                // Isometric-ish projection
                const px = cx + (p.x * 0.5 - p.y * 0.3) * scale;
                const py = cy - z * scale * 1.5 + (p.x * 0.2 + p.y * 0.4) * scale;
                const r = 2.5;
                const c = colors.classColors[p.label % 6];
                draw.circle(ctx, px, py, r, c, null);
            });

            // Separating plane hint
            ctx.save();
            ctx.globalAlpha = 0.15;
            ctx.fillStyle = colors.yellow;
            ctx.beginPath();
            ctx.moveTo(cx - 50, cy - 15);
            ctx.lineTo(cx + 50, cy - 25);
            ctx.lineTo(cx + 60, cy + 5);
            ctx.lineTo(cx - 40, cy + 15);
            ctx.closePath();
            ctx.fill();
            ctx.restore();
        }

        // ---- Draw contour lines for non-linear kernels ----
        function drawDecisionContours() {
            if (!svmModel || kernelType === 'linear') return;
            const { toScreenX, toScreenY, xRange, yRange, padding, plotW, plotH } = transform;
            const res = 50;

            // Compute grid of decision values
            const grid = [];
            for (let gy = 0; gy <= res; gy++) {
                grid[gy] = [];
                for (let gx = 0; gx <= res; gx++) {
                    const dx = xRange[0] + (gx / res) * (xRange[1] - xRange[0]);
                    const dy = yRange[1] - (gy / res) * (yRange[1] - yRange[0]);
                    grid[gy][gx] = decisionFunction(dx, dy);
                }
            }

            // Draw contour at val = 0, +1, -1
            [{ val: 0, color: colors.yellow, width: 2, dash: null },
             { val: 1, color: colors.cyan, width: 1, dash: [4, 4] },
             { val: -1, color: colors.magenta, width: 1, dash: [4, 4] }].forEach(contour => {
                ctx.beginPath();
                ctx.strokeStyle = contour.color;
                ctx.lineWidth = contour.width;
                if (contour.dash) ctx.setLineDash(contour.dash);

                for (let gy = 0; gy < res; gy++) {
                    for (let gx = 0; gx < res; gx++) {
                        const v00 = grid[gy][gx] - contour.val;
                        const v10 = grid[gy][gx + 1] - contour.val;
                        const v01 = grid[gy + 1][gx] - contour.val;
                        const v11 = grid[gy + 1][gx + 1] - contour.val;

                        // Simple marching squares (edges only)
                        const sx = gx / res, sy = gy / res;
                        const sw = 1 / res, sh = 1 / res;

                        if (v00 * v10 < 0) {
                            const t = v00 / (v00 - v10);
                            const px = padding + (sx + t * sw) * plotW;
                            const py = padding + sy * plotH;
                            ctx.moveTo(px, py);
                            ctx.lineTo(px, py + 1);
                        }
                        if (v00 * v01 < 0) {
                            const t = v00 / (v00 - v01);
                            const px = padding + sx * plotW;
                            const py = padding + (sy + t * sh) * plotH;
                            ctx.moveTo(px, py);
                            ctx.lineTo(px + 1, py);
                        }
                    }
                }
                ctx.stroke();
                ctx.setLineDash([]);
            });
        }

        // ---- Training animation ----
        let trainAnimStartTime = 0;
        const TRAIN_ANIM_DURATION = 600;

        function startTrainAnimation() {
            const oldW = [...trainAnimW];
            const oldB = trainAnimB;
            retrain();
            if (svmModel && kernelType === 'linear') {
                trainAnimStartTime = performance.now();
                isTraining = true;
                // We animate from old to new
                const newW = [...svmModel.w];
                const newB = svmModel.b;
                targetW = newW;
                targetB = newB;
                // Reset start from current animated position
            } else {
                trainAnimW = svmModel ? [...svmModel.w] : [0, 0];
                trainAnimB = svmModel ? svmModel.b : 0;
            }
        }

        // ---- Render ----
        function render(time) {
            ctx.save();
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            const { toScreenX, toScreenY, padding, plotW, plotH } = transform;

            // Training animation interpolation
            if (isTraining && kernelType === 'linear') {
                const elapsed = time - trainAnimStartTime;
                const t = Math.min(1, elapsed / TRAIN_ANIM_DURATION);
                const et = ease.outCubic(t);
                trainAnimW[0] = math.lerp(trainAnimW[0], targetW[0], et * 0.3);
                trainAnimW[1] = math.lerp(trainAnimW[1], targetW[1], et * 0.3);
                trainAnimB = math.lerp(trainAnimB, targetB, et * 0.3);
                if (t >= 1) {
                    trainAnimW = [...targetW];
                    trainAnimB = targetB;
                    isTraining = false;
                }
            } else if (svmModel && kernelType === 'linear') {
                trainAnimW = [...svmModel.w];
                trainAnimB = svmModel.b;
            }

            // Decision boundary heatmap
            if (boundaryImage && svmModel) {
                ctx.drawImage(boundaryImage, padding, padding, plotW, plotH);
            }

            // Axes
            draw.axes(ctx, W / 2, H / 2, plotW, plotH, { range: [-2, 2] });

            // Hyperplane / contours
            if (svmModel) {
                if (kernelType === 'linear') {
                    drawHyperplane();
                } else {
                    drawDecisionContours();
                }
            }

            // Support vector pulse
            if (supportVectorPulse > 0) {
                supportVectorPulse = Math.max(0, supportVectorPulse - 0.008);
            }

            // Data points
            points.forEach((p, i) => {
                const sx = toScreenX(p.x);
                const sy = toScreenY(p.y);
                const isSV = svmModel && svmModel.supportVectors.includes(i);
                const c = colors.classColors[p.label % 6];

                if (isSV) {
                    // Support vector with pulsing glow
                    const pulseR = 14 + Math.sin(time * 0.003) * 3 * supportVectorPulse +
                                   supportVectorPulse * 8;
                    draw.glowCircle(ctx, sx, sy, pulseR, c, 25, 0.15 + supportVectorPulse * 0.3);
                    draw.circle(ctx, sx, sy, 7, c, 'rgba(255,255,255,0.5)', 2);
                    // SV ring
                    ctx.save();
                    ctx.strokeStyle = c;
                    ctx.lineWidth = 1.5;
                    ctx.setLineDash([3, 3]);
                    ctx.beginPath();
                    ctx.arc(sx, sy, 11, 0, Math.PI * 2);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.restore();
                } else {
                    draw.dataPoint(ctx, sx, sy, p.label, { radius: 5 });
                }

                // Drag highlight
                if (i === dragIdx) {
                    draw.glowCircle(ctx, sx, sy, 15, colors.yellow, 20, 0.3);
                }
            });

            // 3D projection view for non-linear
            draw3DProjection();

            // Boundary recompute
            if (boundaryDirty && svmModel) {
                computeBoundary();
            }

            // Info bar
            const svCount = svmModel ? svmModel.supportVectors.length : 0;
            draw.text(ctx, `C=${C.toFixed(1)}  |  kernel=${kernelType}  |  SVs: ${svCount}  |  ${points.length} pts`, W / 2, H - 12, {
                size: 10, mono: true, color: '#55557a'
            });

            ctx.restore();
        }

        // ---- Events ----
        canvas.addEventListener('mousedown', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = transform.toDataX(mx);
            const dy = transform.toDataY(my);

            // Check if clicking near existing point (drag)
            for (let i = 0; i < points.length; i++) {
                const sx = transform.toScreenX(points[i].x);
                const sy = transform.toScreenY(points[i].y);
                if (Math.hypot(mx - sx, my - sy) < 12) {
                    dragIdx = i;
                    return;
                }
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            mouseX = e.clientX - rect.left;
            mouseY = e.clientY - rect.top;
            isMouseInCanvas = true;

            if (dragIdx >= 0) {
                points[dragIdx].x = transform.toDataX(mouseX);
                points[dragIdx].y = transform.toDataY(mouseY);
                retrain();
                boundaryDirty = true;
            }

            // Tooltip on hover
            for (let i = 0; i < points.length; i++) {
                const sx = transform.toScreenX(points[i].x);
                const sy = transform.toScreenY(points[i].y);
                if (Math.hypot(mouseX - sx, mouseY - sy) < 10) {
                    const isSV = svmModel && svmModel.supportVectors.includes(i);
                    const alpha = svmModel ? svmModel.alphas[i].toFixed(3) : '—';
                    tooltip.show(e.clientX, e.clientY,
                        isSV ? 'Support Vector' : `Class ${points[i].label}`,
                        `\\alpha_${i} = ${alpha}`
                    );
                    return;
                }
            }
            tooltip.hide();
        });

        canvas.addEventListener('mouseup', () => {
            dragIdx = -1;
        });

        canvas.addEventListener('mouseleave', () => {
            isMouseInCanvas = false;
            dragIdx = -1;
            tooltip.hide();
        });

        canvas.addEventListener('click', (e) => {
            if (dragIdx >= 0) return;
            const rect = canvas.getBoundingClientRect();
            const cx = e.clientX - rect.left;
            const cy = e.clientY - rect.top;

            if (cx < transform.padding || cx > W - transform.padding ||
                cy < transform.padding || cy > H - transform.padding) return;

            // Check if click is near existing point (don't add)
            for (let i = 0; i < points.length; i++) {
                const sx = transform.toScreenX(points[i].x);
                const sy = transform.toScreenY(points[i].y);
                if (Math.hypot(cx - sx, cy - sy) < 12) return;
            }

            const dx = transform.toDataX(cx);
            const dy = transform.toDataY(cy);
            points.push({ x: dx, y: dy, label: currentClass });
            currentClass = 1 - currentClass;
            startTrainAnimation();
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            // Remove nearest point
            let bestI = -1, bestD = Infinity;
            points.forEach((p, i) => {
                const d = Math.hypot(mx - transform.toScreenX(p.x), my - transform.toScreenY(p.y));
                if (d < bestD) { bestD = d; bestI = i; }
            });
            if (bestI >= 0 && bestD < 15) {
                points.splice(bestI, 1);
                retrain();
                boundaryDirty = true;
            }
        });

        // ---- Controls ----
        const sec1 = ui.section('SVM Parameters');
        sec1.appendChild(ui.slider('C (regularization)', {
            min: 0.01, max: 100, value: C, step: 0.01,
            onChange: v => { C = v; retrain(); }
        }));
        sec1.appendChild(ui.select('Kernel', {
            options: [
                { value: 'linear', label: 'Linear' },
                { value: 'poly', label: 'Polynomial' },
                { value: 'rbf', label: 'RBF (Gaussian)' }
            ],
            value: kernelType,
            onChange: v => { kernelType = v; retrain(); }
        }));
        sec1.appendChild(ui.slider('Gamma (RBF)', {
            min: 0.1, max: 10, value: gamma, step: 0.1,
            onChange: v => { gamma = v; if (kernelType === 'rbf') retrain(); }
        }));
        sec1.appendChild(ui.slider('Degree (Poly)', {
            min: 2, max: 5, value: polyDegree, step: 1,
            onChange: v => { polyDegree = v; if (kernelType === 'poly') retrain(); }
        }));
        controls.appendChild(sec1);

        const sec2 = ui.section('Dataset');
        sec2.appendChild(ui.select('Preset', {
            options: ['linear', 'blobs', 'circles', 'moons', 'xor'],
            value: datasetType,
            onChange: v => loadDataset(v)
        }));
        sec2.appendChild(ui.buttonGroup([
            ui.button('Retrain', { onClick: () => startTrainAnimation(), variant: 'default' }),
            ui.button('Clear', { onClick: () => { points = []; svmModel = null; boundaryImage = null; } })
        ]));
        const hint = document.createElement('p');
        hint.style.cssText = 'font-size:10px;color:#55557a;margin:8px 0 0;line-height:1.4;';
        hint.innerHTML = 'Click to add points (alternates class)<br>Drag points to move them<br>Right-click to remove';
        sec2.appendChild(hint);
        controls.appendChild(sec2);

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'SVM Objective',
            '\\min_{\\mathbf{w}, b} \\frac{1}{2} \\|\\mathbf{w}\\|^2 + C \\sum_{i=1}^{n} \\xi_i',
            'Minimize weight norm (maximize margin) plus penalty for misclassifications. C controls the trade-off.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Decision Function',
            'f(\\mathbf{x}) = \\text{sign}(\\mathbf{w} \\cdot \\mathbf{x} + b)',
            'Points on one side of the hyperplane are class +1, the other side class -1.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Kernel Functions',
            'K_{\\text{lin}} = \\mathbf{x} \\cdot \\mathbf{y}, \\quad K_{\\text{poly}} = (1 + \\mathbf{x} \\cdot \\mathbf{y})^d, \\quad K_{\\text{rbf}} = e^{-\\gamma \\|\\mathbf{x} - \\mathbf{y}\\|^2}',
            'Kernels compute dot products in higher-dimensional space without explicitly mapping points there (the kernel trick).'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Dual Form & KKT',
            '\\max_\\alpha \\sum_i \\alpha_i - \\frac{1}{2} \\sum_{i,j} \\alpha_i \\alpha_j y_i y_j K(\\mathbf{x}_i, \\mathbf{x}_j)',
            'Subject to 0 ≤ αᵢ ≤ C and Σαᵢyᵢ = 0. Points with αᵢ > 0 are support vectors — the only points that define the hyperplane.'
        ));

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Support Vector Machines (SVMs)</strong> find the hyperplane that maximizes the margin between two classes. Support vectors are the critical points closest to the boundary.',
            [
                {
                    title: 'Maximum Margin Classifier',
                    content: 'SVM finds the decision boundary with the largest possible margin between classes. This typically leads to better generalization than arbitrary separating hyperplanes.'
                },
                {
                    title: 'The Kernel Trick',
                    list: [
                        '<strong>Linear</strong>: Straight-line separation in the original feature space',
                        '<strong>Polynomial</strong>: Maps to higher-degree feature space (curves, circles)',
                        '<strong>RBF</strong>: Maps to infinite-dimensional space, creating highly flexible boundaries',
                        'Kernels avoid the computational cost of explicitly computing high-dimensional features'
                    ]
                },
                {
                    title: 'Soft vs Hard Margin',
                    list: [
                        '<strong>Hard margin (C→∞)</strong>: No misclassifications allowed. Fails if data is not linearly separable.',
                        '<strong>Soft margin (small C)</strong>: Allows some misclassification for a wider margin. More robust to noise.',
                        'C is the penalty for each slack variable ξᵢ (misclassification amount)'
                    ]
                },
                {
                    title: 'Support Vectors',
                    content: 'Only the support vectors (points on or within the margin) determine the hyperplane. Removing any non-support-vector point does not change the decision boundary at all.'
                },
                {
                    title: 'SVMs vs Neural Nets',
                    list: [
                        'SVMs have strong theoretical guarantees (structural risk minimization)',
                        'SVMs work well in high dimensions with few samples',
                        'Neural nets scale better to very large datasets',
                        'SVMs have fewer hyperparameters to tune'
                    ]
                }
            ]
        ));

        // ---- Initialize ----
        loadDataset(datasetType);

        const stopAnim = NeuroViz.animate(render);
        return stopAnim;
    },

    destroy() {
        NeuroViz.tooltip.hide();
    },

    resize() {}
});
