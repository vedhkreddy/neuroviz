/* ============================================
   NeuroViz — PCA (Principal Component Analysis)
   Interactive dimensionality reduction with
   3D projection, scree plot, and reconstruction
   ============================================ */

NeuroViz.register({
    id: 'pca',
    name: 'PCA (Principal Component Analysis)',
    category: 'classical-ml',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        let viewMode = '2d';       // '2d' | '3d'
        let numComponents = 2;
        let datasetName = 'blobs';
        let showProjections = true;
        let showCovariance = false;
        let showReconstruction = false;
        let reconstructionComponents = 2;

        // Data
        let points3D = [];         // {x, y, z, label}
        let points2D = [];         // {x, y, label}
        let projectedPoints = [];  // after PCA
        let reconstructedPoints = [];

        // PCA results
        let eigenvalues = [];
        let eigenvectors = [];     // each is [vx, vy] or [vx, vy, vz]
        let covMatrix = [];
        let meanX = 0, meanY = 0, meanZ = 0;
        let varianceExplained = [];
        let cumulativeVariance = [];

        // Animation
        let projectionAnim = 0;    // 0 to 1 for 3D flatten animation
        let projecting = false;
        let rotationAngle = 0;     // for 3D auto-rotation

        // Drag
        let dragPoint = null;
        let isDragging = false;

        // Variance threshold slider value
        let varianceThreshold = 0.9;

        // ---- 3D Projection Helpers ----
        const CAM_DIST = 4;
        let camPitch = 0.4;
        let camYaw = 0.6;

        function project3DTo2D(x, y, z) {
            const cosY = Math.cos(camYaw + rotationAngle * 0.3);
            const sinY = Math.sin(camYaw + rotationAngle * 0.3);
            const cosP = Math.cos(camPitch);
            const sinP = Math.sin(camPitch);

            // Rotate around Y axis then X axis
            const rx = x * cosY - z * sinY;
            const ry = y * cosP - (x * sinY + z * cosY) * sinP;
            const rz = y * sinP + (x * sinY + z * cosY) * cosP;

            // Perspective
            const scale = CAM_DIST / (CAM_DIST + rz + 2);
            return {
                sx: W * 0.4 + rx * scale * 200,
                sy: H * 0.5 - ry * scale * 200,
                depth: rz,
                scale
            };
        }

        // ---- Data Generation ----
        function generateDataset() {
            if (viewMode === '3d') {
                generate3DData();
            } else {
                generate2DData();
            }
            computePCA();
        }

        function generate3DData() {
            points3D = [];
            const n = 100;

            // Create a 3D ellipsoidal cloud with clear principal directions
            const mainDir = [0.7, 0.5, 0.5];  // Primary direction
            const secDir = [-0.5, 0.7, 0.5];  // Secondary
            const thirdDir = [0.5, 0.5, -0.7]; // Third

            for (let i = 0; i < n; i++) {
                const t1 = math.gaussianRandom() * 0.8;  // Large spread
                const t2 = math.gaussianRandom() * 0.4;  // Medium spread
                const t3 = math.gaussianRandom() * 0.15; // Small spread

                const x = t1 * mainDir[0] + t2 * secDir[0] + t3 * thirdDir[0];
                const y = t1 * mainDir[1] + t2 * secDir[1] + t3 * thirdDir[1];
                const z = t1 * mainDir[2] + t2 * secDir[2] + t3 * thirdDir[2];

                points3D.push({
                    x, y, z,
                    label: t1 > 0 ? 1 : 0
                });
            }
        }

        function generate2DData() {
            points2D = [];
            const n = 100;
            switch (datasetName) {
                case 'blobs': {
                    const raw = data.blobs(n, 0.1);
                    points2D = raw.map(p => ({ x: p.x, y: p.y, label: p.label }));
                    break;
                }
                case 'correlated': {
                    for (let i = 0; i < n; i++) {
                        const t = math.gaussianRandom() * 0.7;
                        const noise = math.gaussianRandom() * 0.15;
                        points2D.push({
                            x: t * 0.8 + noise * 0.3,
                            y: t * 0.6 + noise * 0.5,
                            label: t > 0 ? 1 : 0
                        });
                    }
                    break;
                }
                case 'uncorrelated': {
                    for (let i = 0; i < n; i++) {
                        points2D.push({
                            x: math.gaussianRandom() * 0.5,
                            y: math.gaussianRandom() * 0.5,
                            label: Math.random() > 0.5 ? 1 : 0
                        });
                    }
                    break;
                }
                case 'anisotropic': {
                    for (let i = 0; i < n; i++) {
                        const angle = 0.7;
                        const t1 = math.gaussianRandom() * 0.8;
                        const t2 = math.gaussianRandom() * 0.1;
                        const x = t1 * Math.cos(angle) - t2 * Math.sin(angle);
                        const y = t1 * Math.sin(angle) + t2 * Math.cos(angle);
                        points2D.push({ x, y, label: t1 > 0 ? 1 : 0 });
                    }
                    break;
                }
                default: {
                    const raw = data.blobs(n, 0.1);
                    points2D = raw.map(p => ({ x: p.x, y: p.y, label: p.label }));
                }
            }
        }

        // ---- PCA Computation ----
        function computePCA() {
            const pts = viewMode === '3d' ? points3D : points2D;
            if (pts.length < 3) return;

            const dim = viewMode === '3d' ? 3 : 2;

            // Compute mean
            meanX = pts.reduce((s, p) => s + p.x, 0) / pts.length;
            meanY = pts.reduce((s, p) => s + p.y, 0) / pts.length;
            meanZ = viewMode === '3d' ? pts.reduce((s, p) => s + p.z, 0) / pts.length : 0;

            // Center data
            const centered = pts.map(p => {
                const arr = [p.x - meanX, p.y - meanY];
                if (dim === 3) arr.push(p.z - meanZ);
                return arr;
            });

            // Compute covariance matrix
            covMatrix = [];
            for (let i = 0; i < dim; i++) {
                covMatrix[i] = [];
                for (let j = 0; j < dim; j++) {
                    let sum = 0;
                    for (const c of centered) {
                        sum += c[i] * c[j];
                    }
                    covMatrix[i][j] = sum / (pts.length - 1);
                }
            }

            // Eigendecomposition via power iteration (for 2D/3D)
            if (dim === 2) {
                eigenDecomp2D();
            } else {
                eigenDecomp3D();
            }

            // Compute variance explained
            const totalVar = eigenvalues.reduce((s, v) => s + v, 0);
            varianceExplained = eigenvalues.map(v => v / totalVar);
            cumulativeVariance = [];
            let cumSum = 0;
            for (const v of varianceExplained) {
                cumSum += v;
                cumulativeVariance.push(cumSum);
            }

            // Project points
            projectPoints();
        }

        function eigenDecomp2D() {
            // Analytical eigenvalues for 2x2 symmetric matrix
            const a = covMatrix[0][0], b = covMatrix[0][1];
            const c = covMatrix[1][0], d = covMatrix[1][1];

            const trace = a + d;
            const det = a * d - b * c;
            const disc = Math.sqrt(Math.max(0, trace * trace / 4 - det));

            const l1 = trace / 2 + disc;
            const l2 = trace / 2 - disc;

            eigenvalues = [Math.max(l1, l2), Math.min(l1, l2)];

            // Eigenvectors
            if (Math.abs(b) > 1e-10) {
                const v1 = [l1 - d, b];  // for larger eigenvalue
                const v2 = [l2 - d, b];
                // Normalize
                const n1 = Math.sqrt(v1[0] ** 2 + v1[1] ** 2);
                const n2 = Math.sqrt(v2[0] ** 2 + v2[1] ** 2);
                eigenvectors = [
                    [v1[0] / n1, v1[1] / n1],
                    [v2[0] / n2, v2[1] / n2]
                ];
            } else {
                eigenvectors = (a >= d) ? [[1, 0], [0, 1]] : [[0, 1], [1, 0]];
                if (eigenvalues[0] < eigenvalues[1]) {
                    [eigenvalues[0], eigenvalues[1]] = [eigenvalues[1], eigenvalues[0]];
                    [eigenvectors[0], eigenvectors[1]] = [eigenvectors[1], eigenvectors[0]];
                }
            }
        }

        function eigenDecomp3D() {
            // Power iteration for 3D
            eigenvectors = [];
            eigenvalues = [];
            let mat = covMatrix.map(r => [...r]);

            for (let comp = 0; comp < 3; comp++) {
                let vec = [Math.random(), Math.random(), Math.random()];
                let norm = Math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2);
                vec = vec.map(v => v / norm);

                for (let iter = 0; iter < 100; iter++) {
                    let newVec = [0, 0, 0];
                    for (let i = 0; i < 3; i++) {
                        for (let j = 0; j < 3; j++) {
                            newVec[i] += mat[i][j] * vec[j];
                        }
                    }
                    norm = Math.sqrt(newVec[0] ** 2 + newVec[1] ** 2 + newVec[2] ** 2);
                    if (norm < 1e-12) break;
                    vec = newVec.map(v => v / norm);
                }

                // Eigenvalue = v^T * M * v
                let mv = [0, 0, 0];
                for (let i = 0; i < 3; i++) {
                    for (let j = 0; j < 3; j++) {
                        mv[i] += mat[i][j] * vec[j];
                    }
                }
                const lambda = vec[0] * mv[0] + vec[1] * mv[1] + vec[2] * mv[2];

                eigenvalues.push(Math.max(0, lambda));
                eigenvectors.push([...vec]);

                // Deflate matrix
                for (let i = 0; i < 3; i++) {
                    for (let j = 0; j < 3; j++) {
                        mat[i][j] -= lambda * vec[i] * vec[j];
                    }
                }
            }
        }

        function projectPoints() {
            const pts = viewMode === '3d' ? points3D : points2D;
            projectedPoints = [];
            reconstructedPoints = [];

            for (const p of pts) {
                const centered = [p.x - meanX, p.y - meanY];
                if (viewMode === '3d') centered.push(p.z - meanZ);

                // Project onto principal components
                const projected = [];
                for (let c = 0; c < eigenvectors.length; c++) {
                    let dot = 0;
                    for (let d = 0; d < centered.length; d++) {
                        dot += centered[d] * eigenvectors[c][d];
                    }
                    projected.push(dot);
                }
                projectedPoints.push({ coords: projected, label: p.label });

                // Reconstruction with limited components
                const rc = Math.min(reconstructionComponents, eigenvectors.length);
                let rx = meanX, ry = meanY, rz = meanZ;
                for (let c = 0; c < rc; c++) {
                    rx += projected[c] * eigenvectors[c][0];
                    ry += projected[c] * eigenvectors[c][1];
                    if (viewMode === '3d' && eigenvectors[c].length > 2) {
                        rz += projected[c] * eigenvectors[c][2];
                    }
                }
                reconstructedPoints.push({ x: rx, y: ry, z: rz || 0, label: p.label });
            }
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            tf = createTransform(W, H, { xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 50 });
        }

        // ---- Drawing: 2D Mode ----
        function draw2DView(timestamp) {
            const pts = points2D;
            if (pts.length === 0) return;

            // Draw PC axes as arrows
            if (eigenvectors.length >= 1) {
                const arrowScale = Math.sqrt(eigenvalues[0]) * 2.5;
                const cx = tf.toScreenX(meanX);
                const cy = tf.toScreenY(meanY);

                // PC1 arrow (cyan)
                const pc1End = {
                    x: tf.toScreenX(meanX + eigenvectors[0][0] * arrowScale),
                    y: tf.toScreenY(meanY + eigenvectors[0][1] * arrowScale)
                };
                draw.glowLine(ctx, cx, cy, pc1End.x, pc1End.y, colors.cyan, 3, 12);
                draw.arrow(ctx, cx, cy, pc1End.x, pc1End.y, { color: colors.cyan, width: 3, headSize: 10 });
                draw.text(ctx, 'PC1', pc1End.x + 10, pc1End.y - 10, {
                    color: colors.cyan, size: 12, mono: true, weight: '700'
                });

                // Opposite direction
                const pc1EndNeg = {
                    x: tf.toScreenX(meanX - eigenvectors[0][0] * arrowScale),
                    y: tf.toScreenY(meanY - eigenvectors[0][1] * arrowScale)
                };
                draw.glowLine(ctx, cx, cy, pc1EndNeg.x, pc1EndNeg.y, colors.cyan + '40', 1.5, 6);

                // PC2 arrow (magenta)
                if (eigenvectors.length >= 2) {
                    const arrowScale2 = Math.sqrt(eigenvalues[1]) * 2.5;
                    const pc2End = {
                        x: tf.toScreenX(meanX + eigenvectors[1][0] * arrowScale2),
                        y: tf.toScreenY(meanY + eigenvectors[1][1] * arrowScale2)
                    };
                    draw.glowLine(ctx, cx, cy, pc2End.x, pc2End.y, colors.magenta, 2.5, 10);
                    draw.arrow(ctx, cx, cy, pc2End.x, pc2End.y, { color: colors.magenta, width: 2.5, headSize: 8 });
                    draw.text(ctx, 'PC2', pc2End.x + 10, pc2End.y - 10, {
                        color: colors.magenta, size: 12, mono: true, weight: '700'
                    });

                    const pc2EndNeg = {
                        x: tf.toScreenX(meanX - eigenvectors[1][0] * arrowScale2),
                        y: tf.toScreenY(meanY - eigenvectors[1][1] * arrowScale2)
                    };
                    draw.glowLine(ctx, cx, cy, pc2EndNeg.x, pc2EndNeg.y, colors.magenta + '40', 1, 4);
                }
            }

            // Show projection shadows onto PC1
            if (showProjections && eigenvectors.length >= 1) {
                for (let i = 0; i < pts.length; i++) {
                    const p = pts[i];
                    const sx = tf.toScreenX(p.x);
                    const sy = tf.toScreenY(p.y);

                    // Project onto PC1
                    const cx_d = p.x - meanX;
                    const cy_d = p.y - meanY;
                    const dot = cx_d * eigenvectors[0][0] + cy_d * eigenvectors[0][1];
                    const projX = meanX + dot * eigenvectors[0][0];
                    const projY = meanY + dot * eigenvectors[0][1];
                    const psx = tf.toScreenX(projX);
                    const psy = tf.toScreenY(projY);

                    // Dashed line from point to projection
                    ctx.beginPath();
                    ctx.setLineDash([3, 3]);
                    ctx.moveTo(sx, sy);
                    ctx.lineTo(psx, psy);
                    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
                    ctx.lineWidth = 0.5;
                    ctx.stroke();
                    ctx.setLineDash([]);

                    // Shadow point on PC1
                    ctx.beginPath();
                    ctx.arc(psx, psy, 2.5, 0, Math.PI * 2);
                    ctx.fillStyle = colors.cyan + '60';
                    ctx.fill();
                }
            }

            // Show reconstruction if enabled
            if (showReconstruction) {
                for (let i = 0; i < pts.length && i < reconstructedPoints.length; i++) {
                    const orig = pts[i];
                    const recon = reconstructedPoints[i];
                    const osx = tf.toScreenX(orig.x);
                    const osy = tf.toScreenY(orig.y);
                    const rsx = tf.toScreenX(recon.x);
                    const rsy = tf.toScreenY(recon.y);

                    // Line from original to reconstructed
                    ctx.beginPath();
                    ctx.moveTo(osx, osy);
                    ctx.lineTo(rsx, rsy);
                    ctx.strokeStyle = colors.orange + '40';
                    ctx.lineWidth = 1;
                    ctx.stroke();

                    // Reconstructed point
                    ctx.beginPath();
                    ctx.arc(rsx, rsy, 3, 0, Math.PI * 2);
                    ctx.fillStyle = colors.orange + '80';
                    ctx.fill();
                }
            }

            // Data points
            for (const p of pts) {
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                draw.dataPoint(ctx, sx, sy, p.label, { radius: 4, glow: false });
            }

            // Mean point
            const msx = tf.toScreenX(meanX);
            const msy = tf.toScreenY(meanY);
            ctx.beginPath();
            ctx.arc(msx, msy, 5, 0, Math.PI * 2);
            ctx.fillStyle = colors.yellow;
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
            draw.text(ctx, 'mean', msx + 10, msy - 8, {
                color: colors.yellow, size: 9, mono: true
            });
        }

        // ---- Drawing: 3D Mode ----
        function draw3DView(timestamp) {
            if (points3D.length === 0) return;

            rotationAngle += 0.003;

            // Draw 3D axes
            const origin = project3DTo2D(0, 0, 0);
            const axisLen = 1.2;
            const xEnd = project3DTo2D(axisLen, 0, 0);
            const yEnd = project3DTo2D(0, axisLen, 0);
            const zEnd = project3DTo2D(0, 0, axisLen);

            draw.line(ctx, origin.sx, origin.sy, xEnd.sx, xEnd.sy, { color: colors.magenta + '60', width: 1 });
            draw.line(ctx, origin.sx, origin.sy, yEnd.sx, yEnd.sy, { color: colors.green + '60', width: 1 });
            draw.line(ctx, origin.sx, origin.sy, zEnd.sx, zEnd.sy, { color: colors.cyan + '60', width: 1 });
            draw.text(ctx, 'X', xEnd.sx + 5, xEnd.sy, { color: colors.magenta + '80', size: 10, mono: true });
            draw.text(ctx, 'Y', yEnd.sx + 5, yEnd.sy, { color: colors.green + '80', size: 10, mono: true });
            draw.text(ctx, 'Z', zEnd.sx + 5, zEnd.sy, { color: colors.cyan + '80', size: 10, mono: true });

            // Draw principal component arrows in 3D
            if (eigenvectors.length >= 1 && eigenvectors[0].length >= 3) {
                const pcColors = [colors.cyan, colors.magenta, colors.yellow];
                for (let c = 0; c < Math.min(3, eigenvectors.length); c++) {
                    const scale = Math.sqrt(eigenvalues[c]) * 2;
                    const ev = eigenvectors[c];
                    const start = project3DTo2D(meanX, meanY, meanZ);
                    const end = project3DTo2D(
                        meanX + ev[0] * scale,
                        meanY + ev[1] * scale,
                        meanZ + ev[2] * scale
                    );
                    draw.glowLine(ctx, start.sx, start.sy, end.sx, end.sy, pcColors[c], 2.5, 10);
                    draw.arrow(ctx, start.sx, start.sy, end.sx, end.sy, {
                        color: pcColors[c], width: 2.5, headSize: 8
                    });
                    draw.text(ctx, `PC${c + 1}`, end.sx + 8, end.sy - 8, {
                        color: pcColors[c], size: 10, mono: true, weight: '700'
                    });
                }
            }

            // Sort points by depth for proper rendering
            const sortedPoints = points3D.map((p, i) => {
                const t = math.clamp(projectionAnim, 0, 1);
                let px = p.x, py = p.y, pz = p.z;

                // When projecting, flatten toward the PC1-PC2 plane
                if (projecting || t > 0) {
                    const recon = reconstructedPoints[i] || p;
                    px = math.lerp(p.x, recon.x, t);
                    py = math.lerp(p.y, recon.y, t);
                    pz = math.lerp(p.z, recon.z || 0, t);
                }

                const proj = project3DTo2D(px, py, pz);
                return { ...proj, label: p.label, idx: i };
            }).sort((a, b) => b.depth - a.depth);

            // Draw points
            for (const p of sortedPoints) {
                const r = Math.max(2, 4 * p.scale);
                const alpha = math.clamp(0.3 + p.scale * 0.5, 0.2, 0.9);

                if (p.label === 1) {
                    ctx.beginPath();
                    ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
                    ctx.fillStyle = `rgba(255,45,120,${alpha})`;
                    ctx.fill();
                } else {
                    ctx.beginPath();
                    ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
                    ctx.fillStyle = `rgba(0,229,255,${alpha})`;
                    ctx.fill();
                }
            }

            // Projection animation
            if (projecting && projectionAnim < 1) {
                projectionAnim += 0.008;
            }
            if (!projecting && projectionAnim > 0) {
                projectionAnim -= 0.008;
            }
            projectionAnim = math.clamp(projectionAnim, 0, 1);
        }

        // ---- Drawing: Scree Plot ----
        function drawScreePlot() {
            if (varianceExplained.length === 0) return;

            const chartW = 180, chartH = 130;
            const chartX = W - chartW - 15;
            const chartY = 15;
            const pad = 28;

            // Background
            draw.roundRect(ctx, chartX, chartY, chartW, chartH, 8, 'rgba(6,6,15,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'VARIANCE EXPLAINED', chartX + chartW / 2, chartY + 14, {
                color: 'rgba(255,255,255,0.5)', size: 8, mono: true, weight: '600'
            });

            const plotW = chartW - pad * 2;
            const plotH = chartH - pad * 2 - 5;
            const barW = plotW / varianceExplained.length * 0.6;

            // Bars
            for (let i = 0; i < varianceExplained.length; i++) {
                const x = chartX + pad + (i + 0.5) * (plotW / varianceExplained.length) - barW / 2;
                const barH = varianceExplained[i] * plotH;
                const y = chartY + pad + plotH - barH;

                const isKept = (i < reconstructionComponents);
                ctx.fillStyle = isKept ? colors.cyan + 'CC' : colors.cyan + '30';
                ctx.fillRect(x, y, barW, barH);

                // Percentage label
                draw.text(ctx, `${(varianceExplained[i] * 100).toFixed(0)}%`, x + barW / 2, y - 8, {
                    color: isKept ? colors.cyan : 'rgba(255,255,255,0.3)', size: 7, mono: true
                });

                // Component label
                draw.text(ctx, `PC${i + 1}`, x + barW / 2, chartY + chartH - 8, {
                    color: 'rgba(255,255,255,0.4)', size: 7, mono: true
                });
            }

            // Cumulative line
            ctx.beginPath();
            for (let i = 0; i < cumulativeVariance.length; i++) {
                const x = chartX + pad + (i + 0.5) * (plotW / cumulativeVariance.length);
                const y = chartY + pad + plotH - cumulativeVariance[i] * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = colors.orange;
            ctx.lineWidth = 1.5;
            ctx.stroke();

            // Cumulative dots
            for (let i = 0; i < cumulativeVariance.length; i++) {
                const x = chartX + pad + (i + 0.5) * (plotW / cumulativeVariance.length);
                const y = chartY + pad + plotH - cumulativeVariance[i] * plotH;
                ctx.beginPath();
                ctx.arc(x, y, 2.5, 0, Math.PI * 2);
                ctx.fillStyle = colors.orange;
                ctx.fill();
            }

            // Threshold line
            const threshY = chartY + pad + plotH - varianceThreshold * plotH;
            ctx.beginPath();
            ctx.setLineDash([4, 3]);
            ctx.moveTo(chartX + pad, threshY);
            ctx.lineTo(chartX + chartW - pad, threshY);
            ctx.strokeStyle = colors.yellow + '60';
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.setLineDash([]);
            draw.text(ctx, `${(varianceThreshold * 100).toFixed(0)}%`, chartX + chartW - pad + 5, threshY + 3, {
                color: colors.yellow + '80', size: 7, mono: true, align: 'left'
            });
        }

        // ---- Drawing: Covariance Heatmap ----
        function drawCovarianceMatrix() {
            if (!showCovariance || covMatrix.length === 0) return;

            const dim = covMatrix.length;
            const cellSize = 40;
            const heatW = dim * cellSize + 20;
            const heatH = dim * cellSize + 40;
            const heatX = 15;
            const heatY = H - heatH - 15;

            draw.roundRect(ctx, heatX, heatY, heatW, heatH, 8, 'rgba(6,6,15,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'COVARIANCE', heatX + heatW / 2, heatY + 14, {
                color: 'rgba(255,255,255,0.5)', size: 8, mono: true, weight: '600'
            });

            const maxVal = Math.max(...covMatrix.flat().map(Math.abs));
            const labels = dim === 3 ? ['X', 'Y', 'Z'] : ['X', 'Y'];

            for (let i = 0; i < dim; i++) {
                for (let j = 0; j < dim; j++) {
                    const val = covMatrix[i][j];
                    const t = val / (maxVal + 1e-10);
                    const x = heatX + 10 + j * cellSize;
                    const y = heatY + 25 + i * cellSize;

                    // Color: blue for negative, red for positive
                    let r, g, b;
                    if (t >= 0) {
                        r = Math.round(t * 255);
                        g = Math.round(t * 80);
                        b = 50;
                    } else {
                        r = 50;
                        g = Math.round(-t * 80);
                        b = Math.round(-t * 255);
                    }
                    ctx.fillStyle = `rgba(${r},${g},${b},0.7)`;
                    ctx.fillRect(x, y, cellSize - 2, cellSize - 2);

                    // Value text
                    draw.text(ctx, val.toFixed(3), x + cellSize / 2 - 1, y + cellSize / 2, {
                        color: '#fff', size: 8, mono: true
                    });
                }

                // Row/column labels
                draw.text(ctx, labels[i], heatX + 5, heatY + 25 + i * cellSize + cellSize / 2, {
                    color: 'rgba(255,255,255,0.5)', size: 9, mono: true
                });
            }

            // Eigenvalue display
            const evY = heatY + heatH + 5;
            for (let i = 0; i < eigenvalues.length; i++) {
                draw.text(ctx, `lambda_${i + 1} = ${eigenvalues[i].toFixed(4)}`, heatX + heatW / 2, evY + i * 14, {
                    color: [colors.cyan, colors.magenta, colors.yellow][i], size: 9, mono: true
                });
            }
        }

        // ---- Main Render ----
        function render(timestamp) {
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            if (viewMode === '3d') {
                draw3DView(timestamp);
            } else {
                draw.axes(ctx, tf.padding + tf.plotW / 2, tf.padding + tf.plotH / 2, tf.plotW, tf.plotH, {
                    xLabel: 'x₁', yLabel: 'x₂', range: [-1.5, 1.5]
                });
                draw2DView(timestamp);
            }

            drawScreePlot();
            drawCovarianceMatrix();

            // Mode label
            draw.text(ctx, viewMode === '3d' ? '3D VIEW' : '2D VIEW', 60, 20, {
                color: 'rgba(255,255,255,0.3)', size: 11, mono: true, weight: '600'
            });

            // Reconstruction error
            if (showReconstruction) {
                const pts = viewMode === '3d' ? points3D : points2D;
                let totalError = 0;
                for (let i = 0; i < pts.length && i < reconstructedPoints.length; i++) {
                    totalError += (pts[i].x - reconstructedPoints[i].x) ** 2 +
                                  (pts[i].y - reconstructedPoints[i].y) ** 2;
                    if (viewMode === '3d') {
                        totalError += (pts[i].z - reconstructedPoints[i].z) ** 2;
                    }
                }
                totalError /= pts.length;
                draw.text(ctx, `Reconstruction MSE: ${totalError.toFixed(5)}`, W / 2, H - 15, {
                    color: colors.orange, size: 10, mono: true
                });
            }
        }

        // ---- Controls ----
        const viewSection = ui.section('View');
        const viewSelect = ui.select('Dimension', {
            options: [
                { value: '2d', label: '2D' },
                { value: '3d', label: '3D' }
            ],
            value: viewMode,
            onChange: v => {
                viewMode = v;
                projectionAnim = 0;
                projecting = false;
                generateDataset();
            }
        });
        const compSlider = ui.slider('Components to Keep', {
            min: 1, max: 3, value: reconstructionComponents, step: 1,
            onChange: v => {
                reconstructionComponents = v;
                projectPoints();
            }
        });
        viewSection.append(viewSelect, compSlider);

        const dataSection = ui.section('Dataset');
        const dataSelect = ui.select('Dataset', {
            options: [
                { value: 'blobs', label: 'Blobs' },
                { value: 'correlated', label: 'Correlated' },
                { value: 'uncorrelated', label: 'Uncorrelated' },
                { value: 'anisotropic', label: 'Anisotropic' }
            ],
            value: datasetName,
            onChange: v => { datasetName = v; generateDataset(); }
        });
        dataSection.append(dataSelect);

        const displaySection = ui.section('Display');
        const projToggle = ui.toggle('Show Projections', {
            value: showProjections,
            onChange: v => { showProjections = v; }
        });
        const covToggle = ui.toggle('Show Covariance', {
            value: showCovariance,
            onChange: v => { showCovariance = v; }
        });
        const reconToggle = ui.toggle('Show Reconstruction', {
            value: showReconstruction,
            onChange: v => { showReconstruction = v; }
        });
        displaySection.append(projToggle, covToggle, reconToggle);

        const animSection = ui.section('Animation');
        const projectBtn = ui.button('Project to Lower Dim', {
            onClick: () => {
                projecting = !projecting;
                reconstructionComponents = Math.min(reconstructionComponents, eigenvectors.length - 1);
                projectPoints();
            },
            variant: 'default'
        });
        const resetBtn = ui.button('Regenerate Data', {
            onClick: () => {
                projectionAnim = 0;
                projecting = false;
                generateDataset();
            },
            variant: 'default'
        });
        const threshSlider = ui.slider('Variance Threshold', {
            min: 0.5, max: 1.0, value: varianceThreshold, step: 0.01,
            onChange: v => { varianceThreshold = v; }
        });
        animSection.append(projectBtn, resetBtn, threshSlider);

        controls.append(viewSection, dataSection, displaySection, animSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Principal Component Analysis (PCA)</strong> is a dimensionality reduction technique that finds the directions (principal components) of maximum variance in the data and projects data onto a lower-dimensional subspace.',
            [
                {
                    title: 'How It Works',
                    list: [
                        'Center the data by subtracting the mean',
                        'Compute the covariance matrix',
                        'Find eigenvalues and eigenvectors of the covariance matrix',
                        'Sort by eigenvalue (largest = most variance)',
                        'Project data onto top-k eigenvectors'
                    ]
                },
                {
                    title: 'Key Insights',
                    list: [
                        'PC1 is the direction of maximum variance',
                        'Each subsequent PC is orthogonal and captures remaining variance',
                        'Eigenvalues tell you how much variance each PC explains',
                        'PCA decorrelates the data — projected features are uncorrelated'
                    ]
                },
                {
                    title: 'Applications',
                    list: [
                        'Data visualization (project high-dim to 2D/3D)',
                        'Noise reduction (discard low-variance components)',
                        'Feature compression (reduce dimensionality before ML)',
                        'Face recognition (eigenfaces)',
                        'Genomics, finance, signal processing'
                    ]
                },
                {
                    title: 'Limitations',
                    content: 'PCA only captures <strong>linear</strong> relationships. For nonlinear structure, consider kernel PCA, t-SNE, or UMAP. PCA is also sensitive to feature scaling — always standardize your data first.'
                },
                {
                    title: 'Interaction',
                    list: [
                        'Switch between 2D and 3D views',
                        'Toggle projections to see point shadows on PC1',
                        'Use "Project to Lower Dim" to watch the 3D-to-2D animation',
                        'Adjust components to keep and see reconstruction quality',
                        'Try different datasets to see how PC directions change'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Covariance Matrix',
            '\\Sigma = \\frac{1}{N-1} \\sum_{i=1}^{N} (\\mathbf{x}_i - \\bar{\\mathbf{x}})(\\mathbf{x}_i - \\bar{\\mathbf{x}})^T',
            'Captures how features vary together. Diagonal = variances, off-diagonal = covariances.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Eigendecomposition',
            '\\Sigma \\mathbf{v}_k = \\lambda_k \\mathbf{v}_k',
            'Eigenvectors v_k are the principal components. Eigenvalues lambda_k are the variances along those directions.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Projection',
            '\\mathbf{z}_i = \\mathbf{W}^T (\\mathbf{x}_i - \\bar{\\mathbf{x}})',
            'W = [v_1, ..., v_k] is the matrix of top-k eigenvectors. Z = XW projects data to k dimensions.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Reconstruction',
            '\\hat{\\mathbf{x}}_i = \\mathbf{W} \\mathbf{z}_i + \\bar{\\mathbf{x}}',
            'Reconstruct the original data from the reduced representation. More components = better reconstruction.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Variance Explained',
            '\\text{VE}_k = \\frac{\\lambda_k}{\\sum_{j=1}^{d} \\lambda_j}',
            'The fraction of total variance captured by the k-th principal component.'
        ));

        // ---- Canvas Interaction ----
        canvas.addEventListener('mousedown', (e) => {
            if (viewMode !== '2d') return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            for (let i = 0; i < points2D.length; i++) {
                const sx = tf.toScreenX(points2D[i].x);
                const sy = tf.toScreenY(points2D[i].y);
                if (math.dist(mx, my, sx, sy) < 8) {
                    dragPoint = i;
                    isDragging = true;
                    return;
                }
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (isDragging && dragPoint !== null && viewMode === '2d') {
                const dx = tf.toDataX(mx);
                const dy = tf.toDataY(my);
                points2D[dragPoint].x = math.clamp(dx, -1.5, 1.5);
                points2D[dragPoint].y = math.clamp(dy, -1.5, 1.5);
                computePCA();
                canvas.style.cursor = 'grabbing';
                return;
            }

            // Hover
            if (viewMode === '2d') {
                for (const p of points2D) {
                    const sx = tf.toScreenX(p.x);
                    const sy = tf.toScreenY(p.y);
                    if (math.dist(mx, my, sx, sy) < 8) {
                        canvas.style.cursor = 'grab';
                        tooltip.show(e.clientX, e.clientY,
                            `Point (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`,
                            `\\text{Drag to update PCA in real-time}`
                        );
                        return;
                    }
                }
                canvas.style.cursor = 'default';
                tooltip.hide();
            }
        });

        canvas.addEventListener('mouseup', () => {
            dragPoint = null;
            isDragging = false;
        });

        canvas.addEventListener('click', (e) => {
            if (isDragging || viewMode !== '2d') return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);

            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                // Check not clicking on existing point
                for (const p of points2D) {
                    if (math.dist(mx, my, tf.toScreenX(p.x), tf.toScreenY(p.y)) < 8) return;
                }
                points2D.push({ x: dx, y: dy, label: Math.random() > 0.5 ? 1 : 0 });
                computePCA();
            }
        });

        // ---- Init ----
        generateDataset();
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
