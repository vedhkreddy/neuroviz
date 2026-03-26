/* ============================================
   NeuroViz — K-Means Clustering Visualization
   Interactive unsupervised clustering with
   animated steps, Voronoi cells, and elbow method
   ============================================ */

NeuroViz.register({
    id: 'kmeans',
    name: 'K-Means Clustering',
    category: 'classical-ml',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, tooltip, ease, createCanvas, createTransform, animate } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W, H, tf;
        let stopAnim = null;

        const K_MIN = 2, K_MAX = 8;
        let K = 3;
        let initMethod = 'kmeans++';
        let datasetName = 'blobs';
        let speed = 1;
        let running = false;
        let stepMode = false;
        let converged = false;
        let iteration = 0;
        let maxIterations = 100;

        let points = [];           // {x, y, cluster, prevCluster}
        let centroids = [];        // {x, y, tx, ty, color} — tx,ty are target positions for anim
        let centroidHistory = [];  // for drawing trails

        // Animation state
        let phase = 'idle';        // 'idle' | 'assigning' | 'updating' | 'done'
        let animProgress = 0;
        let animSpeed = 0.025;

        // Drag state
        let dragCentroid = null;
        let dragPoint = null;
        let dragOffsetX = 0, dragOffsetY = 0;

        // Elbow method data
        let elbowData = [];        // {k, inertia}

        // Cluster colors
        const clusterColors = [
            colors.cyan, colors.magenta, colors.yellow,
            colors.green, colors.purple, colors.orange,
            '#ff6b6b', '#4ecdc4'
        ];
        const clusterColorsRGB = [
            [0, 229, 255], [255, 45, 120], [255, 199, 44],
            [0, 230, 118], [179, 136, 255], [255, 145, 0],
            [255, 107, 107], [78, 205, 196]
        ];

        // ---- Data Generation ----
        function generateDataset() {
            switch (datasetName) {
                case 'blobs': points = data.blobs(150, 0.08).map(p => ({ x: p.x, y: p.y, cluster: -1, prevCluster: -1 })); break;
                case 'circles': points = data.circles(120, 0.05).map(p => ({ x: p.x, y: p.y, cluster: -1, prevCluster: -1 })); break;
                case 'moons': points = data.moons(120, 0.06).map(p => ({ x: p.x, y: p.y, cluster: -1, prevCluster: -1 })); break;
                case 'spiral': points = data.spiral(150, 0.05).map(p => ({ x: p.x, y: p.y, cluster: -1, prevCluster: -1 })); break;
                case 'custom': points = []; break;
                default: points = data.blobs(150, 0.08).map(p => ({ x: p.x, y: p.y, cluster: -1, prevCluster: -1 }));
            }
            resetAlgorithm();
        }

        // ---- K-Means Logic ----
        function initCentroids() {
            centroids = [];
            centroidHistory = [];
            converged = false;
            iteration = 0;

            if (points.length === 0) return;

            if (initMethod === 'random') {
                // Random: pick K random points
                const shuffled = [...points].sort(() => Math.random() - 0.5);
                for (let i = 0; i < K && i < shuffled.length; i++) {
                    centroids.push({
                        x: shuffled[i].x + (Math.random() - 0.5) * 0.01,
                        y: shuffled[i].y + (Math.random() - 0.5) * 0.01,
                        tx: shuffled[i].x, ty: shuffled[i].y,
                        color: clusterColors[i],
                        colorRGB: clusterColorsRGB[i],
                        spawnProgress: 0
                    });
                }
            } else if (initMethod === 'kmeans++') {
                // K-Means++: first random, then distance-weighted
                const first = points[Math.floor(Math.random() * points.length)];
                centroids.push({
                    x: first.x, y: first.y, tx: first.x, ty: first.y,
                    color: clusterColors[0], colorRGB: clusterColorsRGB[0], spawnProgress: 0
                });

                for (let c = 1; c < K; c++) {
                    let distances = points.map(p => {
                        let minD = Infinity;
                        for (const cent of centroids) {
                            const d = (p.x - cent.x) ** 2 + (p.y - cent.y) ** 2;
                            if (d < minD) minD = d;
                        }
                        return minD;
                    });
                    const totalDist = distances.reduce((a, b) => a + b, 0);
                    let r = Math.random() * totalDist;
                    let chosen = 0;
                    for (let i = 0; i < distances.length; i++) {
                        r -= distances[i];
                        if (r <= 0) { chosen = i; break; }
                    }
                    centroids.push({
                        x: points[chosen].x, y: points[chosen].y,
                        tx: points[chosen].x, ty: points[chosen].y,
                        color: clusterColors[c], colorRGB: clusterColorsRGB[c], spawnProgress: 0
                    });
                }
            } else {
                // Forgy: random positions in data range
                const xMin = Math.min(...points.map(p => p.x));
                const xMax = Math.max(...points.map(p => p.x));
                const yMin = Math.min(...points.map(p => p.y));
                const yMax = Math.max(...points.map(p => p.y));
                for (let i = 0; i < K; i++) {
                    const rx = xMin + Math.random() * (xMax - xMin);
                    const ry = yMin + Math.random() * (yMax - yMin);
                    centroids.push({
                        x: rx, y: ry, tx: rx, ty: ry,
                        color: clusterColors[i], colorRGB: clusterColorsRGB[i], spawnProgress: 0
                    });
                }
            }

            phase = 'idle';
            // Record initial positions
            centroidHistory.push(centroids.map(c => ({ x: c.x, y: c.y })));
            if (centroidHistory.length > 500) centroidHistory.splice(0, centroidHistory.length - 300);
        }

        function assignPoints() {
            let changed = false;
            for (const p of points) {
                p.prevCluster = p.cluster;
                let minDist = Infinity;
                let bestCluster = 0;
                for (let k = 0; k < centroids.length; k++) {
                    const d = (p.x - centroids[k].x) ** 2 + (p.y - centroids[k].y) ** 2;
                    if (d < minDist) { minDist = d; bestCluster = k; }
                }
                if (p.cluster !== bestCluster) changed = true;
                p.cluster = bestCluster;
            }
            return changed;
        }

        function computeNewCentroids() {
            for (let k = 0; k < centroids.length; k++) {
                const members = points.filter(p => p.cluster === k);
                if (members.length > 0) {
                    centroids[k].tx = members.reduce((s, p) => s + p.x, 0) / members.length;
                    centroids[k].ty = members.reduce((s, p) => s + p.y, 0) / members.length;
                }
            }
        }

        function computeInertia() {
            let inertia = 0;
            for (const p of points) {
                if (p.cluster >= 0 && p.cluster < centroids.length) {
                    const c = centroids[p.cluster];
                    inertia += (p.x - c.x) ** 2 + (p.y - c.y) ** 2;
                }
            }
            return inertia;
        }

        function computeElbowData() {
            elbowData = [];
            if (points.length < 2) return;
            for (let k = 1; k <= K_MAX; k++) {
                // Quick K-means run for each k
                let tempCentroids = [];
                const shuffled = [...points].sort(() => Math.random() - 0.5);
                for (let i = 0; i < k && i < shuffled.length; i++) {
                    tempCentroids.push({ x: shuffled[i].x, y: shuffled[i].y });
                }
                let assignments = new Array(points.length).fill(0);
                for (let iter = 0; iter < 30; iter++) {
                    // Assign
                    for (let i = 0; i < points.length; i++) {
                        let minD = Infinity, best = 0;
                        for (let c = 0; c < tempCentroids.length; c++) {
                            const d = (points[i].x - tempCentroids[c].x) ** 2 + (points[i].y - tempCentroids[c].y) ** 2;
                            if (d < minD) { minD = d; best = c; }
                        }
                        assignments[i] = best;
                    }
                    // Update
                    for (let c = 0; c < tempCentroids.length; c++) {
                        const members = points.filter((_, i) => assignments[i] === c);
                        if (members.length > 0) {
                            tempCentroids[c].x = members.reduce((s, p) => s + p.x, 0) / members.length;
                            tempCentroids[c].y = members.reduce((s, p) => s + p.y, 0) / members.length;
                        }
                    }
                }
                // Compute inertia
                let inertia = 0;
                for (let i = 0; i < points.length; i++) {
                    const c = tempCentroids[assignments[i]];
                    inertia += (points[i].x - c.x) ** 2 + (points[i].y - c.y) ** 2;
                }
                elbowData.push({ k, inertia });
            }
        }

        function algorithmStep() {
            if (converged || centroids.length === 0) return;

            if (phase === 'idle' || phase === 'updating') {
                // Assignment step
                phase = 'assigning';
                animProgress = 0;
                const changed = assignPoints();
                if (!changed && iteration > 0) {
                    converged = true;
                    phase = 'done';
                    computeElbowData();
                    return;
                }
            } else if (phase === 'assigning') {
                // Update step
                phase = 'updating';
                animProgress = 0;
                computeNewCentroids();
                iteration++;
                centroidHistory.push(centroids.map(c => ({ x: c.tx, y: c.ty })));
                if (centroidHistory.length > 500) centroidHistory.splice(0, centroidHistory.length - 300);

                if (iteration >= maxIterations) {
                    converged = true;
                    phase = 'done';
                    computeElbowData();
                }
            }
        }

        function resetAlgorithm() {
            running = false;
            converged = false;
            phase = 'idle';
            animProgress = 0;
            iteration = 0;
            centroids = [];
            centroidHistory = [];
            elbowData = [];
            for (const p of points) { p.cluster = -1; p.prevCluster = -1; }
            if (playback) playback._setPlaying(false);
        }

        // ---- Resize ----
        function doResize() {
            const dims = canvasObj.resize();
            W = dims.width;
            H = dims.height;
            tf = createTransform(W, H, { xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 50 });
        }

        // ---- Drawing ----
        function drawVoronoiCells() {
            if (centroids.length === 0 || phase === 'idle') return;

            const res = 80;
            const cellW = tf.plotW / res;
            const cellH = tf.plotH / res;

            for (let i = 0; i < res; i++) {
                for (let j = 0; j < res; j++) {
                    const sx = tf.padding + i * cellW;
                    const sy = tf.padding + j * cellH;
                    const dx = tf.toDataX(sx + cellW / 2);
                    const dy = tf.toDataY(sy + cellH / 2);

                    let minDist = Infinity, bestK = 0;
                    for (let k = 0; k < centroids.length; k++) {
                        const d = (dx - centroids[k].x) ** 2 + (dy - centroids[k].y) ** 2;
                        if (d < minDist) { minDist = d; bestK = k; }
                    }

                    const rgb = clusterColorsRGB[bestK];
                    const alpha = phase === 'assigning' ? 0.06 * math.clamp(animProgress, 0, 1) : 0.06;
                    ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
                    ctx.fillRect(sx, sy, cellW + 1, cellH + 1);
                }
            }

            // Draw Voronoi boundaries
            if (centroids.length >= 2) {
                ctx.save();
                ctx.strokeStyle = 'rgba(255,255,255,0.08)';
                ctx.lineWidth = 1;
                const bRes = 200;
                for (let i = 0; i < bRes; i++) {
                    for (let j = 0; j < bRes; j++) {
                        const sx = tf.padding + (i / bRes) * tf.plotW;
                        const sy = tf.padding + (j / bRes) * tf.plotH;
                        const dx = tf.toDataX(sx);
                        const dy = tf.toDataY(sy);

                        let dists = [];
                        for (let k = 0; k < centroids.length; k++) {
                            dists.push((dx - centroids[k].x) ** 2 + (dy - centroids[k].y) ** 2);
                        }
                        dists.sort((a, b) => a - b);
                        if (dists.length >= 2 && Math.abs(dists[0] - dists[1]) < 0.003) {
                            ctx.fillStyle = 'rgba(255,255,255,0.25)';
                            ctx.fillRect(sx, sy, 2, 2);
                        }
                    }
                }
                ctx.restore();
            }
        }

        function drawAssignmentLines() {
            if (phase !== 'assigning' || centroids.length === 0) return;
            const alpha = math.clamp(animProgress * 2, 0, 0.4);

            for (const p of points) {
                if (p.cluster < 0 || p.cluster >= centroids.length) continue;
                const c = centroids[p.cluster];
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                const cx = tf.toScreenX(c.x);
                const cy = tf.toScreenY(c.y);

                const progress = math.clamp(animProgress * 1.5, 0, 1);
                const lineX = sx + (cx - sx) * progress;
                const lineY = sy + (cy - sy) * progress;

                ctx.beginPath();
                ctx.moveTo(sx, sy);
                ctx.lineTo(lineX, lineY);
                ctx.strokeStyle = `rgba(255,255,255,${alpha})`;
                ctx.lineWidth = 0.5;
                ctx.stroke();
            }
        }

        function drawDataPoints() {
            for (const p of points) {
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);

                let pointColor = 'rgba(255,255,255,0.5)';
                let radius = 4;
                let glow = false;

                if (p.cluster >= 0 && p.cluster < centroids.length && phase !== 'idle') {
                    const rgb = clusterColorsRGB[p.cluster];
                    let alpha = 0.85;
                    if (phase === 'assigning') {
                        alpha = math.lerp(0.3, 0.85, math.clamp(animProgress, 0, 1));
                        // Smooth color transition from previous cluster
                        if (p.prevCluster >= 0 && p.prevCluster !== p.cluster) {
                            const prevRGB = clusterColorsRGB[p.prevCluster];
                            const t = math.clamp(animProgress, 0, 1);
                            const r = Math.round(math.lerp(prevRGB[0], rgb[0], t));
                            const g = Math.round(math.lerp(prevRGB[1], rgb[1], t));
                            const b = Math.round(math.lerp(prevRGB[2], rgb[2], t));
                            pointColor = `rgba(${r},${g},${b},${alpha})`;
                        } else {
                            pointColor = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
                        }
                    } else {
                        pointColor = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha})`;
                    }
                }

                ctx.beginPath();
                ctx.arc(sx, sy, radius, 0, Math.PI * 2);
                ctx.fillStyle = pointColor;
                ctx.fill();

                // Subtle outline
                ctx.strokeStyle = 'rgba(255,255,255,0.15)';
                ctx.lineWidth = 0.5;
                ctx.stroke();
            }
        }

        function drawCentroids(timestamp) {
            for (let k = 0; k < centroids.length; k++) {
                const c = centroids[k];

                // Animate spawn
                if (c.spawnProgress < 1) {
                    c.spawnProgress = Math.min(1, c.spawnProgress + 0.04);
                }

                // Smooth movement toward target
                if (phase === 'updating') {
                    const t = ease.easeInOutCubic(math.clamp(animProgress, 0, 1));
                    const prevPos = centroidHistory.length >= 2 ? centroidHistory[centroidHistory.length - 2][k] : { x: c.x, y: c.y };
                    c.x = math.lerp(prevPos.x, c.tx, t);
                    c.y = math.lerp(prevPos.y, c.ty, t);
                } else if (phase !== 'idle' || dragCentroid === k) {
                    // Snap to target when not animating update
                    if (dragCentroid !== k) {
                        c.x = c.tx;
                        c.y = c.ty;
                    }
                }

                const sx = tf.toScreenX(c.x);
                const sy = tf.toScreenY(c.y);
                const scale = ease.easeOutBack(c.spawnProgress);
                const r = 10 * scale;

                // Glow
                const glowSize = 25 + Math.sin(timestamp * 0.003 + k * 1.5) * 5;
                const grad = ctx.createRadialGradient(sx, sy, 0, sx, sy, glowSize * scale);
                grad.addColorStop(0, c.color + '60');
                grad.addColorStop(1, c.color + '00');
                ctx.beginPath();
                ctx.arc(sx, sy, glowSize * scale, 0, Math.PI * 2);
                ctx.fillStyle = grad;
                ctx.fill();

                // Centroid diamond shape
                ctx.save();
                ctx.translate(sx, sy);
                ctx.rotate(Math.PI / 4);
                ctx.beginPath();
                ctx.rect(-r / 1.4, -r / 1.4, r * 1.4, r * 1.4);
                ctx.fillStyle = c.color;
                ctx.fill();
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 2;
                ctx.stroke();
                ctx.restore();

                // Label
                draw.text(ctx, `C${k + 1}`, sx, sy - r - 10, {
                    color: c.color, size: 10, mono: true, weight: '700'
                });
            }

            // Draw centroid trails
            if (centroidHistory.length > 1) {
                for (let k = 0; k < centroids.length; k++) {
                    ctx.beginPath();
                    for (let h = 0; h < centroidHistory.length; h++) {
                        const pos = centroidHistory[h][k];
                        if (!pos) continue;
                        const sx = tf.toScreenX(pos.x);
                        const sy = tf.toScreenY(pos.y);
                        if (h === 0) ctx.moveTo(sx, sy);
                        else ctx.lineTo(sx, sy);
                    }
                    // Connect to current
                    ctx.lineTo(tf.toScreenX(centroids[k].x), tf.toScreenY(centroids[k].y));
                    ctx.strokeStyle = centroids[k].color + '40';
                    ctx.lineWidth = 1.5;
                    ctx.setLineDash([4, 4]);
                    ctx.stroke();
                    ctx.setLineDash([]);
                }
            }
        }

        function drawElbowChart() {
            if (elbowData.length < 2) return;

            const chartW = 170, chartH = 110;
            const chartX = W - chartW - 15, chartY = H - chartH - 15;
            const pad = 25;

            // Background
            ctx.save();
            draw.roundRect(ctx, chartX, chartY, chartW, chartH, 8, 'rgba(6,6,15,0.9)', 'rgba(255,255,255,0.08)');

            draw.text(ctx, 'ELBOW METHOD', chartX + chartW / 2, chartY + 12, {
                color: 'rgba(255,255,255,0.5)', size: 8, mono: true, weight: '600'
            });

            const maxInertia = Math.max(...elbowData.map(d => d.inertia));
            const plotW = chartW - pad * 2;
            const plotH = chartH - pad * 2;

            // Draw bars and line
            ctx.beginPath();
            for (let i = 0; i < elbowData.length; i++) {
                const x = chartX + pad + (i / (elbowData.length - 1)) * plotW;
                const y = chartY + pad + plotH - (elbowData[i].inertia / maxInertia) * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);

                // Dot
                ctx.save();
                const isElbow = (i + 1 === K);
                ctx.beginPath();
                ctx.arc(x, y, isElbow ? 4 : 2.5, 0, Math.PI * 2);
                ctx.fillStyle = isElbow ? colors.yellow : colors.cyan;
                ctx.fill();
                if (isElbow) {
                    ctx.strokeStyle = colors.yellow;
                    ctx.lineWidth = 1;
                    ctx.stroke();
                    draw.text(ctx, `K=${K}`, x, y - 10, { color: colors.yellow, size: 8, mono: true });
                }
                ctx.restore();

                // K label
                draw.text(ctx, `${i + 1}`, x, chartY + chartH - 6, {
                    color: 'rgba(255,255,255,0.4)', size: 7, mono: true
                });
            }
            ctx.strokeStyle = colors.cyan + '80';
            ctx.lineWidth = 1.5;
            ctx.stroke();

            ctx.restore();
        }

        function drawConvergenceIndicator() {
            if (converged) {
                const pulse = 0.6 + Math.sin(Date.now() * 0.005) * 0.4;
                draw.text(ctx, 'CONVERGED', W / 2, 25, {
                    color: `rgba(0,230,118,${pulse})`, size: 14, mono: true, weight: '700'
                });
            }

            // Iteration counter
            if (iteration > 0) {
                draw.text(ctx, `Iteration: ${iteration}`, 80, 20, {
                    color: 'rgba(255,255,255,0.5)', size: 11, mono: true
                });
                const inertia = computeInertia();
                draw.text(ctx, `Inertia: ${inertia.toFixed(3)}`, 80, 36, {
                    color: colors.orange, size: 10, mono: true
                });
            }
        }

        function drawPhaseIndicator() {
            if (phase === 'assigning') {
                draw.text(ctx, 'ASSIGNING POINTS', W / 2, H - 15, {
                    color: colors.cyan + 'AA', size: 10, mono: true
                });
            } else if (phase === 'updating') {
                draw.text(ctx, 'UPDATING CENTROIDS', W / 2, H - 15, {
                    color: colors.magenta + 'AA', size: 10, mono: true
                });
            }
        }

        // ---- Main Render ----
        function render(timestamp) {
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);
            draw.axes(ctx, tf.padding + tf.plotW / 2, tf.padding + tf.plotH / 2, tf.plotW, tf.plotH, {
                xLabel: 'x₁', yLabel: 'x₂', range: [-1.5, 1.5]
            });

            // Voronoi cells
            drawVoronoiCells();

            // Assignment lines
            drawAssignmentLines();

            // Data points
            drawDataPoints();

            // Centroids
            drawCentroids(timestamp);

            // Elbow chart
            drawElbowChart();

            // Status
            drawConvergenceIndicator();
            drawPhaseIndicator();

            // Advance animation
            if (phase === 'assigning' || phase === 'updating') {
                animProgress += animSpeed * speed;
                if (animProgress >= 1) {
                    // Finalize current phase
                    if (phase === 'updating') {
                        for (const c of centroids) { c.x = c.tx; c.y = c.ty; }
                    }
                    animProgress = 0;

                    if (running && !converged) {
                        algorithmStep();
                    } else {
                        if (phase === 'assigning') phase = 'assigning'; // stay until next step
                        if (phase === 'updating') phase = 'updating';
                        if (converged) phase = 'done';
                    }
                }
            }

            // Auto-step when running
            if (running && !converged && phase !== 'assigning' && phase !== 'updating') {
                algorithmStep();
            }
        }

        // ---- Controls ----
        const paramSection = ui.section('Parameters');
        const kSlider = ui.slider('K (clusters)', {
            min: K_MIN, max: K_MAX, value: K, step: 1,
            onChange: v => { K = v; resetAlgorithm(); }
        });
        const speedSlider = ui.slider('Speed', {
            min: 0.5, max: 4, value: speed, step: 0.1,
            onChange: v => { speed = v; }
        });
        paramSection.append(kSlider, speedSlider);

        const initSection = ui.section('Initialization');
        const initSelect = ui.select('Method', {
            options: [
                { value: 'kmeans++', label: 'K-Means++' },
                { value: 'random', label: 'Random' },
                { value: 'forgy', label: 'Forgy' }
            ],
            value: initMethod,
            onChange: v => { initMethod = v; }
        });
        initSection.append(initSelect);

        const dataSection = ui.section('Dataset');
        const dataSelect = ui.select('Dataset', {
            options: [
                { value: 'blobs', label: 'Blobs' },
                { value: 'circles', label: 'Circles' },
                { value: 'moons', label: 'Moons' },
                { value: 'spiral', label: 'Spiral' },
                { value: 'custom', label: 'Custom (click)' }
            ],
            value: datasetName,
            onChange: v => { datasetName = v; generateDataset(); }
        });
        dataSection.append(dataSelect);

        const trainSection = ui.section('Algorithm');
        const playback = ui.playback({
            onPlay: () => {
                if (centroids.length === 0) initCentroids();
                running = true;
            },
            onPause: () => { running = false; },
            onStep: () => {
                if (centroids.length === 0) initCentroids();
                running = false;
                algorithmStep();
            },
            onReset: () => { resetAlgorithm(); }
        });

        const initBtn = ui.button('Initialize Centroids', {
            onClick: () => { resetAlgorithm(); initCentroids(); },
            variant: 'default'
        });
        const elbowBtn = ui.button('Compute Elbow', {
            onClick: () => { computeElbowData(); },
            variant: 'default'
        });
        trainSection.append(playback, ui.buttonGroup([initBtn, elbowBtn]));

        controls.append(paramSection, initSection, dataSection, trainSection);

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>K-Means Clustering</strong> is an unsupervised learning algorithm that partitions data into K clusters by iteratively assigning points to the nearest centroid and updating centroid positions.',
            [
                {
                    title: 'Algorithm Steps',
                    list: [
                        '1. Initialize K centroids (random, K-Means++, or Forgy)',
                        '2. Assignment: assign each point to nearest centroid',
                        '3. Update: move each centroid to the mean of its cluster',
                        '4. Repeat steps 2-3 until convergence'
                    ]
                },
                {
                    title: 'K-Means++ Initialization',
                    content: 'Chooses initial centroids that are spread apart by weighting selection probability by squared distance to the nearest existing centroid. This typically leads to better convergence and avoids poor local minima.'
                },
                {
                    title: 'Convergence Guarantees',
                    content: 'K-Means always converges because the objective J decreases monotonically at each step and is bounded below by 0. However, it only converges to a <strong>local minimum</strong> which depends on initialization.'
                },
                {
                    title: 'Limitations',
                    list: [
                        'Assumes spherical, equally-sized clusters',
                        'Sensitive to initialization (try K-Means++ to mitigate)',
                        'Cannot detect non-convex cluster shapes (try moons/spiral)',
                        'Must choose K in advance (use elbow method)'
                    ]
                },
                {
                    title: 'Choosing K',
                    content: 'The <strong>Elbow Method</strong> plots inertia vs K and looks for the "elbow" where adding more clusters yields diminishing returns. Other methods include silhouette score and gap statistic.'
                },
                {
                    title: 'Interaction',
                    list: [
                        'Click to add data points',
                        'Drag centroids to experiment with initialization',
                        'Use Step to advance one phase at a time',
                        'Try different datasets to see limitations'
                    ]
                }
            ]
        ));

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Objective Function',
            'J = \\sum_{i=1}^{N} \\| \\mathbf{x}_i - \\boldsymbol{\\mu}_{c_i} \\|^2',
            'The total within-cluster sum of squares (inertia). K-Means minimizes this objective.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Assignment Step',
            'c_i = \\arg\\min_k \\| \\mathbf{x}_i - \\boldsymbol{\\mu}_k \\|^2',
            'Each point is assigned to the cluster with the nearest centroid.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Update Step',
            '\\boldsymbol{\\mu}_k = \\frac{1}{|C_k|} \\sum_{\\mathbf{x}_i \\in C_k} \\mathbf{x}_i',
            'Each centroid moves to the mean position of all points in its cluster.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Inertia (Within-Cluster Variance)',
            'W(K) = \\sum_{k=1}^{K} \\sum_{\\mathbf{x}_i \\in C_k} \\| \\mathbf{x}_i - \\boldsymbol{\\mu}_k \\|^2',
            'Used in the Elbow Method: plot W(K) vs K and find the "elbow" point.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'K-Means++ Initialization',
            'P(\\mathbf{x}) = \\frac{D(\\mathbf{x})^2}{\\sum_{\\mathbf{x}\'} D(\\mathbf{x}\')^2}',
            'Each new centroid is chosen with probability proportional to squared distance from existing centroids.'
        ));

        // ---- Canvas Interaction ----
        canvas.addEventListener('mousedown', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Check centroid drag
            for (let k = 0; k < centroids.length; k++) {
                const sx = tf.toScreenX(centroids[k].x);
                const sy = tf.toScreenY(centroids[k].y);
                if (math.dist(mx, my, sx, sy) < 15) {
                    dragCentroid = k;
                    return;
                }
            }

            // Check point drag
            for (let i = 0; i < points.length; i++) {
                const sx = tf.toScreenX(points[i].x);
                const sy = tf.toScreenY(points[i].y);
                if (math.dist(mx, my, sx, sy) < 8) {
                    dragPoint = i;
                    return;
                }
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);

            if (dragCentroid !== null) {
                centroids[dragCentroid].x = math.clamp(dx, -1.5, 1.5);
                centroids[dragCentroid].y = math.clamp(dy, -1.5, 1.5);
                centroids[dragCentroid].tx = centroids[dragCentroid].x;
                centroids[dragCentroid].ty = centroids[dragCentroid].y;
                canvas.style.cursor = 'grabbing';
                return;
            }

            if (dragPoint !== null) {
                points[dragPoint].x = math.clamp(dx, -1.5, 1.5);
                points[dragPoint].y = math.clamp(dy, -1.5, 1.5);
                canvas.style.cursor = 'grabbing';
                return;
            }

            // Hover detection
            for (let k = 0; k < centroids.length; k++) {
                const sx = tf.toScreenX(centroids[k].x);
                const sy = tf.toScreenY(centroids[k].y);
                if (math.dist(mx, my, sx, sy) < 15) {
                    canvas.style.cursor = 'grab';
                    const members = points.filter(p => p.cluster === k).length;
                    tooltip.show(e.clientX, e.clientY,
                        `Centroid ${k + 1}`,
                        `\\mu = (${centroids[k].x.toFixed(3)}, ${centroids[k].y.toFixed(3)}),\\; |C| = ${members}`
                    );
                    return;
                }
            }

            for (const p of points) {
                const sx = tf.toScreenX(p.x);
                const sy = tf.toScreenY(p.y);
                if (math.dist(mx, my, sx, sy) < 8) {
                    canvas.style.cursor = 'grab';
                    const clusterLabel = p.cluster >= 0 ? `Cluster ${p.cluster + 1}` : 'Unassigned';
                    tooltip.show(e.clientX, e.clientY,
                        `Point (${p.x.toFixed(2)}, ${p.y.toFixed(2)})`,
                        `${clusterLabel}`
                    );
                    return;
                }
            }

            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                canvas.style.cursor = 'crosshair';
            } else {
                canvas.style.cursor = 'default';
            }
            tooltip.hide();
        });

        canvas.addEventListener('mouseup', (e) => {
            if (dragCentroid !== null) {
                dragCentroid = null;
                return;
            }
            if (dragPoint !== null) {
                dragPoint = null;
                return;
            }
        });

        canvas.addEventListener('click', (e) => {
            if (dragCentroid !== null || dragPoint !== null) return;
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const dx = tf.toDataX(mx);
            const dy = tf.toDataY(my);

            // Don't add if clicking on a centroid
            for (let k = 0; k < centroids.length; k++) {
                const sx = tf.toScreenX(centroids[k].x);
                const sy = tf.toScreenY(centroids[k].y);
                if (math.dist(mx, my, sx, sy) < 15) return;
            }

            if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5) {
                points.push({ x: dx, y: dy, cluster: -1, prevCluster: -1 });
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
