/* ============================================
   K-Nearest Neighbors Visualization
   ============================================ */
NeuroViz.register({
    id: 'knn',
    name: 'K-Nearest Neighbors',
    category: 'classical-ml',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, ease, tooltip, createCanvas, createTransform } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W = canvasObj.width, H = canvasObj.height;
        let transform = createTransform(W, H, { xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 50 });

        let points = [];
        let K = 5;
        let distMetric = 'euclidean';
        let datasetType = 'blobs';
        let currentClass = 0;
        const numClasses = 3;
        let showBoundary = true;
        let showVoronoi = false;
        let hoveredPoint = null;
        let mouseX = -1, mouseY = -1;
        let mouseDataX = 0, mouseDataY = 0;
        let isMouseInCanvas = false;

        // Animated search state
        let searchAnim = null; // { x, y, radius, targetRadius, startTime, neighbors, done }

        // Boundary cache
        let boundaryImage = null;
        let boundaryDirty = true;
        const GRID_RES = 80;

        // ---- Distance functions ----
        function euclidean(x1, y1, x2, y2) {
            return Math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2);
        }
        function manhattan(x1, y1, x2, y2) {
            return Math.abs(x2 - x1) + Math.abs(y2 - y1);
        }
        function chebyshev(x1, y1, x2, y2) {
            return Math.max(Math.abs(x2 - x1), Math.abs(y2 - y1));
        }
        function getDist(x1, y1, x2, y2) {
            switch (distMetric) {
                case 'manhattan': return manhattan(x1, y1, x2, y2);
                case 'chebyshev': return chebyshev(x1, y1, x2, y2);
                default: return euclidean(x1, y1, x2, y2);
            }
        }

        // ---- KNN core ----
        function getKNearest(qx, qy, k, pts = points) {
            const dists = pts.map((p, i) => ({ idx: i, dist: getDist(qx, qy, p.x, p.y), point: p }));
            dists.sort((a, b) => a.dist - b.dist);
            return dists.slice(0, k);
        }

        function classify(qx, qy, k = K, pts = points) {
            if (pts.length === 0) return 0;
            const neighbors = getKNearest(qx, qy, Math.min(k, pts.length), pts);
            const votes = {};
            neighbors.forEach(n => {
                votes[n.point.label] = (votes[n.point.label] || 0) + 1;
            });
            let best = 0, bestCount = 0;
            for (const [label, count] of Object.entries(votes)) {
                if (count > bestCount) { bestCount = count; best = parseInt(label); }
            }
            return best;
        }

        // ---- Boundary computation ----
        function computeBoundary() {
            if (points.length === 0) { boundaryImage = null; return; }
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
                    const cls = classify(dx, dy);
                    const rgb = colors.classColorsRGB[cls % 6];
                    const idx = (gy * GRID_RES + gx) * 4;
                    imgData.data[idx] = rgb[0];
                    imgData.data[idx + 1] = rgb[1];
                    imgData.data[idx + 2] = rgb[2];
                    imgData.data[idx + 3] = 45;
                }
            }
            octx.putImageData(imgData, 0, 0);
            boundaryImage = offscreen;
            boundaryDirty = false;
        }

        // ---- Voronoi (K=1) via same grid approach but with sharper boundaries ----
        function drawVoronoi() {
            if (points.length < 2 || K !== 1) return;
            const { xRange, yRange, padding, plotW, plotH } = transform;
            const res = 200;
            const cellW = plotW / res;
            const cellH = plotH / res;

            // Find boundaries by checking if neighbors differ
            ctx.strokeStyle = 'rgba(255,255,255,0.25)';
            ctx.lineWidth = 1;

            const grid = [];
            for (let gy = 0; gy <= res; gy++) {
                grid[gy] = [];
                for (let gx = 0; gx <= res; gx++) {
                    const dx = xRange[0] + (gx / res) * (xRange[1] - xRange[0]);
                    const dy = yRange[1] - (gy / res) * (yRange[1] - yRange[0]);
                    const nearest = getKNearest(dx, dy, 1);
                    grid[gy][gx] = nearest.length > 0 ? nearest[0].idx : -1;
                }
            }

            // Draw boundary edges
            ctx.beginPath();
            for (let gy = 0; gy < res; gy++) {
                for (let gx = 0; gx < res; gx++) {
                    const c = grid[gy][gx];
                    if (gx < res && grid[gy][gx + 1] !== c) {
                        const sx = padding + ((gx + 1) / res) * plotW;
                        const sy = padding + (gy / res) * plotH;
                        ctx.moveTo(sx, sy);
                        ctx.lineTo(sx, sy + cellH);
                    }
                    if (gy < res && grid[gy + 1] && grid[gy + 1][gx] !== c) {
                        const sx = padding + (gx / res) * plotW;
                        const sy = padding + ((gy + 1) / res) * plotH;
                        ctx.moveTo(sx, sy);
                        ctx.lineTo(sx + cellW, sy);
                    }
                }
            }
            ctx.stroke();
        }

        // ---- Dataset loading ----
        function loadDataset(type) {
            datasetType = type;
            switch (type) {
                case 'blobs': points = data.blobs(40); break;
                case 'moons': points = data.moons(60, 0.12); break;
                case 'circles': points = data.circles(60, 0.08); break;
                case 'spiral': points = data.spiral(60, 3, 0.25); break;
                default: points = data.blobs(40);
            }
            boundaryDirty = true;
        }

        // ---- Draw distance metric shape ----
        function drawDistanceShape(cx, cy, radius) {
            ctx.save();
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = 'rgba(255,255,255,0.3)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();

            if (distMetric === 'euclidean') {
                ctx.arc(cx, cy, radius, 0, Math.PI * 2);
            } else if (distMetric === 'manhattan') {
                // Diamond shape
                ctx.moveTo(cx, cy - radius);
                ctx.lineTo(cx + radius, cy);
                ctx.lineTo(cx, cy + radius);
                ctx.lineTo(cx - radius, cy);
                ctx.closePath();
            } else if (distMetric === 'chebyshev') {
                // Square shape
                ctx.rect(cx - radius, cy - radius, radius * 2, radius * 2);
            }
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.restore();
        }

        // ---- Animated search ----
        function startSearchAnimation(dx, dy) {
            const neighbors = getKNearest(dx, dy, Math.min(K, points.length));
            if (neighbors.length === 0) return;
            const maxDist = neighbors[neighbors.length - 1].dist;
            const { toScreenX, toScreenY } = transform;

            // Convert max distance to screen pixels (approximate)
            const screenRadius = Math.abs(toScreenX(maxDist) - toScreenX(0));

            searchAnim = {
                x: dx, y: dy,
                screenX: toScreenX(dx), screenY: toScreenY(dy),
                targetRadius: screenRadius * 1.1,
                radius: 0,
                startTime: performance.now(),
                duration: 800,
                neighbors,
                done: false
            };
        }

        // ---- Render ----
        function render(time) {
            const dpr = window.devicePixelRatio || 1;
            ctx.save();
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            const { toScreenX, toScreenY, padding, plotW, plotH } = transform;

            // Decision boundary
            if (showBoundary && boundaryImage && points.length > 0) {
                ctx.drawImage(boundaryImage, padding, padding, plotW, plotH);
            }

            // Voronoi
            if (showVoronoi && K === 1) {
                drawVoronoi();
            }

            // Axes
            draw.axes(ctx, W / 2, H / 2, plotW, plotH, { range: [-1.5, 1.5] });

            // Hover KNN lines
            let hoverNeighbors = null;
            if (isMouseInCanvas && points.length > 0) {
                hoverNeighbors = getKNearest(mouseDataX, mouseDataY, Math.min(K, points.length));
                const qsx = toScreenX(mouseDataX);
                const qsy = toScreenY(mouseDataY);

                // Draw distance shape at furthest neighbor distance
                if (hoverNeighbors.length > 0) {
                    const maxDist = hoverNeighbors[hoverNeighbors.length - 1].dist;
                    const screenR = Math.abs(toScreenX(mouseDataX + maxDist) - qsx);
                    drawDistanceShape(qsx, qsy, screenR);
                }

                // Draw lines to K neighbors
                hoverNeighbors.forEach((n, i) => {
                    const nsx = toScreenX(n.point.x);
                    const nsy = toScreenY(n.point.y);
                    const c = colors.classColors[n.point.label % 6];

                    // Line
                    ctx.save();
                    ctx.globalAlpha = 0.5;
                    draw.line(ctx, qsx, qsy, nsx, nsy, c, 1.5, [3, 3]);
                    ctx.restore();

                    // Distance label
                    const mx = (qsx + nsx) / 2;
                    const my = (qsy + nsy) / 2;
                    draw.roundRect(ctx, mx - 22, my - 9, 44, 18, 4, 'rgba(4,4,16,0.85)', 'rgba(255,255,255,0.15)');
                    draw.text(ctx, n.dist.toFixed(2), mx, my, { size: 9, mono: true, color: '#aaa' });
                });
            }

            // Search animation
            if (searchAnim && !searchAnim.done) {
                const elapsed = time - searchAnim.startTime;
                const progress = Math.min(1, elapsed / searchAnim.duration);
                const easedProgress = ease.outCubic(progress);
                searchAnim.radius = easedProgress * searchAnim.targetRadius;

                // Expanding shape
                ctx.save();
                ctx.strokeStyle = colors.cyan;
                ctx.lineWidth = 2;
                ctx.globalAlpha = 0.6 * (1 - progress * 0.5);
                ctx.shadowColor = colors.cyan;
                ctx.shadowBlur = 15;
                drawDistanceShape(searchAnim.screenX, searchAnim.screenY, searchAnim.radius);
                ctx.restore();

                // Highlight found neighbors progressively
                const foundCount = Math.floor(easedProgress * searchAnim.neighbors.length);
                for (let i = 0; i < foundCount; i++) {
                    const n = searchAnim.neighbors[i];
                    const nsx = toScreenX(n.point.x);
                    const nsy = toScreenY(n.point.y);
                    draw.glowCircle(ctx, nsx, nsy, 12, colors.classColors[n.point.label % 6], 20, 0.4);
                }

                if (progress >= 1) {
                    searchAnim.done = true;
                    // Classify result
                    const cls = classify(searchAnim.x, searchAnim.y);
                    // Add point
                    points.push({ x: searchAnim.x, y: searchAnim.y, label: cls });
                    boundaryDirty = true;
                    setTimeout(() => { searchAnim = null; }, 500);
                }
            }

            // Data points
            points.forEach((p, i) => {
                const sx = toScreenX(p.x);
                const sy = toScreenY(p.y);
                const isHoverNeighbor = hoverNeighbors && hoverNeighbors.some(n => n.idx === i);

                if (isHoverNeighbor) {
                    draw.glowCircle(ctx, sx, sy, 10, colors.classColors[p.label % 6], 18, 0.5);
                }
                draw.dataPoint(ctx, sx, sy, p.label, { radius: isHoverNeighbor ? 7 : 5, glow: false });
            });

            // Query point cursor
            if (isMouseInCanvas) {
                const qsx = toScreenX(mouseDataX);
                const qsy = toScreenY(mouseDataY);
                ctx.save();
                ctx.setLineDash([2, 2]);
                ctx.strokeStyle = 'rgba(255,255,255,0.4)';
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.arc(qsx, qsy, 8, 0, Math.PI * 2);
                ctx.stroke();
                ctx.setLineDash([]);

                // Show predicted class
                if (points.length > 0) {
                    const cls = classify(mouseDataX, mouseDataY);
                    draw.circle(ctx, qsx, qsy, 4, colors.classColors[cls % 6]);
                }
                ctx.restore();
            }

            // Search animation query point
            if (searchAnim) {
                draw.glowCircle(ctx, searchAnim.screenX, searchAnim.screenY, 8, colors.yellow, 20, 0.8);
            }

            // Info overlay
            draw.text(ctx, `K=${K}  |  ${distMetric}  |  ${points.length} points`, W / 2, H - 12, {
                size: 10, mono: true, color: '#55557a'
            });

            ctx.restore();

            // Recompute boundary if dirty (debounced)
            if (boundaryDirty && points.length > 0) {
                computeBoundary();
            }
        }

        // ---- Events ----
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            mouseX = e.clientX - rect.left;
            mouseY = e.clientY - rect.top;
            mouseDataX = transform.toDataX(mouseX);
            mouseDataY = transform.toDataY(mouseY);
            isMouseInCanvas = true;
        });

        canvas.addEventListener('mouseleave', () => {
            isMouseInCanvas = false;
            tooltip.hide();
        });

        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const cx = e.clientX - rect.left;
            const cy = e.clientY - rect.top;
            const dx = transform.toDataX(cx);
            const dy = transform.toDataY(cy);

            // Check if within plot area
            if (cx < transform.padding || cx > W - transform.padding ||
                cy < transform.padding || cy > H - transform.padding) return;

            if (e.shiftKey) {
                // Shift-click: animated classify
                startSearchAnimation(dx, dy);
            } else {
                // Normal click: add point with current class
                points.push({ x: dx, y: dy, label: currentClass });
                currentClass = (currentClass + 1) % numClasses;
                boundaryDirty = true;
            }
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            // Right-click: remove nearest point
            const rect = canvas.getBoundingClientRect();
            const dx = transform.toDataX(e.clientX - rect.left);
            const dy = transform.toDataY(e.clientY - rect.top);
            if (points.length > 0) {
                const nearest = getKNearest(dx, dy, 1);
                if (nearest.length > 0 && nearest[0].dist < 0.15) {
                    points.splice(nearest[0].idx, 1);
                    boundaryDirty = true;
                }
            }
        });

        // ---- Controls ----
        const sec1 = ui.section('Algorithm');
        sec1.appendChild(ui.slider('K (neighbors)', {
            min: 1, max: 20, value: K, step: 1,
            onChange: v => { K = v; boundaryDirty = true; }
        }));
        sec1.appendChild(ui.select('Distance Metric', {
            options: [
                { value: 'euclidean', label: 'Euclidean' },
                { value: 'manhattan', label: 'Manhattan' },
                { value: 'chebyshev', label: 'Chebyshev' }
            ],
            value: distMetric,
            onChange: v => { distMetric = v; boundaryDirty = true; }
        }));
        controls.appendChild(sec1);

        const sec2 = ui.section('Dataset');
        sec2.appendChild(ui.select('Preset', {
            options: ['blobs', 'moons', 'circles', 'spiral'],
            value: datasetType,
            onChange: v => loadDataset(v)
        }));
        sec2.appendChild(ui.toggle('Decision Boundary', {
            value: showBoundary,
            onChange: v => { showBoundary = v; }
        }));
        sec2.appendChild(ui.toggle('Voronoi (K=1)', {
            value: showVoronoi,
            onChange: v => { showVoronoi = v; }
        }));
        controls.appendChild(sec2);

        const sec3 = ui.section('Interaction');
        sec3.appendChild(ui.button('Clear Points', {
            onClick: () => { points = []; boundaryDirty = true; boundaryImage = null; },
            variant: 'default'
        }));
        sec3.appendChild(ui.select('Add Class', {
            options: [
                { value: '0', label: 'Class 0 (Cyan)' },
                { value: '1', label: 'Class 1 (Magenta)' },
                { value: '2', label: 'Class 2 (Yellow)' }
            ],
            value: '0',
            onChange: v => { currentClass = parseInt(v); }
        }));
        const hint = document.createElement('p');
        hint.style.cssText = 'font-size:10px;color:#55557a;margin:8px 0 0;line-height:1.4;';
        hint.innerHTML = 'Click to add points<br>Shift+click for animated classify<br>Right-click to remove<br>Hover to see K neighbors';
        sec3.appendChild(hint);
        controls.appendChild(sec3);

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Euclidean Distance',
            'd(\\mathbf{x}, \\mathbf{y}) = \\sqrt{\\sum_{i=1}^{n} (x_i - y_i)^2}',
            'The straight-line distance between two points. Forms circular equidistant contours.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Manhattan Distance',
            'd(\\mathbf{x}, \\mathbf{y}) = \\sum_{i=1}^{n} |x_i - y_i|',
            'Sum of absolute differences. Forms diamond-shaped contours. Also called L1 or taxicab distance.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Chebyshev Distance',
            'd(\\mathbf{x}, \\mathbf{y}) = \\max_{i} |x_i - y_i|',
            'Maximum absolute difference across dimensions. Forms square contours. Also called L-infinity distance.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'KNN Voting',
            '\\hat{y} = \\arg\\max_c \\sum_{i \\in N_K(\\mathbf{x})} \\mathbb{1}(y_i = c)',
            'The predicted class is whichever class appears most among the K nearest neighbors.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Weighted KNN',
            '\\hat{y} = \\arg\\max_c \\sum_{i \\in N_K(\\mathbf{x})} \\frac{1}{d(\\mathbf{x}, \\mathbf{x}_i)^2} \\cdot \\mathbb{1}(y_i = c)',
            'Weight each neighbor by inverse squared distance so closer neighbors have more influence.'
        ));

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>K-Nearest Neighbors (KNN)</strong> is a non-parametric, lazy learning algorithm that classifies new points by majority vote of their K closest training examples.',
            [
                {
                    title: 'How It Works',
                    list: [
                        'Store all training data (no explicit training phase)',
                        'For a new query point, find the K closest points using a distance metric',
                        'Assign the majority class among those K neighbors',
                        'The "decision boundary" emerges from the data distribution'
                    ]
                },
                {
                    title: 'Lazy Learning',
                    content: 'KNN does no computation during training — it simply memorizes the dataset. All work happens at prediction time, making training O(1) but prediction O(n) for n training points.'
                },
                {
                    title: 'Choosing K',
                    list: [
                        '<strong>K=1</strong>: Very flexible boundary, prone to overfitting and noise sensitivity',
                        '<strong>Large K</strong>: Smoother boundary, more robust but may underfit',
                        '<strong>Odd K</strong>: Avoids ties in binary classification',
                        'Use cross-validation to find optimal K'
                    ]
                },
                {
                    title: 'Curse of Dimensionality',
                    content: 'In high dimensions, all points become roughly equidistant, making KNN ineffective. Distance metrics lose their discriminative power as dimensionality grows.'
                },
                {
                    title: 'Distance Metrics',
                    list: [
                        '<strong>Euclidean</strong>: Standard straight-line distance (L2 norm)',
                        '<strong>Manhattan</strong>: Grid-based distance (L1 norm), robust to outliers',
                        '<strong>Chebyshev</strong>: Maximum coordinate difference (L∞ norm)'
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
