/* ============================================
   Decision Tree Visualization
   ============================================ */
NeuroViz.register({
    id: 'decision-tree',
    name: 'Decision Trees',
    category: 'classical-ml',

    init({ container, controls, info, math: mathPanel }) {
        const { draw, colors, math, data, ui, ease, tooltip, createCanvas, createTransform } = NeuroViz;

        // ---- State ----
        let canvasObj = createCanvas(container);
        let { canvas, ctx } = canvasObj;
        let W = canvasObj.width, H = canvasObj.height;

        let points = [];
        let datasetType = 'blobs';
        let maxDepth = 4;
        let criterion = 'gini'; // gini | entropy
        let minSamplesSplit = 2;

        // Tree state
        let tree = null;
        let selectedNode = null;
        let animProgress = 0; // 0-1, how much of tree is visible
        let isAnimating = false;
        let animStartTime = 0;
        const ANIM_DURATION = 2000;

        // Classify animation
        let classifyAnim = null; // { x, y, path: [{nodeId, side}], progress, startTime }

        // Layout
        const splitRatio = 0.5; // left = feature space, right = tree
        let featureW, featureH, treeAreaX, treeAreaW;

        function updateLayout() {
            featureW = Math.floor(W * splitRatio);
            featureH = H;
            treeAreaX = featureW;
            treeAreaW = W - featureW;
        }
        updateLayout();

        const featureTransform = createTransform(featureW, featureH, {
            xRange: [-1.5, 1.5], yRange: [-1.5, 1.5], padding: 45
        });

        // ---- Tree node structure ----
        // { id, depth, feature, threshold, left, right, classDist, majorityClass, samples, isLeaf,
        //   impurity, infoGain, region: {xMin, xMax, yMin, yMax},
        //   screenX, screenY, animDelay, animAlpha }

        let nodeIdCounter = 0;

        // ---- Impurity functions ----
        function giniImpurity(counts, total) {
            if (total === 0) return 0;
            let sum = 0;
            for (const c of counts) {
                const p = c / total;
                sum += p * p;
            }
            return 1 - sum;
        }

        function entropyImpurity(counts, total) {
            if (total === 0) return 0;
            let sum = 0;
            for (const c of counts) {
                if (c === 0) continue;
                const p = c / total;
                sum -= p * Math.log2(p);
            }
            return sum;
        }

        function impurity(counts, total) {
            return criterion === 'entropy' ? entropyImpurity(counts, total) : giniImpurity(counts, total);
        }

        // ---- Build tree ----
        function getClassCounts(pts) {
            const counts = {};
            pts.forEach(p => { counts[p.label] = (counts[p.label] || 0) + 1; });
            return counts;
        }

        function getMajorityClass(pts) {
            const counts = getClassCounts(pts);
            let best = 0, bestCount = 0;
            for (const [label, count] of Object.entries(counts)) {
                if (count > bestCount) { bestCount = count; best = parseInt(label); }
            }
            return best;
        }

        function buildTree(pts, depth, region) {
            const nodeId = nodeIdCounter++;
            const counts = getClassCounts(pts);
            const classLabels = Object.keys(counts).map(Number);
            const countArr = classLabels.map(c => counts[c] || 0);
            const total = pts.length;
            const imp = impurity(countArr, total);
            const majorityClass = getMajorityClass(pts);

            const node = {
                id: nodeId,
                depth,
                classDist: counts,
                majorityClass,
                samples: total,
                impurity: imp,
                infoGain: 0,
                isLeaf: true,
                region: { ...region },
                left: null,
                right: null,
                feature: null,
                threshold: null,
                animDelay: depth * 0.15,
                animAlpha: 0,
                screenX: 0, screenY: 0
            };

            // Stop conditions
            if (depth >= maxDepth || total < minSamplesSplit || classLabels.length <= 1) {
                return node;
            }

            // Find best split
            let bestGain = 0, bestFeature = -1, bestThreshold = 0;

            for (let feature = 0; feature < 2; feature++) {
                const vals = pts.map(p => feature === 0 ? p.x : p.y).sort((a, b) => a - b);
                // Try midpoints between sorted values
                for (let i = 0; i < vals.length - 1; i++) {
                    const thresh = (vals[i] + vals[i + 1]) / 2;
                    const leftPts = pts.filter(p => (feature === 0 ? p.x : p.y) <= thresh);
                    const rightPts = pts.filter(p => (feature === 0 ? p.x : p.y) > thresh);

                    if (leftPts.length === 0 || rightPts.length === 0) continue;

                    const leftCounts = Object.values(getClassCounts(leftPts));
                    const rightCounts = Object.values(getClassCounts(rightPts));
                    const leftImp = impurity(leftCounts, leftPts.length);
                    const rightImp = impurity(rightCounts, rightPts.length);

                    const gain = imp - (leftPts.length / total) * leftImp -
                                       (rightPts.length / total) * rightImp;

                    if (gain > bestGain) {
                        bestGain = gain;
                        bestFeature = feature;
                        bestThreshold = thresh;
                    }
                }
            }

            if (bestGain <= 0) return node;

            node.isLeaf = false;
            node.feature = bestFeature;
            node.threshold = bestThreshold;
            node.infoGain = bestGain;

            const leftPts = pts.filter(p => (bestFeature === 0 ? p.x : p.y) <= bestThreshold);
            const rightPts = pts.filter(p => (bestFeature === 0 ? p.x : p.y) > bestThreshold);

            const leftRegion = { ...region };
            const rightRegion = { ...region };
            if (bestFeature === 0) {
                leftRegion.xMax = bestThreshold;
                rightRegion.xMin = bestThreshold;
            } else {
                leftRegion.yMax = bestThreshold;
                rightRegion.yMin = bestThreshold;
            }

            node.left = buildTree(leftPts, depth + 1, leftRegion);
            node.right = buildTree(rightPts, depth + 1, rightRegion);

            return node;
        }

        function train() {
            if (points.length < 2) { tree = null; return; }
            nodeIdCounter = 0;
            const region = { xMin: -1.5, xMax: 1.5, yMin: -1.5, yMax: 1.5 };
            tree = buildTree(points, 0, region);
            layoutTree(tree);
            startAnimation();
        }

        // ---- Layout tree for rendering ----
        function layoutTree(node, x, y, spread) {
            if (!node) return;
            const baseY = 40;
            const levelH = Math.min(80, (H - 80) / (maxDepth + 1));

            function layout(n, xCenter, yTop, xSpread) {
                n.screenX = treeAreaX + xCenter;
                n.screenY = yTop;

                if (!n.isLeaf && n.left && n.right) {
                    const childSpread = xSpread * 0.48;
                    layout(n.left, xCenter - xSpread / 2, yTop + levelH, childSpread);
                    layout(n.right, xCenter + xSpread / 2, yTop + levelH, childSpread);
                }
            }

            layout(node, treeAreaW / 2, baseY, treeAreaW * 0.4);
        }

        // ---- Animation ----
        function startAnimation() {
            animProgress = 0;
            isAnimating = true;
            animStartTime = performance.now();
        }

        // ---- Classify point (traverse tree) ----
        function classifyPoint(px, py) {
            if (!tree) return 0;
            let node = tree;
            while (!node.isLeaf) {
                const val = node.feature === 0 ? px : py;
                node = val <= node.threshold ? node.left : node.right;
            }
            return node.majorityClass;
        }

        function getClassifyPath(px, py) {
            if (!tree) return [];
            const path = [];
            let node = tree;
            while (!node.isLeaf) {
                const val = node.feature === 0 ? px : py;
                const goLeft = val <= node.threshold;
                path.push({ nodeId: node.id, side: goLeft ? 'left' : 'right', node });
                node = goLeft ? node.left : node.right;
            }
            path.push({ nodeId: node.id, side: 'leaf', node });
            return path;
        }

        function startClassifyAnimation(px, py) {
            const path = getClassifyPath(px, py);
            if (path.length === 0) return;
            classifyAnim = {
                x: px, y: py,
                path,
                progress: 0,
                startTime: performance.now(),
                duration: path.length * 400
            };
        }

        // ---- Draw feature space ----
        function drawFeatureSpace(time) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, featureW, featureH);
            ctx.clip();

            const { toScreenX, toScreenY, padding, plotW, plotH } = featureTransform;

            // Draw regions
            if (tree) {
                function drawRegions(node, alpha) {
                    if (!node) return;
                    if (node.animAlpha < 0.01) return;

                    const c = colors.classColors[node.majorityClass % 6];
                    const rgb = colors.classColorsRGB[node.majorityClass % 6];
                    const x1 = toScreenX(node.region.xMin);
                    const y1 = toScreenY(node.region.yMax);
                    const x2 = toScreenX(node.region.xMax);
                    const y2 = toScreenY(node.region.yMin);

                    ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${0.08 * node.animAlpha})`;
                    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);

                    // Highlight selected node region
                    if (selectedNode && selectedNode.id === node.id) {
                        ctx.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${0.2})`;
                        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
                        ctx.strokeStyle = c;
                        ctx.lineWidth = 2;
                        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                    }

                    if (!node.isLeaf) {
                        drawRegions(node.left, alpha);
                        drawRegions(node.right, alpha);
                    }
                }
                drawRegions(tree, 1);

                // Draw split lines
                function drawSplits(node) {
                    if (!node || node.isLeaf || node.animAlpha < 0.01) return;

                    const isSelected = selectedNode && selectedNode.id === node.id;
                    const lineColor = isSelected ? colors.yellow : 'rgba(255,255,255,0.3)';
                    const lineWidth = isSelected ? 2.5 : 1;

                    if (node.feature === 0) {
                        const sx = toScreenX(node.threshold);
                        const sy1 = toScreenY(node.region.yMax);
                        const sy2 = toScreenY(node.region.yMin);
                        ctx.globalAlpha = node.animAlpha;
                        draw.line(ctx, sx, sy1, sx, sy2, lineColor, lineWidth);
                        ctx.globalAlpha = 1;
                    } else {
                        const sy = toScreenY(node.threshold);
                        const sx1 = toScreenX(node.region.xMin);
                        const sx2 = toScreenX(node.region.xMax);
                        ctx.globalAlpha = node.animAlpha;
                        draw.line(ctx, sx1, sy, sx2, sy, lineColor, lineWidth);
                        ctx.globalAlpha = 1;
                    }

                    drawSplits(node.left);
                    drawSplits(node.right);
                }
                drawSplits(tree);
            }

            // Axes
            draw.axes(ctx, featureW / 2, featureH / 2, plotW, plotH, {
                range: [-1.5, 1.5], xLabel: 'x₁', yLabel: 'x₂'
            });

            // Data points
            points.forEach(p => {
                const sx = toScreenX(p.x);
                const sy = toScreenY(p.y);
                draw.dataPoint(ctx, sx, sy, p.label, { radius: 4 });
            });

            // Classify animation point
            if (classifyAnim) {
                const sx = toScreenX(classifyAnim.x);
                const sy = toScreenY(classifyAnim.y);
                draw.glowCircle(ctx, sx, sy, 8, colors.yellow, 18, 0.7);
                draw.circle(ctx, sx, sy, 5, colors.yellow, 'rgba(0,0,0,0.5)', 1.5);
            }

            // Divider line
            draw.line(ctx, featureW - 1, 0, featureW - 1, H, 'rgba(255,255,255,0.08)', 1);

            // Label
            draw.text(ctx, 'Feature Space', featureW / 2, H - 12, {
                size: 10, mono: true, color: '#55557a'
            });

            ctx.restore();
        }

        // ---- Draw tree diagram ----
        function drawTreeDiagram(time) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(treeAreaX, 0, treeAreaW, H);
            ctx.clip();

            if (!tree) {
                draw.text(ctx, 'Click "Train" to build tree', treeAreaX + treeAreaW / 2, H / 2, {
                    size: 13, color: '#55557a'
                });
                ctx.restore();
                return;
            }

            // Update animation progress
            if (isAnimating) {
                const elapsed = time - animStartTime;
                animProgress = Math.min(1, elapsed / ANIM_DURATION);
                if (animProgress >= 1) isAnimating = false;
            }

            // Update node alphas
            function updateAlphas(node) {
                if (!node) return;
                const nodeTime = node.animDelay;
                const appear = math.clamp((animProgress - nodeTime) / 0.15, 0, 1);
                node.animAlpha = ease.outCubic(appear);
                if (!node.isLeaf) {
                    updateAlphas(node.left);
                    updateAlphas(node.right);
                }
            }
            updateAlphas(tree);

            // Draw edges first
            function drawEdges(node) {
                if (!node || node.isLeaf) return;
                if (node.animAlpha < 0.01) return;

                [node.left, node.right].forEach((child, idx) => {
                    if (!child || child.animAlpha < 0.01) return;
                    const alpha = Math.min(node.animAlpha, child.animAlpha);
                    ctx.globalAlpha = alpha;

                    const isClassifyPath = classifyAnim && classifyAnim.path.some(
                        p => p.nodeId === node.id && ((idx === 0 && p.side === 'left') || (idx === 1 && p.side === 'right'))
                    );

                    if (isClassifyPath) {
                        draw.glowLine(ctx, node.screenX, node.screenY + 18, child.screenX, child.screenY - 18, colors.yellow, 2, 10);
                    } else {
                        draw.line(ctx, node.screenX, node.screenY + 18, child.screenX, child.screenY - 18,
                            'rgba(255,255,255,0.2)', 1.5);
                    }

                    // Edge label
                    const mx = (node.screenX + child.screenX) / 2;
                    const my = (node.screenY + 18 + child.screenY - 18) / 2;
                    draw.text(ctx, idx === 0 ? 'Yes' : 'No', mx + (idx === 0 ? -12 : 12), my, {
                        size: 8, mono: true, color: 'rgba(255,255,255,0.35)'
                    });

                    ctx.globalAlpha = 1;

                    drawEdges(child);
                });
            }
            drawEdges(tree);

            // Draw nodes
            function drawNodes(node) {
                if (!node) return;
                if (node.animAlpha < 0.01) return;

                const x = node.screenX;
                const y = node.screenY;
                const isSelected = selectedNode && selectedNode.id === node.id;
                const isOnPath = classifyAnim && classifyAnim.path.some(p => p.nodeId === node.id);

                ctx.globalAlpha = node.animAlpha;

                // Node background
                const nodeW = node.isLeaf ? 56 : 80;
                const nodeH = node.isLeaf ? 36 : 28;
                const c = colors.classColors[node.majorityClass % 6];

                if (isSelected || isOnPath) {
                    const glowColor = isOnPath ? colors.yellow : c;
                    ctx.save();
                    ctx.shadowColor = glowColor;
                    ctx.shadowBlur = 15;
                    draw.roundRect(ctx, x - nodeW / 2, y - nodeH / 2, nodeW, nodeH, 6,
                        'rgba(12,12,36,0.95)', glowColor);
                    ctx.restore();
                } else {
                    draw.roundRect(ctx, x - nodeW / 2, y - nodeH / 2, nodeW, nodeH, 6,
                        'rgba(12,12,36,0.9)', `rgba(${colors.classColorsRGB[node.majorityClass % 6].join(',')},0.4)`);
                }

                if (node.isLeaf) {
                    // Mini bar chart for class distribution
                    const totalSamples = node.samples;
                    const barY = y + 4;
                    const barH = 8;
                    const barTotalW = nodeW - 12;
                    let barX = x - barTotalW / 2;

                    const entries = Object.entries(node.classDist);
                    entries.forEach(([cls, count]) => {
                        const w = (count / totalSamples) * barTotalW;
                        ctx.fillStyle = colors.classColors[parseInt(cls) % 6];
                        ctx.globalAlpha = node.animAlpha * 0.8;
                        ctx.fillRect(barX, barY, w, barH);
                        barX += w;
                    });
                    ctx.globalAlpha = node.animAlpha;

                    // Class label
                    draw.text(ctx, `C${node.majorityClass}`, x, y - 7, {
                        size: 9, mono: true, color: c, weight: '600'
                    });
                    // Sample count
                    draw.text(ctx, `n=${totalSamples}`, x, y - 16, {
                        size: 7, mono: true, color: '#55557a'
                    });
                } else {
                    // Split condition
                    const featureName = node.feature === 0 ? 'x₁' : 'x₂';
                    draw.text(ctx, `${featureName} ≤ ${node.threshold.toFixed(2)}`, x, y, {
                        size: 9, mono: true, color: '#e8e8f0', weight: '500'
                    });
                }

                ctx.globalAlpha = 1;

                if (!node.isLeaf) {
                    drawNodes(node.left);
                    drawNodes(node.right);
                }
            }
            drawNodes(tree);

            // Classify animation marker on tree
            if (classifyAnim) {
                const elapsed = time - classifyAnim.startTime;
                const progress = Math.min(1, elapsed / classifyAnim.duration);
                classifyAnim.progress = progress;

                const pathIdx = Math.min(
                    classifyAnim.path.length - 1,
                    Math.floor(progress * classifyAnim.path.length)
                );
                const currentNode = classifyAnim.path[pathIdx].node;

                // Draw traveling marker
                if (pathIdx < classifyAnim.path.length - 1) {
                    const nextNode = classifyAnim.path[pathIdx + 1].node;
                    const subProgress = (progress * classifyAnim.path.length) - pathIdx;
                    const mx = math.lerp(currentNode.screenX, nextNode.screenX, ease.outCubic(subProgress));
                    const my = math.lerp(currentNode.screenY, nextNode.screenY, ease.outCubic(subProgress));
                    draw.glowCircle(ctx, mx, my, 6, colors.yellow, 15, 0.8);
                } else {
                    // At leaf
                    draw.glowCircle(ctx, currentNode.screenX, currentNode.screenY, 10, colors.yellow, 20, 0.6);
                }

                if (progress >= 1) {
                    // Animation done - add point with predicted class
                    const leafNode = classifyAnim.path[classifyAnim.path.length - 1].node;
                    points.push({ x: classifyAnim.x, y: classifyAnim.y, label: leafNode.majorityClass });
                    classifyAnim = null;
                }
            }

            // Label
            draw.text(ctx, 'Tree Structure', treeAreaX + treeAreaW / 2, H - 12, {
                size: 10, mono: true, color: '#55557a'
            });

            ctx.restore();
        }

        // ---- Info Gain visualization for selected node ----
        function drawInfoGainPanel() {
            if (!selectedNode || selectedNode.isLeaf) return;

            const panelW = 180, panelH = 100;
            const px = treeAreaX + 10;
            const py = H - panelH - 30;

            draw.roundRect(ctx, px, py, panelW, panelH, 8, 'rgba(4,4,16,0.92)', 'rgba(255,255,255,0.1)');

            draw.text(ctx, 'Information Gain', px + panelW / 2, py + 14, {
                size: 10, mono: true, color: colors.yellow, weight: '600'
            });

            const barW = 50, barH = 50;
            const barY = py + 30;

            // Parent impurity
            const parentImp = selectedNode.impurity;
            const leftChild = selectedNode.left;
            const rightChild = selectedNode.right;

            if (leftChild && rightChild) {
                const leftImp = leftChild.impurity;
                const rightImp = rightChild.impurity;

                // Draw bars
                const bars = [
                    { label: 'Parent', value: parentImp, x: px + 20 },
                    { label: 'Left', value: leftImp, x: px + 75 },
                    { label: 'Right', value: rightImp, x: px + 130 }
                ];

                bars.forEach(bar => {
                    const bh = bar.value * barH;
                    ctx.fillStyle = 'rgba(255,255,255,0.1)';
                    ctx.fillRect(bar.x, barY + barH - bh, 30, bh);
                    ctx.strokeStyle = 'rgba(255,255,255,0.2)';
                    ctx.strokeRect(bar.x, barY + barH - bh, 30, bh);
                    draw.text(ctx, bar.value.toFixed(3), bar.x + 15, barY + barH + 10, {
                        size: 8, mono: true, color: '#aaa'
                    });
                    draw.text(ctx, bar.label, bar.x + 15, barY + barH + 22, {
                        size: 7, mono: true, color: '#55557a'
                    });
                });

                // Gain label
                draw.text(ctx, `IG = ${selectedNode.infoGain.toFixed(4)}`, px + panelW / 2, py + panelH - 6, {
                    size: 9, mono: true, color: colors.green, weight: '600'
                });
            }
        }

        // ---- Render ----
        function render(time) {
            ctx.save();
            draw.clear(ctx);
            draw.grid(ctx, W, H, 40);

            drawFeatureSpace(time);
            drawTreeDiagram(time);
            drawInfoGainPanel();

            ctx.restore();
        }

        // ---- Events ----
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (mx < featureW) {
                // Click in feature space
                const dx = featureTransform.toDataX(mx);
                const dy = featureTransform.toDataY(my);

                if (mx < featureTransform.padding || mx > featureW - featureTransform.padding ||
                    my < featureTransform.padding || my > featureH - featureTransform.padding) return;

                if (e.shiftKey && tree) {
                    // Shift+click: classify animation
                    startClassifyAnimation(dx, dy);
                } else {
                    // Normal click: add point
                    const numClasses = Math.max(2, ...points.map(p => p.label + 1), 2);
                    const label = points.length % Math.min(numClasses, 3);
                    points.push({ x: dx, y: dy, label });
                }
            } else {
                // Click in tree area - select node
                if (!tree) return;
                function findNode(node) {
                    if (!node) return null;
                    const nodeW = node.isLeaf ? 56 : 80;
                    const nodeH = node.isLeaf ? 36 : 28;
                    if (mx >= node.screenX - nodeW / 2 && mx <= node.screenX + nodeW / 2 &&
                        my >= node.screenY - nodeH / 2 && my <= node.screenY + nodeH / 2) {
                        return node;
                    }
                    if (!node.isLeaf) {
                        return findNode(node.left) || findNode(node.right);
                    }
                    return null;
                }
                const clicked = findNode(tree);
                selectedNode = (selectedNode && clicked && selectedNode.id === clicked.id) ? null : clicked;
            }
        });

        canvas.addEventListener('contextmenu', (e) => {
            e.preventDefault();
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            if (mx < featureW) {
                // Remove nearest point in feature space
                let bestI = -1, bestD = Infinity;
                points.forEach((p, i) => {
                    const d = Math.hypot(mx - featureTransform.toScreenX(p.x), my - featureTransform.toScreenY(p.y));
                    if (d < bestD) { bestD = d; bestI = i; }
                });
                if (bestI >= 0 && bestD < 15) {
                    points.splice(bestI, 1);
                }
            }
        });

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;

            // Tooltip on tree nodes
            if (mx > treeAreaX && tree) {
                function findNode(node) {
                    if (!node) return null;
                    const nodeW = node.isLeaf ? 56 : 80;
                    const nodeH = node.isLeaf ? 36 : 28;
                    if (mx >= node.screenX - nodeW / 2 && mx <= node.screenX + nodeW / 2 &&
                        my >= node.screenY - nodeH / 2 && my <= node.screenY + nodeH / 2) {
                        return node;
                    }
                    if (!node.isLeaf) return findNode(node.left) || findNode(node.right);
                    return null;
                }
                const hovered = findNode(tree);
                if (hovered) {
                    const impLabel = criterion === 'gini' ? 'Gini' : 'H';
                    tooltip.show(e.clientX, e.clientY,
                        hovered.isLeaf ? `Leaf (Class ${hovered.majorityClass})` : 'Split Node',
                        `${impLabel} = ${hovered.impurity.toFixed(4)}, \\; n = ${hovered.samples}`
                    );
                } else {
                    tooltip.hide();
                }
            } else {
                tooltip.hide();
            }
        });

        canvas.addEventListener('mouseleave', () => {
            tooltip.hide();
        });

        // ---- Controls ----
        const sec1 = ui.section('Tree Parameters');
        sec1.appendChild(ui.slider('Max Depth', {
            min: 1, max: 10, value: maxDepth, step: 1,
            onChange: v => { maxDepth = v; if (tree) train(); }
        }));
        sec1.appendChild(ui.select('Criterion', {
            options: [
                { value: 'gini', label: 'Gini Impurity' },
                { value: 'entropy', label: 'Entropy' }
            ],
            value: criterion,
            onChange: v => { criterion = v; if (tree) train(); }
        }));
        sec1.appendChild(ui.slider('Min Samples Split', {
            min: 2, max: 20, value: minSamplesSplit, step: 1,
            onChange: v => { minSamplesSplit = v; if (tree) train(); }
        }));
        controls.appendChild(sec1);

        const sec2 = ui.section('Dataset');
        sec2.appendChild(ui.select('Preset', {
            options: ['blobs', 'moons', 'circles', 'spiral'],
            value: datasetType,
            onChange: v => {
                datasetType = v;
                loadDataset(v);
            }
        }));
        controls.appendChild(sec2);

        const sec3 = ui.section('Actions');
        sec3.appendChild(ui.buttonGroup([
            ui.button('Train', { onClick: () => train(), variant: 'default' }),
            ui.button('Clear', { onClick: () => { points = []; tree = null; selectedNode = null; } })
        ]));
        const hint = document.createElement('p');
        hint.style.cssText = 'font-size:10px;color:#55557a;margin:8px 0 0;line-height:1.4;';
        hint.innerHTML = 'Click feature space to add points<br>Shift+click to classify with animation<br>Click tree nodes to inspect<br>Right-click to remove points';
        sec3.appendChild(hint);
        controls.appendChild(sec3);

        // ---- Dataset loading ----
        function loadDataset(type) {
            switch (type) {
                case 'blobs': points = data.blobs(35); break;
                case 'moons': points = data.moons(50, 0.15); break;
                case 'circles': points = data.circles(50, 0.1); break;
                case 'spiral': points = data.spiral(40, 3, 0.3); break;
                default: points = data.blobs(35);
            }
            tree = null;
            selectedNode = null;
        }

        // ---- Math Panel ----
        mathPanel.appendChild(ui.mathBlock(
            'Entropy',
            'H(S) = -\\sum_{c=1}^{C} p_c \\log_2(p_c)',
            'Measures disorder in a set. Maximum when all classes are equally likely (H=log₂C), zero when all samples belong to one class.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Gini Impurity',
            'G(S) = 1 - \\sum_{c=1}^{C} p_c^2',
            'Probability that a randomly chosen sample would be misclassified if labeled by randomly picking a label from the distribution.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Information Gain',
            'IG(S, A) = H(S) - \\sum_{v \\in \\text{vals}(A)} \\frac{|S_v|}{|S|} H(S_v)',
            'The reduction in entropy (or Gini) after splitting on feature A. The tree greedily picks the split with highest IG.'
        ));
        mathPanel.appendChild(ui.mathBlock(
            'Split Criterion',
            '(f^*, t^*) = \\arg\\max_{f, t} \\; IG\\bigl(S, \\, [x_f \\leq t]\\bigr)',
            'At each node, try all features f and thresholds t, pick the one that maximizes information gain.'
        ));

        // ---- Info Panel ----
        info.appendChild(ui.info(
            '<strong>Decision Trees</strong> recursively partition the feature space with axis-aligned splits, creating a tree of if-then rules that is easy to interpret.',
            [
                {
                    title: 'Greedy Splitting',
                    content: 'The tree is built top-down by choosing the best split at each node. This is greedy — it does not guarantee a globally optimal tree, but is efficient and usually produces good results.'
                },
                {
                    title: 'Overfitting & Pruning',
                    list: [
                        'A fully grown tree perfectly fits training data but generalizes poorly',
                        '<strong>Pre-pruning</strong>: Limit max depth, min samples per leaf, or min info gain',
                        '<strong>Post-pruning</strong>: Grow full tree, then remove subtrees that do not improve validation accuracy',
                        'The <em>max depth</em> slider lets you see how depth affects boundary complexity'
                    ]
                },
                {
                    title: 'Gini vs Entropy',
                    list: [
                        'Both measure impurity; Gini is computationally simpler',
                        'Entropy tends to produce slightly more balanced trees',
                        'In practice, the difference is usually small'
                    ]
                },
                {
                    title: 'Ensemble Methods',
                    list: [
                        '<strong>Random Forest</strong>: Average many trees trained on random subsets (bagging)',
                        '<strong>Gradient Boosting</strong>: Sequentially train trees to correct previous errors',
                        '<strong>XGBoost / LightGBM</strong>: Optimized gradient boosting implementations',
                        'Ensembles dramatically reduce overfitting while preserving expressiveness'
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
