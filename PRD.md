# NeuroViz — Interactive AI/ML Algorithm Visualizer

## Vision
A comprehensive, interactive web application providing deep, visually stunning visualizations of every major AI/ML algorithm with full mathematical detail, real-time interactivity, and educational depth.

## Tech Stack
- Vanilla JS (no build tools, open index.html directly)
- HTML5 Canvas for 2D visualizations
- KaTeX for LaTeX math rendering
- Google Fonts (Inter + JetBrains Mono)
- Dark theme with neon accent colors

## Design System
- Background: #06060f (near-black with blue tint)
- Surface: #0f1029 (dark blue-gray)
- Accent colors: Cyan #00e5ff, Magenta #ff2d78, Yellow #ffc72c, Green #00e676, Purple #b388ff
- Glassmorphism panels with backdrop-filter blur
- Neon glow effects on interactive elements
- 60fps smooth animations with easing
- Typography: Inter (UI), JetBrains Mono (math/code)

## Algorithms (24 Total)

### Neural Networks (10)
1. Perceptron — single neuron, decision boundary, activation functions
2. Multi-Layer Perceptron — real-time training, forward/backward prop animation, decision boundary
3. CNN — convolution animation, feature maps, pooling, receptive fields
4. RNN / LSTM — sequence processing, gate animations, hidden state evolution
5. Transformer — attention heatmaps, QKV decomposition, positional encoding
6. GAN — generator vs discriminator, training dynamics, sample generation
7. Autoencoder / VAE — encoding/decoding, latent space exploration
8. Graph Neural Network — message passing, neighborhood aggregation, node classification
9. Physics-Informed Neural Network — physics constraints, PDE residuals, solution fields
10. Diffusion Model — forward noising, reverse denoising, sampling process

### Classical ML (5)
11. K-Nearest Neighbors — interactive classification, distance viz, Voronoi diagrams
12. Support Vector Machine — hyperplane, margins, kernel trick in 3D
13. Decision Tree — tree building, information gain, feature space partitioning
14. K-Means Clustering — animated centroid updates, Voronoi cells, elbow method
15. PCA — 3D to 2D projection, eigenvectors, explained variance

### Computer Vision (4)
16. Convolution Operations — edge detection, blur, sharpen, custom kernels on images
17. Object Detection — anchor boxes, IoU, non-max suppression
18. Feature Visualization — Gabor filters, HOG, SIFT concepts
19. Image Segmentation — pixel classification, region growing

### Core Concepts (5)
20. Gradient Descent — 3D loss surface, optimizer comparison (SGD, Adam, RMSprop)
21. Backpropagation — computational graph, chain rule, gradient flow
22. Activation Functions — interactive graphs (ReLU, sigmoid, tanh, GELU, swish)
23. Loss Functions — MSE, cross-entropy, contrastive loss visualization
24. Regularization — L1/L2 weight penalty, dropout animation

## Interaction Model
- Click any network element → math popup with KaTeX equations
- Drag to interact (move data points, graph nodes, etc.)
- Sliders for all parameters (learning rate, K, C, epochs, etc.)
- Play/Pause/Step for algorithm animations
- Real-time training with live loss curves
- Hover tooltips everywhere
- Search across all algorithms
