# Direction-Adjusted Inverse Rank (DIAR) Analyzer

A specialized toxicogenomics and computational biology workbench designed for Multi-Dimensional Transcriptomic Analysis (MDTA). It deconvolutes complex, "stacked" datasets containing heterogeneous experimental variables (Tissue, Time, Route, Compound, Chemical) by computing composite potency and efficacy metrics, hierarchical clustering with consensus co-clustering, dynamic dendrogram visualization, and spatial dimensionality reduction.

---

## Key Features

- **Direction-Adjusted Inverse Rank (DIAR) Engine**:
  - **Efficacy Dimension**: Ranks genes based on absolute fold change magnitude ($|FC|$), with user-defined pre-filtering thresholds.
  - **Potency Dimension**: Ranks genes based on Benchmark Dose ($BMD$), where lower doses indicate higher potency.
  - **Inverse Rank Assignment**: The strongest responses receive the highest numeric ranks within the selected top $K$ features.
  - **Directional Adjustment**: Adjusts composite merged ranks by biological regulation direction (Up: $+1$, Down: $-1$).
  - **Robust Handling**: Stable handling of sorting ties and zero/missing values.

- **Interactive Heatmaps & Dendrograms**:
  - Hierarchical agglomerative clustering using UPGMA (Unweighted Pair Group Method with Arithmetic Mean).
  - Customizable distance metrics: Pearson correlation distance or Euclidean distance.
  - Independent visibility toggles for X-axis (column) and Y-axis (row) dendrograms.
  - Dynamic cell coloring threshold slider for contrast and saturation control.
  - High-resolution exports to SVG, PNG, PDF, and CSV matrices.

- **Consensus Co-Clustering**:
  - Stepwise consensus clustering across multiple feature subsets (e.g., $N \in [10, 25, 50, 100, 200]$).
  - Target cluster resolution dynamically calculated via $C = \max(1, \text{round}(\sqrt{n/2}))$.
  - Symmetric co-clustering frequency accumulation matrix ($F_{i, j}$) and consensus profile tree ordering.

- **High-Dimensional Spatial Projections (UMAP)**:
  - 2D UMAP projections for both experiment signatures and gene-level response profiles.
  - Interactive clustering, hover inspection, and outlier detection.

- **Downstream Biological Analysis**:
  - Interactive Consensus Visualizer and Grouping Ledger.
  - Gene Enrichment analysis for identifying over-represented functional pathways.
  - Radial plots, line plots, and experiment-level trajectory profiling.

---

## Tech Stack

- **Frontend**: [React 19](https://react.dev/), [TypeScript](https://www.typescriptlang.org/), [Vite](https://vitejs.dev/)
- **Data Visualization & Analytics**: [D3.js](https://d3js.org/), [umap-js](https://github.com/PAIR-code/umap-js)
- **UI & Icons**: [Tailwind CSS](https://tailwindcss.com/), [Lucide React](https://lucide.dev/), [Material UI](https://mui.com/)
- **Exporting**: [html2canvas](https://html2canvas.hertzen.com/), [jsPDF](https://github.com/parallax/jsPDF)

---

## Getting Started

### Prerequisites

- [Node.js](https://nodejs.org/) (version 18 or later recommended)
- [npm](https://www.npmjs.com/) or [yarn](https://yarnpkg.com/) or [pnpm](https://pnpm.io/)

### Installation

1. Clone or download the repository:
   ```bash
   git clone <repository-url>
   cd direction-adjusted-inverse-rank-analyzer
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the local development server:
   ```bash
   npm run dev
   ```
   Open your browser and navigate to `http://localhost:3000` (or the port specified by Vite).

### Building for Production

To build optimized static assets for production:

```bash
npm run build
```

To preview the production build locally:

```bash
npm run preview
```

---

## License

This project is open-source and available for toxicogenomics and scientific research.
