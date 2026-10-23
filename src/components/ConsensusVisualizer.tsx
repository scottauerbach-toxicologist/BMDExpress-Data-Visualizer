import React, { useState, useMemo, useRef } from 'react';
import { 
  Download, 
  HelpCircle, 
  Binary, 
  Settings2, 
  Plus, 
  Trash2, 
  RefreshCw, 
  Layers, 
  Grid3X3, 
  Network 
} from 'lucide-react';
import html2canvas from 'html2canvas';
import { RawRow, ColumnMapping, Species } from '../../types';
import { runConsensusClustering, ConsensusResult } from '../../services/consensusService';
import { ClusterNode, assignClusters, partitionTreeByDistance } from '../../services/clusteringService';

const CELL_SIZE = 36;
const DENDRO_SIZE = 80;
const LABEL_WIDTH = 200;
const SUBSET_CELL_SIZE = 40;
const SUBSET_DENDRO_HEIGHT = 160;

interface ConsensusVisualizerProps {
  rawData: RawRow[];
  mappings: ColumnMapping;
  selectedSpecies: Species;
  fcThreshold: number;
  monochromeMode: boolean;
  distanceMetric: 'pearson' | 'euclidean';
}

const CATEGORICAL_COLORS = [
  'bg-indigo-100 text-indigo-700 border-indigo-200',
  'bg-pink-100 text-pink-700 border-pink-200',
  'bg-emerald-100 text-emerald-700 border-emerald-200',
  'bg-amber-100 text-amber-700 border-amber-200',
  'bg-purple-100 text-purple-700 border-purple-200',
  'bg-rose-100 text-rose-700 border-rose-200',
  'bg-cyan-100 text-cyan-700 border-cyan-200',
  'bg-lime-100 text-lime-700 border-lime-200',
  'bg-orange-100 text-orange-700 border-orange-200',
  'bg-blue-100 text-blue-700 border-blue-200'
];

const CLUSTER_HEX_COLORS = [
  '#6366f1', // Indigo 500
  '#ec4899', // Pink 500
  '#10b981', // Emerald 500
  '#f59e0b', // Amber 500
  '#8b5cf6', // Purple 500
  '#f43f5e', // Rose 500
  '#06b6d4', // Cyan 500
  '#84cc16', // Lime 500
  '#f97316', // Orange 500
  '#3b82f6', // Blue 500
];

const getClusterHexColor = (clusterId: number, monochrome: boolean) => {
  if (monochrome) return '#475569'; // Slate-600
  return CLUSTER_HEX_COLORS[clusterId % CLUSTER_HEX_COLORS.length];
};

const getClusterTextColor = (clusterId: number, monochrome: boolean) => {
  if (monochrome) return 'text-slate-600';
  const textColors = [
    'text-indigo-600',
    'text-pink-600',
    'text-emerald-600',
    'text-amber-600',
    'text-purple-600',
    'text-rose-600',
    'text-cyan-600',
    'text-lime-600',
    'text-orange-600',
    'text-blue-600',
  ];
  return textColors[clusterId % textColors.length];
};

const getTreeOrderedExperiments = (tree: ClusterNode, experiments: string[]): string[] => {
  const ordered: string[] = [];
  const traverse = (n: ClusterNode) => {
    if (!n.left && !n.right) {
      ordered.push(experiments[n.indices[0]]);
    } else {
      if (n.left) traverse(n.left);
      if (n.right) traverse(n.right);
    }
  };
  traverse(tree);
  return ordered;
};

export const ConsensusVisualizer: React.FC<ConsensusVisualizerProps> = ({
  rawData,
  mappings,
  selectedSpecies,
  fcThreshold,
  monochromeMode,
  distanceMetric
}) => {
  // Label name size customization
  const [labelFontSize, setLabelFontSize] = useState<number>(10);
  const [dendrogramSpacingX, setDendrogramSpacingX] = useState<number>(12);
  const [dendrogramSpacingY, setDendrogramSpacingY] = useState<number>(12);
  const [showCutLine, setShowCutLine] = useState<boolean>(true);
  const [coloringThreshold, setColoringThreshold] = useState<number>(1.0);
  const [forceBlackDendroAndLabels, setForceBlackDendroAndLabels] = useState<boolean>(false);

  // Subset trees state and refs
  const [selectedSubsetSize, setSelectedSubsetSize] = useState<number | null>(null);
  const [isDownloadingAll, setIsDownloadingAll] = useState<boolean>(false);
  const currentTreeRef = useRef<HTMLDivElement>(null);
  const subsetTreeContainerRef = useRef<HTMLDivElement>(null);

  // DOM elements references for download captures
  const heatmapRef = useRef<HTMLDivElement>(null);
  const ledgerRef = useRef<HTMLDivElement>(null);
  const detailsRef = useRef<HTMLDivElement>(null);

  // Helper to download any DOM element as PNG
  const downloadElementAsPNG = async (element: HTMLElement | null, filename: string) => {
    if (!element) return;
    try {
      // Find the scrollable inner elements
      const scrollableElements = element.querySelectorAll('.overflow-auto, .overflow-y-auto, .overflow-x-auto, .custom-scrollbar');
      const originalStyles: { el: HTMLElement; maxHeight: string; maxWidth: string; width: string; height: string; overflow: string; overflowX: string; overflowY: string }[] = [];

      // Save and modify the main container style to ensure it expands naturally for html2canvas
      const originalElementStyle = {
        height: element.style.height,
        maxHeight: element.style.maxHeight,
        overflow: element.style.overflow,
        width: element.style.width,
        maxWidth: element.style.maxWidth
      };
      
      element.style.height = 'auto';
      element.style.maxHeight = 'none';
      element.style.overflow = 'visible';
      element.style.width = 'auto';
      element.style.maxWidth = 'none';

      scrollableElements.forEach((el) => {
        const htmlEl = el as HTMLElement;
        originalStyles.push({
          el: htmlEl,
          maxHeight: htmlEl.style.maxHeight,
          maxWidth: htmlEl.style.maxWidth,
          width: htmlEl.style.width,
          height: htmlEl.style.height,
          overflow: htmlEl.style.overflow,
          overflowX: htmlEl.style.overflowX,
          overflowY: htmlEl.style.overflowY
        });
        // Force fully expanded height, width and overflow so html2canvas captures everything
        htmlEl.style.maxHeight = 'none';
        htmlEl.style.maxWidth = 'none';
        htmlEl.style.width = 'auto';
        htmlEl.style.height = 'auto';
        htmlEl.style.overflow = 'visible';
        htmlEl.style.overflowX = 'visible';
        htmlEl.style.overflowY = 'visible';
      });

      // Brief pause to allow browser styles to recalculate and paint
      await new Promise(resolve => setTimeout(resolve, 150));

      const canvas = await html2canvas(element, {
        backgroundColor: '#ffffff',
        scale: 4, // 4x resolution (High-DPI 300+ DPI equivalent) for pristine, ultra-crisp vector-like details
        logging: false,
        useCORS: true,
        allowTaint: true
      });

      // Restore original scroll styles
      originalStyles.forEach(({ el, maxHeight, maxWidth, width, height, overflow, overflowX, overflowY }) => {
        el.style.maxHeight = maxHeight;
        el.style.maxWidth = maxWidth;
        el.style.width = width;
        el.style.height = height;
        el.style.overflow = overflow;
        el.style.overflowX = overflowX;
        el.style.overflowY = overflowY;
      });

      // Restore main container style
      element.style.height = originalElementStyle.height;
      element.style.maxHeight = originalElementStyle.maxHeight;
      element.style.overflow = originalElementStyle.overflow;
      element.style.width = originalElementStyle.width;
      element.style.maxWidth = originalElementStyle.maxWidth;

      const dataUrl = canvas.toDataURL('image/png');
      const link = document.createElement('a');
      link.href = dataUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (err) {
      console.error('Failed to export image:', err);
    }
  };

  // Configurable subsets of features (max 5)
  const [subsetSizes, setSubsetSizes] = useState<number[]>([10, 25, 50, 100, 200]);
  const [newSizeInput, setNewSizeInput] = useState<string>('');
  
  // Custom datasource for consensus matrix
  const [consensusSource, setConsensusSource] = useState<'Global_Rank' | 'Global_Value' | 'Reoccurring_Rank' | 'Reoccurring_Value'>('Global_Rank');

  // Biological substrate metric
  const [substrateMetric, setSubstrateMetric] = useState<'Merged' | 'FC' | 'BMD'>('Merged');

  // Slider for tree cutting in consensus heatmap (0% to 100% of maximum distance)
  const [treeCutPercent, setTreeCutPercent] = useState<number>(30);

  // Hover states for the heatmap
  const [hoveredCell, setHoveredCell] = useState<{
    row: string;
    col: string;
    freq: number;
    x: number;
    y: number;
  } | null>(null);

  // Trigger recalculation on state change
  const consensusResult = useMemo(() => {
    if (rawData.length === 0 || !mappings.experiment || !mappings.gene) return null;
    return runConsensusClustering(rawData, {
      subsets: subsetSizes,
      mappings,
      species: selectedSpecies,
      fcThreshold,
      metric: distanceMetric,
      matrixType: consensusSource,
      substrateMetric
    });
  }, [rawData, subsetSizes, mappings, selectedSpecies, fcThreshold, distanceMetric, consensusSource, substrateMetric]);

  // Compute actual height and assign clusters to tree
  const { cutHeight, totalClusters } = useMemo(() => {
    const tree = consensusResult?.frequencyClusterTree;
    if (!tree) return { cutHeight: 0, totalClusters: 0 };
    const maxD = tree.distance;
    const height = (treeCutPercent / 100) * maxD;
    const k = assignClusters(tree, height);
    return { cutHeight: height, totalClusters: k };
  }, [consensusResult, treeCutPercent]);

  // Sync selected subset size when consensusResult or subsetDetails changes
  React.useEffect(() => {
    if (consensusResult?.subsetDetails && consensusResult.subsetDetails.length > 0) {
      const details = consensusResult.subsetDetails;
      if (selectedSubsetSize === null || !details.some(d => d.subsetSize === selectedSubsetSize)) {
        setSelectedSubsetSize(details[0].subsetSize);
      }
    }
  }, [consensusResult, selectedSubsetSize]);

  // Find the selected subset detail
  const selectedDetail = useMemo(() => {
    if (!consensusResult?.subsetDetails) return null;
    return consensusResult.subsetDetails.find(d => d.subsetSize === selectedSubsetSize) || null;
  }, [consensusResult, selectedSubsetSize]);

  // Find ordered leaves of the selected subset tree
  const orderedSubsetLeaves = useMemo(() => {
    if (!selectedDetail?.tree || !consensusResult) return [];
    
    // Partition the tree into EXACTLY targetClusters to guarantee color and branch alignment perfectly!
    partitionTreeByDistance(selectedDetail.tree, selectedDetail.targetClusters);
    
    return getTreeOrderedExperiments(selectedDetail.tree, consensusResult.experiments);
  }, [selectedDetail, consensusResult]);

  // Download all subset trees as individual files sequentially by cycling selection
  const downloadAllSubsetTrees = async () => {
    if (!consensusResult?.subsetDetails || consensusResult.subsetDetails.length === 0) return;
    const originalSize = selectedSubsetSize;
    setIsDownloadingAll(true);
    try {
      for (const detail of consensusResult.subsetDetails) {
        if (!detail.tree) continue;
        
        // Select this subset size programmatically
        setSelectedSubsetSize(detail.subsetSize);
        
        // Wait 500ms for React state to apply, component to re-render, and style calculations to settle
        await new Promise(resolve => setTimeout(resolve, 500));
        
        // Capture the active visible tree container
        const el = currentTreeRef.current;
        if (el) {
          await downloadElementAsPNG(el, `expression_tree_top_${detail.subsetSize}_features.png`);
        }
        
        // Wait an additional 300ms to allow browser to handle the file download trigger safely
        await new Promise(resolve => setTimeout(resolve, 300));
      }
    } catch (err) {
      console.error('Failed to download all subset trees:', err);
    } finally {
      // Restore original selection state
      if (originalSize !== null) {
        setSelectedSubsetSize(originalSize);
      }
      setIsDownloadingAll(false);
    }
  };

  // Handle adding a new subset size
  const handleAddSubset = () => {
    const val = parseInt(newSizeInput);
    if (Number.isNaN(val) || val <= 0) return;
    if (subsetSizes.includes(val)) return;
    if (subsetSizes.length >= 5) {
      alert("Maximum of 5 subsets can be run simultaneously.");
      return;
    }
    setSubsetSizes(prev => [...prev, val].sort((a, b) => a - b));
    setNewSizeInput('');
  };

  // Handle removing a subset size
  const handleRemoveSubset = (size: number) => {
    if (subsetSizes.length <= 1) {
      alert("At least one subset must be configured.");
      return;
    }
    setSubsetSizes(prev => prev.filter(s => s !== size));
  };

  // Dendrogram drawing helper (symmetric, for experiments)
  const renderDendrogram = (
    node: ClusterNode,
    orientation: 'left' | 'top',
    maxDistance: number,
    totalLeaves: number
  ) => {
    // We can always render! If maxDistance is 0, we'll synthesize distances based on node depth to show tree topology beautifully.
    const getSyntheticDistance = (n: ClusterNode): number => {
      if (!n.left || !n.right) return 0;
      return Math.max(getSyntheticDistance(n.left), getSyntheticDistance(n.right)) + 1;
    };

    const useSynthetic = maxDistance === 0;
    const treeMaxDistance = useSynthetic ? getSyntheticDistance(node) : maxDistance;
    const safeMaxDistance = treeMaxDistance === 0 ? 1 : treeMaxDistance;

    const getNodeDistance = (n: ClusterNode): number => {
      if (!useSynthetic) return n.distance;
      return getSyntheticDistance(n);
    };

    const paths: React.ReactNode[] = [];

    const traverse = (n: ClusterNode) => {
      if (!n.left || !n.right) return;

      const leftPos = n.left.leafPosition ?? 0;
      const rightPos = n.right.leafPosition ?? 0;
      const currentPos = n.leafPosition ?? 0;

      const leftDist = safeMaxDistance - getNodeDistance(n.left);
      const rightDist = safeMaxDistance - getNodeDistance(n.right);
      const currentDist = safeMaxDistance - getNodeDistance(n);

      // Color based on active cluster split at current cutHeight
      let strokeColor = monochromeMode ? '#64748b' : '#94a3b8';
      let strokeWidth = 1.5;
      let opacity = 0.6;

      if (n.clusterId !== undefined) {
        strokeColor = getClusterHexColor(n.clusterId, monochromeMode);
        strokeWidth = 2.2;
        opacity = 0.95;
      }

      if (forceBlackDendroAndLabels) {
        strokeColor = '#000000';
        strokeWidth = 1.5;
        opacity = 1.0;
      }

      if (orientation === 'left') {
        // Horizontal dendrogram (left side)
        const yLeft = leftPos * CELL_SIZE + CELL_SIZE / 2;
        const yRight = rightPos * CELL_SIZE + CELL_SIZE / 2;
        const yCurrent = currentPos * CELL_SIZE + CELL_SIZE / 2;

        const xLeft = (leftDist / safeMaxDistance) * DENDRO_SIZE;
        const xRight = (rightDist / safeMaxDistance) * DENDRO_SIZE;
        const xCurrent = (currentDist / safeMaxDistance) * DENDRO_SIZE;

        paths.push(
          <path
            key={`h-${n.id}`}
            d={`M ${xLeft} ${yLeft} L ${xCurrent} ${yLeft} L ${xCurrent} ${yRight} L ${xRight} ${yRight}`}
            fill="none"
            stroke={strokeColor}
            strokeWidth={strokeWidth}
            opacity={opacity}
          />
        );
      } else {
        // Vertical dendrogram (top side)
        const xLeft = leftPos * CELL_SIZE + CELL_SIZE / 2;
        const xRight = rightPos * CELL_SIZE + CELL_SIZE / 2;
        const xCurrent = currentPos * CELL_SIZE + CELL_SIZE / 2;

        const yLeft = (leftDist / safeMaxDistance) * DENDRO_SIZE;
        const yRight = (rightDist / safeMaxDistance) * DENDRO_SIZE;
        const yCurrent = (currentDist / safeMaxDistance) * DENDRO_SIZE;

        paths.push(
          <path
            key={`v-${n.id}`}
            d={`M ${xLeft} ${yLeft} L ${xLeft} ${yCurrent} L ${xRight} ${yCurrent} L ${xRight} ${yRight}`}
            fill="none"
            stroke={strokeColor}
            strokeWidth={strokeWidth}
            opacity={opacity}
          />
        );
      }

      traverse(n.left);
      traverse(n.right);
    };

    traverse(node);

    const y_cut = ((safeMaxDistance - cutHeight) / safeMaxDistance) * DENDRO_SIZE;
    const x_cut = ((safeMaxDistance - cutHeight) / safeMaxDistance) * DENDRO_SIZE;

    return (
      <svg
        width={orientation === 'left' ? DENDRO_SIZE : totalLeaves * CELL_SIZE}
        height={orientation === 'left' ? totalLeaves * CELL_SIZE : DENDRO_SIZE}
        className="overflow-visible"
      >
        {paths}
        {orientation === 'left' && showCutLine && cutHeight > 0 && cutHeight < safeMaxDistance && (
          <line
            x1={x_cut}
            y1={0}
            x2={x_cut}
            y2={totalLeaves * CELL_SIZE}
            stroke="#f43f5e"
            strokeWidth={2}
            strokeDasharray="4 3"
            opacity={0.9}
          />
        )}
        {orientation === 'top' && showCutLine && cutHeight > 0 && cutHeight < safeMaxDistance && (
          <line
            x1={0}
            y1={y_cut}
            x2={totalLeaves * CELL_SIZE}
            y2={y_cut}
            stroke="#f43f5e"
            strokeWidth={2}
            strokeDasharray="4 3"
            opacity={0.9}
          />
        )}
      </svg>
    );
  };

  const renderSubsetDendrogram = (
    node: ClusterNode,
    maxDistance: number,
    totalLeaves: number,
    cutHeight: number,
    cellSize: number,
    dendroHeight: number
  ) => {
    // We can always render! If maxDistance is 0, we'll synthesize distances based on node depth to show tree topology beautifully.
    const getSyntheticDistance = (n: ClusterNode): number => {
      if (!n.left || !n.right) return 0;
      return Math.max(getSyntheticDistance(n.left), getSyntheticDistance(n.right)) + 1;
    };

    const useSynthetic = maxDistance === 0;
    const treeMaxDistance = useSynthetic ? getSyntheticDistance(node) : maxDistance;
    const safeMaxDistance = treeMaxDistance === 0 ? 1 : treeMaxDistance;

    const getNodeDistance = (n: ClusterNode): number => {
      if (!useSynthetic) return n.distance;
      return getSyntheticDistance(n);
    };

    const paths: React.ReactNode[] = [];

    const traverse = (n: ClusterNode) => {
      if (!n.left || !n.right) return;

      const leftPos = n.left.leafPosition ?? 0;
      const rightPos = n.right.leafPosition ?? 0;
      const currentPos = n.leafPosition ?? 0;

      const leftDist = safeMaxDistance - getNodeDistance(n.left);
      const rightDist = safeMaxDistance - getNodeDistance(n.right);
      const currentDist = safeMaxDistance - getNodeDistance(n);

      // Color based on active cluster split at subset's cutHeight
      let strokeColor = monochromeMode ? '#64748b' : '#94a3b8';
      let strokeWidth = 1.5;
      let opacity = 0.6;

      if (n.clusterId !== undefined) {
        strokeColor = getClusterHexColor(n.clusterId, monochromeMode);
        strokeWidth = 2.2;
        opacity = 0.95;
      }

      if (forceBlackDendroAndLabels) {
        strokeColor = '#000000';
        strokeWidth = 1.5;
        opacity = 1.0;
      }

      // Vertical dendrogram (leaves at bottom, root at top)
      const xLeft = leftPos * cellSize + cellSize / 2;
      const xRight = rightPos * cellSize + cellSize / 2;
      const xCurrent = currentPos * cellSize + cellSize / 2;

      const yLeft = (leftDist / safeMaxDistance) * dendroHeight;
      const yRight = (rightDist / safeMaxDistance) * dendroHeight;
      const yCurrent = (currentDist / safeMaxDistance) * dendroHeight;

      paths.push(
        <path
          key={`sub-v-${n.id}`}
          d={`M ${xLeft} ${yLeft} L ${xLeft} ${yCurrent} L ${xRight} ${yCurrent} L ${xRight} ${yRight}`}
          fill="none"
          stroke={strokeColor}
          strokeWidth={strokeWidth}
          opacity={opacity}
        />
      );

      traverse(n.left);
      traverse(n.right);
    };

    traverse(node);

    const y_cut = ((safeMaxDistance - cutHeight) / safeMaxDistance) * dendroHeight;

    return (
      <svg
        width={totalLeaves * cellSize}
        height={dendroHeight}
        className="overflow-visible"
      >
        {paths}
        {showCutLine && cutHeight > 0 && cutHeight < safeMaxDistance && (
          <line
            x1={0}
            y1={y_cut}
            x2={totalLeaves * cellSize}
            y2={y_cut}
            stroke="#f43f5e"
            strokeWidth={2}
            strokeDasharray="4 3"
            opacity={0.9}
          />
        )}
      </svg>
    );
  };

  // Color selection for cells based on co-clustering count (0 up to number of subsets)
  const getCellFill = (freq: number, total: number) => {
    if (freq === 0) return '#f8fafc';
    const baseRatio = freq / total;
    const ratio = Math.min(1.0, Math.max(0.0, baseRatio / coloringThreshold));

    if (monochromeMode) {
      if (ratio <= 0.2) return '#e2e8f0';
      if (ratio <= 0.4) return '#cbd5e1';
      if (ratio <= 0.6) return '#94a3b8';
      if (ratio <= 0.8) return '#475569';
      return '#0f172a';
    } else {
      if (ratio <= 0.2) return '#e0e7ff'; // Indigo-100
      if (ratio <= 0.4) return '#c7d2fe'; // Indigo-200
      if (ratio <= 0.6) return '#818cf8'; // Indigo-400
      if (ratio <= 0.8) return '#4f46e5'; // Indigo-600
      return '#312e81'; // Indigo-900 (Consistent clustering!)
    }
  };

  // Export consensus table as CSV
  const exportGroupingToCSV = () => {
    if (!consensusResult) return;
    const headers = ['Experiment/Chemical', ...subsetSizes.map(s => `Top_${s}_Cluster`)];
    const csvRows = [headers.join(',')];

    consensusResult.experiments.forEach(exp => {
      const row = [
        `"${exp}"`,
        ...consensusResult.groupingMatrix[exp].map(id => id !== -1 ? `"Cluster_${id}"` : '"Singleton"')
      ];
      csvRows.push(row.join(','));
    });

    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `consensus_grouping_matrix.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Export frequency matrix as CSV
  const exportFrequencyToCSV = () => {
    if (!consensusResult) return;
    const sortedExps = consensusResult.orderedExperiments;
    const headers = ['Experiment/Chemical', ...sortedExps];
    const csvRows = [headers.join(',')];

    sortedExps.forEach(expA => {
      const row = [
        `"${expA}"`,
        ...sortedExps.map(expB => consensusResult.frequencyMatrix[expA][expB])
      ];
      csvRows.push(row.join(','));
    });

    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `co_clustering_frequency_matrix.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-10">
      {/* 1. Configuration & Parameter Panel */}
      <div className="bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm space-y-6">
        <div className="flex flex-col lg:flex-row justify-between items-start lg:items-center gap-6">
          <div>
            <h3 className="text-sm font-black text-slate-800 uppercase tracking-wider mb-1">
              Consensus & Co-Clustering Analysis Setup
            </h3>
            <p className="text-xs text-slate-400 font-bold uppercase tracking-wider">
              Perform hierarchical tree clustering on multiple feature subsets and track co-clustering frequencies
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <button
              onClick={exportGroupingToCSV}
              className="bg-indigo-600 text-white px-5 py-3 rounded-2xl hover:bg-indigo-700 transition-all shadow-md active:scale-95 flex items-center gap-2 text-xs font-black uppercase tracking-wider"
            >
              <Download className="w-4 h-4" />
              Group Matrix CSV
            </button>
            <button
              onClick={exportFrequencyToCSV}
              className="bg-purple-600 text-white px-5 py-3 rounded-2xl hover:bg-purple-700 transition-all shadow-md active:scale-95 flex items-center gap-2 text-xs font-black uppercase tracking-wider"
            >
              <Download className="w-4 h-4" />
              Freq Matrix CSV
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8 border-t border-slate-100 pt-6">
          {/* Subsets Controller */}
          <div className="space-y-4">
            <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">
              Configured Feature Subsets (Max 5)
            </label>
            <div className="flex flex-wrap gap-2.5 items-center">
              {subsetSizes.map(size => (
                <div 
                  key={size} 
                  className="flex items-center gap-1.5 bg-slate-50 border border-slate-200 pl-3.5 pr-2 py-2 rounded-xl text-xs font-black text-slate-700"
                >
                  <span>{size} Features</span>
                  <button 
                    onClick={() => handleRemoveSubset(size)}
                    className="p-1 hover:bg-rose-50 hover:text-rose-600 rounded-lg text-slate-400 transition-colors"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
              {subsetSizes.length < 5 && (
                <div className="flex items-center gap-1.5 pl-1.5">
                  <input
                    type="number"
                    placeholder="New size..."
                    value={newSizeInput}
                    onChange={e => setNewSizeInput(e.target.value)}
                    className="w-24 bg-slate-50 border border-slate-200 rounded-xl px-3 py-2 text-xs font-black text-slate-700 outline-none focus:ring-2 focus:ring-indigo-100 focus:border-indigo-400"
                  />
                  <button
                    onClick={handleAddSubset}
                    className="p-2 bg-indigo-50 border border-indigo-200 hover:bg-indigo-600 hover:text-white rounded-xl text-indigo-600 transition-all active:scale-95"
                  >
                    <Plus className="w-4 h-4" />
                  </button>
                </div>
              )}
            </div>
            <p className="text-[10px] text-slate-400 leading-normal">
              For each configured top size, the engine isolates the top N biomarkers per chemical/experiment, clusters the chemicals, and records pairs that cluster together.
            </p>
          </div>

          {/* Biological Substrate Metric Selector */}
          <div className="space-y-4">
            <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">
              Biological Substrate Metric
            </label>
            <div className="grid grid-cols-1 gap-2.5">
              {[
                { id: 'Merged', label: 'Merged (FC & BMD)', desc: 'Combine ranks or values for a comprehensive multi-omics response profile' },
                { id: 'FC', label: 'Fold Change (FC) Only', desc: 'Isolate transcriptional expression fold change response potency' },
                { id: 'BMD', label: 'Benchmark Dose (BMD) Only', desc: 'Isolate transcriptional dose response potency (1/BMD)' }
              ].map(opt => (
                <button
                  key={opt.id}
                  onClick={() => setSubstrateMetric(opt.id as any)}
                  className={`px-4 py-3 rounded-2xl border text-left transition-all ${
                    substrateMetric === opt.id
                      ? 'bg-indigo-50 border-indigo-300 text-indigo-700 shadow-sm'
                      : 'bg-slate-50/50 border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <div className="text-xs font-black">{opt.label}</div>
                  <div className="text-[9px] text-slate-400 font-medium mt-0.5 leading-tight">{opt.desc}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Source Data Matrix Selector */}
          <div className="space-y-4">
            <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">
              Consensus Input Matrix Scope
            </label>
            <div className="grid grid-cols-1 gap-2.5">
              {[
                { id: 'Global_Rank', label: 'Global Rank', desc: 'Rank profiles across all genes' },
                { id: 'Global_Value', label: 'Global Value', desc: 'Raw direction-adjusted values' },
                { id: 'Reoccurring_Rank', label: 'Reoccurring Rank', desc: 'Rank of genes with multi-chemical frequency' },
                { id: 'Reoccurring_Value', label: 'Reoccurring Value', desc: 'Values of genes with multi-chemical frequency' }
              ].map(opt => (
                <button
                  key={opt.id}
                  onClick={() => setConsensusSource(opt.id as any)}
                  className={`px-3 py-2 rounded-2xl border text-left transition-all flex flex-col justify-between ${
                    consensusSource === opt.id
                      ? 'bg-purple-50 border-purple-300 text-purple-700 shadow-sm'
                      : 'bg-slate-50/50 border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <div className="text-xs font-black leading-tight">{opt.label}</div>
                  <div className="text-[9px] text-slate-400 font-medium mt-0.5 leading-tight">{opt.desc}</div>
                </button>
              ))}
            </div>
          </div>

          {/* Label & Visual Customization */}
          <div className="space-y-4">
            <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">
              Label & Font Customization
            </label>
            <div className="bg-slate-50 border border-slate-200/60 rounded-3xl p-5 space-y-4">
              <div className="space-y-2">
                <div className="flex justify-between text-[10px] font-black uppercase text-slate-500">
                  <span>Label Font Size</span>
                  <span className="text-indigo-600 font-mono font-bold">{labelFontSize}px</span>
                </div>
                <input
                  type="range"
                  min="6"
                  max="16"
                  value={labelFontSize}
                  onChange={(e) => setLabelFontSize(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer h-1.5 bg-slate-200 rounded-lg appearance-none"
                />
                <div className="flex justify-between text-[8px] font-bold text-slate-400">
                  <span>6px (Dense)</span>
                  <span>16px (Large)</span>
                </div>
              </div>
              <div className="space-y-2 pt-3 border-t border-slate-200/60">
                <div className="flex justify-between text-[10px] font-black uppercase text-slate-500">
                  <span>X-Axis Spacing (Top)</span>
                  <span className="text-indigo-600 font-mono font-bold">{dendrogramSpacingX}px</span>
                </div>
                <input
                  type="range"
                  min="-180"
                  max="120"
                  value={dendrogramSpacingX}
                  onChange={(e) => setDendrogramSpacingX(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer h-1.5 bg-slate-200 rounded-lg appearance-none"
                />
                <div className="flex justify-between text-[8px] font-bold text-slate-400">
                  <span>-180px (Ultra Close)</span>
                  <span>120px (Far)</span>
                </div>
              </div>

              <div className="space-y-2 pt-3 border-t border-slate-200/60">
                <div className="flex justify-between text-[10px] font-black uppercase text-slate-500">
                  <span>Y-Axis Spacing (Left)</span>
                  <span className="text-indigo-600 font-mono font-bold">{dendrogramSpacingY}px</span>
                </div>
                <input
                  type="range"
                  min="-180"
                  max="120"
                  value={dendrogramSpacingY}
                  onChange={(e) => setDendrogramSpacingY(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer h-1.5 bg-slate-200 rounded-lg appearance-none"
                />
                <div className="flex justify-between text-[8px] font-bold text-slate-400">
                  <span>-180px (Ultra Close)</span>
                  <span>120px (Far)</span>
                </div>
              </div>
              <div className="pt-3 border-t border-slate-200/60 flex items-center justify-between">
                <span className="text-[10px] font-black uppercase text-slate-500">Show Cut Height Line</span>
                <button
                  type="button"
                  onClick={() => setShowCutLine(!showCutLine)}
                  className={`w-10 h-6 flex items-center rounded-full p-1 cursor-pointer transition-colors duration-200 ${showCutLine ? 'bg-indigo-600' : 'bg-slate-300'}`}
                >
                  <div
                    className={`bg-white w-4 h-4 rounded-full shadow-md transform duration-200 ease-in-out ${showCutLine ? 'translate-x-4' : 'translate-x-0'}`}
                  />
                </button>
              </div>

              <div className="space-y-2 pt-3 border-t border-slate-200/60">
                <div className="flex justify-between text-[10px] font-black uppercase text-slate-500">
                  <span>Coloring Threshold</span>
                  <span className="text-indigo-600 font-mono font-bold">{Math.round(coloringThreshold * 100)}%</span>
                </div>
                <input
                  type="range"
                  min="0.10"
                  max="1.00"
                  step="0.05"
                  value={coloringThreshold}
                  onChange={(e) => setColoringThreshold(Number(e.target.value))}
                  className="w-full accent-indigo-600 cursor-pointer h-1.5 bg-slate-200 rounded-lg appearance-none"
                />
                <div className="flex justify-between text-[8px] font-bold text-slate-400">
                  <span>10% (High Saturation)</span>
                  <span>100% (Strict Frequency)</span>
                </div>
              </div>

              <div className="pt-3 border-t border-slate-200/60 flex items-center justify-between">
                <span className="text-[10px] font-black uppercase text-slate-500">Black Dendrograms & Labels</span>
                <button
                  type="button"
                  onClick={() => setForceBlackDendroAndLabels(!forceBlackDendroAndLabels)}
                  className={`w-10 h-6 flex items-center rounded-full p-1 cursor-pointer transition-colors duration-200 ${forceBlackDendroAndLabels ? 'bg-indigo-600' : 'bg-slate-300'}`}
                >
                  <div
                    className={`bg-white w-4 h-4 rounded-full shadow-md transform duration-200 ease-in-out ${forceBlackDendroAndLabels ? 'translate-x-4' : 'translate-x-0'}`}
                  />
                </button>
              </div>
              <div className="text-[10px] text-slate-400 leading-normal font-bold uppercase pt-1 border-t border-slate-200/60 flex justify-between">
                <span>Layout Width:</span>
                <span className="text-slate-600 font-mono font-bold">200px (Fixed)</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {!consensusResult ? (
        <div className="bg-white rounded-[40px] border border-slate-200 py-32 text-center">
          <Layers className="w-12 h-12 text-slate-200 mx-auto mb-6" />
          <p className="font-black text-slate-300 uppercase tracking-widest text-xs">
            Generate ranked analysis to execute consensus clustering.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-10">
          {/* 2. Co-Clustering Frequency Heatmap (Left/Center col, span 2) */}
          <div ref={heatmapRef} className="xl:col-span-2 bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm flex flex-col overflow-hidden relative">
            <div className="flex justify-between items-center mb-8 border-b border-slate-100 pb-5">
              <div>
                <h4 className="text-xs font-black uppercase text-indigo-600 tracking-wider mb-1">
                  I. Co-Clustering Consensus Heatmap
                </h4>
                <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                  Symmetric chemical matrix ordered by consensus grouping similarity
                </p>
              </div>
              <div className="flex items-center gap-3">
                <button
                  onClick={() => downloadElementAsPNG(heatmapRef.current, 'co_clustering_consensus_heatmap.png')}
                  className="bg-emerald-50 border border-emerald-200 text-emerald-700 px-3 py-1.5 rounded-xl hover:bg-emerald-600 hover:text-white transition-all shadow-sm active:scale-95 flex items-center gap-1.5 text-[9px] font-black uppercase tracking-wider"
                  data-html2canvas-ignore
                >
                  <Download className="w-3.5 h-3.5" />
                  Heatmap Image
                </button>
                <div className="flex items-center gap-1.5 text-[9px] font-black uppercase bg-slate-50 px-3.5 py-1.5 rounded-xl border border-slate-200 text-slate-400 font-mono">
                  Metric: {distanceMetric}
                </div>
              </div>
            </div>

            {/* Tree Cut Slider Control */}
            <div data-html2canvas-ignore className="bg-slate-50 border border-slate-200/60 rounded-3xl p-5 mb-6 flex flex-col md:flex-row md:items-center justify-between gap-6 shrink-0">
              <div className="space-y-1 md:max-w-xs">
                <span className="text-[10px] font-black text-rose-500 uppercase tracking-widest block">
                  Dendrogram Tree Cutting
                </span>
                <span className="text-[11px] text-slate-500 font-bold block">
                  Adjust slider to dynamically split the consensus tree branches into distinct color-coded clusters.
                </span>
              </div>
              <div className="flex-1 flex flex-col sm:flex-row items-center gap-6">
                <div className="flex-1 w-full space-y-2">
                  <div className="flex justify-between text-[10px] font-black uppercase text-slate-400">
                    <span>Cut Height Threshold</span>
                    <span className="text-rose-500 font-mono font-bold">
                      {treeCutPercent}% (Height: {cutHeight.toFixed(2)})
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="99"
                    value={treeCutPercent}
                    onChange={(e) => setTreeCutPercent(Number(e.target.value))}
                    className="w-full accent-rose-500 cursor-pointer h-1.5 bg-slate-200 rounded-lg appearance-none"
                  />
                  <div className="flex justify-between text-[8px] font-bold text-slate-400">
                    <span>0% (Singletons)</span>
                    <span>100% (Single Root)</span>
                  </div>
                </div>
                <div className="shrink-0 bg-white border border-slate-200/80 rounded-2xl px-5 py-3 text-center min-w-[110px] shadow-sm">
                  <div className="text-[9px] font-black text-slate-400 uppercase tracking-wider">
                    Clusters Identified
                  </div>
                  <div className="text-2xl font-black text-slate-800">
                    {totalClusters}
                  </div>
                </div>
              </div>
            </div>

            {/* Scrollable Heatmap Canvas */}
            <div className="overflow-auto max-h-[800px] flex-1 pb-6 custom-scrollbar">
              <div className="inline-block relative select-none">
                {/* Top Dendrogram spacer */}
                <div style={{ paddingLeft: DENDRO_SIZE + dendrogramSpacingY + LABEL_WIDTH }}>
                  {consensusResult.frequencyClusterTree && (
                    renderDendrogram(
                      consensusResult.frequencyClusterTree,
                      'top',
                      consensusResult.frequencyClusterTree.distance,
                      consensusResult.orderedExperiments.length
                    )
                  )}
                  {/* Top column labels with dynamic spacing from the dendrogram */}
                  <div className="flex h-[130px]" style={{ marginTop: `${dendrogramSpacingX}px` }}>
                    {consensusResult.orderedExperiments.map(col => (
                      <div 
                        key={`col-lbl-${col}`}
                        style={{ width: CELL_SIZE }} 
                        className="shrink-0 relative group"
                      >
                        <div 
                          className={`absolute bottom-2 left-1/2 whitespace-nowrap font-black tracking-tight uppercase ${
                            forceBlackDendroAndLabels ? 'text-black font-extrabold' : 'text-slate-500'
                          }`}
                          style={{ 
                            transform: 'rotate(-90deg)', 
                            transformOrigin: 'left center', 
                            fontSize: `${labelFontSize}px`,
                            lineHeight: '1'
                          }}
                        >
                          {col}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Symmetrical Middle section (Left Dendrogram + Row Labels + Matrix Cells) */}
                <div className="flex items-start">
                  <div className="flex items-start shrink-0">
                    {/* Left Dendrogram with customizable spacing */}
                    {consensusResult.frequencyClusterTree && (
                      <div style={{ marginRight: `${dendrogramSpacingY}px` }} className="shrink-0">
                        {renderDendrogram(
                          consensusResult.frequencyClusterTree,
                          'left',
                          consensusResult.frequencyClusterTree.distance,
                          consensusResult.orderedExperiments.length
                        )}
                      </div>
                    )}
                    {/* Row Labels */}
                    <div style={{ width: LABEL_WIDTH }} className="flex flex-col shrink-0 text-right">
                      {consensusResult.orderedExperiments.map(row => (
                        <div 
                          key={`row-lbl-${row}`}
                          style={{ height: CELL_SIZE, fontSize: `${labelFontSize}px` }} 
                          className={`flex items-center justify-end pr-3.5 font-black truncate border-r border-slate-100 bg-transparent uppercase shrink-0 text-right w-full ${
                            forceBlackDendroAndLabels ? 'text-black font-extrabold' : 'text-slate-500'
                          }`}
                        >
                          {row}
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Symmetrical Matrix Cells */}
                  <div className="shrink-0 bg-slate-100 border border-slate-200">
                    <svg 
                      width={consensusResult.orderedExperiments.length * CELL_SIZE} 
                      height={consensusResult.orderedExperiments.length * CELL_SIZE}
                    >
                      {consensusResult.orderedExperiments.map((rowExp, rowIdx) => (
                        consensusResult.orderedExperiments.map((colExp, colIdx) => {
                          const freq = consensusResult.frequencyMatrix[rowExp][colExp];
                          const total = subsetSizes.length;
                          const isSelf = rowExp === colExp;

                          return (
                            <rect
                              key={`cell-${rowExp}-${colExp}`}
                              x={colIdx * CELL_SIZE}
                              y={rowIdx * CELL_SIZE}
                              width={CELL_SIZE - 1}
                              height={CELL_SIZE - 1}
                              fill={getCellFill(freq, total)}
                              className="cursor-pointer transition-all duration-100 hover:opacity-80"
                              onMouseEnter={(e) => {
                                const rect = e.currentTarget.getBoundingClientRect();
                                const container = e.currentTarget.ownerDocument.documentElement;
                                setHoveredCell({
                                  row: rowExp,
                                  col: colExp,
                                  freq,
                                  x: rect.left + container.scrollLeft,
                                  y: rect.top + container.scrollTop - 70
                                });
                              }}
                              onMouseLeave={() => setHoveredCell(null)}
                            />
                          );
                        })
                      ))}
                    </svg>
                  </div>
                </div>
              </div>
            </div>

            {/* Custom Tooltip */}
            {hoveredCell && (
              <div 
                className="absolute z-50 bg-slate-900 text-white p-3.5 rounded-xl shadow-2xl text-[10px] space-y-1 w-64 pointer-events-none"
                style={{ 
                  left: hoveredCell.x - 300, // offset positions relative to wrapper
                  top: hoveredCell.y - 120
                }}
              >
                <div className="flex justify-between items-center border-b border-slate-800 pb-1.5 mb-1.5">
                  <span className="font-black uppercase text-indigo-400">Co-clustering Frequency</span>
                  <span className="font-mono text-emerald-400 font-bold bg-emerald-950 px-1.5 py-0.5 rounded">
                    {hoveredCell.freq} / {subsetSizes.length} Subsets
                  </span>
                </div>
                <p className="font-medium truncate"><span className="text-slate-400">Chemical A:</span> <span className="font-bold text-slate-100">{hoveredCell.row}</span></p>
                <p className="font-medium truncate"><span className="text-slate-400">Chemical B:</span> <span className="font-bold text-slate-100">{hoveredCell.col}</span></p>
                <p className="text-[9px] text-slate-500 font-medium pt-1">
                  {hoveredCell.freq === subsetSizes.length 
                    ? 'Always clustered together across all subsets!' 
                    : hoveredCell.freq === 0 
                      ? 'Never grouped into the same cluster.' 
                      : `Grouped together in ${Math.round((hoveredCell.freq / subsetSizes.length) * 100)}% of runs.`}
                </p>
              </div>
            )}

            {/* Legend */}
            <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-5">
              <span className="text-[10px] font-black text-slate-400 uppercase tracking-wider">
                Frequency Scale (Subsets)
              </span>
              <div className="flex items-center gap-2">
                {[0, 1, 2, 3, 4, 5].map((val) => {
                  if (val > subsetSizes.length) return null;
                  const ratio = val / subsetSizes.length;
                  return (
                    <div key={`legend-${val}`} className="flex items-center gap-1">
                      <div 
                        style={{ backgroundColor: getCellFill(val, subsetSizes.length) }}
                        className="w-4 h-4 rounded border border-slate-200"
                      />
                      <span className="text-[9px] font-bold font-mono text-slate-600">
                        {val} {val === subsetSizes.length ? 'Max' : ''}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* 3. Grouping Matrix Ledger & Subset details (Right col, span 1) */}
          <div className="xl:col-span-1 space-y-10">
            {/* Grouping Matrix Table */}
            <div ref={ledgerRef} className="bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm flex flex-col h-[400px] overflow-hidden relative">
              <div className="mb-4 flex justify-between items-start">
                <div>
                  <h4 className="text-xs font-black uppercase text-indigo-600 tracking-wider mb-1">
                    II. Grouping Ledger
                  </h4>
                  <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                    Cluster indices assigned to chemicals across subsets
                  </p>
                </div>
                <button
                  onClick={() => downloadElementAsPNG(ledgerRef.current, 'co_clustering_grouping_ledger.png')}
                  className="bg-indigo-50 border border-indigo-200 text-indigo-600 p-2 rounded-xl hover:bg-indigo-600 hover:text-white transition-all shadow-sm active:scale-95 flex items-center gap-1.5"
                  title="Download Ledger Image"
                  data-html2canvas-ignore
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="overflow-auto flex-1 border border-slate-100 rounded-2xl custom-scrollbar text-[11px]">
                <table className="w-full text-left border-collapse">
                  <thead className="sticky top-0 bg-slate-50 z-20">
                    <tr className="border-b border-slate-200">
                      <th className="py-3 px-4 font-black uppercase text-[9px] text-slate-400 tracking-wider">
                        Chemical
                      </th>
                      {subsetSizes.map(size => (
                        <th 
                          key={`th-size-${size}`} 
                          className="py-3 px-4 font-black uppercase text-[9px] text-slate-400 tracking-wider text-center"
                        >
                          Top {size}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {consensusResult.experiments.map(exp => (
                      <tr key={`tr-exp-${exp}`} className="hover:bg-slate-50 transition-colors">
                        <td className="py-2.5 px-4 font-bold text-slate-800 uppercase truncate max-w-[120px]">
                          {exp}
                        </td>
                        {consensusResult.groupingMatrix[exp].map((cId, idx) => {
                          const colClass = cId === -1 
                            ? 'bg-slate-50 text-slate-400 border-slate-200'
                            : CATEGORICAL_COLORS[cId % CATEGORICAL_COLORS.length];
                          
                          return (
                            <td key={`td-group-${exp}-${idx}`} className="py-2.5 px-4 text-center">
                              <span className={`inline-block px-2 py-0.5 rounded-lg border font-mono font-bold text-[9px] ${colClass}`}>
                                {cId === -1 ? 'S' : `C-${cId}`}
                              </span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-3 flex justify-between items-center text-[9px] text-slate-400 font-black uppercase tracking-wider ml-1">
                <span>C-ID: Cluster Index</span>
                <span>S: Singleton</span>
              </div>
            </div>

            {/* Rule description card & Statistics */}
            <div className="bg-slate-900 p-8 rounded-[40px] text-white space-y-5">
              <div className="flex items-center gap-3">
                <Network className="w-5 h-5 text-indigo-400" />
                <h4 className="text-xs font-black uppercase tracking-wider">
                  Cutting Threshold Rule
                </h4>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed font-medium">
                The Workbench employs a mathematical target model for tree cutting.
                For any dataset with <span className="text-indigo-300 font-bold font-mono">n</span> chemicals:
              </p>
              <div className="bg-slate-800 p-4 rounded-2xl border border-slate-700/50 flex items-center justify-center">
                <code className="text-indigo-400 font-bold font-mono text-sm">
                  Target = Round(Sqrt(n / 2))
                </code>
              </div>
              <p className="text-[10px] text-slate-400 leading-normal">
                For {consensusResult.experiments.length} loaded chemicals, the target is{' '}
                <span className="text-emerald-400 font-bold">
                  {Math.max(1, Math.round(Math.sqrt(consensusResult.experiments.length / 2)))}
                </span>{' '}
                multiple-branch clusters. Singletons (isolated single chemicals) are excluded from the multiple-branch count to isolate strong, coordinated genomic response structures.
              </p>
            </div>

            {/* Individual subset details list */}
            <div ref={detailsRef} className="bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm space-y-6 relative">
              <div className="flex justify-between items-start">
                <div>
                  <h4 className="text-xs font-black uppercase text-indigo-600 tracking-wider mb-1">
                    III. Subset Detail Breakdowns
                  </h4>
                  <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                    Clusters and members generated at each subset size
                  </p>
                </div>
                <button
                  onClick={() => downloadElementAsPNG(detailsRef.current, 'co_clustering_subset_breakdowns.png')}
                  className="bg-purple-50 border border-purple-200 text-purple-600 p-2 rounded-xl hover:bg-purple-600 hover:text-white transition-all shadow-sm active:scale-95 flex items-center gap-1.5"
                  title="Download Breakdowns Image"
                  data-html2canvas-ignore
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="space-y-6 max-h-[300px] overflow-y-auto pr-2 custom-scrollbar">
                {consensusResult.subsetDetails.map((detail, idx) => {
                  const multipleBranchClusters = (Object.entries(detail.clusters) as [string, string[]][]).filter(
                    ([_, members]) => members.length >= 2
                  );

                  return (
                    <div 
                      key={`subset-detail-${detail.subsetSize}`}
                      className="border border-slate-100 rounded-2xl p-4 space-y-3 bg-slate-50/50"
                    >
                      <div className="flex justify-between items-center">
                        <span className="text-xs font-black text-slate-700">
                          Top {detail.subsetSize} Features Run
                        </span>
                        <span className="text-[9px] font-black uppercase bg-indigo-50 px-2 py-0.5 rounded border border-indigo-100 text-indigo-600">
                          {multipleBranchClusters.length} / {detail.targetClusters} Target
                        </span>
                      </div>
                      <div className="text-[10px] text-slate-500 font-bold uppercase">
                        Cut Height: <span className="font-mono">{detail.cutHeight.toFixed(4)}</span>
                      </div>

                      {multipleBranchClusters.length === 0 ? (
                        <p className="text-[9px] text-slate-400 font-bold uppercase">
                          No multiple-branch clusters formed.
                        </p>
                      ) : (
                        <div className="space-y-2 pt-1.5 border-t border-slate-100">
                          {(Object.entries(detail.clusters) as [string, string[]][]).filter(([_, m]) => m.length >= 2).map(([cIdStr, members]) => {
                            const cId = parseInt(cIdStr);
                            const badgeClass = CATEGORICAL_COLORS[cId % CATEGORICAL_COLORS.length];
                            
                            return (
                              <div key={`subset-${idx}-c-${cId}`} className="space-y-1">
                                <div className="flex items-center gap-2">
                                  <span className={`inline-block px-1.5 py-0.5 rounded font-mono font-bold text-[8px] ${badgeClass}`}>
                                    Cluster {cId}
                                  </span>
                                  <span className="text-[8px] text-slate-400 font-bold">
                                    ({members.length} members)
                                  </span>
                                </div>
                                <div className="text-[9px] text-slate-600 pl-1">
                                  {members.join(', ')}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* 4. Substrate-Specific Subset Expression Trees */}
          <div ref={subsetTreeContainerRef} className="col-span-full bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm flex flex-col relative mt-10">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-8 border-b border-slate-100 pb-5">
              <div>
                <h4 className="text-xs font-black uppercase text-indigo-600 tracking-wider mb-1">
                  IV. Substrate-Specific Expression Trees
                </h4>
                <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                  Individual hierarchical tree projections representing each feature subset substrate run
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3" data-html2canvas-ignore>
                {/* Select Subset Dropdown */}
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-black uppercase text-slate-400">Select Subset:</span>
                  <select
                    value={selectedSubsetSize || ''}
                    onChange={(e) => setSelectedSubsetSize(Number(e.target.value))}
                    className="bg-slate-50 border border-slate-200 text-slate-700 text-[10px] font-black uppercase tracking-wider px-3 py-1.5 rounded-xl outline-none focus:ring-1 focus:ring-indigo-500 cursor-pointer"
                  >
                    {consensusResult.subsetDetails.map(detail => (
                      <option key={detail.subsetSize} value={detail.subsetSize}>
                        {detail.subsetSize} Features
                      </option>
                    ))}
                  </select>
                </div>

                {/* Download Current Tree Button */}
                <button
                  onClick={() => downloadElementAsPNG(currentTreeRef.current, `expression_tree_top_${selectedSubsetSize}_features.png`)}
                  className="bg-indigo-50 border border-indigo-200 text-indigo-700 px-3 py-1.5 rounded-xl hover:bg-indigo-600 hover:text-white transition-all shadow-sm active:scale-95 flex items-center gap-1.5 text-[9px] font-black uppercase tracking-wider"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download Current Tree
                </button>

                {/* Download All Independently Button */}
                <button
                  onClick={downloadAllSubsetTrees}
                  disabled={isDownloadingAll}
                  className="bg-purple-50 border border-purple-200 text-purple-700 px-3 py-1.5 rounded-xl hover:bg-purple-600 hover:text-white transition-all shadow-sm active:scale-95 flex items-center gap-1.5 text-[9px] font-black uppercase tracking-wider disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isDownloadingAll ? 'animate-spin' : ''}`} />
                  {isDownloadingAll ? 'Downloading...' : 'Download All Independently'}
                </button>
              </div>
            </div>

            {selectedDetail && selectedDetail.tree && (
              <div className="flex flex-col items-center">
                {/* Information Header of the selected tree */}
                <div className="text-center mb-6 max-w-xl">
                  <h5 className="text-[11px] font-black uppercase text-slate-700 tracking-wider">
                    Top {selectedDetail.subsetSize} Features Substrate Run
                  </h5>
                  <p className="text-[10px] text-slate-500 font-bold uppercase tracking-wider mt-1 leading-normal">
                    Target clusters: <span className="text-indigo-600 font-black">{selectedDetail.targetClusters}</span> (Calculated as <span className="font-mono">round(sqrt(n/2))</span>) | Formed multiple-branch clusters: <span className="text-emerald-600 font-black">{selectedDetail.multipleBranchClustersCount}</span> | Cut Height threshold: <span className="text-rose-500 font-mono font-black">{selectedDetail.cutHeight.toFixed(4)}</span>
                  </p>
                </div>

                {/* Scrollable container for the tree */}
                <div 
                  ref={currentTreeRef} 
                  className="w-full overflow-x-auto overflow-y-hidden border border-slate-100/80 rounded-[30px] bg-slate-50/40 p-10 flex flex-col items-center custom-scrollbar"
                >
                  <div className="inline-block relative">
                    {/* Render subset vertical dendrogram */}
                    <div className="flex justify-center">
                      {renderSubsetDendrogram(
                        selectedDetail.tree,
                        selectedDetail.tree.distance,
                        orderedSubsetLeaves.length,
                        selectedDetail.cutHeight,
                        SUBSET_CELL_SIZE,
                        SUBSET_DENDRO_HEIGHT
                      )}
                    </div>

                    {/* Leaf labels (Experiment Names) rotated 90deg to grow downwards */}
                    <div className="flex h-[140px] items-start pt-3 mt-4 border-t border-slate-100 relative">
                      {orderedSubsetLeaves.map(col => {
                        // Find this experiment's assigned cluster ID for this specific subset run
                        const subsetIdx = consensusResult.subsets.indexOf(selectedDetail.subsetSize);
                        const clusterId = consensusResult.groupingMatrix[col]?.[subsetIdx];
                        const isColored = clusterId !== undefined && clusterId !== -1;
                        const labelColorClass = isColored 
                          ? getClusterTextColor(clusterId, monochromeMode)
                          : 'text-slate-500';

                        return (
                          <div 
                            key={`subset-lbl-${col}`}
                            style={{ width: SUBSET_CELL_SIZE }} 
                            className="shrink-0 relative h-full flex justify-center group"
                          >
                            <div 
                              className={`absolute top-2 whitespace-nowrap font-black tracking-tight uppercase select-none transition-colors duration-200 ${labelColorClass}`}
                              style={{ 
                                transform: 'rotate(90deg)', 
                                transformOrigin: 'left center', 
                                fontSize: `${labelFontSize}px`,
                                lineHeight: '1',
                                left: '50%',
                              }}
                            >
                              {col}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
