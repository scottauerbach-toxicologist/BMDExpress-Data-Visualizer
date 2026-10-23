import React, { useState, useMemo, useRef, useEffect } from 'react';
import { Autocomplete, TextField, Popper } from '@mui/material';
import * as d3 from 'd3';
import { 
  Download, 
  Move, 
  Settings2, 
  SlidersHorizontal,
  Search, 
  X, 
  ChevronRight, 
  Info, 
  Database, 
  Layers, 
  Activity, 
  Share2, 
  Filter, 
  Zap, 
  LayoutGrid, 
  BarChart3, 
  LineChart,
  FileText,
  BrainCircuit,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Eye
} from 'lucide-react';
import { RawRow, ColumnMapping, RankedResult, Species } from './types';
import { processRanking } from './services/rankingService';
import { getClusteringResult, ClusterNode, assignClusters } from './services/clusteringService';
import { ConsensusVisualizer } from './src/components/ConsensusVisualizer';
import { translateToHuman, getHumanSymbol } from './services/speciesService';
import { fetchGeneDescription } from './services/geneInfoService';
import { UMAP } from 'umap-js';
import { GoogleGenAI } from "@google/genai";
import ReactMarkdown from 'react-markdown';

const CELL_SIZE = 32;
const DENDRO_SIZE = 80;
const LABEL_WIDTH = 160;
const EXPORT_PADDING = 20;
const STORAGE_KEY = 'gene_workbench_v1_settings';

const CLUSTER_COLORS = [
  '#6366f1', '#ec4899', '#10b981', '#f59e0b', '#8b5cf6', 
  '#ef4444', '#06b6d4', '#84cc16', '#f97316', '#3b82f6'
];

const parseData = (text: string, headerIndex: number = 0): { headers: string[], rows: RawRow[] } => {
  const allLines = text.split(/\r?\n/);
  const lines = allLines.map(l => l.trim());
  if (lines.length <= headerIndex) return { headers: [], rows: [] };
  
  const headerLine = lines[headerIndex];
  if (!headerLine) return { headers: [], rows: [] };

  const commaCount = (headerLine.match(/,/g) || []).length;
  const tabCount = (headerLine.match(/\t/g) || []).length;
  const delimiter = tabCount > commaCount ? '\t' : ',';

  const headers = headerLine.split(delimiter).map(h => h.trim());
  const rows = lines.slice(headerIndex + 1)
    .filter(line => line !== '')
    .map(line => {
      const values = line.split(delimiter).map(v => v.trim());
      const row: RawRow = {};
      headers.forEach((header, index) => { row[header] = values[index]; });
      return row;
    });
  return { headers, rows };
};

const downloadCSV = (content: string, filename: string) => {
  const blob = new Blob([content], { type: 'text/csv;charset=utf-8;' });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
};

const downloadSVG = (svgElement: SVGSVGElement | null, filename: string) => {
  if (!svgElement) return;
  const serializer = new XMLSerializer();
  let source = serializer.serializeToString(svgElement);
  if(!source.match(/^<svg[^>]+xmlns="http\:\/\/www\.w3\.org\/2000\/svg"/)){
      source = source.replace(/^<svg/, '<svg xmlns="http://www.w3.org/2000/svg"');
  }
  if(!source.match(/^<svg[^>]+xmlns\:xlink="http\:\/\/www\.w3\.org\/1999\/xlink"/)){
      source = source.replace(/^<svg/, '<svg xmlns:xlink="http://www.w3.org/1999/xlink"');
  }
  source = '<?xml version="1.0" standalone="no"?>\r\n' + source;
  const url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(source);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
};

const exportToPNG = (svgElement: SVGSVGElement | null, filename: string) => {
  if (!svgElement) return;
  const scale = 3.0; // 300 DPI equivalent
  
  // Clone the SVG to avoid modifying the live DOM
  const clonedSvg = svgElement.cloneNode(true) as SVGSVGElement;
  
  // Inline computed styles
  const inlineStyles = (source: Element, target: Element) => {
    const computed = window.getComputedStyle(source);
    let styleString = "";
    for (const key of Array.from(computed)) {
      styleString += `${key}:${computed.getPropertyValue(key)};`;
    }
    target.setAttribute("style", styleString);
    
    for (let i = 0; i < source.children.length; i++) {
      inlineStyles(source.children[i], target.children[i]);
    }
  };
  
  // Only inline styles for the cloned SVG if it's actually in the DOM
  // Since we are cloning from a live element, we can iterate both
  inlineStyles(svgElement, clonedSvg);

  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(clonedSvg);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const width = svgElement.viewBox.baseVal.width || svgElement.width.baseVal.value || 1100;
  const height = svgElement.viewBox.baseVal.height || svgElement.height.baseVal.value || 400;

  canvas.width = width * scale;
  canvas.height = height * scale;

  const img = new Image();
  const svgBlob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);

  img.onload = () => {
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0);
    const pngUrl = canvas.toDataURL("image/png");
    const link = document.createElement("a");
    link.href = pngUrl;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  };
  img.src = url;
};

interface MatrixObject {
  title: string;
  columns: string[];
  rows: string[];
  data: Record<string, Record<string, number | string>>;
  rawValues: Record<string, Record<string, number>>;
}

const exportMatrixToCSV = (matrix: MatrixObject) => {
  const headers = ["Experiment", ...matrix.columns];
  const csvRows = matrix.rows.map(rowName => {
    const rowData = matrix.columns.map(colName => matrix.data[rowName]?.[colName] ?? "");
    return [rowName, ...rowData].join(",");
  });
  const content = [headers.join(","), ...csvRows].join("\n");
  downloadCSV(content, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}.csv`);
};

// --- Enrichr Integration ---
interface EnrichmentResult {
  term: string;
  pValue: number;
  combinedScore: number;
}

const fetchEnrichment = async (genes: string[]): Promise<EnrichmentResult[]> => {
  if (genes.length === 0) return [];
  
  try {
    const formData = new FormData();
    formData.append('list', genes.join('\n'));
    formData.append('description', 'Workbench Analysis');

    const addListResponse = await fetch('https://maayanlab.cloud/Enrichr/addList', {
      method: 'POST',
      body: formData,
    });
    const addListData = await addListResponse.json();
    const userListId = addListData.userListId;

    const enrichResponse = await fetch(
      `https://maayanlab.cloud/Enrichr/enrich?userListId=${userListId}&backgroundType=GO_Biological_Process_2023`
    );
    const enrichData = await enrichResponse.json();
    const results = enrichData['GO_Biological_Process_2023'];

    if (!results) return [];

    return results.slice(0, 5).map((r: any) => ({
      term: r[1],
      pValue: r[2],
      combinedScore: r[4],
    }));
  } catch (error) {
    console.error('Enrichment fetch failed', error);
    return [];
  }
};

const EnrichmentList: React.FC<{ 
  results: EnrichmentResult[]; 
  title: string; 
  color: string;
  loading: boolean;
}> = ({ results, title, color, loading }) => (
  <div className="flex-1 space-y-4">
    <h5 className={`text-[10px] font-black uppercase tracking-widest pb-2 border-b border-slate-700/50 ${color}`}>{title}</h5>
    {loading ? (
      <div className="py-8 text-center space-y-3">
        <div className={`w-6 h-6 border-3 border-t-transparent rounded-full animate-spin mx-auto ${color === 'text-yellow-400' ? 'border-yellow-400' : 'border-blue-400'}`}></div>
        <p className="text-[9px] font-black text-slate-500 uppercase tracking-widest">Processing Cluster...</p>
      </div>
    ) : results.length > 0 ? (
      <div className="space-y-4">
        {results.map((res, i) => (
          <div key={i} className="group cursor-default">
            <div className="flex justify-between items-start gap-3 mb-1">
              <p className="text-[10px] font-bold text-slate-300 leading-snug group-hover:text-white transition-colors">
                {res.term.split('(GO:')[0]}
              </p>
              <span className={`shrink-0 text-[9px] font-black px-2 py-0.5 rounded-lg bg-slate-800 ${color}`}>
                {res.pValue.toExponential(1)}
              </span>
            </div>
            <div className="w-full h-1 bg-slate-800 rounded-full overflow-hidden">
              <div 
                className={`h-full rounded-full transition-all duration-1000 ${color.replace('text-', 'bg-')}`} 
                style={{ width: `${Math.min(100, (res.combinedScore / (results[0]?.combinedScore || 1)) * 100)}%` }}
              ></div>
            </div>
          </div>
        ))}
      </div>
    ) : (
      <div className="py-6 text-center text-slate-600 text-[10px] font-black uppercase tracking-widest">No terms identified</div>
    )}
  </div>
);

const EnrichmentTooltip: React.FC<{
  mode: 'single' | 'dual';
  species: Species;
  genes?: string[];
  upGenes?: string[];
  downGenes?: string[];
  title?: string;
  x: number;
  y: number;
  onClose: () => void;
}> = ({ mode, species, genes, upGenes, downGenes, title, x, y, onClose }) => {
  const [resultsSingle, setResultsSingle] = useState<EnrichmentResult[]>([]);
  const [resultsUp, setResultsUp] = useState<EnrichmentResult[]>([]);
  const [resultsDown, setResultsDown] = useState<EnrichmentResult[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const fetchAll = async () => {
      setLoading(true);
      if (mode === 'single' && genes) {
        const translated = translateToHuman(genes, species as Species);
        const res = await fetchEnrichment(translated);
        if (active) setResultsSingle(res);
      } else if (mode === 'dual') {
        const translatedUp = translateToHuman(upGenes || [], species as Species);
        const translatedDown = translateToHuman(downGenes || [], species as Species);
        const [upRes, downRes] = await Promise.all([
          fetchEnrichment(translatedUp),
          fetchEnrichment(translatedDown)
        ]);
        if (active) {
          setResultsUp(upRes);
          setResultsDown(downRes);
        }
      }
      if (active) setLoading(false);
    };
    fetchAll();
    return () => { active = false; };
  }, [mode, genes, upGenes, downGenes, species]);

  const width = mode === 'dual' ? 640 : 340;

  return (
    <div 
      className="fixed z-[9999] bg-slate-900 border border-slate-700 shadow-[0_0_50px_rgba(0,0,0,0.5)] rounded-3xl p-6 animate-in fade-in zoom-in-95 duration-200 pointer-events-auto font-mono"
      style={{ 
        top: Math.min(y, window.innerHeight - 400), 
        left: Math.min(x, window.innerWidth - width - 40),
        width
      }}
    >
      <div className="flex justify-between items-start mb-6">
        <div>
          <h4 className="text-[10px] font-black text-indigo-400 uppercase tracking-[0.2em] mb-1">Enrichment Analysis Engine</h4>
          <p className="text-[12px] font-black text-white">{title || (genes ? `${genes.length} Genes Identified` : 'Experiment Profile')}</p>
        </div>
        <button onClick={(e) => { e.stopPropagation(); onClose(); }} className="p-1 hover:bg-slate-800 rounded-lg transition-colors text-slate-500 hover:text-white">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
          </svg>
        </button>
      </div>

      <div className={`flex gap-8 ${mode === 'dual' ? 'divide-x divide-slate-700/50' : ''}`}>
        {mode === 'single' ? (
          <EnrichmentList results={resultsSingle} title="Top Biological Processes" color="text-indigo-400" loading={loading} />
        ) : (
          <>
            <EnrichmentList results={resultsUp} title={`Up-Regulated (${upGenes?.length || 0})`} color="text-yellow-400" loading={loading} />
            <div className="pl-8 flex-1">
              <EnrichmentList results={resultsDown} title={`Down-Regulated (${downGenes?.length || 0})`} color="text-blue-400" loading={loading} />
            </div>
          </>
        )}
      </div>

      <div className="mt-8 pt-4 border-t border-slate-800 flex flex-col items-center gap-2">
        <div className="flex items-center gap-2 bg-slate-800/50 px-3 py-1 rounded-full border border-slate-700">
           <div className={`w-1.5 h-1.5 rounded-full ${species === 'Human' ? 'bg-emerald-500' : 'bg-amber-500'}`}></div>
           <span className="text-[9px] font-black text-slate-400 uppercase tracking-widest">Species: {species} {species !== 'Human' ? '- Results based on Human Ortholog mapping' : ''}</span>
        </div>
        <p className="text-[9px] font-bold text-slate-600 italic">Powered by Enrichr (GO Biological Process 2023)</p>
      </div>
    </div>
  );
};

const ClusterSlider: React.FC<{ 
  value: number; 
  onChange: (val: number) => void;
  onStartMove?: () => void;
  onEndMove?: () => void;
  maxDist: number;
  label?: string;
  color?: string;
}> = ({ value, onChange, onStartMove, onEndMove, maxDist, label = "Tree Cut Height", color = "indigo" }) => {
  const accentColor = color === "emerald" ? "accent-emerald-600" : "accent-indigo-600";
  const textColor = color === "emerald" ? "text-emerald-600" : "text-indigo-600";
  const borderColor = color === "emerald" ? "focus:ring-emerald-500/20 focus:border-emerald-500" : "focus:ring-indigo-500/20 focus:border-indigo-500";
  
  // Local state to allow comfortable typing (e.g. typing decimals)
  const [localVal, setLocalVal] = useState<string>(value.toFixed(2));

  useEffect(() => {
    // Sync local value when external value changes (e.g. from slider)
    const parsedLocal = parseFloat(localVal);
    if (Number.isNaN(parsedLocal) || Math.abs(parsedLocal - value) > 0.001) {
      setLocalVal(value.toFixed(2));
    }
  }, [value]);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const raw = e.target.value;
    setLocalVal(raw);
    const parsed = parseFloat(raw);
    if (!Number.isNaN(parsed)) {
      // Clamp between 0 and maxDist
      const clamped = Math.max(0, Math.min(parsed, maxDist || 100));
      onChange(clamped);
    }
  };

  const handleInputBlur = () => {
    const parsed = parseFloat(localVal);
    if (Number.isNaN(parsed)) {
      setLocalVal(value.toFixed(2));
    } else {
      const clamped = Math.max(0, Math.min(parsed, maxDist || 100));
      setLocalVal(clamped.toFixed(2));
      onChange(clamped);
    }
  };

  return (
    <div className="flex items-center gap-6 px-8 py-4 bg-slate-50 border border-slate-200 rounded-2xl shadow-inner mb-6 w-full max-w-lg mx-auto">
      <div className="shrink-0 min-w-[140px] flex flex-col justify-center">
        <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest block mb-1">{label}</span>
        <div className="flex items-center gap-1.5">
          <span className={`text-[11px] font-black ${textColor}`}>Cut:</span>
          <input
            type="number"
            min="0"
            max={maxDist || 100}
            step="0.01"
            value={localVal}
            onChange={handleInputChange}
            onBlur={handleInputBlur}
            className={`text-xs font-black ${textColor} w-20 bg-white border border-slate-200 rounded-lg px-2 py-1 font-mono text-center shadow-sm outline-none transition-all focus:ring-2 ${borderColor}`}
            id={`cut-input-${label.replace(/\s+/g, '-').toLowerCase()}`}
          />
        </div>
      </div>
      <input 
        type="range" 
        min="0" 
        max={maxDist || 100} 
        step="0.01" 
        value={value} 
        onPointerDown={onStartMove}
        onPointerUp={onEndMove}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className={`flex-1 ${accentColor} h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer`}
        id={`cut-range-${label.replace(/\s+/g, '-').toLowerCase()}`}
      />
      <div className="shrink-0 text-[10px] font-black text-slate-400 bg-white px-3 py-1.5 rounded-xl border border-slate-200 shadow-sm">
        {maxDist.toFixed(1)} Max
      </div>
    </div>
  );
};

const FontSizeSlider: React.FC<{
  value: number;
  onChange: (val: number) => void;
  label?: string;
}> = ({ value, onChange, label = "Font Size" }) => (
  <div className="flex items-center gap-4 bg-white/80 backdrop-blur-sm px-4 py-2 rounded-xl border border-slate-200 shadow-sm group">
    <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest group-hover:text-indigo-600 transition-colors whitespace-nowrap">{label}</span>
    <input 
      type="range" 
      min="4" 
      max="32" 
      step="1" 
      value={value} 
      onChange={(e) => onChange(parseInt(e.target.value))}
      className="w-20 md:w-28 h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-indigo-600"
    />
    <span className="text-[10px] font-black text-indigo-600 min-w-[24px]">{value}px</span>
  </div>
);

const RadialDendrogram = React.memo<{ 
  root: ClusterNode; 
  labels: string[]; 
  title: string;
  cutHeight: number;
  onCutChange: (val: number) => void;
  size?: number;
  type?: 'experiment' | 'gene';
  species?: Species;
  onEnrichment?: (genes: string[], x: number, y: number) => void;
  onGeneHover?: (gene: string | null, x: number, y: number) => void;
  highlightedGene?: string;
  experimentColorMap?: Record<string, string>;
  monochromeMode?: boolean;
}>(({ root, labels, title, cutHeight, onCutChange, size = 800, type = 'experiment', species = 'Human', onEnrichment, onGeneHover, highlightedGene, experimentColorMap, monochromeMode = false }) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [fontSize, setFontSize] = useState(10);
  const padding = 180; 
  const radius = (size / 2) - padding;
  const center = size / 2;
  const maxDist = root.distance || 1;

  assignClusters(root, cutHeight);

  const elements: React.ReactElement[] = [];

  const getPos = (dist: number, leafPos: number) => {
    const r = radius * (1 - (dist / maxDist));
    const labelCount = labels?.length || 1;
    const angle = (leafPos / labelCount) * 2 * Math.PI - Math.PI / 2;
    return {
      x: center + r * Math.cos(angle),
      y: center + r * Math.sin(angle),
      angle: (angle * 180) / Math.PI,
      r: r
    };
  };

  const getNodeColor = (node: ClusterNode): string => {
    if (monochromeMode) return "#334155";
    if (cutHeight > 0 && node.clusterId !== undefined) {
      return CLUSTER_COLORS[node.clusterId % CLUSTER_COLORS.length];
    }
    if (type === 'experiment' && experimentColorMap && !node.left && !node.right) {
      const label = labels[node.indices[0]];
      return experimentColorMap[label] || "#cbd5e1";
    }
    if (node.clusterId !== undefined) {
      return CLUSTER_COLORS[node.clusterId % CLUSTER_COLORS.length];
    }
    return '#cbd5e1';
  };

  const handleNodeContextMenu = (e: React.MouseEvent, node: ClusterNode) => {
    if (type !== 'gene' || !onEnrichment) return;
    e.preventDefault();
    const genes = node.indices.map(idx => labels[idx]);
    onEnrichment(genes, e.clientX, e.clientY);
  };

  const renderBranches = (node: ClusterNode) => {
    const color = getNodeColor(node);

    if (!node.left || !node.right) {
      const p = getPos(0, node.leafPosition || 0);
      const isRightSide = p.angle > -90 && p.angle < 90;
      const textRotation = isRightSide ? p.angle : p.angle + 180;
      const xOffset = isRightSide ? (fontSize * 0.5 + 8) : -(fontSize * 0.5 + 8);
      
      const leafLabel = labels[node.indices[0]];
      const isHighlighted = highlightedGene && (leafLabel === highlightedGene || leafLabel.startsWith(highlightedGene + " ("));

      elements.push(
        <g 
          key={`label-${node.id}`} 
          transform={`translate(${p.x}, ${p.y}) rotate(${textRotation})`}
          className={type === 'gene' ? 'cursor-help' : ''}
          onContextMenu={(e) => handleNodeContextMenu(e, node)}
          onMouseEnter={(e) => type === 'gene' && onGeneHover && onGeneHover(leafLabel, e.clientX, e.clientY)}
          onMouseLeave={() => type === 'gene' && onGeneHover && onGeneHover(null, 0, 0)}
        >
          {isHighlighted && (
            <circle r={20} fill="#f59e0b" opacity="0.4" className="animate-ping" />
          )}
          <text
            x={xOffset}
            y="0"
            dominantBaseline="middle"
            textAnchor={isRightSide ? "start" : "end"}
            className={`font-black uppercase tracking-wider fill-current transition-all ${isHighlighted ? 'scale-125' : ''}`}
            style={{ color: isHighlighted ? (monochromeMode ? '#000' : '#f59e0b') : color, fontSize: `${fontSize}px` }}
          >
            {leafLabel}
          </text>
          <circle r={2.5} fill={isHighlighted ? (monochromeMode ? "#000" : "#f59e0b") : color} />
        </g>
      );
      return;
    }

    const p = getPos(node.distance, node.leafPosition || 0);
    const pL = getPos(node.left.distance, node.left.leafPosition || 0);
    const pR = getPos(node.right.distance, node.right.leafPosition || 0);

    const leftColor = getNodeColor(node.left);
    const rightColor = getNodeColor(node.right);

    elements.push(
      <g 
        key={`branch-${node.id}`} 
        className={type === 'gene' ? 'cursor-help' : ''}
        onContextMenu={(e) => handleNodeContextMenu(e, node)}
      >
        <line x1={p.x} y1={p.y} x2={pL.x} y2={pL.y} stroke={leftColor} strokeWidth="3" strokeLinecap="round" opacity="0.8" />
        <line x1={p.x} y1={p.y} x2={pR.x} y2={pR.y} stroke={rightColor} strokeWidth="3" strokeLinecap="round" opacity="0.8" />
      </g>
    );

    renderBranches(node.left);
    renderBranches(node.right);
  };

  renderBranches(root);

  const cutR = radius * (1 - (cutHeight / maxDist));
  const themeColor = type === 'experiment' ? 'indigo' : 'emerald';

  const presenceInMatrix = highlightedGene ? labels.some(l => l === highlightedGene || l.startsWith(highlightedGene + " (")) : true;

  return (
    <div id={`radial-${title.replace(/[^a-z0-9]/gi, '_')}`} className="flex flex-col items-center bg-white p-12 rounded-[40px] border border-slate-200 shadow-sm mb-12 animate-in fade-in zoom-in-95 duration-700 w-full relative group">
      <div className="absolute top-8 right-8 flex flex-col items-end gap-3 z-10">
        <button 
          onClick={() => exportToPDF(`radial-${title.replace(/[^a-z0-9]/gi, '_')}`, title.replace(/[^a-z0-9]/gi, '_'))}
          className={`flex items-center gap-2 bg-purple-600 text-white px-4 py-2 rounded-xl transition-all shadow-md active:scale-95`}
        >
          <Download className="w-4 h-4" />
          <span className="text-[10px] font-black uppercase tracking-widest">PDF</span>
        </button>
        <button 
          onClick={() => downloadSVG(svgRef.current, `${title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}.svg`)}
          className={`flex items-center gap-2 bg-white border border-slate-200 text-slate-600 px-4 py-2 rounded-xl transition-all shadow-sm active:scale-95 ${type === 'experiment' ? 'hover:text-indigo-600 hover:border-indigo-200' : 'hover:text-emerald-600 hover:border-emerald-200'}`}
        >
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M4 16v1a2 2 0 002 2h12a2 2 0 002-2v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
          </svg>
          <span className="text-[10px] font-black uppercase tracking-widest">SVG</span>
        </button>
        <FontSizeSlider value={fontSize} onChange={setFontSize} label="Scale Labels" />
      </div>

      <div className="text-center mb-8">
        <h3 className="text-xs font-black text-slate-400 uppercase tracking-[0.4em] mb-2">{title}</h3>
        <p className={`text-[10px] font-bold ${type === 'experiment' ? 'text-indigo-500' : 'text-emerald-500'} uppercase tracking-widest mb-4`}>Radial Hierarchy</p>
        {!presenceInMatrix && highlightedGene && (
          <p className="text-[10px] font-black text-rose-500 uppercase tracking-widest animate-pulse mt-2">Not present in filtered set</p>
        )}
      </div>

      <ClusterSlider 
        value={cutHeight} 
        onChange={onCutChange} 
        onStartMove={() => setIsDragging(true)} 
        onEndMove={() => setIsDragging(false)}
        maxDist={maxDist}
        label={`${type === 'experiment' ? 'Exp' : 'Gene'} Cut Height`}
        color={themeColor}
      />

      <div className="w-full flex justify-center mt-12 overflow-visible">
        <svg ref={svgRef} width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="overflow-visible max-w-full h-auto bg-white">
          {[0.25, 0.5, 0.75, 1].map((p, i) => (
            <circle 
              key={i} 
              cx={center} 
              cy={center} 
              r={radius * p} 
              fill="none" 
              stroke="#f1f5f9" 
              strokeWidth="1" 
              strokeDasharray="4 4" 
            />
          ))}
          
          {isDragging && (
            <circle 
              cx={center} 
              cy={center} 
              r={cutR} 
              fill="none" 
              stroke={type === 'experiment' ? "#6366f1" : "#10b981"}
              strokeWidth="2" 
              strokeDasharray="4 4" 
              className="animate-pulse"
            />
          )}

          {elements}
          <circle cx={center} cy={center} r={4} fill={type === 'experiment' ? "#6366f1" : "#10b981"} />
          <circle cx={center} cy={center} r={8} fill="none" stroke={type === 'experiment' ? "#6366f1" : "#10b981"} strokeWidth="1" strokeDasharray="2 2" />
        </svg>
      </div>
      {type === 'gene' && (
        <div className="mt-8 flex items-center gap-2 bg-slate-50 px-4 py-2 rounded-xl border border-slate-200">
           <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
             <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
           </svg>
           <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest">Right-click any node/label for GO enrichment • Hover for ortholog data</p>
        </div>
      )}
    </div>
  );
});

const Dendrogram: React.FC<{ 
  node: ClusterNode; 
  orientation: 'top' | 'left'; 
  maxDistance: number;
  totalLeaves: number;
  cutHeight?: number;
  isDragging?: boolean;
  dendroSize: number;
  colorMap?: Record<string, string>;
  labels?: string[];
  monochromeMode?: boolean;
}> = ({ node, orientation, maxDistance, totalLeaves, cutHeight, isDragging, dendroSize, colorMap, labels, monochromeMode = false }) => {
  const lines: React.ReactElement[] = [];
  const distScale = maxDistance === 0 ? 0 : dendroSize / maxDistance;

  const getColor = (n: ClusterNode) => {
    if (monochromeMode) return "#475569";
    if (cutHeight !== undefined && cutHeight > 0 && n.clusterId !== undefined) {
      return CLUSTER_COLORS[n.clusterId % CLUSTER_COLORS.length];
    }
    // If it's a leaf and we have a color map, use it
    if (colorMap && labels && !n.left && !n.right) {
      const label = labels[n.leafPosition!];
      return colorMap[label] || "#94a3b8";
    }
    return "#94a3b8";
  };

  const renderNode = (n: ClusterNode) => {
    if (!n.left || !n.right) return;
    const pos = (n.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
    const leftPos = (n.left.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
    const rightPos = (n.right.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
    
    const depth = dendroSize - (n.distance * distScale);
    const leftDepth = n.left.left ? dendroSize - (n.left.distance * distScale) : dendroSize;
    const rightDepth = n.right.left ? dendroSize - (n.right.distance * distScale) : dendroSize;

    const color = getColor(n);
    const leftColor = getColor(n.left);
    const rightColor = getColor(n.right);

    if (orientation === 'top') {
      lines.push(
        <React.Fragment key={n.id}>
          <line x1={leftPos} y1={depth} x2={rightPos} y2={depth} stroke={color} strokeWidth="3" shapeRendering="geometricPrecision" />
          <line x1={leftPos} y1={depth} x2={leftPos} y2={leftDepth} stroke={leftColor} strokeWidth="3" shapeRendering="geometricPrecision" />
          <line x1={rightPos} y1={depth} x2={rightPos} y2={rightDepth} stroke={rightColor} strokeWidth="3" shapeRendering="geometricPrecision" />
        </React.Fragment>
      );
    } else {
      lines.push(
        <React.Fragment key={n.id}>
          <line x1={depth} y1={leftPos} x2={depth} y2={rightPos} stroke={color} strokeWidth="3" shapeRendering="geometricPrecision" />
          <line x1={depth} y1={leftPos} x2={leftDepth} y2={leftPos} stroke={leftColor} strokeWidth="3" shapeRendering="geometricPrecision" />
          <line x1={depth} y1={rightPos} x2={rightDepth} y2={rightPos} stroke={rightColor} strokeWidth="3" shapeRendering="geometricPrecision" />
        </React.Fragment>
      );
    }
    renderNode(n.left);
    renderNode(n.right);
  };

  renderNode(node);

  const cutPos = dendroSize - ((cutHeight || 0) * distScale);
  const dragColor = orientation === 'left' ? "#6366f1" : "#10b981";

  return (
    <svg 
      width={orientation === 'top' ? totalLeaves * CELL_SIZE : dendroSize} 
      height={orientation === 'top' ? dendroSize : totalLeaves * CELL_SIZE}
      className="block overflow-visible"
      style={{ shapeRendering: 'geometricPrecision' }}
    >
      {lines}
      {isDragging && cutHeight !== undefined && (
        orientation === 'left' ? (
          <line x1={cutPos} y1={0} x2={cutPos} y2={totalLeaves * CELL_SIZE} stroke={dragColor} strokeWidth="2" strokeDasharray="4 4" className="animate-pulse" />
        ) : (
          <line x1={0} y1={cutPos} x2={totalLeaves * CELL_SIZE} y2={cutPos} stroke={dragColor} strokeWidth="2" strokeDasharray="4 4" className="animate-pulse" />
        )
      )}
    </svg>
  );
};

// --- Reusable Generic Tooltip Component ---
const GlobalGeneTooltip: React.FC<{
  gene: string;
  experiment?: string;
  adjRank?: number | string;
  rawValue?: number;
  species: Species;
  description: string | null;
  isLoading: boolean;
  x: number;
  y: number;
}> = ({ gene, experiment, adjRank, rawValue, species, description, isLoading, x, y }) => {
  const humanSymbol = getHumanSymbol(gene, species as Species);
  const [expanded, setExpanded] = useState(false);

  const truncate = (text: string, limit: number) => {
    if (!text || text.length <= limit) return text;
    return text.substring(0, limit) + '...';
  };

  return (
    <div 
      className="fixed z-[10000] bg-slate-900 text-white border border-slate-700 shadow-[0_30px_60px_-15px_rgba(0,0,0,0.5)] rounded-2xl p-5 w-[340px] pointer-events-auto transition-all duration-150 animate-in fade-in zoom-in-95 font-mono overflow-hidden"
      style={{ top: Math.min(y + 20, window.innerHeight - 340), left: Math.min(x + 20, window.innerWidth - 360) }}
    >
      <div className="border-b border-slate-700 pb-3 mb-4">
        <p className="text-[10px] font-black text-indigo-400 uppercase tracking-[0.2em] mb-1.5">Coldly Rational Gene Summary</p>
        <p className="text-[14px] font-black text-white truncate">{gene}</p>
        {humanSymbol && humanSymbol !== gene.split(' (')[0] && (
          <div className="mt-2 flex items-center gap-2">
            <span className="text-[9px] font-black text-slate-500 uppercase">Human Ortholog</span>
            <span className="text-[10px] font-black text-emerald-400 bg-emerald-400/10 px-2 py-0.5 rounded-md border border-emerald-400/20">{humanSymbol}</span>
          </div>
        )}
      </div>

      {experiment && (
        <div className="space-y-3 mb-4">
          <div className="flex justify-between items-center text-[10px]">
            <span className="text-slate-500 uppercase font-black tracking-wider">Lot Identifier</span>
            <span className="text-slate-200 truncate ml-4 max-w-[150px]">{experiment}</span>
          </div>
          {adjRank !== undefined && (
            <div className="flex justify-between items-center text-[10px]">
              <span className="text-slate-500 uppercase font-black tracking-wider">Directional Rank</span>
              <span className={`font-black px-2 py-0.5 rounded-md ${Number(adjRank) > 0 ? 'bg-yellow-400/10 text-yellow-400 border border-yellow-400/20' : Number(adjRank) < 0 ? 'bg-blue-400/10 text-blue-400 border border-blue-400/20' : 'bg-slate-800 text-slate-400'}`}>
                {adjRank !== '' ? Number(adjRank).toFixed(0) : 'N/A'}
              </span>
            </div>
          )}
          {rawValue !== undefined && (
            <div className="flex justify-between items-center text-[10px]">
              <span className="text-slate-500 uppercase font-black tracking-wider">Quantitative Metric</span>
              <span className="text-white font-black">{rawValue.toFixed(4)}</span>
            </div>
          )}
        </div>
      )}

      <div className="mt-4 pt-4 border-t border-slate-700 space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[9px] font-black text-slate-500 uppercase tracking-widest flex items-center gap-1.5">
            <svg className="w-2.5 h-2.5 text-indigo-400" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12,2L4.5,20.29L5.21,21L12,18L18.79,21L19.5,20.29L12,2Z" />
            </svg>
            UniProt Functional Meta
          </span>
          {description && description.length > 250 && (
            <button 
              onClick={(e) => { e.stopPropagation(); setExpanded(!expanded); }}
              className="text-[9px] font-black text-indigo-400 uppercase tracking-widest hover:text-white transition-colors"
            >
              {expanded ? 'Shrink' : 'Read More'}
            </button>
          )}
        </div>
        
        {isLoading ? (
          <div className="space-y-1.5 animate-pulse py-2">
            <div className="h-2 bg-slate-800 rounded w-full"></div>
            <div className="h-2 bg-slate-800 rounded w-5/6"></div>
            <div className="h-2 bg-slate-800 rounded w-4/6"></div>
          </div>
        ) : description ? (
          <p className="text-[10px] text-slate-400 leading-relaxed italic">
            {expanded ? description : truncate(description, 250)}
          </p>
        ) : (
          <p className="text-[10px] text-slate-600 italic">No functional annotation available.</p>
        )}
      </div>
    </div>
  );
};

const Heatmap = React.memo<{ 
  matrix: MatrixObject;
  cutHeight: number;
  onCutChange: (val: number) => void;
  geneCutHeight: number;
  onGeneCutChange: (val: number) => void;
  species?: Species;
  onEnrichment?: (genes: string[], x: number, y: number) => void;
  onExpEnrichment?: (exp: string, x: number, y: number) => void;
  onGeneHover?: (gene: string | null, x: number, y: number, exp?: string, rank?: any, raw?: number) => void;
  highlightedGene?: string;
  settings: {
    dendroSize: number;
    labelWidth: number;
    colLabelHeight: number;
    fontSize: number;
    colorThreshold?: number;
    showXDendro?: boolean;
    showYDendro?: boolean;
  };
  onSettingsChange?: (newSettings: any) => void;
  experimentColorMap?: Record<string, string>;
  monochromeMode?: boolean;
  metric?: 'pearson' | 'euclidean';
}>(({ matrix, cutHeight, onCutChange, geneCutHeight, onGeneCutChange, species = 'Human', onEnrichment, onExpEnrichment, onGeneHover, highlightedGene, settings, onSettingsChange, experimentColorMap, monochromeMode = false, metric = 'pearson' }) => {
  const [isDraggingExp, setIsDraggingExp] = useState(false);
  const [isDraggingGene, setIsDraggingGene] = useState(false);
  const { dendroSize, labelWidth, colLabelHeight, fontSize, colorThreshold = 25, showXDendro = true, showYDendro = true } = settings;

  const clustering = useMemo(() => {
    try {
      return getClusteringResult(matrix.data, matrix.rows, matrix.columns, metric);
    } catch (e) {
      console.error("Clustering failed", e);
      return null;
    }
  }, [matrix, metric]);

  if (!clustering) return null;

  assignClusters(clustering.rowTree, cutHeight);
  assignClusters(clustering.colTree, geneCutHeight);

  const handleLabelContextMenu = (e: React.MouseEvent, gene: string) => {
    if (!onEnrichment) return;
    e.preventDefault();
    const cleanGene = gene.split(' (')[0];
    onEnrichment([cleanGene], e.clientX, e.clientY);
  };

  const presenceInMatrix = highlightedGene ? matrix.columns.some(c => c === highlightedGene || c.startsWith(highlightedGene + " (")) : true;

  const generateHeatmapSVG = () => {
    if (!clustering) return null;
    const currentDendroSizeX = showXDendro ? dendroSize : 0;
    const currentDendroSizeY = showYDendro ? dendroSize : 0;

    const totalW = currentDendroSizeY + labelWidth + clustering.orderedCols.length * CELL_SIZE + EXPORT_PADDING * 2;
    const totalH = currentDendroSizeX + colLabelHeight + clustering.orderedRows.length * CELL_SIZE + EXPORT_PADDING * 2; 
    
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", totalW.toString());
    svg.setAttribute("height", totalH.toString());
    svg.setAttribute("viewBox", `0 0 ${totalW} ${totalH}`);
    svg.style.backgroundColor = "white";

    // Helper to draw dendrogram
    const drawDendro = (node: ClusterNode, orientation: 'top' | 'left', maxDist: number, cut: number, ox: number, oy: number, isExp: boolean) => {
      const targetDendroSize = orientation === 'top' ? currentDendroSizeX : currentDendroSizeY;
      const distScale = maxDist === 0 ? 0 : targetDendroSize / maxDist;
      
      const getColor = (n: ClusterNode) => {
        if (monochromeMode) return "#475569";
        if (isExp && experimentColorMap && !n.left && !n.right) {
          const label = clustering.orderedRows[n.leafPosition!];
          return experimentColorMap[label] || "#94a3b8";
        }
        if (cut > 0 && n.clusterId !== undefined) {
          return CLUSTER_COLORS[n.clusterId % CLUSTER_COLORS.length];
        }
        return "#94a3b8";
      };

      const traverse = (n: ClusterNode) => {
        if (!n.left || !n.right) return;
        const pos = (n.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
        const leftPos = (n.left.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
        const rightPos = (n.right.leafPosition ?? 0) * CELL_SIZE + CELL_SIZE / 2;
        const depth = targetDendroSize - (n.distance * distScale);
        const leftDepth = n.left.left ? targetDendroSize - (n.left.distance * distScale) : targetDendroSize;
        const rightDepth = n.right.left ? targetDendroSize - (n.right.distance * distScale) : targetDendroSize;
        
        const color = getColor(n);
        const leftColor = getColor(n.left);
        const rightColor = getColor(n.right);
        
        const lines = orientation === 'top' ? [
          { coords: [leftPos, depth, rightPos, depth], c: color },
          { coords: [leftPos, depth, leftPos, leftDepth], c: leftColor },
          { coords: [rightPos, depth, rightPos, rightDepth], c: rightColor }
        ] : [
          { coords: [depth, leftPos, depth, rightPos], c: color },
          { coords: [depth, leftPos, leftDepth, leftPos], c: leftColor },
          { coords: [depth, rightPos, rightDepth, rightPos], c: rightColor }
        ];

        lines.forEach(({ coords: [x1, y1, x2, y2], c }) => {
          const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
          line.setAttribute("x1", (ox + x1).toString());
          line.setAttribute("y1", (oy + y1).toString());
          line.setAttribute("x2", (ox + x2).toString());
          line.setAttribute("y2", (oy + y2).toString());
          line.setAttribute("stroke", c);
          line.setAttribute("stroke-width", "3");
          line.setAttribute("stroke-linecap", "round");
          svg.appendChild(line);
        });
        traverse(n.left);
        traverse(n.right);
      };
      traverse(node);
    };

    // 1. Draw Top Dendrogram
    if (showXDendro) {
      drawDendro(clustering.colTree, 'top', clustering.colTree.distance, geneCutHeight, currentDendroSizeY + labelWidth + EXPORT_PADDING, EXPORT_PADDING, false);
    }

    // 2. Draw Left Dendrogram
    if (showYDendro) {
      drawDendro(clustering.rowTree, 'left', clustering.rowTree.distance, cutHeight, EXPORT_PADDING, currentDendroSizeX + colLabelHeight + EXPORT_PADDING, true);
    }

    const contentGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
    contentGroup.setAttribute("transform", `translate(${currentDendroSizeY + labelWidth + EXPORT_PADDING}, ${currentDendroSizeX + colLabelHeight + EXPORT_PADDING})`);
    
    // 3. Draw Heatmap Cells
    clustering.orderedRows.forEach((row, rIdx) => {
      clustering.orderedCols.forEach((col, cIdx) => {
        const val = matrix.data[row]?.[col];
        const numVal = typeof val === 'number' ? val : 0;
        const intensity = Math.min(1, Math.abs(numVal) / colorThreshold);
        let color = '#f7f7f7';
        if (monochromeMode) {
          const gray = Math.floor(247 - intensity * 150);
          color = `rgb(${gray}, ${gray}, ${gray})`;
        } else {
          if (numVal > 0) color = intensity > 0.6 ? '#eab308' : intensity > 0.3 ? '#fde047' : '#fef9c3';
          else if (numVal < 0) color = intensity > 0.6 ? '#0571b0' : intensity > 0.3 ? '#92c5de' : '#d1e5f0';
        }
        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", (cIdx * CELL_SIZE).toString());
        rect.setAttribute("y", (rIdx * CELL_SIZE).toString());
        rect.setAttribute("width", CELL_SIZE.toString());
        rect.setAttribute("height", CELL_SIZE.toString());
        rect.setAttribute("fill", color);
        rect.setAttribute("stroke", "white");
        rect.setAttribute("stroke-width", "0.5");
        contentGroup.appendChild(rect);
      });
    });

    // 4. Draw Row Labels (Experiments)
    clustering.orderedRows.forEach((row, rIdx) => {
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("x", "-12");
      text.setAttribute("y", (rIdx * CELL_SIZE + CELL_SIZE / 2).toString());
      text.setAttribute("dominant-baseline", "middle");
      text.setAttribute("text-anchor", "end");
      text.setAttribute("font-size", `${fontSize}px`);
      text.setAttribute("font-weight", "800");
      text.setAttribute("fill", monochromeMode ? "#334155" : (experimentColorMap?.[row] || "#64748b"));
      text.setAttribute("font-family", "sans-serif");
      text.textContent = row;
      contentGroup.appendChild(text);
    });

    // 5. Draw Column Labels (Genes)
    clustering.orderedCols.forEach((col, cIdx) => {
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("font-size", `${fontSize}px`);
      text.setAttribute("font-weight", "800");
      text.setAttribute("fill", monochromeMode ? "#334155" : "#64748b");
      text.setAttribute("text-anchor", "start");
      text.setAttribute("dominant-baseline", "middle");
      text.setAttribute("font-family", "sans-serif");
      text.textContent = col;
      
      const x = cIdx * CELL_SIZE + CELL_SIZE / 2;
      const y = -10; 
      g.setAttribute("transform", `translate(${x}, ${y}) rotate(-90)`);
      g.appendChild(text);
      contentGroup.appendChild(g);
    });
    
    svg.appendChild(contentGroup);
    return svg;
  };

  const downloadHeatmapAsImage = () => {
    const svg = generateHeatmapSVG();
    if (svg) downloadSVG(svg, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_heatmap.svg`);
  };

  const downloadPNG = () => {
    const svg = generateHeatmapSVG();
    if (svg) exportToPNG(svg, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_heatmap.png`);
  };

  const handleCellHover = (e: React.MouseEvent, row: string, col: string) => {
    if (!onGeneHover) return;
    const adjRank = matrix.data[row]?.[col] ?? '';
    const rawVal = matrix.rawValues[row]?.[col] ?? 0;
    onGeneHover(col, e.clientX, e.clientY, row, adjRank, rawVal);
  };

  return (
    <div id={`heatmap-${matrix.title.replace(/[^a-z0-9]/gi, '_')}`} className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden flex flex-col mb-12 relative w-full">
      <div className="p-6 border-b border-slate-200 bg-slate-50 flex flex-col md:flex-row justify-between items-center gap-4">
        <div className="flex-1">
          <h3 className="text-lg font-black text-slate-700 leading-tight">{matrix.title}</h3>
          <p className="text-[10px] text-slate-400 uppercase tracking-[0.2em] font-bold mt-1">Hierarchical Clustering • Blue-Yellow Palette</p>
          {!presenceInMatrix && highlightedGene && (
            <p className="text-[10px] font-black text-rose-500 uppercase tracking-widest animate-pulse mt-2">Not present in filtered set</p>
          )}
        </div>
        <div className="flex items-center gap-3">
          <FontSizeSlider value={fontSize} onChange={(val) => onSettingsChange?.({ ...settings, fontSize: val })} label="Scale Labels" />
          <button 
            onClick={() => exportToPDF(`heatmap-${matrix.title.replace(/[^a-z0-9]/gi, '_')}`, matrix.title.replace(/[^a-z0-9]/gi, '_'))}
            className="bg-purple-600 text-white px-5 py-3 rounded-xl hover:bg-purple-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group"
          >
            <Download className="w-4 h-4" />
            <span className="text-[10px] font-black uppercase tracking-widest">PDF</span>
          </button>
          <button onClick={downloadHeatmapAsImage} className="bg-emerald-600 text-white px-5 py-3 rounded-xl hover:bg-emerald-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M4 16v1a2 2 0 002 2h12a2 2 0 002-2v-1m-4-4l-4 4m0 0l-4-4m4 4V4" /></svg>
            <span className="text-[10px] font-black uppercase tracking-widest">SVG</span>
          </button>
          <button 
            onClick={() => {
              // We need to generate the SVG again or capture the one we generate in downloadHeatmapAsImage
              // For simplicity and to reuse logic, let's refactor downloadHeatmapAsImage to return the SVG or accept a callback
              const svg = generateHeatmapSVG();
              if (svg) exportToPNG(svg, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_heatmap.png`);
            }} 
            className="bg-teal-600 text-white px-5 py-3 rounded-xl hover:bg-teal-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group"
          >
            <Download className="w-4 h-4" />
            <span className="text-[10px] font-black uppercase tracking-widest">PNG</span>
          </button>
          <button onClick={() => exportMatrixToCSV(matrix)} className="bg-indigo-600 text-white px-5 py-3 rounded-xl hover:bg-indigo-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M4 16v1a2 2 0 002 2h12a2 2 0 002-2v-1m-4-4l-4 4m0 0l-4-4m4 4V4" /></svg>
            <span className="text-[10px] font-black uppercase tracking-widest">CSV</span>
          </button>
        </div>
      </div>
      <div className="p-6 bg-white border-b border-slate-100 flex flex-col md:flex-row gap-6">
         <ClusterSlider value={cutHeight} onChange={onCutChange} onStartMove={() => setIsDraggingExp(true)} onEndMove={() => setIsDraggingExp(false)} maxDist={clustering.rowTree.distance} label="Exp Cut Height" color="indigo" />
         <ClusterSlider value={geneCutHeight} onChange={onGeneCutChange} onStartMove={() => setIsDraggingGene(true)} onEndMove={() => setIsDraggingGene(false)} maxDist={clustering.colTree.distance} label="Gene Cut Height" color="emerald" />
      </div>
      <div className="overflow-auto p-10 bg-slate-50/20">
        <div className="inline-block" style={{ paddingLeft: (showYDendro ? dendroSize : 0) + labelWidth }}>
          {showXDendro && (
            <Dendrogram node={clustering.colTree} orientation="top" maxDistance={clustering.colTree.distance} totalLeaves={clustering.orderedCols.length} cutHeight={geneCutHeight} isDragging={isDraggingGene} dendroSize={dendroSize} monochromeMode={monochromeMode} />
          )}
          <div className="flex mt-4" style={{ height: colLabelHeight - 10 }}>
            {clustering.orderedCols.map(col => {
               const isHighlighted = highlightedGene && (col === highlightedGene || col.startsWith(highlightedGene + " ("));
               return (
                <div 
                  key={col} 
                  style={{ width: CELL_SIZE }} 
                  className={`shrink-0 relative group cursor-help transition-all ${isHighlighted ? 'bg-amber-100/50' : ''}`}
                  onContextMenu={(e) => handleLabelContextMenu(e, col)}
                  onMouseEnter={(e) => onGeneHover && onGeneHover(col, e.clientX, e.clientY)}
                  onMouseLeave={() => onGeneHover && onGeneHover(null, 0, 0)}
                >
                  {isHighlighted && (
                    <div className="absolute inset-0 bg-amber-400 opacity-20 animate-pulse rounded-full blur-md" />
                  )}
                  <div 
                    className={`absolute bottom-[10px] left-1/2 whitespace-nowrap font-bold tracking-tight transition-all ${isHighlighted ? (monochromeMode ? 'text-slate-900 scale-110 z-30' : 'text-amber-600 scale-110 z-30') : (monochromeMode ? 'text-slate-500' : 'text-slate-500 group-hover:text-indigo-600')}`}
                    style={{ 
                      fontSize: `${fontSize}px`,
                      transform: 'rotate(-90deg)',
                      transformOrigin: 'left center'
                    }}
                  >
                    {col}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
        <div className="flex items-start">
          <div className="flex items-start shrink-0">
            {showYDendro && (
              <Dendrogram node={clustering.rowTree} orientation="left" maxDistance={clustering.rowTree.distance} totalLeaves={clustering.orderedRows.length} cutHeight={cutHeight} isDragging={isDraggingExp} dendroSize={dendroSize} colorMap={experimentColorMap} labels={clustering.orderedRows} monochromeMode={monochromeMode} />
            )}
            <div style={{ width: labelWidth }} className="flex flex-col shrink-0">
              {clustering.orderedRows.map((row) => (
                <div 
                  key={row} 
                  style={{ height: CELL_SIZE, fontSize: `${fontSize}px`, color: monochromeMode ? '#334155' : (experimentColorMap?.[row] || '#64748b') }} 
                  className="flex items-center pr-4 font-bold truncate border-r border-slate-100 bg-white transition-all relative shrink-0 cursor-help hover:text-indigo-600"
                  onContextMenu={(e) => {
                    e.preventDefault();
                    if (onExpEnrichment) onExpEnrichment(row, e.clientX, e.clientY);
                  }}
                >
                  {row}
                </div>
              ))}
            </div>
          </div>
          <div className="shrink-0">
            <svg 
              width={clustering.orderedCols.length * CELL_SIZE} 
              height={clustering.orderedRows.length * CELL_SIZE}
              onMouseLeave={() => onGeneHover && onGeneHover(null, 0, 0)}
            >
              {clustering.orderedRows.map((row, rIdx) => (
                <g key={row} transform={`translate(0, ${rIdx * CELL_SIZE})`}>
                  {clustering.orderedCols.map((col, cIdx) => {
                    const val = typeof matrix.data[row]?.[col] === 'number' ? matrix.data[row]?.[col] as number : 0;
                    const intensity = Math.min(1, Math.abs(val) / colorThreshold);
                    const isColHighlighted = highlightedGene && (col === highlightedGene || col.startsWith(highlightedGene + " ("));
                    const color = monochromeMode ? (val !== 0 ? (intensity > 0.6 ? '#1e293b' : intensity > 0.3 ? '#475569' : '#94a3b8') : '#f8fafc') : (val > 0 ? (intensity > 0.6 ? '#eab308' : intensity > 0.3 ? '#fde047' : '#fef9c3') : val < 0 ? (intensity > 0.6 ? '#0571b0' : intensity > 0.3 ? '#92c5de' : '#d1e5f0') : '#f7f7f7');
                    return (
                      <rect 
                        key={col} 
                        x={cIdx * CELL_SIZE} 
                        y={0} 
                        width={CELL_SIZE} 
                        height={CELL_SIZE} 
                        fill={color}
                        stroke="white"
                        strokeWidth="0.5"
                        className={`cursor-pointer transition-all ${isColHighlighted ? 'ring-2 ring-amber-400' : 'hover:scale-105 transform-origin-center'}`}
                        onMouseMove={(e) => handleCellHover(e, row, col)}
                        onContextMenu={(e) => {
                           e.preventDefault();
                           const cleanGene = col.split(' (')[0];
                           if (onEnrichment) onEnrichment([cleanGene], e.clientX, e.clientY);
                        }}
                      />
                    );
                  })}
                </g>
              ))}
            </svg>
          </div>
        </div>
      </div>
    </div>
  );
});

const MatrixTable = React.memo<{ matrix: MatrixObject, species: Species, monochromeMode?: boolean, onGeneHover?: (gene: string | null, x: number, y: number) => void }>(({ matrix, species, monochromeMode = false, onGeneHover }) => {
  if (!matrix) return null;
  return (
    <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden flex flex-col mb-12 w-full">
      <div className="p-5 border-b border-slate-200 bg-slate-50 flex justify-between items-center">
        <div>
          <h3 className="font-black text-slate-700 text-sm uppercase tracking-widest">{matrix.title}</h3>
          <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest">{matrix.rows.length} Exp • {matrix.columns.length} Genes</span>
        </div>
        <button onClick={() => exportMatrixToCSV(matrix)} className="bg-white border border-slate-200 text-slate-600 px-4 py-2.5 rounded-xl hover:bg-slate-50 hover:text-indigo-600 transition-all active:scale-95 flex items-center gap-2 group">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 group-hover:scale-110" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M4 16v1a2 2 0 002 2h12a2 2 0 002-2v-1m-4-4l-4 4m0 0l-4-4m4 4V4" /></svg>
          <span className="text-[10px] font-black uppercase tracking-widest">CSV</span>
        </button>
      </div>
      <div className="overflow-x-auto overflow-y-auto custom-scrollbar max-h-[600px]">
        <table className="w-full min-w-max text-left text-[11px] border-collapse">
          <thead className="bg-slate-50 sticky top-0 z-20">
            <tr>
              <th className="px-5 py-3 border-b border-r bg-slate-50 sticky left-0 font-black text-slate-500 uppercase tracking-widest w-48 min-w-[220px]">Experiment</th>
              {matrix.columns.map(col => {
                return (
                  <th 
                    key={col} 
                    className="px-4 py-3 border-b font-bold text-slate-500 min-w-[120px] text-center whitespace-nowrap uppercase tracking-widest cursor-help"
                    onMouseEnter={(e) => onGeneHover && onGeneHover(col, e.clientX, e.clientY)}
                    onMouseLeave={() => onGeneHover && onGeneHover(null, 0, 0)}
                  >
                    {col}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>{matrix.rows.map(exp => <tr key={exp} className="hover:bg-slate-50 transition-colors"><td className="px-5 py-2.5 border-b border-r bg-white sticky left-0 z-10 font-bold text-slate-500 truncate text-[10px]">{exp}</td>{matrix.columns.map(col => { const val = matrix.data[exp]?.[col]; const numVal = typeof val === 'number' ? val : 0; return <td key={col} className={`px-4 py-2.5 border-b text-center font-black ${monochromeMode ? (numVal !== 0 ? 'bg-slate-100 text-slate-800' : '') : (numVal > 0 ? 'bg-yellow-50 text-yellow-800' : numVal < 0 ? 'bg-blue-50 text-blue-800' : '')}`}>{val ?? ''}</td>; })}</tr>)}</tbody>
        </table>
      </div>
    </div>
  );
});

const UMAPPlot = React.memo<{ 
  projections: number[][]; 
  labels: string[]; 
  title: string; 
  rootNode: ClusterNode;
  cutHeight: number;
  type?: 'exp' | 'gene';
  species?: Species;
  onGeneHover?: (gene: string | null, x: number, y: number) => void;
  highlightedGene?: string;
  experimentColorMap?: Record<string, string>;
  monochromeMode?: boolean;
}>(({ projections, labels, title, rootNode, cutHeight, type = 'exp', species = 'Human', onGeneHover, highlightedGene, experimentColorMap, monochromeMode = false }) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  assignClusters(rootNode, cutHeight);
  const clusterMap = useMemo(() => {
    const map = new Map<number, number | undefined>();
    const traverse = (node: ClusterNode) => {
      if (!node.left && !node.right) {
        map.set(node.indices[0], node.clusterId);
      } else {
        if (node.left) traverse(node.left);
        if (node.right) traverse(node.right);
      }
    };
    traverse(rootNode);
    return map;
  }, [rootNode, cutHeight]);

  if (!projections || !projections.length) return <div className="h-64 flex items-center justify-center text-slate-300 font-bold text-xs uppercase tracking-widest">Calculating UMAP...</div>;

  const minX = Math.min(...projections.map(p => p[0]));
  const maxX = Math.max(...projections.map(p => p[0]));
  const minY = Math.min(...projections.map(p => p[1]));
  const maxY = Math.max(...projections.map(p => p[1]));
  const padding = 60;
  const width = 800;
  const height = 500;
  const scaleX = (x: number) => padding + ((x - minX) / (maxX - minX || 1)) * (width - 2 * padding);
  const scaleY = (y: number) => padding + ((y - minY) / (maxY - minY || 1)) * (height - 2 * padding);

  const presenceInMatrix = highlightedGene ? labels.some(l => l === highlightedGene || l.startsWith(highlightedGene + " (")) : true;

  const downloadPNG = () => {
    if (!svgRef.current) return;
    exportToPNG(svgRef.current, `${title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_umap.png`);
  };

  const downloadSVGPlot = () => {
    if (!svgRef.current) return;
    downloadSVG(svgRef.current, `${title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_umap.svg`);
  };

  const handleInternalHover = (idx: number | null, e?: React.MouseEvent) => {
    setHoveredIdx(idx);
    if (type === 'gene' && onGeneHover) {
      if (idx !== null && e) {
        onGeneHover(labels[idx], e.clientX, e.clientY);
      } else {
        onGeneHover(null, 0, 0);
      }
    }
  };

  return (
    <div className="bg-white rounded-[48px] border border-slate-200 shadow-sm p-12 flex flex-col items-center group relative overflow-hidden transition-all hover:shadow-xl animate-in fade-in zoom-in-95 duration-700 mx-auto w-full">
      <div className="flex justify-between items-start w-full mb-10">
        <div className="text-left">
          <h4 className="text-[12px] font-black text-slate-400 uppercase tracking-[0.4em] leading-none mb-2">{title}</h4>
          <p className={`text-[10px] font-black ${type === 'exp' ? 'text-indigo-400' : 'text-emerald-400'} uppercase tracking-widest`}>Dimensionality Projection • Cluster-Synced</p>
          {!presenceInMatrix && highlightedGene && (
            <p className="text-[10px] font-black text-rose-500 uppercase tracking-widest animate-pulse mt-2">Not present in filtered set</p>
          )}
        </div>
        <div className="flex gap-2">
          <button onClick={downloadSVGPlot} className="bg-emerald-600 text-white px-4 py-2 rounded-xl hover:bg-emerald-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <Share2 className="w-3.5 h-3.5" />
            <span className="text-[10px] font-black uppercase tracking-widest">SVG</span>
          </button>
          <button onClick={downloadPNG} className="bg-teal-600 text-white px-4 py-2 rounded-xl hover:bg-teal-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <Download className="w-3.5 h-3.5" />
            <span className="text-[10px] font-black uppercase tracking-widest">PNG</span>
          </button>
        </div>
      </div>
      <svg ref={svgRef} width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="overflow-visible w-full h-auto">
        <rect width={width} height={height} fill="#f8fafc" rx="48" />
        {projections.map((p, i) => {
          const clusterId = clusterMap.get(i);
          const label = labels[i];
          const isHighlighted = highlightedGene && (label === highlightedGene || label.startsWith(highlightedGene + " ("));
          // Use experimentColorMap for experiments, otherwise use cluster colors
          let color = '#cbd5e1';
          if (isHighlighted) {
            color = monochromeMode ? '#000000' : '#f59e0b';
          } else if (monochromeMode) {
            color = '#334155';
          } else if (cutHeight > 0 && clusterId !== undefined) {
            color = CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
          } else if (type === 'exp' && experimentColorMap) {
            color = experimentColorMap[label] || '#cbd5e1';
          } else if (clusterId !== undefined) {
            color = CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
          }
          
          return (
            <React.Fragment key={i}>
              {isHighlighted && (
                <circle 
                  cx={scaleX(p[0])} 
                  cy={scaleY(p[1])} 
                  r={25} 
                  fill={monochromeMode ? "#000000" : "#f59e0b"} 
                  opacity="0.3" 
                  className="animate-ping" 
                />
              )}
              <circle 
                cx={scaleX(p[0])} 
                cy={scaleY(p[1])} 
                r={isHighlighted ? 15 : (hoveredIdx === i ? 15 : 9)} 
                fill={color} 
                stroke="white"
                strokeWidth={isHighlighted || hoveredIdx === i ? 5 : 3}
                className="transition-all duration-300 cursor-crosshair drop-shadow-md"
                onMouseEnter={(e) => handleInternalHover(i, e)}
                onMouseLeave={() => handleInternalHover(null)}
                opacity={isHighlighted ? 1 : (hoveredIdx === null || hoveredIdx === i ? 1 : 0.15)}
              />
            </React.Fragment>
          );
        })}
      </svg>
      {hoveredIdx !== null && (
        <div className="absolute top-12 left-12 right-12 bg-white/95 backdrop-blur-xl border border-slate-200 p-6 rounded-3xl shadow-2xl z-20 animate-in fade-in slide-in-from-top-4 pointer-events-none overflow-hidden">
          <p className="text-[11px] font-black text-slate-400 uppercase tracking-[0.2em] mb-2">Subject Identifier</p>
          <div className="flex items-center gap-2 mb-2">
            <p className="text-xl font-black text-slate-900 truncate leading-tight">{labels[hoveredIdx]}</p>
          </div>
          <div className="flex items-center gap-3 mt-4">
            <div 
              className="w-4 h-4 rounded-full border-2 border-white ring-2 ring-slate-100" 
              style={{ backgroundColor: monochromeMode ? '#334155' : (clusterMap.get(hoveredIdx) !== undefined ? CLUSTER_COLORS[clusterMap.get(hoveredIdx)! % CLUSTER_COLORS.length] : '#ccc') }} 
            />
            <p className="text-[12px] font-black text-indigo-600 uppercase tracking-widest">
              Associated Cluster {clusterMap.get(hoveredIdx) ?? 'N/A'}
            </p>
          </div>
        </div>
      )}
    </div>
  );
});

const TECHNICAL_MANUAL_MD = `
# Technical Manual & Scientific Methodology

### I. Computational Framework
The Toxicogenomics Workbench employs a Multi-Dimensional Transcriptomic Analysis (MDTA) framework designed to deconvolute "stacked" datasets containing heterogeneous experimental variables (Tissue, Time, Route, Compound).

### II. The Ranking Engine: Direction-Adjusted Inverse Rank (DIAR)
To identify critical toxicological biomarkers, the workbench implements a composite metric known as the **Direction-Adjusted Inverse Rank (DIAR)**. For each experiment context, genes are evaluated across both potency and efficacy dimensions to calculate a composite score:

#### 1. Pre-Filtering (Fold Change Threshold)
Before ranking occurs, users can establish a **Minimum absolute Fold Change ($|FC|$) threshold**. Any gene with an absolute fold change value strictly less than this threshold is completely filtered out from the active ranking subset of that experiment, focusing downstream calculations on high-confidence biological signals.

#### 2. Efficacy Dimension (Fold Change Rank)
* **Sorting Rule**: Within each experiment context, processed genes are sorted in descending order based on their absolute fold-change value: $|FC_1| \ge |FC_2| \ge \dots \ge |FC_M|$. 
* **Inverse Rank Assignment**: To ensure that the strongest efficacy responses receive the highest visual and numerical priority, an **Inverse Rank** is used. If we select the top $K$ genes (as specified by the $Top\ N$ parameter):
  * The gene with the highest absolute fold change (first in sorted list) receives the **largest inverse rank value** ($K$).
  * The 2nd gene receives an inverse rank of $K - 1$, and so on, down to the $K$-th gene which receives an inverse rank of $1$.
  * All genes ranking below $K$ (or not falling within the selected top $K$) are not assigned an inverse rank (they are null-weighted, yielding an inverse rank value of $0$). If $Top\ N$ is set to "All", the maximum rank $K$ equals the total number of qualified genes in that experiment.

#### 3. Potency Dimension (BMD Rank)
* **Sorting Rule**: Low Benchmark Dose (BMD) values indicate higher biological potency and sensitivity. Therefore, genes are sorted in ascending order of their BMD values: $BMD_1 \le BMD_2 \le \dots \le BMD_M$.
* **Inverse Rank Assignment**: Consistent with the efficacy scale, the most potent gene (the lowest BMD) is assigned the **largest inverse rank** ($K$). The 2nd lowest BMD receives $K-1$, down to the $K$-th lowest BMD which receives $1$. Any genes outside the top $K$ are null-weighted with a rank of $0$.

#### 4. Top $K$ Selection Timeline
A critical design choice of DIAR is **whether the inverse rank is calculated before or after selecting the top $K$**.
* The inverse rank is calculated **during the selection of the top $K$**. The sorted arrays are truncated to the top $K$ elements first, and integer ranks ranging from $K$ down to $1$ are assigned exclusively to those top $K$ elements.
* This means that rank values are relative to their membership within the top $K$. A gene that is outside the top $K$ is treated as $0$ for that respective metric before the final merging.

#### 5. Composite Merged Rank Formula & Reversal
* The individual efficacy inverse rank ($R_{FC}$) and potency inverse rank ($R_{BMD}$) are averaged to create a **Merged Rank**:
  $$\text{Merged Rank} = \frac{R_{FC} + R_{BMD}}{2}$$
* This merged rank represents the overall response strength. Since both $R_{FC}$ and $R_{BMD}$ are inverse ranks (where largest represents the strongest), **a larger Merged Rank represents a stronger response**, whereas a smaller Merged Rank represents a weaker response.

#### 6. Directional Adjustment
* The direction of regulation is detected from the mapped direction column (e.g., UP, DOWN, etc.). Let $D = 1$ for upward regulation and $D = -1$ for downward regulation.
* The final **Direction-Adjusted Inverse Rank (DIAR)** is calculated by multiplying the Merged Rank by the direction multiplier:
  $$\text{DIAR} = \text{Merged Rank} \times D$$
* Consequently, highly active UP-regulated genes have large positive DIAR values (up to $+K$), highly active DOWN-regulated genes have large negative DIAR values (down to $-K$), and inactive or non-top-$K$ genes have a DIAR value of $0$.

#### 7. Handling of Ties
* During the sorting steps for Fold Change and BMD, ties are resolved implicitly and stably based on the original row order of the parsed file lines. No fractional ranks (e.g., $1.5$, $1.5$) are calculated; the stable sorting assigns consecutive unique integer inverse ranks to adjacent rows.

#### 8. Handling of Missing or Zero Values
* **Missing Fold-Change or BMD**: Any missing or non-numeric cells in the fold-change or BMD columns are parsed as $0$.
* **BMD Zero-Handling**: If BMD is missing or set to $0$, it will sort to the very front of the ascending BMD list (representing the most potent/lowest dose, $BMD=0$).
* **Fold-Change Zero-Handling**: If Fold Change is missing or set to $0$, it will sort to the very bottom of the descending absolute fold-change list (representing the weakest response, $|FC|=0$).

### III. Hierarchical Clustering & Cut Mechanism
* **Distance Metrics:** The workbench supports two dynamic, user-selectable distance measures for constructing similarity relationships:
  * **Pearson Correlation Distance ($d = 1 - r$):** Focuses on trend/profile similarity, grouping profiles that exhibit similar relative changes (upward or downward directions) across biological variables regardless of their absolute magnitude.
  * **Euclidean Distance ($d = \sqrt{\sum(x_i - y_i)^2}$):** Measures the absolute spatial distance between data vectors. This metric accounts for both profile pattern and the absolute magnitude of gene expression changes, which is critical for dose-response sensitivity modeling.
* **Linkage:** Employs the UPGMA method for robust hierarchical assembly.
* **Singleton Harmonization (Logic B):** To maintain visual consistency, every experiment (including singletons) is assigned a unique Cluster ID and a synchronized color from a categorical scale. This ensures "Lot-to-Lot" visual identity across Heatmaps, Line Plots, and UMAP projections.
* **Cut Mechanism:** The radial dendrogram partition uses a distance threshold (cut-line). Cutting the tree at a specific height partitions branches into distinct clusters based on their hierarchical distance. Branches remaining above the cut-line are merged into parent groups, while those branching below are delineated as unique clusters based on their internal correlation profile. This allows users to dynamically adjust cluster granularity: a lower cut-height increases the number of clusters (finer resolution), while a higher cut-height collapses clusters (broader groups).

### IV. Co-Clustering & Consensus Clustering Methodology

Consensus clustering is a meta-clustering approach designed to assess the stability and robustness of experiment-to-experiment groupings across multiple variable feature sizes. By iteratively clustering the dataset under varying feature dimensions, the workbench identifies highly resilient, subset-invariant relationships that are less prone to single-run feature selection noise.

#### 1. Creation of Substrate Data & Biological Metrics
Before clustering begins, a mapped substrate data matrix is established from user-supplied transcriptomic files:
* **Pre-Filtering (Fold Change Gate):** Mapped columns undergo filtering using the user-defined **Minimum absolute Fold Change ($|FC|$) threshold**. Features that fail to meet this gate are excluded or null-weighted, shielding the downstream clustering algorithm from low-magnitude transcriptomic noise.
* **Biological Metrics (Substrate Dimensions):** Users can define what biological substrate values form the clustering vectors:
  * **FC (Fold Change):** Captures the efficacy dimension. Vectors are populated with the direction-adjusted fold-change values or fold-change ranks.
  * **BMD (Benchmark Dose):** Captures the potency/sensitivity dimension. Since lower BMD values represent higher toxicological potency, values are processed as the inverse benchmark dose ($1/\text{BMD}$) adjusted by the direction of regulation.
  * **Merged (FC and BMD):** Projects both dimensions concurrently. To prevent signal masking, each gene is split into two independent features—labeled with '(FC)' or '(BMD)' suffixes—maintaining separate potency and efficacy coordinate scales in the same vector space.

#### 2. Input Matrix Scope & Recurrence Filtering
The consensus calculations can be restricted using four distinct matrix scopes:
* **Global Rank:** Uses the absolute Direction-Adjusted composite ranks calculated globally across all mapped elements.
* **Global Value:** Uses the raw Direction-Adjusted values (Fold Change or $1/\text{BMD}$) directly.
* **Reoccurring Rank / Value:** Implements an additional statistical filter that retains only those features present in more than one experiment (frequency $> 1$). Transient, single-experiment biomarker anomalies are discarded, forcing the clustering models to focus on recurring patterns of co-regulation.

#### 3. Stepwise Consensus Clustering Algorithm & Exact Procedure
Once the substrate matrix is prepared, the co-clustering pipeline executes the following rigorous mathematical sequence:

* **Step 1: Subset Generation**
  The algorithm iterates over a list of user-configurable feature subset sizes (e.g., $N = [10, 25, 50, 100, 200]$). For each size $N$, the top $N$ ranked features of the substrate data (such as Fold Change or BMD ranks) are extracted.
* **Step 2: Target Cluster Formulation ($C$)**
  For each subset run, a target number of robust, multi-branch clusters ($C$) is formulated based on the total number of experiments ($n$):
  $$C = \max\left(1, \text{round}\left(\sqrt{\frac{n}{2}}\right)\right)$$
  This dynamic formulation scales the cluster resolution appropriately with sample density.
* **Step 3: Hierarchical Partitioning (The Exact Sub-Clustering Procedure)**
  * **Zero-Filling & Alignment**: The substrate dataset is aligned such that each experiment is represented as a vector of length equal to the extracted top-$N$ feature set, and any features not meeting the rank criteria are assigned a value of $0$.
  * **Distance Matrix Computation**: An all-to-all pairwise distance matrix of size $n \times n$ between experiments is computed. The user can select either:
    * **Pearson Correlation Distance**: $d(x, y) = 1 - r_{xy}$, where $r_{xy}$ is the Pearson product-moment correlation coefficient. This focuses strictly on pattern/shape similarity.
    * **Euclidean Distance**: $d(x, y) = \sqrt{\sum (x_i - y_i)^2}$, measuring absolute coordinate discrepancies.
  * **Agglomerative Tree Construction**: A hierarchical dendrogram is built from the distance matrix using the **UPGMA (Unweighted Pair Group Method with Arithmetic Mean)** linkage algorithm. Under UPGMA, the distance between any two clusters $A$ and $B$ is the average of all pairwise distances between their member elements:
    $$D(A, B) = \frac{1}{|A| \cdot |B|} \sum_{x \in A} \sum_{y \in B} d(x, y)$$
  * **Dynamic Partitioning & Target Resolving**: The hierarchical tree is traversed to partition the $n$ experiments into exactly $C$ clusters. This is solved dynamically by the 'partitionTreeByDistance' routine, which finds the precise branch heights to cut. Singletons (clusters consisting of only a single experiment) are collapsed where necessary, and clusters containing 2 or more experiments are classified as multi-branch clusters.
* **Step 4: Grouping Matrix Update**
  For each experiment, its assigned cluster index (ranging from $0$ to $C-1$) at subset size $N$ is recorded in an $n \times |Subsets|$ Grouping Matrix.
* **Step 5: Co-Clustering Frequency Compiling (Co-occurrence Accumulation)**
  * The algorithm compiles an $n \times n$ **Symmetric Co-Clustering Frequency Matrix**.
  * For every unique pair of experiments $(i, j)$, the co-occurrence frequency value $F_{i,j}$ represents the number of subset runs where experiment $i$ and experiment $j$ were partitioned into the exact same cluster:
    $$F_{i, j} = \sum_{s \in \text{Subsets}} \mathbb{I}(\text{Cluster}(i, s) = \text{Cluster}(j, s) \neq -1)$$
    where $\mathbb{I}$ is the indicator function.
  * The diagonal cells $F_{i, i}$ are assigned the maximum possible value, which is equal to the total number of subsets analyzed (e.g., $5$ if 5 subset sizes are evaluated).
* **Step 6: Consensus Tree Construction & Leaf Reordering**
  * **Consensus Profile Vectors**: To determine the final structural ordering of the consensus heatmap, each row of the compiled $F$ matrix is treated as a high-dimensional "consensus profile" vector of length $n$.
  * **Consensus Distance Metric**: A final round of hierarchical clustering is performed on these frequency profile vectors using **Euclidean distance**:
    $$d_{\text{consensus}}(i, j) = \sqrt{\sum_{k=1}^n (F_{i, k} - F_{j, k})^2}$$
    Euclidean distance is the mathematically optimal choice here, as it directly quantifies the differences in discrete co-occurrence counts across all other experiments.
  * **UPGMA Linkage & Sorting**: The consensus distance matrix is clustered using **UPGMA average linkage** to produce a final consensus dendrogram. The experiments are sorted according to this final tree's leaf order, grouping experiments with highly congruent co-clustering patterns together. This resulting ordering creates the highly structured, blocked layout visible in the co-clustering consensus heatmap.

### V. Spatial Projection (UMAP)
High-dimensional gene-rank matrices are projected into 2D space using Uniform Manifold Approximation and Projection (UMAP). This allows for the visual identification of "Experiment Signatures," where spatial proximity correlates with shared toxicological modes of action.

### VI. Mechanistic Interpretation (LLM)
The Interpretation Tab utilizes a Large Language Model (LLM) to generate objective narratives.
* **Potency vs. Efficacy:** The LLM is instructed to distinguish between High-Potency Initiators (low BMD, low/mod FC) and High-Efficacy Effectors (mod BMD, high FC).
* **Contextual Grounding:** Narratives are constrained by user-defined metadata: Target Tissue (STP standard), Study Duration, and Route of Exposure.

### VII. Technical Specifications & Export
* **High-Fidelity Rendering:** Exports are generated via a 300 DPI off-screen canvas bridge.
* **Vector Precision:** SVG exports utilize a dynamic ViewBox to ensure dendrogram integrity and prevent label truncation.
* **PDF Export:** High-resolution PDF snapshots are supported for all main visual layouts.
* **Global State:** The Global Experiment Tree Cut acts as the single source of truth for color-coding across the entire environment.
`;

import { jsPDF } from "jspdf";
import html2canvas from "html2canvas";

export const exportToPDF = async (elementId: string, filename: string) => {
  const element = document.getElementById(elementId);
  if (!element) return;

  const canvas = await html2canvas(element, { scale: 2 });
  const imgData = canvas.toDataURL("image/png");
  const pdf = new jsPDF("l", "px", [canvas.width, canvas.height]);
  pdf.addImage(imgData, "PNG", 0, 0, canvas.width, canvas.height);
  pdf.save(`${filename}.pdf`);
};

const DocumentationTab: React.FC = () => (
  <div className="space-y-8 animate-in fade-in duration-700 pb-16">
    <div className="bg-white p-12 rounded-[48px] border border-slate-200 shadow-sm prose prose-slate max-w-none">
      <div className="markdown-body">
        <ReactMarkdown>{TECHNICAL_MANUAL_MD}</ReactMarkdown>
      </div>
    </div>
  </div>
);

const calculatePearson = (vec1: number[], vec2: number[], zeroCensored: boolean): number => {
  if (!vec1 || !vec2 || vec1.length === 0 || vec2.length === 0) return 0;
  let x: number[] = [];
  let y: number[] = [];

  if (zeroCensored) {
    // Only include pairs where at least one is non-zero
    for (let i = 0; i < Math.min(vec1.length, vec2.length); i++) {
      if (vec1[i] !== 0 || vec2[i] !== 0) {
        x.push(vec1[i]);
        y.push(vec2[i]);
      }
    }
  } else {
    x = vec1;
    y = vec2;
  }

  if (!x || x.length < 2) return 0;

  const n = x.length;
  const sumX = x.reduce((a, b) => a + b, 0);
  const sumY = y.reduce((a, b) => a + b, 0);
  const sumXY = x.reduce((a, b, i) => a + b * y[i], 0);
  const sumX2 = x.reduce((a, b) => a + b * b, 0);
  const sumY2 = y.reduce((a, b) => a + b * b, 0);

  const num = n * sumXY - sumX * sumY;
  const den = Math.sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY));

  if (den === 0) return 0;
  return num / den;
};

const SimilarityLinePlot = React.memo<{
  matrix: MatrixObject;
  settings: {
    refExp: string;
    labelSize: number;
    xFontSize: number;
    xTitle: string;
    dotSize: number;
  };
  isZeroFilled: boolean;
  experimentColorMap: Record<string, string>;
  monochromeMode?: boolean;
}>(({ matrix, settings, isZeroFilled, experimentColorMap, monochromeMode = false }) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const [labelPositions, setLabelPositions] = useState<Record<string, { x: number, y: number }>>({});
  const [bounds, setBounds] = useState({ left: 1.0, right: 0.0 });

  const data = useMemo(() => {
    if (!matrix || !settings.refExp || !matrix.rows.includes(settings.refExp)) return [];
    
    const refData = matrix.rows.map(row => {
      const vec: number[] = matrix.columns.map(col => {
        const val = matrix.data[row]?.[col];
        return typeof val === 'number' ? val : 0;
      });
      return { name: row, vec };
    });

    const reference = refData.find(d => d.name === settings.refExp);
    if (!reference) return [];
    
    return refData.map(d => {
      const correlation = calculatePearson(reference.vec, d.vec, !isZeroFilled);
      return { name: d.name, correlation };
    });
  }, [matrix, settings.refExp, isZeroFilled]);

  // Initialize bounds based on data
  useEffect(() => {
    if (data.length > 0) {
      const minCorr = d3.min(data, (d: any) => d.correlation) ?? 0;
      const defaultEnd = (minCorr as number) < -0.01 ? -1 : 0;
      setBounds({ left: 1.0, right: defaultEnd });
    }
  }, [data]);

  useEffect(() => {
    if (!svgRef.current || data.length === 0) return;

    const margin = { top: 150, right: 80, bottom: 100, left: 80 };
    const width = 1100 - margin.left - margin.right;
    const height = 400 - margin.top - margin.bottom;
    const centerY = height / 2;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const g = svg.append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleLinear()
      .domain([bounds.left, bounds.right])
      .range([0, width]);

    // Baseline - ensure it spans the full visual width of the scale
    g.append("line")
      .attr("x1", 0)
      .attr("y1", centerY)
      .attr("x2", width)
      .attr("y2", centerY)
      .attr("stroke", "#1e293b")
      .attr("stroke-width", 4)
      .attr("stroke-linecap", "round");

    // X-Axis
    const xAxis = g.append("g")
      .attr("transform", `translate(0,${centerY + 20})`)
      .call(d3.axisBottom(x).ticks(10).tickFormat(d3.format(".1f")));

    xAxis.select(".domain").remove();
    xAxis.selectAll("line").attr("stroke", "#94a3b8");
    xAxis.selectAll("text")
      .style("font-size", `${settings.xFontSize}px`)
      .style("font-weight", "bold")
      .style("fill", "#64748b");

    // X-Axis Title
    g.append("text")
      .attr("x", width / 2)
      .attr("y", centerY + 80)
      .attr("text-anchor", "middle")
      .style("font-size", "14px")
      .style("font-weight", "black")
      .style("text-transform", "uppercase")
      .style("letter-spacing", "0.1em")
      .style("fill", "#1e293b")
      .text("Pearson Correlation");

    // Dots
    const dots = g.selectAll(".dot")
      .data(data as any[])
      .enter()
      .append("circle")
      .attr("cx", (d: any) => x(d.correlation))
      .attr("cy", centerY)
      .attr("r", (d: any) => d.name === settings.refExp ? settings.dotSize * 1.5 : settings.dotSize)
      .attr("fill", (d: any) => monochromeMode ? "#334155" : (experimentColorMap[d.name] || "#1e293b"))
      .attr("stroke", "#666666")
      .attr("stroke-width", 1.5)
      .style("filter", "drop-shadow(0 2px 4px rgba(0,0,0,0.1))");

    // Labels
    const labelsGroup = g.append("g");
    
    // Prepare nodes for force simulation
    const nodes = data.map((d, i) => {
      const startX = x(d.correlation);
      const saved = labelPositions[d.name];
      
      return {
        id: d.name,
        name: d.name,
        correlation: d.correlation,
        startX: startX,
        x: saved ? saved.x : startX,
        y: saved ? saved.y : -60 - (i % 5) * 40, // Smart initial staggering
        fx: saved ? saved.x : null, // Fix if manually dragged
        fy: saved ? saved.y : null,
        isReference: d.name === settings.refExp
      };
    });

    // Run force simulation to resolve overlaps
    const simulation = d3.forceSimulation(nodes as any)
      .force("x", d3.forceX((d: any) => d.startX).strength(1))
      .force("y", d3.forceY(-80).strength(0.05)) // Expand vertical range
      .force("collide", d3.forceCollide().radius(settings.labelSize * 2.5)) // Increase collision force with buffer
      .stop();

    // Run simulation for a few ticks
    for (let i = 0; i < 120; ++i) simulation.tick();

    nodes.forEach((d: any) => {
      const startX = d.startX;
      const startY = centerY;
      
      const labelG = labelsGroup.append("g")
        .style("cursor", "move");

      const calloutLine = labelG.append("line")
        .attr("x1", startX)
        .attr("y1", startY)
        .attr("x2", d.x)
        .attr("y2", d.y)
        .attr("stroke", "#94a3b8")
        .attr("stroke-width", 1.5)
        .attr("opacity", 0.6);

      const labelRect = labelG.append("rect")
        .attr("rx", 6)
        .attr("ry", 6)
        .attr("fill", "white")
        .attr("stroke", monochromeMode ? "#334155" : (experimentColorMap[d.name] || "#94a3b8"))
        .attr("stroke-width", 2)
        .style("filter", "drop-shadow(0 4px 6px rgba(0,0,0,0.05))");

      const labelText = labelG.append("text")
        .attr("text-anchor", "middle")
        .attr("dominant-baseline", "middle")
        .style("font-size", `${settings.labelSize}px`)
        .style("font-weight", "bold")
        .style("fill", "#475569")
        .text(d.name);

      const updateLabelPos = (nx: number, ny: number) => {
        const bbox = labelText.node()?.getBBox();
        if (bbox) {
          const padding = 12;
          const rw = bbox.width + padding * 2;
          const rh = bbox.height + padding;
          labelRect
            .attr("x", nx - rw / 2)
            .attr("y", ny - rh / 2)
            .attr("width", rw)
            .attr("height", rh);
          labelText.attr("x", nx).attr("y", ny);
          calloutLine.attr("x2", nx).attr("y2", ny);
        }
      };

      updateLabelPos(d.x, d.y);

      const drag = d3.drag<SVGGElement, any>()
        .on("drag", (event) => {
          updateLabelPos(event.x, event.y);
        })
        .on("end", (event) => {
          setLabelPositions(prev => ({ ...prev, [d.name]: { x: event.x, y: event.y } }));
        });

      labelG.call(drag as any);
    });

  }, [data, settings.labelSize, settings.xFontSize, settings.xTitle, settings.dotSize, settings.refExp, labelPositions, bounds, experimentColorMap, monochromeMode]);

  const downloadPNG = () => {
    if (!svgRef.current) return;
    exportToPNG(svgRef.current, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_similarity.png`);
  };

  const downloadSVGPlot = () => {
    if (!svgRef.current) return;
    downloadSVG(svgRef.current, `${matrix.title.replace(/[^a-z0-9]/gi, '_').toLowerCase()}_similarity.svg`);
  };

  return (
    <div className="bg-white rounded-[32px] border border-slate-200 shadow-sm overflow-hidden mb-12">
      <div className="p-6 border-b border-slate-100 bg-slate-50/50 flex justify-between items-center">
        <div>
          <h3 className="text-sm font-black text-slate-700 uppercase tracking-widest">{matrix.title} - Relative Similarity</h3>
          <p className="text-[10px] text-slate-400 font-bold mt-1 uppercase tracking-wider">Reference: {settings.refExp || 'None Selected'}</p>
        </div>
        <div className="flex gap-2">
          <button onClick={downloadSVGPlot} className="bg-emerald-600 text-white px-4 py-2 rounded-xl hover:bg-emerald-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <Share2 className="w-3.5 h-3.5" />
            <span className="text-[10px] font-black uppercase tracking-widest">SVG</span>
          </button>
          <button onClick={downloadPNG} className="bg-teal-600 text-white px-4 py-2 rounded-xl hover:bg-teal-700 transition-all shadow-md active:scale-95 flex items-center gap-2 group">
            <Download className="w-3.5 h-3.5" />
            <span className="text-[10px] font-black uppercase tracking-widest">PNG</span>
          </button>
        </div>
      </div>
      
      {settings.refExp && (
        <div className="px-6 py-3 bg-slate-50/30 border-b border-slate-100 flex items-center gap-8">
          <div className="flex items-center gap-3 flex-1">
            <span className="text-[9px] font-black text-slate-400 uppercase tracking-widest">Left Limit</span>
            <input 
              type="range" min="-1" max="1" step="0.01" 
              value={bounds.left} 
              onChange={(e) => setBounds(p => ({ ...p, left: parseFloat(e.target.value) }))}
              className="flex-1 accent-indigo-600 h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer"
            />
            <span className="text-[10px] font-bold text-slate-600 w-10">{bounds.left.toFixed(2)}</span>
          </div>
          <div className="flex items-center gap-3 flex-1">
            <span className="text-[9px] font-black text-slate-400 uppercase tracking-widest">Right Limit</span>
            <input 
              type="range" min="-1" max="1" step="0.01" 
              value={bounds.right} 
              onChange={(e) => setBounds(p => ({ ...p, right: parseFloat(e.target.value) }))}
              className="flex-1 accent-indigo-600 h-1 bg-slate-200 rounded-lg appearance-none cursor-pointer"
            />
            <span className="text-[10px] font-bold text-slate-600 w-10">{bounds.right.toFixed(2)}</span>
          </div>
          <button 
            onClick={() => {
              const minCorr = d3.min(data, (d: any) => d.correlation) ?? 0;
              const defaultEnd = (minCorr as number) < -0.01 ? -1 : 0;
              setBounds({ left: 1.0, right: defaultEnd });
            }}
            className="text-[9px] font-black text-indigo-600 uppercase hover:text-indigo-700 transition-colors"
          >
            Reset
          </button>
        </div>
      )}

      <div className="p-8 overflow-x-auto custom-scrollbar">
        {settings.refExp ? (
          <svg ref={svgRef} width="1100" height="400" className="mx-auto" />
        ) : (
          <div className="h-[400px] flex flex-col items-center justify-center text-slate-300 space-y-4">
            <LineChart className="w-12 h-12 opacity-20" />
            <p className="font-black text-[10px] uppercase tracking-[0.2em]">Select a reference experiment to generate similarity plot</p>
          </div>
        )}
      </div>
    </div>
  );
});

const STP_ORGANS = [
  "Liver", "Kidney", "Lung", "Heart", "Brain", "Spleen", "Thymus", 
  "Adrenal Gland", "Testes", "Ovary", "Thyroid Gland", "Pituitary Gland", 
  "Pancreas", "Stomach", "Large Intestine", "Small Intestine", "Skin", 
  "Muscle", "Bone Marrow"
].sort();

const EXPOSURE_DURATIONS = ["1 Day", "5 Days", "7 Days", "14 Days", "28 Days", "90 Days"];
const STUDY_AGES = ["3 Weeks", "4 Weeks", "5 Weeks", "6 Weeks", "8 Weeks", "9 Weeks"];
const STUDY_SEXES = ["Male", "Female"];
const EXPOSURE_ROUTES = ["Gavage", "Diet", "Inhalation"];

const MatrixSelector: React.FC<{ 
  selected: string, 
  onChange: (key: string) => void, 
  matrices: any, 
  clusteringResults?: any 
}> = ({ selected, onChange, matrices, clusteringResults }) => {
  if (!matrices) return null;

  const groups = [
    { title: "Global Rank", color: "indigo", keys: ['fcMatrix', 'fcMatrixZero', 'bmdMatrix', 'bmdMatrixZero', 'mergedMatrix', 'mergedMatrixZero'] },
    { title: "Global Value", color: "blue", keys: ['fcValueMatrix', 'fcValueMatrixZero', 'bmdValueMatrix', 'bmdValueMatrixZero', 'mergedValueMatrix', 'mergedValueMatrixZero'] },
    { title: "Recurring Rank", color: "emerald", keys: ['filteredFcMatrix', 'filteredFcMatrixZero', 'filteredBmdMatrix', 'filteredBmdMatrixZero', 'filteredMergedMatrix', 'filteredMergedMatrixZero'] },
    { title: "Recurring Value", color: "teal", keys: ['filteredFcValueMatrix', 'filteredFcValueMatrixZero', 'filteredBmdValueMatrix', 'filteredBmdValueMatrixZero', 'filteredMergedValueMatrix', 'filteredMergedValueMatrixZero'] }
  ];

  return (
    <div className="bg-white p-6 rounded-[32px] border border-slate-200 shadow-sm mb-8">
      <div className="flex flex-wrap gap-6">
        {groups.map((group, gIdx) => (
          <div key={gIdx} className="flex-1 min-w-[200px]">
            <h4 className={`text-[10px] font-black text-${group.color}-600 uppercase tracking-[0.2em] mb-3 ml-1`}>{group.title}</h4>
            <div className="flex flex-col gap-1">
              {group.keys.map(key => {
                const matrix = matrices[key];
                if (!matrix) return null;
                const isClustered = clusteringResults && clusteringResults[key];
                return (
                  <button
                    key={key}
                    onClick={() => onChange(key)}
                    className={`text-left px-4 py-2.5 rounded-xl text-[10px] font-black uppercase tracking-wider transition-all ${
                      selected === key 
                        ? `bg-${group.color}-600 text-white shadow-lg shadow-${group.color}-200` 
                        : `text-slate-500 hover:bg-${group.color}-50 hover:text-${group.color}-600`
                    }`}
                  >
                    <div className="flex justify-between items-center">
                      <span>{matrix.title.split('. ')[1] || matrix.title}</span>
                      {!isClustered && <span className="text-[8px] opacity-50 ml-2">No Cluster</span>}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'preview' | 'table' | 'matrices' | 'heatmaps' | 'consensus' | 'radial' | 'geneRadial' | 'expUmap' | 'geneUmap' | 'linePlots' | 'interpretation' | 'documentation'>('table');
  const [selectedMatrixKey, setSelectedMatrixKey] = useState<string>('mergedMatrix');
  const [rawFileContent, setRawFileContent] = useState<string>("");
  const [headerRowIndex, setHeaderRowIndex] = useState<number>(0);
  
  // Interpretation state
  const [interpretationMetadata, setInterpretationMetadata] = useState({
    tissue: "Liver",
    duration: "28 Days",
    age: "8 Weeks",
    sex: "Male",
    route: "Gavage",
    selectedExp: ""
  });
  const [generatedNarrative, setGeneratedNarrative] = useState<string>("");
  const [isGeneratingNarrative, setIsGeneratingNarrative] = useState(false);
  const [systemInstruction, setSystemInstruction] = useState<string>(
    "You are a molecular toxicologist. Provide a coldly rational, objective narrative explaining the probable toxicological mode of action (MOA) based on the following gene expression data. For every gene provided, integrate a dual-dimension analysis: evaluate 'Potency' by examining Benchmark Dose (BMD) values to identify early-onset triggers, and 'Efficacy' by analyzing the magnitude of Fold Change (FC) to determine the intensity of the biological response. Focus on pathway activation, cellular stress, and organ-specific pathology, acknowledging sex-specific biological responses (e.g., hormonal influences or dimorphic metabolic profiles) where relevant, and ensuring the narrative distinguishes between high-potency initiators and high-efficacy downstream effectors."
  );

  const [linePlotSettings, setLinePlotSettings] = useState({
    refExp: '',
    labelSize: 10,
    xFontSize: 10,
    xTitle: 'Experiments',
    dotSize: 4
  });
  const [heatmapSettings, setHeatmapSettings] = useState({
    dendroSize: 80,
    labelWidth: 160,
    colLabelHeight: 120,
    fontSize: 10,
    colorThreshold: 25,
    showXDendro: true,
    showYDendro: true
  });
  const [rawData, setRawData] = useState<RawRow[]>([]);
  const [headers, setHeaders] = useState<string[]>([]);
  const [topN, setTopN] = useState<number | 'All'>(25);
  const [fcThreshold, setFcThreshold] = useState<number>(0);
  const [fcLocalVal, setFcLocalVal] = useState<string>("0.00");
  const [mappings, setMappings] = useState<ColumnMapping>({ experiment: '', gene: '', foldChange: '', bmd: '', direction: '' });
  const [selectedSpecies, setSelectedSpecies] = useState<Species>('Rat');
  const [rankedData, setRankedData] = useState<RankedResult[]>([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [globalExpCutHeight, setGlobalExpCutHeight] = useState<number>(0);
  const [experimentColorMap, setExperimentColorMap] = useState<Record<string, string>>({});
  const [cutHeights, setCutHeights] = useState<Record<string, number>>({ fc: 0, bmd: 0, merged: 0, ffc: 0, fbmd: 0, fmerged: 0 });
  const [geneCutHeights, setGeneCutHeights] = useState<Record<string, number>>({ fc: 0, bmd: 0, merged: 0, ffc: 0, fbmd: 0, fmerged: 0 });
  const [distanceMetric, setDistanceMetric] = useState<'pearson' | 'euclidean'>('pearson');
  const [monochromeMode, setMonochromeMode] = useState(false);
  const [expUmapResults, setExpUmapResults] = useState<Record<string, number[][]>>({});
  const [geneUmapResults, setGeneUmapResults] = useState<Record<string, number[][]>>({});
  
  // Search & Enrichment state
  const [searchQuery, setSearchQuery] = useState("");
  const [enrichmentModal, setEnrichmentModal] = useState<{ 
    mode: 'single' | 'dual';
    species: Species;
    genes?: string[];
    upGenes?: string[];
    downGenes?: string[];
    title?: string;
    x: number; 
    y: number;
  } | null>(null);

  // --- Global Gene Info Tooltip State ---
  const [globalTooltip, setGlobalTooltip] = useState<{
    gene: string;
    experiment?: string;
    adjRank?: number | string;
    rawValue?: number;
    description: string | null;
    isLoading: boolean;
    x: number;
    y: number;
  } | null>(null);

  const fetchTimerRef = useRef<number | null>(null);

  const generateInterpretationPrompt = (experimentId: string) => {
    const expData = rankedData.filter(d => d.experiment === experimentId);
    // Sort by rank magnitude to get top 25
    const top25 = [...expData]
      .sort((a, b) => Math.abs(b.mergedRank) - Math.abs(a.mergedRank))
      .slice(0, 25);

    const geneList = top25.map(g => `- ${g.gene}: FC=${g.foldChange.toFixed(2)}, BMD=${g.bmd.toFixed(2)}, Rank=${g.mergedRank.toFixed(1)}`).join('\n');

    return `${systemInstruction}

Provide a toxicological interpretation relevant to the ${interpretationMetadata.sex} ${interpretationMetadata.tissue}, ${interpretationMetadata.duration} duration, and ${interpretationMetadata.age} at start of study via ${interpretationMetadata.route} exposure.

Study Metadata:
- Tissue: ${interpretationMetadata.tissue}
- Duration: ${interpretationMetadata.duration}
- Age at Study Start: ${interpretationMetadata.age}
- Sex: ${interpretationMetadata.sex}
- Route of Exposure: ${interpretationMetadata.route}
- Experiment ID: ${experimentId}

Top 25 Biomarkers (Ranked by Direction-Adjusted Potency):
${geneList}

Please structure your response as an "Executive Summary" with the following sections:
1. Probable Mode of Action (MOA)
2. Key Pathway Perturbations
3. Predicted Pathological Outcomes
4. Conclusion`;
  };

  const handleGenerateNarrative = async () => {
    if (!interpretationMetadata.selectedExp) return;
    
    setIsGeneratingNarrative(true);
    setGeneratedNarrative("");

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY! });
      const prompt = generateInterpretationPrompt(interpretationMetadata.selectedExp);
      
      const response = await ai.models.generateContent({
        model: "gemini-3-flash-preview",
        contents: prompt,
      });

      setGeneratedNarrative(response.text || "Failed to generate narrative.");
    } catch (error) {
      console.error("Narrative generation error:", error);
      setGeneratedNarrative("Error generating narrative. Please check your connection and try again.");
    } finally {
      setIsGeneratingNarrative(false);
    }
  };

  const downloadNarrative = () => {
    if (!generatedNarrative) return;
    const blob = new Blob([generatedNarrative], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `interpretation_${interpretationMetadata.selectedExp.replace(/[^a-z0-9]/gi, '_').toLowerCase()}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };
  const handleGlobalGeneHover = (gene: string | null, x: number, y: number, exp?: string, rank?: any, raw?: number) => {
    if (!gene) {
      if (fetchTimerRef.current) window.clearTimeout(fetchTimerRef.current);
      setGlobalTooltip(null);
      return;
    }

    // Immediately show baseline data
    setGlobalTooltip({
      gene,
      experiment: exp,
      adjRank: rank,
      rawValue: raw,
      description: null,
      isLoading: true,
      x, y
    });

    // 200ms debounce for API fetch
    if (fetchTimerRef.current) window.clearTimeout(fetchTimerRef.current);
    fetchTimerRef.current = window.setTimeout(async () => {
      const desc = await fetchGeneDescription(gene, selectedSpecies as Species);
      setGlobalTooltip(prev => prev && prev.gene === gene ? { ...prev, description: desc, isLoading: false } : prev);
    }, 200);
  };

  const [hasLoadedPersistentState, setHasLoadedPersistentState] = useState(false);

  // --- Persistence Logic ---
  useEffect(() => {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        if (parsed.mappings) setMappings(parsed.mappings);
        if (parsed.topN !== undefined) setTopN(parsed.topN);
        if (parsed.fcThreshold !== undefined) {
          setFcThreshold(parsed.fcThreshold);
          setFcLocalVal(parsed.fcThreshold.toFixed(2));
        }
        if (parsed.cutHeights) setCutHeights(parsed.cutHeights);
        if (parsed.geneCutHeights) setGeneCutHeights(parsed.geneCutHeights);
        if (parsed.species) setSelectedSpecies(parsed.species as Species);
        if (parsed.distanceMetric) setDistanceMetric(parsed.distanceMetric as 'pearson' | 'euclidean');
        if (parsed.monochromeMode !== undefined) setMonochromeMode(parsed.monochromeMode);
      } catch (e) {
        console.error("Failed to load persistent state", e);
      }
    }
    setHasLoadedPersistentState(true);
  }, []);

  useEffect(() => {
    if (!hasLoadedPersistentState) return;
    const stateToSave = {
      mappings,
      topN,
      fcThreshold,
      cutHeights,
      geneCutHeights,
      species: selectedSpecies,
      distanceMetric,
      monochromeMode
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(stateToSave));
  }, [mappings, topN, fcThreshold, cutHeights, geneCutHeights, selectedSpecies, distanceMetric, monochromeMode, hasLoadedPersistentState]);

  const mappingLabels: Record<keyof ColumnMapping, string> = {
    experiment: 'EXPERIMENT/GROUP',
    gene: 'GENE IDENTIFIER',
    foldChange: 'FOLD CHANGE',
    bmd: 'BMD (BENCHMARK DOSE)',
    direction: 'DIRECTION (UP/DOWN)'
  };

  const matrices = useMemo(() => {
    if (rankedData.length === 0) return null;
    const experiments: string[] = Array.from<string>(new Set(rankedData.map(r => r.experiment))).sort();
    const fcGenesSet = new Set<string>();
    const bmdGenesSet = new Set<string>();
    const fcFrequency: Record<string, number> = {};
    const bmdFrequency: Record<string, number> = {};
    rankedData.forEach(r => { 
      if (r.fcInverseRank !== '') { fcGenesSet.add(r.gene); fcFrequency[r.gene] = (fcFrequency[r.gene] || 0) + 1; }
      if (r.bmdInverseRank !== '') { bmdGenesSet.add(r.gene); bmdFrequency[r.gene] = (bmdFrequency[r.gene] || 0) + 1; }
    });
    const fcGenesAll: string[] = Array.from<string>(fcGenesSet).sort();
    const bmdGenesAll: string[] = Array.from<string>(bmdGenesSet).sort();

    // CRITICAL: Limit global gene count for visualization matrices to prevent browser crash
    const MAX_VIS_GENES = 2000;
    const fcGenesVis = fcGenesAll.length > MAX_VIS_GENES ? fcGenesAll.slice(0, MAX_VIS_GENES) : fcGenesAll;
    const bmdGenesVis = bmdGenesAll.length > MAX_VIS_GENES ? bmdGenesAll.slice(0, MAX_VIS_GENES) : bmdGenesAll;

    const constructMatrix = (title: string, columns: string[], type: 'FC' | 'BMD' | 'Merged', mode: 'Rank' | 'Value' = 'Rank', fillZeros: boolean = false): MatrixObject => {
      const matrix: MatrixObject = { title, columns, rows: experiments, data: {}, rawValues: {} };
      experiments.forEach(exp => {
        matrix.data[exp] = {};
        matrix.rawValues[exp] = {};
        
        if (fillZeros) {
          columns.forEach(col => {
            matrix.data[exp][col] = 0;
          });
        }

        rankedData.filter(r => r.experiment === exp).forEach(row => {
          const expData: Record<string, number | string> = matrix.data[exp];
          const expRaw: Record<string, number> = matrix.rawValues[exp];
          
          const fcVal = mode === 'Rank' ? row.dirAdjFcRank : (row.foldChange * row.dirMultiplier);
          const bmdVal = mode === 'Rank' ? row.dirAdjBmdRank : (row.bmd !== 0 ? (1 / row.bmd) * row.dirMultiplier : 0);

          if (type === 'FC' && columns.includes(row.gene)) {
            if (row.fcInverseRank !== '') {
              expData[row.gene] = fcVal;
              expRaw[row.gene] = row.foldChange;
            }
          } else if (type === 'BMD' && columns.includes(row.gene)) {
            if (row.bmdInverseRank !== '') {
              expData[row.gene] = bmdVal;
              expRaw[row.gene] = row.bmd;
            }
          } else if (type === 'Merged') {
             if (columns.includes(`${row.gene} (FC)`) && row.fcInverseRank !== '') {
               expData[`${row.gene} (FC)`] = fcVal;
               expRaw[`${row.gene} (FC)`] = row.foldChange;
             }
             if (columns.includes(`${row.gene} (BMD)`) && row.bmdInverseRank !== '') {
               expData[`${row.gene} (BMD)`] = bmdVal;
               expRaw[`${row.gene} (BMD)`] = row.bmd;
             }
          }
        });
      });
      return matrix;
    };

    const recurringFcGenes: string[] = fcGenesAll.filter(g => fcFrequency[g] > 1);
    const recurringBmdGenes: string[] = bmdGenesAll.filter(g => bmdFrequency[g] > 1);
    const mergedCols = Array.from<string>(new Set<string>([...fcGenesAll.map(g => `${g} (FC)`), ...bmdGenesAll.map(g => `${g} (BMD)`)])).sort();
    const recurringMergedCols = Array.from<string>(new Set<string>([...recurringFcGenes.map(g => `${g} (FC)`), ...recurringBmdGenes.map(g => `${g} (BMD)`)])).sort();

    const mergedColsVis = Array.from<string>(new Set<string>([...fcGenesVis.map(g => `${g} (FC)`), ...bmdGenesVis.map(g => `${g} (BMD)`)])).sort();

    return {
      fcMatrix: constructMatrix("1. FC Rank Matrix", fcGenesVis, 'FC', 'Rank'),
      fcMatrixZero: constructMatrix("1z. FC Rank Matrix (Zero-Filled)", fcGenesVis, 'FC', 'Rank', true),
      bmdMatrix: constructMatrix("2. BMD Rank Matrix", bmdGenesVis, 'BMD', 'Rank'),
      bmdMatrixZero: constructMatrix("2z. BMD Rank Matrix (Zero-Filled)", bmdGenesVis, 'BMD', 'Rank', true),
      mergedMatrix: constructMatrix("3. Merged Rank Matrix", mergedColsVis, 'Merged', 'Rank'),
      mergedMatrixZero: constructMatrix("3z. Merged Rank Matrix (Zero-Filled)", mergedColsVis, 'Merged', 'Rank', true),
      
      fcValueMatrix: constructMatrix("4. Dir-Adj FC Value Matrix", fcGenesVis, 'FC', 'Value'),
      fcValueMatrixZero: constructMatrix("4z. Dir-Adj FC Value Matrix (Zero-Filled)", fcGenesVis, 'FC', 'Value', true),
      bmdValueMatrix: constructMatrix("5. Dir-Adj 1/BMD Value Matrix", bmdGenesVis, 'BMD', 'Value'),
      bmdValueMatrixZero: constructMatrix("5z. Dir-Adj 1/BMD Value Matrix (Zero-Filled)", bmdGenesVis, 'BMD', 'Value', true),
      mergedValueMatrix: constructMatrix("6. Merged Value Matrix", mergedColsVis, 'Merged', 'Value'),
      mergedValueMatrixZero: constructMatrix("6z. Merged Value Matrix (Zero-Filled)", mergedColsVis, 'Merged', 'Value', true),

      filteredFcMatrix: constructMatrix("7. FC Rank Matrix (Recurring)", recurringFcGenes, 'FC', 'Rank'),
      filteredFcMatrixZero: constructMatrix("7z. FC Rank Matrix (Recurring, Zero-Filled)", recurringFcGenes, 'FC', 'Rank', true),
      filteredBmdMatrix: constructMatrix("8. BMD Rank Matrix (Recurring)", recurringBmdGenes, 'BMD', 'Rank'),
      filteredBmdMatrixZero: constructMatrix("8z. BMD Rank Matrix (Recurring, Zero-Filled)", recurringBmdGenes, 'BMD', 'Rank', true),
      filteredMergedMatrix: constructMatrix("9. Merged Rank Matrix (Recurring)", recurringMergedCols, 'Merged', 'Rank'),
      filteredMergedMatrixZero: constructMatrix("9z. Merged Rank Matrix (Recurring, Zero-Filled)", recurringMergedCols, 'Merged', 'Rank', true),

      filteredFcValueMatrix: constructMatrix("10. FC Value Matrix (Recurring)", recurringFcGenes, 'FC', 'Value'),
      filteredFcValueMatrixZero: constructMatrix("10z. FC Value Matrix (Recurring, Zero-Filled)", recurringFcGenes, 'FC', 'Value', true),
      filteredBmdValueMatrix: constructMatrix("11. BMD Value Matrix (Recurring)", recurringBmdGenes, 'BMD', 'Value'),
      filteredBmdValueMatrixZero: constructMatrix("11z. BMD Value Matrix (Recurring, Zero-Filled)", recurringBmdGenes, 'BMD', 'Value', true),
      filteredMergedValueMatrix: constructMatrix("12. Merged Value Matrix (Recurring)", recurringMergedCols, 'Merged', 'Value'),
      filteredMergedValueMatrixZero: constructMatrix("12z. Merged Value Matrix (Recurring, Zero-Filled)", recurringMergedCols, 'Merged', 'Value', true)
    };
  }, [rankedData]);

  const clusteringResults = useMemo(() => {
    if (!matrices) return null;
    const results: Record<string, any> = {};
    Object.entries(matrices).forEach(([key, matrix]) => {
      const m = matrix as MatrixObject;
      // CRITICAL: Skip clustering for massive matrices to prevent browser crash
      if (m.columns.length > 1000 || m.rows.length > 500) {
        console.warn(`Skipping clustering for ${key} due to size (${m.columns.length} genes)`);
        return;
      }
      const res = getClusteringResult(m.data, m.rows, m.columns, distanceMetric);
      if (res) {
        results[key] = res;
      }
    });
    return results;
  }, [matrices, distanceMetric]);

  useEffect(() => {
    if (!clusteringResults) return;
    const runUmap = async (data: number[][]) => {
      if (data.length < 3) return data.map((_, i) => [i, i]); 
      // UMAP is expensive, skip if too many points
      if (data.length > 1000 || (data[0] && data[0].length > 1000)) return null;
      
      try {
        const umap = new UMAP({ nComponents: 2, nNeighbors: Math.min(15, data.length - 1), minDist: 0.1 });
        return umap.fit(data);
      } catch (e) {
        console.error("UMAP failed", e);
        return null;
      }
    };

    const calculateAllUmaps = async () => {
      const newExpUmaps: Record<string, number[][]> = {};
      const newGeneUmaps: Record<string, number[][]> = {};
      
      // Only compute UMAP for the most important matrices to save resources
      const priorityKeys = ['mergedMatrix', 'mergedMatrixZero', 'filteredMergedMatrix', 'filteredMergedMatrixZero'];
      const keys = Object.keys(clusteringResults).filter(k => priorityKeys.includes(k));
      
      for (const key of keys) {
        const res = (clusteringResults as any)[key];
        if (!res) continue;
        
        // Yield to main thread
        await new Promise(resolve => setTimeout(resolve, 0));
        const expProj = await runUmap(res.rowData);
        if (expProj) newExpUmaps[key] = expProj;
        
        await new Promise(resolve => setTimeout(resolve, 0));
        const geneProj = await runUmap(res.colData);
        if (geneProj) newGeneUmaps[key] = geneProj;
      }
      
      setExpUmapResults(newExpUmaps);
      setGeneUmapResults(newGeneUmaps);
    };
    calculateAllUmaps();
  }, [clusteringResults]);

  useEffect(() => {
    if (!clusteringResults || !matrices) return;
    
    // Use Merged Rank Matrix as the master for experiment clustering if available
    const masterKey = matrices.mergedMatrix ? 'mergedMatrix' : Object.keys(clusteringResults)[0];
    const masterClustering = clusteringResults[masterKey];
    if (!masterClustering) return;

    // Assign clusters to the master row tree
    assignClusters(masterClustering.rowTree, globalExpCutHeight);
    
    const newColorMap: Record<string, string> = {};
    const traverse = (node: ClusterNode) => {
      if (!node.left && !node.right) {
        const expId = masterClustering.orderedRows[node.leafPosition!];
        const clusterId = node.clusterId;
        // Logic B: Every experiment gets a color from CLUSTER_COLORS (categorical scale)
        newColorMap[expId] = clusterId !== undefined ? CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length] : '#1e293b';
      } else {
        if (node.left) traverse(node.left);
        if (node.right) traverse(node.right);
      }
    };
    traverse(masterClustering.rowTree);
    setExperimentColorMap(newColorMap);
  }, [clusteringResults, globalExpCutHeight, matrices]);

  useEffect(() => {
    if (clusteringResults && hasLoadedPersistentState) {
      setCutHeights(prev => {
        const next = { ...prev };
        Object.keys(clusteringResults).forEach(key => {
          if (next[key] === undefined || next[key] === 0) {
            next[key] = clusteringResults[key].optimalRowHeight;
          }
        });
        // Also initialize globalExpCutHeight if not set
        if (globalExpCutHeight === 0 && clusteringResults['mergedMatrix']) {
          setGlobalExpCutHeight(clusteringResults['mergedMatrix'].optimalRowHeight);
        }
        return next;
      });
      setGeneCutHeights(prev => {
        const next = { ...prev };
        Object.keys(clusteringResults).forEach(key => {
          if (next[key] === undefined || next[key] === 0) {
            next[key] = clusteringResults[key].optimalColHeight;
          }
        });
        return next;
      });
    }
  }, [clusteringResults, hasLoadedPersistentState]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      const content = event.target?.result as string;
      setRawFileContent(content);
      setHeaderRowIndex(0);
      const { headers, rows } = parseData(content, 0);
      setHeaders(headers);
      setRawData(rows);
      const autoMap: Partial<ColumnMapping> = { ...mappings };
      headers.forEach(h => {
        if (h === 'Analysis') autoMap.experiment = h;
        if (h === 'GO/Pathway/Gene Set/Gene Name') autoMap.gene = h;
        if (h === 'Mean Model Fold Change') autoMap.foldChange = h;
        if (h === 'BMD at 5th Percentile of Total Genes') autoMap.bmd = h;
        if (h === 'Overall Direction') autoMap.direction = h;
      });
      setMappings(prev => ({ ...prev, ...autoMap }));
      setActiveTab('preview');
    };
    reader.readAsText(file);
  };

  const handleRank = () => {
    if (!mappings.experiment || !mappings.gene || !mappings.foldChange || !mappings.bmd || !mappings.direction) return alert("Please map all required columns.");
    setIsProcessing(true);
    setTimeout(() => { setRankedData(processRanking(rawData, { topN, mappings, species: selectedSpecies as Species, fcThreshold })); setIsProcessing(false); setActiveTab('heatmaps'); }, 100);
  };

  const handleExperimentEnrichment = (expName: string, x: number, y: number) => {
    const expGenes = rankedData.filter(r => r.experiment === expName);
    
    const up = expGenes
      .filter(r => (typeof r.dirAdjBmdRank === 'number' && r.dirAdjBmdRank > 0) || (typeof r.dirAdjFcRank === 'number' && r.dirAdjFcRank > 0))
      .sort((a, b) => {
        const valA = Math.max(Number(a.dirAdjBmdRank) || 0, Number(a.dirAdjFcRank) || 0);
        const valB = Math.max(Number(b.dirAdjBmdRank) || 0, Number(b.dirAdjFcRank) || 0);
        return valB - valA;
      })
      .map(r => r.gene);

    const down = expGenes
      .filter(r => (typeof r.dirAdjBmdRank === 'number' && r.dirAdjBmdRank < 0) || (typeof r.dirAdjFcRank === 'number' && r.dirAdjFcRank < 0))
      .sort((a, b) => {
        const valA = Math.abs(Math.min(Number(a.dirAdjBmdRank) || 0, Number(a.dirAdjFcRank) || 0));
        const valB = Math.abs(Math.min(Number(b.dirAdjBmdRank) || 0, Number(b.dirAdjFcRank) || 0));
        return valB - valA;
      })
      .map(r => r.gene);

    setEnrichmentModal({
      mode: 'dual',
      species: selectedSpecies as Species,
      upGenes: up,
      downGenes: down,
      title: `Experiment: ${expName}`,
      x, y
    });
  };

  return (
    <div className="min-h-screen p-4 md:p-8 bg-slate-50 text-slate-800 font-sans" onClick={() => { setEnrichmentModal(null); setGlobalTooltip(null); }}>
      {enrichmentModal && (
        <EnrichmentTooltip 
          mode={enrichmentModal.mode}
          species={enrichmentModal.species as Species}
          genes={enrichmentModal.genes}
          upGenes={enrichmentModal.upGenes}
          downGenes={enrichmentModal.downGenes}
          title={enrichmentModal.title}
          x={enrichmentModal.x} 
          y={enrichmentModal.y} 
          onClose={() => setEnrichmentModal(null)} 
        />
      )}

      {globalTooltip && (
        <GlobalGeneTooltip 
          gene={globalTooltip.gene}
          experiment={globalTooltip.experiment}
          adjRank={globalTooltip.adjRank}
          rawValue={globalTooltip.rawValue}
          species={selectedSpecies as Species}
          description={globalTooltip.description}
          isLoading={globalTooltip.isLoading}
          x={globalTooltip.x}
          y={globalTooltip.y}
        />
      )}
      
      <header className="max-w-[1800px] mx-auto mb-10 px-4">
        <div className="flex items-center gap-5 mb-3">
          <div className="bg-indigo-600 p-3.5 rounded-2xl text-white shadow-2xl ring-4 ring-indigo-50">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-9 h-9" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" /></svg>
          </div>
          <div><h1 className="text-5xl font-black text-slate-900 tracking-tighter leading-none">Toxicogenomics Workbench</h1><p className="text-slate-500 font-black uppercase tracking-[0.4em] text-[10px] mt-2.5">Dimensionality Reduction • Hierarchical Clustering</p></div>
          <div className="ml-auto flex items-center gap-4 bg-white p-3 rounded-2xl border border-slate-200 shadow-sm">
            <div className="flex flex-col items-end">
              <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest">Visual Mode</span>
              <span className="text-[11px] font-black text-slate-700 uppercase">{monochromeMode ? 'Monochrome' : 'Full Spectrum'}</span>
            </div>
            <button 
              onClick={() => setMonochromeMode(!monochromeMode)}
              className={`w-14 h-8 rounded-full transition-all relative ${monochromeMode ? 'bg-slate-800' : 'bg-indigo-600'}`}
            >
              <div className={`absolute top-1 w-6 h-6 bg-white rounded-full shadow-md transition-all ${monochromeMode ? 'left-7' : 'left-1'}`} />
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1800px] mx-auto grid grid-cols-1 lg:grid-cols-5 gap-12 px-4 h-[calc(100vh-160px)]">
        <div className="lg:col-span-1 space-y-8 overflow-y-auto pr-4 custom-scrollbar">
          <section className="bg-white p-6 rounded-[32px] shadow-sm border border-slate-200">
            <h2 className="text-xs font-black uppercase text-slate-400 mb-6 tracking-widest">1. Data Ingest</h2>
            <div className="relative border-2 border-dashed border-slate-200 rounded-3xl p-6 hover:border-indigo-400 cursor-pointer bg-slate-50/50 transition-all hover:bg-white group">
              <input type="file" accept=".csv,.txt,.tsv" onChange={handleFileUpload} className="absolute inset-0 w-full h-full opacity-0 z-10 cursor-pointer" />
              <div className="text-center group-hover:scale-105 transition-transform"><svg xmlns="http://www.w3.org/2000/svg" className="w-12 h-12 mx-auto text-slate-300 mb-4 group-hover:text-indigo-400" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" /></svg><p className="text-[10px] text-slate-500 font-black uppercase tracking-widest">CSV / TXT / TSV</p></div>
            </div>
            {rawData.length > 0 && <div className="mt-5 flex items-center gap-3 bg-indigo-50 px-4 py-2.5 rounded-2xl border border-indigo-100"><div className="w-2 h-2 rounded-full bg-indigo-500 animate-pulse"></div><p className="text-[10px] text-indigo-700 font-black uppercase tracking-wider">{rawData.length.toLocaleString()} Records</p></div>}
          </section>
          
          {rawData.length > 0 && (
            <div className="space-y-8 animate-in fade-in slide-in-from-left-4 duration-500 pb-10">
              <section className="bg-white p-6 rounded-[32px] shadow-sm border border-slate-200">
                <h2 className="text-xs font-black uppercase text-slate-400 mb-6 tracking-widest">2. Parameters</h2>
                <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest mb-2.5 ml-1">Rank Threshold (Top N)</label>
                <div className="relative group">
                  <select 
                    value={topN} 
                    onChange={e => {
                      const val = e.target.value;
                      setTopN(val === 'All' ? 'All' : parseInt(val));
                    }} 
                    className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-3.5 text-sm font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                  >
                    {[10, 20, 25, 30, 50, 100, 200].map(n => (
                      <option key={n} value={n}>{n} Features</option>
                    ))}
                    <option value="All">Union of All Features</option>
                  </select>
                  <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                </div>

                <div className="mt-5">
                  <div className="flex justify-between items-center mb-2.5">
                    <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Min |FC| Threshold</label>
                    <div className="flex items-center gap-1.5">
                      <span className="text-[9px] font-black text-slate-400 uppercase font-mono">Min:</span>
                      <input 
                        type="number"
                        min="0"
                        step="0.01"
                        value={fcLocalVal}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setFcLocalVal(raw);
                          const parsed = parseFloat(raw);
                          if (!Number.isNaN(parsed)) {
                            setFcThreshold(Math.max(0, parsed));
                          }
                        }}
                        onBlur={() => {
                          const parsed = parseFloat(fcLocalVal);
                          if (Number.isNaN(parsed) || parsed < 0) {
                            setFcLocalVal(fcThreshold.toFixed(2));
                          } else {
                            setFcLocalVal(parsed.toFixed(2));
                            setFcThreshold(parsed);
                          }
                        }}
                        className="text-xs font-black text-slate-600 w-20 text-center font-mono bg-slate-50 border border-slate-200 rounded-lg px-2 py-1 outline-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500"
                        id="fc-threshold-input"
                      />
                    </div>
                  </div>
                  <div className="flex items-center gap-4">
                    <input 
                      type="range"
                      min="0"
                      max="5"
                      step="0.05"
                      value={fcThreshold}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        setFcThreshold(val);
                        setFcLocalVal(val.toFixed(2));
                      }}
                      className="flex-1 accent-indigo-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                      id="fc-threshold-range"
                    />
                    <span className="text-[10px] font-black text-slate-400 bg-slate-50 px-2 py-1 rounded border border-slate-200">5.0 Max</span>
                  </div>
                </div>

                <div className="mt-6 flex items-center justify-between bg-slate-50 p-4 rounded-2xl border border-slate-200">
                  <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">Monochrome Mode</label>
                  <button 
                    onClick={() => setMonochromeMode(!monochromeMode)}
                    className={`w-12 h-6 rounded-full transition-all relative ${monochromeMode ? 'bg-indigo-600' : 'bg-slate-300'}`}
                  >
                    <div className={`absolute top-1 w-4 h-4 bg-white rounded-full transition-all ${monochromeMode ? 'left-7' : 'left-1'}`} />
                  </button>
                </div>
                <div className="mt-5">
                  <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest mb-2.5 ml-1">Distance Metric</label>
                  <div className="relative group">
                    <select 
                      value={distanceMetric} 
                      onChange={e => setDistanceMetric(e.target.value as 'pearson' | 'euclidean')} 
                      className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-3.5 text-xs font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                    >
                      <option value="pearson">Pearson Correlation Distance</option>
                      <option value="euclidean">Euclidean Distance</option>
                    </select>
                    <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                  </div>
                </div>
              </section>
              
              <section className="bg-white p-6 rounded-[32px] shadow-sm border border-slate-200">
                <h2 className="text-xs font-black uppercase text-slate-400 mb-6 tracking-widest">3. Column Mapping</h2>
                <div className="space-y-5">
                  <div>
                    <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest mb-2 ml-1">Experimental Species</label>
                    <select value={selectedSpecies} onChange={e => setSelectedSpecies(e.target.value as Species)} className="w-full px-5 py-3.5 border rounded-2xl text-[11px] font-black outline-none appearance-none transition-all border-indigo-200 bg-indigo-50 text-indigo-700">
                      <option value="Rat">Rat (Rattus norvegicus)</option>
                      <option value="Mouse">Mouse (Mus musculus)</option>
                      <option value="Human">Human (Homo sapiens)</option>
                    </select>
                  </div>
                  {(Object.keys(mappings) as (keyof ColumnMapping)[]).map(key => (
                    <div key={key}>
                      <label className="block text-[10px] font-black text-slate-400 uppercase tracking-widest mb-2 ml-1">{mappingLabels[key]}</label>
                      <select value={mappings[key]} onChange={e => setMappings(p => ({ ...p, [key]: e.target.value }))} className={`w-full px-5 py-3.5 border rounded-2xl text-[11px] font-black outline-none appearance-none transition-all ${mappings[key] ? 'border-indigo-200 bg-indigo-50 text-indigo-700' : 'border-slate-200 bg-slate-50 text-slate-400'}`}>
                        <option value="">Select Field...</option>
                        {headers.map((h, i) => <option key={`${h}-${i}`} value={h}>{h}</option>)}
                      </select>
                    </div>
                  ))}
                </div>
                <button onClick={handleRank} disabled={isProcessing} className="w-full mt-8 bg-indigo-600 text-white py-4 rounded-2xl font-black shadow-xl uppercase tracking-widest hover:bg-indigo-700 active:scale-95 transition-all disabled:opacity-50 text-xs">Generate Analysis</button>
              </section>
            </div>
          )}
        </div>

        <div className="lg:col-span-4 flex flex-col gap-6 overflow-hidden">
          {!rawData.length ? (
            <div className="bg-white rounded-[60px] border border-slate-200 h-full flex flex-col items-center justify-center text-center"><div className="bg-slate-50 p-6 rounded-full mb-6"><svg xmlns="http://www.w3.org/2000/svg" className="w-12 h-12 text-slate-200" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" /></svg></div><p className="font-black text-slate-300 uppercase tracking-[0.3em] text-xs">Dataset required to initialize analysis engine.</p></div>
          ) : (
            <>
              {/* Controls Bar */}
              <div className="bg-white p-4 rounded-3xl border border-slate-200 shadow-sm flex flex-col md:flex-row items-center gap-4 flex-shrink-0">
                <div className="relative flex-1 group">
                  <svg xmlns="http://www.w3.org/2000/svg" className="absolute left-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-300 group-focus-within:text-indigo-500 transition-colors" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                  </svg>
                  <input 
                    type="text" 
                    placeholder="Find Gene/Biomarker..." 
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value.toUpperCase())}
                    className="w-full pl-12 pr-6 py-3 bg-slate-50 border border-slate-200 rounded-2xl text-[13px] font-black outline-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 focus:bg-white transition-all placeholder:text-slate-300"
                  />
                  {searchQuery && (
                    <button onClick={() => setSearchQuery("")} className="absolute right-5 top-1/2 -translate-y-1/2 p-1 hover:bg-slate-200 rounded-lg transition-colors">
                      <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5 text-slate-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M6 18L18 6M6 6l12 12" />
                      </svg>
                    </button>
                  )}
                </div>
                  <div className="flex flex-wrap gap-1.5 p-1 bg-slate-100/50 rounded-2xl">
                    {(['table', 'preview', 'matrices', 'heatmaps', 'consensus', 'linePlots', 'radial', 'geneRadial', 'expUmap', 'geneUmap', 'interpretation', 'documentation'] as const).map(tab => (
                      <button 
                        key={tab} 
                        onClick={() => setActiveTab(tab)} 
                        className={`px-5 py-2.5 rounded-[14px] text-[10px] font-black uppercase tracking-wider transition-all duration-300 ${activeTab === tab ? 'bg-indigo-600 text-white shadow-md' : 'text-slate-500 hover:bg-slate-200'}`}
                      >
                        {tab === 'preview' ? 'Data Preview' : tab === 'table' ? 'Raw Ledger' : tab === 'matrices' ? 'Data Matrix' : tab === 'heatmaps' ? 'Heatmaps' : tab === 'consensus' ? 'Co-Clustering' : tab === 'linePlots' ? 'Line Plots' : tab === 'radial' ? 'Exp Tree' : tab === 'geneRadial' ? 'Gene Tree' : tab === 'expUmap' ? 'Exp Space' : tab === 'geneUmap' ? 'Gene Space' : tab === 'interpretation' ? 'Interpretation' : 'Info'}
                      </button>
                    ))}
                  </div>
              </div>

              {/* Scrollable Result Viewport */}
              <div className="flex-1 overflow-y-auto pr-4 pb-12 custom-scrollbar animate-in fade-in slide-in-from-bottom-4 duration-500">
                {activeTab === 'preview' ? (
                  <div className="bg-white rounded-[32px] border border-slate-200 shadow-sm overflow-hidden flex flex-col">
                    {!rawFileContent ? (
                      <div className="p-20 text-center">
                        <div className="w-16 h-16 bg-slate-100 rounded-full flex items-center justify-center mx-auto mb-6">
                          <svg xmlns="http://www.w3.org/2000/svg" className="w-8 h-8 text-slate-300" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
                          </svg>
                        </div>
                        <h3 className="text-lg font-black text-slate-700 mb-2">No Data Uploaded</h3>
                        <p className="text-slate-400 text-sm max-w-xs mx-auto">Please upload a CSV or TSV file in the sidebar to begin previewing your data.</p>
                      </div>
                    ) : (
                      <>
                        <div className="p-8 border-b bg-slate-50 flex justify-between items-center">
                          <div>
                            <h3 className="font-black text-slate-700 text-xs uppercase tracking-widest mb-1">Data Preview & Header Selection</h3>
                            <p className="text-[10px] text-slate-400 font-bold uppercase tracking-wider">Select the row that contains your column headers</p>
                          </div>
                          <button 
                            onClick={() => setActiveTab('table')}
                            className="px-6 py-3 bg-indigo-600 text-white text-[10px] font-black uppercase tracking-widest rounded-xl shadow-lg shadow-indigo-200 hover:bg-indigo-700 transition-all"
                          >
                            Confirm & Continue
                          </button>
                        </div>
                        <div className="overflow-x-auto overflow-y-auto custom-scrollbar max-h-[600px]">
                          <table className="w-full min-w-max text-left text-[11px] border-collapse">
                            <thead className="sticky top-0 z-10 bg-slate-100">
                              <tr>
                                <th className="px-6 py-3 font-black text-slate-400 uppercase tracking-widest w-16">Row</th>
                                <th className="px-6 py-3 font-black text-slate-400 uppercase tracking-widest">Content</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100">
                              {rawFileContent.split(/\r?\n/).slice(0, 50).map((line, idx) => (
                                <tr 
                                  key={idx} 
                                  onClick={() => {
                                    setHeaderRowIndex(idx);
                                    const { headers, rows } = parseData(rawFileContent, idx);
                                    setHeaders(headers);
                                    setRawData(rows);
                                  }}
                                  className={`cursor-pointer transition-colors ${headerRowIndex === idx ? 'bg-indigo-50 border-l-4 border-l-indigo-600' : 'hover:bg-slate-50'}`}
                                >
                                  <td className={`px-6 py-4 font-mono font-bold ${headerRowIndex === idx ? 'text-indigo-600' : 'text-slate-300'}`}>{idx + 1}</td>
                                  <td className={`px-6 py-4 font-mono ${headerRowIndex === idx ? 'text-indigo-900 font-bold' : 'text-slate-600'}`}>{line}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                        <div className="p-6 bg-slate-50 border-t flex items-center gap-4">
                          <div className="flex-1">
                            <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-1">Current Header Row</p>
                            <p className="text-xs font-bold text-indigo-600">Row {headerRowIndex + 1}: <span className="text-slate-600 font-mono text-[10px] ml-2">{rawFileContent.split(/\r?\n/)[headerRowIndex]}</span></p>
                          </div>
                        </div>
                      </>
                    )}
                  </div>
                ) : activeTab === 'table' ? (
                  <div className="bg-white rounded-[32px] border border-slate-200 shadow-sm overflow-hidden flex flex-col">
                    <div className="p-6 border-b bg-slate-50 flex justify-between items-center">
                      <h3 className="font-black text-slate-700 text-xs uppercase tracking-widest">Gene Rank Ledger</h3>
                      <span className="text-[10px] font-bold text-slate-400 italic">Showing top 1,000 processed records</span>
                    </div>
                    <div className="overflow-x-auto overflow-y-auto custom-scrollbar max-h-[700px]">
                      <table className="w-full min-w-max text-left text-[11px] border-collapse">
                        <thead className="bg-white sticky top-0 border-b z-20">
                          <tr>
                            {rankedData.length > 0 ? (
                              <>
                                <th className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">Experiment</th>
                                <th className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">Gene</th>
                                <th className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">FC</th>
                                <th className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">BMD</th>
                                <th className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">Dir</th>
                                <th className="px-8 py-4 text-indigo-600 font-black uppercase tracking-widest whitespace-nowrap">Adj FC Rank</th>
                                <th className="px-8 py-4 text-indigo-600 font-black uppercase tracking-widest whitespace-nowrap">Adj BMD Rank</th>
                              </>
                            ) : (
                              headers.map((h, i) => <th key={`${h}-${i}`} className="px-8 py-4 font-black text-slate-400 uppercase tracking-widest whitespace-nowrap">{h}</th>)
                            )}
                          </tr>
                        </thead>
                        <tbody>
                          {(rankedData.length > 0 ? rankedData : rawData).slice(0, 1000).map((row, i) => {
                            const geneVal = rankedData.length > 0 ? (row as RankedResult).gene : String(row[mappings.gene] || "");
                            const isHighlighted = searchQuery && (geneVal === searchQuery || geneVal.startsWith(searchQuery + " ("));
                            const humanSymbol = getHumanSymbol(geneVal, selectedSpecies as Species);
                            return (
                              <tr 
                                key={i} 
                                className={`transition-colors border-b border-slate-50 ${isHighlighted ? 'bg-amber-50' : 'hover:bg-slate-50'} cursor-help`}
                                onMouseEnter={(e) => handleGlobalGeneHover(geneVal, e.clientX, e.clientY)}
                                onMouseLeave={() => handleGlobalGeneHover(null, 0, 0)}
                              >
                                {rankedData.length > 0 ? (
                                  <>
                                    <td className="px-8 py-4 text-slate-500 font-medium whitespace-nowrap">{(row as RankedResult).experiment}</td>
                                    <td className={`px-8 py-4 font-black whitespace-nowrap ${isHighlighted ? 'text-amber-600' : 'text-slate-800'}`}>
                                      <div className="flex flex-col">
                                        <span>{(row as RankedResult).gene}</span>
                                        {humanSymbol && humanSymbol !== (row as RankedResult).gene && (
                                          <span className="text-[9px] font-black text-emerald-600 uppercase mt-0.5 opacity-70">Orth: {humanSymbol}</span>
                                        )}
                                      </div>
                                    </td>
                                    <td className="px-8 py-4 text-slate-600 font-mono whitespace-nowrap">{(row as RankedResult).foldChange.toFixed(3)}</td>
                                    <td className="px-8 py-4 text-slate-600 font-mono whitespace-nowrap">{(row as RankedResult).bmd.toFixed(3)}</td>
                                    <td className="px-8 py-4 font-black text-slate-800 whitespace-nowrap">{(row as RankedResult).direction}</td>
                                    <td className="px-8 py-4 font-black text-indigo-600 whitespace-nowrap">{(row as RankedResult).dirAdjFcRank}</td>
                                    <td className="px-8 py-4 font-black text-indigo-600 whitespace-nowrap">{(row as RankedResult).dirAdjBmdRank}</td>
                                  </>
                                ) : (
                                  headers.map((h, i) => <td key={`${h}-${i}`} className="px-8 py-4 text-slate-500 whitespace-nowrap">{String(row[h])}</td>)
                                )}
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : activeTab === 'matrices' ? (
                  <div className="space-y-8 animate-in fade-in duration-700">
                    {matrices ? (
                      <>
                        <div className="bg-indigo-50/20 p-8 rounded-[40px] border border-indigo-100/50">
                          <h4 className="text-[10px] font-black text-indigo-600 uppercase tracking-[0.2em] mb-6 ml-2">Global Rank Matrices</h4>
                          <MatrixTable matrix={matrices.fcMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.fcMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.bmdMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.bmdMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.mergedMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.mergedMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                        </div>
                        
                        <div className="bg-blue-50/20 p-8 rounded-[40px] border border-blue-100/50">
                          <h4 className="text-[10px] font-black text-blue-600 uppercase tracking-[0.2em] mb-6 ml-2">Global Value Matrices (Direction Adjusted)</h4>
                          <MatrixTable matrix={matrices.fcValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.fcValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.bmdValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.bmdValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.mergedValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.mergedValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                        </div>

                        <div className="bg-emerald-50/20 p-8 rounded-[40px] border border-emerald-100/50">
                          <h4 className="text-[10px] font-black text-emerald-600 uppercase tracking-[0.2em] mb-6 ml-2">Recurring Rank Matrices</h4>
                          <MatrixTable matrix={matrices.filteredFcMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredFcMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredBmdMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredBmdMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredMergedMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredMergedMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                        </div>

                        <div className="bg-teal-50/20 p-8 rounded-[40px] border border-teal-100/50">
                          <h4 className="text-[10px] font-black text-teal-600 uppercase tracking-[0.2em] mb-6 ml-2">Recurring Value Matrices (Direction Adjusted)</h4>
                          <MatrixTable matrix={matrices.filteredFcValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredFcValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredBmdValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredBmdValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredMergedValueMatrix} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                          <MatrixTable matrix={matrices.filteredMergedValueMatrixZero} species={selectedSpecies as Species} monochromeMode={monochromeMode} onGeneHover={handleGlobalGeneHover} />
                        </div>
                      </>
                    ) : <p className="text-center py-20 text-slate-300 font-black uppercase tracking-widest">Execute analysis to populate matrices.</p>}
                  </div>
                ) : activeTab === 'heatmaps' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                      clusteringResults={clusteringResults} 
                    />
                    {matrices ? (
                      <>
                        <div className="bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm space-y-8">
                          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-8">
                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-indigo-50 rounded-xl flex items-center justify-center">
                                  <LayoutGrid className="w-4 h-4 text-indigo-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Global Experiment Tree Cut</h3>
                              </div>
                              <div className="flex items-center gap-4">
                                <input 
                                  type="range" min="0" max="2" step="0.01"
                                  value={globalExpCutHeight}
                                  onChange={(e) => setGlobalExpCutHeight(parseFloat(e.target.value))}
                                  className="flex-1 accent-indigo-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                                <input type="number" min="0" max="2" step="0.01" value={globalExpCutHeight} onChange={(e) => setGlobalExpCutHeight(parseFloat(e.target.value))} className="text-xs font-black text-slate-600 w-16 text-right font-mono bg-slate-50 border border-slate-200 rounded px-1"/>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-emerald-50 rounded-xl flex items-center justify-center">
                                  <Layers className="w-4 h-4 text-emerald-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Tree Height</h3>
                              </div>
                              <div className="flex items-center gap-4">
                                <input 
                                  type="range" min="40" max="300" step="10"
                                  value={heatmapSettings.dendroSize}
                                  onChange={(e) => setHeatmapSettings(p => ({ ...p, dendroSize: parseInt(e.target.value) }))}
                                  className="flex-1 accent-emerald-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                                <input type="number" min="40" max="300" step="10" value={heatmapSettings.dendroSize} onChange={(e) => setHeatmapSettings(p => ({ ...p, dendroSize: parseInt(e.target.value) }))} className="text-xs font-black text-slate-600 w-16 text-right font-mono bg-slate-50 border border-slate-200 rounded px-1"/>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-blue-50 rounded-xl flex items-center justify-center">
                                  <Move className="w-4 h-4 text-blue-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Label Width</h3>
                              </div>
                              <div className="flex items-center gap-4">
                                <input 
                                  type="range" min="80" max="400" step="10"
                                  value={heatmapSettings.labelWidth}
                                  onChange={(e) => setHeatmapSettings(p => ({ ...p, labelWidth: parseInt(e.target.value) }))}
                                  className="flex-1 accent-blue-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                                <input type="number" min="80" max="400" step="10" value={heatmapSettings.labelWidth} onChange={(e) => setHeatmapSettings(p => ({ ...p, labelWidth: parseInt(e.target.value) }))} className="text-xs font-black text-slate-600 w-16 text-right font-mono bg-slate-50 border border-slate-200 rounded px-1"/>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-amber-50 rounded-xl flex items-center justify-center">
                                  <Settings2 className="w-4 h-4 text-amber-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Col Label Height</h3>
                              </div>
                              <div className="flex items-center gap-4">
                                <input 
                                  type="range" min="80" max="300" step="10"
                                  value={heatmapSettings.colLabelHeight}
                                  onChange={(e) => setHeatmapSettings(p => ({ ...p, colLabelHeight: parseInt(e.target.value) }))}
                                  className="flex-1 accent-amber-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                                <input type="number" min="80" max="300" step="10" value={heatmapSettings.colLabelHeight} onChange={(e) => setHeatmapSettings(p => ({ ...p, colLabelHeight: parseInt(e.target.value) }))} className="text-xs font-black text-slate-600 w-16 text-right font-mono bg-slate-50 border border-slate-200 rounded px-1"/>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-rose-50 rounded-xl flex items-center justify-center">
                                  <SlidersHorizontal className="w-4 h-4 text-rose-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Coloring Threshold</h3>
                              </div>
                              <div className="flex items-center gap-4">
                                <input 
                                  type="range" min="5" max="50" step="1"
                                  value={heatmapSettings.colorThreshold}
                                  onChange={(e) => setHeatmapSettings(p => ({ ...p, colorThreshold: parseInt(e.target.value) }))}
                                  className="flex-1 accent-rose-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                                <input type="number" min="5" max="50" step="1" value={heatmapSettings.colorThreshold} onChange={(e) => setHeatmapSettings(p => ({ ...p, colorThreshold: parseInt(e.target.value) }))} className="text-xs font-black text-slate-600 w-16 text-right font-mono bg-slate-50 border border-slate-200 rounded px-1"/>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <div className="flex items-center gap-3 ml-1">
                                <div className="w-8 h-8 bg-violet-50 rounded-xl flex items-center justify-center">
                                  <Eye className="w-4 h-4 text-violet-600" />
                                </div>
                                <h3 className="text-[10px] font-black text-slate-400 uppercase tracking-[0.2em]">Dendrograms</h3>
                              </div>
                              <div className="flex gap-2">
                                <button
                                  type="button"
                                  onClick={() => setHeatmapSettings(p => ({ ...p, showXDendro: !p.showXDendro }))}
                                  className={`flex-1 py-1 px-3 rounded-xl text-[9px] font-black uppercase tracking-wider transition-all duration-200 border ${
                                    heatmapSettings.showXDendro 
                                      ? 'bg-emerald-600 text-white border-emerald-600 shadow-sm' 
                                      : 'bg-slate-50 text-slate-400 border-slate-200 hover:bg-slate-100'
                                  }`}
                                >
                                  {heatmapSettings.showXDendro ? 'X-Axis On' : 'X-Axis Off'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setHeatmapSettings(p => ({ ...p, showYDendro: !p.showYDendro }))}
                                  className={`flex-1 py-1 px-3 rounded-xl text-[9px] font-black uppercase tracking-wider transition-all duration-200 border ${
                                    heatmapSettings.showYDendro 
                                      ? 'bg-indigo-600 text-white border-indigo-600 shadow-sm' 
                                      : 'bg-slate-50 text-slate-400 border-slate-200 hover:bg-slate-100'
                                  }`}
                                >
                                  {heatmapSettings.showYDendro ? 'Y-Axis On' : 'Y-Axis Off'}
                                </button>
                              </div>
                            </div>
                          </div>
                        </div>

                    {matrices && clusteringResults && clusteringResults[selectedMatrixKey] ? (
                      <Heatmap 
                        matrix={(matrices as any)[selectedMatrixKey]} 
                        cutHeight={globalExpCutHeight} 
                        onCutChange={setGlobalExpCutHeight} 
                        geneCutHeight={geneCutHeights[selectedMatrixKey] || 0} 
                        onGeneCutChange={v => setGeneCutHeights(p => ({ ...p, [selectedMatrixKey]: v }))} 
                        species={selectedSpecies as Species} 
                        onEnrichment={(g, x, y) => setEnrichmentModal({ mode: 'single', species: selectedSpecies as Species, genes: g, x, y })} 
                        onExpEnrichment={handleExperimentEnrichment} 
                        onGeneHover={handleGlobalGeneHover} 
                        highlightedGene={searchQuery} 
                        settings={heatmapSettings} 
                        onSettingsChange={setHeatmapSettings} 
                        experimentColorMap={experimentColorMap}
                        monochromeMode={monochromeMode}
                        metric={distanceMetric}
                      />
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <Layers className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">
                          {matrices && !clusteringResults?.[selectedMatrixKey] 
                            ? "Clustering skipped for this matrix due to size." 
                            : "Execute analysis to generate heatmaps."}
                        </p>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                    <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                      <Layers className="w-10 h-10 text-slate-300" />
                    </div>
                    <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">Execute analysis to generate heatmaps.</p>
                  </div>
                )}
              </div>
                ) : activeTab === 'consensus' ? (
                  <ConsensusVisualizer
                    rawData={rawData}
                    mappings={mappings}
                    selectedSpecies={selectedSpecies}
                    fcThreshold={fcThreshold}
                    monochromeMode={monochromeMode}
                    distanceMetric={distanceMetric}
                  />
                ) : activeTab === 'linePlots' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                    />

                    {matrices ? (
                      <>
                        <div className="bg-white p-8 rounded-[40px] border border-slate-200 shadow-sm mb-10">
                          <div className="flex flex-wrap items-end gap-8">
                            <div className="flex-1 min-w-[300px]">
                              <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3 block ml-1">Global Reference Experiment</label>
                              <div className="relative group">
                                <select 
                                  value={linePlotSettings.refExp}
                                  onChange={(e) => setLinePlotSettings(p => ({ ...p, refExp: e.target.value }))}
                                  className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-black text-slate-700 appearance-none focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 outline-none transition-all cursor-pointer group-hover:bg-white"
                                >
                                  <option value="">Select Reference Experiment...</option>
                                  {matrices.fcMatrix.rows.map(exp => (
                                    <option key={exp} value={exp}>{exp}</option>
                                  ))}
                                </select>
                                <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                              </div>
                            </div>
                            
                            <div className="flex flex-wrap gap-6 items-end">
                              <div className="w-48">
                                <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3 block ml-1">Label Size</label>
                                <input 
                                  type="range" min="6" max="20" step="1"
                                  value={linePlotSettings.labelSize}
                                  onChange={(e) => setLinePlotSettings(p => ({ ...p, labelSize: parseInt(e.target.value) }))}
                                  className="w-full accent-indigo-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                              </div>
                              <div className="w-48">
                                <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3 block ml-1">X-Axis Font</label>
                                <input 
                                  type="range" min="6" max="20" step="1"
                                  value={linePlotSettings.xFontSize}
                                  onChange={(e) => setLinePlotSettings(p => ({ ...p, xFontSize: parseInt(e.target.value) }))}
                                  className="w-full accent-indigo-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                              </div>
                              <div className="w-48">
                                <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3 block ml-1">Dot Size</label>
                                <input 
                                  type="range" min="2" max="10" step="1"
                                  value={linePlotSettings.dotSize}
                                  onChange={(e) => setLinePlotSettings(p => ({ ...p, dotSize: parseInt(e.target.value) }))}
                                  className="w-full accent-indigo-600 h-1.5 bg-slate-100 rounded-lg appearance-none cursor-pointer"
                                />
                              </div>
                              <div className="flex-1 min-w-[200px]">
                                <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-3 block ml-1">X-Axis Title</label>
                                <input 
                                  type="text"
                                  value={linePlotSettings.xTitle}
                                  onChange={(e) => setLinePlotSettings(p => ({ ...p, xTitle: e.target.value }))}
                                  className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-3.5 text-xs font-black text-slate-700 focus:ring-2 focus:ring-indigo-500/20 focus:border-indigo-500 outline-none transition-all"
                                  placeholder="Enter X-Axis Title..."
                                />
                              </div>
                            </div>
                          </div>
                        </div>

                        {matrices && (matrices as any)[selectedMatrixKey] ? (
                          <SimilarityLinePlot 
                            matrix={(matrices as any)[selectedMatrixKey]}
                            settings={linePlotSettings}
                            isZeroFilled={selectedMatrixKey.endsWith('Zero')}
                            experimentColorMap={experimentColorMap}
                            monochromeMode={monochromeMode}
                          />
                        ) : (
                          <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                            <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                              <LineChart className="w-10 h-10 text-slate-300" />
                            </div>
                            <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">Execute analysis to generate similarity plots.</p>
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <LineChart className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">Execute analysis to generate similarity plots.</p>
                      </div>
                    )}
                  </div>
                ) : activeTab === 'radial' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                      clusteringResults={clusteringResults} 
                    />

                    {matrices && clusteringResults && clusteringResults[selectedMatrixKey] ? (
                      <RadialDendrogram 
                        root={clusteringResults[selectedMatrixKey].rowTree} 
                        labels={(matrices as any)[selectedMatrixKey].rows} 
                        title={(matrices as any)[selectedMatrixKey].title} 
                        cutHeight={cutHeights[selectedMatrixKey] || 0} 
                        onCutChange={v => setCutHeights(p => ({ ...p, [selectedMatrixKey]: v }))} 
                        experimentColorMap={experimentColorMap}
                        monochromeMode={monochromeMode}
                      />
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <Share2 className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">
                          {matrices && !clusteringResults?.[selectedMatrixKey] 
                            ? "Clustering skipped for this matrix due to size." 
                            : "No experimental clusters available."}
                        </p>
                      </div>
                    )}
                  </div>
                ) : activeTab === 'geneRadial' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                      clusteringResults={clusteringResults} 
                    />

                    {matrices && clusteringResults && clusteringResults[selectedMatrixKey] ? (
                      <RadialDendrogram 
                        root={clusteringResults[selectedMatrixKey].colTree} 
                        labels={(matrices as any)[selectedMatrixKey].columns} 
                        title={(matrices as any)[selectedMatrixKey].title} 
                        type="gene" 
                        species={selectedSpecies as Species} 
                        cutHeight={geneCutHeights[selectedMatrixKey] || 0} 
                        onCutChange={v => setGeneCutHeights(p => ({ ...p, [selectedMatrixKey]: v }))} 
                        onEnrichment={(g, x, y) => setEnrichmentModal({ mode: 'single', species: selectedSpecies as Species, genes: g, x, y })} 
                        onGeneHover={handleGlobalGeneHover} 
                        highlightedGene={searchQuery} 
                        monochromeMode={monochromeMode}
                      />
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <Share2 className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">
                          {matrices && !clusteringResults?.[selectedMatrixKey] 
                            ? "Clustering skipped for this matrix due to size." 
                            : "No gene clusters available."}
                        </p>
                      </div>
                    )}
                  </div>
                ) : activeTab === 'expUmap' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                      clusteringResults={clusteringResults} 
                    />

                    {matrices && clusteringResults && clusteringResults[selectedMatrixKey] && expUmapResults[selectedMatrixKey] ? (
                      <UMAPPlot 
                        projections={expUmapResults[selectedMatrixKey]} 
                        labels={(matrices as any)[selectedMatrixKey].rows} 
                        title={(matrices as any)[selectedMatrixKey].title} 
                        rootNode={clusteringResults[selectedMatrixKey].rowTree} 
                        cutHeight={cutHeights[selectedMatrixKey] || 0} 
                        type="exp" 
                        species={selectedSpecies as Species} 
                        highlightedGene={searchQuery} 
                        experimentColorMap={experimentColorMap}
                        monochromeMode={monochromeMode}
                      />
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <LayoutGrid className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">
                          {matrices && !clusteringResults?.[selectedMatrixKey] 
                            ? "Clustering/UMAP skipped for this matrix due to size." 
                            : "No experiment projections available."}
                        </p>
                      </div>
                    )}
                  </div>
                ) : activeTab === 'geneUmap' ? (
                  <div className="space-y-10">
                    <MatrixSelector 
                      selected={selectedMatrixKey} 
                      onChange={setSelectedMatrixKey} 
                      matrices={matrices} 
                      clusteringResults={clusteringResults} 
                    />

                    {matrices && clusteringResults && clusteringResults[selectedMatrixKey] && geneUmapResults[selectedMatrixKey] ? (
                      <UMAPPlot 
                        projections={geneUmapResults[selectedMatrixKey]} 
                        labels={(matrices as any)[selectedMatrixKey].columns} 
                        title={(matrices as any)[selectedMatrixKey].title} 
                        rootNode={clusteringResults[selectedMatrixKey].colTree} 
                        cutHeight={geneCutHeights[selectedMatrixKey] || 0} 
                        type="gene" 
                        species={selectedSpecies as Species} 
                        onGeneHover={handleGlobalGeneHover} 
                        highlightedGene={searchQuery} 
                        experimentColorMap={experimentColorMap}
                        monochromeMode={monochromeMode}
                      />
                    ) : (
                      <div className="py-32 text-center space-y-6 bg-white rounded-[40px] border border-slate-200 shadow-sm">
                        <div className="w-20 h-20 bg-slate-50 rounded-full flex items-center justify-center mx-auto">
                          <LayoutGrid className="w-10 h-10 text-slate-300" />
                        </div>
                        <p className="text-slate-400 font-black uppercase tracking-[0.3em] text-xs">
                          {matrices && !clusteringResults?.[selectedMatrixKey] 
                            ? "Clustering/UMAP skipped for this matrix due to size." 
                            : "No gene projections available."}
                        </p>
                      </div>
                    )}
                  </div>
                ) : activeTab === 'interpretation' ? (
                  <div className="space-y-8 animate-in fade-in duration-700">
                    <div className="bg-white p-10 rounded-[48px] border border-slate-200 shadow-sm space-y-10">
                      <div className="flex items-center gap-4 mb-2">
                        <div className="w-12 h-12 bg-indigo-50 rounded-2xl flex items-center justify-center">
                          <BrainCircuit className="w-6 h-6 text-indigo-600" />
                        </div>
                        <div>
                          <h3 className="text-xl font-black text-slate-900 tracking-tight">AI Interpretation Engine</h3>
                          <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest">Mechanistic Mode of Action Synthesis</p>
                        </div>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-6 gap-8">
                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Target Tissue</label>
                          <Autocomplete
                            options={STP_ORGANS}
                            value={interpretationMetadata.tissue}
                            onChange={(_, newValue) => {
                              setInterpretationMetadata(p => ({ ...p, tissue: newValue || "" }));
                            }}
                            disablePortal={false}
                            PopperComponent={(props) => (
                              <Popper {...props} style={{ zIndex: 9999 }} />
                            )}
                            renderInput={(params) => (
                              <TextField 
                                {...params} 
                                placeholder="Search Tissue..."
                                variant="outlined"
                                size="small"
                                sx={{
                                  '& .MuiOutlinedInput-root': {
                                    backgroundColor: '#f8fafc',
                                    borderRadius: '1rem',
                                    fontSize: '0.75rem',
                                    fontWeight: 900,
                                    '& fieldset': {
                                      borderColor: '#e2e8f0',
                                    },
                                    '&:hover fieldset': {
                                      borderColor: '#e2e8f0',
                                    },
                                    '&.Mui-focused fieldset': {
                                      borderColor: '#818cf8',
                                    },
                                  },
                                }}
                              />
                            )}
                          />
                        </div>

                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Study Duration</label>
                          <div className="relative group">
                            <select 
                              value={interpretationMetadata.duration}
                              onChange={(e) => setInterpretationMetadata(p => ({ ...p, duration: e.target.value }))}
                              className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                            >
                              {EXPOSURE_DURATIONS.map(d => <option key={d} value={d}>{d}</option>)}
                            </select>
                            <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                          </div>
                        </div>

                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Age at Study Start</label>
                          <div className="relative group">
                            <select 
                              value={interpretationMetadata.age}
                              onChange={(e) => setInterpretationMetadata(p => ({ ...p, age: e.target.value }))}
                              className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                            >
                              {STUDY_AGES.map(a => <option key={a} value={a}>{a}</option>)}
                            </select>
                            <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                          </div>
                        </div>

                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Sex</label>
                          <div className="relative group">
                            <select 
                              value={interpretationMetadata.sex}
                              onChange={(e) => setInterpretationMetadata(p => ({ ...p, sex: e.target.value }))}
                              className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                            >
                              {STUDY_SEXES.map(s => <option key={s} value={s}>{s}</option>)}
                            </select>
                            <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                          </div>
                        </div>

                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Route of Exposure</label>
                          <div className="relative group">
                            <select 
                              value={interpretationMetadata.route}
                              onChange={(e) => setInterpretationMetadata(p => ({ ...p, route: e.target.value }))}
                              className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-black text-slate-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer group-hover:bg-white"
                            >
                              {EXPOSURE_ROUTES.map(r => <option key={r} value={r}>{r}</option>)}
                            </select>
                            <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-400 rotate-90 pointer-events-none" />
                          </div>
                        </div>

                        <div className="space-y-3">
                          <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Select Experiment</label>
                          <div className="relative group">
                            <select 
                              value={interpretationMetadata.selectedExp}
                              onChange={(e) => setInterpretationMetadata(p => ({ ...p, selectedExp: e.target.value }))}
                              className="w-full bg-indigo-50 border border-indigo-200 rounded-2xl px-5 py-4 text-xs font-black text-indigo-700 appearance-none focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all cursor-pointer"
                            >
                              <option value="">Select Experiment...</option>
                              {matrices?.fcMatrix.rows.map(exp => <option key={exp} value={exp}>{exp}</option>)}
                            </select>
                            <ChevronRight className="absolute right-5 top-1/2 -translate-y-1/2 w-4 h-4 text-indigo-400 rotate-90 pointer-events-none" />
                          </div>
                        </div>
                      </div>

                      <div className="space-y-3">
                        <label className="text-[10px] font-black text-slate-400 uppercase tracking-widest ml-1">Refine System Instruction</label>
                        <textarea 
                          value={systemInstruction}
                          onChange={(e) => setSystemInstruction(e.target.value)}
                          rows={6}
                          className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-5 py-4 text-xs font-medium text-slate-700 focus:ring-4 focus:ring-indigo-100 focus:border-indigo-400 outline-none transition-all resize-none custom-scrollbar"
                          placeholder="Enter custom system instructions for the AI..."
                        />
                      </div>

                      <div className="flex justify-center pt-4">
                        <button 
                          onClick={handleGenerateNarrative}
                          disabled={!interpretationMetadata.selectedExp || isGeneratingNarrative}
                          className="bg-indigo-600 text-white px-10 py-5 rounded-[24px] font-black uppercase tracking-[0.2em] text-[11px] shadow-2xl hover:bg-indigo-700 active:scale-95 transition-all disabled:opacity-50 flex items-center gap-3 group"
                        >
                          {isGeneratingNarrative ? (
                            <Loader2 className="w-5 h-5 animate-spin" />
                          ) : (
                            <BrainCircuit className="w-5 h-5 group-hover:scale-110 transition-transform" />
                          )}
                          {isGeneratingNarrative ? "Synthesizing Narrative..." : "Generate Toxicological Interpretation"}
                        </button>
                      </div>
                    </div>

                    {generatedNarrative && (
                      <div className="bg-white rounded-[48px] border border-slate-200 shadow-xl overflow-hidden animate-in slide-in-from-bottom-8 duration-700">
                        <div className="p-8 border-b border-slate-100 bg-slate-50/50 flex justify-between items-center">
                          <div className="flex items-center gap-3">
                            <div className="w-10 h-10 bg-emerald-50 rounded-xl flex items-center justify-center">
                              <FileText className="w-5 h-5 text-emerald-600" />
                            </div>
                            <div>
                              <h4 className="text-sm font-black text-slate-700 uppercase tracking-widest">Executive Summary</h4>
                              <p className="text-[9px] text-slate-400 font-bold uppercase tracking-wider">Generated for: {interpretationMetadata.selectedExp}</p>
                            </div>
                          </div>
                          <button 
                            onClick={downloadNarrative}
                            className="bg-slate-900 text-white px-6 py-3 rounded-xl hover:bg-slate-800 transition-all shadow-md active:scale-95 flex items-center gap-2 group"
                          >
                            <Download className="w-4 h-4" />
                            <span className="text-[10px] font-black uppercase tracking-widest">Download Text</span>
                          </button>
                        </div>
                        <div className="p-12 prose prose-slate max-w-none">
                          <div className="markdown-body">
                            <ReactMarkdown>{generatedNarrative}</ReactMarkdown>
                          </div>
                        </div>
                        <div className="p-6 bg-slate-50 border-t border-slate-100 flex items-center justify-center gap-8">
                          <div className="flex items-center gap-2">
                            <CheckCircle2 className="w-4 h-4 text-emerald-500" />
                            <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest">Logic B Synchronized</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <Activity className="w-4 h-4 text-indigo-500" />
                            <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest">Direction-Adjusted Ranks</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <AlertCircle className="w-4 h-4 text-amber-500" />
                            <span className="text-[10px] font-black text-slate-400 uppercase tracking-widest">AI Generated Interpretation</span>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <DocumentationTab />
                )}
              </div>
            </>
          )}
        </div>
      </main>
      
      <footer className="max-w-[1800px] mx-auto mt-16 py-12 border-t border-slate-200 text-center">
        <p className="text-slate-400 text-[10px] uppercase font-black tracking-[0.5em]">Toxicogenomics Analytics v1.9.8 • Advanced Ortholog Mapping • Multi-Node Clusters</p>
      </footer>

      <style>{`
        .custom-scrollbar::-webkit-scrollbar {
          width: 8px;
          height: 8px;
        }
        .custom-scrollbar::-webkit-scrollbar-track {
          background: transparent;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb {
          background: #e2e8f0;
          border-radius: 10px;
        }
        .custom-scrollbar::-webkit-scrollbar-thumb:hover {
          background: #cbd5e1;
        }
      `}</style>
    </div>
  );
};

export default App;
