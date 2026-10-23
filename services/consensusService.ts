import { RawRow, ColumnMapping, Species } from '../types';
import { processRanking } from './rankingService';
import { 
  performClustering, 
  getClustersAtHeight, 
  findCutHeightForTargetClusters, 
  partitionTreeByDistance,
  getCutHeightForK,
  ClusterNode 
} from './clusteringService';

export interface ConsensusParams {
  subsets: number[]; // e.g. [10, 25, 50, 100, 200]
  mappings: ColumnMapping;
  species: Species;
  fcThreshold: number;
  metric: 'pearson' | 'euclidean';
  matrixType: 'Global_Rank' | 'Global_Value' | 'Reoccurring_Rank' | 'Reoccurring_Value';
  substrateMetric: 'Merged' | 'FC' | 'BMD';
}

export interface SubsetClusterDetail {
  subsetSize: number;
  targetClusters: number;
  multipleBranchClustersCount: number;
  cutHeight: number;
  clusters: Record<number, string[]>;
  tree?: ClusterNode;
}

export interface ConsensusResult {
  experiments: string[];
  subsets: number[];
  // groupingMatrix[experimentName][subsetIndex] = clusterId
  groupingMatrix: Record<string, number[]>;
  // frequencyMatrix[expA][expB] = number of times they co-clustered
  frequencyMatrix: Record<string, Record<string, number>>;
  // ordered list of experiments for the heatmap (hierarchically clustered by frequency profiles)
  orderedExperiments: string[];
  // raw frequency matrix data for heatmaps or visualization (transposed as flat array of rows/cols)
  subsetDetails: SubsetClusterDetail[];
  frequencyClusterTree?: ClusterNode;
}

export const runConsensusClustering = (
  rawData: RawRow[],
  params: ConsensusParams
): ConsensusResult | null => {
  if (rawData.length === 0) return null;

  const { subsets, mappings, species, fcThreshold, metric, matrixType, substrateMetric } = params;

  // Gather all unique experiments first
  const experimentsSet = new Set<string>();
  rawData.forEach(row => {
    const exp = String(row[mappings.experiment] || 'Unknown').trim();
    if (exp) experimentsSet.add(exp);
  });
  const experiments = Array.from(experimentsSet).sort();
  const n = experiments.length;

  if (n === 0) return null;

  // We want to calculate C = square root of (n divided by 2) as target multiple branch clusters, using standard rounding
  const targetC = Math.max(1, Math.round(Math.sqrt(n / 2)));

  // Initialize grouping matrix structures
  const groupingMatrix: Record<string, number[]> = {};
  experiments.forEach(exp => {
    groupingMatrix[exp] = new Array(subsets.length).fill(-1);
  });

  const subsetDetails: SubsetClusterDetail[] = [];

  // Run clustering for each subset size
  subsets.forEach((topN, subsetIndex) => {
    // 1. Process ranking for this subset size
    const rankedData = processRanking(rawData, { 
      topN: topN as any, 
      mappings, 
      species, 
      fcThreshold 
    });

    // 2. Extract column genes for this subset
    const fcGenesSet = new Set<string>();
    const bmdGenesSet = new Set<string>();
    const fcFrequency: Record<string, number> = {};
    const bmdFrequency: Record<string, number> = {};

    rankedData.forEach(r => {
      if (r.fcInverseRank !== '') {
        fcGenesSet.add(r.gene);
      }
      if (r.bmdInverseRank !== '') {
        bmdGenesSet.add(r.gene);
      }
      // Track presence frequency across the entire parsed dataset (which passed the fold change threshold)
      fcFrequency[r.gene] = (fcFrequency[r.gene] || 0) + 1;
      bmdFrequency[r.gene] = (bmdFrequency[r.gene] || 0) + 1;
    });

    let fcGenes = Array.from(fcGenesSet).sort();
    let bmdGenes = Array.from(bmdGenesSet).sort();

    // If Reoccurring is requested, keep only genes with frequency > 1 across experiments
    if (matrixType === 'Reoccurring_Rank' || matrixType === 'Reoccurring_Value') {
      let filteredFc = fcGenes.filter(g => fcFrequency[g] > 1);
      let filteredBmd = bmdGenes.filter(g => bmdFrequency[g] > 1);

      // Graceful fallback: if the re-occurring filter yields 0 genes but we have valid genes,
      // fall back to the unfiltered set to ensure the dendrogram/heatmap still renders perfectly
      if (filteredFc.length === 0 && fcGenes.length > 0) {
        filteredFc = fcGenes;
      }
      if (filteredBmd.length === 0 && bmdGenes.length > 0) {
        filteredBmd = bmdGenes;
      }

      fcGenes = filteredFc;
      bmdGenes = filteredBmd;
    }

    // Build the columns list based on the chosen substrateMetric
    let columns: string[] = [];
    if (substrateMetric === 'FC') {
      columns = fcGenes;
    } else if (substrateMetric === 'BMD') {
      columns = bmdGenes;
    } else {
      columns = Array.from(new Set([
        ...fcGenes.map(g => `${g} (FC)`),
        ...bmdGenes.map(g => `${g} (BMD)`)
      ])).sort();
    }

    if (columns.length === 0) {
      // Empty columns, skip this subset or default grouping
      subsetDetails.push({
        subsetSize: topN,
        targetClusters: targetC,
        multipleBranchClustersCount: 0,
        cutHeight: 0,
        clusters: {}
      });
      return;
    }

    // 3. Build data matrix (Zero-filled)
    const data: number[][] = experiments.map(exp => {
      const expRows = rankedData.filter(r => r.experiment === exp);
      const rowVector = new Array(columns.length).fill(0);

      columns.forEach((col, colIdx) => {
        const isRankMode = matrixType === 'Global_Rank' || matrixType === 'Reoccurring_Rank';

        if (substrateMetric === 'FC') {
          const match = expRows.find(r => r.gene === col);
          if (match && match.fcInverseRank !== '') {
            rowVector[colIdx] = isRankMode
              ? (typeof match.dirAdjFcRank === 'number' ? match.dirAdjFcRank : 0)
              : (match.foldChange * match.dirMultiplier);
          }
        } else if (substrateMetric === 'BMD') {
          const match = expRows.find(r => r.gene === col);
          if (match && match.bmdInverseRank !== '') {
            rowVector[colIdx] = isRankMode
              ? (typeof match.dirAdjBmdRank === 'number' ? match.dirAdjBmdRank : 0)
              : (match.bmd !== 0 ? (1 / match.bmd) * match.dirMultiplier : 0);
          }
        } else { // Merged
          const geneBase = col.replace(' (FC)', '').replace(' (BMD)', '');
          const match = expRows.find(r => r.gene === geneBase);
          if (!match) return;

          if (col.endsWith(' (FC)') && match.fcInverseRank !== '') {
            rowVector[colIdx] = isRankMode
              ? (typeof match.dirAdjFcRank === 'number' ? match.dirAdjFcRank : 0)
              : (match.foldChange * match.dirMultiplier);
          } else if (col.endsWith(' (BMD)') && match.bmdInverseRank !== '') {
            rowVector[colIdx] = isRankMode
              ? (typeof match.dirAdjBmdRank === 'number' ? match.dirAdjBmdRank : 0)
              : (match.bmd !== 0 ? (1 / match.bmd) * match.dirMultiplier : 0);
          }
        }
      });

      return rowVector;
    });

    // 4. Perform hierarchical clustering on experiments
    let cutHeight = 0;
    let clusters: Record<number, string[]> = {};
    let multipleBranchClustersCount = 0;
    let subsetTree: ClusterNode | undefined = undefined;

    try {
      const { root } = performClustering(data, metric);
      subsetTree = root;
      
      // Partition the tree into EXACTLY targetC clusters based on distance merges!
      partitionTreeByDistance(root, targetC);
      
      // Calculate a corresponding cut height for display
      cutHeight = getCutHeightForK(root, targetC);

      // Collect the resulting clusters
      clusters = {};
      const collect = (node: ClusterNode) => {
        if (!node.left && !node.right) {
          const cId = node.clusterId ?? 0;
          if (!clusters[cId]) clusters[cId] = [];
          clusters[cId].push(experiments[node.indices[0]]);
        } else {
          if (node.left) collect(node.left);
          if (node.right) collect(node.right);
        }
      };
      collect(root);

      // Count multiple branch clusters (clusters with >= 2 members)
      multipleBranchClustersCount = 0;
      Object.values(clusters).forEach(members => {
        if (members.length >= 2) {
          multipleBranchClustersCount++;
        }
      });

      // Assign cluster ids to groupingMatrix
      Object.entries(clusters).forEach(([clusterIdStr, members]) => {
        const clusterId = parseInt(clusterIdStr);
        members.forEach(expName => {
          if (groupingMatrix[expName]) {
            groupingMatrix[expName][subsetIndex] = clusterId;
          }
        });
      });
    } catch (e) {
      console.error(`Clustering failed for subset size ${topN}`, e);
      // Fallback: everyone in their own cluster
      experiments.forEach((expName, idx) => {
        if (groupingMatrix[expName]) {
          groupingMatrix[expName][subsetIndex] = idx;
        }
      });
    }

    subsetDetails.push({
      subsetSize: topN,
      targetClusters: targetC,
      multipleBranchClustersCount,
      cutHeight,
      clusters,
      tree: subsetTree
    });
  });

  // 5. Create All-to-All frequency matrix
  const frequencyMatrix: Record<string, Record<string, number>> = {};
  experiments.forEach(expA => {
    frequencyMatrix[expA] = {};
    experiments.forEach(expB => {
      if (expA === expB) {
        frequencyMatrix[expA][expB] = subsets.length;
      } else {
        // Count how many subsets they are in the same cluster
        let matchCount = 0;
        subsets.forEach((_, subsetIdx) => {
          const idA = groupingMatrix[expA][subsetIdx];
          const idB = groupingMatrix[expB][subsetIdx];
          // They match only if they are not -1 and are identical
          if (idA !== -1 && idB !== -1 && idA === idB) {
            matchCount++;
          }
        });
        frequencyMatrix[expA][expB] = matchCount;
      }
    });
  });

  // 6. Cluster the frequency matrix to get an elegant ordered layout
  // We construct vectors representing the frequency profile of each experiment
  const freqDataVectors: number[][] = experiments.map(expA => {
    return experiments.map(expB => frequencyMatrix[expA][expB]);
  });

  let orderedExperiments = [...experiments];
  let frequencyClusterTree: ClusterNode | undefined;

  try {
    // We use Euclidean distance because it measures differences in co-clustering rates perfectly
    const { root, order } = performClustering(freqDataVectors, 'euclidean');
    orderedExperiments = order.map(idx => experiments[idx]);
    frequencyClusterTree = root;
  } catch (e) {
    console.error("Failed to cluster consensus frequency matrix, falling back to sorted order.", e);
  }

  return {
    experiments,
    subsets,
    groupingMatrix,
    frequencyMatrix,
    orderedExperiments,
    subsetDetails,
    frequencyClusterTree
  };
};
