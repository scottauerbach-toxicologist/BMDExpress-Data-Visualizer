
/**
 * Simple Hierarchical Clustering (Agglomerative)
 * Provides row/column reordering and tree structures for Heatmaps.
 */

type DistanceMatrix = number[][];

/**
 * Pearson Correlation Distance
 * Measures similarity in trends rather than absolute magnitude.
 * Formula: 1 - r
 * Range: [0, 2] where 0 is perfect positive correlation.
 */
const pearsonDistance = (a: number[], b: number[]): number => {
  const n = a.length;
  if (n === 0) return 0;

  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    sumA += a[i];
    sumB += b[i];
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const dA = a[i] - meanA;
    const dB = b[i] - meanB;
    num += dA * dB;
    denA += dA * dA;
    denB += dB * dB;
  }

  const den = Math.sqrt(denA * denB);
  if (den === 0) return 1; // Zero variance handling (return high distance)

  const r = num / den;
  return 1 - r;
};

/**
 * Euclidean Distance
 * Measures absolute difference in magnitude between profiles.
 * Formula: sqrt(sum((a_i - b_i)^2))
 */
const euclideanDistance = (a: number[], b: number[]): number => {
  const n = a.length;
  if (n === 0) return 0;

  let sumSqDiff = 0;
  for (let i = 0; i < n; i++) {
    const diff = a[i] - b[i];
    sumSqDiff += diff * diff;
  }
  return Math.sqrt(sumSqDiff);
};

export interface ClusterNode {
  id: number;
  left?: ClusterNode;
  right?: ClusterNode;
  indices: number[];
  distance: number;
  // Metadata for rendering
  leafPosition?: number; 
  depth?: number;
  clusterId?: number; // Added for tree cutting
}

export const performClustering = (
  data: number[][],
  metric: 'pearson' | 'euclidean' = 'pearson'
): { root: ClusterNode; order: number[] } => {
  if (data.length === 0) throw new Error("No data to cluster");
  
  const nodes: ClusterNode[] = data.map((_, i) => ({
    id: i,
    indices: [i],
    distance: 0,
  }));

  if (data.length === 1) return { root: nodes[0], order: [0] };

  const distFn = metric === 'euclidean' ? euclideanDistance : pearsonDistance;

  // Precompute distance matrix using Selected Distance
  const dists: Record<number, Record<number, number>> = {};
  for (let i = 0; i < nodes.length; i++) {
    dists[nodes[i].id] = {};
    for (let j = 0; j < nodes.length; j++) {
      if (i === j) dists[nodes[i].id][nodes[j].id] = 0;
      else dists[nodes[i].id][nodes[j].id] = distFn(data[i], data[j]);
    }
  }

  const activeNodes = [...nodes];
  let nextId = nodes.length;
  
  while (activeNodes.length > 1) {
    let minDist = Infinity;
    let pair = [0, 1];

    for (let i = 0; i < activeNodes.length; i++) {
      for (let j = i + 1; j < activeNodes.length; j++) {
        const d = dists[activeNodes[i].id][activeNodes[j].id];
        if (d < minDist) {
          minDist = d;
          pair = [i, j];
        }
      }
    }

    const [idxA, idxB] = pair;
    const nodeA = activeNodes[idxA];
    const nodeB = activeNodes[idxB];

    const newNode: ClusterNode = {
      id: nextId++,
      left: nodeA,
      right: nodeB,
      indices: [...nodeA.indices, ...nodeB.indices],
      distance: minDist,
    };

    // Linkage Method: Average (UPGMA)
    dists[newNode.id] = {};
    for (const otherNode of [...activeNodes, newNode]) {
      if (otherNode.id === newNode.id) {
        dists[newNode.id][newNode.id] = 0;
        continue;
      }
      
      const dAK = dists[nodeA.id][otherNode.id] || 0;
      const dBK = dists[nodeB.id][otherNode.id] || 0;
      const avgDist = (dAK + dBK) / 2;
      
      dists[newNode.id][otherNode.id] = avgDist;
      if (!dists[otherNode.id]) dists[otherNode.id] = {};
      dists[otherNode.id][newNode.id] = avgDist;
    }

    activeNodes.splice(Math.max(idxA, idxB), 1);
    activeNodes.splice(Math.min(idxA, idxB), 1);
    activeNodes.push(newNode);
  }

  const root = activeNodes[0];
  
  const leafOrder: number[] = [];
  const assignPositions = (node: ClusterNode) => {
    if (!node.left && !node.right) {
      node.leafPosition = leafOrder.length;
      leafOrder.push(node.indices[0]);
    } else {
      if (node.left) assignPositions(node.left);
      if (node.right) assignPositions(node.right);
      const leftPos = node.left?.leafPosition ?? 0;
      const rightPos = node.right?.leafPosition ?? 0;
      node.leafPosition = (leftPos + rightPos) / 2;
    }
  };
  assignPositions(root);

  return { root, order: leafOrder };
};

export const assignTopologicalClusters = (node: ClusterNode, targetK: number): number => {
  // Reset first
  const reset = (n: ClusterNode) => {
    n.clusterId = undefined;
    if (n.left) reset(n.left);
    if (n.right) reset(n.right);
  };
  reset(node);

  const active: ClusterNode[] = [node];
  while (active.length < targetK) {
    let bestIdx = -1;
    let maxLeaves = -1;
    for (let i = 0; i < active.length; i++) {
      const n = active[i];
      if ((n.left || n.right) && n.indices.length > maxLeaves) {
        maxLeaves = n.indices.length;
        bestIdx = i;
      }
    }
    if (bestIdx === -1) break;

    const parent = active[bestIdx];
    active.splice(bestIdx, 1);
    if (parent.left) active.push(parent.left);
    if (parent.right) active.push(parent.right);
  }

  active.forEach((subtree, clusterId) => {
    const assignId = (n: ClusterNode) => {
      n.clusterId = clusterId;
      if (n.left) assignId(n.left);
      if (n.right) assignId(n.right);
    };
    assignId(subtree);
  });

  return active.length;
};

export const assignClusters = (node: ClusterNode, height: number): number => {
  let clusterCount = 0;
  
  // Reset all clusterIds first
  const reset = (n: ClusterNode) => {
    n.clusterId = undefined;
    if (n.left) reset(n.left);
    if (n.right) reset(n.right);
  };
  reset(node);

  if (height <= 0) {
    // Fall back to topological clustering if distance threshold height is 0 or less
    const nLeaves = node.indices.length;
    const targetC = Math.max(1, Math.round(Math.sqrt(nLeaves / 2)));
    return assignTopologicalClusters(node, targetC);
  }

  const traverse = (n: ClusterNode, parentClusterId?: number) => {
    let currentClusterId = parentClusterId;
    // If we haven't found a cluster root yet, and this node is below or at the cut height
    if (currentClusterId === undefined && n.distance <= height) {
      currentClusterId = clusterCount++;
    }
    n.clusterId = currentClusterId;
    if (n.left) traverse(n.left, currentClusterId);
    if (n.right) traverse(n.right, currentClusterId);
  };
  traverse(node);
  
  // Logic B: Assign unique IDs to singletons only if they are not already in a cluster
  // and only if height is greater than 0. 
  // Actually, if height is > 0, we want every leaf to have a clusterId.
  const assignSingletons = (n: ClusterNode) => {
    if (!n.left && !n.right) {
      if (n.clusterId === undefined) {
        n.clusterId = clusterCount++;
      }
    } else {
      if (n.left) assignSingletons(n.left);
      if (n.right) assignSingletons(n.right);
    }
  };
  assignSingletons(node);

  return clusterCount;
};

/**
 * Calculates WCSS for a given cut height
 */
const calculateWCSS = (data: number[][], root: ClusterNode, height: number): number => {
  assignClusters(root, height);
  const clusters: Record<number, number[][]> = {};
  
  // Collect points by cluster
  const traverse = (n: ClusterNode) => {
    if (!n.left && !n.right) {
      const cId = n.clusterId ?? -1;
      if (!clusters[cId]) clusters[cId] = [];
      clusters[cId].push(data[n.indices[0]]);
    } else {
      if (n.left) traverse(n.left);
      if (n.right) traverse(n.right);
    }
  };
  traverse(root);

  let totalWCSS = 0;
  Object.values(clusters).forEach(points => {
    if (points.length === 0) return;
    const dim = points[0].length;
    const centroid = new Array(dim).fill(0);
    points.forEach(p => p.forEach((v, i) => centroid[i] += v / points.length));
    
    points.forEach(p => {
      let d2 = 0;
      p.forEach((v, i) => {
        const diff = v - centroid[i];
        d2 += diff * diff;
      });
      totalWCSS += d2;
    });
  });

  return totalWCSS;
};

/**
 * Elbow Method to find the optimal cut height.
 * Uses merge distances as potential cut points.
 */
export const findOptimalCutHeight = (data: number[][], root: ClusterNode): number => {
  const mergeDistances: number[] = [];
  const collectDistances = (n: ClusterNode) => {
    if (n.left && n.right) {
      mergeDistances.push(n.distance);
      collectDistances(n.left);
      collectDistances(n.right);
    }
  };
  collectDistances(root);
  mergeDistances.sort((a, b) => b - a);

  const maxK = Math.min(mergeDistances.length, 15);
  if (maxK < 2) return 0;

  const wcssValues: { k: number, wcss: number, height: number }[] = [];
  
  // Try different K values
  for (let k = 1; k <= maxK; k++) {
    // For k clusters, we cut at a height just below the (k-1)th largest merge distance
    const h = k === 1 ? mergeDistances[0] + 0.01 : (mergeDistances[k-2] + (mergeDistances[k-1] || 0)) / 2;
    wcssValues.push({ k, wcss: calculateWCSS(data, root, h), height: h });
  }

  // Find elbow: the point furthest from the line connecting first and last point
  const first = wcssValues[0];
  const last = wcssValues[wcssValues.length - 1];
  
  let maxCurvature = -1;
  let optimalHeight = 0;

  wcssValues.forEach((p, i) => {
    const numerator = Math.abs((last.wcss - first.wcss) * p.k - (last.k - first.k) * p.wcss + last.k * first.wcss - last.wcss * first.k);
    const denominator = Math.sqrt(Math.pow(last.wcss - first.wcss, 2) + Math.pow(last.k - first.k, 2));
    const dist = numerator / denominator;

    if (dist > maxCurvature) {
      maxCurvature = dist;
      optimalHeight = p.height;
    }
  });

  return optimalHeight;
};

export const getClusteringResult = (
  matrix: Record<string, Record<string, number | string>>,
  rows: string[],
  cols: string[],
  metric: 'pearson' | 'euclidean' = 'pearson'
) => {
  if (rows.length === 0 || cols.length === 0) {
    return null;
  }

  const data: number[][] = rows.map((r) =>
    cols.map((c) => {
      const val = matrix[r]?.[c];
      return typeof val === 'number' ? val : 0;
    })
  );

  const rowClustering = performClustering(data, metric);
  const rowData = data;

  const transposed: number[][] = cols.map((_, cIdx) =>
    rows.map((_, rIdx) => data[rIdx][cIdx])
  );
  const colClustering = performClustering(transposed, metric);
  const colData = transposed;

  const optimalRowHeight = findOptimalCutHeight(rowData, rowClustering.root);
  const optimalColHeight = findOptimalCutHeight(colData, colClustering.root);

  return { 
    orderedRows: rowClustering.order.map((i) => rows[i]), 
    orderedCols: colClustering.order.map((i) => cols[i]), 
    rowTree: rowClustering.root, 
    colTree: colClustering.root,
    optimalRowHeight,
    optimalColHeight,
    rowData,
    colData
  };
};

export const getClustersAtHeight = (
  root: ClusterNode,
  height: number,
  experiments: string[]
): {
  clusters: Record<number, string[]>;
  multipleBranchCount: number;
} => {
  if (height <= 0) {
    // Fall back to topological clustering to guarantee target clusters are formed and colored!
    const n = experiments.length;
    const targetC = Math.max(1, Math.round(Math.sqrt(n / 2)));
    assignTopologicalClusters(root, targetC);

    const clusters: Record<number, string[]> = {};
    const collect = (node: ClusterNode) => {
      if (!node.left && !node.right) {
        const cId = node.clusterId ?? -1;
        if (!clusters[cId]) clusters[cId] = [];
        clusters[cId].push(experiments[node.indices[0]]);
      } else {
        if (node.left) collect(node.left);
        if (node.right) collect(node.right);
      }
    };
    collect(root);

    let multipleBranchCount = 0;
    Object.values(clusters).forEach(members => {
      if (members.length >= 2) {
        multipleBranchCount++;
      }
    });

    return { clusters, multipleBranchCount };
  }

  // Reset cluster IDs
  const reset = (n: ClusterNode) => {
    n.clusterId = undefined;
    if (n.left) reset(n.left);
    if (n.right) reset(n.right);
  };
  reset(root);

  let clusterCount = 0;
  const traverse = (n: ClusterNode, parentClusterId?: number) => {
    let currentClusterId = parentClusterId;
    if (currentClusterId === undefined && n.distance <= height) {
      currentClusterId = clusterCount++;
    }
    n.clusterId = currentClusterId;
    if (n.left) traverse(n.left, currentClusterId);
    if (n.right) traverse(n.right, currentClusterId);
  };
  traverse(root);

  const assignSingletons = (n: ClusterNode) => {
    if (!n.left && !n.right) {
      if (n.clusterId === undefined) {
        n.clusterId = clusterCount++;
      }
    } else {
      if (n.left) assignSingletons(n.left);
      if (n.right) assignSingletons(n.right);
    }
  };
  assignSingletons(root);

  // Group leaf nodes by clusterId
  const clusters: Record<number, string[]> = {};
  const collect = (n: ClusterNode) => {
    if (!n.left && !n.right) {
      const cId = n.clusterId ?? -1;
      if (!clusters[cId]) clusters[cId] = [];
      clusters[cId].push(experiments[n.indices[0]]);
    } else {
      if (n.left) collect(n.left);
      if (n.right) collect(n.right);
    }
  };
  collect(root);

  let multipleBranchCount = 0;
  Object.values(clusters).forEach(members => {
    if (members.length >= 2) {
      multipleBranchCount++;
    }
  });

  return { clusters, multipleBranchCount };
};

export const findCutHeightForTargetClusters = (
  root: ClusterNode,
  experiments: string[],
  targetMultipleBranchCount: number
): number => {
  const mergeDistances: number[] = [];
  const collectDistances = (n: ClusterNode) => {
    if (n.left && n.right) {
      mergeDistances.push(n.distance);
      collectDistances(n.left);
      collectDistances(n.right);
    }
  };
  collectDistances(root);
  
  // Sort merge distances descending
  mergeDistances.sort((a, b) => b - a);

  if (mergeDistances.length === 0) return 0;

  let bestHeight = mergeDistances[0]; // fallback
  let found = false;

  // We can try cutting between every consecutive pair of merge distances,
  // or exactly at slightly below each merge distance.
  const candidates: number[] = [];
  for (let i = 0; i < mergeDistances.length; i++) {
    candidates.push(mergeDistances[i]);
    if (i < mergeDistances.length - 1) {
      // average with next
      candidates.push((mergeDistances[i] + mergeDistances[i + 1]) / 2);
    }
    // and also slightly below
    candidates.push(Math.max(0, mergeDistances[i] - 1e-5));
  }
  // Add extreme bounds
  candidates.push(0);
  candidates.push(root.distance);

  // Sort candidates descending so we find the coarsest height (largest height) first
  candidates.sort((a, b) => b - a);

  for (const h of candidates) {
    const { multipleBranchCount } = getClustersAtHeight(root, h, experiments);
    if (multipleBranchCount >= targetMultipleBranchCount) {
      bestHeight = h;
      found = true;
      break;
    }
  }

  // If no candidate gives >= targetMultipleBranchCount, find the one maximizing multiple branch clusters
  if (!found) {
    let maxCount = -1;
    for (const h of candidates) {
      const { multipleBranchCount } = getClustersAtHeight(root, h, experiments);
      if (multipleBranchCount > maxCount) {
        maxCount = multipleBranchCount;
        bestHeight = h;
      }
    }
  }

  return bestHeight;
};

export const partitionTreeByDistance = (root: ClusterNode, k: number): number => {
  const reset = (n: ClusterNode) => {
    n.clusterId = undefined;
    if (n.left) reset(n.left);
    if (n.right) reset(n.right);
  };
  reset(root);

  const active: ClusterNode[] = [root];
  while (active.length < k) {
    let bestIdx = -1;
    let maxDistance = -1;
    for (let i = 0; i < active.length; i++) {
      const n = active[i];
      if (n.left || n.right) {
        if (n.distance > maxDistance) {
          maxDistance = n.distance;
          bestIdx = i;
        }
      }
    }
    if (bestIdx === -1) break;

    const parent = active[bestIdx];
    active.splice(bestIdx, 1);
    if (parent.left) active.push(parent.left);
    if (parent.right) active.push(parent.right);
  }

  active.forEach((subtree, clusterId) => {
    const assignId = (n: ClusterNode) => {
      n.clusterId = clusterId;
      if (n.left) assignId(n.left);
      if (n.right) assignId(n.right);
    };
    assignId(subtree);
  });

  return active.length;
};

export const getCutHeightForK = (root: ClusterNode, k: number): number => {
  const mergeDistances: number[] = [];
  const collect = (n: ClusterNode) => {
    if (n.left && n.right) {
      mergeDistances.push(n.distance);
      collect(n.left);
      collect(n.right);
    }
  };
  collect(root);
  mergeDistances.sort((a, b) => b - a);

  if (mergeDistances.length === 0) return 0;

  const targetK = Math.min(k, mergeDistances.length + 1);
  if (targetK <= 1) {
    return mergeDistances[0] + 0.1; // above root
  }

  const cutIdx = targetK - 2;
  const cutDistance = mergeDistances[cutIdx];
  const nextDistance = cutIdx + 1 < mergeDistances.length ? mergeDistances[cutIdx + 1] : 0;

  return (cutDistance + nextDistance) / 2;
};

