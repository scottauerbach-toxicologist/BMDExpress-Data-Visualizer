import { RawRow, ColumnMapping, RankedResult, RankingParams } from '../types';

export const processRanking = (
  data: RawRow[],
  params: RankingParams
): RankedResult[] => {
  const { topN, mappings } = params;

  // 1. Group by Experiment to calculate ranks within each experiment context
  const groups: Record<string, RawRow[]> = {};
  data.forEach((row) => {
    const exp = String(row[mappings.experiment] || 'Unknown');
    if (!groups[exp]) groups[exp] = [];
    groups[exp].push(row);
  });

  const allRankedResults: RankedResult[] = [];

  // 2. Process each experiment group
  Object.keys(groups).forEach((experimentName) => {
    const experimentRows = groups[experimentName];

    // Prepare data with parsed numbers and normalized direction strings
    let processedRows = experimentRows
      .map(row => {
        const fcRaw = row[mappings.foldChange];
        const bmdRaw = row[mappings.bmd];
        return {
          ...row,
          experiment: experimentName,
          gene: String(row[mappings.gene]).trim(),
          foldChange: parseFloat(String(fcRaw)) || 0,
          bmd: parseFloat(String(bmdRaw)) || 0,
          direction: String(row[mappings.direction] || '').toUpperCase().trim(),
        };
      })
      .filter(row => row.direction !== 'CONFLICT');

    // Apply Fold Change Threshold filtering if specified
    if (params.fcThreshold !== undefined && params.fcThreshold > 0) {
      processedRows = processedRows.filter(row => Math.abs(row.foldChange) >= params.fcThreshold!);
    }

    // --- FOLD CHANGE RANKING ---
    // Sort by absolute Fold Change descending (most changed first)
    const fcSorted = [...processedRows].sort((a, b) => Math.abs(b.foldChange) - Math.abs(a.foldChange));
    const fcRankMap = new Map<string, number>();
    const fcLimit = topN === 'All' ? fcSorted.length : Math.min(topN, fcSorted.length);
    const fcMaxRank = topN === 'All' ? fcSorted.length : topN;
    for (let i = 0; i < fcLimit; i++) {
      // Inverse rank: top item gets max rank, next gets max rank-1
      fcRankMap.set(fcSorted[i].gene, fcMaxRank - i);
    }

    // --- BMD RANKING ---
    // Sort by BMD ascending (most potent/lowest dose first)
    const bmdSorted = [...processedRows].sort((a, b) => a.bmd - b.bmd);
    const bmdRankMap = new Map<string, number>();
    const bmdLimit = topN === 'All' ? bmdSorted.length : Math.min(topN, bmdSorted.length);
    const bmdMaxRank = topN === 'All' ? bmdSorted.length : topN;
    for (let i = 0; i < bmdLimit; i++) {
      // Inverse rank: lowest BMD gets max rank, next lowest gets max rank-1
      bmdRankMap.set(bmdSorted[i].gene, bmdMaxRank - i);
    }

    // 3. Assemble results for this experiment with DIRECTION MULTIPLIER
    processedRows.forEach((row) => {
      const fcRank = fcRankMap.get(row.gene);
      const bmdRank = bmdRankMap.get(row.gene);
      
      // Robust Directional Detection
      // We check for any variation of 'DOWN' or negative indicators in the mapped column
      const dirStr = row.direction;
      const isDown = dirStr === 'DOWN' || 
                     dirStr === 'D' || 
                     dirStr === 'DN' ||
                     dirStr.startsWith('DOWN') || 
                     dirStr.startsWith('DN') ||
                     dirStr.includes('DECREASE') ||
                     dirStr.includes('NEG') ||
                     dirStr.includes('REDUCE') ||
                     dirStr.includes('LOSS') ||
                     dirStr.includes('-1') ||
                     dirStr.includes('(-)') ||
                     dirStr.includes('INHIBIT');
                     
      // MULTIPLIER: 1 for UP/unspecified, -1 for DOWN
      const dirMultiplier = isDown ? -1 : 1;

      const avgRank = ((fcRank || 0) + (bmdRank || 0)) / 2;

      // Ensure that ranks are correctly multiplied for negative values as requested
      const result: RankedResult = {
        ...row,
        fcInverseRank: fcRank ?? '',
        bmdInverseRank: bmdRank ?? '',
        dirAdjFcRank: fcRank !== undefined ? (fcRank * dirMultiplier) : '',
        dirAdjBmdRank: bmdRank !== undefined ? (bmdRank * dirMultiplier) : '',
        mergedRank: avgRank * dirMultiplier,
        dirMultiplier: dirMultiplier,
      };

      allRankedResults.push(result);
    });
  });

  return allRankedResults;
};