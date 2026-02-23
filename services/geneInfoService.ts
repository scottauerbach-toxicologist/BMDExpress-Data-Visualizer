import { getHumanSymbol } from './speciesService';
import { Species } from '../types';

/**
 * Gene Information Service
 * Fetches functional descriptions from the UniProt API with taxonomy support and ortholog fallback.
 */

const geneCache = new Map<string, string>();

const SPECIES_TAX_MAP: Record<Species, string> = {
  'Human': '9606',
  'Mouse': '10090',
  'Rat': '10116'
};

export const fetchGeneDescription = async (geneSymbol: string, species: Species): Promise<string> => {
  if (!geneSymbol) return '';
  
  const taxId = SPECIES_TAX_MAP[species];
  const cacheKey = `${geneSymbol}_${taxId}`;
  
  if (geneCache.has(cacheKey)) {
    return geneCache.get(cacheKey)!;
  }

  // Helper to perform the actual fetch
  const performFetch = async (symbol: string, tId: string): Promise<string | null> => {
    try {
      const url = `https://rest.uniprot.org/uniprotkb/search?query=(gene:${symbol})+AND+(organism_id:${tId})&format=json&fields=accession,gene_names,comment(FUNCTION)&size=1`;
      const response = await fetch(url);
      if (!response.ok) return null;
      
      const data = await response.json();
      if (data.results && data.results.length > 0) {
        const result = data.results[0];
        const functionComment = result.comments?.find((c: any) => c.commentType === 'FUNCTION');
        if (functionComment?.texts?.[0]?.value) {
          return functionComment.texts[0].value;
        }
      }
      return null;
    } catch (error) {
      console.error(`UniProt fetch error for ${symbol} (${tId}):`, error);
      return null;
    }
  };

  // 1. Primary search: specific species symbol
  let description = await performFetch(geneSymbol, taxId);

  // 2. Fallback: if not found and species is not human, try human ortholog
  if (!description && species !== 'Human') {
    const humanSym = getHumanSymbol(geneSymbol, species);
    if (humanSym && humanSym !== geneSymbol) {
      description = await performFetch(humanSym, '9606');
    }
  }

  const finalDescription = description || 'No functional description available in UniProt for this identifier or its human ortholog.';
  geneCache.set(cacheKey, finalDescription);
  return finalDescription;
};
