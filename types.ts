export interface RawRow {
  [key: string]: string | number;
}

export type Species = 'Human' | 'Mouse' | 'Rat';

export interface ColumnMapping {
  experiment: string;
  gene: string;
  foldChange: string;
  bmd: string;
  direction: string;
}

export interface RankedResult extends RawRow {
  experiment: string;
  gene: string;
  foldChange: number;
  bmd: number;
  direction: string;
  fcInverseRank: number | string;
  bmdInverseRank: number | string;
  dirAdjFcRank: number | string;
  dirAdjBmdRank: number | string;
  mergedRank: number;
  dirMultiplier: number;
}

export interface RankingParams {
  topN: number | 'All';
  mappings: ColumnMapping;
  species: Species;
  fcThreshold?: number;
}