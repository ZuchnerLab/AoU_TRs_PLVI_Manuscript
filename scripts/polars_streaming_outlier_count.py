import polars as pl
import pandas as pd
from tqdm import tqdm

# Configuration
CHROMS = ["1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20","21","22","X","Y"]

# ============================================================================
# STEP 1: Convert lenStats to Polars
# ============================================================================
print("Preprocessing lenStats for fast lookup...")

lenStats=pd.read_csv('DiscoveryCohort_lpsPerLocusStats.TR_Explorer_1.0.1.txt.gz',sep='\t')
lpsPerMotif=pd.read_csv('DiscoveryCohort_lpsPerMotifStats.TR_Explorer_1.0.1.txt.gz',sep='\t')

def complement(seq):
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'} 
    bases = list(seq) 
    bases = [complement[base] for base in bases] 
    return ''.join(bases)
def reverse_complement(seq):
    return complement(seq[::-1])
def simplest_motif(motif):
    i = (motif+motif).find(motif, 1, -1)
    if i != -1:
        motif = motif[:i]
    motifs = []
    b = len(motif)
    for i in range(b):
        c = motif[i:]+motif[:i]
        motifs.append(c)
    motifs = [x.upper() for x in motifs]
    # repeat with reverse complement
    motifRC=reverse_complement(motif.upper())
    i = (motifRC+motifRC).find(motifRC, 1, -1)
    if i != -1:
        motifRC = motifRC[:i]
    b = len(motifRC)
    for i in range(b):
        c = motifRC[i:]+motifRC[:i]
        motifs.append(c)    
    return(min(motifs))


# drop to the most common LPS motif per locus
lpsPerMotif=lpsPerMotif.sort_values(by=['TRID','N_motif'],ascending=False).drop_duplicates(subset='TRID',keep='first').reset_index(drop=True)
lpsPerMotif['simpleMotif']=lpsPerMotif.loc[:,'LPS_Motif'].apply(simplest_motif)
lpsPerMotif['motifLen']=lpsPerMotif.loc[:,'simpleMotif'].str.len()

# merge motifLen onto lpsPerLocus
lenStats=lenStats.merge(lpsPerMotif.loc[:,['TRID','motifLen']],how='inner',on='TRID')

# calculate the PLVI score
lenStats['PLVI']=lenStats.groupby('motifLen',observed=True)['std'].rank(pct=True)

# select down to the loci with motifLen<=6
lenStats=lenStats.loc[lenStats['motifLen']<=6,:]

# Convert to Polars DataFrame
lenStats_pl = pl.from_pandas(lenStats[['TRID', '99thPercentile', '99.9thPercentile', '100thPercentile']])

print(f"Loaded thresholds for {len(lenStats_pl)} TRIDs")

# ============================================================================
# STEP 2: Get participant list
# ============================================================================
cohort=pd.read_csv('metadata.txt',sep='\t')
print("Setting up participant list...")
participant_list = cohort.participant.values
print(f"Tracking {len(participant_list)} participants")

# ============================================================================
# STEP 3: Process chromosomes
# ============================================================================

all_results = []

for chrom in tqdm(CHROMS, desc="Chromosomes"):
    print(f'\nProcessing Chromosome {chrom} with streaming engine...')

    # Download file (uncomment when ready)

    file_path = f'alleleInfo_chr{chrom}_trgt.TR_Explorer_1.0.1.txt.gz'

    # Polars lazy query with streaming execution
    result = (
        pl.scan_csv(
            file_path,
            separator='\t',
            has_header=True,
            infer_schema_length=0
        )
        # Filter to only TRIDs we have thresholds for (reduces data early)
        .join(lenStats_pl.lazy(), on='TRID', how='inner')
        # Convert allele lengths: handle '.' and convert to int
        .with_columns([
            pl.when(pl.col('Allele1_LPS_Length') == '.')
              .then(pl.lit(0))
              .otherwise(
                  pl.col('Allele1_LPS_Length')
                    .str.to_integer(strict=False)
                    .fill_null(0)
              )
              .alias('Allele1_LPS_Length_Int'),
            pl.when(pl.col('Allele2_LPS_Length') == '.')
              .then(pl.lit(0))
              .otherwise(
                  pl.col('Allele2_LPS_Length')
                    .str.to_integer(strict=False)
                    .fill_null(0)
              )
              .alias('Allele2_LPS_Length_Int'),
        ])
        # Create comparison flags
        .with_columns([
            # Count outliers for each threshold
            # Add individual allele comparisons to get 2 points if both exceed, 1 if only one exceeds
            ((pl.col('Allele1_LPS_Length_Int') > pl.col('99thPercentile')).cast(pl.Int8) +
             (pl.col('Allele2_LPS_Length_Int') > pl.col('99thPercentile')).cast(pl.Int8))
            .alias('count_99'),

            ((pl.col('Allele1_LPS_Length_Int') > pl.col('99.9thPercentile')).cast(pl.Int8) +
             (pl.col('Allele2_LPS_Length_Int') > pl.col('99.9thPercentile')).cast(pl.Int8))
            .alias('count_999'),

            ((pl.col('Allele1_LPS_Length_Int') > pl.col('100thPercentile')).cast(pl.Int8) +
             (pl.col('Allele2_LPS_Length_Int') > pl.col('100thPercentile')).cast(pl.Int8))
            .alias('count_100'),
        ])
        # Aggregate by participant
        .group_by('SampleID')
        .agg([
            pl.col('count_99').sum().alias('99thPercentile'),
            pl.col('count_999').sum().alias('99.9thPercentile'),
            pl.col('count_100').sum().alias('100thPercentile'),
        ])
        .collect(engine="streaming")
    )

    print(f"  Chr {chrom}: Found outliers for {len(result)} participants")
    all_results.append(result)

# ============================================================================
# STEP 4: Combine results and create final DataFrame
# ============================================================================
print("\nCombining results across chromosomes...")

# Concatenate and aggregate
final_counts = (
    pl.concat(all_results)
    .group_by('SampleID')
    .agg([
        pl.col('99thPercentile').sum(),
        pl.col('99.9thPercentile').sum(),
        pl.col('100thPercentile').sum(),
    ])
)

# Convert to pandas for compatibility with your existing code
print("Converting to pandas DataFrame...")
outlierCounts = final_counts.to_pandas().set_index('SampleID')

# Reindex to include all participants (fill missing with 0)
outlierCounts = outlierCounts.reindex(participant_list.astype(str), fill_value=0)
outlierCounts.index.name = 'participant'

# Ensure integer types
outlierCounts = outlierCounts.astype('int64')

print(f"\nComplete! Processed data for {len(outlierCounts)} participants")
print(f"Memory usage: {outlierCounts.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\nSummary statistics:")
print(outlierCounts.describe())

print(f"\nTotal outliers identified:")
print(f"  99th percentile: {outlierCounts['99thPercentile'].sum():,}")
print(f"  99.9th percentile: {outlierCounts['99.9thPercentile'].sum():,}")
print(f"  100th percentile: {outlierCounts['100thPercentile'].sum():,}")

outlierCounts.loc[:,['99thPercentile','99.9thPercentile','100thPercentile']].to_csv('LPSOutliersPerSample.txt',sep='\t',index=False)
