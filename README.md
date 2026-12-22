# Protein language model embeddings for phage–host prediction

Tools to embed whole bacterial and phage proteomes with protein language models (ESM2 and ProtT5) on a GPU cluster. The resulting genome-level features are used to predict which phages infect which *E. coli* strains.

I wrote this pipeline as part of my phage–host interaction work in the Arkin Lab at Berkeley Lab. The modeling results from that project are in a manuscript in preparation. This repository holds the embedding code.

## What it does

1. Reads one protein FASTA file (`.faa`) per genome.
2. Embeds every protein with ESM2 or ProtT5. Long proteins are cut to a set context length.
3. Mean-pools the per-residue embeddings into one vector per protein. Writes one file of protein embeddings per genome.
4. On SLURM clusters, `scripts/run_slurm.py` writes and submits one GPU job per batch of genomes.

## Data

`escherichia/data/interaction_matrix.csv` has 38,592 strain–phage pairs (402 strains × 96 phages), labeled 1 for infection and 0 for none.

## Quick start

```bash
pip install -r pLMs/ESM2/requirements.txt
python pLMs/protembed/main.py --model_name ESM2 \
  --input_dir path/to/faa_files --output_dir path/to/embeddings --test_mode
```

`--test_mode` loads only a few sequences, so you can check that everything works before a full run.

## Repository layout

```
pLMs/protembed/   embedding package (ESM2 and ProtT5 wrappers, workflow)
pLMs/scripts/     SLURM job generation and submission
escherichia/data/ strain × phage interaction labels
```

## Credits

`esm2_func.py` is adapted from Meta's [ESM](https://github.com/facebookresearch/esm) `extract.py` (MIT license).
