# Clinical Progression of Clonal Hematopoiesis

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2025.02.28.640879-red)](https://doi.org/10.1101/2025.02.28.640879) 

This repository contains the computational framework and analysis code for our study: **"Clinical progression of clonal hematopoiesis is determined by a combination of mutation timing, fitness, and clonal structure"**.

![alt text](<Summary cohorts.png>)


## Overview

Clonal hematopoiesis (CH) affects 10-18% of healthy aged individuals and is associated with increased risk of blood cancers and cardiovascular disease. This study introduces a unified analytical framework to understand how mutation timing, clonal fitness, and structure together determine clinical outcomes in CH.

### Key Findings

- **Three critical factors** determine CH progression: mutation fitness, timing of acquisition, and clonal structure
- **Gene-specific fitness differences**: RNA splicing mutations show higher fitness than epigenetic regulator mutations
- **Clonal interactions matter**: Multiple clones in the same individual affect each other's growth
- **Timing is crucial**: Higher fitness mutations tend to appear later in life
- **MACS120 metric**: A novel predictor combining fitness and timing that outperforms traditional VAF measurements

## Features

- **Longitudinal clonal dynamics modeling** using birth-death processes
- **Fitness inference** from variant allele frequency (VAF) trajectories
- **Clonal structure determination** through hidden Markov models
- **Age at Time of Mutation Acquisition (ATMA)** estimation
- **MACS120 calculation** for clinical risk prediction
- **Cross-cohort analysis** framework for standardized inference

## Installation

To install the package, clone the repository and install the provided conda environment available in **env/CH.yml**. A full list of each package version using for testing is available in the env folder.

### Setup

```bash
# Clone the repository
git clone https://github.com/elc08/Clonal-Haematopoiesis.git
cd Clonal-Haematopoiesis

# Create virtual environment (recommended)
conda env create -f env/CH.yml

# set bash script permissions to run synthetic pipeline
chmod +x synthetic_run.sh
```

## Usage

### Quick Start

To run the complete analysis pipeline on synthetic data:

```bash
bash synthetic_run.sh
```

This script will:
- Read sample .csv files containing synthetic mutation and survival data in the format expected for this pipeline. 
	- **synthetic/synthetic_ns_df.csv**: contains a list of sequencing non-synonymous mutations.
	- **synthetic/synthetic_syn_df.csv**: contains a list of sequencing synonymous mutations. 
	-  **synthetic/synthetic_survival_df.csv**: contains a list of survival information for every synthetic participant.
- Create a list of python class objects corresponding to individuals from mutational .csv file and perform qc filtering based on stability of mutation reads and depth.
- Run LiFT to discard sequencing artefacts or non-growing mutations.
- Run fitness inference and clonal structure analysis
- Run deterministic model to infer ATMA

This pipeline will produce files necessary to run python files in the **plots** folder.
To reproduce figures from the paper it is, however, necessary to run the pipeline with real data.

## Cohorts Analyzed

This framework was developed and validated using data from:

- **Lothian Birth Cohorts (LBC)**: 85 participants, ages 70-82
- **SardiNIA**: 385 participants, Southern European founder population
- **Women's Health Initiative (WHI)**: 182 postmenopausal women, ages 50-79

Total: **713 participants** with **2,341 longitudinal observations**

## Citation

If you use this code in your research, please cite:

```bibtex
@article {Latorre-Crespo2025.02.28.640879,
	author = {Latorre-Crespo, Eric and Robertson, Neil A. and Kosebent, E. Gozde and MacGillivray, Louise and Murphy, Lee and Uddin, Mesbah and Whitsel, Eric and Honigberg, Michael and Bick, Alex and Reiner, Alexander P. and Orr{\`u}, Valeria and Marongiu, Michele and Cucca, Francesco and Fiorillo, Edoardo and Deary, Ian J. and Harris, Sarah and Cox, Simon and Marioni, Riccardo and Schumacher, Linus and Chandra, Tamir and Kirschner, Kristina},
	title = {Clinical progression of clonal hematopoiesis is determined by a combination of mutation timing, fitness, and clonal structure},
	elocation-id = {2025.02.28.640879},
	year = {2025},
	doi = {10.1101/2025.02.28.640879},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2025/03/03/2025.02.28.640879},
	eprint = {https://www.biorxiv.org/content/early/2025/03/03/2025.02.28.640879.full.pdf},
	journal = {bioRxiv}
}
```

## Data Availability

- **LBC data**: Available through dbGAP (phs000821.v1.p1) and LBC Data Access Collaboration
- **SardiNIA data**: Available through dbGAP (phs000313.v3.p2) and EGA (EGAD00001007683, EGAD00001007682)
- **WHI data**: Available through dbGAP (phs000200.v12.p3)