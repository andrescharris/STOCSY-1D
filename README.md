# STOCSY 1D

**Statistical Total Correlation Spectroscopy (STOCSY)** on sets of 1D ¹H NMR spectra,
for metabolite identification in metabolomics.

## Features

- Load a set of 1D ¹H NMR spectra (`.csv`, tab separated: ppm + one column per sample)
- Sum spectrum and peak picking (% of the maximum)
- STOCSY: covariance of the driver peak with the whole spectrum, coloured by correlation
- View panel: zoom (horizontal, vertical, mouse wheel), pan
- Save the STOCSY trace (`.csv`: ppm, correlation, covariance) to search it in NMRMultiDB
- Save figures at a chosen size and resolution (PNG, TIFF, JPG, vector PDF/SVG)

## Installation

    pip install -r requirements.txt

## Usage

    python STOCSY_1H.py

## Method

STOCSY was introduced by:

Cloarec, O.; Dumas, M.-E.; Craig, A.; et al.
**Statistical Total Correlation Spectroscopy: An Exploratory Approach for Latent Biomarker
Identification from Metabolic ¹H NMR Data Sets.**
*Anal. Chem.* **2005**, 77, 1282–1289.
DOI: [10.1021/ac048630x](https://doi.org/10.1021/ac048630x)

## License

MIT. See [LICENSE](LICENSE).