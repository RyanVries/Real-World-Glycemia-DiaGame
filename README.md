# Digital phenotyping reveals distinct between- and within-person associations with glycemic dynamics in type 2 diabetes

Analysis code for the article:

> de Vries, R., Reinders, E.F.H., Haak, H.R. & van Riel, N.A.W. Digital phenotyping reveals distinct between- and within-person associations with glycemic dynamics in type 2 diabetes. *npj Metabolic Health and Disease* **4**, 49 (2026). https://doi.org/10.1038/s44324-026-00141-1

This repository contains the complete Julia code used to produce the results reported in the article. The study data are not included (see [Data availability](#data-availability)).

This work is part of the DiaGame project, funded by the Dutch Research Council (NWO) Data2Person programme (grant 628.011.027), and was carried out in collaboration with Máxima Medical Center.

---

## Repository structure

```
Real-World-Glycemia-DiaGame/
├── main.jl          # Entry point: runs the full analysis pipeline
├── DataLoader.jl    # Data import and preprocessing (called by main.jl)
├── Project.toml     # Julia package environment
├── Manifest.toml    # Exact dependency versions
├── LICENSE
└── README.md
```

---

## Requirements

- **Julia 1.12.5** ([download](https://julialang.org/downloads/)). The pinned dependency versions in `Manifest.toml` were resolved with this version; other 1.12.x releases should work but have not been tested.
- All package dependencies are specified in `Project.toml` and `Manifest.toml`.

---

## Usage

**1. Clone the repository and instantiate the environment**

```bash
git clone https://github.com/RyanVries/Real-World-Glycemia-DiaGame.git
cd Real-World-Glycemia-DiaGame
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This installs all dependencies at the versions recorded in `Manifest.toml` and only needs to be done once.

**2. Obtain the data**

See [Data availability](#data-availability).

**3. Set the data path**

At the top of `DataLoader.jl`, point `DATA_PATH` to your local data directory:

```julia
DATA_PATH = "/path/to/your/data"
```

**4. Run the analysis**

```bash
julia --project=. main.jl
```

This executes the full pipeline and reproduces the results reported in the article.

---

## Data availability

The participant data are not included in this repository. They are available upon request via the [Health-RI data catalog](https://catalogus.healthdata.nl/nl/datasets/948f97ef-a0ff-458f-a1bb-b65d3c8ab0fd), as described in the Data Availability Statement of the article.

---

## Citation

If you use this code, please cite the article:

```bibtex
@article{devries2026digital,
  author  = {de Vries, Ryan and Reinders, Edouard F. H. and Haak, Harm R. and van Riel, Natal A. W.},
  title   = {Digital phenotyping reveals distinct between- and within-person associations with glycemic dynamics in type 2 diabetes},
  journal = {npj Metabolic Health and Disease},
  year    = {2026},
  volume  = {4},
  pages   = {49},
  doi     = {10.1038/s44324-026-00141-1}
}
```

---

## License

This code is released under the [MIT License](LICENSE).

---

## Contact

**Ryan de Vries**
Eindhoven University of Technology (TU/e)
r.d.vries@tue.nl

Questions about the code are welcome by email or as a GitHub issue.
