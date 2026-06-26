# How Long Does a Quick Kiss Take? Studying Event Duration of Light Verb Constructions Using Explicit Word Embeddings
Repo for LREC 2026 paper  ["How Long Does a Quick Kiss Take? Studying Event Duration of Light Verb Constructions Using Explicit Word Embeddings" by Lin de Huybrecht , Geraint A. Wiggins](https://doi.org/10.63317/5gsno5o8o3ve)

contact details: lin.de.huybrecht@vub.be

# Requirements
All the required Python libraries are listed in `code/env.yml`.

# Usage Example
To run the code in `/code/explore_vectorspace/semantic_projection.py` execute the command below in your terminal (after activating your own Python virtual environment with all the required dependencies installed).

Make a `.env` file at the same level where this README is saved within your local copy of this repository. In that file, create an environment variable `PATH_TO_REPO` with the absolute path to your local copy of this repository.

Execute the code by loading the environment variable and then running the Python code, e.g.,:

```
source ../.env && python explore_vectorspace/semantic_projection.py --vectorspace=$PATH_TO_REPO/code/io/ppmi.txt --basis-dimension=2000 --lvcs=$PATH_TO_REPO/code/io/LVC-FVC-pairs.csv --projection-words=$PATH_TO_REPO/code/io/duration_liu_chersoni.csv --output=$PATH_TO_REPO/code/io/projection_plain_verbs
```

# Licence
Distributed under MIT licence.  See LICENSE for more details.

# Citation
Please cite the following paper:

```
Huybrecht, L. d., & Wiggins, G. A. (2026). How Long Does a Quick Kiss Take? Studying Event Duration of Light Verb Constructions Using Explicit Word Embeddings. In Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026) (pp. 9618–9634). European Language Resources Association (ELRA). https://doi.org/10.63317/5gsno5o8o3ve.
```

BibTeX citation:

```
@inproceedings{huybrecht-etal-2026-how,
  title = {How Long Does a Quick Kiss Take? Studying Event Duration of Light Verb Constructions Using Explicit Word Embeddings},
  author = {Huybrecht, Lin de and Wiggins, Geraint A.},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = {May},
  year = {2026},
  pages = {9618--9634},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  editor = {Piperidis, Stelios and Bel, Núria and van den Heuvel, Henk and Ide, Nancy and Krek, Simon and Toral, Antonio},
  doi = {10.63317/5gsno5o8o3ve}
}
```

[Google Scholar updates](https://scholar.google.com/citations?user=rV3WQCoAAAAJ&hl=en)
