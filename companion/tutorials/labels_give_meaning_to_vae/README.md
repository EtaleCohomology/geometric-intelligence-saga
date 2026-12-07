# Giving Meaning to the Latent Space of a VAE with Labels

## Qiita article (PDF version)

The Qiita article that explains this code is available as a PDF in the `Qiita_article` folder of this directory, so you can read the full text and figures without opening Qiita. The article is written in Japanese.

- Qiita article: [ラベルで VAE の潜在空間に意味を与える ── 半教師つき・条件つき VAE の代表的な4本の論文](https://qiita.com/etale_cohomology/items/9ed6f64695c65ccfcc80) (Giving meaning to the latent space of a VAE with labels: four representative papers on semi-supervised and conditional VAEs)
- PDF version: [Qiita_article/labels_give_meaning_to_vae_qiita.pdf](Qiita_article/labels_give_meaning_to_vae_qiita.pdf) (A4, 21 pages)

### Folder structure

```
labels_give_meaning_to_vae/
├── README.md
├── README.ja.md
├── code/
│   ├── gi_few_labels_jax.py
│   └── requirements.txt
└── Qiita_article/
    └── labels_give_meaning_to_vae_qiita.pdf
```

This folder also contains the code used in the article.

Using synthetic data, the code runs the following experiments:

- `labels`: varies the number of labels (0, 20 and 200) and compares the information (how well the whole latent space explains the factors) with the alignment (how well each axis explains a factor)
- `compare`: with the same 20 labels, compares learning jointly with conditioning afterwards (semantic directions), over five random seeds
- `manipulate`: moves an axis or a semantic direction and checks, with a reader of the true factors, whether only the intended factor changes
- `correlated`: trains on data in which the factors are correlated, and tests on data in which they are not

## How to run

    pip install -r code/requirements.txt
    python code/gi_few_labels_jax.py            # all experiments (a few minutes on a CPU)
    python code/gi_few_labels_jax.py compare    # a single experiment

All numbers are synthetic. This is teaching material for understanding the ideas.

## Author

Étale Cohomology

## License

License: Creative Commons Attribution 4.0 International (CC BY 4.0)
