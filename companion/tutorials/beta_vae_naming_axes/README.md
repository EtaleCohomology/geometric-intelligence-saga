[English](./README.md) | [日本語](./README.ja.md)

# Does a larger β give meaning to the axes of a latent space?

Code for the Qiita article (in Japanese) on naming the axes of a β-VAE with human words, using only a few labels.

The script runs five experiments:

- `unsup`: vary β without labels and compare informativeness and axis alignment (five random seeds)
- `naming`: name the axes of a β-VAE afterwards, using 20 labels
- `semi`: build 20 labels into training (semi-supervised)
- `human`: when human labels do not coincide with the factors that generated the data
- `geometry`: β versus reconstruction error, number of active latent dimensions, and the minimum singular value of the decoder Jacobian (the ruler on the latent space)

## Material

📄 [beta_vae_naming_axes_JA.pdf](./beta_vae_naming_axes_JA.pdf) (Japanese, 22 pages). A PDF version, with images, of the Qiita article "Does a larger β give meaning to the axes of a latent space? — an experiment in naming the axes of a β-VAE with human words, using only a few labels". The article is at https://qiita.com/etale_cohomology/items/25f9846dc25c76934cf1 .

## How to run

    pip install -r code/requirements.txt
    python code/gi_beta_vae_labels_jax.py            # all experiments (about 7 minutes on CPU)
    python code/gi_beta_vae_labels_jax.py geometry   # a single experiment

All numbers are results on fictional data. This is teaching material for illustrating the ideas.

## Author

Étale Cohomology

## License

License: Creative Commons Attribution 4.0 International (CC BY 4.0)
