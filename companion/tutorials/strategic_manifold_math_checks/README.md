[English](./README.md) | [日本語](./README.ja.md)

# Checking the Strategic Manifold as a mathematical manifold (GI theory)

Code for the Qiita article on whether Gluzman's Strategic Manifold can be called a mathematical manifold, checking the formulas and numbers of twelve of his preprints with the tools of the business-environment manifold (in Japanese): https://qiita.com/etale_cohomology/items/8aacdc88da220b502ab9

The script runs four experiments:

- `exp_factor`: the exponential factor e^(1−K) in the stability index only ranges from 1 to e when K is in [0, 1]; breakdown of how S responds to K
- `recheck`: recompute values from Gluzman's preprints with their own formulas (Gaia, the Venezuela preprint, the direction of h, the Hannibal-type approximation)
- `rank_vs_sv`: with noise, the integer rank jumps to full rank at once, while the effective rank changes gradually; normalization of the shared-reality index ρ
- `two_uses`: two uses of the same Jacobian (stability of an equilibrium, and a ruler JᵀJ)

## Material

📄 [strategic_manifold_math_checks_JA.pdf](./strategic_manifold_math_checks_JA.pdf) (Japanese, 59 pages). A PDF version, with images, of the Qiita article "Can Gluzman's Strategic Manifold be called a mathematical manifold? — checking the formulas and numbers of twelve of his preprints with the tools of the business-environment manifold". The article is at https://qiita.com/etale_cohomology/items/8aacdc88da220b502ab9 .

## How to run

    pip install -r code/requirements.txt
    python code/gi_manifold_checks_jax.py            # all experiments
    python code/gi_manifold_checks_jax.py recheck    # a single experiment

The values from Gluzman's preprints in `recheck` are quoted from the preprints. All other numbers are fictional. This is teaching material for illustrating the ideas.

## Author

Étale Cohomology

## License

License: Creative Commons Attribution 4.0 International (CC BY 4.0)
