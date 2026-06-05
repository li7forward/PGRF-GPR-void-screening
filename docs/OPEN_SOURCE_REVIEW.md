# Open-source Repository Review

Before packaging this repository, we reviewed representative GPR and paper-code releases and adopted the patterns that are useful for reproducibility.

## Repositories Checked

- gprMax: <https://github.com/gprmax/gprMax>
- gprMax documentation: <https://docs.gprmax.com/en/latest/>
- GPRNet: <https://github.com/zxleong/GPRNet>
- TunGPR: <https://github.com/LCA-Asset/TunGPR>
- GPR Object Detection with GAN augmentation: <https://github.com/Rushi314/GPR-Object-Detection>
- Road cavity detection Zenodo release: <https://zenodo.org/records/18301084>

## Practices Adopted

- Keep code, documentation, metrics, and configuration examples in separate folders.
- Keep large datasets and model weights external, but document the exact expected data layout.
- Provide scripts for converting raw or manifest-based data into training views.
- Include a quick-start path and a full reproducibility path.
- Include manuscript-level CSV metrics so tables can be audited.
- Provide citation metadata and a permissive license.

## Practices Avoided

- Committing raw radargrams, checkpoints, or local machine paths.
- Releasing notebook-only code without command-line scripts.
- Mixing generated figures, raw data, and training code in a flat folder.
