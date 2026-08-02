# CAAT

## Contact-Aware Attention Scaling and Tactile Masking for Data-Efficient Contact-Rich Manipulation

This is the code repository for **CAAT**, a lightweight framework for data-efficient visuo-tactile policy learning in contact-rich manipulation.

> **Status:** The repository is currently a placeholder. Training and evaluation code will be released soon.

## Overview

Vision is generally most useful before contact, while tactile feedback becomes especially informative during physical interaction. Existing Transformer-based visuo-tactile policies typically concatenate modalities or learn a global gating function, requiring the policy to infer this phase-dependent relationship from demonstrations.

CAAT introduces an explicit contact-aware prior through two modular components:

- **Dynamic Tactile Masking (DTM):** compares current tactile tokens with a non-contact reference and suppresses unchanged background regions.
- **Contact-Aware Attention Scaling:** computes modality-specific action-query readouts and emphasizes visual features before contact and tactile features during contact.

CAAT can be integrated with Transformer-based policy backbones without modifying their action decoders. We evaluate it with ACT, Diffusion Policy, and π₀.

## Results

- On the UniVTAC simulation benchmark, CAAT with ACT achieves an average success rate of **69.6%**, improving over direct visuo-tactile fusion and learnable gating by **18.0** and **10.0 percentage points**, respectively.
- In real-world contact-rich manipulation, CAAT achieves an average success rate of **60.0%** across ACT, Diffusion Policy, and π₀, outperforming the strongest baseline by **21.1 percentage points** on average.
- The real-world evaluation uses a two-finger visuo-tactile UMI-style gripper for both demonstration collection and policy deployment.

## Project Links

- **Project repository:** [https://github.com/mrJiangjm/caat](https://github.com/mrJiangjm/caat)
- **Paper:** Coming soon
- **Project page:** [https://mrjiangjm.github.io/caat/](https://mrjiangjm.github.io/caat/)

## Citation

If you find this work useful, please cite:

```bibtex
@misc{jiang2026caat,
  title  = {CAAT: Contact-Aware Attention Scaling and Tactile Masking
            for Data-Efficient Contact-Rich Manipulation},
  author = {Jiaming Jiang and Yuzhe Huang and Hao Liang and Pei Lin
            and Shengcheng Luo and Fanrong Dong and Jiaping Wu
            and Chenxi Xiao and Wanlin Li and Ziyuan Jiao},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

The license will be added together with the code release.
