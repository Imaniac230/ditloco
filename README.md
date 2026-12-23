# Diffusion Transformer Locomotion Controller (DiTLoCo)

This repository contains only source files for the `DiTLoCo: Online Diffusion Transformer Learns Velocity
Control Dynamics with Zero Demonstrations` paper web page.

It can be used as a centralized workspace for the main implementation code projects:
1. [Core Algorithm Package](https://github.com/Imaniac230/ddiffpg/tree/diffusion_transformer)
2. [Locomotion Environment Package](https://github.com/Imaniac230/diffusion_controller/tree/master)
3. [ROS Bridge Package](https://github.com/Imaniac230/agent_ros/tree/master)

Install the [vcstool](https://github.com/dirk-thomas/vcstool) and import all three into a `workspace` folder:

```bash
git clone https://github.com/Imaniac230/ditloco.git
vcs import ditloco < ditloco/ditloco.repos
```

Follow their READMEs for installation and usage.
