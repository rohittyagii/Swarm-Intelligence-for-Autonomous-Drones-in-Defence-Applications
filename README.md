# Swarm Intelligence for Autonomous Drones in Defence Applications

[![Read the Paper](https://img.shields.io/badge/Read_the_Paper-PDF-red?style=for-the-badge&logo=adobeacrobatreader)](https://github.com/rohittyagii/Swarm-Intelligence-for-Autonomous-Drones-in-Defence-Applications/raw/main/paper/Swarm-Intelligence-for-Autonomous-Drones-in-Defence-Applications.pdf)

## Abstract
Swarm intelligence (SI) applies decentralised control to groups of autonomous agents. This paper evaluates SI for autonomous drone systems in military environments. The study analyses foundational algorithms for path planning and formation control. These include Ant Colony Optimisation (ACO), Particle Swarm Optimisation (PSO), and the Boids model. The research examines contemporary defence applications. Examples include the United States Army EDGE 22 exercise and combat swarm drones developed by the Defence Research and Development Organisation (DRDO). The paper assesses the economic asymmetries of counter drone operations. It evaluates defensive strategies incorporating directed energy weapons. The legal parameters of Lethal Autonomous Weapon Systems (LAWS) are defined. The study executes simulation experiments using the PX4 Autopilot flight stack and the Gazebo environment. The experiments compare hierarchical leader follower architectures against decentralised Boids control. The simulations inject electronic warfare (EW) jamming and Byzantine faults. Quantitative data show an inverse relationship between agent count and task completion time. Network packet loss scales with both agent count and jamming intensity. Kinematic energy drain limits high complexity manoeuvres for large swarms. Malicious agent nodes severely degrade swarm spatial coherence. The paper concludes with an assessment of quantum computing applications for future SI architectures.

## Repository Structure
- **`paper/`**: Contains the LaTeX source code and the final compiled PDF.
- **`src/`**: Python source code for swarm simulations, path planning (ACO/PSO), and data extraction.
- **`data/`**: Raw telemetry data and statistical summaries from the simulations.
- **`figures/`**: Generated plots for task completion time, area covered, packet loss, and swarm coherence.

## Instructions to Build the PDF
To compile the LaTeX source code locally:
```bash
make pdf
# OR
./paper/build.sh
```

## Viewing on Mobile
If you have trouble viewing the PDF directly within the GitHub mobile app (e.g., seeing an "unable to render code block" error), please use the **Read the Paper** button above to download/view the raw PDF directly, or open the repository in a standard mobile web browser like Safari or Chrome.
