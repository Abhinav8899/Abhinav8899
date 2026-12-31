<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <img src="./assets/hero-light.svg" width="100%" alt="A city seen from above, with the name ABHINAV in the middle and a drone's flight path weaving between the buildings and around the letters">
</picture>

<sub>That is a real RRT* run: 1,700 nodes, finding a way through the buildings and around my name. <a href="./assets/hero.py">See the code</a>.</sub>

## I work on getting drones from A to B.

I'm a B.Tech Computer Science student at Rajkiya Engineering College, Kannauj. I research path planning for UAVs, and I also build compilers and AI video tools. Away from the keyboard, I'm usually trying to photograph the Sun or catch a lightning strike.

[LinkedIn](https://www.linkedin.com/in/abhinav8899) · [Published paper](https://doi.org/10.1088/2631-8695/ae9b5e) · [All repositories](https://github.com/Abhinav8899?tab=repositories)

## Published research

### [Optimizing 3D UAV navigation via a high-efficiency hybrid RRT*-DQN approach](https://doi.org/10.1088/2631-8695/ae9b5e)

A. Bajpai, **Abhinav**, N. K. Tiwari. *Engineering Research Express* 8, 175214 (2026)

RRT* does the searching. When several routes are nearly tied on cost, a small Deep Q-Network helps pick between them.

| Path efficiency | Trajectory smoothness | Compared against | Tested on |
|:--|:--|:--|:--|
| up to **97.7%** | above **99.86%** | **7** other planners | **4** 3D environments, 30 runs each |

**[Read the code](https://github.com/Abhinav8899/UAV-path-planning-using-RRT--DQN)**: the planner, all seven baselines, and the benchmark and ablation scripts. Python, PyTorch.

## Things I've built

### [Faceless AI Video Studio](https://github.com/Abhinav8899/Faceless_AI_Video_Studio)

Drop in a script and get back a finished YouTube video, with narration, illustrated scenes, animated maps, captions and thumbnails. It renders on your own GPU. If a character stops looking like themselves between scenes, it notices and redraws the shot.

`Python` `ComfyUI` `FLUX` `Wan 2.2` `Qwen3-TTS` `FFmpeg`

### [Smart Mini C Compiler](https://github.com/Abhinav8899/Smart-mini-C-compiler)

A compiler front end for a C-like language, from source text to three-address code. Type `count` when you declared `counter`, and it points at the line and asks *"Did you mean 'counter'?"* Built with Aditya Singh.

`C` `Flex` `Bison`

### [Improved Dijkstra in 3D](https://github.com/Abhinav8899/Improved-dijkstra-path-planning-in-3D-environment)

A grid-based drone path planner that searches in 18 directions around boxes and spheres. If it can't reach the goal, it returns the closest partial path it found.

`Python` `NumPy`

## What I work with

| | |
|:--|:--|
| **Languages** | Python, C, Java, JavaScript, Bash |
| **Planning and learning** | RRT*, A*, Dijkstra, grey wolf optimization, deep Q-learning, PyTorch |
| **Data** | PostgreSQL, MongoDB |
| **Systems** | Arch Linux, Ubuntu, Git |

## What I'm exploring next

- Coordinating swarms of drones
- Planners that combine classical search with learning
- Languages that can prove a program protects privacy, using differential privacy
