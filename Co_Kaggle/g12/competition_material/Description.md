# [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent/overview)

## Overview

Most AI agents only succeed in the single environment they were trained for, or in turn-based tasks that pause while the model thinks. You'll build one offline agent that plays real-time browser games and help solve a core industry bottleneck for live software agents that must act while the world keeps moving.

## Description

Open an unfamiliar web game, glance at the controls, and you can start playing in seconds. You watch the screen and adjust your moves as you go. The game doesn't pause while you think.

For AI agents, that everyday skill is still surprisingly hard. Today's foundation models score well on text and vision benchmarks, yet most of those tasks wait patiently for a reply. Live games force an agent to plan ahead and react under partial information (seeing only the current screen rather than the full game state). When the clock keeps running, current models often act too late or get stuck repeating the same move.

In this competition, you'll build one offline agent to play 32 browser games across 10 genres, from platformers and shooters to puzzles and racing. Each game gives your agent a short brief of its goal and controls. Beyond that, the agent plays entirely offline using raw screen frames and mouse-and-keyboard input while the game runs. Four of the 32 games are available for practice, while the other 28 stay hidden until evaluation with their own rules and physics.

Your work will help advance agent architectures that balance fast action with deeper planning and train agents that don't pause the game to think. A strong agent learns the game as it plays and can adapt to ongoing changes.
