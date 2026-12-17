# Local AI Culling - Future Development Policy

Treat Version 1.0 as the stable baseline.
Do not perform any further repository restructuring, architectural refactoring, module relocation, package renaming, or large code cleanup unless fixing a critical bug.

## Semantic Versioning
- **v1.0.x**: Bug fixes, stability improvements, performance optimizations, documentation updates.
- **v1.1**: Workflow improvements, UI/UX refinements, better photographer experience, better configuration options.
- **v2.0**: New AI capabilities, new detection models, new analysis modules, major architectural additions (only if justified).

## Real-World Testing & No Feature Creep
- The priority is using the software on real photography assignments. Future improvements must be driven by actual field experience.
- Whenever incorrect KEEP/REJECT decisions, UI friction, workflow bottlenecks, performance issues, or edge cases are discovered, document them and address them in the appropriate future version.
- Avoid adding features simply because they seem interesting. Every future feature should solve a real problem encountered during actual use.

Version 1.0 is considered feature complete. Treat this repository as a maintained software product.

## Git policy
- Commit when a piece of work is complete or at the end of a stage, not continuously.
- Push branches automatically with `git push -u origin <branch>`; push main directly when a task says to.
- Never create pull requests; never use force-push or rewrite pushed history.
- If a push is rejected or needs credentials, stop and report the exact error.
- Before pushing a branch, block only if the branch itself adds or modifies a file over 1 MB, any image/csv/npy/npz/onnx/task/pt file, or any file containing an absolute path under a user's home folder; files already on origin/main do not block a push.

## File locations
- Keep generated outputs, contact sheets, run folders, and scratch files outside the repository, in the sibling folder `../workspace` (never on the Desktop or in `/tmp`).
- Delete scratch files when a task ends. Use only the relative path `../workspace` (never absolute paths).

## v2.0 plan
- `v1.0.x` stays maintained on `main`. `v2-dev` develops the v2.0 architecture.
- v2 changes are driven by real-shoot evidence across two shoots (345 total photos, 80 photographer keeps): technical v1 scores did not predict the photographer's picks, and best-frame selection performed no better than chance.
- The v2 engine removes YOLO/subject scoring and automated `KEEP` / best-frame picks; instead, it only flags clear technical defects (`REJECT`) and passes the rest to `REVIEW` using safe local-sharpness, exposure, and single-face closed-eyes rules.
- Ranking remaining photos by learned photographer taste (shot-level few-shot personalization on YuNet/MediaPipe facial and visual features) comes next in a later v2 stage.
