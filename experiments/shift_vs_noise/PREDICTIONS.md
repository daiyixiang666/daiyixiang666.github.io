# shift 8 vs noise x8: plan and predictions, written before any run (2026-12-26)

Question: Section 4.3 of the timestep article says noise xc and shift c draw the same SNRs, but only noise xc moves the loss weight too.
Does that change the trained model, and is it the weight or the network input that matters?

Data: 64x64 canvases, 2x2 coloured MNIST digits, diagonal quadrants share a colour. The 8x8 block means carry colour and layout
(coarse structure), the strokes are detail. c = 8 matches the side ratio 64 / 8.

Arms, all predict x, same x / noise / sigma stream and same init for a given seed, weights normalised to mean 1:
S = shift input, 1/sigma'^2 (plain shift). N = noise input, 1/sigma^2 (SenseNova, JiT).
SW = shift input, 1/sigma^2. NW = noise input, 1/sigma'^2.
Weight effect = S vs SW and NW vs N. Input effect = S vs NW and SW vs N.

Stages: (1) test, cls, 300-step smoke. (2) lr pilot: seed 0, lr 1e-4 / 3e-4 / 1e-3, 5000 steps, tag pilot.
(3) main: each arm at its own best pilot lr, seeds 0-2, 15000 steps. Primary metric: fd_detail at 50 steps. Secondary: fd_coarse, legible, diag_rule, errors.
Pilot runs choose the lr only and are not reported as results.

Predictions
1. At the clean end (levels 5%, se=3 and below; the 5% level is sigma_e = 4.8) the 1/sigma^2 arms (N, SW) have lower x error than the 1/sigma'^2 arms (S, NW). At the noisy end the order is reversed, by a small amount.
2. fd_detail: N and SW better than S and NW. If S is equal or better, the weight argument has no practical effect here.
3. fd_coarse and diag_rule: nearly no difference between the weights, since both see the same coarse information.
4. Input effect is smaller than weight effect. The sign is unknown: noise input reaches std 8, but its time value spreads over (0.37, 0.89) instead of (0.83, 0.985).
5. The differences are modest. With sigma_e < 1 in 0.016% of samples, all arms learn the finest detail badly.

Limits: small model, synthetic images, one resolution per model (so no noise-scale embedding), pixel space. It cannot give the size of the effect in SenseNova.

Amendment, 2026-12-26, after the 5000-step pilot (1 seed, lr 1e-4 / 3e-4 / 1e-3) and before any further run
- What the pilot showed: all four arms were best at 1e-3, the edge of the grid. N and SW had lower fd_detail than S and NW at every lr. 200 steps were worse than 50 in 11 of 12 runs, most in S and NW.
- lr grid extended with 2e-3 and 3e-3. Rule unchanged: lowest fd_detail at 50 steps, per arm.
- Hypothesis for the 200-step result: the last Euler step returns the x prediction at the last nonzero level, sigma_e = 0.16 (50 steps) or 0.04 (200 steps), where training has almost no samples. fd_detail may therefore measure extrapolation at the clean end.
- Added secondary metrics gen*_stop1 and gen*_stop3: same grid, but the last prediction is made at sigma_e ~ 1 or ~ 3. The primary metric stays fd_detail at 50 steps with the full grid.
- If the hypothesis holds: with a stop, 200 steps are no longer worse than 50. If the N/SW advantage disappears with a stop, the weight effect comes only from the undertrained clean end, and the article must say so.
- Predictions 1-5 are unchanged. Nothing about N/SW vs S/NW counts as a blind prediction for the direction seen in the pilot, only for its size and stability over seeds.

Amendment 2, 2026-12-26, after the lr extension (2e-3, 3e-3; 1 seed, 5000 steps) and before the main runs
- fd_detail at 50 steps: S 603 / 610, SW 378 / 528, N 957 / 627, NW 909 / 712 (lr 2e-3 / 3e-3). The claim in the first amendment that N and SW beat S and NW at every lr does not hold at 2e-3 and above: S beats N there. At equal lr, SW still beats S.
- The clean-end hypothesis fits: with stop1, 200 steps beat 50 in 8 of 8 runs; without it they lose in 7 of 8. The metric to read next to the primary one is therefore gen200_stop1.
- At 2e-3 and 3e-3 the shift-input arms (S, SW) beat the noise-input arms (N, NW) on gen50 and gen200_stop1. So prediction 4 (input effect smaller than weight effect) may fail, and the sign would favour the shift input.
- lr rule made automatic (`svn.py auto`): while an arm's best pilot lr is the largest tried, add 5e-3, then 8e-3, then 1.2e-2. A diverged run counts as worst. Then main: best lr per arm, seeds 0-2, 15000 steps, 10000 samples. Primary metric unchanged.
- Read-out: weight effect S vs SW and NW vs N, input effect S vs NW and SW vs N, plus the comparison the article is about, S vs N. An effect is called clear only if all 3 paired seeds agree in sign on both gen50 and gen200_stop1.
