# PhysiHeat presentation: script and guide

Deck: [PhysiHeat Video Presentation](https://claude.ai/artifact/NSx13KL9wBmzRv2vJ1qJQ9), 18 slides. The deck is private until Pragya shares it from the page's Share menu. Every script below is also in the speaker notes of its slide.

| Presenter | Slides | Time |
|---|---|---|
| Pragya | 1–7 | about 3:00 |
| Soham | 8–12 | about 2:45 |
| Neeti | 13–18 | about 3:20 |

Total about 9 minutes.

Numbers come from `results/freiburg/RESULTS_seeds.md` (made by `scripts/12_aggregate_seeds.py`):
- C0, C2 and C4: mean ± sd over seeds 0, 1 and 2.
- C1, C3, LightGBM and the two ablations: one seed.

If more runs land, update the slides and this script together.

---

## 1. How the talk follows the brief

| Brief section | Slides | Speaker |
|---|---|---|
| 1. Introduction: the input ↔ output we learn | 1–2 | Pragya |
| 2. Dataset: samples, pretraining, observations, design choices | 3–5 | Pragya |
| 3. Baseline: closest state of the art, architecture, loss | 6–7 (Pragya), 8 (Soham) | Pragya → Soham |
| 4. Innovations: intuition, changes, results, with diagrams and equations | 9–12 (Soham), 13–18 (Neeti) | Soham → Neeti |

**The innovations are told as questions, not as a list of modules.** Each rung of the ladder asks one question about what the network is missing. Every innovation slide has the same layout:
- **What we noticed:** the observation that raised the question.
- **Our idea:** the intuition, in plain words.
- **Why this design:** why this mechanism, and not the obvious alternative.
- **A diagram:** where the change sits in the network.
- **Lesson:** one line on what the result taught us, with a single number.

---

## 2. Presenting tips

- **Lead with the question, end with the lesson.** The number is evidence for the lesson, not the point.
- **Speak to the diagram, not the cards.** The cards are short on purpose; the script carries the explanation.
- **Hand over by name.** The last sentence of slides 7, 9 and 12 hands over to the next speaker.
- **Say "degrees" or "degrees Celsius", not "kelvin",** except when quoting the paper's 1.93 K.
- **Never claim a speed-up over SOLWEIG.** We measured our inference (33 ms per tile) but not SOLWEIG on the same hardware.
- **Name the caveats yourself** (slide 18) before the examiners raise them.

---

## 3. Script, slide by slide

### Pragya

**Slide 1 · Cover: PhysiHeat** (about 10 s)
On screen: title, a street cross-section with a tree shading one pedestrian while another stands in the sun, team names.

> Hi, we're Soham, Neeti and Pragya, and this is PhysiHeat: a deep-learning emulator of street-level heat stress, built so planners can test where new trees cool pedestrians the most. I'll cover the task, the data and the baseline paper; Soham covers the baseline's loss and our first innovations; Neeti covers our physics-guided model and the results.

**Slide 2 · Map + weather in, a heat map out** (about 30 s)
On screen: map-layer tile + weather card → model fθ → Tmrt heat-map tile, and the mapping as one line.

> We learn one mapping. The input is a 500-metre square of a city at 1-metre resolution, described by map layers: building heights, tree-canopy heights, wall height and orientation, ten sky-view-factor maps and land cover. Plus nine weather numbers for one hour: air temperature, humidity, solar radiation, wind speed and direction, rain, pressure, and the sun's elevation and azimuth. The output is mean radiant temperature, Tmrt, in degrees Celsius at every pixel: the radiant heat a person on the street actually feels. Our labels come from SOLWEIG, a physics model, so every network here is a fast emulator of that physics.

**Slide 3 · 12,180 hourly heat maps, every label from SOLWEIG** (about 20 s)
On screen: 45 areas, 28 days, 12 hours, 12,180 maps; source, preprocessing and pretraining cards.

> Our data is the public Freiburg archive that the baseline paper used: 45 areas of 500 by 500 metres at 1-metre resolution, 28 summer days from 2019 to 2022, and 12 daylight hours each. That's 12,180 hourly Tmrt maps, about three billion labelled pixels. The archive ships no heat labels, so we ran SOLWEIG ourselves to make them, after estimating the ground height under buildings, which we checked to 7 centimetres on the one area with a real elevation map. There's no pretraining: every model trains from scratch.

**Slide 4 · Held-out splits and what we noticed** (about 20 s)
On screen: split table (train, val, test, test_space, test_time) and three observation cards.

> We never split random pixels. We hold out whole areas, using the baseline's own five test areas, and whole days: the three hottest are test days, with a one-day buffer. That gives three test sets: new places, new heat, and both. Three observations from the data. Shade is the switch: on training pixels, sunlit Tmrt sits about 41 degrees above air temperature per kilowatt of sunshine, shaded pixels only about 2 degrees above. The test days are hotter than any training day, so models must extrapolate. And sun-to-shade edges are very sharp, which a blurry network will get wrong.

**Slide 5 · Six choices, and why we made them** (about 40 s)
On screen: six cards: mask roofs; hold out whole areas and days; test on the hottest days; no flips or rotations; normalise on training data only; land cover as yes/no channels.

> Before the models, six choices that shape all of them. We mask roofs, because nobody walks on a roof, and scoring roofs would reward easy flat pixels and hide errors on the street. We hold out whole areas and whole days, because neighbouring pixels and hours are near-copies: a random split would test memory, not generalisation. We test on the hottest days, because heatwaves are when this map matters, and it forces the model beyond the weather it learned from. We don't flip or rotate maps, because a flipped map has shadows pointing away from the sun, which would teach wrong physics. Normalisation statistics come from training data only, so nothing leaks from the test areas. And in our models land cover is a set of yes-or-no channels, because grass, code five, isn't five times paved, code one. The baseline keeps its raw codes, as in its paper.

**Slide 6 · Schrodi et al., NeurIPS 2023: a U-Net that stands in for SOLWEIG** (about 30 s)
On screen: their question, problem and answer; the 1.93 K they report; why it is our baseline; related work.

> Our baseline is Schrodi and colleagues, NeurIPS 2023. Their question was where Freiburg should plant trees to reduce pedestrian heat. Scoring thousands of candidate tree layouts with SOLWEIG over many hours is far too slow, so they trained a U-Net to emulate SOLWEIG's Tmrt and put it inside a tree-placement optimiser. It is the closest state of the art to our work: the same target, the same city data and public code. They report 1.93 kelvin L1 error against SOLWEIG. They released no weights or labels, so we retrain their network on ours.

**Slide 7 · Weather enters once, at the coarsest level** (about 35 s)
On screen: the C0 encoder–decoder diagram, with the weather arrow into the 512 × 32² bottleneck.

> We ported their network line for line. Sixteen input channels: elevation, buildings, trees, land cover, walls and ten sky-view maps. Four encoder levels, each a single 3-by-3 convolution with weight normalisation, batch norm and ReLU, stride 2 after the first, down to 512 channels at 32 by 32. The nine raw weather values go through one linear layer and are added once, here at the bottleneck. Three transposed-convolution levels come back up; each concatenates the matching encoder features over the skip and mixes them with a 1-by-1 conv. A final conv outputs standardised Tmrt, which is converted back to degrees Celsius. Over to Soham.

### Soham

**Slide 8 · Masked L1, and 4.08 °C on our hardest test** (about 35 s)
On screen: `L1 = Σ m·|ŷ − y| / Σ m`, their training recipe, C0's MAE on the three test sets (mean of 3 seeds), and the longer-trained C0 at 3.29 °C.

> The baseline trains on masked L1: the mean absolute difference between predicted and SOLWEIG Tmrt, counted only on open ground where pedestrians walk, on standardised targets. We kept their recipe: Adam at learning rate 1e-3, decayed every step, batch 32, 256-pixel crops. Averaged over three seeds, it reaches 2.43 degrees mean absolute error on new areas with familiar weather, 3.79 on the hottest unseen days, and 4.08 on new areas during those days, our main test. To give it a fair chance we also trained it longer, with batch 16 for 20 epochs: that brings it to 3.29. It does not match the paper's 1.93 because our labels, days and hours differ, so we only compare models on our own split.

**Slide 9 · Four questions, one idea at a time** (about 30 s)
On screen: a rising staircase C0 → C4; each rung shows the question it asks, with the mechanism and test MAE in small type.

> The baseline gave us our starting intuition. The only thing that changes from hour to hour is the weather, and the baseline tells the network about it once, deep inside, at the coarsest level. So instead of trying many architectures at random, we asked four questions, one per rung. Is the network looking in the right places? Does every layer know the weather? Can it see a shadow from far away? And why make it relearn physics we already know? Each rung keeps everything before it and adds one idea, with the same backbone and training recipe, so whatever changes in the error belongs to that one idea. I'll take the first three questions; Neeti takes the last.

**Slide 10 · C1: Is it looking in the right places?** (about 35 s)
On screen: noticed / idea / why cards; a flow of block features → channel attention → spatial attention → skip gate; lesson line.

> Our first question: is the network looking in the right places? What we noticed: whether a spot is shaded depends on its surroundings, the tree next to it or the wall to its south, and most of the tile doesn't matter for that spot. So the idea was to let the network learn where to look, like a planner scanning a map for tall things near the street. We chose CBAM because it's light and fits into any block: it first decides which features matter, then where on the map to look. Attention gates filter the skip connections, so roof detail isn't copied onto the street. And two coordinate channels tell each pixel where it is, because near the tile edge part of its surroundings is cut off. The lesson: no gain. Looking harder doesn't help when the network still doesn't know the hour's sun. That pointed us at the weather.

**Slide 11 · C2: Does every layer know the weather?** (about 35 s)
On screen: noticed / idea / why cards; a flow of weather → small linear layer → scale γ and shift β → `x ← x(1 + γ) + β` at all 7 blocks; lesson line.

> So the second question: does every layer know the weather? The same street with the same trees can differ by tens of degrees between noon and evening; the geometry is identical, only the weather changed. Yet the baseline adds the weather once, at 32 by 32 pixels, where the sharp shadow edges have already been blurred away. Our idea: let the weather set every layer's exposure, like turning up the contrast between sun and shade at noon and down under evening haze. FiLM does exactly that: a small layer turns the weather into a scale and a shift for every feature, at all seven levels. We chose it over simply adding nine flat weather channels to the image, because scaling acts on the features directly. And it starts as 'do nothing', so it can only add to the plain network. The lesson: the error almost halves, for only fourteen thousand parameters. Where information enters mattered more than size.

**Slide 12 · C3: Can it see a shadow from far away?** (about 30 s)
On screen: noticed / idea / why cards; a flow of coarsest map 32 × 32 → cells become tokens → self-attention × 2 → added back; lesson line.

> Third question: can the network see a shadow that comes from far away? In the morning the sun is low, so a 20-metre building can shade a street about 40 metres away, and a single 3-by-3 convolution only sees its neighbours. The idea: let every 8-metre patch of the tile ask every other patch, are you tall, and are you between me and the sun? That is self-attention. We used it only at the coarsest level, because attention over 1,024 patches is affordable while over a quarter of a million pixels it is not. And each patch carries its position, because which side the sun is on matters. The lesson: no gain over C2. Stacked convolutions in a four-level U-Net already see roughly 100 metres around each pixel, so reach wasn't the problem. Neeti will show what was.

### Neeti

**Slide 13 · C4: Why make it relearn physics we already know?** (about 40 s)
On screen: noticed / idea / why cards; a flow of shadow + weather → physics first guess → U-Net correction → prediction; lesson line.

> Our last question: why make the network relearn physics we already know? What we noticed in the data is that shade is the switch. Sunlit pixels sit tens of degrees above the air temperature, shaded ones only about two degrees. Without a shadow map, the network has to work out where shade falls from building heights and sun angles, which is hard geometry. So we hand it what physics already knows: the shadow map, and a first-guess Tmrt from a simple formula, air temperature plus a boost proportional to sunlight in the sun, and roughly air temperature in the shade. The network only learns the corrections: reflections from walls, how much sky a spot sees, grass versus asphalt. Why this design: the formula grows with temperature and sunlight, so it naturally carries over to hotter days than the network ever saw. It has only two fitted numbers, so it can't overfit, and the correction starts at zero, so training starts from physics. The lesson: 0.89 degrees, and without the shadow and the first guess it falls back to 3.46.

The formula, if asked: `prior = Ta + s · 41.5 · K↓/1000 + (1 − s) · 1.8`, where `s` is the shadow value (1 in sun, 0 in shade) and K↓ the solar radiation in W/m². Both numbers are fitted on training maps only.

**Slide 14 · Score the map the way it will be used** (about 35 s)
On screen: masked L1 ("every pixel counts the same") → C4's `L = Huber + 0.5·G + 0.5·H`, and three term cards, each leading with why.

> We also changed what the network is scored on. Masked L1 treats every pixel and every error the same, but a heat map isn't used that way. So C4's loss has three terms, all on open ground. Huber: big mistakes still cost a lot, but small ones are smoothed, so the last stage of training settles instead of jittering. The edge term: a blurred shadow edge can look fine on average yet be wrong exactly where people choose to stand, in the shade, so we compare neighbouring-pixel differences and count those across a shadow edge five times. And the heat term: pixels above 60 degrees are rare, so an average lets them hide, but they are the ones that harm people, so they get extra weight. One honest note: we haven't yet measured this loss separately from the physics prior.

**Slide 15 · Test error: new areas, hottest days** (about 30 s)
On screen: a bar chart of test MAE for all models plus the no-shadow ablation; 4.6× lower, RMSE 1.20, and the ablation at 3.46 °C.

> On our hardest test, new areas during the three hottest days, C4 reaches 0.89 degrees mean absolute error, averaged over three seeds with a spread of only 0.02, against 4.08 for the baseline: 4.6 times lower. Its RMSE drops from about 7 degrees to 1.2, so the large errors are gone too, not just the average. The ablation shows where the gain comes from: remove the shadow input, and with it the physics prior, and C4 falls back to 3.46, worse in all 12 test hours. C2 is the best model without shadow, and LightGBM sits at 2.22.

**Slide 16 · New places vs new heat** (about 30 s)
On screen: the full table (seeds, gets shadow?, new areas, new hot days, both, RMSE), including the longer-trained baseline and the ablation, and three findings.

> Split by test set, with means and spreads over three seeds where we have them. Even trained longer, the baseline only reaches 3.29. Without shadow, FiLM is the clear win: the worst C2 seed beats the best baseline seed in every one of the 12 test hours. The ablation confirms the shadow is the key ingredient: without it, and the prior built from it, C4 drops to 3.46. LightGBM, which also sees shadow, is close on new areas, 0.84 against 0.78, but falls to 2.08 on unseen hot days, because decision trees can't predict beyond what they saw in training. C4 holds at 0.87.

**Slide 17 · Heat maps of an unseen area, hottest day** (about 35 s)
On screen: test area 409500_5316500 on 4 Aug 2022 at 09:00 and 13:00 local time. Columns: SOLWEIG truth, C0, C4 and C4's error, with each model's MAE for that hour (C0 4.73 / 3.65 °C, C4 0.63 / 0.99 °C), colour legends, and one "what to look for" card.

> Here is what those numbers look like on the ground. This is one of the five test areas, which no model saw in training, on the hottest test day, at 9 in the morning and 1 in the afternoon. Grey blocks are roofs, which we mask. On the left is SOLWEIG. The baseline is visibly too cool in the morning sun and its shadows are soft. C4 keeps the long morning shadows, the street canyons and the cool patches under the park's trees. The right column is C4's error: almost white, within two degrees on 92 to 96 percent of the open ground. These are the maps a planner would compare before and after planting trees.

**Slide 18 · Takeaways** (about 30 s)
On screen: three takeaways and the honest limits.

> Three takeaways. First, where the weather enters matters more than model size: FiLM alone takes the error from 4.70 to 2.54 degrees, in every test hour. Second, physics structure is the biggest lever: C4 reaches 0.89 degrees, stable across three seeds, and removing the shadow and the prior sends it back to 3.46. Third, at 33 milliseconds per tile, planners can score many tree layouts and confirm the best ones with SOLWEIG. Our honest limits: the shadow input still comes from SOLWEIG, we haven't yet separated the prior from the new loss, some variants have only one seed, and the labels are simulations, not measurements. Thank you, we're happy to take questions.

---

## 4. Q&A preparation

Whoever presented the topic answers first; anyone can add.

### Design choices: "why not the alternative?"

**Why FiLM, and not just adding the weather as 9 extra image channels?**
- A constant channel is the same number at every pixel. The first convolution can only add it as an offset, and its effect fades as features mix.
- FiLM multiplies features, so the weather can switch the sun/shade contrast up or down at every level, including the full-resolution layers that draw edges.

**Why does FiLM start as "do nothing" (γ = β = 0)?** At the start of training C2 then behaves exactly like the plain U-Net, and FiLM can only add on top. A random start would scramble features before the network had learned anything.

**Why attention only at the bottleneck?**
- Self-attention cost grows with the square of the number of positions: 1,024 cells at 32 × 32, against 250,000 pixels at full resolution.
- Long-range questions ("is a tall building to my south-east?") don't need 1 m detail.

**Why a residual on a physics prior, and not a physics-informed loss?**
- A loss penalty only nudges the network towards physics.
- A residual builds physics into every prediction from step 0, and the network can't "forget" it.
- It also makes extrapolation natural: the prior grows linearly with air temperature and sunlight, so hotter test days are handled by the formula, and the network only corrects local effects.

**Why such a simple prior (two numbers)?** It can't overfit, it's fitted on training data only, and it already captures the dominant sun/shade split. Anything richer would start doing the network's job, and would itself need validating.

**Why weight shadow edges 5×?** An edge is a tiny share of pixels, so plain L1 barely notices if it is blurred. But edges decide whether a bench or a bus stop is in shade, so they get extra weight.

**Why 60 °C for the heat tail?** It marks the rare, dangerous end of the training Tmrt distribution in Freiburg summers. It's a design threshold, not a physiological constant.

**Why no flips or rotations as augmentation?** Shadow direction is tied to the sun's azimuth, which is an input. A flipped map with the same azimuth would show shadows on the wrong side.

**Why one-hot land cover in our models but raw codes in C0?** Codes are labels, not quantities: grass (5) isn't "more" than paved (1). C0 keeps raw codes to stay faithful to the paper.

### Pragya: task and data

- **Why is the error in °C?** Tmrt is a temperature, so the absolute error is in °C. A 1 °C difference is the same as 1 K.
- **Why Freiburg and not Delhi?** This is the Stage 1 benchmark, on the baseline's own city and test areas, so the comparison with the paper is fair. Delhi is the next stage.
- **Where do the labels come from?** We ran SOLWEIG 0.1.0b104 on every area-day ourselves. The archive and the paper released none.
- **How is leakage prevented?**
  - Whole areas and whole days are held out, with a ±1-day buffer around test days.
  - Normalisation statistics and the prior coefficients are fitted on training data only.
  - A check in the code stops training if a test area or test day appears in training.

### Soham: baseline and C1–C3

- **Why don't you reproduce 1.93 K?** Our labels are our own SOLWEIG runs, and our days and hours differ. Only 35 of their 56 training areas are public. Under their own 256 px protocol our seed-0 C0 scores 4.59.
- **Is the baseline under-trained?** We checked. With batch 16 and 20 epochs (one seed) it improves to 3.29 °C, still 3.7× C4's error. Training for 20 epochs at batch 32 made the test worse (4.43), so more epochs alone don't fix the heatwave gap.
- **Is the C0 recipe different from C1–C4?** Yes, on purpose. C0 keeps the paper's optimiser and settings; C1–C4 share one recipe so the ladder steps are comparable.
- **Why did attention and the transformer not help?** The bottleneck of the problem is how weather enters, not where the network looks. A four-level U-Net already sees about 100 m around each pixel. C1 and C3 have one seed each, so we say "no measurable gain", not "worse".
- **What does FiLM cost?** About 14 thousand parameters, against roughly 2 million in the whole network.

### Neeti: C4 and results

- **Isn't the shadow input cheating?** It is SOLWEIG's own shadow output: the cheap, geometric part of SOLWEIG, but still a dependency. That is why the fair comparison is C4 vs LightGBM, which also gets it.
- **Which of C4's three changes matters most?**
  - The shadow input, together with the prior that is built from it: the no-shadow ablation (composite loss kept) scores 3.46 °C against 0.89, worse in all 12 test hours.
  - The no-shadow run also drops the prior, because the prior is computed from the shadow map.
  - Separating the prior from the loss (`--no-residual`, `--loss l1`) is still to do.
- **Is the gain real or seed noise?**
  - Over three seeds: C0 4.08 ± 0.12, C2 2.54 ± 0.10, C4 0.89 ± 0.02.
  - The worst C2 seed beats the best C0 seed in all 12 test hours.
  - The small C0 vs C1 and C2 vs C3 gaps are still single-seed for C1 and C3, so we don't claim them.
- **Is it faster than SOLWEIG?** C4 runs in about 33 ms per tile on one GPU slice. We haven't timed SOLWEIG on the same hardware, so we don't claim a speed-up factor.
- **Does the 80 °C SOLWEIG cap affect results?** No Freiburg label reaches it, so results are the same with or without those pixels.
- **Where do the heat maps come from, and are they the real models?**
  - `scripts/13_export_heatmaps.py` reruns the trained seed-0 checkpoints on all 180 test maps.
  - The MAE over the exported maps matches what the training jobs reported (C0 4.114, C2 2.524, C4 0.884 °C).
  - The GeoTIFFs are in `outputs/heatmaps/` (not in git). The figures are in `results/freiburg/heatmaps/`.
- **Why that area and those hours?** It has a park with tree shade, which fits the planting question. 09:00 shows the long morning shadows, and 13:00 the midday peak. The other four test areas have the same figure in `results/freiburg/heatmaps/`.

---

## 5. Numbers cheat sheet

MAE in °C against SOLWEIG, roofs masked. ± is the sample standard deviation over seeds.

| Model | Seeds | Gets shadow? | New areas | New hot days | Both | RMSE (both) | R² (both) |
|---|---|---|---|---|---|---|---|
| C0 baseline | 0,1,2 | no | 2.43 ± 0.18 | 3.79 ± 0.08 | 4.08 ± 0.12 | 6.94 ± 0.18 | 0.821 |
| C0, batch 16, 20 epochs | 0 | no | 2.13 | 3.16 | 3.29 | 6.47 | 0.845 |
| C0, 20 epochs | 0 | no | 2.28 | 4.13 | 4.43 | 7.32 | 0.801 |
| C1 + attention | 0 | no | 2.62 | 4.41 | 4.70 | 7.55 | 0.788 |
| C2 + FiLM | 0,1,2 | no | 1.46 ± 0.03 | 2.40 ± 0.07 | 2.54 ± 0.10 | 5.95 ± 0.19 | 0.869 |
| C3 + transformer | 0 | no | 1.75 | 2.66 | 2.77 | 6.21 | 0.857 |
| **C4 + physics** | 0,1,2 | yes | **0.78 ± 0.04** | **0.87 ± 0.03** | **0.89 ± 0.02** | **1.20 ± 0.02** | **0.995** |
| C4 without shadow (ablation) | 0 | no | 1.82 | 3.16 | 3.46 | 7.39 | 0.798 |
| LightGBM | 0 | yes | 0.84 | 2.08 | 2.22 | 2.87 | 0.969 |

**Per-hour consistency (`test` set):** the worst seed of the first model beats the best seed of the second in 12 of 12 test hours for:
- C2 vs C0;
- C2 vs C0 at 20 epochs;
- C2 vs C0 at batch 16, 20 epochs;
- C4 vs C4 without shadow.

**Other facts:**
- C4 error by hour (seed 0): 0.48–1.14 °C.
- Parameters: C0 3.29 M, C1 1.98 M, C2 2.00 M, C3 and C4 3.05 M.
- Prior coefficients: k_sun 41.5 °C per kW/m², k_shade 1.8 °C.

**Dataset:**
- 45 areas: 35 train, 5 val, 5 test.
- 28 days: 22 train, 3 val, 3 test.
- 12 hours (06–17 UTC).
- 12,180 maps: train 9,240 · val 180 · test 180 · test_space 1,320 · test_time 1,260.
