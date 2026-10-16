# Small-Road-Choice-LAB-
An exploratory route-choice study using synthetic ETC2.0-style trips, model checks, and an early driver-preference estimate.


# Small-Road Choice Lab

**Suggested repository name:** `small-road-choice-lab`

This project explores a simple question:

> When a driver can choose between a shortcut and a main road, what might affect that choice?

The current work uses computer-generated trips designed to resemble ETC2.0-style records. The project has a shorter name, but the data source is described here so that readers understand what was studied.

> **Important:** The results in this project are preliminary and use synthetic data. They are not findings about real drivers.

## Project overview

The work has three main stages:

1. **Make sample trips:** A Day 2 notebook generates synthetic trips and driving-event records. The current setting is 500 simulated vehicles per day for 3 days.
2. **Prepare the data:** A second Day 2 notebook reads and combines the generated files.
3. **Study route choices:** A Day 5 notebook compares route-choice models and runs additional checks.

The extra research checks use trips and model results prepared in the Day 5 notebook.

## Checks added to the analysis

### 1. What if both roads take the same time?

Every eligible trip in the current sample has a faster shortcut. The added check asks what the fitted model predicts if the shortcut and the main road take the same time.

- Trips used: **429**
- Observed time-difference range: **−4.278 to −0.098 minutes**
- Trips with equal or slower shortcut time: **0%**
- Average predicted shortcut probability at equal time: **0.415**

Because no trip in the sample had equal travel times, the 0.415 result is a model prediction beyond the observed data. It is not a measured percentage of drivers.

### 2. Does comparing both roads help?

The original model used the shortcut’s small-road distance. The added check compares the small-road distance on the shortcut with the small-road distance on the main road:

```text
route difference = shortcut small-road distance − main-road small-road distance
```

A five-fold validation test kept trips from the same vehicle on the same day together.

| Information given to the model | Held-out error score |
|---|---:|
| Shortcut small-road distance only | 0.5607 |
| Difference between the two roads | 0.4741 |

A lower score is better. The route-difference version had a lower score in this test run. This was one random test, so it should be repeated with different random splits before drawing a firm conclusion.

### 3. Can the model estimate drivers’ small-road preference?

A structural prototype checks 97 possible preference values and estimates a population parameter called `lambda`.

| Quantity | Value |
|---|---:|
| Estimated `lambda` | 2.2809 |
| Known simulator reference | 1.6667 |
| Relative difference | 36.9% |

The code runs, but its estimate is still about 37% away from the known simulator value. The method needs improvement before it can be considered validated.

## Current sample

The generator was set to 500 vehicles per day for 3 days. After the analysis filters, the Day 5 model used **429 trips from 319 vehicle-day groups**.

## Ideas for future work—not yet implemented

### Sudden-braking events and exposure

The number of Form 1-4 sudden-braking events should stay fixed if those events represent recorded behaviour. A rate can be reported using a clearly defined measure of driving exposure:

```text
braking-event rate = fixed number of Form 1-4 events / measured driving exposure
```

Possible exposure measures include vehicle-kilometres or driving-hours. If both raw form counts are fixed, their raw ratio cannot be changed. The denominator and the reported 12.7:1 and 54:1 figures need to be checked with the supervisor. The denominator should not be changed only to force a target ratio.

### Zone 30 and drivers who do not always follow the limit

A hard speed cap assumes every driver follows the posted limit. A future model could represent whether a driver follows the limit:

```text
C = 1 if the driver follows the limit; otherwise C = 0

speed = min(free-flow speed, 30 km/h)  when C = 1
speed = free-flow speed                when C = 0
```

The chance of following the limit could be studied using measurable factors, such as sign visibility or enforcement visibility. This is a proposed idea; it has not been implemented or estimated using the current data.

## Limitations

- The results currently use synthetic data, not real ETC2.0 driver records.
- The equal-time prediction is outside the range of observed trips.
- The route-difference result comes from one five-fold test and should be repeated.
- The structural estimate is still about 37% away from the known simulator value.
- The braking-exposure and Zone 30 ideas are proposed future work, not completed results.
- This exploratory project does not yet establish a validated method or a confirmed research contribution.

## Files

```text
small-road-choice-lab/
├── README.md
├── .gitignore
├── requirements.txt
├── structural_alpha_prototype.py
└── analysis/
    └── route_choice_study.py
```

Some notebooks used in the research folder are based on teaching materials. Do not share or redistribute those notebooks without the instructor’s permission.

## Running the standalone analysis script

Put `route_choice_study.py` inside an `analysis` folder. Keep the exported `research_results` folder beside it. From the project root, run:

```bash
python -m pip install numpy pandas scipy
python analysis/route_choice_study.py
```

The script re-computes the equal-time check and the grouped route-feature comparison from exported files. It reads the saved structural-estimator summary. Its braking-rate and Zone 30 helper functions are for future scenarios; they do not change event counts or estimate real-world driver compliance.

## Research status

This is an early research prototype. Further experiments, supervisor review, and suitable real-data validation are needed before making claims about real traffic or driver behaviour.
