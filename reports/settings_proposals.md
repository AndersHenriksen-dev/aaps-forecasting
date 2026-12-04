# AAPS settings proposals

Generated from the data by `aapsml settings`. Each proposal moves at most 20% from the current value. Discuss changes with a diabetes care team, change one setting at a time, and give each change several days before judging it.

## Proposals

| setting | block | current | evidence | estimate | proposed | change | basis |
|---|---|---|---|---|---|---|---|
| basal (U/h) | 00:00-05:00 | 0.5 | 253 h fasting | 0.84 | 0.6 | 20% | AAPS delivered 1.67x the schedule while fasting |
| basal (U/h) | 05:00-09:00 | 0.45 | 251 h fasting | 1.05 | 0.5 | 11% | AAPS delivered 2.33x the schedule while fasting |
| basal (U/h) | 09:00-13:00 | 0.4 | 104 h fasting | 0.7 | 0.45 | 12% | AAPS delivered 1.75x the schedule while fasting |
| basal (U/h) | 13:00-17:00 | 0.4 | 23 h fasting | 0.72 | 0.45 | 12% | AAPS delivered 1.81x the schedule while fasting |
| basal (U/h) | 17:00-20:00 | 0.4 | 42 h fasting | 1.18 | 0.45 | 12% | AAPS delivered 2.95x the schedule while fasting |
| basal (U/h) | 20:00-22:00 | 0.4 | 20 h fasting | 0.8 | 0.45 | 12% | AAPS delivered 1.99x the schedule while fasting |
| basal (U/h) | 22:00-24:00 | 0.5 | 35 h fasting | 0.86 | 0.6 | 20% | AAPS delivered 1.71x the schedule while fasting |
| ISF (mmol/L per U) | all day | 2.5 | 7,542 carb-free 5-min steps | 3.1 | 2.5 | 0% | no change: regression says 3.10, autosens says 1.72 |
| carb ratio (g per U) | 00:00-08:00 | 11.0 | 2 meals | 12.06 | 11.0 | 0% | not enough clean meals |
| carb ratio (g per U) | 08:00-12:00 | 10.0 | 6 meals | 9.22 | 9.3 | -7% | median effective grams per unit; 2 meals ended low, 2 high |
| carb ratio (g per U) | 12:00-23:00 | 11.0 | 22 meals | 8.76 | 11.0 | 0% | no change: 7 meals ended low and 3 high, against the estimate |
| carb ratio (g per U) | 23:00-24:00 | 11.0 | 0 meals |  | 11.0 | 0% | not enough clean meals |
| target low (mmol/L) | all day | 5.8 | 5.8% of readings below 3.9 |  | 6.3 | 9% | above the 4% limit; worst hours 21:00 (11%), 02:00 (10%), 01:00 (9%) |

## Observations

- Autosens has done the profile's job: its median ratio is 1.45, so most of the time AAPS ran with 45% more insulin than the profile specifies. A profile that matches the need lets autosens correct day-to-day changes instead of a standing mismatch.
- SMBs never ran: every loop used the SMB algorithm but logged 'SMB disabled (!microBolusAllowed)'. With fast rises being where AAPS loses the most, enabling SMB (with UAM) is worth reviewing in the AAPS objectives and preferences.
- 70 carb entries came as series of 3 or more over hours, which is how fat and protein were covered. AAPS's own fat-protein (eCarbs) feature spreads such carbs over time on purpose and tells the algorithm they are slow, which its carb model otherwise cannot know.
